"""Fit a common distribution on repair and lamp outcomes in a learned ordering."""
import numpy as np
import torch
from scripts.visual_diagnostic import OUT, SkipPredictor, sprites, sample, patches, frame
from scripts.diagnostic_search import (ALL, CODES, boards, worlds, paint, visible_options,
                                       solve, play, replay_orders)

BITS = np.arange(256)[:,None]>>np.arange(8)&1


@torch.no_grad()
def read_model(net,raw):
    out = []
    for start in range(0,len(raw),128):
        x = visible_options(raw[start:start+128])
        z = net.embed(x).reshape(len(x),8,3,-1)
        # Blank board and 16 possible single inspections.
        h = z[:,torch.arange(8),torch.as_tensor(ALL[CODES[:17]])]
        y = net.predict(h.flatten(0,1)).reshape(len(x),17,8,2)
        prior = y[:,0,:,0].softmax(1)
        yes = y[:,1:,:,1].sigmoid().reshape(len(x),8,2,8)
        effect = yes[:,:,1]-yes[:,:,0]
        out.append((prior.numpy(),effect.numpy()))
    return tuple(np.concatenate(arr) for arr in zip(*out))


def order(prior,effect,link=True):
    """Coarse lexicographic sort, position breaks residual ties."""
    n = len(prior)
    a = np.arange(n)
    available = np.ones_like(prior,dtype=bool)
    key = np.rint(2*prior).astype(int)
    tie = np.zeros_like(key)
    out = []
    for j in range(8):
        i = np.where(available,key*3**j+tie,-1).argmax(1)
        available[a,i] = False
        out.append(i)
        if link:
            tie += np.rint(2*np.abs(effect[a,i])).astype(int)*3**j
    return np.stack(out,axis=1)


def joint(ids,reply,truth):
    row = np.arange(len(ids))
    lamps = reply[row[:,None],ids]@(2**np.arange(8))
    y = (ids==truth[:,None]).argmax(1)
    return np.bincount(lamps*8+y,minlength=2048).reshape(256,8)


def tables(count):
    h = ALL[CODES]
    consistent = ((h[:,None]==0)|(h[:,None]==1+BITS[None])).all(2)
    mass = consistent.astype(float)@count
    total = mass.sum(1,keepdims=True)
    # Unseen histories revert to the unconditional empirical prior.
    post = np.where(total>0,mass/total.clip(1),count.sum(0)/count.sum())
    green = (consistent*count.sum(1))@BITS
    yes = np.where(total>0,green/total.clip(1),.5)
    return post.max(1),post.argmax(1),yes


def evaluate(count,ids,obs):
    n = len(ids)
    row = np.arange(n)[:,None]
    prob,g,yes = tables(count)
    guess = ids[:,g]
    v = np.broadcast_to(prob,guess.shape)
    aligned = np.take_along_axis(obs,ids[:,None,:],2)
    runs = []
    for budget in range(5):
        c = solve(prob[None],yes[None],budget)
        q,y,conf = play(np.broadcast_to(c,guess.shape),guess,v,aligned)
        runs.append((q,y,conf))
    r = replay_orders(q,guess,aligned)
    # Two transparent fixed-query comparisons. Rows 5 and 6 use positional
    # queries and the top two ranked bays respectively.
    pos = np.arange(4)[None,:].repeat(n,axis=0)
    for seq in [ids.argsort(1)[:,:4],np.where(pos<2,pos,8)]:
        runs.append(play(None,guess,v,aligned,seq))
    qs,ys,conf = map(np.stack,zip(*runs))
    actual = np.pad(ids,((0,0),(0,1)),constant_values=8)
    return dict(query=actual[np.arange(n)[None,:,None,None],qs].astype(np.uint8),
                guess=ys.astype(np.uint8),confidence=conf.astype(np.float32),
                replay=r.astype(np.uint8),order=ids.astype(np.uint8))


def training():
    rng = torch.Generator().manual_seed(9711)
    x,t,l,_ = sample(torch.tensor(sprites(False)),rng,8192)
    tile = patches(x)
    tile[:,1:,9:12,3:9] = torch.tensor([46,60,74],dtype=torch.uint8)
    return frame(tile).numpy(),t.numpy(),l.numpy()


def run():
    torch.set_num_threads(2)
    train,t,l = training()
    sets = {"original":boards(),"repaint":paint(boards()),"fresh":boards(256,9755)}
    fresh = sets["fresh"]
    np.savez_compressed(OUT/"fresh.npz",**fresh,**worlds(fresh))
    np.savez_compressed(OUT/"joint-training.npz",raw=train,truth=t,reply=l)
    for i in (1,2,3):
        net = SkipPredictor()
        net.load_state_dict(torch.load(OUT/f"model-skip-{i}.pt",map_location="cpu",weights_only=True))
        net.eval()
        a,b = read_model(net,train)
        learned = {}
        for link in (True,False):
            ids = order(a,b,link)
            learned[link] = joint(ids,l,t)
            np.savez_compressed(OUT/f"fit-{i}-{int(link)}.npz",order=ids.astype(np.uint8),count=learned[link])
        for name,data in sets.items():
            prior,effect = read_model(net,data["raw"])
            np.savez_compressed(OUT/f"effects-{name}-{i}.npz",prior=prior,effect=effect)
            d = worlds(data)
            for link in (True,False):
                ids = order(prior,effect,link)
                a = evaluate(learned[link],ids,d["reply"])
                np.savez_compressed(OUT/f"joint-{name}-{i}-{int(link)}.npz",**a)
                correct = (a["guess"][4]==d["truth"]).mean(0).reshape(4,8).mean(0)
                print(name,i,link,correct.round(4),flush=True)


if __name__=="__main__":
    run()
