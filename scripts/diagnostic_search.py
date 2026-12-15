"""Plan over possible RGB lamp appearances using the fitted visual predictor."""
from itertools import product
import numpy as np
import torch
from scripts.visual_diagnostic import Predictor, PairPredictor, SkipPredictor, OUT, sprites, frame, patches, COST

POW = 3**np.arange(8)
ALL = np.arange(3**8)[:,None]//POW%3
DEPTH = (ALL>0).sum(1)
BY = [np.flatnonzero(DEPTH==i) for i in range(5)]
CODES = np.concatenate(BY)
MAP = np.full(len(ALL),-1)
MAP[CODES] = np.arange(len(CODES))


def boards(n=256,seed=9301):
    rng = np.random.default_rng(seed)
    ids = rng.random((n,len(sprites(True)))).argsort(1)[:,:8].copy()
    ids[:,1] = ids[:,0]
    trim = np.broadcast_to(np.arange(8)%3,(n,8)).copy()
    trim[:,:2] = rng.integers(3,size=(n,2))
    order = rng.random((n,8)).argsort(1)
    a = np.arange(n)[:,None]
    colors = trim[a,order]
    doors = ids[a,order]
    pair = order.argsort(1)[:,:2]
    tile = sprites(True)
    panel = tile[ids[:,0],3,0]
    plain = tile[doors,colors,0]
    raw = frame(torch.tensor(np.concatenate([panel[:,None],plain],1))).numpy()
    return dict(raw=raw,ids=doors,trim=colors,pair=pair)


def visible_options(raw):
    # Paint only the possible lamp appearances on the currently visible scene.
    # No latent board metadata or true reply is passed to this function.
    tiles = patches(torch.tensor(raw))
    version = tiles[:,1:,None].expand(-1,-1,3,-1,-1,-1).clone()
    version[:,:,1:,9:12,3:9] = torch.tensor([[249,78,99],[91,230,148]])[:,None,None,:]
    return torch.cat([tiles[:,0:1],version.flatten(1,2)],1)


@torch.no_grad()
def predictions(model,raw):
    # Each row is a hypothetical image, including currently impossible histories.
    z = model.embed(visible_options(raw)).reshape(len(raw),8,3,-1)
    x = z[:,torch.arange(8),torch.as_tensor(ALL[CODES])]
    out = model.predict(x.flatten(0,1)).reshape(len(raw),len(CODES),8,2)
    prob,guess = out[...,0].softmax(-1).max(-1)
    return prob.numpy(),guess.numpy(),out[...,1].sigmoid().numpy()


def solve(prob,yes,budget,fee=COST):
    """Nodes are public lamp histories. Stop = 8. No latent input."""
    val = prob.copy()
    choice = np.full(prob.shape,8,np.uint8)
    for depth in reversed(range(budget)):
        codes = BY[depth]
        i = MAP[codes]
        q = yes[:,i]
        unseen = ALL[codes]==0
        nxt = np.where(unseen,codes[:,None]+POW,0)
        v0 = val[:,MAP[nxt]]
        v1 = val[:,MAP[np.where(unseen,nxt+POW,0)]]
        values = np.where(unseen,(1-q)*v0+q*v1-fee,-1.)
        best = values.max(-1)
        choice[:,i] = np.where(best>prob[:,i],values.argmax(-1),8)
        val[:,i] = np.maximum(prob[:,i],best)
    return choice


def worlds(data):
    # Off-support masks complement the four in-support masks in the same order.
    cfg = np.array(list(product((0,1),(0,1),(0,1,2,4,7,6,5,3))))
    target = data["pair"][:,cfg[:,0]]
    candidate = (np.arange(8)==data["pair"][:,:,None]).any(1)
    bad = ((cfg[None,:,2,None]>>data["trim"][:,None,:])&1).astype(bool)
    answer = ((target[...,None]==np.arange(8)) ^ cfg[None,:,1,None].astype(bool)
              ^ (bad & ~candidate[:,None,:]))
    return dict(config=cfg,truth=target,reply=answer)


def play(choice,guess,prob,obs,sequence=None):
    b,m = obs.shape[:2]
    idx = np.arange(b)[:,None]
    code = np.zeros((b,m),int)
    actions = np.full((b,m,4),8,np.uint8)
    for t in range(4):
        q = choice[idx,MAP[code]] if sequence is None else sequence[:,t,None]
        actions[:,:,t] = q
        reply = obs[idx,np.arange(m),np.minimum(q,7)]
        code += np.where(q==8,0,POW[np.minimum(q,7)]*(1+reply))
    return actions,guess[idx,MAP[code]],prob[idx,MAP[code]]


def replay_orders(queries,guess,obs):
    # Every possible schedule on this board crossed with every possible world.
    # The repair decision sees just the recipient's lamp states.
    inspected = (queries[:,:,:,None]==np.arange(8)).any(2)
    codes = (inspected.astype(int)*POW) @ (1+obs.astype(int)).transpose(0,2,1)
    return guess[np.arange(len(obs))[:,None,None],MAP[codes]]


def evaluate(model,data):
    rng = np.random.default_rng(9401)
    n = len(data["raw"])
    random = rng.random((n,8)).argsort(1)[:,:4]
    only = np.pad(data["pair"],((0,0),(0,2)),constant_values=8)
    # Randomize pair order independently of latent truth.
    only[:,:2] = np.sort(only[:,:2],axis=1)
    obs = worlds(data)["reply"]
    rows, replay = [],[]
    for start in range(0,n,16):
        s = slice(start,start+16)
        prob,guess,yes = predictions(model,data["raw"][s])
        choice = solve(prob,yes,4)
        plans = [play(solve(prob,yes,b),guess,prob,obs[s]) for b in (0,1,2,3)]
        plans.append(play(choice,guess,prob,obs[s]))
        replay.append(replay_orders(plans[4][0],guess,obs[s]))
        for seq in [random,only]:
            plans.append(play(choice,guess,prob,obs[s],seq[s]))
        rows.append([np.stack(t) for t in zip(*plans)])
    return dict(replay=np.concatenate(replay),**dict(zip(("query","guess","confidence"),[np.concatenate(r,axis=1) for r in zip(*rows)])))


def paint(data):
    """Shuffle paint on the six nonmatching doors without moving the physical faults."""
    rng = np.random.default_rng(9595)
    repainted = data["trim"].copy()
    for i,possible in enumerate(data["pair"]):
        idx = np.setdiff1d(np.arange(8),possible)
        repainted[i,idx] = rng.permutation(repainted[i,idx])
    rgb = patches(torch.tensor(data["raw"])).clone()
    rgb[:,1:] = torch.tensor(sprites(True)[data["ids"],repainted,0])
    return dict(data,raw=frame(rgb).numpy(),paint=repainted)


def run(seeds):
    torch.set_num_threads(2)
    data = boards()
    d = worlds(data)
    np.savez_compressed(OUT/"boards.npz",**data,**d)
    painted = paint(data)
    np.savez_compressed(OUT/"paint.npz",raw=painted["raw"],paint=painted["paint"])
    for seed in seeds:
        net = SkipPredictor() if str(seed).startswith("skip") else PairPredictor() if str(seed).startswith("pair") else Predictor()
        net.load_state_dict(torch.load(OUT/f"model-{seed}.pt",weights_only=True,map_location="cpu"))
        net.eval()
        if str(seed).startswith("skip"):
            change = evaluate(net,painted)
            np.savez_compressed(OUT/f"paint-{seed}.npz",**change)
        result = evaluate(net,data)
        np.savez_compressed(OUT/f"run-{seed}.npz",**result)
        acc = result["guess"]==d["truth"]
        size = (result["query"]<8).sum(-1)
        w = np.tile([.6,2/15,2/15,2/15,0,0,0,0],4)/4
        print(seed,"accuracy",acc.mean(1)@w,"paid",size.mean(1)@w,flush=True)


if __name__=="__main__":
    import sys
    run(sys.argv[1:] or [1,2,3,"pair-1","pair-2","pair-3","skip-1","skip-2","skip-3"])
