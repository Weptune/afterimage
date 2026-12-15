"""Can a second manipulation separate observationally identical failures?"""
import numpy as np
from scripts.unnamed_fit import OUT,OLD,DATA,collect,sweep,learned,forward
from scripts.physical_boards import door_images,observe,slide


def light(tile,on):
    after = tile.copy()
    after[on,9:12,3:9] = (91,230,148)
    return after


def unlit(rank,query):
    free = (rank[...,None]!=query[...,None,:]).all(-1)
    assert free.any(-1).all()
    return np.take_along_axis(rank,free.argmax(-1)[...,None],-1)[...,0]


def training(seed):
    logs,a = collect(seed)
    rng = np.random.default_rng(seed+100)
    shape = a["image"].shape
    mode = np.empty(shape,np.uint8)
    mode[:,0] = rng.integers(3,size=shape[0])
    for t in range(1,shape[1]):
        change = rng.random(shape[0])<1/32
        mode[:,t] = (mode[:,t-1]+change*rng.integers(1,3,size=shape[0]))%3
    use = rng.random(shape)<.25
    powered = rng.random(shape)<.95
    with np.load(DATA/"joint-training.npz") as d, np.load(OLD/"fit.npz") as f:
        panel = unlit(f["rank"],f["query"])
        before = door_images(d["raw"])[a["image"].ravel(),panel[a["image"].ravel()]]
    shown = observe(before,light(before,(powered & (mode!=2)).ravel())).reshape(shape)
    push = logs["working"].copy()
    push[mode!=0] &= 254
    mixed = np.where(use,16+shown,push).astype(np.uint8)
    return dict(mixed=mixed,push=push,mode=mode,powered=powered,**a)


def entropy(p):
    return -p*np.log(p)-(1-p)*np.log1p(-p)


def choice(model):
    # Four different pushes, each with a still image. Same history for every pair.
    _,alpha,_,_ = forward(np.array([[4,6,8,10]]),model)
    _,trans,move = model
    prior = alpha[-1,0]@trans
    gain = entropy(prior@move)-prior@entropy(move)
    return prior,gain


def predict(model,prior,action,bit):
    _,trans,move = model
    w = prior*np.where(bit[:,None],move[:,action],1-move[:,action])
    return (w/w.sum(1,keepdims=True))@trans@move[:,-1]


def challenge():
    rng = np.random.default_rng(17818)
    with np.load(OLD/"boards.npz") as f:
        d = dict(f)
    tiles = door_images(d["raw"])
    board = rng.integers(len(tiles),size=(256,6))
    base = rng.integers(4,size=board.shape)+8*rng.integers(4,size=board.shape)
    rank,query = d["rank"][board,base],d["query"][board,base]
    # Rows: motor, stale after frame, working with four slips, common power loss.
    avail = rng.random(board.shape)<.95
    drive = rng.random(board.shape)<.8
    drive[:,:4] = False
    def response(t,k):
        ix = board[:,t]
        panel = unlit(rank[:,t],query[:,t]) if k==8 else rank[:,t,k]
        before = tiles[ix,panel]
        if k==8:
            after = light(before,avail[:,t])
            frames = [after,before,after,before]
        else:
            after = slide(before,panel!=d["truth"][ix,base[:,t]],drive[:,t])
            frames = [before,before,after,before]
        return np.stack([observe(before,x) for x in frames])
    assert not any(response(t,2+t).any() for t in range(4))
    outcomes = np.stack([response(4,k) for k in range(9)])
    y = response(5,8)
    result = dict(board=board,base=base,avail=avail,drive=drive,outcomes=outcomes,
                  lamps=(query<8).sum(-1),y=y)
    for i in range(2):
        for name in ("push","light"):
            key = f"{name}-{i}"
            model = learned(key)
            p,gain = choice(model)
            result[key] = gain
            print(key,"information",gain.round(4))
            if name=="light":
                result[key+"-pred"] = np.stack([
                    predict(model,p,k,b.flatten()).reshape(b.shape) for k,b in enumerate(outcomes)])
                result[key+"-prior"] = p@model[2][:,-1]
    np.savez_compressed(OUT/"light-test.npz",**result)


def run():
    for i in range(2):
        data = training(17701+i)
        np.savez_compressed(OUT/f"light-data-{i}.npz",**data)
        sweep(data["mixed"],f"light-{i}",9,6)
        sweep(data["push"],f"push-{i}",8,6)
    challenge()


if __name__=="__main__":
    run()
