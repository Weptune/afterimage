"""Learn action-conditioned motion laws without failure or repair labels."""
from pathlib import Path
import numpy as np
from scripts.physical_boards import door_images,slide,observe,mode_stream,DATA,OUT as OLD

OUT = Path("docs/evidence/unnamed-states")
T = 192


def availability(rng,n):
    u = rng.random((n,T))
    active = np.empty_like(u,bool)
    active[:,0] = u[:,0] < 2/3
    for t in range(1,T):
        prev = active[:,t-1]
        active[:,t] = prev^(u[:,t]<np.where(prev,1/64,1/32))
    return active


def collect(seed,n=384):
    rng = np.random.default_rng(seed)
    with np.load(DATA/"joint-training.npz") as train, np.load(OLD/"fit.npz") as frozen:
        tiles = door_images(train["raw"])
        orders = frozen["rank"]
    image = rng.integers(len(tiles),size=(n,T),dtype=np.uint16)
    rank = rng.integers(8,size=image.shape,dtype=np.uint8)
    normal = mode_stream(rng,n,T)
    active = availability(rng,n)
    drive = rng.random(image.shape)<.8
    k = orders[image,rank]
    before = tiles[image,k].reshape(-1,12,12,3)
    free = (k!=orders[image,(~normal).astype(int)]).flatten()
    def log(on):
        motion = observe(before,slide(before,free,(drive&on).flatten()))
        return (2*rank+motion.reshape(rank.shape)).astype(np.uint8)
    intact = log(active)
    shuffled = np.take_along_axis(intact,rng.random(image.shape).argsort(1),axis=1)
    return dict(intact=intact,working=log(True),shuffled=shuffled),dict(
        image=image,normal=normal,active=active,drive=drive)


def emissions(move):
    return np.stack([1-move,move],axis=-1).reshape(len(move),-1).T


def forward(data,model):
    initial,trans,move = model
    n,t = data.shape
    obs = emissions(move)[data.T]
    mass = np.empty_like(obs)
    scale = np.empty((t,n))
    prior = initial
    for j in range(t):
        w = prior*obs[j]
        scale[j] = w.sum(1)
        mass[j] = w/scale[j,:,None]
        prior = mass[j]@trans
    return -np.log(scale).mean(0),mass,obs,scale


def step(data,model):
    loss,alpha,obs,scale = forward(data,model)
    trans = model[1]
    k = len(trans)
    expected = np.zeros_like(trans)
    gamma = np.empty_like(alpha)
    future = np.ones_like(alpha[0])
    for j in range(data.shape[1]-1,-1,-1):
        gamma[j] = alpha[j]*future
        if j:
            x = future*obs[j]/scale[j,:,None]
            expected += alpha[j-1].T@x
            future = x@trans.T
    counts = expected*trans+.1
    initial = gamma[0].sum(0)+.5
    flat = data.T.ravel()
    occupancy = gamma.reshape(-1,k)
    hist = np.stack([np.bincount(flat,weights=w,minlength=2*model[2].shape[1]) for w in occupancy.T])
    move = (hist[:,1::2]+.5)/(hist[:,::2]+hist[:,1::2]+1)
    return (initial/initial.sum(),counts/counts.sum(1,keepdims=True),move),loss.mean()


def fit(data,k,seed,steps=36,actions=8):
    rng = np.random.default_rng(seed)
    # Generic persistent initialization. No observation rate, ordering or state
    # corresponds to any particular simulator condition.
    init = np.full(k,1/k)
    trans = .90*np.eye(k)+.1/k
    model = (init,trans,rng.uniform(.15,.85,size=(k,actions)))
    curve = []
    for _ in range(steps):
        model,loss = step(data,model)
        curve.append(loss)
    return model,np.array(curve)


def select(losses):
    best = losses.mean(1).argmin()
    diff = losses-losses[best]
    se = diff.std(axis=1,ddof=1)/np.sqrt(losses.shape[1])
    return 1+int(np.flatnonzero(diff.mean(1)<=se)[0])


def sweep(data,name,actions=8,kmax=5):
    packed = {}
    for k in range(1,kmax+1):
        runs = [fit(data[:256],k,17100+k*10+j,actions=actions) for j in range(1 if k==1 else 3)]
        training = np.array([forward(data[:256],model)[0].mean() for model,_ in runs])
        model = runs[training.argmin()][0]
        for key,value in zip(("init","trans","move"),model):
            packed[f"{key}{k}"] = value
        packed[f"train{k}"] = training
        packed[f"curve{k}"] = np.stack([r[1] for r in runs])
        packed[f"loss{k}"] = forward(data[256:],model)[0]
        print(name,k,packed[f"loss{k}"].mean(),flush=True)
    selected = select(np.stack([packed[f"loss{i}"] for i in range(1,kmax+1)]))
    np.savez_compressed(OUT/f"fit-{name}.npz",**packed,selected=selected)
    print(name,"selected",selected,packed[f"move{selected}"].round(3),flush=True)


def learned(name="intact",k=None):
    with np.load(OUT/f"fit-{name}.npz") as f:
        k = int(f["selected"]) if k is None else k
        return tuple(f[f"{key}{k}"] for key in ("init","trans","move"))


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    logs,meta = collect(17000)
    np.savez_compressed(OUT/"observations.npz",**logs)
    np.savez_compressed(OUT/"audit-only.npz",**meta)
    for key,data in logs.items():
        sweep(data,key)


if __name__=="__main__":
    run()
