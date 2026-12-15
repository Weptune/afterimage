"""Point-based planning with two additional possible session failures."""
from itertools import combinations
import numpy as np
from scripts.physical_policy import (N,T,DEFER,OUT,inputs,plan,execute,door_images,slide,observe)

INITIAL = np.array([.4,.4,.1,.1])  # reversed, ordinary, dead, independent
CONDITIONS = ("normal","inverted","switch","markov","iid","weak","stuck","echo","outage")


DYNAMIC = np.array([.4,.4,.05,.05,.10])


def model(fit,dynamic=False):
    # mass[action, observation, state, correct door rank]. On a dead device the
    # two hypotheses stay equiprobable. Without lamps the first tile is arbitrary.
    h = fit["hazard"]
    trans = np.eye(4)
    trans[:2,:2] = [[1-h,h],[h,1-h]]
    latent = np.array([[0,1],[1,0],[.5,.5],[.5,.5]])
    if dynamic:
        drive = np.array([[63/64,1/64],[1/32,31/32]])
        trans = np.eye(5)
        trans[:4,:4] = np.kron(drive,np.array([[1-h,h],[h,1-h]]))
        latent = latent[[0,1,0,1,3]]
    mass = np.zeros((11,2,len(latent),2))
    mass[0,0] = .5
    mass[2,0] = latent
    for a in [1,*range(3,11)]:
        prior = np.full_like(latent,.5) if a==1 else latent
        motion = fit["likelihood"][max(0,a-3),::-1]
        mass[a,1] = prior*motion
        mass[a,1,2:4 if dynamic else 3] = 0
        mass[a,0] = prior-mass[a,1]
    expense = (np.arange(11)>=2)*fit["lamp_cost"]
    expense[[1,*range(3,11)]] += .24
    return mass,trans,expense


def points(dynamic=False):
    if dynamic:
        rng = np.random.default_rng(14812)
        cuts = np.array(list(combinations(range(11),4)))
        grid = (np.diff(np.pad(cuts,((0,0),(1,1)),constant_values=(-1,11)),axis=1)-1)/7
        rb = rng.dirichlet([.45]*5,size=180)
        return np.vstack([grid,rb,DYNAMIC,np.column_stack([points()[:,:2],
                         points()[:,2]/2,points()[:,2]/2,points()[:,3]])])
    cuts = np.array(list(combinations(range(13),3)))
    grid = (np.diff(np.pad(cuts,((0,0),(1,1)),constant_values=(-1,13)),axis=1)-1)/10
    rng = np.random.default_rng(14812)
    edge = np.linspace(0,1,201)
    near = np.column_stack([edge,1-edge,np.zeros((201,2))])
    return np.vstack([grid,near,INITIAL,rng.dirichlet([.55]*4,size=120)])


def policies(fit,depth=64,dynamic=False,restricted=False):
    mass,trans,expense = model(fit,dynamic)
    return plan_vectors(mass,trans,expense,points(dynamic),depth,restricted)


def plan_vectors(mass,trans,expense,b,depth=64,restricted=False):
    """Point-based search shared by supplied and learned state models."""
    expense = expense.copy()
    if restricted:
        expense[5:] = 1000.
    chance = mass.sum(-1)
    offer = np.concatenate([mass,(DEFER*chance)[...,None]],axis=-1)
    # Best repair or deferral for each answer and belief.
    payoff = offer.transpose(0,1,3,2)
    best = (payoff@b.T).argmax(2)
    direct = payoff[np.arange(11)[:,None,None],np.arange(2)[None,:,None],best].sum(1)
    direct -= expense[:,None,None]
    prev = np.zeros((1,len(trans)))
    catalog = []
    for _ in range(depth):
        q = direct.copy()
        for obs in range(2):
            outcome = chance[:,obs,None,:]*(prev@trans.T)[None,:,:]
            winner = (outcome@b.T).argmax(1)
            q += outcome[np.arange(11)[:,None],winner]
        act = (q*b).sum(-1).argmax(0)
        prev,idx = np.unique(q[act,np.arange(len(b))].round(12),axis=0,return_index=True)
        catalog.append((prev,act[idx]))
    return catalog


def simulate(d,env,fit,catalog,i,dynamic=False):
    mass,trans,_ = model(fit,dynamic)
    b = np.tile(DYNAMIC if dynamic else INITIAL,(N,1))
    trail = np.empty((N,T,len(trans)),np.float32)
    rec = np.full((N,T,5),255,np.uint8)
    for t in range(T):
        trail[:,t] = b
        v,act = catalog[min(T-t,len(catalog))-1]
        c = act[(b@v.T).argmax(1)]
        image = env["board"][:,t]
        base = env["base"][:,t]
        read = c>=2
        order = d["order"][image].copy()
        coord = (image[read],base[read])
        order[read] = d["rank"][coord]
        rec[:,t,4] = 0
        rec[read,t,4] = (d["query"][coord]<8).sum(1)
        obs = np.zeros(N,int)
        j = np.flatnonzero((c==1)|(c>=3))
        if len(j):
            requested = order[j,np.maximum(c[j]-3,0)]
            case = np.where(env["normal"][i,j,t],base[j],base[j]^28)
            target = d["truth"][image[j],base[j] if i==7 else case]
            drive = env["drive"][j,t] < (0 if i==6 else 4 if i==5 else 8)
            if i==8 and 64<=t<128:
                drive[:] = False
            before = d["tiles"][image[j],requested]
            obs[j] = observe(before,slide(before,requested!=target,drive))
            rec[j,t,1] = requested
            rec[j,t,2] = obs[j]
        post = b[...,None]*mass[c,obs]
        post /= post.sum((1,2),keepdims=True)
        prob = post.sum(1)
        rec[:,t,0] = c
        rec[:,t,3] = np.where(prob.max(1)<DEFER,255,order[np.arange(N),prob.argmax(1)])
        b = post.sum(-1)@trans
    return rec,trail


def run():
    with np.load(OUT/"boards.npz") as f, np.load(OUT/"fit.npz") as a:
        d,fit = dict(f),dict(a)
    d["tiles"] = door_images(d["raw"])
    cat = policies(fit)
    print("Retained plans",len(cat[-1][0]),"belief points",len(points()),flush=True)
    rules,_ = plan(fit["hazard"],fit["likelihood"],fit["lamp_cost"],.24)
    for seed in (14742,14822):
        env = inputs(d,seed)
        env["normal"] = env["normal"][:9].copy()
        env["normal"][8,:,96:] = False
        env["access"] = np.ones_like(env["normal"])
        baseline,monitor,belief = [],[],[]
        for i in range(len(CONDITIONS)):
            if i==8:
                outage = env["drive"].copy()
                outage[:,64:128] = 9
                current = dict(env,drive=outage)
            else:
                current = env
            basic,_ = execute(d,current,fit,rules,.24,i,"plan64")
            rec,p = simulate(d,env,fit,cat,i)
            baseline.append(basic)
            monitor.append(rec)
            belief.append(p)
        data = np.stack([baseline,monitor],axis=1)
        case = np.where(env["normal"],env["base"],env["base"]^28)
        truth = d["truth"][env["board"],case]
        score = (data[...,3]==truth[:,None])+.70*(data[...,3]==255)-.03*data[...,4]-.24*(data[...,1]!=255)
        print(seed,score.mean((2,3)).round(4),flush=True)
        np.savez_compressed(OUT/f"monitor-{seed}.npz",**env,actions=data,prior=np.stack(belief),
                            vectors=cat[-1][0],policy=cat[-1][1])


if __name__=="__main__":
    run()
