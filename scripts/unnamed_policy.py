"""Use learned motion states in the same priced intervention task."""
import numpy as np
from scripts.unnamed_fit import OUT,OLD,learned,availability
from scripts.physical_monitor import policies,plan_vectors,simulate
from scripts.physical_policy import N,T,DEFER,inputs,plan,execute,door_images,observe,slide

SPECS = (("intact",None),("intact",2),("working",None),("repeat-1",None),
         ("repeat-2",None),("shuffled",None),("pooled",None))
NAMES = ("learned","two","working","repeat1","repeat2","shuffled","pooled","basic","restart")
CONDITIONS = ("normal","inverted","switch","markov","iid","weak","stuck","echo",
              "outage","cycling","camera")


def transfer(model,fit):
    initial,trans,move = model
    # Generic projection on the two working-only outcome anchors. Never sort
    # or identify states by correspondence with a hidden fault label.
    wrong,right = fit["likelihood"].T
    delta = right-wrong
    prob = np.clip((move-wrong)@delta/(delta@delta),0,1)
    latent = np.stack([prob,1-prob],1)
    mass = np.zeros((11,2,len(initial),2))
    mass[0,0] = .5
    mass[2,0] = latent
    # Without buying lamps, either rank could be the first sign in visual order.
    # Average over those placements, retaining the physical result.
    mass[1,1] = .5*(latent*move[:,0,None]+latent[:,::-1]*move[:,1,None])
    mass[1,0] = .5-mass[1,1]
    mass[3:,1] = move.T[:,:,None]*latent
    mass[3:,0] = latent-mass[3:,1]
    cost = (np.arange(11)>=2)*fit["lamp_cost"]
    cost[[1,*range(3,11)]] += .24
    return mass,trans,cost


def planning_grid(initial):
    # No preferential axis or target interpretation.
    k = len(initial)
    rng = np.random.default_rng(17499)
    return np.vstack([initial,np.eye(k),rng.dirichlet(np.full(k,.40),512),
                      rng.dirichlet(np.ones(k),256)])


def physical_step(d,env,i,t,j,door):
    image,case = env["board"][:,t],env["base"][:,t]
    active = env["drive"][j,t]<(4 if i==5 else 0 if i==6 else 8)
    if i==9:
        active &= ~env["dead"][j,t]
    if i==8 and 64<=t<128:
        active[:] = False
    correct = env["normal"][i,j,t]
    actual = np.where(correct,case[j],case[j]^28)
    target = d["truth"][image[j],case[j] if i==7 else actual]
    before = d["tiles"][image[j],door]
    after = slide(before,door!=target,active)
    if i==10 and 64<=t<128:
        after = before
    return observe(before,after)


def evaluate(d,env,model,fit,catalog,i):
    mass,trans,_ = transfer(model,fit)
    prior = np.broadcast_to(model[0],(N,len(trans))).copy()
    hist = np.empty((N,T,len(trans)),np.float32)
    receipt = np.full((N,T,5),255,np.uint8)
    for t in range(T):
        hist[:,t] = prior
        v,actions = catalog[min(T-t,len(catalog))-1]
        command = actions[(prior@v.T).argmax(1)]
        image,case = env["board"][:,t],env["base"][:,t]
        slots = d["order"][image].copy()
        read = command>=2
        ids = (image[read],case[read])
        slots[read] = d["rank"][ids]
        receipt[:,t,4] = 0
        receipt[read,t,4] = (d["query"][ids]<8).sum(-1)
        outcome = np.zeros(N,int)
        j = np.flatnonzero((command==1)|(command>=3))
        if len(j):
            # Only the simulator sees the hidden regime, drive and target.
            door = slots[j,np.maximum(0,command[j]-3)]
            outcome[j] = physical_step(d,env,i,t,j,door)
            receipt[j,t,1] = door
            receipt[j,t,2] = outcome[j]
        post = prior[:,:,None]*mass[command,outcome]
        post /= post.sum((1,2),keepdims=True)
        value = post.sum(1)
        receipt[:,t,0] = command
        receipt[:,t,3] = np.where(value.max(1)<DEFER,255,slots[np.arange(N),value.argmax(1)])
        prior = post.sum(-1)@trans
    return receipt,hist


def evaluation_streams(d,seed=17527):
    env = inputs(d,seed)
    env["access"][:] = True
    env["normal"][8,:,96:] = False
    env["normal"][9] = env["normal"][3]
    env["normal"][10] = env["normal"][8]
    env["dead"] = ~availability(np.random.default_rng(seed+1),N)
    return env


def run():
    with np.load(OLD/"boards.npz") as f, np.load(OLD/"fit.npz") as a:
        d,fit = dict(f),dict(a)
    d["tiles"] = door_images(d["raw"])
    env = evaluation_streams(d)
    np.savez_compressed(OUT/"streams.npz",**env)
    models = [learned(name,k) for name,k in SPECS]
    models.extend([None,None])
    rules,_ = plan(fit["hazard"],fit["likelihood"],fit["lamp_cost"],.24)
    for label,model in zip(NAMES,models):
        if model is not None:
            cat = plan_vectors(*transfer(model,fit),planning_grid(model[0]))
        elif label=="restart":
            cat = policies(fit,dynamic=True)
        trials = []
        for i in range(len(CONDITIONS)):
            drive = env["drive"].copy()
            if i in (8,10):
                drive[:,64:128] = 9
            if i==9:
                drive[env["dead"]] = 9
            now = dict(env,drive=drive)
            if label=="basic":
                r,p = execute(d,now,fit,rules,.24,i,"plan64")
            elif label=="restart":
                r,p = simulate(d,now,fit,cat,i,True)
            else:
                r,p = evaluate(d,env,model,fit,cat,i)
            trials.append((r,p))
        results = np.stack([r for r,p in trials])
        prior = np.stack([p for r,p in trials])
        truth = d["truth"][env["board"],np.where(env["normal"],env["base"],env["base"]^28)]
        net = ((results[...,3]==truth)+.7*(results[...,3]==255)
               -.03*results[...,4]-.24*(results[...,1]!=255))
        extra = dict(prior=prior) if label=="learned" else {}
        np.savez_compressed(OUT/f"decisions-{label}.npz",actions=results,**extra)
        print(label,net.mean((1,2)).round(4),flush=True)


if __name__=="__main__":
    run()
