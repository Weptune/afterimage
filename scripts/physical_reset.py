"""Refit the fifth-push test and compare changing and static fault models."""
import numpy as np
from scripts.physical_boards import DATA,OUT,fit,door_images
from scripts.physical_monitor import policies,simulate,INITIAL
from scripts.physical_policy import N,T,inputs,plan,execute


def silent(catalog):
    """Record the actions after a run of still images, through first deferral."""
    from scripts.physical_monitor import model
    b = INITIAL.copy()
    mass,trans,_ = model(catalog[0])
    v,act = catalog[1][-1]
    trace = []
    for _ in range(24):
        a = act[(b@v.T).argmax()]
        trace.append(a)
        b *= mass[a,0].sum(1)
        b = (b/b.sum())@trans
        if a==0:
            break
    return np.pad(np.array(trace,dtype=np.uint8),(0,24-len(trace)),constant_values=255)


def refits(f):
    with np.load(DATA/"joint-training.npz") as tr:
        archive = dict(tr)
    tile = door_images(archive["raw"])
    keys = ["hazard","lamp_cost","likelihood"]
    rows = []
    for seed in range(15001,15011):
        trial = fit(tile,archive,f["query"][:,None,:],f["rank"][:,None,:],seed)
        paths = [silent((trial,policies(trial,restricted=r))) for r in (False,True)]
        print(seed,paths[0][:8],paths[1][:8],flush=True)
        rows.append([trial[k] for k in keys]+paths)
    np.savez_compressed(OUT/"silent.npz",**dict(zip(keys+["free","restricted"],map(np.stack,zip(*rows)))))


def run():
    with np.load(OUT/"boards.npz") as a, np.load(OUT/"fit.npz") as f:
        d,params = dict(a),dict(f)
    d["tiles"] = door_images(d["raw"])
    refits(params)
    cats = [policies(params,dynamic=j,restricted=r) for j in (False,True) for r in (False,True)]
    print("Plans",[len(c[-1][0]) for c in cats],flush=True)
    env = inputs(d,14992)
    normal = env["normal"][:10].copy()
    normal[8,:,96:] = False
    normal[9] = normal[3]
    rng = np.random.default_rng(14993)
    dead = np.zeros((N,T),bool)
    dead[:,0] = rng.random(N)<1/9
    for t in range(1,T):
        old = dead[:,t-1]
        dead[:,t] = old^(rng.random(N)<np.where(old,1/32,1/64))
    env.update(normal=normal,access=np.ones_like(normal))
    cases,priors = [],[]
    rules,_ = plan(params["hazard"],params["likelihood"],params["lamp_cost"],.24)
    for i in range(len(normal)):
        drive = env["drive"].copy()
        if i==8:
            drive[:,64:128] = 9
        if i==9:
            drive[dead] = 9
        now = dict(env,drive=drive)
        base,_ = execute(d,now,params,rules,.24,i,"plan64")
        trials = [simulate(d,now,params,c,i,j>=2) for j,c in enumerate(cats)]
        cases.append(np.stack([base]+[x[0] for x in trials]))
        priors.append(trials[2][1])
    actions = np.stack(cases)
    # Only the fifth motor draw changes, followed by the same working drive.
    fork = []
    for code in (9,0):
        drive = env["drive"].copy()
        drive[:,:4] = 9
        drive[:,4] = code
        rec,p = simulate(d,dict(env,drive=drive),params,cats[0],0)
        fork.append((rec,p))
    case = np.where(normal,env["base"],env["base"]^28)
    truth = d["truth"][env["board"],case]
    net = ((actions[...,3]==truth[:,None])+.70*(actions[...,3]==255)
            -.03*actions[...,4]-.24*(actions[...,1]!=255))
    print("Net by condition",net.mean((2,3)).round(4),flush=True)
    np.savez_compressed(OUT/"reset.npz",**env,dead=dead,actions=actions,prior=np.stack(priors),
                        fork=np.stack([x[0] for x in fork]),fork_prior=np.stack([x[1] for x in fork]))


if __name__=="__main__":
    run()
