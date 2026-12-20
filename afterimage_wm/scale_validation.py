"""Development draws and fixed controls for the scaling pilot. No final test generator."""
import hashlib
import numpy as np

from .build_scale import Bank, materialize
from .hidden_physics import DT, FRAMES, NOMINAL, bounds, layout
from .scale_physics import BANDS, LAWS, simulate
from .scaling_plan import roster
from .score_hidden import controls, metrics

TRANSFER = {"oscillating_wind": ((-2.7,-1.7),(1.7,2.7)),
            "cubic_spring": ((.6,1.8),(21.,32.))}
TRANSFER_SEED = 18122901
PAIRS = 256
SUBSTEPS = 24


def transfer_paths(bodies,actions,law,coefficient,substeps=SUBSTEPS):
    """Damped drift with symmetric kicks evaluated at the two ends of each substep."""
    if law not in TRANSFER or not isinstance(substeps,int) or substeps<1:
        raise ValueError("Unknown transfer dynamics or invalid timestep")
    h = np.asarray(coefficient,dtype=float)[:,None,None]
    if h.shape!=(len(bodies),1,1) or actions.shape[0]!=len(bodies):
        raise ValueError("Mismatched rows")
    lo,hi = (x[:,None] for x in bounds(bodies))
    center = (lo+hi)/2
    dt = DT/substeps
    decay = np.exp(-NOMINAL[1]*dt)
    travel = -np.expm1(-NOMINAL[1]*dt)/NOMINAL[1]
    x = np.broadcast_to(bodies[:,0,None,:2],actions.shape).astype(float)
    if (x<=lo).any() or (x>=hi).any():
        raise ValueError("Invalid start")
    v = actions.astype(float)
    def kick(t):
        if law=="oscillating_wind":
            v[...,1:] += .5*dt*h*np.cos(2*np.pi*t)
        else:
            r = x-center
            v[:] -= .5*dt*h*(r*r).sum(-1,keepdims=True)*r

    path = np.empty((*v.shape[:2],FRAMES,2),np.float32)
    for j in range(FRAMES*substeps):
        kick(j*dt)
        trial = x+v*travel
        wall = np.clip(trial,lo,hi)
        x = wall-NOMINAL[2]*(trial-wall)
        v = np.where(trial==wall,v,-NOMINAL[2]*v)*decay
        kick((j+1)*dt)
        if (j+1)%substeps==0:
            path[:,:,j//substeps] = x
    if not np.isfinite(path).all() or (path<lo[:,:,None]-1e-6).any() or (path>hi[:,:,None]+1e-6).any():
        raise ValueError("Invalid trajectory")
    return path


def transfer_bank(law,n=PAIRS):
    if law not in TRANSFER:
        raise ValueError("Only the two transfer-development laws may be generated")
    streams = np.random.SeedSequence([TRANSFER_SEED,list(TRANSFER).index(law)]).spawn(2)
    public,goals = layout(np.random.default_rng(streams[0]),n)
    rng = np.random.default_rng(streams[1])
    coeff = np.stack([rng.uniform(a,b,n) for a,b in TRANSFER[law]],1)
    flip = rng.random(n)<.5
    coeff[flip] = coeff[flip,::-1]
    h = coeff.ravel()
    d = {k:np.repeat(v,2,axis=0) for k,v in public.items()}
    clips = transfer_paths(d["demo_bodies"],d["demo_actions"],law,h)
    xy = transfer_paths(d["bodies"],d["actions"],law,h)
    return dict(inputs=d,clips=dict(observed=clips),goals=dict(goals=np.repeat(goals,2,axis=0)),
                truth=dict(target=xy,twin=np.arange(2*n)^1,coefficient=h))


def development():
    # The same validation pool is used for all models, regardless of their roster.
    return {"source":materialize(Bank(768,12,0,601,"dev")),
            **{name:transfer_bank(name) for name in TRANSFER}}


def fingerprint(bank):
    sha = hashlib.sha256()
    for section in sorted(bank):
        for k,x in sorted(bank[section].items()):
            sha.update(str((section,k,x.shape,x.dtype.str)).encode())
            sha.update(np.ascontiguousarray(x).tobytes())
    return sha.hexdigest()


def score_paths(bank,forecasts):
    return metrics(bank["inputs"],bank["truth"],bank["goals"]["goals"],forecasts)


def _grid(d,observed,laws,bands,paths_for):
    """Estimate equation and strength from the demonstrations alone."""
    cost = np.full(len(observed),np.inf)
    choice = np.full(len(observed),-1)
    templates = []
    for name in laws:
        for lo,hi in bands[name]:
            for h in np.linspace(lo,hi,3):
                paths = paths_for(d["demo_bodies"],d["demo_actions"],name,np.full(len(observed),h))
                error = np.square(paths-observed).mean((1,2,3))
                better = error<cost
                cost[better] = error[better]
                choice[better] = len(templates)
                templates.append((name,h))
    if (choice<0).any():
        raise ValueError("No finite source template")
    result = np.empty((len(observed),d["actions"].shape[1],FRAMES,2),np.float32)
    for j in np.unique(choice):
        name,h = templates[j]
        rows = choice==j
        result[rows] = paths_for(d["bodies"][rows],d["actions"][rows],name,np.full(rows.sum(),h))
    return result


def grid_control(d,observed,laws):
    if not laws or not set(laws)<=set(LAWS):
        raise ValueError("Source equations only")
    return _grid(d,observed,laws,BANDS,lambda *args: simulate(*args)[0])


def audit_transfer(law,bank):
    d,obs,t = bank["inputs"],bank["clips"]["observed"],bank["truth"]
    goals = bank["goals"]["goals"]
    for x in (*d.values(),goals):
        np.testing.assert_array_equal(x,x[t["twin"]])
    def gap(x):
        return float(np.linalg.norm(x[::2]-x[1::2],axis=-1).reshape(len(x)//2,-1).max(1).min())
    finer = {}
    for prefix,xy in (("",t["target"]),("demo_",obs)):
        fine = transfer_paths(d[prefix+"bodies"],d[prefix+"actions"],law,t["coefficient"],4*SUBSTEPS)
        err = 1000*np.linalg.norm(fine-xy,axis=-1)
        finer[prefix+"path"] = dict(mean_mm=float(err.mean()),p99_mm=float(np.quantile(err,.99)),
                                    max_mm=float(err.max()))
        if err.mean()>1 or np.quantile(err,.99)>5:
            raise ValueError("Timestep check failed")
    if gap(obs)<.05 or gap(t["target"][:,:,-1])<.1:
        raise ValueError("Weak twin separation")
    result = controls(d,obs)
    for count in (3,12):
        result[f"source_grid_{count}"] = grid_control(d,obs,roster(count,0,601))
    # Privileged feasibility check. Always search BOTH transfer equations,
    # with neither the row's equation nor its hidden coefficient supplied.
    result["known_transfer_grid"] = _grid(d,obs,TRANSFER,TRANSFER,transfer_paths)
    scores = score_paths(bank,result)
    positive = scores["methods"]["known_transfer_grid"]
    if positive["above_blind"]<=0 or positive["matched_minus_swapped"]<=0:
        raise ValueError("Demonstrations failed the known-equations control")
    if scores["utility_gap"]<=.01 or scores["methods"]["nominal"]["above_blind"]>1e-9:
        raise ValueError("Invalid common-action bound")
    return dict(min_peak_demo_m=gap(obs),min_best_endpoint_m=gap(t["target"][:,:,-1]),
                timestep_check=finer,controls=scores)
