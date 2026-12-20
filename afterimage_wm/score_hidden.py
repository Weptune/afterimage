"""Blind forecasts and paired utility scoring for hidden physics. No optimizer."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_cascade import digest
from .build_hidden import OUT, observations, read
from .demo_memory import replay_only
from .hidden_physics import DT, FRAMES, NOMINAL, REGIMES, bounds, simulate
from .score_demo import value
from .score_suite import choose
from .suite_tasks import TASKS


def identify(d, observed):
    """Source-law inversion using only visible inputs and three recorded paths.

    First two displacements along the eastward launch have ratio exp(-k*dt).
    The first bounce scales free overshoot by restitution before the next hit.
    """
    b, a = d["demo_bodies"], d["demo_actions"]
    i = np.arange(len(b))
    j = a[...,0].argmax(1)
    x = observed[i,j,:,0]-b[:,0,0,None]
    impulse = a[i,j,0]
    ratio = (x[:,1]-x[:,0])/np.maximum(x[:,0],1e-8)
    k = -np.log(np.clip(ratio,np.exp(-3.*DT),1.))/DT
    def travel(t):
        rate = k[:,None]
        return np.divide(-np.expm1(-rate*t),rate,out=np.broadcast_to(t, (len(i),t.size)).copy(),
                         where=rate!=0)
    time = travel(np.arange(1,FRAMES+1)*DT)
    m = np.clip(impulse*time[:,0]/np.maximum(x[:,0],1e-8),.4,2.5)
    wall = bounds(b)[1][:,0]-b[:,0,0]
    excess = time*(impulse/m)[:,None]-wall[:,None]
    index = (excess>.08).argmax(1)
    e = np.where(excess[:,-1]>.08,(wall-x[i,index])/np.maximum(excess[i,index],1e-8),NOMINAL[2])
    return np.column_stack((m,k,np.clip(e,0.,1.),np.zeros((len(i),2))))


def controls(d, observed):
    p = np.tile(NOMINAL,(len(observed),1))
    return dict(nominal=simulate(d["bodies"],d["actions"],p),
                replay=replay_only(d["bodies"][:,0,:2],d["actions"],d["demo_bodies"][:,0,:2],
                                   d["demo_actions"],observed).astype(np.float32),
                source_id=simulate(d["bodies"],d["actions"],identify(d,observed)))


def forecasts(root, out, predict=controls, split="probe"):
    """predict(d, clips) returns method -> [rows,25,20,2] or [seeds,rows,25,20,2]."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    manifest = json.loads((root/"manifest.json").read_text())
    info = dict(manifest=digest(root/"manifest.json"),split=split,files={})
    for key in manifest["pairs"]:
        if not key.startswith(split+"/"):
            continue
        d, clips = observations(root,key)
        forecasts = predict(d,clips)
        if not forecasts:
            raise ValueError("Missing methods")
        path = out/(key+".npz")
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path, **forecasts)
        info["files"][key] = digest(path)
    if not info["files"]:
        raise ValueError("Split not generated")
    (out/"forecasts.json").write_text(json.dumps(info,indent=2)+"\n")


def metrics(d, truth, goals, predictions):
    """A common-action oracle sees both payoff tables but cannot identify the twin."""
    a, xy, twin = d["actions"], truth["target"], truth["twin"]
    take = np.where(np.arange(len(twin))<twin)[0]
    other = twin[take]
    u = value(xy[None],goals,a)[0]
    full = (u[take].max(-1)+u[other].max(-1))/2
    blind = ((u[take]+u[other])/2).max(-1)
    gap = full-blind
    separation = np.linalg.norm(xy[take]-xy[other],axis=-1)
    result = dict(pairs=len(take), informed=float(full.mean()), blind=float(blind.mean()),
        utility_gap=float(gap.mean()), decisions_gap_over_05=float((gap>.05).mean()),
        gap_by_objective=dict(zip(TASKS,gap.mean((0,2)).tolist())),
        blind_error_floor_mm=float(separation.mean()*500),
        action_endpoint_over_10cm=float((separation[...,-1]>.10).mean()), methods={})
    for name, p in predictions.items():
        if p.ndim == 4:
            p = p[None]
        if p.ndim != 5 or p.shape[1:] != xy.shape or not len(p) or not np.isfinite(p).all():
            raise ValueError("Bad forecast dimensions or values")
        ids = choose(value(p,goals,a),a)
        matched = np.take_along_axis(u[None],ids,-1)[...,0]
        wrong = np.take_along_axis(u[None],ids[:,twin],-1)[...,0]
        diff = p[:,take]-p[:,other]
        actual = xy[take]-xy[other]
        effect_error = np.linalg.norm(diff-actual,axis=-1).mean()
        gain = matched.mean()-blind.mean()
        result["methods"][name] = dict(
            utility=float(matched.mean()), swapped=float(wrong.mean()),
            matched_minus_swapped=float((matched-wrong).mean()), above_blind=float(gain),
            per_seed=matched.mean((1,2,3)).tolist(),
            by_objective=dict(zip(TASKS,matched.mean((0,1,3)).tolist())),
            mean_error_mm=float(np.linalg.norm(p-xy,axis=-1).mean()*1000),
            effect_error_mm=float(effect_error*1000),
            action_changed=float((ids[:,take]!=ids[:,other]).mean()))
    return result


def score(root, out):
    commit = json.loads((out/"forecasts.json").read_text())
    if digest(root/"manifest.json") != commit["manifest"]:
        raise ValueError("Draw changed")
    split = commit["split"]
    groups, regimes = {}, {}
    methods = None
    for regime,factors in REGIMES.items():
        for factor in factors:
            key = f"{split}/{regime}/{factor}"
            path = out/(key+".npz")
            if digest(path) != commit["files"][key]:
                raise ValueError("Predictions changed")
            with np.load(path) as f:
                arrays = dict(f)
            signatures = {k:len(v) if v.ndim==5 else 1 for k,v in arrays.items()}
            if methods is None:
                methods = signatures
            if methods != signatures:
                raise ValueError("Inconsistent methods or seeds")
            groups[key] = metrics(read(root,key,"inputs"), read(root,key,"truth"),
                                  read(root,key,"goals")["goals"],arrays)
        rows = [groups[f"{split}/{regime}/{factor}"] for factor in factors]
        def average(table, fields):
            return {k:float(np.mean([r[k] for r in table])) for k in fields}
        entry = average(rows,("informed","blind","utility_gap","decisions_gap_over_05",
                              "blind_error_floor_mm","action_endpoint_over_10cm"))
        entry["methods"] = {k:average([r["methods"][k] for r in rows],
                            ("utility","swapped","above_blind","mean_error_mm","matched_minus_swapped",
                             "effect_error_mm","action_changed")) for k in methods}
        regimes[regime] = entry
        print(regime,"blind",round(entry["blind"],4),"informed",round(entry["informed"],4),
              {k:round(v["utility"],4) for k,v in entry["methods"].items()})
    result = dict(regimes=regimes,groups=groups,forecasts=digest(out/"forecasts.json"))
    (out/"scores.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=OUT)
    parser.add_argument("--out",type=Path,default=OUT/"controls")
    parser.add_argument("--split",choices=["probe","test"],default="probe")
    parser.add_argument("--score-only",action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        forecasts(args.root,args.out,split=args.split)
    score(args.root,args.out)
