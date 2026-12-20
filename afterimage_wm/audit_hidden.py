"""Public-data positive control and private checks for the paired physics benchmark."""
import json
from pathlib import Path

import numpy as np

from .build_cascade import digest
from .build_hidden import OUT, observations, read
from .hidden_physics import BANDS, DT, NOMINAL, SOURCE, bounds, simulate
from .score_demo import value
from .score_hidden import forecasts, identify, score
from .suite_tasks import TASKS, utilities


def library(d, obs):
    """Privileged diagnostic. Knows all candidate equations and their fixed constants.

    Select a family by clip reconstruction alone. Never pass the group to this
    function. Dry friction yields constant speed decrement. In free flight under
    curl, successive displacement vectors rotate by omega * dt.
    """
    b, a = d["demo_bodies"], d["demo_actions"]
    i = np.arange(len(b))
    j = a[...,0].argmax(1)
    v = obs[i,j,0]-b[:,0,:2]
    w = obs[i,j,1].astype(float)-obs[i,j,0]
    dry = np.tile(NOMINAL,(len(i),1))
    dry[:,1] = 0.
    dry[:,3] = np.clip((np.linalg.norm(v,axis=-1)-np.linalg.norm(w,axis=-1))/DT**2,0,4)
    curl = np.tile(NOMINAL,(len(i),1))
    curl[:,4] = np.clip(np.arctan2(v[:,0]*w[:,1]-v[:,1]*w[:,0],(v*w).sum(1))/DT,-5,5)
    candidates = [identify(d,obs),dry,curl]
    errors = np.stack([((simulate(b,a,p)-obs)**2).mean((1,2,3)) for p in candidates])
    best = np.stack(candidates)[errors.argmin(0),i]
    return dict(library=simulate(d["bodies"],d["actions"],best))


def check_ranges(params, regime, factor):
    nominal = np.tile(NOMINAL,(len(params),1))
    if factor in SOURCE:
        j = SOURCE.index(factor)
        bands = {j:BANDS[regime][j]}
    elif factor=="combined":
        bands = dict(enumerate(BANDS["familiar"]))
    else:
        bands = {3 if factor=="dry" else 4:BANDS[factor]}
        if factor=="dry":
            nominal[:,1] = 0.
    for j,((a,b),(c,d)) in bands.items():
        x = params[:,j]
        assert (((a<=x)&(x<=b))|((c<=x)&(x<=d))).all()
        nominal[:,j] = x
    np.testing.assert_array_equal(nominal,params)


def audit(root=OUT):
    manifest = json.loads((root/"manifest.json").read_text())
    for key,sha in manifest["source"].items():
        assert digest(Path(__file__).with_name(key+".py"))==sha
    results, starts = {}, set()
    for key,count in manifest["pairs"].items():
        split,regime,factor = key.split("/")
        assert split not in ("train","dev") or regime=="familiar"
        d, obs = observations(root,key)
        truth = read(root,key,"truth")
        g = read(root,key,"goals")["goals"]
        t, p, xy = (truth[k] for k in ("twin","params","target"))
        idx = np.arange(len(t))
        assert len(t)==2*count and (t!=idx).all() and (t[t]==idx).all()
        take = idx<t
        for x in [*d.values(),g]:
            np.testing.assert_array_equal(x,x[t])
            assert np.isfinite(x).all()
        assert not d["scene"][:,6:].any()
        assert np.all(d["bodies"][:,0,8:10]==[1.,.70])
        check_ranges(p,regime,factor)
        for x in (d["bodies"][take], d["demo_bodies"][take]):
            for b in x:
                if b.tobytes() in starts:
                    raise ValueError("Repeated initial scene")
                starts.add(b.tobytes())
        start = np.linalg.norm(d["bodies"][:,0,:2]-d["demo_bodies"][:,0,:2],axis=-1)
        action = np.linalg.norm(d["actions"][:,:,None]-d["demo_actions"][:,None],axis=-1)
        assert start.min()>.04 and action.min()>.04
        np.testing.assert_array_equal(obs,simulate(d["demo_bodies"],d["demo_actions"],p))
        np.testing.assert_array_equal(xy,simulate(d["bodies"],d["actions"],p))
        lo, hi = bounds(d["bodies"])
        for x in (obs,xy):
            assert (x>=lo[:,None,None]-1e-6).all() and (x<=hi[:,None,None]+1e-6).all()
        demo_distance = np.linalg.norm(obs-obs[t],axis=-1)
        query_distance = np.linalg.norm(xy-xy[t],axis=-1)
        demo_min = demo_distance.max((1,2)).min()
        query_min = query_distance[:,:,-1].max(1).min()
        assert demo_min>.05 and query_min>.10, (key, demo_min, query_min)
        # Cross-check the optimized scorer against the original five reward functions.
        ref = np.zeros((*xy.shape[:-1],1,6),np.float32)
        ref[...,0,:2] = xy
        scores = value(xy[None],g,d["actions"])[0]
        np.testing.assert_allclose(scores,utilities(ref,d["scene"],d["actions"],g,TASKS),atol=1e-6)
        u = scores[take]
        v = scores[t[take]]
        gap = .5*(u.max(-1)+v.max(-1)-(u+v).max(-1))
        results[key] = dict(pairs=count, minimum_demo_peak_m=float(demo_min),
            minimum_max_endpoint_m=float(query_min), min_reset_m=float(start.min()),
            min_impulse_gap=float(action.min()), pairs_with_gap_over_05=int((gap.max((1,2))>.05).sum()),
            decisions_with_gap_over_05=int((gap>.05).sum()))
        if regime=="new_law":
            fine = simulate(d["bodies"],d["actions"],p,substeps=48)
            err = np.linalg.norm(fine-xy,axis=-1)
            results[key].update(fine_mean_mm=float(err.mean()*1000),
                                fine_p99_mm=float(np.quantile(err,.99)*1000))
        print(key,"minimum observed separation",round(float(demo_min),3),"minimum best endpoint",
              round(float(query_min),3),"decision-sensitive",results[key]["pairs_with_gap_over_05"],flush=True)
    info = dict(groups=results, unique_starts=len(starts), code=digest(Path(__file__)),
                manifest=digest(root/"manifest.json"))
    (root/"audit.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__ == "__main__":
    out = OUT/"library"
    if not (out/"forecasts.json").exists():
        forecasts(OUT,out,library)
    score(OUT,out)
    audit()
