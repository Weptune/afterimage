"""Paired intervals and integrity checks for the first frozen hidden-physics run."""
import json
from pathlib import Path

import numpy as np

from .build_cascade import digest
from .build_hidden import OUT as DATA, read
from .hidden_physics import REGIMES
from .score_demo import contrast, value
from .score_suite import choose

RUN = Path("runs/hidden-first-paired")
ROOT, PRED = RUN/"draw", RUN/"predictions"


def pair_rows(d, t, goals, paths, stats):
    twin, xy, actions = t["twin"], t["target"], d["actions"]
    first = np.where(np.arange(len(twin))<twin)[0]
    second = twin[first]
    for x in [*d.values(),goals]:
        np.testing.assert_array_equal(x,x[twin])
    u = value(xy[None],goals,actions)[0]
    common = (.5*(u[first]+u[second])).max(-1)
    rows = {"ceiling":common.mean((1,2))[None]}
    ids = {}
    numerical = {}
    for name,p in paths.items():
        if p.ndim==4:
            p = p[None]
        if name.endswith("_blind"):
            numerical[name] = float(np.max(abs(p-p[:,twin])))
            np.testing.assert_allclose(p,p[:,twin],atol=1e-6,rtol=0)
        picks = choose(value(p,goals,actions),actions)[...,0]
        ids[name] = picks.astype(np.uint8)
        # Independently index the simulator payoff arrays.
        layout,task,goal = np.indices(u.shape[:-1])
        matched = u[layout,task,goal,picks]
        swapped = u[layout,task,goal,picks[:,twin]]
        def reduce(x):
            return .5*(x[:,first]+x[:,second]).mean((2,3))
        rows[name] = reduce(matched)
        rows[name+"_swap"] = reduce(swapped)
        np.testing.assert_allclose(rows[name].mean(1),stats["methods"][name]["per_seed"],atol=1e-10)
        np.testing.assert_allclose(rows[name+"_swap"].mean(),stats["methods"][name]["swapped"],atol=1e-10)
        if name.endswith("_blind"):
            np.testing.assert_array_equal(picks,picks[:,twin])
            assert (rows[name]<=rows["ceiling"]+1e-9).all()
    return rows,ids,numerical


def comparisons():
    for m in ("direct","rollout"):
        for b in ("ceiling",m+"_blind",m+"_swap","replay","source_id"):
            yield m,b
    yield "rollout","direct"


def analyze():
    scores = json.loads((PRED/"scores.json").read_text())
    frozen = json.loads((PRED/"frozen.json").read_text())
    assert frozen["forecasts"]==scores["forecasts"]==digest(PRED/"forecasts.json")
    assert frozen["lock"]==digest(RUN/"locked.json")
    commit = json.loads((PRED/"forecasts.json").read_text())
    assert commit["manifest"]==digest(ROOT/"manifest.json")
    seen = set()
    for key in json.loads((DATA/"manifest.json").read_text())["pairs"]:
        d = read(DATA,key,"inputs")
        for k in ("bodies","demo_bodies"):
            seen.update(x.tobytes() for x in d[k])
    source_starts = len(seen)
    analysis,chosen,rounding = {},{},{}
    for regime,factors in REGIMES.items():
        table = {}
        for factor in factors:
            key = f"test/{regime}/{factor}"
            path = PRED/(key+".npz")
            assert digest(path)==commit["files"][key]
            d, t, goals = [read(ROOT,key,k) for k in ("inputs","truth","goals")]
            first = np.arange(len(t["twin"]))<t["twin"]
            for name in ("bodies","demo_bodies"):
                for x in d[name][first]:
                    assert x.tobytes() not in seen
                    seen.add(x.tobytes())
            with np.load(path) as f:
                rows,ids,err = pair_rows(d,t,goals["goals"],f,scores["groups"][key])
            table[factor] = rows
            rounding[key] = err
            for name,arr in ids.items():
                chosen[key+"/"+name] = arr
            for name,arr in rows.items():
                chosen[key+"/utility_"+name] = arr
        analysis[regime] = {}
        for left,right in comparisons():
            ci = contrast(table,left,right)
            for factor,row in table.items():
                ci["worlds"][factor]["per_seed"] = (row[left]-row[right]).mean(1).tolist()
            analysis[regime][left+"_minus_"+right] = ci
            print(regime,left,right,round(ci["gain"],5),np.round(ci["ci"],5),flush=True)
    np.savez_compressed(PRED/"decisions.npz",**chosen)
    result = dict(comparisons=analysis,blind_max_difference_m=rounding,
                  previous_starts=source_starts,test_starts=len(seen)-source_starts,
                  scores=digest(PRED/"scores.json"),decisions=digest(PRED/"decisions.npz"))
    (PRED/"intervals.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    analyze()
