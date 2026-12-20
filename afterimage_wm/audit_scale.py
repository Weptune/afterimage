"""Exercise the scaling generator and compare full physical examples without training."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .build_cascade import digest
from .build_scale import (BLOCK, Bank, assignments, base_block, block, render)
from .scale_physics import BANDS, LAWS
from .scaling_plan import (DOC, DIVERSITIES, FAMILIES, PANELS, SEEDS, VOLUMES,
                           audit, jobs)
from .score_demo import value


def paired_distance(x):
    return np.linalg.norm(x[::2]-x[1::2],axis=-1)


def gaps(chunk):
    xy = chunk["truth"]["target"]
    u = value(xy[None],chunk["goals"]["goals"],chunk["inputs"]["actions"])[0]
    a,b = u[::2],u[1::2]
    return .5*(a.max(-1)+b.max(-1)-(a+b).max(-1))


def calibration():
    results = {}
    bases = [base_block(SEEDS[0],"calibration",i) for i in range(VOLUMES[0]//BLOCK)]
    for name in LAWS:
        rows = []
        for base in bases:
            chunk = render(base,[name]*BLOCK)
            tr = chunk["truth"]
            xy = tr["target"]
            clips = chunk["clips"]["observed"]
            fine = render(base,[name]*BLOCK,substeps=48)
            error = np.linalg.norm(fine["truth"]["target"]-xy,axis=-1)*1000
            rows.append(dict(error=error,gap=gaps(chunk),speed=np.linalg.norm(
                xy[:,:,0]-chunk["inputs"]["bodies"][:,0,None,:2],axis=-1)/.05,
                support=tr["support_hit"],query=tr["query_hit"],
                demo_max=paired_distance(clips).max((1,2)),
                endpoint_max=paired_distance(xy)[:,:,-1].max(1),
                endpoint=paired_distance(xy)[:,:,-1]))
        z = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        assert z["demo_max"].min()>.05 and z["endpoint_max"].min()>.1
        assert z["gap"].mean()>.01
        if name in FAMILIES[2]:
            assert z["support"].any(1).all()
        if z["error"].mean()>1 or np.quantile(z["error"],.99)>5:
            raise ValueError("Refine integrator for "+name)
        results[name] = dict(pairs=len(z["gap"]),mean_speed_m_s=float(z["speed"].mean()),
            query_contact=float(z["query"].mean()),support_contact=float(z["support"].mean()),
            demo_min_peak_m=float(z["demo_max"].min()),min_best_endpoint_m=float(z["endpoint_max"].min()),
            mean_endpoint_delta_m=float(z["endpoint"].mean()),common_action_gap=float(z["gap"].mean()),
            fraction_pairs_any_gap_gt_05=float((z["gap"].max((1,2))>.05).mean()),
            finer_mean_mm=float(z["error"].mean()),finer_p99_mm=float(np.quantile(z["error"],.99)),
            finer_max_mm=float(z["error"].max()))
        print(name,round(results[name]["common_action_gap"],4),flush=True)
    return results


def verify_public(chunk,base):
    for k,x in {**chunk["inputs"],**chunk["goals"]}.items():
        original = base[1] if k=="goals" else base[0][k]
        assert np.array_equal(x[::2],original) and np.array_equal(x[1::2],original)


def check_block(seed,index,seen,checksum):
    """Render every D and P independently, then reassemble by law, pair and side."""
    base = base_block(seed,"train",index)
    d = base[0]
    assert not d["scene"][:,6:].any()
    assert np.linalg.norm(d["bodies"][:,0,:2]-d["demo_bodies"][:,0,:2],axis=-1).min()>.04
    assert np.linalg.norm(d["actions"][:,:,None]-d["demo_actions"][:,None],axis=-1).min()>.04
    for x in (d["bodies"],d["demo_bodies"]):
        for b in x:
            key = hashlib.sha256(b.tobytes()).digest()
            if key in seen:
                raise ValueError("Duplicate start")
            seen.add(key)
    ref = {}
    minima = [np.inf,np.inf]
    for diversity in DIVERSITIES:
        covered = np.zeros((BLOCK,4),bool)
        for panel in PANELS:
            spec = Bank(max(VOLUMES),diversity,panel,seed)
            chunk = block(spec,index)
            verify_public(chunk,base)
            laws = assignments(spec,index)
            cols = np.asarray([FAMILIES[i%3].index(law) for i,law in enumerate(laws)])
            covered[np.arange(BLOCK),cols] = True
            tr = chunk["truth"]
            assert np.array_equal(tr["law"],np.repeat(laws,2))
            values = {**tr,**chunk["clips"]}
            if diversity==3:
                assert (cols==panel).all()
                ref[panel] = values
                checksum.update(np.ascontiguousarray(tr["target"]).tobytes())
                minima[0] = min(minima[0],paired_distance(values["observed"]).max((1,2)).min())
                minima[1] = min(minima[1],paired_distance(tr["target"])[:,:,-1].max(1).min())
            else:
                # Every single output, including contact flags and a randomized
                # coefficient, must match an already generated D=3 twin exactly.
                for col in np.unique(cols):
                    rows = np.repeat(cols==col,2)
                    for k,x in values.items():
                        if not np.array_equal(x[rows],ref[col][k][rows]):
                            raise ValueError((seed,index,diversity,panel,k,"mismatch"))
        assert covered.all()
    assert minima[0]>.05 and minima[1]>.10, (seed,index,minima)
    return minima


def run():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this audit")
    start = time.perf_counter()
    matrix = list(jobs())
    audit(matrix)
    cal = calibration()
    seen = set()
    for seed in SEEDS:
        for split in ("dev","calibration"):
            for j in range(max(VOLUMES)//BLOCK):
                d = base_block(seed,split,j)[0]
                for k in ("bodies","demo_bodies"):
                    for b in d[k]:
                        key = hashlib.sha256(b.tobytes()).digest()
                        assert key not in seen
                        seen.add(key)
    fingerprints = {}
    min_gap = []
    for seed in SEEDS:
        checksum = hashlib.sha256()
        for j in range(max(VOLUMES)//BLOCK):
            min_gap.append(check_block(seed,j,seen,checksum))
            if (j+1)*BLOCK in VOLUMES:
                fingerprints[f"{seed}/{(j+1)*BLOCK}"] = checksum.hexdigest()
                print("Checked",seed,(j+1)*BLOCK,"pairs per panel",flush=True)
    unique = len(SEEDS)*max(VOLUMES)*len(PANELS)
    summary = dict(bands=BANDS,calibration=cal,source={k:digest(Path(__file__).with_name(k+".py"))
        for k in ("scale_physics","build_scale","audit_scale","scaling_plan","hidden_physics","score_demo")},
        numpy=np.__version__,matrix_runs=len(matrix),unique_starts=len(seen),
        unique_train_pairs_across_panels=unique,rendered_pair_instances=unique*len(DIVERSITIES),
        unique_train_queries=unique*2*25,min_demo_peak_m=float(np.min(min_gap,axis=0)[0]),
        min_best_endpoint_m=float(np.min(min_gap,axis=0)[1]),prefix_sha256=fingerprints,
        seconds=time.perf_counter()-start)
    DOC.mkdir(exist_ok=True,parents=True)
    (DOC/"generator-audit.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("Matched all panels at all levels in",round(summary["seconds"],1),"seconds")


if __name__=="__main__":
    run()
