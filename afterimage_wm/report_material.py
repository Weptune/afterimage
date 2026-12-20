"""Score sealed material predictions against independent 120/240/480 Hz simulations."""
import json
from pathlib import Path
from statistics import mean,median
import numpy as np

from .unknown_material import DATA,OUT,TRACKS,METHODS,read,sha,verify,WEIGHT,PRIOR

norm=np.linalg.norm
VARIANTS=("prior","demo","wrong","cross","oracle")


def targets(scene):
    # Exploratory goals at a fixed, material-independent grid around the target.
    start=np.asarray(scene["query"][1])
    return start+np.asarray([[x/10,0,z/10] for x in range(-20,21) for z in range(-20,21)
                             if 9<=x*x+z*z<=400])


def actual(episode):
    truth=np.array([[q["end"] for q in action] for action in episode["outcomes"]])
    valid=np.array([all(q["path"]==[0,2,1] and q["ticks"][0]<q["ticks"][1] for q in action)
                    for action in episode["outcomes"]])
    assert truth.shape==(18,3,3) and np.isfinite(truth).all()
    return truth,valid


def score(prediction,truth,goals,success):
    pred=np.array(prediction)
    assert pred.shape==(18,3) and np.isfinite(pred).all()
    distances=norm(pred[:,None]-goals[None],axis=2)
    order=distances.argsort(axis=0,kind="stable")
    win=np.take_along_axis(success,order,axis=0)
    first=int(order[0,0])
    errors=norm(pred-truth[:,0],axis=1)
    return dict(mae=float(errors.mean()),median=float(np.median(errors)),
                within=int((errors<=.14).sum()),first=first,hit=bool(win[0,0]),
                top3=bool(win[:3,0].any()),grid_hits=int(win[0,1:].sum()),
                grid_top3=int(win[:3,1:].any(0).sum()))


def evaluate(scene,forecasts,labels,controls,track):
    clips=scene["clips"][track]
    assert len(clips)==4 and len(set(map(str,clips)))==4
    truth=[actual(ep) for ep in labels[track]]
    pairs=np.array([ep["pair"] for ep in labels[track]])
    assert len(set(map(tuple,pairs)))==4 and all(len(set(col))==2 for col in pairs.T)
    goals=np.vstack([scene["goal"],targets(scene)])
    rows=[]
    for i,(path,valid) in enumerate(truth):
        diff=pairs!=pairs[i]
        wrong=int(np.flatnonzero(diff.all(1)).item())
        success=(norm(path[:,:,None,:]-goals[None,None],axis=3).max(1)<=.14)&valid[:,None]
        row=dict(name=scene["name"],custom=scene["custom"],track=track,index=i,
                 truth=pairs[i].tolist(),demo_hit=labels[track][i]["demoHit"],
                 reachable=bool(success[:,0].any()),grid_count=int(success[:,1:].any(0).sum()),
                 valid=int(valid.sum()),reference=path[:,0].tolist())
        # Matched single-property interventions, with identical geometry and actions.
        for j,k in enumerate(("friction","bounce")):
            alt=int(np.flatnonzero(diff[:,j]&~diff[:,1-j]).item())
            row[k+"_effect"]=float(norm(path[:,0]-truth[alt][0][:,0],axis=1).mean())
        for method in METHODS:
            bank=forecasts[method][track]
            e=bank["episodes"][i]
            est=np.array(e["estimate"])
            changes=controls[method][track][i]
            predictions=dict(prior=bank["prior"],demo=e["endpoints"],
                 wrong=bank["episodes"][wrong]["endpoints"],**changes)
            error=np.abs(est-pairs[i])
            row[method]=dict(estimate=est.tolist(),mae=error.tolist(),seconds=bank["library_ms"]/1000,
                demo_rmse=e["demo_rmse"],endpoints=e["endpoints"],
                results={k:score(predictions[k],path,goals,success) for k in VARIANTS})
        rows.append(row)
    return rows


def aggregate(rows):
    count=len(rows)
    total=sum(r["grid_count"] for r in rows)
    agg=dict(n=count,reachable=sum(r["reachable"] for r in rows),grid_count=total,
             clips_with_strike=sum(r["demo_hit"] for r in rows),
             friction_effect=mean(r["friction_effect"] for r in rows),
             bounce_effect=mean(r["bounce_effect"] for r in rows),
             prior_mae=np.mean([np.abs(np.array(r["truth"])-PRIOR) for r in rows],axis=0).tolist())
    for method in METHODS:
        m=[r[method] for r in rows]
        d=dict(mae=np.mean([r["mae"] for r in m],axis=0).tolist(),
               joint_10=sum(max(r["mae"])<=.1 for r in m),
               library_seconds=median(r["seconds"] for r in m),
               demo_rmse=median(r["demo_rmse"] for r in m),
               signed_bias=np.mean([np.subtract(q[method]["estimate"],q["truth"]) for q in rows],axis=0).tolist(),
               own_estimate_beats_true=sum(q["results"]["demo"]["mae"]<q["results"]["oracle"]["mae"] for q in m))
        for k in VARIANTS:
            results=[r["results"][k] for r in m]
            d[k]=dict(mean=mean(r["mae"] for r in results),
                      median_episode=median(r["mae"] for r in results),
                      within=sum(r["within"] for r in results),
                      success=sum(r["hit"] for r in results),
                      top3=sum(r["top3"] for r in results),
                      grid_hits=sum(r["grid_hits"] for r in results),
                      grid_top3=sum(r["grid_top3"] for r in results))
        d["better_than_prior"]=sum(r["results"]["demo"]["mae"]<r["results"]["prior"]["mae"] for r in m)
        d["better_than_wrong"]=sum(r["results"]["demo"]["mae"]<r["results"]["wrong"]["mae"] for r in m)
        agg[method]=d
    agg["frozen_wins"]=sum(r["frozen"]["results"]["demo"]["mae"]<r["physics"]["results"]["demo"]["mae"] for r in rows)
    agg["frozen_world_wins"]=sum(mean(q["frozen"]["results"]["demo"]["mae"]-q["physics"]["results"]["demo"]["mae"]
        for q in rows if q["name"]==name)<0 for name in set(r["name"] for r in rows))
    return agg


def main():
    lock=verify()
    inputs=read(DATA/"observations.json")
    truth=read(DATA/"private.json")
    preds=read(OUT/"predictions.json")
    controls=read(OUT/"controls.json")
    assert sha((OUT/"predictions.json").read_bytes())==controls["predictionsHash"]
    assert preds["inputHash"]==truth["inputHash"]==sha((DATA/"observations.json").read_bytes())
    assert preds["checkpoint"]==lock["files"][WEIGHT]
    rows=[]
    for scene,pr,lab,c in zip(inputs["scenes"],preds["rows"],truth["labels"],controls["rows"],strict=True):
        assert scene["name"]==lab["name"]==pr["name"]==c["name"]
        for track in TRACKS:
            rows.extend(evaluate(scene,pr,lab,c,track))
    assert len(rows)==96
    groups={"all":rows,"imported":[r for r in rows if not r["custom"]],
            "new_mesh":[r for r in rows if r["custom"]]}
    groups.update({t:[r for r in rows if r["track"]==t] for t in TRACKS})
    summary={k:aggregate(v) for k,v in groups.items()}
    for k,d in summary.items():
        print(k,d["n"],d["reachable"],d["grid_count"],d["frozen_wins"])
        for m in METHODS:
            a=d[m]
            print(m,np.round(a["mae"],3),a["joint_10"],[round(a[t]["mean"],4) for t in VARIANTS],
                  a["demo"]["success"],a["demo"]["grid_hits"],round(a["library_seconds"],2))
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    (OUT/"cases.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
    (OUT/"observations.json").write_bytes((DATA/"observations.json").read_bytes())
    template=Path(__file__).with_name("material_view.html")
    if template.exists():
        data=json.dumps(dict(rows=rows,summary=summary,scenes=inputs["scenes"]),allow_nan=False)
        (OUT/"inspect.html").write_text(template.read_text(encoding="utf-8").replace("/*DATA*/",data.replace("<",r"\u003c")),encoding="utf-8")


if __name__=="__main__":
    main()
