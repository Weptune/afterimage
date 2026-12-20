"""Paired comparison, with independent scoring and world-level resampling."""
import json
from pathlib import Path
from statistics import median,mean

import numpy as np

from .evaluate_material_context import config,TRACKS,read,verify,sha,signatures
from .report_material import targets,actual,score

METHODS=("encoder","physics","encoder_noise","physics_noise")


def aggregate(group):
    names=sorted({q["world"] for q in group})
    result=dict(n=len(group),worlds=len(names),reachable=sum(q["reachable"] for q in group),
                grid=sum(q["grid"] for q in group))
    for method in METHODS:
        values=[q[method] for q in group]
        result[method]=dict(mae=np.mean([v["errors"] for v in values],axis=0).tolist(),
            joint=sum(max(v["errors"])<=.1 for v in values),
            endpoint=mean(v["mae"] for v in values),median_episode=median(v["mae"] for v in values),
            **{key:sum(v[key] for v in values) for key in ("within","hit","top3","grid_hits","grid_top3")})
    diff=[mean(q["encoder"]["mae"]-q["physics"]["mae"] for q in group if q["world"]==name)
          for name in names]
    bootstrap=np.random.default_rng(1234).choice(diff,(10000,len(diff))).mean(1)
    result.update(world_wins=sum(d<0 for d in diff),delta95=np.percentile(bootstrap,[2.5,97.5]).tolist(),
                  wins=sum(q["encoder"]["mae"]<q["physics"]["mae"] for q in group))
    return result


def main():
    out,_,panels=config()
    lock=verify()
    train=read(out/"train.json")
    p=read(out/"predictions.json")
    assert lock["archive_sha256"]==train["archive"] and train["solver"]==signatures()
    assert p["encoder"]==train["encoder_sha"]==sha((out/"encoder.pt").read_bytes())
    rows=[]
    for panel,folder in panels.items():
        private=read(folder/"private.json")
        assert private["inputHash"]==p["observations"][panel]==sha((folder/"observations.json").read_bytes())
        scenes=read(folder/"observations.json")["scenes"]
        pred=[r for r in p["records"] if r["panel"]==panel]
        for s,truth,record in zip(scenes,private["labels"],pred,strict=True):
            assert s["name"]==truth["name"]==record["name"]
            goals=np.vstack([s["goal"],targets(s)])
            for track in TRACKS:
                for i,(ref,output) in enumerate(zip(truth[track],record[track]["rows"],strict=True)):
                    path,valid=actual(ref)
                    success=(np.linalg.norm(path[:,:,None,:]-goals[None,None],axis=3).max(1)<=.14)&valid[:,None]
                    row=dict(world=s["name"],panel=panel,imported=not s["custom"],track=track,
                             index=i,truth=ref["pair"],reachable=bool(success[:,0].any()),
                             grid=int(success[:,1:].any(0).sum()))
                    for m in METHODS:
                        pair=output[m]["estimate"]
                        assert len(pair)==2 and all(0<=x<=1 for x in pair)
                        scores=score(output[m]["endpoints"],path,goals,success)
                        row[m]=dict(estimate=pair,errors=np.abs(np.subtract(pair,ref["pair"])).tolist(),**scores)
                    rows.append(row)
    count=28 if "confirm" in panels else 20
    assert len(rows)==count*8 and len(set(r["geometry"] for r in p["records"]))==count
    groups={"all":rows,"imported":[r for r in rows if r["imported"]]}
    for key in panels:
        groups[key]=[r for r in rows if r["panel"]==key]
    for key in TRACKS:
        groups[key]=[r for r in rows if r["track"]==key]
    summary={k:aggregate(v) for k,v in groups.items()}
    summary["timing"]=dict(cold_ms=p["cold_ms"],warm=p["latency_ms"],
        library_ms=median(r[t]["build_ms"] for r in p["records"] for t in TRACKS),
        cached_ms=median(v for r in p["records"] for t in TRACKS for v in r[t]["cached_ms"]),
        rollout_ms=median(e["encoder"]["rollout_ms"] for r in p["records"] for t in TRACKS for e in r[t]["rows"]))
    for k in groups:
        g=summary[k]
        print(k,g["n"],g["reachable"],g["world_wins"],np.round(g["delta95"],4))
        for m in METHODS:
            d=g[m]
            print(m,np.round(d["mae"],4),round(d["endpoint"],4),d["joint"],d["hit"],d["grid_hits"])
    print(summary["timing"])
    for name,value in (("summary",summary),("cases",rows)):
        (out/(name+".json")).write_text(json.dumps(value,allow_nan=False,indent=2 if name=="summary" else None)+"\n")
    template=Path(__file__).with_name("material_context_view.html")
    if template.exists():
        payload=json.dumps(dict(summary=summary,rows=rows),allow_nan=False).replace("<",r"\u003c")
        page=template.read_text(encoding="utf-8").replace("/*DATA*/",payload)
        if "confirm" in panels:
            page=page.replace('<option value="fresh">8 new terrains',
                  '<option value="confirm">8 final test terrains</option><option value="fresh">8 first test terrains')
            page=page.replace("All 20 worlds","All 28 worlds").replace('href="README.md"','href="../README.md"')
        (out/"compare.html").write_text(page.replace("56,034",format(train["params"],",")),encoding="utf-8")


if __name__=="__main__":
    main()
