"""Full-menu fallback, charged for all setup, inference, verification and misses."""
import argparse
import json
from statistics import median
import torch

from .assess_triangle_contact import OUT
from .benchmark_chains import (Live, clock, elapsed, check, load_model, public_scene,
                               read_public, schedules, tasks, verify, WEIGHT)
from .contact_planner import ContactPlanner


@torch.inference_mode()
def run(mode,attempts,shortlist,holdout):
    torch.set_num_threads(2)
    lock=verify()
    if holdout:
        cases=[c for p in ("","elastic-","moving-","geometry-")
               for c in json.loads((OUT/"holdout"/(p+"panel.json")).read_bytes())["panel"]]
    else:
        cases=tasks()+tasks("moving-")+tasks("geometry-")
    cases=sorted(cases,key=lambda c:(c["name"],c["key"]))
    start=clock()
    model=load_model() if mode=="learned" else None
    menu=schedules()[:,:,0].contiguous().cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    server=Live()
    planner=None
    rows,setup=[],[]
    init=elapsed(start)
    try:
        for name in sorted(set(c["name"] for c in cases)):
            start=clock()
            server.call("open",name=name)
            mesh=public_scene(name)[1]
            if planner is None:
                planner=ContactPlanner(model,mesh,menu)
            else:
                planner.replace_scene(mesh)
            torch.cuda.synchronize()
            setup.append(dict(name=name,ms=elapsed(start)))
            for c in cases:
                if c["name"]!=name:
                    continue
                start=clock()
                state=read_public(c["public"])
                goal=c["goal"]
                order=planner.rank(state,goal)
                coarse=elapsed(start)
                limit=64 if mode=="planar" else attempts
                row=server.call("run",bodies=c["bodies"],goal=goal,order=order[:limit],limit=limit)
                refine=0.
                small=0.
                if not row["success"] and limit<64 and shortlist:
                    then=clock()
                    prefix=planner.refine(state,goal,order[:limit],order[limit:limit+shortlist])
                    used=set(prefix)
                    order=prefix+[i for i in order if i not in used]
                    small=elapsed(then)
                    tail=server.call("run",bodies=c["bodies"],goal=goal,order=order[limit:limit+4],limit=4)
                    limit+=4
                    for k in ("tried","calls","verifyMs"):
                        tail[k]+=row[k]
                    row=tail
                if not row["success"] and limit<64:
                    then=clock()
                    order=planner.refine(state,goal,order[:limit])
                    refine=elapsed(then)
                    tail=server.call("run",bodies=c["bodies"],goal=goal,order=order[limit:64],limit=64-limit)
                    for k in ("tried","calls","verifyMs"):
                        tail[k]+=row[k]
                    row=tail
                total=elapsed(start)
                check(row,c,order)
                rows.append(dict(key=c["key"],ms=total,coarse_ms=coarse,refine_ms=refine,shortlist_ms=small,
                                 top64=order[:64],**row))
            print(mode,name,len(rows),flush=True)
    finally:
        server.close()
    assert len(rows)==len(cases)>0 and verify()==lock
    hits=sum(bool(r["success"]) for r in rows)
    ms=sum(r["ms"] for r in rows)
    overhead=init+sum(q["ms"] for q in setup)
    summary=dict(solved=hits,goals=len(rows),tried=sum(r["tried"] for r in rows),
                 shortlist_calls=sum(r["shortlist_ms"]>0 for r in rows),
                 fallback=sum(r["refine_ms"]>0 for r in rows),setup_ms=overhead,
                 median_ms=median(r["ms"] for r in rows),warm_per_s=1000*hits/ms,
                 with_setup_per_s=1000*hits/(ms+overhead),peak_bytes=torch.cuda.max_memory_allocated())
    print(mode,summary,flush=True)
    return dict(method=mode,first_attempts=attempts,shortlist=shortlist,holdout=holdout,
                checkpoint=lock["files"][WEIGHT] if model else None,
                device=torch.cuda.get_device_name(),init_ms=init,setup=setup,summary=summary,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["planar","material","learned"])
    p.add_argument("--attempts",type=int,default=4)
    p.add_argument("--label",default="1")
    p.add_argument("--shortlist",type=int,default=128)
    p.add_argument("--holdout",action="store_true")
    args=p.parse_args()
    assert 1<=args.attempts<=60 and (args.shortlist==0 or 4<=args.shortlist<=3553-args.attempts)
    data=run(args.mode,args.attempts,args.shortlist,args.holdout)
    OUT.mkdir(exist_ok=True)
    name=("new-" if args.holdout else "original-")+args.mode+"-"+args.label+".json"
    (OUT/name).write_text(json.dumps(data,allow_nan=False)+"\n")

