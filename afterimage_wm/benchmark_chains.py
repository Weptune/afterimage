"""One planner per process. Score only live, multi-rate, relay-dependent solves."""
import argparse
import io
import json
import subprocess
from collections import Counter
from zipfile import ZipFile

import numpy as np
import torch

from .chain_planner import ChainPlanner
from .multibody import MultiBodyRollout,validate
from .freeze_delivery import DOC,ROOT,LOCAL,WEIGHT,verify,sha
from .fresh_eval import read,Server,clock,elapsed,public_scene
from .mesh_inputs import schedules
from .rigid_probe import read_public

OUT = DOC.parent/"afterimage-multibody"


def tasks(prefix=""):
    files = (prefix+"panel.json",) if prefix else ("panel.json","elastic-panel.json")
    rows = [r for f in files for r in read(OUT/f)["panel"]]
    assert len(set(r["key"] for r in rows))==len(rows)
    return sorted(rows,key=lambda r:(r["name"],r["n"]))


def load_model():
    model = MultiBodyRollout(width=416,depth=2)
    with ZipFile(LOCAL/"frozen.zip") as z:
        model.load_state_dict(torch.load(io.BytesIO(z.read(WEIGHT)),map_location="cpu",weights_only=True))
    assert sum(p.numel() for p in model.parameters())==5028328
    return model.eval().requires_grad_(False).cuda()


class Live(Server):
    def __init__(self):
        self.p = subprocess.Popen(["node","sandbox/pilot/unfamiliar/chain-verify.mjs"],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=ROOT,text=True,bufsize=1)


def check(row,case,order):
    assert sorted(order)==list(range(3553)) and 1<=row["tried"]<=64
    if not row["success"]:
        assert row["tried"]==64
        return
    success = row["success"]
    assert order[row["tried"]-1]==success["id"]
    checks = success["checks"]
    if case["goal"].get("requireMesh"):
        assert len(success["flatErrors"])==3 and min(success["flatErrors"])>=.22
    path = checks[0]["path"]
    assert path[0]==0 and path[-1]==1 and len(set(path))==len(path)>case["goal"]["links"]
    assert len(checks)==3 and success["removals"]==3*(len(path)-2)
    for c in checks:
        assert c["path"]==path and 0<=c["error"]<=case["goal"]["radius"]
        assert all(a<b for a,b in zip(c["ticks"],c["ticks"][1:]))


@torch.inference_mode()
def run(method,repeats,prefix=""):
    torch.set_num_threads(2)
    lock = verify()
    panel = tasks(prefix)
    init = clock()
    model,planner = None,None
    if method!="motion":
        if method!="planar":
            model = load_model()
        menu = schedules()[:,:,0,:].contiguous().cuda()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    init_ms = elapsed(init)
    setup,rows = [],[]
    server = None
    try:
        for name in dict.fromkeys(r["name"] for r in panel):
            cases = [r for r in panel if r["name"]==name]
            start = clock()
            if server is None:
                server = Live()
            server.call("open",name=name)
            solver = elapsed(start)
            states = {}
            if method!="motion":
                mesh = public_scene(name)[1]
                if planner is None:
                    planner = ChainPlanner(model,mesh,menu,method)
                else:
                    planner.replace_scene(mesh)
                for r in cases:
                    state = validate(read_public(r["public"]))
                    states[r["key"]] = state
                    if model is not None and method!="guarded":
                        planner.session.prepare(state)
                torch.cuda.synchronize()
            setup.append(dict(name=name,solver_ms=solver,total_ms=elapsed(start)))
            for rep in range(repeats):
                for r in cases:
                    goal = r["goal"]
                    key = r["key"]
                    start = clock()
                    order = None if planner is None else planner.rank(states[key],goal)
                    rank_ms = elapsed(start)
                    if method=="guarded":
                        live = server.call("run",bodies=r["bodies"],goal=goal,order=order[:4],limit=4)
                        if not live["success"]:
                            refine_start = clock()
                            previous = order
                            order = planner.rank(states[key],goal,refine=previous)
                            rank_ms += elapsed(refine_start)
                            assert set(previous[:64])==set(order[:64]) and order[:4]==previous[:4]
                            tail = server.call("run",bodies=r["bodies"],goal=goal,order=order[4:64])
                            for k in ("tried","calls","verifyMs"):
                                tail[k] += live[k]
                            live = tail
                    else:
                        live = server.call("run",bodies=r["bodies"],goal=goal,order=order)
                    total = elapsed(start)
                    if order is None:
                        order = server.call("order")
                    check(live,r,order)
                    rows.append(dict(key=key,n=r["n"],links=goal["links"],rep=rep,total_ms=total,
                        rank_ms=rank_ms+live.pop("rankMs"),order_sha=sha(np.array(order,"<u2").tobytes()),
                        top64=order[:64],**live))
            print(method,name,"complete",flush=True)
    finally:
        if server is not None:
            server.close()
    assert lock==verify() and tasks(prefix)==panel
    assert Counter(r["key"] for r in rows)==Counter(dict.fromkeys([r["key"] for r in panel],repeats))
    for case in panel:
        records = [r for r in rows if r["key"]==case["key"]]
        assert len({r["order_sha"] for r in records})==1
    hits = sum(bool(r["success"]) for r in rows)
    runtime = sum(r["total_ms"] for r in rows)
    scene_ms = sum(r["total_ms"] for r in setup)
    metrics = dict(solved=hits/repeats,goals=len(panel),warm_per_s=1000*hits/runtime,
                   with_setup_per_s=1000*hits/(runtime+scene_ms+init_ms),
                   mean_rank_ms=sum(r["rank_ms"] for r in rows)/len(rows),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated() if planner else 0)
    print(method,metrics,flush=True)
    return dict(method=method,metrics=metrics,repeats=repeats,checkpoint=lock["files"][WEIGHT] if model else None,
                init_ms=init_ms,setup=setup,rows=rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method",choices=["motion","planar","hybrid","neural","guarded"])
    parser.add_argument("--repeats",type=int,default=3)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--geometry",action="store_true")
    variant.add_argument("--moving",action="store_true")
    args = parser.parse_args()
    assert args.repeats>0
    prefix = "geometry-" if args.geometry else "moving-" if args.moving else ""
    result = run(args.method,args.repeats,prefix)
    (OUT/(prefix+args.method+".json")).write_text(json.dumps(result,indent=2)+"\n")

