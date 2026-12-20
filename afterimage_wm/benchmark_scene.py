"""Live 64-attempt benchmark. Use a separate process per planner and workload."""
import argparse
import json
import torch

from .freeze_delivery import DOC, verify
from .fresh_eval import Server, read, measure, elapsed, clock, public_scene
from .profile_delivery import load
from .profile_setup import OUT
from .prefix_session import PrefixSession
from .scene_session import SceneSession


def requests(mode):
    panel = read(DOC/"panel.json")
    goals = [(r["name"],r["j"],g) for r in panel for g in r["goals"]]
    by_world = {}
    for idx,(name,j,goal) in enumerate(goals):
        by_world.setdefault(name,[]).append((idx,j,goal))
    if mode=="group":
        return [(name,group,3) for name,group in by_world.items()]
    # Round-robin to change geometry on every request, preserving every goal.
    return [(name,[group[i]],1) for i in range(max(map(len,by_world.values())))
            for name,group in by_world.items() if i<len(group)]


def metrics(result, passes):
    rows = [r for r in result["rows"] if r["repeat"]<passes]
    solved = sum(r["success"] is not None for r in rows)
    setup = sum(r["total_ms"] for r in result["setup"])
    runtime = sum(r["ms64"] for r in rows)
    boot = result["model_ms"]
    return dict(queries=len(rows),solved=solved,scene_ms=setup,search_ms=runtime,
                mean_rank_ms=sum(r["rank_ms"] for r in rows)/len(rows),
                solves_per_s=1000*solved/(setup+runtime),
                with_model_per_s=1000*solved/(boot+setup+runtime),
                first_query_ms=boot+result["setup"][0]["total_ms"]+rows[0]["ms64"])


def audit(result):
    previous = {(x["idx"],x["method"]):x for x in read(DOC/"results.json")["rows"] if x["repeat"]==1}
    for row in result["rows"]:
        expected = previous[row["idx"],row["method"]]
        for k in ("order_sha","tried","calls64"):
            assert row[k]==expected[k],(row["idx"],k,row[k],expected[k])
        assert bool(row["success"])==bool(expected["success"])
        if row["success"]:
            win = row["success"]
            assert all(win[k]==expected["success"][k] for k in ("plan","rank"))
            assert len(win["errors"])==3 and all(0<=e<=.14 for e in win["errors"])


@torch.inference_mode()
def run(method,mode):
    torch.set_num_threads(2)
    lock = verify()
    groups = requests(mode)
    neural = method!="analytic"
    model_ms = 0.
    commands = range(lock["protocol"]["candidates"])  # Analytic ranking runs in JS.
    if neural:
        start = clock()
        model,commands = load()
        torch.cuda.synchronize()
        model_ms = elapsed(start)
        torch.cuda.reset_peak_memory_stats()
    setup,rows = [],[]
    session = None
    server = None
    try:
        for name,group,repeats in groups:
            start = clock()
            if server is None:
                server = Server()
            server.call("open",name=name)
            solver_ms = elapsed(start)
            public_ms = 0.
            states = [None]*4
            if neural:
                t = clock()
                states,mesh = public_scene(name)
                public_ms = elapsed(t)
                if method=="prefix":
                    session = None
                    session = PrefixSession(model,states[0],mesh,commands)
                elif session is None:
                    session = SceneSession(model,states[0],mesh,commands)
                else:
                    session.replace_scene(mesh)
                torch.cuda.synchronize()
            total = elapsed(start)
            setup.append(dict(world=name,solver_ms=solver_ms,public_ms=public_ms,
                            session_ms=total-solver_ms-public_ms,total_ms=total))
            for rep in range(repeats):
                for idx,j,goal in group:
                    row,_ = measure(server,"response" if neural else "analytic",idx,j,goal,
                                    rep+1,session,states[j],commands)
                    row.update(world=name,repeat=rep)
                    rows.append(row)
            if mode=="group":
                print(method,name,round(total,1),"ms setup",flush=True)
    finally:
        if server is not None:
            server.close()
    verify()
    result = dict(method=method,mode=mode,model_ms=model_ms,setup=setup,rows=rows,
                  peak_bytes=torch.cuda.max_memory_allocated() if neural else None)
    result["all"] = metrics(result,3 if mode=="group" else 1)
    result["one_pass"] = metrics(result,1)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method",choices=["analytic","prefix","reuse"])
    parser.add_argument("mode",choices=["group","switch"])
    parser.add_argument("--trial",type=int,choices=[1,2,3],default=1)
    args = parser.parse_args()
    result = run(args.method,args.mode)
    audit(result)
    OUT.mkdir(exist_ok=True)
    suffix = "" if args.trial==1 else f"-{args.trial}"
    (OUT/f"{args.method}-{args.mode}{suffix}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(args.method,args.mode,result["all"],flush=True)


