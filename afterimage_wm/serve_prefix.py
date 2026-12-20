"""Secondary timing: one loaded planner serving consecutive requests, fixed cap 64."""
import json
import torch

from .freeze_delivery import LOCAL
from .profile_delivery import load, clock, public_scene, OUT, DOC, MeshSession, verify
from .prefix_session import PrefixSession
from .fresh_eval import Server, measure, read
from .fresh_report import summarize
from .check_prefix import summary


@torch.inference_mode()
def run(server):
    model,commands = load()
    panel = read(DOC/"panel.json")
    goals = [(r["name"],r["j"],g) for r in panel for g in r["goals"]]
    methods = ["reference","pair","analytic"]
    setup,rows = [],[]
    # Separate sessions and separate runs of consecutive 64-attempt queries.
    # Rotate which method runs first per world. No timing gaps or continuations.
    for i,name in enumerate(dict.fromkeys(x[0] for x in goals)):
        group = [(idx,j,goal) for idx,(n,j,goal) in enumerate(goals) if n==name]
        shift = i%3
        for method in methods[shift:]+methods[:shift]:
            start = clock()
            server.call("open",name=name)
            session = None
            states = [None]*4
            if method!="analytic":
                states,mesh = public_scene(name)
                session = (MeshSession(model,states[0],mesh) if method=="reference" else
                           PrefixSession(model,states[0],mesh,commands))
                torch.cuda.synchronize()
            setup.append(dict(world=name,method=method,ms=1000*(clock()-start)))
            for rep in range(1,4):
                for idx,j,goal in group:
                    row,_ = measure(server,"analytic" if method=="analytic" else "response",idx,j,goal,
                                    rep,session,states[j],commands)
                    row.update(method=method,repeat=rep-1,world=name)
                    rows.append(row)
            del session
        print(name,"done",flush=True)
    (LOCAL/"consecutive-raw.json").write_text(json.dumps(dict(setup=setup,rows=rows)))
    differences = []
    # Compare to original capped outcomes only after timing.
    source = {(x["idx"],x["method"]):x for x in read(DOC/"results.json")["rows"] if x["repeat"]==1}
    for row in rows:
        ref = source[row["idx"],"analytic" if row["method"]=="analytic" else "response"]
        if row["success"]!=ref["success"]:
            differences.append(dict(idx=row["idx"],method=row["method"],repeat=row["repeat"],
                                    old=ref["success"],live=row["success"]))
        # Reordering requests changes the sequence of world reuse. Preserve every
        # raw distance difference above, but require identical live decisions.
        assert bool(row["success"]) == bool(ref["success"])
        if row["success"]:
            for key in ("rank","plan"):
                assert row["success"][key] == ref["success"][key]
            assert len(row["success"]["errors"])==3 and max(row["success"]["errors"])<=.14
        for key in ("order_sha","tried","calls64"):
            assert row[key]==ref[key],(row["idx"],row["method"],key)
    assert len(rows)==len(goals)*9
    metrics = {}
    for method in methods:
        subset = [x for x in rows if x["method"]==method]
        metric = summarize(subset,"64")
        metric["rank"] = summary([x["rank_ms"] for x in subset])
        metric["setup_ms"] = sum(x["ms"] for x in setup if x["method"]==method)
        metrics[method] = metric
        print(method,metric)
    return dict(metrics=metrics,setup=setup,rows=rows,differences=differences)


if __name__=="__main__":
    server = Server()
    try:
        result = run(server)
    finally:
        server.close()
    verify()
    OUT.mkdir(exist_ok=True)
    (OUT/"consecutive.json").write_text(json.dumps(result,indent=2)+"\n")


