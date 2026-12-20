"""Validate the 64-plan shortlist guarantee and pool times on matched queries."""
import json
from statistics import mean,median
from .freeze_delivery import DOC,verify,sha

OUT = DOC.parent/"afterimage-multibody"
METHODS = ("motion","planar","neural","hybrid","guarded")
GROUPS = ("","geometry-","moving-")


def read(file):
    return json.loads((OUT/file).read_bytes())


def aggregate(runs):
    first = [r for run in runs for r in run["rows"] if not r["rep"]]
    success = [r for r in first if r["success"]]
    ms = sum(r["total_ms"] for r in first)
    setup = sum(run["init_ms"]+sum(t["total_ms"] for t in run["setup"]) for run in runs)
    return dict(goals=len(first),solved=len(success),first_choice=sum(r["tried"]==1 for r in success),
                rank_ms=mean(r["rank_ms"] for r in first),median_query_ms=median(r["total_ms"] for r in first),
                setup_s=setup/1000,search_s=ms/1000,loaded_per_s=len(success)*1000/ms,
                total_per_s=len(success)*1000/(ms+setup),checks=sum(r["tried"] for r in first),
                peak_pytorch_mib=max(run["metrics"]["peak_allocated_bytes"] for run in runs)/2**20,
                misses=[r["key"] for r in first if not r["success"]])


def main():
    lock = verify()
    runs = {m:[read(g+m+".json") for g in GROUPS] for m in METHODS}
    results = {}
    for name,items in runs.items():
        results[name] = {"all":aggregate(items),**{g:aggregate([s]) for g,s in zip(("standard_and_elastic","geometry","moving"),items)}}
        for item in items:
            if item["checkpoint"]:
                assert item["checkpoint"]==lock["files"]["runs/mesh-response-v1/response.pt"]
            for row in item["rows"]:
                assert len(set(row["top64"]))==64
                if row["success"]:
                    assert row["top64"][row["tried"]-1]==row["success"]["id"]
        print(name,results[name]["all"])
    index = {m:{r["key"]:r for item in items for r in item["rows"] if not r["rep"]} for m,items in runs.items()}
    assert all(set(i)==set(index["motion"]) for i in index.values())
    guarded = index["guarded"]
    for k,r in guarded.items():
        p = index["planar"][k]
        assert set(r["top64"])==set(p["top64"]) and r["top64"][:4]==p["top64"][:4]
        assert bool(r["success"])==bool(p["success"])
    comparison = dict(network_queries=sum(r["tried"]>4 for r in guarded.values()),
                      fewer_checks=sum(r["tried"]<index["planar"][k]["tried"] for k,r in guarded.items()),
                      more_checks=sum(r["tried"]>index["planar"][k]["tried"] for k,r in guarded.items()))
    print(comparison)
    evidence = dict(checkpoint=lock["files"]["runs/mesh-response-v1/response.pt"],
                    results=results,guarded_vs_planar=comparison,
                    panels={g or "standard":sha((OUT/(g+"panel.json")).read_bytes()) for g in GROUPS+("elastic-",)})
    (OUT/"summary.json").write_text(json.dumps(evidence,indent=2)+"\n")


if __name__=="__main__":
    main()

