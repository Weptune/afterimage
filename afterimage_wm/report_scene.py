"""Pool successes and seconds across fresh-process trials. No model execution."""
from collections import Counter
import json
from statistics import mean

from .freeze_delivery import DOC, verify

OUT = DOC.parent/"afterimage-scene-setup"


def read(file):
    return json.loads((OUT/file).read_bytes())


def pool(method,mode,trials,part="all"):
    runs = [read(f"{method}-{mode}{suffix}.json") for suffix in ("","-2","-3")[:trials]]
    expected = 3 if mode=="group" else 1
    for run in runs:
        assert run["mode"]==mode and run["method"]==method
        assert Counter(r["idx"] for r in run["rows"])==Counter(dict.fromkeys(range(29),expected))
        assert len(run["setup"])==(8 if mode=="group" else 29)
        if mode=="switch":
            names = [s["world"] for s in run["setup"]]
            assert all(a!=b for a,b in zip(names,names[1:]))
    results = [run[part] for run in runs]
    assert len({(r["solved"],r["queries"]) for r in results})==1
    count = sum(r["solved"] for r in results)
    ms = sum(r["search_ms"]+r["scene_ms"] for r in results)
    total = ms+sum(r["model_ms"] for r in runs)
    later = [s for d in runs for s in d["setup"][1:]]
    return dict(processes=trials,queries_per_process=results[0]["queries"],
                solved_per_process=results[0]["solved"],solves_per_s=1000*count/ms,
                including_load_per_s=1000*count/total,
                individual_rates_including_load=[r["with_model_per_s"] for r in results],
                mean_model_load_ms=mean(r["model_ms"] for r in runs),
                mean_setup_ms=mean(r["scene_ms"] for r in results),
                mean_search_ms=mean(r["search_ms"] for r in results),
                mean_first_query_including_load_ms=mean(r["first_query_ms"] for r in results),
                mean_session_switch_ms=mean(r["session_ms"] for r in later),
                mean_total_switch_ms=mean(r["total_ms"] for r in later),
                mean_rank_ms=mean(r["mean_rank_ms"] for r in results),
                peak_bytes=max([r["peak_bytes"] or 0 for r in runs]))


def main():
    verify()
    summary = {}
    for mode,part,key in [("group","all","repeated"),("group","one_pass","one_pass"),
                          ("switch","all","change_every_request")]:
        comparison = {m:pool(m,mode,3,part) for m in ("reuse","analytic")}
        if mode=="group":
            comparison["prefix"] = pool("prefix",mode,1,part)
        summary[key] = comparison
        for name,s in comparison.items():
            print(key,name,round(s["solves_per_s"],3),round(s["including_load_per_s"],3))
    for name,file in (("old_switch_profile","profile.json"),("new_switch_profile","profile-reuse.json")):
        values = [r["ms"] for r in read(file)[1:]]
        summary[name] = {k:mean(r[k] for r in values) for k in values[0]}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()

