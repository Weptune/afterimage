"""Independent post-run audit of live outcomes, order commitments and throughput."""
import json
import subprocess
from collections import Counter
from statistics import median

import numpy as np

from .freeze_delivery import verify, ROOT, LOCAL, DOC, PANEL, sha

METHODS = ("response", "analytic", "physics")
BUDGETS = {"16":16, "64":64, "Full":3553}


def read(path):
    return json.loads(path.read_bytes())


def audit():
    lock = verify()
    result = read(DOC/"results.json")
    assert result["meta"]["panel_sha"] == sha((DOC/"panel.json").read_bytes())
    assert result["meta"]["checkpoint"] == lock["files"]["runs/mesh-response-v1/response.pt"]
    panel = read(DOC/"panel.json")
    # Use the original JS number serialization when checking the sealed task hashes.
    subprocess.run(["node", "--input-type=module", "-e", """
import assert from 'node:assert/strict'
import {read,dir,load} from './sandbox/pilot/unfamiliar/fresh-data.mjs'
import {hash} from './sandbox/pilot/unfamiliar/physics.mjs'
for(const row of read('panel.json')){
  load(row.name)
  const data=read(row.id+'.task.json',dir)
  assert.equal(data.key,row.key)
  assert.equal(hash(JSON.stringify(data.tasks)),row.digest)
  assert.deepEqual(data.tasks.map(t=>t.goal),row.goals)
}
"""], cwd=ROOT, check=True)
    cases = [(s,task) for s in panel for task in read(PANEL/(s["id"]+".task.json"))["tasks"]]
    orders = np.load(LOCAL/"orders.npy", allow_pickle=False)
    rows = result["rows"]
    assert len(orders) == len(rows) == 9*len(cases)
    expected = {(i,m,r) for i in range(len(cases)) for m in METHODS for r in range(3)}
    assert {(x["idx"],x["method"],x["repeat"]) for x in rows} == expected
    for row,order in zip(rows,orders):
        i, method = row["idx"],row["method"]
        assert np.array_equal(np.sort(order),np.arange(3553))
        assert sha(order.tobytes()) == row["order_sha"]
        if method == "physics":
            assert np.array_equal(order,np.random.default_rng(39701+i).permutation(3553))
        winners = cases[i][1]["wins"]
        rank = int(np.flatnonzero(np.isin(order,winners))[0])+1
        cap = 64 if row["repeat"] else 3553
        assert row["tried"] == min(rank,cap)
        if rank <= cap:
            s = row["success"]
            assert s["rank"] == rank and s["plan"] == order[rank-1]
            assert len(s["errors"]) == 3 and all(0 <= e <= .14 for e in s["errors"])
        else:
            assert row["success"] is None
        assert 0 < row["ms16"] <= row["ms64"] <= row.get("msFull",float("inf"))
        assert min(16,rank) <= row["calls16"] <= row["calls64"] <= row.get("callsFull",float("inf"))
    return result,cases,panel


def summarize(rows, key):
    k = BUDGETS[key]
    if key == "Full":
        rows = [x for x in rows if x["repeat"] == 0]
    count = 1 if key == "Full" else 3
    times = np.array([x["ms"+key] for x in rows])
    solved = sum(bool(x["success"] and x["success"]["rank"] <= k) for x in rows)
    return dict(solved_per_pass=solved/count, seconds_per_pass=float(times.sum()/count/1000),
                verified_per_second=float(solved*1000/times.sum()), median_ms=float(np.median(times)),
                p90_ms=float(np.percentile(times,90)), checks_per_pass=sum(min(x["tried"],k) for x in rows)/count,
                simulations_per_pass=sum(x["calls"+key] for x in rows)/count,
                mean_rank_ms=float(np.mean([x["rank_ms"] for x in rows])),
                mean_verification_ms=float(np.mean([x["verification_ms"] for x in rows])) if key=="64" else None)


def main():
    result,cases,panel = audit()
    rows = result["rows"]
    names = list(dict.fromkeys(s["name"] for s in panel))
    worlds = [s["name"] for s,t in cases]
    summary = dict(goals=len(cases),starts=len(panel),with_goals=sum(bool(s["goals"]) for s in panel),
                   worlds=len(names),scored_worlds=len(set(worlds)),checked=len(rows),
                   winning_actions=dict(Counter(len(t["wins"]) for s,t in cases)))
    reports = {}
    for m in METHODS:
        records = [r for r in rows if r["method"] == m]
        first = sorted([r for r in records if not r["repeat"]],key=lambda r:r["idx"])
        setup = sum(x["physics_ms"]+(x["extra_response_ms"] if m=="response" else 0) for x in result["setup"])
        info = {key:summarize(records,key) for key in BUDGETS}
        ranks = [r["success"]["rank"] for r in first]
        same = sum(len({r["order_sha"] for r in records if r["idx"]==i})==1 for i in range(len(cases)))
        info.update(setup_ms=setup,median_rank=median(ranks),first_choice=ranks.count(1),identical_orders=same,
            rank_by_goal=ranks, throughput_with_setup=info["64"]["solved_per_pass"]/(info["64"]["seconds_per_pass"]+setup/1000),
            throughput_by_repeat=[sum(r<=64 for r in ranks)*1000/sum(x["ms64"] for x in records if x["repeat"]==k)
                                  for k in range(3)] if same==len(cases) else None,
            by_world={name:summarize([r for r in records if worlds[r["idx"]]==name],"64")
                      for name in names if name in worlds})
        reports[m] = info
        print(m,info["64"],"full",info["Full"]["verified_per_second"])
    summary["methods"] = reports
    summary["by_goal"] = [dict(scene=s["name"],start=s["j"],center=t["goal"]["center"],winners=len(t["wins"]),
                            ranks={m:reports[m]["rank_by_goal"][i] for m in METHODS}) for i,(s,t) in enumerate(cases)]
    (DOC/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("Verified",len(rows),"live decisions and orders against sealed task hashes")


if __name__ == "__main__":
    main()

