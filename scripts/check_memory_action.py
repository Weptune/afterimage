"""Standalone scorer from saved decisions. From the project root use python -m scripts.check_memory_action."""
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations, combinations, product
from pathlib import Path
import gzip
import csv
import json

import numpy as np
from scripts.future_memory import distribution, evaluate, fit, frontier

BASE = Path("docs/evidence/memory-action")
EXCHANGES = tuple(combinations(range(4), 2))
WHEEL = np.array([[(shift+sign*i) % 4 for i in range(4)] for sign in (-1,1) for shift in range(4)])


def contexts():
    # Independent equivalent enumeration using the fault's slot as reference.
    for word in permutations(EXCHANGES,2):
        for f,a,b in permutations(range(4),3):
            for final in permutations(range(4)):
                if final[a] != (final[f]+2)%4:
                    continue
                for i,j in ((a,b),(b,a)):
                    yield final[f], (final[i],final[j])


def rescore(p, target, cameras, cost):
    assert p.shape==(11520,2,4,4) and np.all(p>=0) and np.allclose(p.sum(-1),1)
    scores = p.max(-1).mean(-1) - cost
    chosen = scores.argmax(1)
    decline = scores.max(1) < .25
    index = np.arange(len(p))
    selected = p[index,chosen].argmax(-1)
    correct = (cameras[index,chosen] == (target+2)%4) & ~decline
    hits = []
    for mapping in WHEEL:
        observed = mapping[cameras[index,chosen]]
        hit = selected[index,observed]==mapping[target]
        hits.append(np.where(decline,.25,hit.astype(float)-cost))
    return dict(informative=int(correct.sum()), both=int(correct.reshape(-1,2).all(1).sum()),
                commits=int(decline.sum()), net=float(np.mean(hits)))


def check_active():
    target, cameras = map(np.array,zip(*contexts()))
    for model in ["blind","plain","routed","learned"]:
        for seed in range(1,6):
            path = BASE/"active"/f"{model}-{seed}.npz"
            record = json.loads(path.with_suffix(".json").read_text())
            assert record["model"]==model and record["seed"]==seed
            assert record["sha256"]==sha256(path.read_bytes()).hexdigest()
            with np.load(path) as data:
                for name in (["held","reverse","skip"] if model=="learned" else ["held"]):
                    for cost in ([.1,.5,.8] if name=="held" else [.1]):
                        out = rescore(data[name],target,cameras,cost)
                        ref = record[name][str(cost)] if name=="held" else record[name]
                        assert all(abs(ref[k]-v)<1e-10 for k,v in out.items())
                if model=="learned":
                    for swap,mat in zip(EXCHANGES,data["matrices"]):
                        order=mat.argmax(1)
                        assert len(set(order))==4
                        for route in permutations(range(4)):
                            physical=list(route)
                            a,b=swap
                            physical[a],physical[b]=route[b],route[a]
                            # Relative positions modulo two determine opposite pairs.
                            assert len({(physical[i]-route[order[i]])%2 for i in range(4)})==1
            v=record["held"]["0.1"]
            print(model,seed,v["both"],round(v["net"],6))


def check_future():
    raw=json.loads((BASE/"future.json").read_text())
    assert raw["frontier"]==[[str(a),str(b)] for a,b in frontier()]
    for regime in ("fixed","variable"):
        t=distribution(regime)
        assert [r["states"] for r in raw[regime]]==[1,2,3,4]
        for r in raw[regime]:
            k=r["states"]
            assert fit(t,k)[0]==F(r["optimum"])
            trials=r["trials"]
            assert sorted((v["method"],v["seed"]) for v in trials)==list(product(["empirical","gradient"],range(1,6)))
            for v in trials:
                assert len(v["code"])==4 and set(v["code"])<=set(range(k))
                a,b=evaluate(t,v["code"],v["rule"])
                assert (a,b)==(F(v["accuracy"]),F(v["conflict"]))
                assert F(v["regret"])==F(r["optimum"])-a
            print(regime,k,r["optimum"],sum(v["regret"]=="0" for v in trials if v["method"]=="gradient"))


def check_image():
    run=BASE/"f0-filter-i2"
    meta=json.loads((run/"manifest.json").read_text())
    original=json.loads(Path("docs/evidence/fourdoor-development/parity_runs/f0-filter-i1/manifest.json").read_text())
    assert meta["pool_frames_sha256"]==original["pool_frames_sha256"]
    assert meta["dev_manifest"]["frames_sha256"]==original["dev_manifest"]["frames_sha256"]
    assert sha256((run/"final.pt").read_bytes()).hexdigest()==meta["checkpoint_sha256"]
    assert sha256((run/"rows.csv.gz").read_bytes()).hexdigest()==meta["rows_sha256"]
    by=defaultdict(dict)
    with gzip.open(run/"rows.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            if r["held"]!="1" or r["kind"]=="same_parity":
                continue
            obs=dict(zip(map(int,r["photo_bays"]),r["photo_ids"]))
            def parity(p):
                return sum(a>b for a,b in combinations(p,2))%2
            world,=[p for p in permutations("0123") if parity(p)==parity(r["early"]) and all(p[j]==k for j,k in obs.items())]
            answer=r["now"].index(world[int(r["fault"])])
            choice=int(np.argmax(json.loads(r["p_repair"])))
            assert int(r["repair"])==answer and int(r["choice"])==choice
            key=(r["readout"],r["pair"])
            assert r["which"] not in by[key]
            by[key][r["which"]]=choice==answer
    assert len(by)==960 and all(set(v)=={"a","b"} for v in by.values())
    for name in ("joint","parity","pairs","marginal","commit"):
        cases=[v for (method,_),v in by.items() if method=="filter:"+name]
        assert len(cases)==192
        print(name,sum(all(v.values()) for v in cases),sum(sum(v.values()) for v in cases))


if __name__=="__main__":
    check_future()
    check_active()
    check_image()
