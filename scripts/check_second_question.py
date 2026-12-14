"""Recount visual performance and physical state limits from archived records without trained weights."""
from collections import Counter,defaultdict
import csv
import gzip
from hashlib import sha256
from itertools import permutations
import json
import re

import numpy as np
from scripts.second_question import ROOT,SOURCE,BOARDS,ID,experiment,move

V=ROOT/"visual"
ANGLES=(0,-3,3,1.5,-4.25)


def parse(case):
    m=re.fullmatch(r"active-r([0-3]{4})-s([0-3]{4})-w([0-7])-f([0-3])-o([0-3]{2})-c1-n([0-3]{4})",case)
    assert m,case
    start,sw,w,f,ab,now=m.groups()
    start=tuple(map(int,start))
    assert start in BOARDS and tuple(map(int,now)) in BOARDS
    r=list(start)
    for a,b in (sw[:2],sw[2:]):
        a,b=int(a),int(b)
        r[a],r[b]=r[b],r[a]
    wheel=int(w)
    arr=tuple((wheel//2+(-1 if wheel%2 else 1)*s)%4 for s in r)
    return start,sw,w,int(f),tuple(map(int,ab)),tuple(map(int,now)),arr


def pairs(p):
    return tuple((p[0]-s)%2 for s in p)


def recount(rows):
    keys=Counter()
    decisions=[]
    assert len(rows)==1440
    for i,row in enumerate(rows):
        assert i==int(row["index"])
        start,sw,w,f,ab,now,arr=parse(row["case"])
        key=sw,w,f,ab,now
        a=int(row["choice"])
        assert a in (0,1,2)
        ideal,=[b for b in range(2) if (arr[f]-arr[ab[b]])%4==2]
        assert int(row["send"]) in ID
        hit=ideal==a
        repaired=now[int(row["send"])]==arr[f]
        assert hit==int(row["informative"]) and repaired==int(row["success"])
        keys["success"]+=repaired
        keys["informative"]+=hit
        keys["buys"]+=a!=2
        if i%2==0:
            prev=(key,ideal,hit,repaired)
        else:
            assert prev[0]==key and prev[1]!=ideal
            keys["both_complete"]+=prev[2] and prev[3] and hit and repaired
            keys["both_informative"]+=prev[2] and hit
            keys["both_success"]+=prev[3] and repaired
        pred=tuple(map(int,row["route"]))
        keys["route_ok"]+=pred==start
        keys["pairing_ok"]+=pred in BOARDS and pairs(pred)==pairs(start)
        decisions.append((start,pred))
    keys["net"]=(keys["success"]-.1*keys["buys"])/len(rows)
    return keys,decisions


def visual():
    all_data={}
    for part in ("results","alignment","mixture","mixed"):
        results=json.loads((V/f"{part}.json").read_text())
        assert not set(results).intersection(all_data)
        all_data.update(results)
    expected={f"{tag}-s{seed}-yaw{yaw}" for seed in range(1,6) for yaw in ANGLES
              for tag in (["outcome","mixture"]+
                           (["supervised","erase"] if yaw in ANGLES[:3] else ["unshifted"])+
                           (["aligned"] if yaw!=0 else []))}
    expected.update(f"{tag}-s{seed}-mixed" for tag in ("raw","single","multi") for seed in range(1,6))
    assert set(all_data)==expected
    audit=[]
    contexts={}
    for key,d in all_data.items():
        path=V/f"{key}.csv.gz"
        assert sha256(path.read_bytes()).hexdigest()==d["sha256"]
        with gzip.open(path,"rt") as f:
            rows=list(csv.DictReader(f))
        cases=[r["case"] for r in rows]
        assert contexts.setdefault("all",cases)==cases
        scores,decisions=recount(rows)
        for k,v in scores.items():
            if k=="pairing_ok" and k not in d:
                continue
            assert abs(v-d[k])<1e-10,(key,k,v,d[k])
        if key.startswith("mixture") and key.endswith("yaw0"):
            groups=defaultdict(Counter)
            for true,pred in decisions:
                groups[pred][true]+=1
            upper=sum(max(c.values()) for c in groups.values())
            global_best=max(sum(move(mapping,pred)==true for true,pred in decisions) for mapping in BOARDS)
            audit.append(dict(run=key,distinct=len(groups),literal=scores["route_ok"],
                              global_rename=global_best,best_lookup=upper,pairing=scores["pairing_ok"]))
    for mode in ("raw","single","multi"):
        results=[all_data[f"{mode}-s{i}-mixed"] for i in range(1,6)]
        print(mode,[(k,round(np.mean([r[k] for r in results]),6)) for k in
                    ("both_informative","both_complete","net")])
    for row in audit:
        print(row)
    for yaw in ANGLES:
        for tag in ("supervised","unshifted","aligned","outcome","mixture","erase"):
            results=[v for k,v in all_data.items() if k.startswith(tag+"-") and k.endswith("yaw"+str(yaw))]
            if not results:
                continue
            print(yaw,tag,[r["both_complete"] for r in results],round(np.mean([r["net"] for r in results]),4))
    return audit


def wheels():
    data=json.loads((V/"wheel.json").read_text())
    assert len(data)==10 and len({v["run"] for v in data})==10
    for record in data:
        key=record["run"]
        with gzip.open(V/f"{key}.csv.gz","rt") as f:
            source=list(csv.DictReader(f))
        with np.load(V/f"wheel-{key}.npz") as z:
            rows=z["rows"].reshape(1440,8,6)
        for i,ref in enumerate(source):
            _,_,w,f,ab,now,_=parse(ref["case"])
            assert rows[i,int(w),3]==int(ref["send"])
            for wheel,(idx,wi,a,b,correct,useful) in enumerate(rows[i]):
                actual=parse(ref["case"].replace(f"-w{w}-",f"-w{wheel}-"))[-1]
                assert idx==i and wi==wheel and a==int(ref["choice"]) and b in ID
                assert correct==(actual[f]==now[b])
                assert useful==(a!=2 and (actual[ab[a]]-actual[f])%4==2)
        both=rows.reshape(720,2,8,6)[:,:,:,4:].all(axis=(1,3))
        assert record["complete"]==both.sum() and record["all_eight"]==both.all(1).sum()
        assert record["per_wheel"]==both.sum(0).tolist()
        assert abs(record["net"]-(rows[:,:,4].mean()-.1*(rows[:,:,2]!=2).mean()))<1e-10
    print("Wheel checks",sum(r["complete"] for r in data if "multi" in r["run"]))


def physical():
    data=json.loads((ROOT/"physical.json").read_text())
    assert len(data)==10
    for i in range(5):
        with np.load(SOURCE/f"learned-{i+1}.npz") as z:
            for depth in (1,2):
                expected=experiment(z["matrices"],depth)
                assert data[2*i+depth-1]==json.loads(json.dumps(dict(seed=i+1,depth=depth,**expected)))


if __name__=="__main__":
    physical()
    visual()
    wheels()
