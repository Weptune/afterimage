"""Frozen state, different question. Run from repo root. NumPy only."""
from collections import Counter, defaultdict
from itertools import permutations, combinations
from pathlib import Path
import json
import numpy as np

ROOT = Path("docs/evidence/second-question")
SOURCE = Path("docs/evidence/memory-action/active")
ID = tuple(range(4))
BOARDS = tuple(permutations(ID))
SWAPS = tuple(combinations(ID,2))
TRUE = tuple(tuple(b if i==a else a if i==b else i for i in ID) for a,b in SWAPS)
WHEELS = tuple(tuple((s*d+r)%4 for s in ID) for d in (1,-1) for r in ID)


def move(r, p):
    return tuple(r[i] for i in p)


def signatures(p):
    # For each starting board, the full support of all 4 simultaneous photos.
    return tuple(tuple(sorted(move(w, move(r,p)) for w in WHEELS)) for r in BOARDS)


def classes():
    d = defaultdict(list)
    for p in BOARDS:
        d[signatures(p)].append(p)
    return {op: tuple(group) for group in d.values() for op in group}


def calibrate(operators, observations, bay=0):
    """No physical exchange labels except a source observation per symbol on board 0123."""
    candidates = classes()
    calibrated = []
    for op, obs in zip(operators, observations, strict=True):
        possible = candidates[op]
        if len(possible)!=4 or {m[bay] for m in possible} != set(ID):
            raise ValueError("invalid equivalence class")
        chosen, = [m for m in possible if m[bay]==obs]
        calibrated.append(chosen)
    return tuple(calibrated)


def decoder_score(states, truth):
    # Uniform histories and destination bays. The best decision for each
    # (stored board, later bay) is the most frequent source in that cell.
    counts = defaultdict(Counter)
    for state,r in zip(states,truth,strict=True):
        for b,v in enumerate(r):
            counts[state,b][v]+=1
    return sum(max(t.values()) for t in counts.values())


def histories(ops, depth):
    for w in permutations(range(6),depth):
        for start in BOARDS:
            actual = start
            internal = start
            soft = np.eye(4,dtype=np.float32)[list(start)]
            for j in w:
                actual = move(actual,TRUE[j])
                internal = move(internal,ops[j].argmax(1))
                soft = ops[j] @ soft
            yield w, start, actual, internal, soft


def experiment(ops, depth):
    projected = tuple(tuple(map(int,m.argmax(1))) for m in ops)
    anchors = [p[0] for p in TRUE]
    calibrated = calibrate(projected,anchors)
    wrong = calibrate(projected,[(i+1)%4 for i in anchors])
    evidence = list(histories(ops,depth))
    truth = [r for _,_,r,_,_ in evidence]
    hard = [h for _,_,_,h,_ in evidence]
    soft = [s for _,_,_,_,s in evidence]
    def apply(bank,word,start):
        for i in word:
            start = move(start, bank[i])
        return start
    results = {}
    for name,states in [
        ("copy",[r for _,r,*_ in evidence]), ("rounded",hard),
        ("final_argmax",[tuple(s.argmax(1)) for s in soft]),
        ("calibrated",[apply(calibrated,w,r) for w,r,*_ in evidence]),
        ("wrong_anchor",[apply(wrong,w,r) for w,r,*_ in evidence])]:
        results[name] = dict(literal=int(np.sum(np.equal(states,truth))),
                             optimal=decoder_score(states,truth),states=len(set(states)))
    for digits in (0,1,2,None):
        states=[tuple((s if digits is None else s.round(digits)).flatten()) for s in soft]
        results["float_"+str(digits)]=dict(optimal=decoder_score(states,truth),states=len(set(states)))
    return dict(n=len(truth)*4,counts=results,operators=projected,anchors=anchors,
                calibrated=calibrated,wrong_anchor=wrong)


def camera_replay():
    import torch
    from scripts.active_matched import features, Planner, score
    torch.set_num_threads(1)
    x,fs,slots=features([2])
    runs=[]
    for seed in range(1,6):
        model=Planner("learned")
        model.load_state_dict(torch.load(SOURCE/f"learned-{seed}.pt",map_location="cpu",weights_only=True))
        projected = tuple(tuple(m.argmax(1).tolist()) for m in model.ops)
        anchors = [p[0] for p in TRUE]
        banks = [projected,calibrate(projected,anchors),calibrate(projected,[(i+1)%4 for i in anchors])]
        info={}
        with torch.inference_mode():
            for key, bank in zip(("rounded","calibrated","wrong_anchor"),banks):
                model.ops.copy_(torch.eye(4)[torch.tensor(bank)]*100)
                p=torch.cat([model(chunk).softmax(-1) for chunk in
                             zip(*(a.split(512) for a in x))]).numpy()
                info[key]=score(p,fs,slots,.1)
        print(seed,[round(v["net"],4) for v in info.values()])
        runs.append(info)
    (ROOT/"calibration_replay.json").write_text(json.dumps(runs,indent=1)+"\n")


def run():
    ROOT.mkdir(exist_ok=True,parents=True)
    rows=[]
    for seed in range(1,6):
        with np.load(SOURCE/f"learned-{seed}.npz") as z:
            for depth in (1,2):
                r=experiment(z["matrices"],depth)
                rows.append(dict(seed=seed,depth=depth,**r))
                print(seed,depth,r['n'],[(k,v.get("literal"),v["optimal"]) for k,v in r["counts"].items()])
    (ROOT/"physical.json").write_text(json.dumps(rows,indent=1)+"\n")


if __name__=="__main__":
    run()
    camera_replay()
