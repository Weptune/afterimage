"""Train only position heads on saved states from the 64-layout pilot."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .build_position_holdout import OUT
from .position_head import SOURCES, STEPS, SEEDS, commands, patches, load_heads, train_head, predict
from .trace_puck_position import OUT as TRACE, BASES, PILOT, EPOCHS, digest, write_json
from .fit_puck_position import score, dataset, SPLITS

KINDS = ("shared","wide")
BACKBONE = PILOT/f"epoch_{EPOCHS:02d}.pt"


def source_hashes():
    return {k:digest(Path(__file__).with_name(k)) for k in
            ("position_head.py","fit_position_head.py","probe_puck_position.py","trace_puck_position.py")}


def read_states(name, data, index):
    base = BASES[name]
    record = index["sets"][name]
    assert record["manifest"] == data["manifest"]
    inp = {k:[] for k in SOURCES}
    acts = []
    for i in range(len(data["y"])):
        path = TRACE/name/f"{i:03d}.npz"
        assert digest(path) == record["files"][path.name]
        with np.load(base/f"frames_{i:03d}.npz") as f:
            home = np.tile(f["home"],(4,1))
            push = np.tile(f["first"],(2,1,1))
        acts.append(commands(home,push))
        with np.load(path) as f:
            for key, state in SOURCES.items():
                inp[key].append(patches(f[state],home))
    return {k:torch.cat(xs) for k,xs in inp.items()}, torch.cat(acts)


def fit(out):
    torch.set_num_threads(2)
    folder = out/"heads"
    folder.mkdir(parents=True,exist_ok=False)
    index = json.loads((TRACE/"index.json").read_text())
    assert index["code"] == source_hashes()["trace_puck_position.py"]
    assert index["checkpoint"] == digest(BACKBONE)
    seen = set()
    tr, dev = [dataset(BASES[name],SPLITS[BASES[name].name],seen) for name in ("train","dev")]
    x, a = read_states("train",tr,index)
    v, b = read_states("dev",dev,index)
    target = torch.tensor(tr["y"].reshape(-1,2),dtype=torch.float32)
    meta = dict(seeds=SEEDS,steps=STEPS,checkpoint=digest(BACKBONE),trace=digest(TRACE/"index.json"),
                train=tr["manifest"],dev=dev["manifest"],code=source_hashes(),weights={},scores={},
                selection="minimum dev lateral MAE on delta. Use that architecture for every control.")
    for kind in KINDS:
        for source in SOURCES:
            for seed in SEEDS:
                net = train_head(kind,x[source],a,target,seed)
                dst = folder/f"{source}_{kind}_{seed}.pt"
                torch.save(net.state_dict(),dst)
                meta["weights"][dst.name] = digest(dst)
            group = load_heads(folder,source,kind)
            row = dict(parameters=sum(p.numel() for p in group[0].parameters()))
            for name,tensor,cmd,d in (("train",x[source],a,tr),("dev",v[source],b,dev)):
                xy = predict(group,tensor,cmd).reshape(-1,4,2)
                row[name] = score(xy[...,1],d,xy)
            print(source,kind,*(round(row[k]["y_mae"],2) for k in ("train","dev")),
                  row["dev"]["exits"],flush=True)
            meta["scores"][source+"_"+kind] = row
    meta["selected"] = min(KINDS,key=lambda k:meta["scores"]["delta_"+k]["dev"]["y_mae"])
    assert digest(BACKBONE) == meta["checkpoint"]
    write_json(folder/"locked.json",meta)
    print("locked",meta["selected"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    fit(p.parse_args().out)
