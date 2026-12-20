"""Compare the locked spatial head and original small predictor on identical situations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .build_position_holdout import OUT, SEED
from .check_puck_layouts import FRESH_SEED
from .eval_position_head import validate
from .fit_position_head import read_states, BASES, SPLITS, TRACE, SOURCES, load_heads
from .fit_puck_position import score, dataset, linear_input
from .probe_puck_position import gram, kernels, solve
from .puck_position import PuckPredictor, OUT as POSITION, SEEDS, aim_indices
from .score_gate_b15 import AIM, choose, TRIPLETS, bootstrap, digest, write_json


def comparison(row, base, truth):
    def err(a):
        return abs(np.array(a["predicted_y"])-truth)
    dy = err(row)-err(base)
    ds = (np.asarray(row["selected_exits"])-np.asarray(base["selected_exits"]))/3
    return dict(y_diff=float(dy.mean()), y_ci=bootstrap(dy), success_diff=float(ds.mean()),
                success_ci=bootstrap(ds), better=int((ds>0).sum()), worse=int((ds<0).sum()))


def controls(data):
    folder = POSITION/"fit"
    spec = json.loads((folder/"setup.json").read_text())
    models = []
    for seed in SEEDS:
        path = folder/f"puck_{seed}.pt"
        assert digest(path) == spec["weights"][path.name]
        models.append(PuckPredictor.load(path))
    x = torch.tensor(data["x"],dtype=torch.float32)
    return dict(small=np.stack([m(x).numpy() for m in models]).mean(0),
                linear=linear_input(data["x"]) @ np.asarray(spec["linear"]))


def homes(name):
    rows = []
    for i in range(64):
        with np.load(BASES[name]/f"frames_{i:03d}.npz") as f:
            rows.append(f["home"])
    return np.repeat(rows,4,axis=0)


def old_probe(train, new, x, home):
    # Original registered RBF readout with the settings fixed in the previous diagnostic.
    tr_x, tr_h, tr_a, tr_y = train
    q = np.concatenate((tr_x,x))
    cmd = np.concatenate((tr_a,new["x"][...,2:].reshape(-1,3)))
    c = np.column_stack((np.ones(len(q)),np.concatenate((tr_h,home))*1000.,cmd))
    tr = np.arange(len(tr_x))
    test = np.arange(len(tr_x),len(q))
    k = dict(kernels({"registered":gram(q)},tr))["registered_rbf"]
    return solve(k,tr,test,tr_y,c,[.1])[0].reshape(-1,4,2)


@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    spec = validate(out)
    index = json.loads((TRACE/"index.json").read_text())
    lock = json.loads((out/"predictions.json").read_text())
    assert lock["file"] == digest(out/"predictions.npz")
    assert lock["frozen"] == digest(out/"heads/locked.json")
    assert lock["code"] == digest(Path(__file__).with_name("eval_position_head.py"))
    seen = set()
    tr,dev = [dataset(BASES[k],SPLITS[BASES[k].name],seen) for k in ("train","dev")]
    tx,ta = read_states("train",tr,index)
    ts = (tx["delta"].numpy(), homes("train"), tr["x"][...,2:].reshape(-1,3), tr["y"].reshape(-1,2))
    groups = {src:load_heads(out/"heads",src,spec["selected"]) for src in SOURCES}
    report = dict(code=digest(__file__),locked=lock["frozen"],predictions=lock["file"])
    for name,base,seed in (("previous",BASES["fresh"],FRESH_SEED),("holdout",out/"holdout/val",SEED)):
        print(name,flush=True)
        data = dataset(base,(64,seed),seen)
        vals = controls(data)
        if name == "previous":
            x,a = read_states("fresh",data,index)
            home = homes("fresh")
            native = json.loads((TRACE/"results.json").read_text())["imagined_scores_native"]["fresh"]
        else:
            assert data["manifest"] == lock["manifest"]
            with np.load(out/"predictions.npz") as f:
                x = {k:torch.tensor(f[k].reshape(-1,9,384)) for k in SOURCES}
                a = torch.tensor(f["command"].reshape(-1,3))
                home = f["home"].reshape(-1,2)
                vals["standalone"] = f["prefix_xy"]
                np.testing.assert_array_equal(AIM[aim_indices(vals["standalone"][...,1])],f["prefix_aim"])
                native = score(AIM[choose(f["native"][...,TRIPLETS].mean(-1))],data)
        np.testing.assert_allclose(a.numpy(),data["x"][...,2:].reshape(-1,3),atol=1e-4)
        vals["ridge"] = old_probe(ts,data,x["delta"].numpy(),home)
        for source,group in groups.items():
            preds = [model(x[source],a).reshape(-1,4,2).numpy() for model in group]
            vals[source] = np.mean(preds,axis=0)
            if source == "delta":
                vals.update({f"seed_{seed}":p for seed,p in zip(SEEDS,preds)})
                vals["command"] = group[0].baseline(a).reshape(-1,4,2).numpy()
                # Negative control exchanges initial geometry at fixed action and home.
                vals["swap_start"] = vals[source][:,[2,3,0,1]]
        y = data["y"][...,1]
        methods = {k:score(v[...,1],data,v) for k,v in vals.items()}
        methods["original"] = native
        methods["rgb"] = score(data["rgb"],data)
        methods["center"] = score(np.zeros_like(y),data)
        if name == "previous":
            assert methods["small"]["exits"] == 655 and methods["ridge"]["exits"] == 556
        for k,m in methods.items():
            print(k, round(m["y_mae"],2),m["exits"],flush=True)
        report[name] = dict(methods=methods,manifest=data["manifest"],replay=data["replay"],
            true_xy=data["y"].tolist(),limited=data["limited"].tolist(),
            oracle=int(round(data["utility"].max(-1).sum()*3)),
            paired={k:comparison(methods["delta"],m,y) for k,m in methods.items() if not k.startswith("seed_")})
    validate(out)
    write_json(out/"summary.json",report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
