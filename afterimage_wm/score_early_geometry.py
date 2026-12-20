"""Evaluate saved C checkpoints using shared held-out starts, pushes and robust shots."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .build_early_geometry import COUNT
from .early_geometry import (OUT, B, SEEDS, KINDS, BranchGeometry, arrays, digest, tensors, write_json)
from .fit_puck_position import dataset, score
from .score_position_head import controls, comparison
from .score_gate_b15 import AIM, TRIPLETS, bootstrap, choose, gather
from .build_rollout_positions import SEED as B_SEED
from .build_position_holdout import OUT as A
from .dino_precision_data import OUT as PRECISION
from .trace_puck_position import BASES
from .puck_position import PuckPredictor


def load_models(dest):
    locked = json.loads((dest/"locked.json").read_text())
    assert locked["code"]==digest(Path(__file__).with_name("early_geometry.py"))
    assert locked["features"]==digest(dest.parent/"train_features.npz")
    models = {}
    for key in (*KINDS,"direct"):
        group = []
        for seed in SEEDS:
            path = dest/f"{key}_{seed}.pt"
            assert digest(path)==locked["weights"][path.name]
            net = PuckPredictor() if key=="direct" else BranchGeometry(key=="hybrid")
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            group.append(net.eval().requires_grad_(False))
        models[key] = group
    return models


@torch.inference_mode()
def predictions(out,d,models):
    x,s = tensors(d)
    n = len(d["home"])
    rows = {"B":d["stop_b"],"direct_dino":d["direct_dino"]}
    trajectories = {"B":d["early_b"]}
    # Original milestone predictor using its own detector and a fixed patch substitution.
    rgb = np.concatenate((d["rgb_start"],d["cmd"]),axis=-1)
    rows.update(controls(dict(x=rgb)))
    patch = x.numpy().reshape(n,4,5).copy()
    patch[...,0] += 330
    rows["patch_substitution"] = controls(dict(x=patch))["small"]
    # Initial XY swap with matched actions leaves the visual path intact.
    swap = x.view(n,4,5).clone()
    swap[:,:,:2] = swap[:,[2,3,0,1],:2].clone()
    for key,group in models.items():
        if key=="direct":
            pos = torch.stack([m(x) for m in group]).reshape(len(group),n,4,2)
        else:
            all_xy = torch.stack([m(x,s) for m in group]).reshape(len(group),n,4,6,2)
            pos = all_xy[:,:,:,-1]
            trajectories[key] = all_xy.mean(0).numpy()
        rows[key] = pos.mean(0).numpy()
        for seed,p in zip(SEEDS,pos):
            rows[f"{key}_{seed}"] = p.numpy()
    for key,a,b in (("swap_start",swap.reshape(-1,5),s),("mean_B",x,None)):
        pred = torch.stack([m(a,m.feature_mean.expand_as(s) if b is None else b)[:,-1]
                            for m in models["hybrid"]])
        rows[key] = pred.mean(0).reshape(n,4,2).numpy()
    return rows,trajectories


def clear_split(out):
    seen = set()
    for base in [*BASES.values(),A/"holdout/val",B/"holdout/val"]:
        meta = json.loads((base/"manifest.json").read_text())
        seen.update(tuple(np.float32(item["layout"]["home_xy"])) for item in meta["families"])
    for i in range(64):
        with np.load(PRECISION/"holdout"/f"inputs_{i:03d}.npz") as f:
            seen.add(tuple(f["home"]))
    assert len(seen)==336
    d = arrays(out,"test")
    assert len(d["home"])==COUNT
    for h in d["home"]:
        assert tuple(h) not in seen
        seen.add(tuple(h))


def test_labels(out,d):
    base = out/"test"
    idx = json.loads((base/"index.json").read_text())
    actual,stop,util,limited,start = [],[],[],[],[]
    for i in range(COUNT):
        path = base/f"labels_{i:03d}.npz"
        assert digest(path)==idx["files"][path.name]
        with np.load(path) as f:
            traj = f["trajectory"]
            assert traj.shape==(4,d["steps"][i]+1,2)
            actual.append(traj[:,1:7])
            start.append(traj[:,0])
            stop.append(traj[:,-1])
            util.append(f["exits"][:,TRIPLETS].mean(-1))
            limited.append(f["limited"].item())
    y = np.stack(stop)
    # 'rgb' is the reference for score()'s paired fields only.
    from .score_gate_b15 import aim_from_rgb
    rgb = []
    for i in range(COUNT):
        with np.load(base/f"inputs_{i:03d}.npz") as f:
            rgb.append([aim_from_rgb(f["rgb"][j//2],f["home"],f["first"][j%2]) for j in range(4)])
    return dict(y=y,utility=np.stack(util),limited=np.array(limited),rgb=np.array(rgb),
                initial=np.stack(start),trajectory=np.stack(actual))


def stage_report(traj,data):
    rows = {}
    for k,v in traj.items():
        err = abs(v-data["trajectory"])
        rows[k] = dict(x=err[...,0].mean((0,1)).tolist(),y=err[...,1].mean((0,1)).tolist())
    return rows


def run(out):
    torch.set_num_threads(1)
    models = load_models(out/"models")
    clear_split(out)
    result = dict(code=digest(__file__),locked=digest(out/"models/locked.json"),
                  features=digest(out/"features.json"),test_manifest=digest(out/"test/index.json"))
    for split in ("previous","test"):
        d = arrays(out,split)
        rows,traj = predictions(out,d,models)
        path = out/f"{split}_predictions.npz"
        np.savez(path,**rows,**{k+"_trajectory":v for k,v in traj.items()})
        if split=="previous":
            data = dataset(B/"holdout/val",(64,B_SEED),set())
        else:
            data = test_labels(out,d)
        print(split,flush=True)
        methods = {}
        for k,xy in rows.items():
            row = score(xy[...,1],data,xy)
            methods[k] = row
            if not k.split("_")[-1].isdigit():
                print(k,round(row["y_mae"],3),row["exits"],flush=True)
        if split=="previous":
            assert methods["small"]["exits"]==686 and methods["direct_dino"]["exits"]==532
        y = data["y"][...,1]
        comparisons = {k:comparison(methods["hybrid"],r,y) for k,r in methods.items()
                       if not k.split("_")[-1].isdigit()}
        geom_vs_direct = comparison(methods["geometry"],methods["direct"],y)
        report = dict(methods=methods,paired=comparisons,geometry_vs_direct=geom_vs_direct,
            oracle=int(round(data["utility"].max(-1).sum()*3)),limited=data["limited"].tolist(),
            true_xy=data["y"].tolist(),predictions=digest(path))
        if split=="test":
            report["stages"] = stage_report(traj,data)
            report["start_mae"] = abs(data["initial"]-d["start"]).mean((0,1)).tolist()
            report["hold_drift_mm"] = float(abs(data["trajectory"][:,:,-1]-data["y"]).max())
        result[split] = report
    write_json(out/"summary.json",result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
