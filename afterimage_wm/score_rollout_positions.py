"""Score committed predictions using independent labels. No gradient or model selection."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .build_rollout_positions import HiddenCollisionEnv, SEED, OUT, digest, write_json
from .build_position_holdout import OUT as A, SEED as A_SEED
from .check_puck_layouts import FRESH_SEED
from .trace_puck_position import BASES
from .fit_puck_position import dataset, score, SPLITS
from .score_position_head import controls, comparison
from .score_gate_b15 import bootstrap


def true_trajectory(env,base,i,item):
    lay = item["layout"]
    with np.load(base/f"frames_{i:03d}.npz") as f:
        a = f["first"]
    rows = []
    for j in range(4):
        env.reset_layout(lay["arch_xy"],lay["home_xy"],item["starts"][j//2],
                         lay["dist0_xy"],lay["dist1_xy"],lay["light_scale"])
        xy = []
        for cmd in a[j%2]:
            env.step(cmd,count_seg=False)
            mj.mj_forward(env.model,env.data)
            xy.append(env.data.qpos[2:4]-lay["arch_xy"])
        rows.append(xy)
    return np.stack(rows)*1000


def errors(pred,xy):
    d = abs(pred-xy)
    return np.stack((d[:,0],d[:,1],d[:,2],d[:,5],d[:,-1],d.mean(1)),axis=1)


def trajectory_report(rows):
    output = {}
    for key,seq in rows.items():
        output[key] = {}
        for j,label in enumerate(("aim","strike","retract","hidden","cut","all_steps")):
            err = seq[:,:,j,:]
            output[key][label] = dict(x=float(err[...,0].mean()),y=float(err[...,1].mean()),
                vs_A_y_ci=bootstrap(err[...,1]-rows["A"][:,:,j,1]))
    return output


def evaluate(out,split,root,seed,index,seen,env):
    base = root/"holdout/val"
    src = out/f"{split}.npz"
    assert digest(src)==index["files"][split]["sha"]
    data = dataset(base,(64,seed),seen)
    assert data["manifest"]==index["files"][split]["manifest"]
    meta = json.loads((base/"manifest.json").read_text())
    methods = {}
    stage = {}
    with np.load(src) as pred:
        xy = [true_trajectory(env,base,i,item) for i,item in enumerate(meta["families"])]
        np.testing.assert_allclose(np.stack([v[:,-1] for v in xy]),data["y"],atol=.0001)
        forecasts = {"dino":pred["dino"]}
        for k in ("A","trajectory","endpoint"):
            seq = [pred[f"{k}_{i}"] for i in range(64)]
            forecasts[k] = np.stack([v[:,-1] for v in seq])
            stage[k] = np.stack([errors(v,y) for v,y in zip(seq,xy)])
        forecasts.update(controls(data))
    for key,est in forecasts.items():
        row = score(est[...,1],data,est)
        methods[key] = row
        print(split,key,round(row["y_mae"],3),row["exits"],flush=True)
    if split=="previous":
        old = json.loads((A/"summary.json").read_text())["holdout"]
        for k,source in (("A","delta"),("dino","dino"),("small","small")):
            np.testing.assert_array_equal(methods[k]["aim_mm"],old["methods"][source]["aim_mm"])
    paired = {k:comparison(methods["trajectory"],row,data["y"][...,1]) for k,row in methods.items()}
    return dict(methods=methods,paired=paired,stages=trajectory_report(stage),manifest=data["manifest"],
                replay=data["replay"],true_xy=data["y"].tolist(),limited=data["limited"].tolist(),
                oracle=int(round(data["utility"].max(-1).sum()*3)))


@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    index = json.loads((out/"predictions.json").read_text())
    assert digest(out/"fit/training.json")==index["training"]
    assert digest(Path(__file__).with_name("eval_rollout_positions.py"))==index["code"]
    seen = set()
    for name,base in BASES.items():
        meta = json.loads((base/"manifest.json").read_text())
        assert meta["seed"]==(FRESH_SEED if name=="fresh" else SPLITS[base.name][1])
        seen.update(tuple(f["layout"]["home_xy"]) for f in meta["families"])
    assert len(seen)==144
    env = HiddenCollisionEnv(196)
    result = dict(code=digest(__file__),predictions=digest(out/"predictions.json"))
    try:
        for key,root,seed in (("previous",A,A_SEED),("holdout",out,SEED)):
            result[key] = evaluate(out,key,root,seed,index,seen,env)
    finally:
        env.close()
    assert len(seen)==272
    write_json(out/"summary.json",result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
