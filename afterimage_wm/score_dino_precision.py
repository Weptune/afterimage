"""Frozen position recovery and propagation through a common, fixed one-push predictor."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .dino_precision_data import SEED
from .encode_dino_precision import inputs
from .fit_dino_precision import features, decode, SOURCES, OUT, digest, write_json
from .fit_puck_position import dataset, score
from .puck_position import OUT as SMALL, SEEDS, PuckPredictor, initial_xy
from .position_head import load_heads, predict, commands
from .build_position_holdout import OUT as A, SEED as SEED_A
from .build_rollout_positions import SEED as SEED_B
from .trace_puck_position import BASES
from .score_gate_b15 import TRIPLETS, bootstrap


def labels(out,name,seen):
    if name!="new":
        data = dataset(SOURCES[name],(64,SEED_A if name=="old_a" else SEED_B),seen)
        return data, data["starts"][:,::2]
    src = out/"holdout"
    index = json.loads((src/"index.json").read_text())
    assert index["code"]==digest(Path(__file__).with_name("dino_precision_data.py"))
    assert index["seed"]==SEED
    xy,y,u,short = [],[],[],[]
    for i in range(64):
        p = src/f"labels_{i:03d}.npz"
        assert digest(p)==index["files"][p.name]
        with np.load(p) as f:
            xy.append(f["start"])
            y.append(f["hidden"])
            short.append(f["limited"])
            u.append(f["exits"][:,TRIPLETS].mean(-1))
        with np.load(src/f"inputs_{i:03d}.npz") as f:
            home = tuple(f["home"])
            assert home not in {tuple(np.float32(x)) for x in seen}
            seen.add(home)
    y = np.array(y)
    # For existing score() this field is only a comparison policy. Use
    # the actual calibrated rule, as in the original reports.
    from .score_gate_b15 import aim_from_rgb
    rgb,home,first = inputs(src,True)
    rule = [aim_from_rgb(frame,h,a) for frame,h,push in zip(rgb,home,first) for a in push]
    return dict(y=y,utility=np.array(u),limited=np.array(short),rgb=np.reshape(rule,(-1,4))),np.array(xy)


def localization(pred,truth):
    delta = pred-truth
    y = abs(delta[...,1])
    return dict(x=float(abs(delta[...,0]).mean()),y=float(y.mean()),p90=float(np.percentile(y,90)),
                distance=float(np.linalg.norm(delta,axis=-1).mean()),within1=int((y<=1).sum()),
                ci=bootstrap(y),predicted=pred.tolist())


def paired(a,b,target):
    def err(m):
        return abs(np.array(m["initial"]["predicted"])[...,1]-target[...,1])
    start = err(a)-err(b)
    ds = (np.array(a["selected_exits"])-np.array(b["selected_exits"]))/3
    return dict(delta_y=float(start.mean()),y_ci=bootstrap(start),
                delta_exits=float(ds.mean()),success_ci=bootstrap(ds))


def calibrated_controls():
    folder = SMALL/"fit"
    meta = json.loads((folder/"setup.json").read_text())
    models = []
    for seed in SEEDS:
        p = folder/f"puck_{seed}.pt"
        assert digest(p)==meta["weights"][p.name]
        models.append(PuckPredictor.load(p).requires_grad_(False))
    spec = json.loads((A/"heads/locked.json").read_text())
    for seed in SEEDS:
        path = A/"heads"/f"dino_wide_{seed}.pt"
        assert digest(path)==spec["weights"][path.name]
    return models,load_heads(A/"heads","dino","wide")


def propagate(models,position,cmd):
    x = torch.cat((torch.tensor(position.reshape(-1,2),dtype=torch.float32).repeat_interleave(2,0),cmd),1)
    return np.mean([model(x).numpy() for model in models],axis=0).reshape(-1,4,2)


@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    folder,read = out/"features",out/"readouts"
    spec = json.loads((read/"lock.json").read_text())
    assert spec["features"]==digest(folder/"index.json")
    assert spec["code"]==digest(Path(__file__).with_name("fit_dino_precision.py"))
    matched = json.loads((read/"matched.json").read_text())
    assert matched["code"]==digest(Path(__file__).with_name("registered_dino_control.py"))
    methods = dict(spec["methods"],registered_aug=matched)
    models,head = calibrated_controls()
    report = dict(code=digest(__file__),readout=digest(read/"lock.json"),
                  matched=digest(read/"matched.json"),best_layer=spec["best_layer"],
                  best_final=spec["best_final"])
    seen = set()
    for base in BASES.values():
        meta = json.loads((base/"manifest.json").read_text())
        seen.update(tuple(f["layout"]["home_xy"]) for f in meta["families"])
    assert len(seen)==144
    for name in ("old_a","old_b","new"):
        row = features(folder,name)
        h = np.repeat(row["home"],2,axis=0)
        cmd = commands(h,row["first"].reshape(-1,2,2))
        pos,stops = {},{}
        for k,m in methods.items():
            path = read/f"{k}.npz"
            assert digest(path)==m["sha"]
            with np.load(path) as fit:
                pos[k] = decode(fit,row).reshape(-1,2,2)
            stops[k] = propagate(models,pos[k],cmd)
        # The only RGB and privileged inputs below are for the explicit controls.
        reg = np.repeat(row["registered"],2,0)
        stops["direct"] = predict(head,torch.from_numpy(reg),cmd).reshape(-1,4,2)
        src = out/"holdout" if name=="new" else SOURCES[name]
        rgb,home,_ = inputs(src,name=="new")
        np.testing.assert_array_equal(home,row["home"])
        pos["rgb"] = np.stack([initial_xy(im,t) for im,t in zip(rgb,home)]).reshape(-1,2,2)
        stops["rgb"] = propagate(models,pos["rgb"],cmd)
        # Open the scoring labels only after estimates are committed.
        data,truth = labels(out,name,seen)
        pos["ideal"] = truth
        stops["ideal"] = propagate(models,truth,cmd)
        pos["nominal"] = np.broadcast_to([135.,0.],truth.shape)
        stops["nominal"] = propagate(models,pos["nominal"],cmd)
        pos["swap"] = pos[spec["best_layer"]][:,::-1].copy()
        stops["swap"] = propagate(models,pos["swap"],cmd)
        result = {}
        print(name,flush=True)
        for k,xy in stops.items():
            d = score(xy[...,1],data,xy)
            if k in pos:
                d["initial"] = localization(pos[k],truth)
            result[k] = d
            print(k,*(round(d.get("initial",{}).get(p,0),3) for p in ("x","y")),
                  round(d["y_mae"],2),d["exits"],flush=True)
        if name!="new":
            a,b = (692,548) if name=="old_a" else (686,532)
            assert (result["rgb"]["exits"],result["direct"]["exits"]) == (a,b)
        best = spec["best_layer"]
        pairs = [(best,k) for k in ("registered","registered_aug","final_aug","rgb",
                                     best.removesuffix("_aug"))]
        pairs += [("final_aug","final"),("final_aug","registered_aug"),("final","registered")]
        report[name] = dict(methods=result,truth=truth.tolist(),hidden=data["y"].tolist(),
                            limited=data["limited"].tolist(),oracle=round(3*data["utility"].max(-1).sum()),
                            paired={f"{a} minus {b}":paired(result[a],result[b],truth) for a,b in pairs})
    assert len(seen)==336
    write_json(out/"results.json",report)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
