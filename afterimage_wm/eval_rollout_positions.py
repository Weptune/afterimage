"""Locked Experiment B predictions. Initial RGB and proposed first push only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .build_rollout_positions import SEED
from .build_position_holdout import SEED as A_SEED
from .position_head import imagined_prefix, patches, predict
from .train_rollout_positions import (A, ARMS, OUT, DEVICE, BACKBONE, EPOCHS, backbone,
                                      commands, coords, digest, load_heads, validate, write_json)
from .trace_puck_position import Encoder


def load_models(out):
    fit = out/"fit"
    spec = json.loads((fit/"training.json").read_text())
    assert spec["code"] == digest(Path(__file__).with_name("train_rollout_positions.py"))
    assert spec["head_lock"] == digest(A/"heads/locked.json")
    assert spec["pilot"] == digest(BACKBONE)
    assert spec["targets"] == digest(out/"positions.npz")
    assert spec["steps"] == 32*EPOCHS
    models = {"A":backbone().eval().requires_grad_(False)}
    changes = {}
    for key in ARMS:
        path = fit/f"{key}.pt"
        assert digest(path) == spec["history"][key]["sha"]
        assert len(spec["history"][key]["epochs"]) == EPOCHS
        model = backbone()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
        updated = [name for name,param in model.named_parameters()
                   if not torch.equal(param,models["A"].get_parameter(name))]
        assert any(k.startswith("blocks.") for k in updated)
        assert not any(k.startswith(("router.","outcome_head.")) for k in updated)
        changes[key] = updated
        models[key] = model.eval().requires_grad_(False)
    return models,spec,changes


def read_branch(model,z,h,actions):
    """Match A's original batch shape, recording states only through the silent cut."""
    values = []
    def hook(module,args):
        # In the sparse step the branch grid projection is immediately followed
        # by the projection of its home reference. Other calls are ignored.
        if len(args[0]) == 4*51:
            values.append([args[0][::51]])
        elif values and len(values[-1])==1 and len(args[0])==4:
            values[-1].append(args[0])
    handle = model.in_proj.register_forward_pre_hook(hook)
    try:
        grid,ref = imagined_prefix(model,z,h,actions,siblings=51)
    finally:
        handle.remove()
    assert len(values)==actions.shape[1] and all(len(v)==2 for v in values)
    delta = [a-b for a,b in values[1:]]
    seq = torch.stack(delta,dim=1).cpu().numpy()
    return np.concatenate((seq,(grid-ref)[:,None]),axis=1)


@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    lock = validate(A)
    models,spec,changes = load_models(out)
    groups = {k:load_heads(A/"heads",k,lock["selected"]) for k in ("delta","dino")}
    hashes = {}
    enc = Encoder(hashes)
    enc.net.requires_grad_(False)
    assert hashes["dinov2_vits14_pretrain.pth"] == json.loads((A/"predictions.json").read_text())["weights"]["dinov2_vits14_pretrain.pth"]
    beta,unit = (torch.tensor(spec[k]) for k in ("beta","unit"))
    index = dict(encoder=hashes,training=digest(out/"fit/training.json"),changes=changes,
                 code=digest(__file__),files={})
    for split,root,seed in (("previous",A,A_SEED),("holdout",out,SEED)):
        base = root/"holdout/val"
        m = json.loads((base/"manifest.json").read_text())
        assert m["seed"]==seed and len(m["families"])==64
        values = {"dino":[]}
        for i in range(64):
            src = base/f"frames_{i:03d}.npz"
            assert digest(src)==m["sha256"][src.name]
            with np.load(src) as f:
                first = np.tile(f["first"],(2,1,1))
                home = np.tile(f["home"],(4,1))
                rgb = f["rgb"][f["frame_ids"][::2,0,0]]
            z = enc(rgb).repeat_interleave(2,0)
            cmd = commands(home,first)
            values["dino"].append(predict(groups["dino"],patches(z.cpu().numpy(),home),cmd))
            t = first.shape[1]
            avg,sd = coords(cmd,beta,unit,t)
            for key,model in models.items():
                grid = read_branch(model,z,home,first)
                x = patches(grid.reshape(-1,196,384),np.repeat(home,t,axis=0))
                correction = torch.stack([head.correction(x) for head in groups["delta"]]).mean(0)
                xy = avg+sd*correction.view(4,t,2)
                # Reuse A's exact command and calibration convention at the cut.
                xy[:,-1] = torch.from_numpy(predict(groups["delta"],x.view(4,t,9,384)[:,-1],cmd))
                values[f"{key}_{i}"] = xy.numpy()
            if (i+1)%16 == 0:
                print(split,i+1,"layouts",flush=True)
        dst = out/f"{split}.npz"
        np.savez(dst,**values)
        index["files"][split] = dict(manifest=digest(base/"manifest.json"),sha=digest(dst))
        write_json(out/"predictions.json",index)
    validate(A)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
