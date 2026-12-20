"""Frozen perception and B's per-step imagined branch signal. No future frames or labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .build_early_geometry import COUNT, OUT, SEED, digest, write_json
from .dino_patch_position import position
from .dino_precision_data import OUT as DINO
from .train_rollout_positions import (A, OUT as B, ROOT, DEVICE, backbone, rollout, commands,
                                       load_heads, coords, validate)
from .diagnose_b15_heads import Encoder
from .position_head import patches, predict
from .puck_position import initial_xy


def scenes(out,split):
    if split=="test":
        base = out/"test"
        idx = json.loads((base/"index.json").read_text())
        assert idx["seed"]==SEED and idx["code"]==digest(Path(__file__).with_name("build_early_geometry.py"))
        for i in range(COUNT):
            p = base/f"inputs_{i:03d}.npz"
            assert digest(p)==idx["files"][p.name]
            with np.load(p) as f:
                yield f["rgb"],f["home"],f["first"]
    else:
        base = ROOT/"train" if split=="train" else B/"holdout/val"
        meta = json.loads((base/"manifest.json").read_text())
        for i in range(64):
            p = base/f"frames_{i:03d}.npz"
            assert digest(p)==meta["sha256"][p.name]
            with np.load(p) as f:
                yield f["rgb"][f["frame_ids"][::2,0,0]], f["home"], f["first"]


def frozen():
    validate(A)
    m = json.loads((B/"fit/training.json").read_text())
    path = B/"fit/trajectory.pt"
    assert digest(path)==m["history"]["trajectory"]["sha"]
    model = backbone()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    group = [v.to(DEVICE) for v in load_heads(A/"heads","delta","wide")]
    direct = load_heads(A/"heads","dino","wide")
    scale = tuple(torch.tensor(m[k],device=DEVICE) for k in ("beta","unit"))
    return model.eval().requires_grad_(False), group, direct, scale


@torch.inference_mode()
def observe(encoder,detector,visual,rgb,home,first):
    # Two starts. Each immutable starting grid forks into two independent pushes.
    model,heads,direct,scale = visual
    inputs = []
    hook = encoder.net.patch_embed.register_forward_hook(lambda m,a,z: inputs.append(z.cpu().numpy()))
    try:
        z0 = encoder(rgb)
    finally:
        hook.remove()
    xy = position(inputs[0],np.tile(home,(2,1)),detector)
    xy[:,0] -= 330.0  # home-relative to bridge-relative millimeters
    z = z0.float().repeat_interleave(2,0)
    h,push = np.tile(home,(4,1)),np.tile(first,(2,1,1))
    cmd = commands(h,push)
    direct_xy = predict(direct,patches(z.cpu().numpy(),h),cmd)
    h_gpu,p_gpu = (torch.tensor(v,device=DEVICE) for v in (h,push))
    correction = rollout(model,heads,z,h_gpu,p_gpu)
    base,sd = coords(cmd.to(DEVICE),*scale,p_gpu.shape[1])
    imagined = (base+sd*correction).cpu().numpy()
    return dict(start=np.repeat(xy,2,0),cmd=cmd.numpy(),early_b=imagined[:,:6],
                stop_b=imagined[:,-1],direct_dino=direct_xy,home=home,steps=len(first[0]),
                rgb_start=np.repeat([initial_xy(frame,home) for frame in rgb],2,axis=0))


def run(out):
    torch.set_num_threads(2)
    hashes = {}
    encoder = Encoder(hashes)
    encoder.net.eval().requires_grad_(False)
    assert hashes==json.loads((DINO/"features/index.json").read_text())["encoder"]
    path = DINO/"patch_linear.npz"
    assert digest(path)==digest(Path("docs/evidence/afterimage-wm-dino-precision/patch_linear.npz"))
    visual = frozen()
    record = dict(code=digest(__file__),encoder=hashes,readout=digest(path),
                  rollout=digest(B/"fit/trajectory.pt"),heads=digest(A/"heads/locked.json"),files={})
    with np.load(path) as detector:
        for split in ("train","previous","test"):
            outputs = []
            for i,scene in enumerate(scenes(out,split)):
                outputs.append(observe(encoder,detector,visual,*scene))
                if (i+1)%32==0:
                    print(split,i+1,flush=True)
            f = out/f"{split}_features.npz"
            np.savez(f,**{k:np.stack([row[k] for row in outputs]) for k in outputs[0]})
            record["files"][split] = digest(f)
            write_json(out/"features.json",record)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
