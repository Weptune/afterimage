"""Frozen ViT-S/14 tap points for a sub-patch localization diagnostic."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from .build_position_holdout import OUT as A
from .build_rollout_positions import OUT as B
from .diagnose_b15_heads import Encoder
from .dino_precision_data import OUT, digest, write_json
from .probe_puck_position import registered
from .trace_puck_position import BASES

SOURCES = dict(train=BASES["train"], dev=BASES["dev"], old_a=A/"holdout/val",
               old_b=B/"holdout/val", new=OUT/"holdout")
LAYERS = ("patch","block1","block3","block6","block9","final")
SHIFTS = [(0,0)]+[p for p in itertools.product((-5,0,5), repeat=2) if p!=(0,0)]
FOCAL = 98/np.tan(np.deg2rad(22))


def project(xy):
    """World meters to image pixels at the top of the cylinder, origin at pixel centers."""
    x,y = xy[...,0],xy[...,1]+.14
    den = (1.12-.046)*.992+y*.126
    return 97.5+FOCAL*np.stack((x/den,-(.992*y-.126*(1.12-.046))/den),-1)


def unproject(uv):
    x,y = (uv[...,0]-97.5)/FOCAL,(97.5-uv[...,1])/FOCAL
    d = (1.12-.046)/(.992-.126*y)
    return np.stack((x*d,-.14+d*(.126+.992*y)),-1)


def anchors(home,shift):
    # The nominal point depends on table calibration only, never a label or detected color.
    uv = project(home.astype(float)+[.135,0])+shift
    edge = np.rint((uv+.5)/14).astype(int)
    assert edge.min()>0 and edge.max()<14
    return edge*14-.5, edge[:,1,None]*14+edge[:,0,None]+np.array([-15,-14,-1,0])


def inputs(base,new):
    index = json.loads((base/("index.json" if new else "manifest.json")).read_text())
    keys = index["files" if new else "sha256"]
    rows = []
    for i in range(64 if new else len(index["families"])):
        path = base/(("inputs" if new else "frames")+f"_{i:03d}.npz")
        assert digest(path)==keys[path.name]
        with np.load(path) as f:
            images = f["rgb"] if new else f["rgb"][f["frame_ids"][::2,0,0]]
            rows.append((images,f["home"],f["first"][:,:2]))
    rgb,home,first = map(np.stack,zip(*rows))
    return rgb.reshape(-1,196,196,3),np.repeat(home,2,0),np.repeat(first,2,0)


def translate(rgb,dx,dy):
    if dx==0 and dy==0:
        return rgb
    # Training only. Translate each frame as a whole with edge padding.
    rows = (np.arange(196)-dy).clip(0,195)
    cols = (np.arange(196)-dx).clip(0,195)
    return rgb[:,rows[:,None],cols]


@torch.inference_mode()
def tapped(encoder,rgb,home,shift):
    anchor,idx = anchors(home,shift)
    result = {"anchor":anchor}
    handles = []
    def tap(key):
        def hook(module,args,out):
            # Non-chunked DINOv2 ViT-S/14. Omit the class token.
            grid = out[:,-196:]
            assert grid.shape==(len(rgb),196,384)
            result[key] = grid[torch.arange(len(rgb))[:,None],idx].float().cpu().numpy()
        return hook
    net = encoder.net
    handles.append(net.patch_embed.register_forward_hook(tap("patch")))
    for i in (1,3,6,9):
        handles.append(net.blocks[i-1].register_forward_hook(tap(f"block{i}")))
    try:
        final = encoder(rgb).cpu().numpy().astype(np.float32)
    finally:
        for h in handles:
            h.remove()
    result["final"] = final[np.arange(len(rgb))[:,None],idx]
    if shift==(0,0):
        result["registered"] = registered(final,home.astype(float)).astype(np.float32)
    return result


def encode(encoder,rgb,home,shift):
    batches = [tapped(encoder,rgb[i:i+32],home[i:i+32],shift) for i in range(0,len(rgb),32)]
    return {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}


@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    folder = out/"features"
    folder.mkdir(parents=True,exist_ok=False)
    hashes = {}
    enc = Encoder(hashes)
    enc.net.requires_grad_(False)
    enc.net.eval()
    assert next(iter(hashes.values())) == json.loads((BASES["train"]/"features/index.json").read_text())["weights"]
    index = dict(encoder=hashes,code=digest(__file__),shifts=SHIFTS,files={})
    for name,base in SOURCES.items():
        if name=="new":
            base = out/"holdout"
        rgb,home,first = inputs(base,name=="new")
        for j,shift in enumerate(SHIFTS if name=="train" else [(0,0)]):
            vals = encode(enc,translate(rgb,*shift),home,shift)
            if j==0:
                vals.update(home=home,first=first)
            if name=="train" and j==0:
                ref = enc(rgb[:32]).cpu().numpy().astype(np.float32)
                _,ids = anchors(home[:32],shift)
                np.testing.assert_array_equal(vals["final"][:32],ref[np.arange(32)[:,None],ids])
            p = folder/f"{name}_{j}.npz"
            np.savez(p,**vals)
            index["files"][p.name] = digest(p)
            print(name,shift,len(rgb),"images",flush=True)
    assert not enc.net.training and not any(p.requires_grad for p in enc.net.parameters())
    write_json(folder/"index.json",index)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
