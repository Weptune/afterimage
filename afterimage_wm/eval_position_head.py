"""Frozen planner evaluation on the new layouts. No truth files opened here."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .build_position_holdout import OUT, SEED
from .fit_position_head import BACKBONE, source_hashes, TRACE
from .position_head import SOURCES, load_heads, patches, commands, imagined_prefix, recommend
from .trace_puck_position import (Encoder, DEVICE, NAME, FrozenDINOVisualProbe, capture, load_frozen,
                                  ALL_MODEL_SPECS, AfterimageWorldModel, GRID_MM, digest, write_json)


def validate(out):
    spec = json.loads((out/"heads/locked.json").read_text())
    assert spec["code"] == source_hashes()
    assert spec["checkpoint"] == digest(BACKBONE)
    assert digest(TRACE/"index.json") == spec["trace"]
    for name,sha in spec["weights"].items():
        assert digest(out/"heads"/name) == sha
    return spec


@torch.inference_mode()
def run(out):
    torch.set_num_threads(3)
    spec = validate(out)
    base = out/"holdout/val"
    meta = json.loads((base/"manifest.json").read_text())
    assert meta["seed"] == SEED and len(meta["families"]) == 64
    net = AfterimageWorldModel(ALL_MODEL_SPECS[NAME])
    net.load_state_dict(torch.load(BACKBONE,map_location="cpu",weights_only=True)["state_dict"])
    net.eval().requires_grad_(False).to(DEVICE)
    hashes = {}
    head = load_frozen(FrozenDINOVisualProbe(), "frozen_visual_probe.pt", DEVICE, hashes)
    encoder = Encoder(hashes)
    encoder.net.requires_grad_(False)
    assert hashes == json.loads((TRACE/"index.json").read_text())["weights"]
    group = load_heads(out/"heads","delta",spec["selected"])
    output = {k:[] for k in (*SOURCES,"native","command","prefix_xy","prefix_aim","home")}
    for i, family in enumerate(meta["families"]):
        path = base/f"frames_{i:03d}.npz"
        assert digest(path) == meta["sha256"][path.name]
        with np.load(path) as f:
            home, first = f["home"], f["first"]
            start = f["rgb"][f["frame_ids"][::2,0,0]]
            menu = np.repeat(f["menu"][:1],len(GRID_MM),axis=0)
        home_y = family["layout"]["home_xy"][1]
        assert np.float32(home_y) == home[1]
        menu[:,:,1] = home_y + GRID_MM[:,None]/1000
        z = encoder(start).cpu().repeat_interleave(2,0)
        h = np.tile(home,(4,1))
        push = np.tile(first,(2,1,1))
        # Standalone planner never sees the second shot, outcomes or actual future images.
        branch, ref = imagined_prefix(net,z,h,push)
        xy,aim = recommend(group,branch,ref,h,push)
        output["prefix_xy"].append(xy)
        output["prefix_aim"].append(aim)
        # Match the archived 51-candidate extraction for direct comparison and controls.
        ctx = dict(home=home, first=first, menu=menu)
        rows, pred = capture(net,head,ctx,z[:,None],"imagined")
        if i == 0:
            b,r = imagined_prefix(net,z,h,push,siblings=len(menu))
            np.testing.assert_array_equal(b,rows["grid_cut"])
            np.testing.assert_array_equal(r,rows["reference"])
        output["command"].append(commands(h,push).numpy())
        output["native"].append(pred[...,0])
        output["home"].append(h)
        for k,key in SOURCES.items():
            grid = z.numpy() if k == "dino" else rows[key.removeprefix("imagined_")]
            output[k].append(patches(grid,h).numpy())
        if (i+1)%8==0:
            print(i+1,"holdout layouts",flush=True)
    validate(out)
    dest = out/"predictions.npz"
    np.savez(dest,**output)
    write_json(out/"predictions.json",dict(frozen=digest(out/"heads/locked.json"),
               code=digest(__file__),manifest=digest(base/"manifest.json"),file=digest(dest),
               weights=hashes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
