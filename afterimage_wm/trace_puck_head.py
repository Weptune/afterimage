"""Follow one common shot from the hidden cut into the frozen outcome head."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .trace_puck_position import (ALL_MODEL_SPECS, BASES, DEVICE, EPOCHS, NAME, OUT, PILOT,
    AfterimageWorldModel, Encoder, FrozenDINOVisualProbe, digest, evaluate_family, inputs,
    load_frozen, write_json, GRID_MM)


@torch.inference_mode()
def follow(net, head, family, z, old):
    n = len(GRID_MM)
    center = n//2
    assert GRID_MM[center] == 0
    cut = family["first"].shape[1]
    collected = {}
    step = -1

    def keep(key, a):
        collected[key] = a[center::n].float().cpu().numpy()

    def hook(module, args):
        nonlocal step
        if len(args[0]) == 4*n:
            step += 1
            if step == cut:
                np.testing.assert_array_equal(args[0][center::n].cpu().numpy(), old["imagined_grid_cut"])
            if step in (cut+1, cut+4):
                keep("follow_"+str(step-cut), args[0])

    def terminal(module, args):
        keep("terminal", args[0])

    def conv(key):
        def after(module, args, result):
            keep(key, result.permute(0,2,3,1).flatten(1,2))
        return after

    def hidden(module, args, result):
        keep("penultimate", result)
        collected["all_penultimate"] = result.float().view(4,n,-1).cpu().numpy()

    h = net.outcome_head
    handles = [net.in_proj.register_forward_pre_hook(hook),
               h.register_forward_pre_hook(terminal),
               h.mlp[1].register_forward_hook(hidden)]
    handles += [h.conv[i].register_forward_hook(conv(f"conv_{j}"))
                for j,i in enumerate((1,3,5),1)]
    try:
        pred = evaluate_family(net, head, family, z, "imagined", DEVICE)
    finally:
        for handle in handles:
            handle.remove()
    np.testing.assert_array_equal(pred[..., :2], old["imagined_scores"])
    collected["center_scores"] = pred[:,center,:2]
    return collected


def run(out):
    torch.set_num_threads(3)
    root = out/"follow"
    root.mkdir(exist_ok=False)
    index = json.loads((out/"index.json").read_text())
    path = PILOT/f"epoch_{EPOCHS:02d}.pt"
    assert digest(path) == index["checkpoint"]
    net = AfterimageWorldModel(ALL_MODEL_SPECS[NAME])
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state_dict"])
    net.eval().requires_grad_(False).to(DEVICE)
    hashes = {}
    head = load_frozen(FrozenDINOVisualProbe(), "frozen_visual_probe.pt", DEVICE, hashes)
    enc = Encoder(hashes)
    assert hashes == index["weights"]
    files = {}
    with torch.inference_mode():
        for name,base in BASES.items():
            (root/name).mkdir()
            meta = json.loads((base/"manifest.json").read_text())
            cache = None if name == "fresh" else json.loads((base/"features/index.json").read_text())
            for i in range(len(meta["families"])):
                family, z = inputs(base,i,meta,cache,enc)
                src = out/name/f"{i:03d}.npz"
                assert digest(src) == index["sets"][name]["files"][src.name]
                with np.load(src) as old:
                    row = follow(net,head,family,z,old)
                dst = root/name/src.name
                np.savez(dst,**row)
                files[dst.relative_to(root).as_posix()] = digest(dst)
                if (i+1)%16==0:
                    print(name, i+1, flush=True)
    write_json(root/"index.json",dict(trace=digest(out/"index.json"),code=digest(__file__),files=files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
