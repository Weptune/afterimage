"""Capture frozen B1.6 rollout inputs. No training or simulator labels in this pass."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .build_gate_b15 import GRID_MM, digest, write_json
from .diagnose_b15_heads import Encoder
from .eval_gate_b15 import MODES, FrozenDINOVisualProbe, evaluate_family, load_frozen
from .puck_position import OUT as POSITION
from .train_gate_b16 import ROOT, PILOT, NAME, EPOCHS, AfterimageWorldModel, ALL_MODEL_SPECS

OUT = Path("runs/gate-b16-position-trace")
BASES = dict(train=ROOT/"train", dev=ROOT/"val", fresh=POSITION/"fresh/val")
DEVICE = torch.device("cuda")


def inputs(base, i, meta, cache, enc):
    path = base/f"frames_{i:03d}.npz"
    assert digest(path) == meta["sha256"][path.name]
    with np.load(path) as f:
        home, first, ids = f["home"], f["first"], f["frame_ids"][:, 0, :7]
        menu = np.repeat(f["menu"][:1], len(GRID_MM), axis=0)
        if cache is None:
            # Only observable frames, deduplicated in the same layout.
            unique, inverse = np.unique(ids, return_inverse=True)
            z = enc(f["rgb"][unique]).cpu()[inverse.reshape(ids.shape)]
        else:
            path = base/"features"/f"z_{i:03d}.npy"
            assert digest(path) == cache["hashes"][path.name]
            z = torch.from_numpy(np.load(path, mmap_mode="r")[ids])
    assert torch.equal(z[::2, 0], z[1::2, 0]) and torch.equal(z[:, 6], z[:1, 6].expand(4,-1,-1))
    # Match the archived command rounding exactly.
    home_y = meta["families"][i]["layout"]["home_xy"][1]
    assert np.float32(home_y) == home[1]
    menu[:, :, 1] = home_y + GRID_MM[:, None]/1000
    return dict(home=home, first=first, menu=menu), z


def capture(net, head, family, z, mode):
    """Read the first sibling at each common-prefix step of the full 51-shot rollout."""
    n = len(family["menu"])
    start = 0 if mode == "imagined" else 6
    cut = len(family["first"][0]) - start
    stages = {0:"initial", 1:"aim", 2:"strike", 3:"retract", 6:"hidden"} if start == 0 else {0:"hidden"}
    stages[cut] = "cut"
    store = {}
    step = -1
    def save(key, x):
        store[key] = x.detach().float().clone()

    def grid_hook(module, args, output):
        nonlocal step
        if args[0].shape[0] != 4*n:
            return
        step += 1
        if step not in stages:
            return
        grid = args[0][::n]
        assert torch.equal(grid, args[0][n-1::n])
        name = stages[step]
        if step == 0 and start == 0:
            save("projection", output[::n])
        if name != "initial" and not (start == 6 and step == 0):
            save("grid_"+name, grid)
        if step == cut:
            # The in_proj call immediately after this one is on the shared reference.
            save("delta", grid)

    def ref_hook(module, args):
        if step == cut and len(args[0]) == 4 and "reference" not in store:
            save("reference", args[0])
            store["delta"] -= store["reference"]

    def slots_hook(module, args):
        if args[0].shape[0] == 4*n and step in stages:
            save("slots_"+stages[step], args[3][::n])

    handles = [net.in_proj.register_forward_hook(grid_hook),
               net.in_proj.register_forward_pre_hook(ref_hook),
               net.blocks[0].register_forward_pre_hook(slots_hook)]
    try:
        pred = evaluate_family(net, head, family, z, mode, DEVICE)
    finally:
        for h in handles:
            h.remove()
    assert step == cut+6 and "reference" in store
    assert torch.equal(store["slots_hidden"], store["slots_cut"])
    if start == 0:
        assert torch.equal(store["reference"][::2], store["reference"][1::2])
    result = {k:v.cpu().numpy() for k,v in store.items()}
    result["scores"] = pred[..., :2]
    return result, pred


@torch.inference_mode()
def run(out):
    torch.set_num_threads(3)
    out.mkdir(parents=True, exist_ok=False)
    forecast = json.loads((PILOT/"eval/forecasts.json").read_text())
    log = json.loads((PILOT/"train.json").read_text())
    for src, sha in log["files"].items():
        assert digest(Path(__file__).with_name(src)) == sha
    path = PILOT/f"epoch_{EPOCHS:02d}.pt"
    assert digest(path) == forecast["pilot"] == log["history"][-1]["sha256"]
    net = AfterimageWorldModel(ALL_MODEL_SPECS[NAME])
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    net.eval().requires_grad_(False).to(DEVICE)
    hashes = {}
    head = load_frozen(FrozenDINOVisualProbe(), "frozen_visual_probe.pt", DEVICE, hashes)
    enc = Encoder(hashes)
    enc.net.requires_grad_(False)
    assert all(sha == forecast["old_weights"][k] for k,sha in hashes.items())
    index = dict(checkpoint=forecast["pilot"], weights=hashes, code=digest(__file__), sets={})
    for name, base in BASES.items():
        folder = out/name
        folder.mkdir()
        meta = json.loads((base/"manifest.json").read_text())
        sha = digest(base/"manifest.json")
        cache, archive = None, None
        if name != "fresh":
            cache = json.loads((base/"features/index.json").read_text())
            assert cache["dataset_sha256"] == forecast["datasets"][base.name] == sha
            assert cache["weights"] == hashes["dinov2_vits14_pretrain.pth"]
            prior = PILOT/"eval"/f"{base.name}_pilot.npz"
            assert digest(prior) == forecast["files"][prior.name]
            with np.load(prior) as f:
                archive = {mode:f[mode] for mode in MODES}
        files = {}
        for i in range(len(meta["families"])):
            family, z = inputs(base, i, meta, cache, enc)
            record = {"dino":z[:,0].numpy(), "occluded":z[:,6].numpy()}
            for mode in MODES:
                rows, pred = capture(net, head, family, z, mode)
                if archive is not None:
                    np.testing.assert_allclose(pred, archive[mode][i], atol=1e-6, rtol=0)
                record.update({mode+"_"+k:v for k,v in rows.items()})
            target = folder/f"{i:03d}.npz"
            np.savez(target, **record)
            files[target.name] = digest(target)
            if (i+1)%8 == 0:
                print(name, i+1, "layouts", flush=True)
        index["sets"][name] = dict(manifest=sha, files=files, archived=archive is not None)
        write_json(out/"index.json", index)
    assert digest(path) == forecast["pilot"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    run(p.parse_args().out)
