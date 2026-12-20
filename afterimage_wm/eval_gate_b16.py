"""Run the unchanged B1.5 planner on a pair of fixed checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .build_gate_b15 import DEFAULT_ROOT, GRID_MM, digest, write_json
from .data_gate_b16 import ROOT, manifest_at
from .diagnose_b15_trace import trace, SWAPS
from .eval_gate_b15 import (MODES, FIELDS, FrozenDINOVisualProbe, encode, evaluate_family,
                            load_frozen, read_inputs)
from .train_gate_b16 import (ALL_MODEL_SPECS, AfterimageWorldModel, CKPT_DIR, EPOCHS,
                             NAME, PILOT, SEED)

DEVICE = torch.device("cuda")


def crossed_inputs(base, weights):
    """Rebuild the grid from commands. Exclude simulator labels and all future images."""
    meta = manifest_at(base)
    cache = json.loads((base/"features/index.json").read_text())
    if (cache["dataset_sha256"] != digest(base/"manifest.json") or
            cache["weights"] != weights["dinov2_vits14_pretrain.pth"]):
        raise ValueError("Stale feature cache")
    inputs, features = [], []
    for i in range(len(meta["families"])):
        src, z = base/f"frames_{i:03d}.npz", base/f"features/z_{i:03d}.npy"
        if digest(src) != meta["sha256"][src.name] or digest(z) != cache["hashes"][z.name]:
            raise ValueError(src)
        with np.load(src) as f:
            home = f["home"]
            menu = np.repeat(f["menu"][:1], len(GRID_MM), axis=0)
            # The replay adds offsets to the original home command before
            # rounding to float32. Avoid double rounding near router ties.
            home_y = meta["families"][i]["layout"]["home_xy"][1]
            assert np.float32(home_y) == home[1]
            menu[:, :, 1] = home_y + GRID_MM[:, None]/1000
            inputs.append(dict(first=f["first"], home=home, menu=menu))
            ids = f["frame_ids"][:, 0, :7]
            features.append(torch.from_numpy(np.load(z, mmap_mode="r")[ids]))
    return inputs, features


def forecast(net, probe, inputs, features, mode, inspect=False):
    pred = np.stack([evaluate_family(net, probe, family, z, mode, DEVICE)
                     for family, z in zip(inputs, features, strict=True)])
    values = {mode: pred}
    if inspect:
        # Replicate the B1.5 private-slot transplant with matched donors.
        for iv in SWAPS:
            swapped = [trace(net, probe, f, z, mode, iv)["pred"]
                       for f, z in zip(inputs, features, strict=True)]
            values[f"{mode}_{iv}"] = np.stack(swapped)
    return values


def terminal_control(net, probe, inputs, features):
    """Diagnostic only. Compare predicted and real endpoints on the same 11 shots."""
    base = ROOT/"val"
    results = {mode: [] for mode in MODES}
    results["real"] = []
    for i, (family, z) in enumerate(zip(inputs, features, strict=True)):
        with np.load(base/f"frames_{i:03d}.npz") as f:
            commands = dict(family, menu=f["menu"])
            ids = f["frame_ids"][:, :, -1]
        for mode in MODES:
            results[mode].append(evaluate_family(net, probe, commands, z, mode, DEVICE)[..., :2])
        bank = np.load(base/f"features/z_{i:03d}.npy", mmap_mode="r")
        end = torch.from_numpy(bank[ids.flatten()]).to(DEVICE).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net.outcome_head(end)
        p = torch.stack([out[k].float().sigmoid() for k in ("exit_logit", "collision_logit")], -1)
        results["real"].append(p.cpu().numpy().reshape(*ids.shape, 2))
    return {"terminal_"+k: np.stack(v) for k, v in results.items()}


@torch.inference_mode()
def run(pilot):
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    log = json.loads((pilot/"train.json").read_text())
    last = log["history"][-1]
    if last["epoch"] != EPOCHS or last["updates"] != 580 or last["examples"] != 6080:
        raise ValueError("Incomplete training")
    for name, sha in log["files"].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError(name)
    out = pilot/"eval"
    out.mkdir(exist_ok=True)
    hashes = {}
    probe = load_frozen(FrozenDINOVisualProbe(), "frozen_visual_probe.pt", DEVICE, hashes)
    old = load_frozen(AfterimageWorldModel(ALL_MODEL_SPECS[NAME]), f"{NAME}_s{SEED}.pt", DEVICE, hashes)
    new = AfterimageWorldModel(ALL_MODEL_SPECS[NAME])
    path = pilot/f"epoch_{EPOCHS:02d}.pt"
    if digest(path) != last["sha256"]:
        raise ValueError(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert (state["epoch"], state["seed"], state["model_name"]) == (EPOCHS, SEED, NAME)
    new.load_state_dict(state["state_dict"], strict=True)
    new.to(DEVICE).eval()
    archive = DEFAULT_ROOT/"predictions/persistent_mem.npz"
    archived_meta = json.loads(archive.with_suffix(".json").read_text())
    inputs = read_inputs(DEFAULT_ROOT)
    features = encode(inputs, DEVICE, hashes)
    assert hashes == archived_meta["weights"] and digest(archive) == archived_meta["sha256"]
    assert log["probe"] == hashes["frozen_visual_probe.pt"]
    assert log["training"] == digest(ROOT/"train/manifest.json")
    meta = dict(old_weights=hashes, pilot=last["sha256"], fields=FIELDS, files={}, datasets={})
    for split in ("b15", "val", "train"):
        if split == "b15":
            meta["datasets"][split] = digest(DEFAULT_ROOT/"dataset.json")
            assert meta["datasets"][split] == archived_meta["dataset"]
        else:
            inputs, features = crossed_inputs(ROOT/split, hashes)
            meta["datasets"][split] = digest(ROOT/split/"manifest.json")
        for tag, net in (("old", old), ("pilot", new)):
            if tag == "old" and split == "train":
                continue
            values = {}
            for mode in MODES:
                result = forecast(net, probe, inputs, features, mode, inspect=(split=="b15"))
                if split == "b15" and tag == "old":
                    with np.load(archive) as f:
                        np.testing.assert_allclose(result[mode], f[mode], atol=1e-6, rtol=0)
                    with np.load(DEFAULT_ROOT.parent/f"diagnostics/persistent_mem_{mode}.npz") as f:
                        for iv in SWAPS:
                            np.testing.assert_allclose(result[f"{mode}_{iv}"], f[iv+"_pred"], atol=1e-6, rtol=0)
                values.update(result)
                print(split, tag, mode, "done", flush=True)
            if split == "val":
                values.update(terminal_control(net, probe, inputs, features))
            dst = out/f"{split}_{tag}.npz"
            np.savez_compressed(dst, **values)
            meta["files"][dst.name] = digest(dst)
            write_json(out/"forecasts.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, default=PILOT)
    run(p.parse_args().pilot)
