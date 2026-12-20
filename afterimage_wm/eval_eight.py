"""Frozen eight-layout evaluation. Produce separate forecasts for memorization and transfer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .build_gate_b16 import ROOT, digest, write_json
from .eval_gate_b16 import DEVICE, crossed_inputs, forecast
from .eval_gate_b15 import MODES, FrozenDINOVisualProbe, load_frozen
from .overfit_gate_b16 import IDS, OUT, exact
from .train_gate_b16 import PILOT, NAME, SEED, ALL_MODEL_SPECS, AfterimageWorldModel, read_training


def load_model(base, record):
    path = base/f"epoch_{record['epoch']:02d}.pt"
    assert digest(path) == record["sha256"]
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert (ckpt["model_name"], ckpt["epoch"], ckpt["seed"]) == (NAME, record["epoch"], SEED)
    net = AfterimageWorldModel(ALL_MODEL_SPECS[NAME])
    net.load_state_dict(ckpt["state_dict"], strict=True)
    return net.to(DEVICE).eval()


def real_endpoints(net, data):
    """Privileged control on the exact 11-shot menu. No use during planning."""
    result = []
    for d in data:
        z = d["z"][d["ids"][:, :, -1].flatten()].float().to(DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net.outcome_head(z)
        result.append(torch.stack([p[k].float().sigmoid() for k in
                                   ("exit_logit", "collision_logit")], -1).cpu().numpy())
    return np.stack(result).reshape(len(data), 4, 11, 2)


@torch.inference_mode()
def run(out):
    torch.set_num_threads(3)
    log = json.loads((out/"train.json").read_text())
    pilot = json.loads((PILOT/"train.json").read_text())
    prior = json.loads((PILOT/"eval/forecasts.json").read_text())
    assert log["ids"] == IDS and log["history"][-1]["epoch"] in (20, 40)
    assert log["code"] == digest(Path(__file__).with_name("overfit_gate_b16.py"))
    assert log["files"] == pilot["files"]
    for name, sha in log["files"].items():
        assert digest(Path(__file__).with_name(name)) == sha
    assert log["training"] == digest(ROOT/"train/manifest.json") == prior["datasets"]["train"]
    assert digest(ROOT/"val/manifest.json") == prior["datasets"]["val"]
    assert pilot["history"][-1]["sha256"] == prior["pilot"]
    base = out/"eval"
    base.mkdir(exist_ok=True)
    meta = dict(ids=IDS, datasets=prior["datasets"], files={}, weights={})
    probe = load_frozen(FrozenDINOVisualProbe(), "frozen_visual_probe.pt", DEVICE, meta["weights"])
    assert meta["weights"]["frozen_visual_probe.pt"] == log["probe"]
    data_all = read_training(ROOT/"train")
    data = [data_all[i] for i in IDS]
    del data_all
    # Only the selected training contexts and validation contexts are scored.
    grids = {}
    for split in ("train", "val"):
        inputs, features = crossed_inputs(ROOT/split, prior["old_weights"])
        if split == "train":
            inputs, features = [inputs[i] for i in IDS], [features[i] for i in IDS]
            for f, d in zip(inputs, data):
                assert not np.isin(f["menu"][:, 0, 1], d["menu"][:, 0, 1]).any()
        grids[split] = inputs, features
    entries = [("pilot", PILOT, pilot["history"][-1])]
    for rec in log["history"]:
        if rec["epoch"] in (20, 40):
            entries.append((f"step{rec['updates']}", out, rec))
    for tag, folder, rec in entries:
        net = load_model(folder, rec)
        meta["weights"][tag] = rec["sha256"]
        values, _ = exact(net, probe, data, DEVICE)
        net.eval()
        if folder == out:
            file = out/f"epoch_{rec['epoch']:02d}.npz"
            assert digest(file) == rec["predictions"]
            with np.load(file) as f:
                for mode in MODES:
                    np.testing.assert_allclose(values[mode], f[mode], atol=1e-6, rtol=0)
        values["real"] = real_endpoints(net, data)
        print(tag, "exact commands and real endpoints", flush=True)
        for split, (inputs, features) in grids.items():
            if tag == "pilot":
                p = PILOT/f"eval/{split}_pilot.npz"
                assert digest(p) == prior["files"][p.name]
                with np.load(p) as f:
                    for mode in MODES:
                        values[f"{split}_{mode}"] = f[mode][IDS] if split=="train" else f[mode]
            else:
                for mode in MODES:
                    values[f"{split}_{mode}"] = forecast(net, probe, inputs, features, mode)[mode]
                    print(tag, split, mode, flush=True)
        path = base/f"{tag}.npz"
        np.savez_compressed(path, **values)
        meta["files"][path.name] = digest(path)
        write_json(base/"forecasts.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    run(p.parse_args().out)
