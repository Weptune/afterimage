"""Inference-only demonstration experiment. Never open query goals or labels."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .audit_suite import independent_motion
from .build_cascade import digest
from .build_demo import CHECKPOINTS, OUT, archive
from .demo_memory import correct, replay_only
from .suite_worlds import HELD
from .transfer_models import KINDS, SEEDS, TransferNet, predict

MODES = ("zero", "one", "three", "mismatch")


def verify_weights(manifest):
    if digest(CHECKPOINTS/"locked.json") != manifest["checkpoint_lock"]:
        raise ValueError("Different checkpoint set")
    for k in KINDS:
        for i, seed in enumerate(SEEDS):
            path = CHECKPOINTS/f"{k}_{seed}.pt"
            if digest(path) != manifest["checkpoints"][k][i]:
                raise ValueError("Frozen weights changed")


def load_models(device):
    models = {}
    for k in KINDS:
        models[k] = []
        for seed in SEEDS:
            net = TransferNet(k)
            net.load_state_dict(torch.load(CHECKPOINTS/f"{k}_{seed}.pt", map_location="cpu",
                                           weights_only=True))
            models[k].append(net.eval().requires_grad_(False).to(device))
    return models


class Batch(SimpleNamespace):
    def __len__(self):
        return len(self.data["bodies"])


def obs(d, prefix=""):
    return Batch(data=dict(bodies=d[prefix+"bodies"], scene=d["scene"],
                                     actions=d[prefix+"actions"]))


def forecasts(raw, expected, d, clips):
    a, demos = d["actions"], d["demo_actions"]
    observed = clips["observed"]
    return dict(zero=raw,
                one=correct(raw, a, demos[:, :1], observed[:, :1], expected[:, :1]),
                three=correct(raw, a, demos, observed, expected),
                mismatch=correct(raw, a, demos, clips["mismatch"], expected))


@torch.inference_mode()
def run(root, device="cuda"):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads((root/"manifest.json").read_text())
    for key, sha in manifest["source"].items():
        if digest(Path(__file__).with_name(key+".py")) != sha:
            raise ValueError("Protocol sources changed")
    verify_weights(manifest)
    models = load_models(device)
    versions = [v.clone() for nets in models.values() for m in nets for v in m.state_dict().values()]
    commit = dict(manifest=digest(root/"manifest.json"), seeds=SEEDS, files={},
                  device=device, code=digest(Path(__file__)))
    for w in HELD:
        d, clips = archive(root, w, "inputs"), archive(root, w, "clips")
        output = {}
        for k in KINDS:
            rows = []
            for model in models[k]:
                raw = predict(model, obs(d), device)[:, :, :, 0, :2]
                expected = predict(model, obs(d, "demo_"), device)[:, :, :, 0, :2]
                rows.append(forecasts(raw, expected, d, clips))
            for mode in MODES:
                output[k+"_"+mode] = np.stack([r[mode] for r in rows]).astype(np.float32)
        for label in ("observed", "mismatch"):
            output["memory_"+label] = replay_only(d["bodies"][:, 0, :2], d["actions"],
                d["demo_bodies"][:, 0, :2], d["demo_actions"], clips[label])[None].astype(np.float32)
        output["independent"] = np.stack([independent_motion(b,s,a)[:, :, 0, :2]
            for b,s,a in zip(d["bodies"],d["scene"],d["actions"])])[None]
        if not all(np.isfinite(arr).all() for arr in output.values()):
            raise ValueError("Invalid forecast")
        file = root/w/"predictions.npz"
        if file.exists():
            with np.load(file) as f:
                for key, value in output.items():
                    np.testing.assert_array_equal(value, f[key])
        else:
            np.savez_compressed(file, **output)
        commit["files"][w] = digest(file)
        print(w, "forecasts committed", flush=True)
    for v, orig in zip((v for nets in models.values() for m in nets for v in m.state_dict().values()),
                       versions, strict=True):
        if not torch.equal(v, orig):
            raise RuntimeError("Model changed during inference")
    verify_weights(manifest)
    (root/"forecasts.json").write_text(json.dumps(commit, indent=2)+"\n")
    print("Verified all frozen parameters, buffers and checkpoint hashes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.out)
