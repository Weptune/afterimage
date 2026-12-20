"""Only public inputs and clips enter this process. Commit forecasts before scoring."""
import json
from pathlib import Path

import numpy as np
import torch

from .audit_suite import independent_motion
from .build_cascade import digest
from .build_demo import archive
from .context_data import OUT
from .context_models import ContextNet, VARIANTS, inputs, predict_xy
from .demo_memory import correct, replay_only
from .forecast_demo import load_models, obs, verify_weights
from .suite_worlds import HELD
from .transfer_models import KINDS, SEEDS, predict


def verify(manifest):
    verify_weights(manifest)
    if digest(OUT/"locked.json") != manifest["lock"]:
        raise ValueError("Training lock changed")
    info = json.loads((OUT/"locked.json").read_text())
    if info["protocol"]["parents"] != manifest["checkpoint_lock"]:
        raise ValueError("Different parents")
    for k, sha in info["protocol"]["sources"].items():
        if digest(Path(__file__).with_name(k+".py")) != sha:
            raise ValueError("Source changed: "+k)
    for name, row in info["results"].items():
        if digest(OUT/(name+".pt")) != row["sha256"]:
            raise ValueError("Changed weights")


@torch.inference_mode()
def forecast(device="cuda"):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = OUT/"test"
    manifest = json.loads((root/"manifest.json").read_text())
    verify(manifest)
    parents = load_models(device)
    models = {}
    for kind in KINDS:
        for variant in VARIANTS:
            key = kind+"_"+variant
            models[key] = []
            for seed in SEEDS:
                model = ContextNet(kind, variant)
                model.load_state_dict(torch.load(OUT/f"{key}_{seed}.pt", map_location="cpu",
                                                 weights_only=True))
                models[key].append(model.eval().requires_grad_(False).to(device))
    nets = [model for group in (parents, models) for group_models in group.values()
            for model in group_models]
    tensors = [x for net in nets for x in net.state_dict().values()]
    snapshot = [x.clone() for x in tensors]
    commit = dict(manifest=digest(root/"manifest.json"), seeds=SEEDS, files={}, device=device,
                  code=digest(Path(__file__)), networks=len(nets), tensors=len(tensors))
    for w in HELD:
        d, clips = archive(root, w, "inputs"), archive(root, w, "clips")
        start = d["bodies"][:, 0, :2]
        a, commands = d["actions"], d["demo_actions"]
        matched, wrong = [inputs(d, clips[k], device) for k in ("observed", "mismatch")]
        result = {}
        for key, group in models.items():
            result[key] = np.stack([predict_xy(net, matched, start) for net in group])
            result[key+"_blank"] = np.stack([predict_xy(net, matched, start, blank=True) for net in group])
            result[key+"_mismatch"] = np.stack([predict_xy(net, wrong, start) for net in group])
            if key.endswith("hybrid"):
                result[key+"_wrong_code"] = np.stack([
                    predict_xy(net, matched, start, wrong_code=wrong[6]) for net in group])
        for k, group in parents.items():
            raw, adjusted = [], []
            for model in group:
                p = predict(model, obs(d), device)[:, :, :, 0, :2]
                expected = predict(model, obs(d, "demo_"), device)[:, :, :, 0, :2]
                raw.append(p)
                adjusted.append(correct(p, a, commands, clips["observed"], expected))
            result[k+"_parent"] = np.stack(raw)
            result[k+"_external"] = np.stack(adjusted).astype(np.float32)
        for label in ("observed", "mismatch"):
            result["memory_"+label] = replay_only(start, a, d["demo_bodies"][:, 0, :2],
                commands, clips[label])[None].astype(np.float32)
        result["independent"] = np.stack([independent_motion(b, s, actions)[:, :, 0, :2]
            for b, s, actions in zip(d["bodies"], d["scene"], a)])[None]
        for name, v in result.items():
            n = len(SEEDS) if name.startswith(KINDS) else 1
            if v.shape != (n, manifest["count"], 25, 20, 2) or not np.isfinite(v).all():
                raise ValueError(name)
        file = root/w/"predictions.npz"
        if file.exists():
            with np.load(file) as f:
                for k, v in result.items():
                    np.testing.assert_array_equal(v, f[k])
        else:
            np.savez_compressed(file, **result)
        commit["files"][w] = digest(file)
        print(w, len(result), "forecast sets saved", flush=True)
    final = [x for net in nets for x in net.state_dict().values()]
    if not all(torch.equal(x, y) for x, y in zip(final, snapshot, strict=True)):
        raise RuntimeError("Model changed during inference")
    verify(manifest)
    (root/"forecasts.json").write_text(json.dumps(commit, indent=2)+"\n")
    print("Verified", len(nets), "networks unchanged")


if __name__ == "__main__":
    forecast()
