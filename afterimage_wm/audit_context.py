"""Post-score checks. Copying a support trial is a diagnostic, never a test score."""
import json

import numpy as np
import torch

from .build_cascade import digest
from .build_demo import archive
from .context_data import OUT
from .context_models import ContextNet, inputs, predict_xy
from .demo_memory import replay_only
from .forecast_context import verify
from .suite_worlds import HELD, SOURCE, rollout


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = OUT/"test"
    summary = json.loads((root/"summary.json").read_text())
    manifest = json.loads((root/"manifest.json").read_text())
    verify(manifest)
    lock = json.loads((OUT/"locked.json").read_text())
    models = {}
    for name in lock["results"]:
        k, v, _ = name.split("_")
        net = ContextNet(k, v)
        net.load_state_dict(torch.load(OUT/(name+".pt"), weights_only=True, map_location="cpu"))
        models.setdefault(k+"_"+v, []).append(net.cuda().eval().requires_grad_(False))
    checks = dict(copy_mm={}, dev_mm={}, replays=0, seed_means=0)
    for k in models:
        rows = [r for name,r in lock["results"].items() if name.startswith(k)]
        checks["dev_mm"][k] = {field:float(1000*np.mean([list(r[field].values()) for r in rows]))
                               for field in ("dev_center_m", "blank_m")}
    if digest(root/"choices.npz") != summary["choices_sha256"]:
        raise ValueError("Choices changed")
    with np.load(root/"choices.npz") as f:
        for w in HELD:
            u = f[w+"_truth"]
            for k, m in summary["worlds"][w]["methods"].items():
                choices = f[w+"_"+k]
                hits = u[(*np.indices(u.shape[:-1]), choices)]
                np.testing.assert_allclose(hits.mean((1,2,3)), m["seed_means"], atol=1e-8)
                checks["seed_means"] += len(choices)
    dev = []
    for w in SOURCE:
        with np.load(OUT/f"dev_{w}.npz") as f:
            dev.append({k:f[k] for k in ("bodies", "demo_bodies", "demo_actions", "observed", "scene")})
    for w in ("source_dev", *HELD):
        if w == "source_dev":
            d = {k:np.concatenate([r[k] for r in dev]) for k in dev[0]}
            observed = d.pop("observed")
        else:
            d, c, t = [archive(root,w,key) for key in ("inputs","clips","truth")]
            observed = c["observed"]
            for i in range(0,len(observed),32):
                for key, b, s, commands, paths in (
                    ("match", d["demo_bodies"], t["scene"], d["demo_actions"], observed),
                    ("wrong", t["wrong_bodies"], t["wrong_scene"], d["demo_actions"], c["mismatch"]),
                    ("query", d["bodies"], t["scene"], d["actions"][:, :3], t["target"][:, :3])):
                    for a, path in zip(commands[i], paths[i]):
                        np.testing.assert_array_equal(rollout(b[i],s[i],a)[0][:,0,:2], path)
                        checks["replays"] += 1
        # Ask for exactly the three observed launches from their original start.
        d.update(bodies=d["demo_bodies"], actions=d["demo_actions"])
        data = inputs(d, observed, "cuda")
        start = d["bodies"][:,0,:2]
        copy = replay_only(start,d["actions"],start,d["demo_actions"],observed)
        np.testing.assert_allclose(copy, observed, atol=1e-6)
        errors = {}
        for k, nets in models.items():
            pred = np.stack([predict_xy(m,data,start) for m in nets])
            errors[k] = float(1000*np.linalg.norm(pred-observed,axis=-1).mean())
        checks["copy_mm"][w] = errors
    verify(manifest)
    print(json.dumps(checks, indent=2))
    (root/"checks.json").write_text(json.dumps(checks, indent=2)+"\n")


if __name__ == "__main__":
    run()
