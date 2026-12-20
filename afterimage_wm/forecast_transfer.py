"""Blind prediction and timing. No goals, truth or simulator calls."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .build_suite import Observations
from .draw_transfer import frozen
from .suite_worlds import WORLDS
from .train_transfer import digest, load
from .transfer_models import KINDS, OUT, SEEDS, encode, predict


@torch.inference_mode()
def speed(net, obs):
    d = obs.data
    inputs = tuple(torch.as_tensor(a, device="cuda") for a in
                   encode(d["bodies"][:1], d["scene"][:1], d["actions"][:1]))
    counts = []

    def count(layer, args, output):
        counts.append(output.numel()*layer.in_features)

    hooks = [layer.register_forward_hook(count) for layer in net.modules()
             if isinstance(layer, torch.nn.Linear)]
    net.menus(*inputs)
    for h in hooks:
        h.remove()
    for _ in range(20):
        net.menus(*inputs)
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(100):
        t = time.perf_counter()
        net.menus(*inputs)
        torch.cuda.synchronize()
        samples.append((time.perf_counter()-t)*1000)
    return dict(linear_macs=sum(counts), median_ms=float(np.median(samples)),
                p90_ms=float(np.quantile(samples, .9)),
                extra_bytes=torch.cuda.max_memory_allocated()-start)


def run(out):
    frozen(out)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = out/"evaluation"
    stamp = json.loads((out/"holdout.json").read_text())
    meta = json.loads((root/"manifest.json").read_text())
    if (stamp["lock"] != digest(out/"locked.json") or meta["seed"] != stamp["seed"]
            or meta["counts"] != {"test": stamp["count"]}):
        raise ValueError("Test manifest changed")
    models = {k:[load(out, k, seed) for seed in SEEDS] for k in KINDS}
    info = dict(lock=stamp["lock"], test=digest(root/"manifest.json"), files={}, timing={})
    for world in WORLDS:
        obs = Observations(root/"test"/world)
        for k in KINDS:
            folder = out/k
            folder.mkdir(exist_ok=True)
            target = folder/(world+".npz")
            if world == WORLDS[0]:
                info["timing"][k] = [speed(net, obs) for net in models[k]]
            paths = np.stack([predict(net, obs) for net in models[k]])
            if target.exists():
                with np.load(target) as f:
                    np.testing.assert_array_equal(paths, f["paths"])
                    np.testing.assert_array_equal(SEEDS, f["seeds"])
                    assert obs.fingerprint == f["inputs"].item()
            else:
                obs.save(target, paths, SEEDS)
            info["files"][k+"/"+target.name] = digest(target)
            del paths
        print(world, "forecasts complete", flush=True)
    for k, rows in info["timing"].items():
        print(k, "median ms", np.median([r["median_ms"] for r in rows]))
    if (out/"forecasts.json").exists():
        assert json.loads((out/"forecasts.json").read_text())["files"] == info["files"]
    else:
        (out/"forecasts.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
