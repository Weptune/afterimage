"""Test whether BF16 ties explain the failure on the exact eight-layout menu."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .build_gate_b16 import ROOT, digest, write_json
from .data_gate_b16 import read_family
from .eval_eight import DEVICE, IDS, OUT, load_model
from .score_eight import MODES, exact_inputs, exact_metrics


@torch.inference_mode()
def predict(net, ctx):
    # Keep the same frozen feature cache and recompute the entire forecast
    # without mixed precision or TF32, including the visual outcome head.
    z = ctx.z_observed.to(DEVICE)
    history = ctx.observed_commands.to(DEVICE)
    commands = ctx.commands.to(DEVICE)
    n, shots, steps, _ = commands.shape
    memory = net.observe_prefix(z, history)
    result = net.rollout_counterfactual(
        z[:, -1].repeat_interleave(shots, 0), memory.repeat_interleave(shots, 0),
        commands.flatten(0, 1), history[:, -1].repeat_interleave(shots, 0),
        ref_actions=ctx.reference_commands.to(DEVICE), n_groups=n, cut_step=steps-7)
    p = result["outcomes"]
    return torch.stack([p[k].sigmoid() for k in ("exit_logit", "collision_logit")],
                       dim=-1).cpu().numpy().reshape(n, shots, 2)


def check(out):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    log = json.loads((out/"train.json").read_text())
    assert log["ids"] == IDS
    last = log["history"][-1]
    net = load_model(out, last)
    labels, aims = exact_inputs(IDS)
    report = dict(checkpoint=last["sha256"])
    values = {}
    for mode in MODES:
        p = np.stack([predict(net, read_family(ROOT/"train", i, mode)[0]) for i in IDS])
        values[mode] = p
        report[mode] = exact_metrics(labels, aims, p)
        print(mode, report[mode]["solved"], "both", report[mode]["both_solved"],
              "ties", report[mode]["tied"], "exit recall", report[mode]["exit"]["recall"])
    path = out/"eval/float32.npz"
    np.savez_compressed(path, **values)
    report["sha256"] = digest(path)
    write_json(path.with_suffix(".json"), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    check(p.parse_args().out)
