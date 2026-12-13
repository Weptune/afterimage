"""Shortcut readers for the latch task, fitted on training layouts and tested on held-out layouts.

Inputs are standardized per pixel with training statistics, so a few changed pixels are not
drowned by the static room. Each reader is a two-layer MLP (hidden 256) trained for 3,000 Adam
steps. The reader that sees every key frame (event, clue, final) is the positive control: it
shows whether this reader family can learn the task at all from these frames.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from afterimage.latch_doors import layout_range, libraries
from scripts.latch_controls import DEV_START, TRAIN_START, reader_inputs


def fit(x, y, xt, yt, steps=3000, seed=0):
    torch.manual_seed(seed)
    mu, sd = x.mean(0, keepdim=True), x.std(0, keepdim=True) + 0.02
    x, xt = ((x - mu) / sd).flatten(1), ((xt - mu) / sd).flatten(1)
    m = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Linear(256, 2))
    opt = torch.optim.Adam(m.parameters(), 3e-4, weight_decay=1e-4)
    for _ in range(steps):
        idx = torch.randint(len(x), (128,))
        loss = nn.functional.cross_entropy(m(x[idx]), y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float((m(x).argmax(1) == y).float().mean()), float((m(xt).argmax(1) == yt).float().mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-layouts", type=int, default=384)
    parser.add_argument("--dev-layouts", type=int, default=96)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train_lib, dev_lib = libraries()
    train_layouts = layout_range(TRAIN_START + 500_000, args.train_layouts, train_lib)
    dev_layouts = layout_range(DEV_START, args.dev_layouts, dev_lib)
    result = {}
    for key in ("early_only", "late_only", "final_only", "all_key_frames"):
        # One input family at a time keeps memory bounded.
        xs, ys = reader_inputs(train_layouts, only=key)
        xt, yt = reader_inputs(dev_layouts, only=key)
        result[key] = dict(zip(("train", "held_out"), fit(xs[key], ys, xt[key], yt)))
        del xs, xt
        print(key, result[key], flush=True)
    result["target"] = "safe bay (0 left, 1 right); balanced, chance 0.5"
    result["train_layouts"] = f"{TRAIN_START + 500_000}..+{args.train_layouts - 1}"
    result["held_out_layouts"] = f"{DEV_START}..+{args.dev_layouts - 1}"
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
