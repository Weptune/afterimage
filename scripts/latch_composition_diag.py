"""Diagnostic for the history_aux reader in latch_composition.py: does co-supervision make the
pooled vector carry each component, and does adding event marks change the safe-bay result?

Reports test accuracy of every head (safe bay, fault side, recorder colour, current left colour)
for the content-only reader and for the same reader with one-hot event marks (privileged timing).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from afterimage.door_world_model import build_model
from afterimage.latch_doors import layout_range, libraries
from scripts.latch_access import Pooling, cache_layout, concat
from scripts.latch_composition import standardize

COLS = {"safe": 0, "fault": 2, "rec": 3, "left": 4}
HEADS = {"safe": 2, "fault": 2, "rec": 3, "left": 3}


def run(tr, va, te, marks, seed, steps):
    torch.manual_seed(seed)
    def x(d):
        t = d["tokens"] if not marks else np.concatenate([d["tokens"], d["marks"]], -1)
        return torch.tensor(t), torch.tensor(np.abs(d["tokens"]).sum(-1) > 0)
    (xtr, mtr), (xva, mva), (xte, mte) = x(tr), x(va), x(te)
    xtr, xva, xte = standardize(xtr, xva, xte)
    ys = [torch.tensor(d["y"]) for d in (tr, va, te)]
    body = Pooling(xtr.shape[-1], outputs=128)
    net = nn.ModuleDict(dict(body=body, **{k: nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, n)) for k, n in HEADS.items()}))
    f = lambda xx, mm: {k: net[k](torch.relu(net["body"](xx, mm))) for k in HEADS}
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    curve = []
    for step in range(steps):
        idx = torch.randint(len(xtr), (128,))
        out = f(xtr[idx], mtr[idx])
        loss = sum(nn.functional.cross_entropy(out[k], ys[0][idx, c]) for k, c in COLS.items())
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 1000 == 0:
            with torch.no_grad():
                o = f(xte, mte)
                curve.append({k: float((o[k].argmax(1) == ys[2][:, c]).float().mean()) for k, c in COLS.items()})
            print(("marked" if marks else "content"), step + 1, {k: round(v, 3) for k, v in curve[-1].items()}, flush=True)
    with torch.no_grad():
        o = f(xtr, mtr)
        train = {k: float((o[k].argmax(1) == ys[0][:, c]).float().mean()) for k, c in COLS.items()}
    return dict(test_curve=curve, train=train)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/latch/s1729-tagged-c24/step-006000.pt"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=6000)
    a = p.parse_args()
    torch.set_num_threads(1)
    train_lib, dev_lib = libraries()
    model = build_model("tagged", 24).eval()
    model.load_state_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=True)["model"])
    tr_all = [cache_layout(model, l) for l in layout_range(7_500_000, 96, train_lib)]
    te = concat([cache_layout(model, l) for l in layout_range(7_100_000, 48, dev_lib)])
    tr, va = concat(tr_all[:-16]), concat(tr_all[-16:])
    res = {m: run(tr, va, te, m == "marked", 0, a.steps) for m in ("content", "marked")}
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
