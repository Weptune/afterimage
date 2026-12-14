"""Noisy-parity learners on exact event tokens. See afterimage/fourdoor_noisy.py for the process.

    python -m scripts.fourdoor_noisy_learners --models gru mlp sign scalar --condition lamp \\
        --seeds 1 2 3 4 5 --out runs/fourdoor/noisy/lamp
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from afterimage.fourdoor import ALL, parity

ALLA = np.array(ALL)
PAR = np.array([parity(p) for p in ALL])
EVEN_IDX, ODD_IDX = np.where(PAR == 0)[0], np.where(PAR == 1)[0]
R2 = 0.75


def sample(rng, n, r1_values=(0.6, 0.9)):
    h = rng.integers(2, size=n)
    r1 = np.asarray(r1_values)[rng.integers(len(r1_values), size=n)]
    says1 = np.where(rng.random(n) < r1, h, 1 - h)
    says2 = np.where(rng.random(n) < R2, h, 1 - h)
    pick = lambda s: np.where(s == 0, EVEN_IDX[rng.integers(12, size=n)], ODD_IDX[rng.integers(12, size=n)])
    c1, c2 = ALLA[pick(says1)], ALLA[pick(says2)]
    world = ALLA[np.where(h == 0, EVEN_IDX[rng.integers(12, size=n)], ODD_IDX[rng.integers(12, size=n)])]
    f = rng.integers(4, size=n)
    pb = np.array([rng.permutation([b for b in range(4) if b != x])[:2] for x in f])
    pk = np.take_along_axis(world, pb, 1)
    now = ALLA[rng.integers(24, size=n)]
    jam = world[np.arange(n), f]
    y = np.argmax(now == jam[:, None], 1)
    # Exact posterior of H = 1 and the repair bay of each parity's completion.
    l1 = np.where(says1 == 1, r1, 1 - r1) * np.where(says2 == 1, R2, 1 - R2)
    l0 = np.where(says1 == 0, r1, 1 - r1) * np.where(says2 == 0, R2, 1 - R2)
    post1 = l1 / (l1 + l0)
    rep = np.zeros((n, 2), int)
    for i in range(n):
        remaining = [x for x in range(4) if x not in pk[i]]
        free = [b for b in range(4) if b not in pb[i]]
        for a_ in (remaining, remaining[::-1]):
            arr = [0] * 4
            arr[pb[i][0]], arr[pb[i][1]] = pk[i]
            arr[free[0]], arr[free[1]] = a_
            rep[i, parity(arr)] = list(now[i]).index(arr[f[i]])
    return dict(h=h, r1=r1, says1=says1, says2=says2, c1=c1, c2=c2, fault=f, pb=pb, pk=pk, now=now, y=y,
                post1=post1, rep_even=rep[:, 0], rep_odd=rep[:, 1])


def tensors(d, condition, tokens="arrangement"):
    """tokens="arrangement": cue images given as exact arrangements (the learner must compute parity).
    tokens="parity": each cue given as the class it favours, and the later evidence as the repair bay
    of the even and of the odd completion (privileged: the parity computation is done for the learner)."""
    oh = lambda x, n=4: F.one_hot(torch.as_tensor(np.asarray(x), dtype=torch.long), n).float()
    if tokens == "parity":
        lamp = (torch.as_tensor(d["r1"], dtype=torch.float32)[:, None] if condition == "numeric"
                else F.one_hot(torch.as_tensor((d["r1"] > 0.75).astype(int)), 2).float())
        cue1 = torch.cat([F.one_hot(torch.as_tensor(d["says1"]), 2).float(), lamp], 1)
        cue2 = F.pad(F.one_hot(torch.as_tensor(d["says2"]), 2).float(), (0, 14))
        later = torch.cat([oh(d["rep_even"]), oh(d["rep_odd"]), torch.zeros(len(d["y"]), 28)], 1)
        return F.pad(cue1, (0, 16 + (1 if condition == "numeric" else 2) - cue1.shape[1])), cue2, later
    lamp = (torch.as_tensor(d["r1"], dtype=torch.float32)[:, None] if condition == "numeric"
            else F.one_hot(torch.as_tensor((d["r1"] > 0.75).astype(int)), 2).float())
    cue1 = torch.cat([oh(d["c1"]).flatten(1), lamp], 1)
    cue2 = oh(d["c2"]).flatten(1)
    later = torch.cat([oh(d["fault"]), oh(d["pb"]).flatten(1), oh(d["pk"]).flatten(1), oh(d["now"]).flatten(1)], 1)
    return cue1, cue2, later


class Net(nn.Module):
    """kind: gru (unconstrained), sign (one-bit bottleneck after cue 1), scalar (one real number),
    mlp (flat). The bottlenecks replace the whole state after cue 1: nothing else is carried."""

    def __init__(self, kind, d1, width=128):
        super().__init__()
        self.kind = kind
        self.e1 = nn.Sequential(nn.Linear(d1, width), nn.SiLU(), nn.Linear(width, width))
        self.squeeze = nn.Linear(width, 1)
        self.unsq = nn.Linear(1, width)
        self.e2 = nn.Linear(16, width)
        self.cell = nn.GRUCell(width, width)
        self.head = nn.Sequential(nn.Linear(width + 4 + 16 + 16, width), nn.SiLU(), nn.Linear(width, 4))
        if kind == "mlp":
            self.flat = nn.Sequential(nn.Linear(d1 + 16 + 36, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 4))

    def forward(self, cue1, cue2, later):
        if self.kind == "mlp":
            return self.flat(torch.cat([cue1, cue2, later], 1))
        h = torch.tanh(self.e1(cue1))
        if self.kind == "sign":
            z = self.squeeze(h)
            bit = torch.where(z > 0, 1.0, -1.0)
            h = torch.tanh(self.unsq(bit + z - z.detach()))           # straight-through one bit
        elif self.kind == "scalar":
            h = torch.tanh(self.unsq(self.squeeze(h)))
        h = self.cell(torch.tanh(self.e2(cue2)), h)
        return self.head(torch.cat([h, later], 1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=["gru", "mlp", "sign", "scalar"])
    p.add_argument("--condition", choices=("lamp", "numeric"), default="lamp")
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--tokens", choices=("arrangement", "parity"), default="arrangement")
    p.add_argument("--predictions-commit", default="")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    tests = {"in_dist": sample(np.random.default_rng(777), 20000)}
    if a.condition == "numeric":
        for r in (0.55, 0.7, 0.8, 0.95):
            tests[f"r1={r}"] = sample(np.random.default_rng([778, int(r * 100)]), 8000, (r,))
    rows, began = [], time.perf_counter()
    for name in a.models:
        for seed in a.seeds:
            torch.manual_seed(seed)
            d1 = 16 + (1 if a.condition == "numeric" else 2)
            net = Net(name, d1)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            rng = np.random.default_rng([seed, 31])
            for step in range(a.updates):
                d = sample(rng, a.batch)
                loss = F.cross_entropy(net(*tensors(d, a.condition, a.tokens)), torch.as_tensor(d["y"]))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            for tname, d in tests.items():
                with torch.inference_mode():
                    pr = F.softmax(net(*tensors(d, a.condition, a.tokens)).double(), -1).numpy()
                ch = pr.argmax(1)
                conflict = d["says1"] != d["says2"]
                chose_cue2 = np.where(d["says2"] == 1, ch == d["rep_odd"], ch == d["rep_even"])
                exact_choice = np.where(d["post1"] > 0.5, d["rep_odd"], d["rep_even"])
                p_true = pr[np.arange(len(ch)), d["y"]]
                # Exact probability of the true bay: posterior of the parity whose completion it is.
                for r1 in sorted(set(d["r1"].tolist())):
                    m = d["r1"] == r1
                    for subset, mm in (("all", m), ("conflict", m & conflict)):
                        rows.append(dict(model=name, condition=a.condition, tokens=a.tokens, seed=seed, test=tname, r1=r1, subset=subset,
                                         n=int(mm.sum()), correct=int((ch[mm] == d["y"][mm]).sum()),
                                         exact_correct=int((exact_choice[mm] == d["y"][mm]).sum()),
                                         chose_cue2=int(chose_cue2[mm].sum()),
                                         agrees_exact=int((ch[mm] == exact_choice[mm]).sum()),
                                         log_loss=float(-np.log(np.clip(p_true[mm], 1e-12, 1)).mean()) if mm.any() else None))
            print(name, seed, f"{time.perf_counter() - began:.0f}s", flush=True)
    with open(a.out / "rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (a.out / "manifest.json").write_text(json.dumps(dict(vars(a), out=str(a.out)), indent=1, default=str))


if __name__ == "__main__":
    main()
