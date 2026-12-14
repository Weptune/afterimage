"""Perfect-perception learners on the four-door tasks (no pixels).

Each episode is given as event tokens with exact content: the early arrangement, the flashing bay,
the photographs (bay and identity) and the revealed arrangement. Learners are trained on the
repair bay with cross-entropy and evaluated on matched groups:

  parity   pairs of histories with opposite early parity and identical later evidence; held-out
           folds remove two (fault bay, unordered photo-bay pair) combinations with both photo
           orders (afterimage.fourdoor_tasks.PARITY_FOLDS).
  passive  sextets of the six cyclic orders with identical later evidence; folds remove both
           directions of one unordered (fault, photo) bay pair.

Learners: mlp (flat one-hot), gru and transformer (one token per event), bayset (one token per
bay, no positional code: equivariant to relabelling bays), plus exact references.

    python -m scripts.fourdoor_symbolic --task parity --models mlp gru transformer bayset \\
        --folds 0 1 2 3 4 5 --seeds 1 2 3 4 5 --out runs/fourdoor/symbolic/parity
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from afterimage.fourdoor import ALL, EVEN, ROTATIONS, N, compose, parity
from afterimage.fourdoor_tasks import (ORDERS, PARITY_FOLDS, cyclic_arrangement, parity_held, passive_held)

ALLA = np.array(ALL)


def sample(task, rng, n):
    """Random training episodes: arrays early (n,4), fault (n,), pb (n,P), pk (n,P), now (n,4), y."""
    e = ALLA[rng.integers(24, size=n)] if task == "parity" else np.array(
        [cyclic_arrangement(ORDERS[o], a) for o, a in zip(rng.integers(6, size=n), rng.integers(4, size=n))])
    law = np.array(EVEN if task == "parity" else ROTATIONS)
    g = law[rng.integers(len(law), size=n)]
    at = np.take_along_axis(e, g, 1)
    f = rng.integers(4, size=n)
    if task == "parity":
        pb = np.array([rng.permutation([b for b in range(4) if b != ff])[:2] for ff in f])
    else:
        pb = rng.integers(4, size=(n, 1))
    pk = np.take_along_axis(at, pb, 1)
    now = ALLA[rng.integers(24, size=n)]
    jam = at[np.arange(n), f]
    y = np.argmax(now == jam[:, None], 1)
    return dict(early=e, fault=f, pb=pb, pk=pk, now=now, y=y)


def held_mask(task, fold, d):
    if task == "parity":
        return np.array([parity_held(fold, int(f), int(j), int(l)) for f, (j, l) in zip(d["fault"], d["pb"])])
    return np.array([passive_held(fold, int(f), int(j)) for f, (j,) in zip(d["fault"], d["pb"])])


def eval_groups(task, rng, groups_per_combo=8):
    """Matched groups. Every member shares fault, photographs and reveal; early differs."""
    rows = []
    if task == "parity":
        for f in range(4):
            for j, l in permutations([b for b in range(4) if b != f], 2):
                for _ in range(groups_per_combo):
                    k, m = rng.permutation(4)[:2]
                    now = ALL[rng.integers(24)]
                    ea = ALL[rng.integers(24)]
                    others = [x for x in ALL if parity(x) != parity(ea)]
                    eb = others[rng.integers(len(others))]
                    same = [x for x in ALL if parity(x) == parity(ea) and x != ea]
                    ec = same[rng.integers(len(same))]
                    rows.append(dict(kind="opposite", members=[ea, eb], f=f, pb=(j, l), pk=(k, m), now=now))
                    rows.append(dict(kind="same_parity", members=[ea, ec], f=f, pb=(j, l), pk=(k, m), now=now))
    else:
        for f in range(4):
            for j in range(4):
                for _ in range(groups_per_combo):
                    k = int(rng.integers(4))
                    now = ALL[rng.integers(24)]
                    anchor = int(rng.integers(4))
                    rows.append(dict(kind="sextet", members=[cyclic_arrangement(o, anchor) for o in ORDERS],
                                     f=f, pb=(j,), pk=(k,), now=now))
    return rows


def answer(task, e, f, pb, pk):
    law = EVEN if task == "parity" else ROTATIONS
    hits = {compose(e, g)[f] for g in law if all(compose(e, g)[b] == k for b, k in zip(pb, pk))}
    assert len(hits) == 1
    return hits.pop()


def tensors(d):
    oh = lambda x, n=4: F.one_hot(torch.as_tensor(np.asarray(x), dtype=torch.long), n).float()
    early, now = oh(d["early"]), oh(d["now"])                 # (n,4,4)
    fault = oh(d["fault"])                                    # (n,4)
    pb, pk = oh(d["pb"]), oh(d["pk"])                         # (n,P,4)
    return early, fault, pb, pk, now


class MLP(nn.Module):
    def __init__(self, P, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16 + 4 + 8 * P + 16, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 4))

    def forward(self, early, fault, pb, pk, now):
        return self.net(torch.cat([early.flatten(1), fault, pb.flatten(1), pk.flatten(1), now.flatten(1)], 1))


class Seq(nn.Module):
    """One token per event (early, flash, each photo, reveal); type embedding added."""

    def __init__(self, P, kind, width=128):
        super().__init__()
        self.kind = kind
        self.inp = nn.Linear(16, width)
        self.typ = nn.Parameter(torch.randn(3 + P, width) * 0.1)
        if kind == "gru":
            self.core = nn.GRU(width, width, batch_first=True)
        else:
            layer = nn.TransformerEncoderLayer(width, 4, 2 * width, 0.0, batch_first=True)
            self.core = nn.TransformerEncoder(layer, 2)
        self.out = nn.Linear(width, 4)

    def forward(self, early, fault, pb, pk, now):
        B = early.shape[0]
        toks = [early.flatten(1), F.pad(fault, (0, 12))]
        toks += [F.pad(torch.cat([pb[:, i], pk[:, i]], 1), (0, 8)) for i in range(pb.shape[1])]
        toks += [now.flatten(1)]
        x = self.inp(torch.stack(toks, 1)) + self.typ
        h = self.core(x)[0] if self.kind == "gru" else self.core(x)
        return self.out(h[:, -1])


class BaySet(nn.Module):
    """One token per bay with that bay's facts; no bay position code. Output: a logit per bay."""

    def __init__(self, P, width=128):
        super().__init__()
        self.inp = nn.Linear(4 + 1 + P * 5 + 4, width)
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, 0.0, batch_first=True)
        self.core = nn.TransformerEncoder(layer, 3)
        self.out = nn.Linear(width, 1)

    def forward(self, early, fault, pb, pk, now):
        feats = [early, fault[..., None]]
        for i in range(pb.shape[1]):
            flag = pb[:, i][..., None]                        # (B,4,1): this bay was photo i
            feats += [flag, flag * pk[:, i][:, None, :]]      # the photographed identity, on that bay only
        feats += [now]
        return self.out(self.core(self.inp(torch.cat(feats, -1))))[..., 0]


def make(name, P):
    return dict(mlp=lambda: MLP(P), gru=lambda: Seq(P, "gru"), transformer=lambda: Seq(P, "transformer"),
                bayset=lambda: BaySet(P))[name]()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("parity", "passive"), required=True)
    p.add_argument("--models", nargs="+", default=["mlp", "gru", "transformer", "bayset"])
    p.add_argument("--folds", nargs="+", type=int, default=list(range(6)))
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--predictions-commit", default="")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    P = 2 if a.task == "parity" else 1
    groups = eval_groups(a.task, np.random.default_rng([a.data_seed, 99]))
    # Exact answers for every member.
    for g in groups:
        g["answers"] = [answer(a.task, e, g["f"], g["pb"], g["pk"]) for e in g["members"]]
        g["repairs"] = [list(g["now"]).index(x) for x in g["answers"]]
    rows, summary = [], {}
    began = time.perf_counter()
    for fold in a.folds:
        for name in a.models:
            for seed in a.seeds:
                torch.manual_seed(seed)
                model = make(name, P)
                opt = torch.optim.Adam(model.parameters(), lr=a.lr)
                rng = np.random.default_rng([a.data_seed, fold, 2026])     # shared data order per fold
                for step in range(a.updates):
                    d = sample(a.task, rng, a.batch * 2)
                    keep = ~held_mask(a.task, fold, d)
                    d = {k: v[keep][:a.batch] for k, v in d.items()}
                    logits = model(*tensors(d))
                    loss = F.cross_entropy(logits, torch.as_tensor(d["y"]))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                # Evaluate.
                flat = dict(early=[], fault=[], pb=[], pk=[], now=[])
                for g in groups:
                    for e in g["members"]:
                        flat["early"].append(e); flat["fault"].append(g["f"]); flat["pb"].append(g["pb"])
                        flat["pk"].append(g["pk"]); flat["now"].append(g["now"])
                flat = {k: np.array(v) for k, v in flat.items()}
                with torch.inference_mode():
                    prob = F.softmax(model(*tensors(flat)).double(), -1).numpy()
                i = 0
                for gi, g in enumerate(groups):
                    held = held_mask(a.task, fold, dict(fault=np.array([g["f"]]), pb=np.array([g["pb"]])))[0]
                    for mi, e in enumerate(g["members"]):
                        rows.append(dict(task=a.task, model=name, fold=fold, seed=seed, group=gi, kind=g["kind"],
                                         member=mi, early="".join(map(str, e)), early_parity=parity(e), fault=g["f"],
                                         photo_bays="".join(map(str, g["pb"])), photo_ids="".join(map(str, g["pk"])),
                                         now="".join(map(str, g["now"])), held=int(held), answer=g["answers"][mi],
                                         repair=g["repairs"][mi], choice=int(prob[i].argmax()),
                                         correct=int(prob[i].argmax() == g["repairs"][mi]),
                                         p=json.dumps([round(float(x), 6) for x in prob[i]])))
                        i += 1
                print(f"{name} fold {fold} seed {seed} done {time.perf_counter() - began:.0f}s", flush=True)
    with gzip.open(a.out / "rows.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (a.out / "manifest.json").write_text(json.dumps(dict(vars(a), out=str(a.out), wall_seconds=time.perf_counter() - began),
                                                    indent=1, default=str))
    print(json.dumps(score(rows), indent=1))


def score(rows):
    """Group success: every member of a decisive group correct. Integer counts."""
    from collections import defaultdict
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["fold"], r["seed"], r["group"], r["kind"], r["held"])].append(r)
    agg = defaultdict(lambda: [0, 0, 0, 0])
    for (m, fold, seed, gi, kind, held), rr in by.items():
        if kind == "same_parity":
            continue
        k = (m, kind, "held" if held else "seen")
        agg[k][0] += all(r["correct"] for r in rr)
        agg[k][1] += 1
        agg[k][2] += sum(r["correct"] for r in rr)
        agg[k][3] += len(rr)
    return {" ".join(k): f"groups {v[0]}/{v[1]}, episodes {v[2]}/{v[3]}" for k, v in sorted(agg.items())}


if __name__ == "__main__":
    main()
