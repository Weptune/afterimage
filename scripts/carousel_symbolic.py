"""Reasoning with perfect perception: carousel learners that see the true visual events.

Every episode is reduced to what an ideal perceiver reads off the visible frames, as four event
tokens (no hidden state, no order bit, no answer):
  carousel view   identity at each of the three bays before the shutters (3 x 3 one-hot)
  flash           bay of the red latch (3 one-hot)
  photograph      marked bay and the identity in the photo (3 + 3 one-hot)
  reveal          identity at each bay after the final shuffle (3 x 3 one-hot)
Each token also carries a 4-way event-type one-hot. The target is the repair bay.

Learners (all trained with cross-entropy on the repair bay only, Adam 1e-3, batch 64):
  mlp          concatenation of the four tokens -> 2 x 128 hidden -> 3
  transformer  2 layers, width 64, 4 heads, over the 4 tokens, read from the last token
  gru          GRU (width 128) over the 4 tokens
Training cases are drawn from the fold's training elementary cases with a random starting anchor
and final arrangement; scoring uses the matched opposite pairs of afterimage.carousel_pairs on
development layouts (the layout itself is irrelevant to these learners; only the case matters).

Reference algorithms scored on the same pairs:
  exact        enumerate compatible arrangements (afterimage.carousel_doors.jammed_posterior)
  cyclic       (k + s (f - j)) mod 3 with s read from the carousel view
  opposite     the cyclic rule with the order reversed
  copy_photo   repair the photographed door
  marginal     per-bay marginal updater, ties split evenly (expected accuracy)

    python -m scripts.carousel_symbolic --folds 0 1 2 --seeds 1 2 3 4 5 --out DIR
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from afterimage.carousel_doors import arrangement, cyclic_rule, jammed_posterior, marginal_updater
from afterimage.carousel_folds import ELEMENTARY, held_out
from afterimage.carousel_pairs import PERMUTATIONS, case_with, opposite_pairs
from afterimage.splits import allocate


def tokens(case):
    t = np.zeros((4, 4 + 9), np.float32)
    for i in range(4):
        t[i, i] = 1
    for b, ident in enumerate(case.before):
        t[0, 4 + 3 * b + ident] = 1
    t[1, 4 + case.fault_bay] = 1
    t[2, 4 + case.clue_bay] = 1
    t[2, 7 + case.clue[1]] = 1
    for b, ident in enumerate(case.now):
        t[3, 4 + 3 * b + ident] = 1
    return t


def order_from_view(before):
    return +1 if (before[1] - before[0]) % 3 == 1 else -1


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(4 * 13, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 3))

    def forward(self, x):
        return self.net(x)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(13, 64)
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.out = nn.Linear(64, 3)

    def forward(self, x):
        return self.out(self.enc(self.inp(x))[:, -1])


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(13, 128, batch_first=True)
        self.out = nn.Linear(128, 3)

    def forward(self, x):
        return self.out(self.gru(x)[0][:, -1])


class Circular(nn.Module):
    """Bay-equivariant learner: per-bay channels processed by circular convolutions over the bay
    axis (weights shared across bays), with a pooled summary, and one repair logit per bay. Its
    output rotates with any cyclic relabeling of the bays, which is an exact symmetry of the task."""

    def __init__(self, width=64):
        super().__init__()
        self.c1 = nn.Conv1d(11, width, 3, padding=1, padding_mode="circular")
        self.c2 = nn.Conv1d(2 * width, width, 3, padding=1, padding_mode="circular")
        self.c3 = nn.Conv1d(2 * width, width, 3, padding=1, padding_mode="circular")
        self.out = nn.Conv1d(width, 1, 1)

    def forward(self, x):
        h = per_bay(x)
        for conv in (self.c1, self.c2, self.c3):
            h = F.relu(conv(h if conv is self.c1 else torch.cat((h, h.mean(-1, keepdim=True).expand_as(h)), 1)))
        return self.out(h)[:, 0]


def per_bay(x):
    """Token tensor (B, 4, 13) -> per-bay channels (B, 11, 3): before identity (3), flash (1),
    photo mark (1), photo identity (3, broadcast), final identity (3)."""
    b = x.shape[0]
    before = x[:, 0, 4:13].view(b, 3, 3)
    flash = x[:, 1, 4:7].view(b, 3, 1)
    mark = x[:, 2, 4:7].view(b, 3, 1)
    photo_id = x[:, 2, 7:10].view(b, 1, 3).expand(b, 3, 3)
    now = x[:, 3, 4:13].view(b, 3, 3)
    return torch.cat((before, flash, mark, photo_id, now), -1).transpose(1, 2)


LEARNERS = dict(mlp=MLP, transformer=Tiny, gru=GRU, circular=Circular)


def sample_cases(rng, fold, n):
    train = [c for c in ELEMENTARY if not held_out(fold, c[0], c[1], c[2])]
    out = []
    for _ in range(n):
        s, f, j, k = train[int(rng.integers(len(train)))]
        out.append(case_with(s, int(rng.integers(3)), f, j, k, PERMUTATIONS[int(rng.integers(6))]))
    return out


def reference_choice(name, case):
    s = order_from_view(case.before)
    j, k = case.clue
    if name == "exact":
        jam = int(jammed_posterior(s, case.fault_bay, (j, k)).argmax())
    elif name == "cyclic":
        jam = cyclic_rule(s, case.fault_bay, (j, k))
    elif name == "opposite":
        jam = cyclic_rule(-s, case.fault_bay, (j, k))
    elif name == "copy_photo":
        jam = k
    else:
        raise ValueError(name)
    return case.now.index(jam)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--learners", nargs="+", default=list(LEARNERS))
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--dev-layouts", type=int, default=24)
    p.add_argument("--predictions-commit", default="")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    pairs = [pr for i in range(a.dev_layouts) for pr in opposite_pairs(allocate("carousel/dev", i))]
    rows = []

    def record(model_name, fold, seed, choose):
        for pr in pairs:
            for which, c in (("a", pr.a), ("b", pr.b)):
                choice, probs = choose(c)
                rows.append(dict(model=model_name, fold=fold, seed=seed, pair=pr.id, which=which, order=c.order,
                                 fault_bay=c.fault_bay, clue_bay=c.clue_bay, clue_id=c.clue[1], now="".join(map(str, c.now)),
                                 decisive=int(c.fault_bay != c.clue_bay), held=int(held_out(fold, c.order, c.fault_bay, c.clue_bay)),
                                 repair_bay=c.repair_bay, choice=choice, correct=int(choice == c.repair_bay),
                                 probs=json.dumps(probs)))

    for fold in a.folds:
        for name in ("exact", "cyclic", "opposite", "copy_photo"):
            record(name, fold, 0, lambda c, name=name: (reference_choice(name, c), None))

        def marginal(c):
            m = marginal_updater(c.fault_bay, c.clue)              # P(jammed identity) per identity
            p_bay = np.array([m[c.now[b]] for b in range(3)])
            best = np.flatnonzero(np.isclose(p_bay, p_bay.max()))
            return int(best[0]), (p_bay / p_bay.sum()).tolist()
        record("marginal", fold, 0, marginal)
        for learner in a.learners:
            for seed in a.seeds:
                torch.manual_seed(seed)
                model = LEARNERS[learner]()
                opt = torch.optim.Adam(model.parameters(), 1e-3)
                rng = np.random.default_rng([fold, 7, 0])          # data order shared across learners and seeds
                for step in range(a.updates):
                    cases = sample_cases(rng, fold, 64)
                    x = torch.from_numpy(np.stack([tokens(c) for c in cases]))
                    y = torch.tensor([c.repair_bay for c in cases])
                    loss = F.cross_entropy(model(x), y)
                    opt.zero_grad(); loss.backward(); opt.step()
                model.eval()

                def choose(c, model=model):
                    with torch.no_grad():
                        p_ = model(torch.from_numpy(tokens(c))[None]).softmax(1)[0].double().numpy()
                    return int(p_.argmax()), p_.tolist()
                record(learner, fold, seed, choose)
                print(fold, learner, seed, flush=True)
    with open(a.out / "rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    (a.out / "summary.json").write_text(json.dumps(dict(predictions_commit=a.predictions_commit, updates=a.updates,
                                                        summary=summary), indent=1))
    print(json.dumps(summary, indent=1))


def summarize(rows):
    out = {}
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["fold"], r["seed"]), []).append(r)
    for (m, fold, seed), rs in sorted(groups.items()):
        pairs = {}
        for r in rs:
            pairs.setdefault(r["pair"], {})[r["which"]] = r
        def both(sel):
            v = [int(p["a"]["correct"] and p["b"]["correct"]) for p in pairs.values() if p["a"]["decisive"] and sel(p["a"])]
            return [float(np.mean(v)), len(v)] if v else None
        out.setdefault(m, {}).setdefault(f"fold{fold}", {})[str(seed)] = dict(
            held_pairs_both=both(lambda r: r["held"]), seen_pairs_both=both(lambda r: not r["held"]),
            held_episodes=float(np.mean([r["correct"] for r in rs if r["held"]])),
            easy_episodes=float(np.mean([r["correct"] for r in rs if not r["decisive"]])))
    return out


if __name__ == "__main__":
    main()
