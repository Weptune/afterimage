"""Where does the learned-transition marginal ablation get its above-zero pair score?

The programmed filter's marginal readout scores 0 held-out pairs; the same readout on models with a
learned 6 x 6 transition scores about a quarter of pairs. Hypothesis: the learned matrix is not
exactly uniform within the valid rotations, so the per-bay marginals after the unseen turn still
depend on the earlier order (a residual side channel). Interventions on identical checkpoints, with
perception, indices and tie-breaking fixed:

  original      the learned matrix
  classavg      within each source row, mass spread uniformly inside each destination class
                (valid rotations of the source vs. the other order), class totals preserved
  physical      exact uniform rotation, zero mass on the other order
  interp_a      (1 - a) original + a classavg, a in 0.25, 0.5, 0.75
  round_d       original rounded to d decimals and renormalized (d = 1, 2, 3)
  noise         classavg plus a random perturbation with the same Frobenius norm as
                (original - classavg), projected to keep row sums, clipped at 0 (3 draws)

For each variant: joint and marginal readouts (pairs both right, held-out and seen), and a side
channel measurement: the largest absolute difference between the per-bay identity marginals of the
two members of an opposite-order pair after the turn (zero for exact marginals).

    python -m scripts.carousel_transition_projection --runs runs/carousel/structured/f*-learned-i* \\
        --out docs/evidence/carousel-folds-development/transition_projection
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from afterimage.carousel_doors import Layout, libraries
from afterimage.carousel_folds import held_out
from afterimage.carousel_pairs import audit, opposite_pairs
from afterimage.hypothesis_model import PERMS, ROT, Structured, perm_logprob
from afterimage.splits import allocate
from scripts.carousel_structured import episode_events

VALID = (ROT.sum(1) > 0).float()           # VALID[a, c] = 1 if c is a rotation of a


def classavg(T):
    out = torch.zeros_like(T)
    for a in range(6):
        for m in (VALID[a], 1 - VALID[a]):
            tot = (T[a] * m).sum()
            out[a] += m * tot / m.sum()
    return out


def variants(T, rng):
    ca = classavg(T)
    v = dict(original=T, classavg=ca, physical=VALID / 3)
    for x in (0.25, 0.5, 0.75):
        v[f"interp_{x}"] = (1 - x) * T + x * ca
    for d in (1, 2, 3):
        r = torch.round(T * 10 ** d) / 10 ** d
        v[f"round_{d}"] = r / r.sum(1, keepdim=True)
    norm = float((T - ca).norm())
    for i in range(3):
        n = torch.tensor(rng.normal(size=(6, 6)), dtype=T.dtype)
        n = n - n.mean(1, keepdim=True)
        n = n / n.norm() * norm
        z = (ca + n).clamp_min(0)
        v[f"noise_{i}"] = z / z.sum(1, keepdim=True)
    return v


def stats(T):
    ent = -(T * torch.log(T.clamp_min(1e-12))).sum(1)
    valid_mass = (T * VALID).sum(1)
    nonuni = torch.stack([(T[a] * VALID[a]).max() - (T[a] * VALID[a] + (1 - VALID[a])).min() for a in range(6)])
    return dict(valid_mass_mean=float(valid_mass.mean()), valid_mass_min=float(valid_mass.min()),
                row_entropy_mean=float(ent.mean()), within_orbit_range_max=float(nonuni.max()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--layouts", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    _, dev = libraries()
    lays = [Layout.from_seed(allocate("carousel/dev", i), dev, timing=(0, 1), identity="fixed") for i in range(a.layouts)]
    cache = []
    for lay in lays:
        for pair in opposite_pairs(lay.seed):
            if not pair.decisive:
                continue
            _, (ea, eb) = audit(lay, pair)
            evs = [episode_events(e) for e in (ea, eb)]
            cache.append((pair, {k: torch.cat([e[k] for e in evs]) for k in evs[0]}, (ea.case, eb.case)))
    out_rows, stat_rows = [], []
    for run in a.runs:
        cfg = json.loads((run / "manifest.json").read_text())["config"]
        fold = int(cfg["fold"])
        model = Structured("joint", "learned")
        snap = torch.load(run / "final.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(snap["model"] if "model" in snap else snap)
        model.eval()
        T0 = model.transition().detach()
        rng = np.random.default_rng([fold, cfg["init_seed"], 5])
        with torch.inference_mode():
            percs = [model.perception(ev) for _, ev, _ in cache]
        for name, T in variants(T0, rng).items():
            stat_rows.append(dict(run=str(run), variant=name, **stats(T)))
            cnt = defaultdict(lambda: [0, 0])
            side = []
            for (pair, ev, cases), pp in zip(cache, percs):
                from afterimage.hypothesis_model import solve
                held = held_out(fold, cases[0].order, cases[0].fault_bay, cases[0].clue_bay)
                for mem in ("joint", "marginal"):
                    rep, _ = solve(pp, mem, T)
                    ok = all(int(rep[i].argmax()) == c.repair_bay for i, c in enumerate(cases))
                    cnt[(mem, "held" if held else "seen")][0] += ok
                    cnt[(mem, "held" if held else "seen")][1] += 1
                prior = perm_logprob(pp["view"]).exp() @ T
                marg = torch.einsum("bc,cn->bn", prior, torch.nn.functional.one_hot(PERMS, 3).float().flatten(1))
                side.append(float((marg[0] - marg[1]).abs().max()))
            for (mem, split), (ok, n) in cnt.items():
                out_rows.append(dict(run=str(run), fold=fold, init=cfg["init_seed"], variant=name, readout=mem, split=split,
                                     pairs_ok=ok, pairs=n, side_channel_max=max(side), side_channel_mean=float(np.mean(side))))
        print(run, flush=True)
    for fname, rows in (("rows.csv", out_rows), ("matrix_stats.csv", stat_rows)):
        with open(a.out / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    agg = defaultdict(lambda: [0, 0])
    sc = defaultdict(list)
    for r in out_rows:
        agg[(r["variant"], r["readout"], r["split"])][0] += r["pairs_ok"]
        agg[(r["variant"], r["readout"], r["split"])][1] += r["pairs"]
        sc[r["variant"]].append(r["side_channel_mean"])
    lines = ["| Variant | Joint held | Joint seen | Marginal held | Marginal seen | Mean side channel |", "|---|---|---|---|---|---|"]
    for v in dict.fromkeys(r["variant"] for r in out_rows):
        c = lambda m, s: f"{agg[(v, m, s)][0]}/{agg[(v, m, s)][1]}"
        lines.append(f"| {v} | {c('joint', 'held')} | {c('joint', 'seen')} | {c('marginal', 'held')} | {c('marginal', 'seen')} | {np.mean(sc[v]):.4f} |")
    (a.out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
