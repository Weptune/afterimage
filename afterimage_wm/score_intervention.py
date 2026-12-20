"""Paired evaluation of blind pulse forecasts on familiar and unseen combinations."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_intervention import ROOT, Decisions, verify
from .intervention import AIMS, CLOCK, COMBOS, NOVEL, PULSES
from .score_cascade import bootstrap

ORDER = np.lexsort((PULSES, abs(PULSES)))


def choose(pred):
    return ORDER[pred[..., ORDER].argmax(-1)]


def gather(u, ids):
    return np.take_along_axis(u, ids[..., None], -1)[..., 0]


def subsets(public):
    np.testing.assert_array_equal(public["launch"], AIMS[COMBOS[:, 0]])
    np.testing.assert_array_equal(public["clock"], CLOCK[COMBOS[:, 1]])
    return {"familiar": ~NOVEL, "unseen": NOVEL}


def pairs(u, combos, factor):
    """Pairs that differ in exactly one variable within an evaluation subset."""
    if factor == "goal":
        return u[..., 0, :], u[..., 1, :]
    shared = combos[:, 1 if factor == "launch" else 0]
    ids = np.stack([np.flatnonzero(shared == i) for i in range(4)])
    return u[:, ids[:, 0]], u[:, ids[:, 1]]


def metrics(u, hits, forecast, combos):
    pick = choose(forecast)
    chosen = gather(u, pick)
    best = u.max(-1)
    hard = {}
    for key in ("launch", "clock", "goal"):
        left, right = pairs(u, combos, key)
        # A single pulse must lose more than .05 on at least one of the two rows.
        l_ok = left >= left.max(-1, keepdims=True)-.05
        r_ok = right >= right.max(-1, keepdims=True)-.05
        mask = ((left.max(-1) >= .5) & (right.max(-1) >= .5) & ~(l_ok & r_ok).any(-1))
        a, b = pairs(forecast, combos, key)
        both = gather(l_ok, choose(a)) & gather(r_ok, choose(b))
        hard[key] = dict(pairs=int(mask.sum()), both_near_best=int((mask & both).sum()))
    return dict(precision=float(chosen.mean()), regret=float((best-chosen).mean()),
                hit_rate=float(gather(hits, pick).mean()),
                utility_mse=float(np.mean((forecast-u)**2)), pairs=hard), chosen


def compare(u, hits, combos, direct, rollout):
    if direct.shape != rollout.shape or direct.shape[1:] != u.shape or not len(direct):
        raise ValueError("Mismatched evaluation rows")
    stats, rows = {}, []
    for key, pred in (("direct", direct), ("rollout", rollout)):
        if not np.isfinite(pred).all() or pred.min() < 0 or pred.max() > 1:
            raise ValueError("Forecasts outside [0,1]")
        scores, chosen = zip(*(metrics(u, hits, f, combos) for f in pred))
        stats[key] = scores
        rows.append(np.stack(chosen))
    diff = rows[1]-rows[0]
    return dict(gain=float(diff.mean()), ci95=bootstrap(diff.mean(0)),
                per_seed=diff.reshape(len(diff), -1).mean(1).tolist(), results=stats)


def score(folder, direct, rollout):
    decisions = Decisions(folder)
    forecasts = []
    for file in (direct, rollout):
        with np.load(file) as f:
            if f["public_sha256"].item() != decisions.fingerprint:
                raise ValueError("Different public inputs")
            values = f["utility"]
            if values.shape[1:] != (*decisions.shape, len(PULSES)):
                raise ValueError("Expected full menu for all decisions")
            forecasts.append(values)
    with np.load(verify(folder, "truth")) as f:
        u, hits = f["utility"], f["hits"]
    return {k: compare(u[:, m], hits[:, m], COMBOS[m], *(v[:, :, m] for v in forecasts))
            for k, m in subsets(decisions.data).items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direct", type=Path)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("--folder", type=Path, default=ROOT/"dev")
    args = parser.parse_args()
    print(json.dumps(score(args.folder, args.direct, args.rollout), indent=2))
