"""Policy-neutral evaluation. Compare two locked utility forecasts, paired by family."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .build_cascade import ROOT, digest
from .cascade import AIMS, TRIPLES

ORDER = np.lexsort((AIMS, abs(AIMS)))
FACTORS = ("geometry", "kick", "goal")


def choose(scores):
    return ORDER[np.argmax(scores[..., ORDER], axis=-1)]


def take(u, idx):
    return np.take_along_axis(u, idx[..., None], axis=-1)[..., 0]


def bootstrap(diff):
    means = diff.reshape(len(diff), -1).mean(1)
    index = np.random.default_rng(18122631).integers(len(diff), size=(10000, len(diff)))
    return np.quantile(means[index].mean(1), [.025, .975]).tolist()


def disjoint(u, axis):
    best = u == u.max(-1, keepdims=True)
    return (u.max(-1) > 0).all(axis) & ~best.all(axis).any(-1)


def evaluate(success, forecast):
    u = success[..., TRIPLES].mean(-1)
    if (forecast.shape != u.shape or not np.isfinite(forecast).all()
            or np.any((forecast < 0) | (forecast > 1))):
        raise ValueError(f"Expected finite probabilities with shape {u.shape}")
    idx = choose(forecast)
    chosen, best = take(u, idx), u.max(-1)
    pairs = {}
    for axis, name in enumerate(FACTORS, 1):
        hard = disjoint(u, axis)
        both = (chosen == best).all(axis)
        pairs[name] = dict(disjoint_solvable=int(hard.sum()),
                           both_optimal=int((both & hard).sum()))
    metrics = dict(decisions=best.size, executions=int(round(chosen.sum()*3)),
                   success=float(chosen.mean()), regret=float((best-chosen).mean()),
                   nominal=float(take(success[..., TRIPLES[:, 1]], idx).mean()),
                   solvable_success=float(chosen[best > 0].mean()) if best.any() else None,
                   utility_mse=float(np.mean((u-forecast)**2)), pairs=pairs)
    return metrics, chosen


def compare(success, direct, rollout):
    d, a = evaluate(success, direct)
    r, b = evaluate(success, rollout)
    diff = b-a
    return dict(direct=d, rollout=r, gain=float(diff.mean()), ci95=bootstrap(diff),
                won=int((diff > 0).sum()), tied=int((diff == 0).sum()),
                lost=int((diff < 0).sum()))


def read_forecast(path, fingerprint):
    with np.load(path, allow_pickle=False) as f:
        if str(f["public_sha256"].item()) != fingerprint:
            raise ValueError(f"Different public inputs for {path}")
        return str(f["mode"].item()), f["utility"]


def score_files(folder, direct, rollout):
    manifest = json.loads((folder.parent/"manifest.json").read_text())
    for file in ("public.npz", "truth.npz"):
        if digest(folder/file) != manifest["files"][folder.name+"/"+file]:
            raise ValueError(f"Archive mismatch for {file}")
    fingerprint = digest(folder/"public.npz")
    mode, a = read_forecast(direct, fingerprint)
    other, b = read_forecast(rollout, fingerprint)
    if mode != other:
        raise ValueError("Direct and rollout must have the same observation mode")
    with np.load(folder/"truth.npz") as truth:
        return dict(mode=mode, **compare(truth["success"], a, b))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split")
    parser.add_argument("direct", type=Path)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("--root", default=ROOT, type=Path)
    args = parser.parse_args()
    print(json.dumps(score_files(args.root/args.split, args.direct, args.rollout), indent=2))
