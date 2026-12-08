"""Benchmark calibrated Reality Ledger shrinkage against a prior-only baseline and raw readout.

Reads completed five-seed development runs (default: ``runs/replication-20261208``) where
ledger shrinkage weights were fitted on the disjoint calibration split (900000+) and
evaluated on cohort 1400000+.  Compares:
  1. Raw model readout (``p_own`` / ``p_swap``)
  2. Prior-only baseline on non-direct views (``base_rate`` for partial/indirect/none; raw for direct)
  3. Prior-only baseline on uncovered (dreamed) views only (``base_rate`` for indirect/none; raw for direct/partial)
  4. Calibrated Reality Ledger (``ledger_p`` / ``ledger_swap_p``, fitted weights ``w_partial``, ``w_dreamed``)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from afterimage.contamination import aurc

SEEDS = (1729, 1730, 1731, 1732, 1733)
CONDITIONS = ("direct", "partial", "indirect", "none")


def _brier(p, y):
    return (np.asarray(p, float) - np.asarray(y, float)) ** 2


def _logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def _boot_ci(diff, boots=10_000, seed=1729):
    d = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (boots, len(d)))
    m = d[idx].mean(axis=1)
    return {"mean": float(d.mean()), "ci95": [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]}


def evaluate(root: Path, arm: str = "0") -> dict:
    out = {"scope": "development", "root": str(root), "arm": arm, "per_seed_weights": {}, "conditions": {}}
    by_cond_seed = {c: {} for c in CONDITIONS}

    for s in SEEDS:
        folder = root / f"s{s}" / f"dev-{arm}"
        saved = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        rows = json.loads((folder / "rows.json").read_text(encoding="utf-8"))
        manifest = saved["manifest"]
        base_rate = float(manifest["probe_base_rate"])
        out["per_seed_weights"][str(s)] = {
            "base_rate": base_rate,
            "ledger_weights": manifest["ledger_weights"],
        }
        for cond in CONDITIONS:
            sub = sorted([r for r in rows if r["recontact"] == cond], key=lambda r: r["seed"])
            y = np.array([r["truth"] for r in sub], dtype=float)
            p_raw_own = np.array([r["p_own"] for r in sub], dtype=float)
            p_led_own = np.array([r["ledger_p"] for r in sub], dtype=float)
            p_raw_swap = np.array([r["p_swap"] for r in sub], dtype=float)
            p_led_swap = np.array([r["ledger_swap_p"] for r in sub], dtype=float)
            p_prior = np.full_like(y, base_rate)

            b_raw_own = _brier(p_raw_own, y)
            b_led_own = _brier(p_led_own, y)
            b_prior = _brier(p_prior, y)
            b_raw_swap = _brier(p_raw_swap, y)
            b_led_swap = _brier(p_led_swap, y)

            by_cond_seed[cond][str(s)] = {
                "n_worlds": len(sub),
                "brier": {
                    "raw_own": float(b_raw_own.mean()),
                    "ledger_own": float(b_led_own.mean()),
                    "prior_only": float(b_prior.mean()),
                    "raw_swap": float(b_raw_swap.mean()),
                    "ledger_swap": float(b_led_swap.mean()),
                },
                "log_loss": {
                    "raw_own": float(_logloss(p_raw_own, y).mean()),
                    "ledger_own": float(_logloss(p_led_own, y).mean()),
                    "prior_only": float(_logloss(p_prior, y).mean()),
                },
                "aurc": {
                    "raw_own": aurc(p_raw_own, y),
                    "ledger_own": aurc(p_led_own, y),
                    "prior_only": aurc(p_prior, y),
                },
                # Positive = ledger beats the comparator (lower Brier error)
                "ledger_vs_raw_own_brier_gain": _boot_ci(b_raw_own - b_led_own),
                "ledger_vs_prior_own_brier_gain": _boot_ci(b_prior - b_led_own),
                "prior_vs_raw_own_brier_gain": _boot_ci(b_raw_own - b_prior),
                "ledger_vs_raw_swap_brier_gain": _boot_ci(b_raw_swap - b_led_swap),
                "ledger_vs_prior_swap_brier_gain": _boot_ci(b_prior - b_led_swap),
            }

    for cond in CONDITIONS:
        seeds_data = by_cond_seed[cond]
        out["conditions"][cond] = {
            "per_seed": seeds_data,
            "across_seed_summary": {
                "mean_brier_raw_own": mean(v["brier"]["raw_own"] for v in seeds_data.values()),
                "mean_brier_ledger_own": mean(v["brier"]["ledger_own"] for v in seeds_data.values()),
                "mean_brier_prior_only": mean(v["brier"]["prior_only"] for v in seeds_data.values()),
                "mean_aurc_raw_own": mean(v["aurc"]["raw_own"] for v in seeds_data.values()),
                "mean_aurc_ledger_own": mean(v["aurc"]["ledger_own"] for v in seeds_data.values()),
                "mean_aurc_prior_only": mean(v["aurc"]["prior_only"] for v in seeds_data.values()),
                "ledger_vs_raw_own_mean_gain": mean(v["ledger_vs_raw_own_brier_gain"]["mean"] for v in seeds_data.values()),
                "ledger_vs_raw_own_pos_ci_seeds": sum(v["ledger_vs_raw_own_brier_gain"]["ci95"][0] > 0 for v in seeds_data.values()),
                "ledger_vs_prior_own_mean_gain": mean(v["ledger_vs_prior_own_brier_gain"]["mean"] for v in seeds_data.values()),
                "ledger_vs_prior_own_pos_ci_seeds": sum(v["ledger_vs_prior_own_brier_gain"]["ci95"][0] > 0 for v in seeds_data.values()),
                "ledger_vs_prior_own_neg_ci_seeds": sum(v["ledger_vs_prior_own_brier_gain"]["ci95"][1] < 0 for v in seeds_data.values()),
                "ledger_vs_prior_swap_mean_gain": mean(v["ledger_vs_prior_swap_brier_gain"]["mean"] for v in seeds_data.values()),
                "ledger_vs_prior_swap_pos_ci_seeds": sum(v["ledger_vs_prior_swap_brier_gain"]["ci95"][0] > 0 for v in seeds_data.values()),
            },
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("runs/replication-20261208"))
    ap.add_argument("--arm", default="0")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    result = evaluate(a.root, a.arm)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    compact = {c: result["conditions"][c]["across_seed_summary"] for c in CONDITIONS}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
