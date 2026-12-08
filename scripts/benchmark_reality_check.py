"""Verify and summarize a five-seed development one-glance reality-check benchmark at equal budgets.

Verifies per seed and dream type:
  * Exact expected 100 world IDs (``dev_base .. dev_base + 99``) for every policy and budget
  * Uniqueness of ``(seed, budget, policy, dream)`` rows
  * Exact observation-budget equality (``real_observations_used == budget``) on every row
  * Checkpoint SHA-256 against the replication summary when ``--replication-summary`` is supplied

Reports paired gains and collateral-flip differences against both random and fixed looks,
including inconclusive and adverse comparisons.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = (1729, 1730, 1731, 1732, 1733)
POLICIES = ("random", "fixed", "uncertainty", "raw_uncertainty", "oracle")


def verify_and_load(root: Path, *, dev_base: int = 1_850_000, n_worlds: int = 100,
                    dreams=("own", "swap"), budgets=(1, 2),
                    replication_summary: Path | None = None) -> tuple[dict, dict]:
    expected_worlds = set(range(dev_base, dev_base + n_worlds))
    expected_ckpts = {}
    if replication_summary is not None and replication_summary.exists():
        rep = json.loads(replication_summary.read_text(encoding="utf-8"))
        expected_ckpts = {int(k): v["checkpoint_sha256"] for k, v in rep["training"].items()}

    data = {}
    audit = {}
    for dream in dreams:
        for s in SEEDS:
            folder = root / f"rc-s{s}-{dream}"
            rows_path = folder / "rows.json"
            man_path = folder / "manifest.json"
            rows = json.loads(rows_path.read_text(encoding="utf-8"))
            manifest = json.loads(man_path.read_text(encoding="utf-8"))
            if expected_ckpts and manifest.get("checkpoint_sha256") != expected_ckpts[s]:
                raise ValueError(f"Checkpoint hash mismatch in {folder}")
            if manifest.get("dream") != dream:
                raise ValueError(f"Dream type mismatch in {folder}")

            seen = set()
            for r in rows:
                key = (int(r["seed"]), int(r["budget"]), str(r["policy"]), str(r["dream"]))
                if key in seen:
                    raise ValueError(f"Duplicate row {key} in {folder}")
                seen.add(key)
                if r["dream"] != dream:
                    raise ValueError(f"Unexpected dream={r['dream']} in {folder}")
                if int(r["real_observations_used"]) != int(r["budget"]):
                    raise ValueError(f"Budget mismatch at {key} in {folder}: used={r['real_observations_used']}")

            expected_keys = {
                (w, b, pol, dream)
                for w in expected_worlds for b in budgets for pol in POLICIES
            }
            if seen != expected_keys:
                missing = len(expected_keys - seen)
                extra = len(seen - expected_keys)
                raise ValueError(f"Row coverage mismatch in {folder}: missing={missing}, extra={extra}")

            data[(s, dream)] = rows
            audit[f"s{s}-{dream}"] = {
                "rows": len(rows),
                "unique_worlds": len(expected_worlds),
                "rows_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
                "checkpoint_sha256": manifest.get("checkpoint_sha256"),
                "seconds": manifest.get("seconds"),
                "ledger_weights": manifest.get("ledger_weights"),
                "all_budgets_exact": True,
            }
    return data, audit


def summarize(root: Path, *, dev_base: int = 1_850_000, n_worlds: int = 100,
              dreams=("own", "swap"), budgets=(1, 2),
              replication_summary: Path | None = None) -> dict:
    data, audit = verify_and_load(
        root, dev_base=dev_base, n_worlds=n_worlds, dreams=dreams, budgets=budgets,
        replication_summary=replication_summary,
    )
    rng = np.random.default_rng(1729)
    out = {
        "scope": "development",
        "root": str(root),
        "dev_base": dev_base,
        "n_worlds": n_worlds,
        "verification": audit,
        "conditions": {},
    }
    for dream in dreams:
        for budget in budgets:
            per = {}
            for s in SEEDS:
                rows = data[(s, dream)]
                for pol in POLICIES:
                    sub = sorted([r for r in rows if r["budget"] == budget and r["policy"] == pol],
                                 key=lambda r: r["seed"])
                    per[(s, pol)] = {
                        k: np.array([r[k] for r in sub], float)
                        for k in ("brier_gain", "facts_corrected", "collateral_flips",
                                  "wrong_before", "selective_repair_per_look")
                    }
            entry = {
                "wrong_facts_before_mean": float(np.mean([per[(s, "random")]["wrong_before"].mean() for s in SEEDS])),
                "policies": {},
                "paired_contrasts": {},
            }
            for pol in POLICIES:
                entry["policies"][pol] = {
                    k: float(np.mean([per[(s, pol)][k].mean() for s in SEEDS]))
                    for k in ("brier_gain", "facts_corrected", "collateral_flips", "selective_repair_per_look")
                }
            pairs = (
                ("uncertainty", "random"),
                ("uncertainty", "fixed"),
                ("raw_uncertainty", "random"),
                ("raw_uncertainty", "fixed"),
                ("raw_uncertainty", "uncertainty"),
                ("oracle", "raw_uncertainty"),
                ("oracle", "uncertainty"),
            )
            for a, b in pairs:
                for metric in ("brier_gain", "collateral_flips", "selective_repair_per_look"):
                    diffs, ci_lo, ci_hi, per_seed_ci = [], [], [], {}
                    for s in SEEDS:
                        d = per[(s, a)][metric] - per[(s, b)][metric]
                        idx = rng.integers(0, len(d), (5000, len(d)))
                        m = d[idx].mean(axis=1)
                        lo, hi = float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))
                        diffs.append(float(d.mean()))
                        ci_lo.append(lo)
                        ci_hi.append(hi)
                        per_seed_ci[str(s)] = {"mean": float(d.mean()), "ci95": [lo, hi]}
                    entry["paired_contrasts"][f"{a}_minus_{b}.{metric}"] = {
                        "across_seed_mean": float(np.mean(diffs)),
                        "per_seed": per_seed_ci,
                        "seeds_ci_above_0": int(sum(lo > 0 for lo in ci_lo)),
                        "seeds_ci_below_0": int(sum(hi < 0 for hi in ci_hi)),
                    }
            out["conditions"][f"dream={dream},budget={budget}"] = entry
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--dev-base", type=int, default=1_850_000)
    ap.add_argument("--n-worlds", type=int, default=100)
    ap.add_argument("--replication-summary", type=Path,
                    default=Path("docs/evidence/dream-replication-20261208/summary.json"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    res = summarize(a.root, dev_base=a.dev_base, n_worlds=a.n_worlds,
                    replication_summary=a.replication_summary)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    compact = {
        cond: {
            "policies": v["policies"],
            "contrasts": {
                k: {
                    "mean": round(c["across_seed_mean"], 4),
                    "pos_ci": c["seeds_ci_above_0"],
                    "neg_ci": c["seeds_ci_below_0"],
                }
                for k, c in v["paired_contrasts"].items()
            },
        }
        for cond, v in res["conditions"].items()
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
