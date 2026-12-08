"""Quantify donor-reuse dependence in cyclic donor-swap cohorts (development only).

In ``afterimage.contamination.assay``, row ``i`` uses world ``(i+1) mod N`` as its donor,
making the per-row score sequence 1-dependent around the cycle.  This script compares four
95% confidence intervals on the direct-recontact primary contrast across all five seeds:
  1. Naive IID world bootstrap (historical estimator)
  2. Circular block bootstrap (block length L=4, respecting 1-dependence)
  3. Newey-West lag-1 HAC normal interval (analytic 1-dependent variance)
  4. Disjoint even/odd half-sample intervals (zero shared worlds between included pairs)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

SEEDS = (1729, 1730, 1731, 1732, 1733)


def _iid_boot(d: np.ndarray, boots: int = 10_000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (boots, len(d)))
    m = d[idx].mean(axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def _circular_block_boot(d: np.ndarray, block: int = 4, boots: int = 10_000, seed: int = 0) -> list[float]:
    n = len(d)
    k = math.ceil(n / block)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (boots, k))
    offsets = np.arange(block)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(boots, k * block)[:, :n] % n
    m = d[idx].mean(axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def _newey_west_lag1(d: np.ndarray) -> dict:
    n = len(d)
    mu = float(d.mean())
    c = d - mu
    gamma0 = float(np.dot(c, c) / n)
    gamma1 = float(np.dot(c, np.roll(c, -1)) / n)
    rho1 = gamma1 / gamma0 if gamma0 > 1e-18 else 0.0
    var_iid = gamma0 / n
    var_nw = max(gamma0 + 2.0 * gamma1, 1e-18) / n
    se_iid = math.sqrt(var_iid)
    se_nw = math.sqrt(var_nw)
    return {
        "lag1_autocorr": rho1,
        "se_iid": se_iid,
        "se_nw_lag1": se_nw,
        "se_ratio_nw_to_iid": se_nw / se_iid if se_iid > 0 else 1.0,
        "ci95_nw_lag1": [mu - 1.96 * se_nw, mu + 1.96 * se_nw],
    }


def analyze(root: Path) -> dict:
    out = {"scope": "development", "root": str(root), "arms": {}}
    for arm in ("0", "0.9"):
        arm_res = {}
        for s in SEEDS:
            rows = json.loads((root / f"s{s}" / f"dev-{arm}" / "rows.json").read_text(encoding="utf-8"))
            direct = sorted([r for r in rows if r["recontact"] == "direct"], key=lambda r: r["seed"])
            d = np.array([(r["pa_swap"] - r["truth"]) ** 2 - (r["pa_neutral"] - r["truth"]) ** 2 for r in direct])
            iid = _iid_boot(d)
            cbb = _circular_block_boot(d, block=4)
            nw = _newey_west_lag1(d)
            even_ci = _iid_boot(d[0::2])
            odd_ci = _iid_boot(d[1::2])
            arm_res[str(s)] = {
                "n": len(d),
                "mean": float(d.mean()),
                "ci95_iid_boot": iid,
                "ci95_circular_block4": cbb,
                "width_ratio_block4_to_iid": (cbb[1] - cbb[0]) / max(iid[1] - iid[0], 1e-12),
                **nw,
                "ci95_disjoint_even": even_ci,
                "ci95_disjoint_odd": odd_ci,
            }
        out["arms"][arm] = {
            "per_seed": arm_res,
            "summary": {
                "pos_ci_iid_boot": sum(v["ci95_iid_boot"][0] > 0 for v in arm_res.values()),
                "pos_ci_block4": sum(v["ci95_circular_block4"][0] > 0 for v in arm_res.values()),
                "pos_ci_nw_lag1": sum(v["ci95_nw_lag1"][0] > 0 for v in arm_res.values()),
                "mean_lag1_autocorr": float(np.mean([v["lag1_autocorr"] for v in arm_res.values()])),
                "max_width_ratio_block4_to_iid": float(max(v["width_ratio_block4_to_iid"] for v in arm_res.values())),
            },
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("runs/replication-20261208"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    res = analyze(a.root)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v["summary"] for k, v in res["arms"].items()}, indent=2))


if __name__ == "__main__":
    main()
