"""PyTorch-free independent verifier for the Fresh 17-Network Multi-Architecture Cohort & Matched-CEM study.

Verifies:
  1. Exact SHA-256 (LF-normalized) match of `mujoco_afterimage/fresh_cohort_eval.py` against `manifest_fresh_cohort.json`.
  2. Exact recomputation of EVERY group mean, amortized N=25 cost, paired scene-clustered 95% CI,
     inspector-level win counts, and per-family mean +/- seed std directly from `fresh_cohort_rows.json`.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

EV_DIR = Path("docs/evidence/fresh-cohort-v1")


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    manifest = json.loads((EV_DIR / "manifest_fresh_cohort.json").read_text(encoding="utf-8"))
    res = json.loads((EV_DIR / "fresh_cohort_results.json").read_text(encoding="utf-8"))
    rows = json.loads((EV_DIR / "fresh_cohort_rows.json").read_text(encoding="utf-8"))

    # 1. Verify pre-training frozen code SHA-256
    for rel, exp in manifest["code_sha256_lf"].items():
        act = sha256_lf(Path(rel))
        assert act == exp, f"Code SHA mismatch for {rel}: {act} != {exp}"

    insps = rows["inspectors"]
    assert len(insps) == 17, f"Expected 17 fresh inspectors, got {len(insps)}"
    assert len(rows["scene_ids"]) == 60 and len(set(rows["scene_ids"])) == 60

    groups = {
        "natural_9": [i for i, sp in enumerate(insps) if sp["group"] == "natural"],
        "controlled_in_basis_4": [i for i, sp in enumerate(insps) if sp["group"] == "controlled_in_basis"],
        "in_basis_all_13": [i for i, sp in enumerate(insps) if sp["group"] != "controlled_out_of_basis"],
        "out_of_basis_4": [i for i, sp in enumerate(insps) if sp["group"] == "controlled_out_of_basis"],
        "all_17": list(range(17)),
    }
    K = int(res["probe_budget_K"])
    c_probe = float(res["probe_cost_usd"])

    # 2. Exact recomputation of all group means, defects, CIs, and inspector-level win counts
    for gname, idxs in groups.items():
        gs = res["by_group"][gname]
        for m, mat_list in rows["raw_costs"].items():
            mat = np.asarray(mat_list, dtype=np.float64)[idxs]
            dmat = np.asarray(rows["raw_defs"][m], dtype=np.float64)[idxs]
            assert mat.shape == (len(idxs), 60)
            assert abs(float(mat.mean()) - gs[m]["mean_cost"]) < 5e-4, f"{gname}/{m} mean mismatch"
            assert abs(float(dmat.mean()) - gs[m]["defect_pct"]) < 5e-2, f"{gname}/{m} defect mismatch"
            amort = float(mat.mean()) + (0.0 if m in ("always_clamp", "universal_k0_32bank") else K * c_probe / 25.0)
            assert abs(amort - gs[m]["amortized_N25"]) < 5e-4, f"{gname}/{m} N25 mismatch"

        sa_sc = np.asarray(rows["raw_costs"]["surrogate_cont_adam"], dtype=np.float64)[idxs].mean(axis=0)
        rp_sc = np.asarray(rows["raw_costs"]["rich_phys_cont_cem"], dtype=np.float64)[idxs].mean(axis=0)
        ci_map = {
            "rich_cem_minus_surr_adam": (rp_sc, sa_sc),
            "rich_32bank_minus_surr_adam": (np.asarray(rows["raw_costs"]["rich_phys_32bank"], dtype=np.float64)[idxs].mean(axis=0), sa_sc),
            "surr_32bank_minus_surr_adam": (np.asarray(rows["raw_costs"]["surrogate_32bank"], dtype=np.float64)[idxs].mean(axis=0), sa_sc),
            "rays_cem_minus_surr_adam": (np.asarray(rows["raw_costs"]["calib_rays_cont_cem"], dtype=np.float64)[idxs].mean(axis=0), sa_sc),
            "universal_minus_surr_adam": (np.asarray(rows["raw_costs"]["universal_k0_32bank"], dtype=np.float64)[idxs].mean(axis=0), sa_sc),
            "clamp_minus_surr_adam": (np.asarray(rows["raw_costs"]["always_clamp"], dtype=np.float64)[idxs].mean(axis=0), sa_sc),
            "rich_32bank_minus_rich_cem": (np.asarray(rows["raw_costs"]["rich_phys_32bank"], dtype=np.float64)[idxs].mean(axis=0), rp_sc),
        }
        for cname, (a, b) in ci_map.items():
            md, lo, hi = paired_ci(a, b)
            rec = gs["_paired_ci95_scene_clustered"][cname]
            assert abs(md - rec["mean_diff"]) < 5e-4 and abs(lo - rec["ci95_lo"]) < 5e-4 and abs(hi - rec["ci95_hi"]) < 5e-4, f"{gname}/{cname} CI mismatch"

        per_rp = np.asarray(rows["raw_costs"]["rich_phys_cont_cem"], dtype=np.float64)[idxs].mean(axis=1)
        per_sa = np.asarray(rows["raw_costs"]["surrogate_cont_adam"], dtype=np.float64)[idxs].mean(axis=1)
        assert int((per_sa < per_rp).sum()) == gs["_inspector_level_stats"]["surr_adam_beats_rich_cem_count"]

    # 3. Exact family-level mean +/- seed std verification
    for frow in res["by_family"]:
        f_idx = [i for i, sp in enumerate(insps) if sp["family"] == frow["family"]]
        assert len(f_idx) == frow["n_seeds"]
        for m in rows["raw_costs"]:
            sm = np.asarray(rows["raw_costs"][m], dtype=np.float64)[f_idx].mean(axis=1)
            assert abs(float(sm.mean()) - frow[m]["mean_cost"]) < 5e-4
            assert abs(float(sm.std()) - frow[m]["seed_std"]) < 5e-4

    print("PASS: Fresh 17-network cohort SHA-256 lock, 5 groups, 7 multi-seed families, inspector-level stats, and all paired CIs verified (PyTorch-free)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
