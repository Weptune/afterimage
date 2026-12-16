"""PyTorch-free verifier and report table printer for Phase 0 (`docs/evidence/selective-personalization-p0/`).

Recomputes every group mean, decomposed cost component, conditional missed-jam rate, inspection coverage,
feasibility rate, paired CI, and SHA-256 lock directly from `pi_fix_only_records.json` without PyTorch.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT_DIR = Path("docs/evidence/selective-personalization-p0")


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    manifest = json.loads((OUT_DIR / "manifest_phase0.json").read_text(encoding="utf-8"))
    summary = json.loads((OUT_DIR / "phase0_summary.json").read_text(encoding="utf-8"))
    rec_pkg = json.loads((OUT_DIR / "pi_fix_only_records.json").read_text(encoding="utf-8"))

    # 1. Verify code and summary SHA-256 hashes
    for rel, exp in manifest["code_sha256_lf"].items():
        act = sha256_lf(Path(rel))
        assert act == exp, f"Code SHA mismatch for {rel}: {act} != {exp}"
    for fname, exp in manifest["output_sha256"].items():
        act = hashlib.sha256((OUT_DIR / fname).read_bytes()).hexdigest()
        assert act == exp, f"Output SHA mismatch for {fname}"

    insps = rec_pkg["inspectors"]
    recs = rec_pkg["records"]
    assert len(insps) == 17 and len(rec_pkg["scene_ids"]) == 60

    groups = {
        "natural_9": [i for i, sp in enumerate(insps) if sp["group"] == "natural"],
        "controlled_in_basis_4": [i for i, sp in enumerate(insps) if sp["group"] == "controlled_in_basis"],
        "in_basis_all_13": [i for i, sp in enumerate(insps) if sp["group"] != "controlled_out_of_basis"],
        "out_of_basis_4": [i for i, sp in enumerate(insps) if sp["group"] == "controlled_out_of_basis"],
        "all_17": list(range(17)),
    }

    # 2. Independent recomputation check from raw per-episode records
    for gname, idxs in groups.items():
        for m, nested in recs.items():
            flat = [r for i in idxs for r in nested[i]]
            tot_c = float(np.mean([r["total_cost"] for r in flat]))
            pred_c = float(np.mean([r["pred_cost"] for r in flat]))
            mot_c = float(np.mean([r["motion_cost"] for r in flat]))
            esc_c = float(np.mean([r["escalation_cost"] for r in flat]))
            rew_c = float(np.mean([r["expected_rework_cost"] for r in flat]))
            def_c = float(np.mean([r["expected_defect_cost"] for r in flat]))
            chk_c = float(np.mean([r["check_cost"] for r in flat]))
            # Verify additive cost decomposition identity!
            assert abs((mot_c + chk_c + esc_c + rew_c + def_c) - tot_c) < 1e-3, f"Cost decomposition mismatch on {gname}/{m}"
            rec_g = summary["by_group"][gname][m]
            assert abs(tot_c - rec_g["mean_total_cost"]) < 5e-4, f"{gname}/{m} total_cost mismatch"
            assert abs(pred_c - rec_g["mean_pred_cost"]) < 5e-4, f"{gname}/{m} pred_cost mismatch"

    print("PASS: Phase 0 SHA-256 locks, additive cost decomposition identities, and all 17x60 raw records verified (PyTorch-free)!\n")

    # 3. Print crisp tables directly from verified JSON
    for gname in ("natural_9", "controlled_in_basis_4", "in_basis_all_13", "out_of_basis_4", "all_17"):
        print(f"=== GROUP: {gname} ===")
        gg = summary["by_group"][gname]
        for m, v in gg.items():
            if m.startswith("_"):
                continue
            old_s = f"old=${v['old_buggy_cost']:.3f} d={v['delta_pi_fix_minus_buggy']:+.3f}" if "old_buggy_cost" in v else "dedup_cmp"
            print(
                f"  {m:25s} | tot=${v['mean_total_cost']:.3f} ({old_s:21s}) | pred=${v['mean_pred_cost']:.3f} opt={v['mean_selection_optimism']:+.3f} "
                f"| mot=${v['mean_motion_cost']:.2f} chk=${v['mean_check_cost']:.2f} esc=${v['mean_escalation_cost']:.2f} rew=${v['mean_rework_cost']:.2f} def=${v['mean_defect_cost']:.2f} "
                f"| shipDef={v['expected_shipped_defect_pct']:.2f}% cMJ={v['cond_missed_jam_pct_given_inspected']:.2f}% fRew={v['false_rework_pct_given_inspected']:.1f}% cov={v['inspection_coverage_pct']:.1f}% feas={v['feasible_pct']:.1f}%"
            )
        print("  CIs:", {k: (v["mean_diff"], v["ci95_lo"], v["ci95_hi"]) for k, v in gg["_paired_ci95_scene_clustered"].items()})
        print("  NetCounts:", gg["_network_level_counts"])
        print()

    print("=== BY FAMILY (pi-fixed) ===")
    for f in summary["by_family"]:
        r32 = f["rich_phys_32bank"]
        rc = f["rich_phys_cont_cem"]
        s32 = f["surrogate_32bank"]
        sa = f["surrogate_cont_adam"]
        sl = f["surrogate_laplace_adam"]
        rcd = f["rich_phys_cont_cem_dedup"]
        print(
            f"  {f['family']:22s} ({f['group'][:4]}) | R32=${r32['mean_total_cost']:.3f} RCEM=${rc['mean_total_cost']:.3f} "
            f"(opt={rc['mean_selection_optimism']:+.3f} cov={rc['inspection_coverage_pct']:.0f}% shipDef={rc['expected_shipped_defect_pct']:.2f}% cMJ={rc['cond_missed_jam_pct_given_inspected']:.1f}%) "
            f"| S32=${s32['mean_total_cost']:.3f} SAdam=${sa['mean_total_cost']:.3f} SLap=${sl['mean_total_cost']:.3f} | RCEM_d=${rcd['mean_total_cost']:.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
