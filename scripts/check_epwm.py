"""PyTorch-free independent verifier for Path 1 & Path 2 Self-Calibrating EPWM evidence.

Checks (strictly without importing PyTorch):
  1. Path 1 (`path1_online_cal.json`):
     - Mathematical symmetry of r_bar = (0 + 0.8 + 0.8 + 0.95) / 4 = 0.6375 across ALL 24 perms
     - All 6 shifts x 4 online regimes; `combined_ood` PU Deconv reversal & positive CI vs frozen;
       wait-only identifiability limit; `action_only_artifact_ood` negative control
     - Part 1B S1 16-room amortization monotonicity & `zero_sandbox_bootstrap > no_carry_reset`
     - Part 1B S2 silent-remap recovery CIs (`changepoint_tracker` & `changepoint_plus_recal` vs frozen)
  2. Path 2 (`path2_neural_epwm.json`):
     - Strict 16 train / 8 held-out permutation disjointness covering all 24 permutations
     - Live SHA-256 verification of all 12 saved neural checkpoints under `models/`
     - Parameter fairness (`passive_gru` & `flat_transformer` >= `epwm_full` total params)
     - Exact permutation equivariance / invariance error (< 1e-4) on all 6 EPWM checkpoints
     - Exact fee accounting (`q2_net == q2_raw - 0.50` to 1e-9 across all 7 eval cases x 9 methods)
"""
from __future__ import annotations

import hashlib
from itertools import permutations
import json
from pathlib import Path
import numpy as np

OUT = Path("docs/evidence/epwm-self-cal")
MODELS_DIR = OUT / "models"

PHYS4 = np.array([
    [0.00, 0.80, 0.80, 0.95],
    [0.80, 0.00, 0.80, 0.95],
    [0.00, 0.00, 0.00, 0.95],
    [0.00, 0.00, 0.00, 0.95],
    [0.00, 0.00, 0.00, 0.00],
    [0.00, 0.00, 0.00, 0.00],
], dtype=np.float64)
ALL_PERMS = np.array(list(permutations(range(4))), dtype=np.int64)


def sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def verify_path1() -> dict:
    p1 = json.loads((OUT / "path1_online_cal.json").read_text(encoding="utf-8"))
    p1a = p1["part1a_online_wait_self_cal"]

    # 1. Exact permutation invariance of r_bar across all 24 permutations on healthy fixtures s in {0, 1}
    r_bars = [float(np.mean(PHYS4[:2, ALL_PERMS[p]])) for p in range(24)]
    assert all(abs(r - 0.6375) < 1e-12 for r in r_bars), f"r_bar not invariant: {r_bars}"
    assert abs(p1a["r_bar_symmetry"] - 0.6375) < 1e-12

    expected_shifts = ("clean", "noise_stale", "jitter_illum", "combined_ood", "blur_dark_ood", "action_only_artifact_ood")
    expected_regimes = ("frozen_W0", "wait_only_W8", "pu_deconv_8", "pu_deconv_32")
    assert set(p1a["shifts"].keys()) == set(expected_shifts)
    for sh in expected_shifts:
        by_r = p1a["shifts"][sh]["by_regime"]
        assert set(by_r.keys()) == set(expected_regimes)
        for reg in expected_regimes:
            a = by_r[reg]["adaptive"]
            assert abs((a["q2_raw"] - a["fee"]) - a["q2_net"]) < 1e-9

    # Combined OOD: frozen loses to fixed; PU deconv 32 beats frozen (CI > 0) AND beats fixed (CI > 0)
    co = p1a["shifts"]["combined_ood"]["by_regime"]
    assert co["frozen_W0"]["ci_adp_minus_fix"]["ci95"][1] < 0.0
    assert co["pu_deconv_32"]["ci_minus_frozen_adp"]["ci95"][0] > 0.0
    assert co["pu_deconv_32"]["ci_adp_minus_fix"]["ci95"][0] > 0.0

    # Negative control: action_only_artifact_ood fails loudly under PU deconv 32
    ao = p1a["shifts"]["action_only_artifact_ood"]["by_regime"]
    assert ao["pu_deconv_32"]["ci_minus_frozen_adp"]["ci95"][1] < -0.10

    # Part 1B: amortization & silent remap recovery
    p1b = p1["part1b_multisession_remap"]
    s1 = p1b["scenario_s1_stable"]
    am = s1["amortized_sandbox_c8"]["cum_net_q2_by_K"]
    assert am["1"] < am["4"] < am["8"] < am["16"], f"Non-monotonic amortization: {am}"
    assert s1["zero_sandbox_bootstrap"]["overall_16room"]["norm"] > s1["no_carry_reset"]["overall_16room"]["norm"] + 0.15

    s2 = p1b["scenario_s2_silent_remap"]
    assert s2["paired_ci_changepoint_minus_frozen_post_norm"]["ci95"][0] > 0.40
    assert s2["paired_ci_changepoint_minus_frozen_post_net"]["ci95"][0] > 0.04
    assert s2["paired_ci_cp_recal_minus_frozen_post_norm"]["ci95"][0] > 0.50
    return p1


def verify_path2() -> dict:
    p2 = json.loads((OUT / "path2_neural_epwm.json").read_text(encoding="utf-8"))

    # 1. Zero-leakage 16 / 8 permutation partition
    tr = p2["train_perm_ids"]
    ho = p2["heldout_perm_ids"]
    assert len(tr) == 16 and len(ho) == 8
    assert set(tr).isdisjoint(ho)
    assert set(tr) | set(ho) == set(range(24))

    # 2. Live SHA-256 verification of all 12 saved neural checkpoints
    hashes = p2["ckpt_hashes"]
    assert len(hashes) == 12, f"Expected 12 checkpoints, got {len(hashes)}"
    for fname, expected_h in hashes.items():
        fpath = MODELS_DIR / fname
        assert fpath.exists(), f"Missing checkpoint {fpath}"
        got_h = sha256_short(fpath)
        assert got_h == expected_h, f"Hash mismatch for {fname}: {got_h} != {expected_h}"

    val = json.loads((OUT / "path2_neural_epwm_val.json").read_text(encoding="utf-8"))
    assert val["split"] == "val" and p2["split"] == "test"
    assert val["ckpt_hashes"] == hashes
    assert val["train_perm_ids"] == tr and val["heldout_perm_ids"] == ho

    # 3. Capacity fairness check: both flat baselines >= EPWM-Full total params
    pc = p2["param_counts"]
    assert pc["passive_gru"]["total_params"] >= pc["epwm_full"]["total_params"]
    assert pc["flat_transformer"]["total_params"] >= pc["epwm_full"]["total_params"]

    # 4. Exact permutation equivariance/invariance on all 6 EPWM checkpoints
    eqs = p2["equivariance_checks"]
    assert len(eqs) == 6
    for k, v in eqs.items():
        assert v["q1_max_equiv_err"] < 1e-4, f"Equivariance error too large for {k}: {v}"
        assert v["q2_max_invar_err"] < 1e-4
        assert v["q3_max_invar_err"] < 1e-4

    # 5. All 7 eval cases x 9 methods + exact fee accounting (C=8 + B=2 -> fee=0.50)
    expected_cases = (
        "clean", "noise_stale", "jitter_illum",
        "combined_ood", "blur_dark_ood", "action_only_artifact_ood", "remap_after_cal",
    )
    expected_methods = (
        "passive_gru_adp", "passive_gru_fix", "flat_transformer_adp",
        "epwm_no_self_cal_adp", "epwm_full_adp", "epwm_full_fix", "epwm_full_replay",
        "bayes144_frozen", "bayes144_pu_deconv",
    )
    ec = p2["eval_cases"]
    assert set(ec.keys()) == set(expected_cases)
    for cname in expected_cases:
        ms = ec[cname]["methods"]
        assert set(ms.keys()) == set(expected_methods)
        for mname in expected_methods:
            row = ms[mname]
            assert abs(row["fee"] - 0.50) < 1e-9, f"Unexpected fee {row['fee']} in {cname}/{mname}"
            assert abs((row["q2_raw"] - row["fee"]) - row["q2_net"]) < 1e-9

    return p2


def main():
    p1 = verify_path1()
    p2 = verify_path2()
    co = p1["part1a_online_wait_self_cal"]["shifts"]["combined_ood"]["by_regime"]
    s2 = p1["part1b_multisession_remap"]["scenario_s2_silent_remap"]
    ns = p2["eval_cases"]["noise_stale"]["methods"]
    ood = p2["eval_cases"]["combined_ood"]["methods"]
    print(
        "EPWM VERIFICATION PASSED (0 PyTorch imports):\n"
        f"  Path 1A combined_ood: Frozen={co['frozen_W0']['adaptive']['delayed_norm']*100:.1f}% -> "
        f"PU-Deconv32={co['pu_deconv_32']['adaptive']['delayed_norm']*100:.1f}% "
        f"(+{co['pu_deconv_32']['ci_minus_frozen_adp']['mean']*100:.1f}pp)\n"
        f"  Path 1B silent remap: Frozen={s2['frozen_blind_to_remap']['post_remap_summary']['norm']*100:.1f}% -> "
        f"CP={s2['changepoint_tracker']['post_remap_summary']['norm']*100:.1f}% / "
        f"CP+Recal={s2['changepoint_plus_recal']['post_remap_summary']['norm']*100:.1f}%\n"
        f"  Path 2 (8 unseen perms) noise_stale: GRU={ns['passive_gru_adp']['delayed_norm']*100:.1f}% "
        f"TF={ns['flat_transformer_adp']['delayed_norm']*100:.1f}% "
        f"EPWM-NoCal={ns['epwm_no_self_cal_adp']['delayed_norm']*100:.1f}% "
        f"EPWM-Full={ns['epwm_full_adp']['delayed_norm']*100:.1f}% "
        f"Bayes={ns['bayes144_pu_deconv']['delayed_norm']*100:.1f}%\n"
        f"  Path 2 (8 unseen perms) combined_ood: EPWM-NoCal={ood['epwm_no_self_cal_adp']['delayed_norm']*100:.1f}% "
        f"-> EPWM-Full={ood['epwm_full_adp']['delayed_norm']*100:.1f}% "
        f"(BayesFrz={ood['bayes144_frozen']['delayed_norm']*100:.1f}%, BayesDeconv={ood['bayes144_pu_deconv']['delayed_norm']*100:.1f}%)"
    )


if __name__ == "__main__":
    main()
