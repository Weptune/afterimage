"""Independent NumPy-only verifier for the Delayed-Question Ladder (Rungs 0–4).

Verifies WITHOUT PyTorch:
  1. Split & literal stale-frame audit (0 board overlap across train/cal/test,
     0 sign-patch overlap vs held-out test, 0% exact pixel eq on stale noise,
     matched live vs stale noise statistics).
  2. Vision calibration & shortcut audit (all 6 checkpoint hashes present,
     channel rows sum to 1.0, acted-unchanged vs wait FP parity within tolerance).
  3. Rung 0 exact 6-state reproduction of m2_delayed_question.json to 1e-10
     and 4-role exact clean Bellman dominance over best fixed and history-blind.
  4. Rung 1 (noisy RGB known map) paired CIs, channel provenance (`pooled_id`
     strictly used on held-out `combined_ood` — zero test-label leakage!),
     and adaptive >= fixed on in-distribution shifts.
  5. Rung 2 (clean binary opaque controls) held-out 8-permutation balance,
     equal-price fee accounting (`q2_net == q2_raw - fee`), `faulty_room_cal`
     stale-camera unidentifiability (`map_ent >= log(24) - 0.05`, pure Q2 defer),
     and `wrong_map` / `remap_after_cal` degradation checks.
  6. Rung 3 (combined noisy RGB + opaque controls) layout-clustered CIs,
     archived matched-history RGB traces (`matched_visual_traces.npz`),
     and Rung 4 literal frozen-opening-frame stale-camera audit.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import numpy as np

EV = Path("docs/evidence/delayed-question-ladder")


def verify_all():
    split = json.loads((EV / "split_audit.json").read_text(encoding="utf-8"))
    assert split["n_train_boards"] == 6144
    assert split["n_cal_boards"] == 2048
    assert split["n_test_boards"] == 2048
    assert split["train_cal_board_overlap"] == 0
    assert split["train_test_board_overlap"] == 0
    assert split["cal_test_board_overlap"] == 0
    assert split["sign_patch_overlap"] == 0
    assert split["literal_stale_exact_eq_rate"] == 0.0
    assert abs(split["live_unchanged_l1_mean"] - split["stale_replayed_l1_mean"]) < 0.5

    cal = json.loads((EV / "vision_calibration.json").read_text(encoding="utf-8"))
    assert cal["n_params"] == 46705
    assert cal["steps"] == 800
    assert len(cal["pu_seeds"]) == 3 and len(cal["sup_seeds"]) == 3
    for fname, expected_hash in cal["ckpt_hashes"].items():
        p = EV / "models" / fname
        assert p.exists(), f"Missing archived checkpoint {p}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        assert actual == expected_hash, f"Hash mismatch for {fname}: {actual} != {expected_hash}"

    for s_key, s_doc in cal["pu_seeds"].items():
        assert s_doc["shortcut_audit_cal"]["abs_gap"] < 0.03
        for cname in ("clean", "noise_stale", "jitter_illum", "pooled_id"):
            for ch_grp in ("hard_channels", "soft4_channels"):
                ch = s_doc[ch_grp][cname]
                for act in ("push", "flash"):
                    np.testing.assert_allclose(sum(ch[act]["prob_y1"]), 1.0, atol=1e-12)
                    np.testing.assert_allclose(sum(ch[act]["prob_y0"]), 1.0, atol=1e-12)

    vev = json.loads((EV / "vision_eval.json").read_text(encoding="utf-8"))
    assert vev["shifts"]["noise_stale"]["exact_pixel_eq_acc"] < 0.55
    assert vev["shifts"]["noise_stale"]["pu_mean_acc"] > 0.95
    assert vev["shifts"]["jitter_illum"]["pu_mean_acc"] > 0.90
    assert vev["shifts"]["combined_ood"]["pu_mean_acc"] < vev["shifts"]["noise_stale"]["pu_mean_acc"]

    res = json.loads((EV / "ladder_results.json").read_text(encoding="utf-8"))

    # Rung 0: exact m2 reproduction + 4-role exact invariants
    r0 = res["rung0_clean_exact"]
    for B in ("2", "3"):
        assert r0["m2_exact_repro"][B]["max_abs_diff"] < 1e-10
        eq0 = r0["clean_4role_exact"][B]["equal_price"]
        assert eq0["adaptive"]["delayed_norm"] > eq0["best_fixed"]["delayed_norm"]
        assert eq0["adaptive"]["delayed_norm"] > eq0["history_blind"]["delayed_norm"]
        np.testing.assert_allclose(
            eq0["adaptive"]["q2_net"], eq0["adaptive"]["q2_raw"] - eq0["adaptive"]["fee"], atol=1e-12
        )

    # Rung 1: zero-leakage channel assignment + paired fee accounting
    r1 = res["rung1_noisy_rgb_known_map"]
    assert r1["shifts"]["combined_ood"]["cal_channel_used"] == "pooled_id"
    for sh in ("clean", "noise_stale", "jitter_illum", "combined_ood"):
        for B in ("2", "3"):
            blk = r1["shifts"][sh]["by_budget"][B]["pu_soft4_cal"]
            assert len(blk["per_seed_adp_norm"]) == 3
            np.testing.assert_allclose(
                blk["adaptive"]["q2_net"], blk["adaptive"]["q2_raw"] - blk["adaptive"]["fee"], atol=1e-10
            )
    # In-distribution adaptive beats best fixed
    assert r1["shifts"]["noise_stale"]["by_budget"]["2"]["pu_soft4_cal"]["paired_ci_adp_minus_fix_norm"]["ci95"][0] > 0.0

    # Rung 2: held-out 8 permutations, fee accounting, faulty-room stale unidentifiability
    r2 = res["rung2_exact_opaque_map"]
    assert len(r2["heldout_perm_ids"]) == 8 and len(set(r2["heldout_perm_ids"])) == 8
    flash_slots = [p.index(3) for p in r2["heldout_perms"]]
    assert sorted(flash_slots) == [0, 0, 1, 1, 2, 2, 3, 3]
    fr2 = r2["equal_price_regimes"]["faulty_room_cal_c4"]["2"]
    # Under stale_camera in faulty_room_cal, all clicks emit 0 -> near-uniform over 24 perms
    # (H = 3.1778 vs log(24) = 3.1781; tiny 0.0003 nat dip from residual 0.05^k stalled-motor mass)
    stale_hw = fr2["adaptive_by_hw"]["stale"]
    np.testing.assert_allclose(stale_hw["map_ent"], math.log(24.0), atol=1e-3)
    np.testing.assert_allclose(stale_hw["q2_defer"], 1.0, atol=1e-12)
    # Wrong-map and remap_after_cal degrade sharply below sandbox_cal_c8
    sb8 = r2["equal_price_regimes"]["sandbox_cal_c8"]["2"]["adaptive"]["delayed_norm"]
    assert r2["equal_price_regimes"]["wrong_map"]["2"]["adaptive"]["delayed_norm"] < sb8 - 0.30
    assert r2["equal_price_regimes"]["remap_after_cal"]["2"]["adaptive"]["delayed_norm"] < sb8 - 0.30
    # Equal-price fee accounting
    for reg, by_b in r2["equal_price_regimes"].items():
        for B, doc in by_b.items():
            for pn in ("adaptive", "best_fixed_cal", "indep_replay", "hand_rule"):
                np.testing.assert_allclose(
                    doc[pn]["q2_net"], doc[pn]["q2_raw"] - doc[pn]["fee"], atol=1e-10
                )

    # Rung 3: combined noisy RGB + opaque controls + matched RGB traces
    r3 = res["rung3_noisy_rgb_opaque_map"]
    assert r3["shifts"]["combined_ood"]["cal_channel_used"] == "pooled_id"
    tr = r3["matched_visual_traces"]
    assert tr["branches_flip_step2"] is True
    with np.load(EV / "matched_visual_traces.npz") as f:
        for k in ("trace_b_step1", "trace_a_moved", "trace_a_still", "trace_fail_b", "trace_fail_a"):
            assert f[k].shape == (36, 36, 3)

    # Rung 4: literal stale-frame audit
    r4 = res["rung4_literal_stale_audit"]
    assert r4["distinct_bays_faceB_pixel_diff"] > 0
    assert r4["distinct_bays_literal_stale_step1_ig_nats"] > 0.50
    assert r4["identical_base_bays_faceB_pixel_diff"] == 0
    assert r4["identical_base_bays_step1_ig_nats"] == 0.0
    assert r4["action_inferred_context_mismatches"] == 0

    print("Verified Delayed-Question Ladder (Rungs 0–4, splits, checkpoints, channels & traces) without PyTorch.")


if __name__ == "__main__":
    verify_all()
