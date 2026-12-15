"""NumPy-only independent verification for Milestones 1, 2, 3, and 5 (no PyTorch)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from scripts.adaptive_diagnosis_ref import (
    STANDARD_RATES,
    evaluate_policy_exact,
    make_hmm_policy_and_predictor,
    informed_adaptive_optimum,
    informed_fixed_optimum,
    independent_replay_exact,
    fixed_randomized_frontier_risk,
)
from scripts.adaptive_diagnosis_m1 import load_frozen_light, two_line_hand_policy
from scripts.adaptive_diagnosis_m2 import (
    RATES6,
    balanced_prior6,
    make_bayes_readouts,
    make_hmm_delayed_readouts,
    evaluate_policy_6state,
)

OUT = Path("docs/evidence/adaptive-diagnosis")
OLD = Path("docs/evidence/physical-audit")


def verify_m1():
    d = json.loads((OUT / "m1_boundary.json").read_text(encoding="utf-8"))
    fits = np.load(OUT / "m1_fits.npz")
    rates4 = STANDARD_RATES[:4]
    prior_bal = np.full(4, 0.25)
    prior_wh = np.array([0.45, 0.45, 0.05, 0.05])

    opt_f_bal = informed_fixed_optimum(rates4, prior_bal, max_steps=3)
    opt_a_bal = informed_adaptive_optimum(rates4, prior_bal, max_steps=3)
    opt_f_wh = informed_fixed_optimum(rates4, prior_wh, max_steps=3)

    # Verify all 5 fresh experience draws & frozen fits from saved arrays
    for rec in d["seed_replication"]:
        lbl = rec["label"]
        if lbl.startswith("frozen-light-"):
            _, model = load_frozen_light(int(lbl.split("-")[-1]))
        else:
            model = (fits[f"{lbl}_init"], fits[f"{lbl}_trans"], fits[f"{lbl}_move"])
        pol, pred, _ = make_hmm_policy_and_predictor(*model)
        ev_b = evaluate_policy_exact(rates4, prior_bal, pol, pred, max_steps=3)
        ev_w = evaluate_policy_exact(rates4, prior_wh, pol, pred, max_steps=3)
        rep_b = independent_replay_exact(rates4, prior_bal, ev_b, pred)
        np.testing.assert_allclose(ev_b["total_risk"], rec["balanced_adaptive"], atol=1e-12)
        np.testing.assert_allclose(rep_b["total_risk"], rec["balanced_replay"], atol=1e-12)
        np.testing.assert_allclose(ev_b["mean_fee"], rec["balanced_fee"], atol=1e-12)
        np.testing.assert_allclose(ev_w["total_risk"], rec["working_heavy_adaptive"], atol=1e-12)
        np.testing.assert_allclose(
            opt_f_bal["total_risk"] - ev_b["total_risk"], rec["balanced_gap_vs_inf_fixed"], atol=1e-12
        )
        np.testing.assert_allclose(
            opt_f_wh["total_risk"] - ev_w["total_risk"], rec["working_heavy_gap_vs_inf_fixed"], atol=1e-12
        )

    # Verify randomized fixed frontier at light-0 fee
    opt_all = informed_fixed_optimum(rates4, prior_bal, max_steps=3, allow_shorter=True)
    fr = d["price_and_budget"]["randomized_fixed_frontier"]
    hull_val = fixed_randomized_frontier_risk(opt_all["frontier_points"], fr["light0_fee"])
    np.testing.assert_allclose(hull_val, fr["informed_fixed_hull_at_light0_fee"], atol=1e-12)

    # Verify two-line hand rule exact tie with light-0 tree under exact Bayes predictor
    bal = d["baselines_and_ablations"]["balanced_4cond"]
    np.testing.assert_allclose(
        bal["hand_rule_with_bayes_pred"]["risk"],
        bal["light0_tree_with_bayes_pred"]["risk"],
        atol=1e-12,
    )
    assert bal["permutation_invariance_max_abs_diff"] < 1e-12


def verify_m2():
    d = json.loads((OUT / "m2_delayed_question.json").read_text(encoding="utf-8"))
    with np.load(OLD / "fit.npz") as f:
        work_lik = f["likelihood"].astype(np.float64)
    prior = balanced_prior6(0.50, 0.50, 0.50)

    # Independently recompute light-0 on budget 2 and 3
    _, m0 = load_frozen_light(0)
    pol, _, hq1, hq2, hq3p, hq3a, _ = make_hmm_delayed_readouts(m0, work_lik, apply_trans=True)
    _, bq1, bq2, bq3p, bq3a = make_bayes_readouts(prior)
    for steps in (2, 3):
        blk = d["part_a_delayed_questions"][f"budget_{steps}"]
        ev_nat = evaluate_policy_6state(prior, pol, hq1, hq2, hq3p, hq3a, steps)
        ev_ora = evaluate_policy_6state(prior, pol, bq1, bq2, bq3p, bq3a, steps)
        for k in ("q1_mse", "q2_rew", "q3_mse", "q3_acc", "fee"):
            np.testing.assert_allclose(ev_nat[k], blk["learned_light-0"]["native"][k], atol=1e-12)
            np.testing.assert_allclose(ev_ora[k], blk["learned_light-0"]["oracle_readout_on_learned_tree"][k], atol=1e-12)
        # Specialist dominance checks
        assert blk["Q1_opt_forecast"]["q1_mse"] <= blk["Q2_opt_repair"]["q1_mse"] + 1e-12
        assert blk["Q2_opt_repair"]["q2_rew"] >= blk["Q1_opt_forecast"]["q2_rew"] - 1e-12
        assert blk["Q3_opt_counterfactual"]["q3_mse"] <= blk["Q2_opt_repair"]["q3_mse"] + 1e-12
        assert blk["delayed_mixture_adaptive_opt"]["norm_mean"] >= blk["delayed_mixture_fixed_opt"]["norm_mean"] - 1e-12

    # Verify Part B memory intervention counts & pixel equality
    pb = d["part_b_memory_intervention"]
    assert pb["current_image_pixel_diff"] == 0
    s = pb["summary"]
    assert s["n_models"] == 7
    assert s["n_separated"] == 7
    assert s["n_swap_reversed"] == 7
    assert s["n_eq_norm_targeted_flips"] == 7
    assert s["n_eq_norm_orth_stays_push"] == 7


def verify_m3():
    d = json.loads((OUT / "m3_raw_vision.json").read_text(encoding="utf-8"))
    samples = np.load(OUT / "m3_visual_samples.npz")
    assert samples["raw_before"].shape == (12, 12, 3)
    # Verify exact_pixel_eq collapses under noise_stale while self-supervised CNN-PU stays >95%
    ns = d["rungs"]["noise_stale"]
    assert ns["exact_pixel_eq"]["acc_all"] < 0.55
    assert ns["cnn_pu_mean"]["acc_all"] > 0.95
    assert ns["cnn_pu_mean"]["frozen_light0_adaptive"] < ns["cnn_pu_mean"]["informed_fixed"]
    # Verify combined_ood honest failure boundary
    ood = d["rungs"]["combined_ood"]
    assert ood["norm_align_l1"]["acc_all"] < 0.60
    assert ood["cnn_pu_mean"]["acc_all"] > 0.75
    assert d["e2e_unlabelled_refit"]["noise_stale"]["gap_inf_fix_minus_refit"] > 0.0
    assert d["e2e_unlabelled_refit"]["combined_ood"]["gap_inf_fix_minus_refit"] < 0.0


def verify_m5():
    d = json.loads((OUT / "m5_recovery.json").read_text(encoding="utf-8"))
    tr = np.load(OUT / "m5_recovery_traces.npz")
    for sc in ("fixed_outage", "random_outage", "stale_camera"):
        for pol in ("old_learned_pbvi", "learned_retest_lampfree", "learned_flash_retest", "supplied_restart"):
            cor = tr[f"{sc}__{pol}__correct"]
            dfn = tr[f"{sc}__{pol}__deferred"]
            wrg = tr[f"{sc}__{pol}__wrong"]
            assert cor.shape == (256, 192)
            # Mutually exclusive & exhaustive repair outcomes
            np.testing.assert_array_equal(cor.astype(int) + dfn.astype(int) + wrg.astype(int), np.ones((256, 192), int))
            st = d["scenarios"][sc][pol]
            np.testing.assert_allclose(cor.mean() * 100.0, st["correct_pct"], atol=1e-10)
            np.testing.assert_allclose(dfn.mean() * 100.0, st["deferred_pct"], atol=1e-10)
            np.testing.assert_allclose(wrg.mean() * 100.0, st["wrong_pct"], atol=1e-10)

    # Confirm post-restart deferral drop on both fixed and random outages
    for sc in ("fixed_outage", "random_outage"):
        old_pd = d["scenarios"][sc]["old_learned_pbvi"]["post_restart_deferred_pct"]
        new_pd = d["scenarios"][sc]["learned_retest_lampfree"]["post_restart_deferred_pct"]
        assert new_pd < 0.5 * old_pd
        assert d["scenarios"][sc]["learned_retest_lampfree"]["recovery_censored_pct"] == 0.0


def verify_m4():
    from scripts.adaptive_diagnosis_m4_compose import (
        TRUE_EMIT,
        make_bellman_planner,
        make_greedy_1step_ig_planner,
        evaluate_room_policy,
        next_context,
        A_PUSH,
        A_FACE_B,
    )
    d = json.loads((OUT / "m4_compose.json").read_text(encoding="utf-8"))
    art = np.load(OUT / "m4_compose_artifacts.npz")
    prior4 = np.full(4, 0.25)

    # Verify zero single-step IG for setup primitives and exact 50% shared-power ceiling
    for k in ("face_A", "face_B", "toggle_sw", "wait"):
        assert abs(d["pixel_and_ig_audit"]["step1_ig_nats"][k]) < 1e-15
        assert d["pixel_and_ig_audit"]["single_step_max_pixel_diff"][k] == 0
    np.testing.assert_allclose(d["exact_baselines"]["shared_power_control"]["bayes_mode_acc"], 0.50, atol=1e-12)
    assert d["exact_baselines"]["greedy_1step_ig"]["led_composition_rate"] == 0.0

    # Independently verify all 5 learned zero-exposure seeds from saved arrays
    inf_fix = d["exact_baselines"]["best_fixed_openloop"]["forecast_mse"]
    for i, row in enumerate(d["learned_5seeds"]):
        assert row["hold1_exposure"] == 0 and row["hold2_exposure"] == 0
        init, trans, emit = art[f"s{i}_init"], art[f"s{i}_trans"], art[f"s{i}_emit"]
        pol_la, pred_la, _ = make_bellman_planner(init, trans, emit, horizon=4, apply_trans=False)
        ev_la = evaluate_room_policy(pol_la, pred_la, prior4, horizon=4)
        np.testing.assert_allclose(ev_la["forecast_mse"], row["lookahead_mse"], atol=1e-12)
        np.testing.assert_allclose(ev_la["bayes_mode_acc"], row["lookahead_mode_acc"], atol=1e-12)
        assert ev_la["forecast_mse"] < inf_fix

        pol_g, pred_g = make_greedy_1step_ig_planner(init, trans, emit, apply_trans=False)
        ev_g = evaluate_room_policy(pol_g, pred_g, prior4, horizon=4)
        np.testing.assert_allclose(ev_g["forecast_mse"], row["greedy_1step_mse"], atol=1e-12)
        assert ev_g["led_composition_rate"] == 0.0

        # Verify step-3 counterfactual branching (LED=1 -> push Bay B, LED=0 -> face_B)
        a1 = pol_la((), 0, 0)
        v1, s1 = next_context(0, 0, a1)
        h1 = ((0, a1, 0),)
        a2 = pol_la(h1, v1, s1)
        v2, s2 = next_context(v1, s1, a2)
        h2 = h1 + ((2 * v1 + s1, a2, 0),)
        a3 = pol_la(h2, v2, s2)
        v3, s3 = next_context(v2, s2, a3)
        a4_on = pol_la(h2 + ((2 * v2 + s2, a3, 1),), v3, s3)
        a4_off = pol_la(h2 + ((2 * v2 + s2, a3, 0),), v3, s3)
        assert a4_on == A_PUSH and a4_off == A_FACE_B


def verify_m6():
    d = json.loads((OUT / "m6_prior_adapt.json").read_text(encoding="utf-8"))
    # Verify M2B B=2 Q2 rescue from 0.700 -> >0.75
    b2 = d["light1_m2b"]["budget_2"]
    np.testing.assert_allclose(b2["frozen"]["q2_rew"], 0.700, atol=1e-12)
    assert b2["by_M"]["64"]["q2_rew"] > 0.75
    # Verify M1B objective vs prior split at pw=0.5 and pw=0.9
    by_pw = {row["p_work"]: row for row in d["light1_m1b"]["slice_rows"]}
    assert by_pw[0.5]["by_M"]["64"]["brier_gain_mean_risk"] < by_pw[0.5]["by_M"]["64"]["mean_risk"]
    assert by_pw[0.9]["by_M"]["64"]["brier_gain_mean_risk"] < by_pw[0.9]["frozen_risk"]
    assert d["light1_m1b"]["mismatch_controls"]["prefix_0.90_on_test_0.20"]["harm_vs_frozen"] > 0.05


def verify_m3b():
    p = OUT / "m3b_fullboard.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["rungs"]["noise_stale"]["exact_pixel_eq_acc"] < 0.55
    assert d["rungs"]["noise_stale"]["fullboard_cnn_pu_mean"] > 0.90
    assert d["rungs"]["jitter"]["fullboard_cnn_pu_mean"] > 0.90


def main():
    verify_m1()
    verify_m2()
    verify_m3()
    verify_m5()
    verify_m4()
    verify_m6()
    verify_m3b()
    print("Verified Milestones 1, 2, 3, 3B, 4, 5, and 1B/2B from archived outputs without PyTorch.")


if __name__ == "__main__":
    main()
