"""Full Track B development benchmark runner (64-candidate primary + 256-candidate scale check).

Enforces:
  - Frozen manifest & SHA-256 split hashes BEFORE evaluation
  - Strict 4-phase anti-leakage protocol via HiddenWorldEvaluator
  - Separate reporting of previously-forecast vs genuinely-new commands
  - Separate reporting of first-choice, top-8 recall (identical verification budget), and interactive retries
  - Separate matched-check-count and matched-wall-time comparisons
  - Separate controls: goal-only rescore, declared mass edit (known info), unchanged physics,
    regime/contact-order change, and right/absent/duplicated/matched-wrong-world evidence swaps
  - Three separate ceilings: Pool feasibility, Observable-evidence headroom, Refresh-decision headroom
  - Paired world-cluster 95% bootstrap CIs and p50/p95 actual hardware timings
  - Untrained DenseLateConditionedMLPInterface RTX 3050 compute profile ONLY (training PAUSED!)
"""
from __future__ import annotations

import copy
import json
import platform
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .controls import (
    evaluate_refresh_ceiling,
    paired_bootstrap_ci,
    run_declared_mass_edit_control,
    run_evidence_swap_controls,
)
from .evaluator import HiddenWorldEvaluator, score_trajectory_on_goal, trajectory_errors
from .manifest import build_frozen_manifest
from .rapier_client import RapierTabletopBridge
from .real_audit import run_real_audit
from .rivals import (
    DenseLateConditionedMLPInterface,
    FiniteDifferenceRevisionBank,
    _sim_batch,
    apply_local_residual_correction,
    fit_extended,
    rank_candidates_for_goal,
)


def _p50_p95(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "p50": round(float(np.median(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "mean": round(float(np.mean(arr)), 2),
    }


def _evaluate_method_on_set(
    domain: str,
    method_name: str,
    pred_rows: list[dict[str, Any]],
    actions: list[list[float]],
    action_ids: list[str],
    goal: dict[str, Any],
    ev: HiddenWorldEvaluator,
    true_by_id: dict[str, dict[str, Any]],
    *,
    uncertainties: list[float] | None = None,
    verify_budget: int = 8,
) -> dict[str, Any]:
    """Score first-choice, top-8 recall (matched verification budget), trajectory errors, and calibration."""
    rk = rank_candidates_for_goal(domain, pred_rows, action_ids, goal, uncertainties=uncertainties)
    sel_id = rk["first_choice_id"]
    sel_idx = rk["first_choice_idx"]
    sel_act = actions[sel_idx]

    # Dual-rate native verification of first choice
    t_ver0 = time.perf_counter()
    g1 = ev.grade_candidate(sel_id, sel_act, goal, verify_dual_rate=True)
    # Top-8 recall under identical verification budget (never shared across methods!)
    top8_pass_nom = False
    top8_pass_ver = False
    top8_best_dist = g1["score"]["endpoint_dist_m"]
    for cid, cidx in zip(rk["top8_ids"][:verify_budget], rk["top8_indices"][:verify_budget]):
        if cid == sel_id:
            gc = g1
        else:
            gc = ev.grade_candidate(cid, actions[cidx], goal, verify_dual_rate=True)
        if gc["score"]["endpoint_dist_m"] < top8_best_dist:
            top8_best_dist = gc["score"]["endpoint_dist_m"]
        if gc["pass_nom"]:
            top8_pass_nom = True
        if gc["pass_verified"]:
            top8_pass_ver = True
            break
    verify8_ms = (time.perf_counter() - t_ver0) * 1000.0

    err_sel = trajectory_errors(pred_rows[sel_idx], true_by_id[sel_id])
    # Pool-wide mean endpoint & path error + contact order agreement
    all_end_errs = []
    all_path_rmses = []
    all_contact_ok = []
    for i, aid in enumerate(action_ids):
        te = trajectory_errors(pred_rows[i], true_by_id[aid])
        all_end_errs.append(te["endpoint_err_m"])
        all_path_rmses.append(te["path_rmse_m"])
        all_contact_ok.append(1.0 if te["contact_order_match"] else 0.0)

    # Calibration check: does predicted pass agree with true pass?
    pred_pass = bool(rk["first_choice_pred_pass"])
    true_pass = bool(g1["pass_nom"])
    brier = float((int(pred_pass) - int(true_pass)) ** 2)

    return {
        "method": method_name,
        "first_choice_id": sel_id,
        "first_choice_pass_nom": bool(g1["pass_nom"]),
        "first_choice_pass_verified": bool(g1["pass_verified"]),
        "rate_agreed": bool(g1["rate_agreed"]),
        "first_choice_violation": bool(g1["score"]["violation"]),
        "first_choice_dist_m": g1["score"]["endpoint_dist_m"],
        "first_choice_pred_pass": pred_pass,
        "abstained": bool(rk["abstained"]),
        "first_choice_uncertainty_m": rk["first_choice_uncertainty_m"],
        "brier_pass": round(brier, 4),
        "top8_recall_nom": bool(top8_pass_nom),
        "top8_recall_verified": bool(top8_pass_ver),
        "top8_best_dist_m": round(float(top8_best_dist), 4),
        "verify8_ms": round(verify8_ms, 2),
        "sel_path_rmse_m": err_sel["path_rmse_m"],
        "sel_end_err_m": err_sel["endpoint_err_m"],
        "sel_contact_order_match": bool(err_sel["contact_order_match"]),
        "pool_mean_path_rmse_m": round(float(np.mean(all_path_rmses)), 4),
        "pool_mean_end_err_m": round(float(np.mean(all_end_errs)), 4),
        "pool_contact_order_rate": round(float(np.mean(all_contact_ok)), 4),
        "ranked_ids_top3": rk["top8_ids"][:3],
    }


def _run_interactive_retries(
    domain: str,
    ev: HiddenWorldEvaluator,
    base_world: dict[str, Any],
    base_obs: list[dict[str, Any]],
    base_obs_rows: list[dict[str, Any]],
    base_pool_rows: list[dict[str, Any]],
    actions: list[list[float]],
    action_ids: list[str],
    goal_new: dict[str, Any],
    use_local_correction: bool,
    max_tries: int = 3,
    rapier: RapierTabletopBridge | None = None,
) -> dict[str, Any]:
    """Run up to max_tries live interactive retries strictly isolated per method."""
    tried: set[str] = set()
    obs = copy.deepcopy(base_obs)
    obs_rows = copy.deepcopy(base_obs_rows)
    pool_rows = copy.deepcopy(base_pool_rows)
    solved_at = None
    best_dist = 99.0

    for t_idx in range(1, max_tries + 1):
        if use_local_correction:
            cur_rows, _ = apply_local_residual_correction(domain, pool_rows, actions, obs, obs_rows)
        else:
            cur_rows = pool_rows

        rk = rank_candidates_for_goal(domain, cur_rows, action_ids, goal_new)
        chosen = None
        for s in rk["ranked"]:
            if s["action_id"] not in tried:
                chosen = s
                break
        if chosen is None:
            break
        aid = chosen["action_id"]
        tried.add(aid)
        act = actions[chosen["idx"]]
        res = ev.execute_interactive_try(act, try_idx=t_idx)
        d = res["outcome"]["endpoint_dist_m"]
        if d < best_dist:
            best_dist = d
        if res["outcome"]["pass"]:
            solved_at = t_idx
            break
        # Incorporate observed failure for next retry strictly within this method's own state!
        obs.append(res["observation"])
        sim_row, _ = _sim_batch(domain, base_world, [act], rapier)
        obs_rows.append(sim_row[0])

    return {
        "solved_within_3": solved_at is not None,
        "solved_at_try": solved_at,
        "tries_used": len(tried),
        "best_dist_m": round(float(best_dist), 4),
    }


def evaluate_world(
    world_spec: dict[str, Any],
    wrong_world_obs: list[dict[str, Any]],
    *,
    pool_size: int = 64,
    rapier: RapierTabletopBridge | None = None,
    run_controls: bool = True,
) -> dict[str, Any]:
    domain = world_spec["domain"]
    ev = HiddenWorldEvaluator(world_spec, pool_size=pool_size, rapier=rapier)
    pub = ev.get_public_bundle()
    nom = pub["nominal_world"]
    actions = pub["action_pool"]
    aids = pub["action_ids"]
    demos = pub["demos"]

    # ---- Phase 1 & 2: Pre-evidence cache build (MUST commit before revealing attempt!) ----
    t_nom0 = time.perf_counter()
    nom_rows, nom_ms = _sim_batch(domain, nom, actions, rapier)
    nom_total_ms = (time.perf_counter() - t_nom0) * 1000.0

    # Build FD sensitivity bank pre-evidence (charging every probe & cache byte!)
    anchor_params = (
        {"friction_scale": 1.0, "bounce_scale": 1.0, "drag_add": 0.0, "ax": 0.0, "az": 0.0}
        if domain == "tabletop"
        else {"delay_s": 0.0, "ts0": 1.0, "ts1": 1.0, "ts2": 1.0, "kp_scale": 1.0}
    )
    bank = FiniteDifferenceRevisionBank(domain, nom, anchor_params, actions, aids, rapier=rapier)

    ev.commit_pre_evidence_forecasts(
        "track_b_benchmark",
        {aid: {"end_pos": r["end_pos"], "contact_order": r["contact_order"]} for aid, r in zip(aids, nom_rows)},
    )

    # ---- Phase 3: Reveal ONE shared measured attempt (selected without consulting hidden outcomes) ----
    shared_attempt = ev.reveal_shared_attempt()
    attempt_init_score = score_trajectory_on_goal(domain, shared_attempt, pub["initial_goal"])
    all_obs = demos + [shared_attempt]

    # ---- Phase 4: Update world belief BEFORE revealing new goal ----
    fit4 = fit_extended(domain, nom, all_obs, rapier=rapier)
    fitted_world = fit4["world"]

    # Full fresh recomputation on fitted world (64 or 256 actions)
    t_fresh0 = time.perf_counter()
    fresh_rows, fresh_sim_ms = _sim_batch(domain, fitted_world, actions, rapier)
    fresh_total_ms = fit4["elapsed_ms"] + (time.perf_counter() - t_fresh0) * 1000.0

    # Retry-style refit + local residual correction
    t_loc0 = time.perf_counter()
    loc_rows, loc_uncs = apply_local_residual_correction(domain, fresh_rows, actions, all_obs, fit4["per_obs_rows"])
    loc_corr_ms = (time.perf_counter() - t_loc0) * 1000.0
    loc_total_ms = fresh_total_ms + loc_corr_ms

    # FD response + contact-aware refresh guard
    rev = bank.revise(fitted_world, fit4["params"], obs_residual_m=fit4["fit_rmse_m"])
    guard_total_ms = fit4["elapsed_ms"] + rev["total_revision_ms"]

    # ---- Phase 5: Reveal new world-frame goal AND genuinely new commands ----
    rev_pkg = ev.reveal_new_goal_and_commands()
    goal_new = rev_pkg["new_goal"]
    new_cmds = rev_pkg["new_commands"]
    new_ids = rev_pkg["new_command_ids"]

    # Ceiling #1: Pool feasibility oracle (for previously-forecast pool AND genuinely-new commands separately!)
    oracle_pool = ev.compute_pool_oracle(goal_new, include_new_commands=False)
    oracle_both = ev.compute_pool_oracle(goal_new, include_new_commands=True)
    new_true_by_id = {nid: oracle_both["all_true_by_id"][nid] for nid in new_ids}
    new_solvable = any(oracle_both["all_pass_by_id"][nid] for nid in new_ids)

    # Privileged true physics forecasts (Ceiling #2 upper bound ONLY!)
    priv_world = ev.get_privileged_true_world()
    priv_rows, _ = _sim_batch(domain, priv_world, actions, rapier)
    priv_new_rows, _ = _sim_batch(domain, priv_world, new_cmds, rapier)

    # Forecast genuinely-new commands for each rival
    nom_new_rows, _ = _sim_batch(domain, nom, new_cmds, rapier)
    fresh_new_rows, _ = _sim_batch(domain, fitted_world, new_cmds, rapier)
    loc_new_rows, loc_new_uncs = apply_local_residual_correction(domain, fresh_new_rows, new_cmds, all_obs, fit4["per_obs_rows"])

    # Score all methods on PREVIOUSLY-FORECAST pool
    method_inputs = [
        ("no_update", nom_rows, None, 0, 0.0),
        ("goal_only_rescore", nom_rows, None, 0, 0.1),
        ("fresh_refit_extended", fresh_rows, None, fit4["sims_used"] + pool_size, fresh_total_ms),
        ("retry_refit_plus_local", loc_rows, loc_uncs, fit4["sims_used"] + pool_size, loc_total_ms),
        ("fd_response_contact_guard", rev["guarded_rows"], None, fit4["sims_used"] + rev["revision_sims"], guard_total_ms),
        ("full_fresh_recompute", fresh_rows, None, fit4["sims_used"] + pool_size, fresh_total_ms),
        ("privileged_true_physics", priv_rows, None, pool_size, fresh_sim_ms),
    ]
    pool_results = {}
    for mname, mrows, muncs, msims, mms in method_inputs:
        res = _evaluate_method_on_set(
            domain, mname, mrows, actions, aids, goal_new, ev, oracle_pool["all_true_by_id"], uncertainties=muncs
        )
        res["update_sims"] = int(msims)
        res["build_sims"] = int(bank.build_sims if mname == "fd_response_contact_guard" else pool_size)
        res["update_ms"] = round(float(mms), 2)
        res["build_ms"] = round(float(bank.build_ms if mname == "fd_response_contact_guard" else nom_total_ms), 2)
        pool_results[mname] = res

    # Score deployable methods on GENUINELY-NEW commands separately!
    new_cmd_results = {}
    for mname, mrows, muncs in [
        ("no_update", nom_new_rows, None),
        ("fresh_refit_extended", fresh_new_rows, None),
        ("retry_refit_plus_local", loc_new_rows, loc_new_uncs),
        ("privileged_true_physics", priv_new_rows, None),
    ]:
        new_cmd_results[mname] = _evaluate_method_on_set(
            domain, mname, mrows, new_cmds, new_ids, goal_new, ev, new_true_by_id, uncertainties=muncs
        )

    # Interactive retries (up to 3 tries, strictly isolated per rival!)
    retries = {}
    if run_controls:
        retries["no_update"] = _run_interactive_retries(
            domain, ev, nom, [], [], nom_rows, actions, aids, goal_new, use_local_correction=False, rapier=rapier
        )
        retries["fresh_refit_extended"] = _run_interactive_retries(
            domain, ev, fitted_world, all_obs, fit4["per_obs_rows"], fresh_rows, actions, aids, goal_new, use_local_correction=False, rapier=rapier
        )
        retries["retry_refit_plus_local"] = _run_interactive_retries(
            domain, ev, fitted_world, all_obs, fit4["per_obs_rows"], fresh_rows, actions, aids, goal_new, use_local_correction=True, rapier=rapier
        )

    # Ceiling #3: Refresh-decision headroom
    refresh_ceiling = evaluate_refresh_ceiling(
        domain, bank, rev, fresh_rows, oracle_pool["all_true_by_id"], aids, goal_new, fresh_sim_ms
    )

    # Ceiling #2: Evidence-swap controls
    evidence_swaps = None
    if run_controls:
        evidence_swaps = run_evidence_swap_controls(
            world_spec, wrong_world_obs, ev, pub, shared_attempt, goal_new, oracle_pool["all_true_by_id"], rapier=rapier
        )

    return {
        "world_id": world_spec["world_id"],
        "seed": world_spec["seed"],
        "domain": domain,
        "geometry_family": world_spec["geometry_family"],
        "mechanism_family": world_spec["mechanism_family"],
        "split_group": world_spec["split_group"],
        "observably_distinguishable": world_spec["observably_distinguishable"],
        "can_extended_baseline_model": world_spec["can_extended_baseline_model"],
        "pool_size": pool_size,
        "shared_attempt_initial_goal_pass": bool(attempt_init_score["pass"]),
        "fit_rmse_m": fit4["fit_rmse_m"],
        "fitted_params": fit4["params"],
        "ceiling1_pool_oracle": {
            "solvable": oracle_pool["solvable"],
            "passing_count": oracle_pool["passing_count"],
            "best_action_id": oracle_pool["best_action_id"],
            "best_verified": oracle_pool["best_verified"],
            "new_commands_solvable": new_solvable,
        },
        "pool_results": pool_results,
        "new_cmd_results": new_cmd_results,
        "interactive_retries": retries,
        "ceiling3_refresh": refresh_ceiling,
        "ceiling2_evidence_swaps": evidence_swaps,
    }


def _aggregate_suite(world_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all Track B metrics, paired world-cluster 95% CIs, 3 ceilings, and timing percentiles."""
    methods = [
        "no_update",
        "goal_only_rescore",
        "fresh_refit_extended",
        "retry_refit_plus_local",
        "fd_response_contact_guard",
        "full_fresh_recompute",
        "privileged_true_physics",
    ]
    n_all = len(world_records)
    feas = [w for w in world_records if w["ceiling1_pool_oracle"]["solvable"]]
    unfam = [
        w for w in world_records
        if w["observably_distinguishable"] and not w["can_extended_baseline_model"]
    ]
    unfam_feas = [w for w in unfam if w["ceiling1_pool_oracle"]["solvable"]]
    ext_cov = [
        w for w in world_records
        if w["observably_distinguishable"] and w["can_extended_baseline_model"]
    ]
    ordinary = [w for w in world_records if w["mechanism_family"] == "ordinary"]
    ambig = [w for w in world_records if not w["observably_distinguishable"] and w["mechanism_family"] != "ordinary"]
    regime_shift = [w for w in world_records if w["mechanism_family"] in ("shifted_or_hidden_obstacle", "velocity_threshold_bounce")]

    def _summarize_subset(sub: list[dict[str, Any]], cmd_key: str = "pool_results") -> dict[str, Any]:
        out = {}
        avail_methods = [m for m in methods if sub and m in sub[0][cmd_key]]
        for m in avail_methods:
            p1 = [int(w[cmd_key][m]["first_choice_pass_nom"]) for w in sub]
            p1v = [int(w[cmd_key][m]["first_choice_pass_verified"]) for w in sub]
            t8 = [int(w[cmd_key][m]["top8_recall_verified"]) for w in sub]
            viol = [int(w[cmd_key][m]["first_choice_violation"]) for w in sub]
            abst = [int(w[cmd_key][m]["abstained"]) for w in sub]
            brier = [float(w[cmd_key][m]["brier_pass"]) for w in sub]
            end_e = [float(w[cmd_key][m]["sel_end_err_m"]) for w in sub]
            path_e = [float(w[cmd_key][m]["sel_path_rmse_m"]) for w in sub]
            con_m = [int(w[cmd_key][m]["sel_contact_order_match"]) for w in sub]
            pool_e = [float(w[cmd_key][m]["pool_mean_end_err_m"]) for w in sub]
            upd_ms = [float(w[cmd_key][m].get("update_ms", 0.0)) for w in sub]
            out[m] = {
                "n": len(sub),
                "first_choice_rate": round(float(np.mean(p1)), 4) if sub else 0.0,
                "first_choice_count": int(sum(p1)),
                "first_choice_verified_rate": round(float(np.mean(p1v)), 4) if sub else 0.0,
                "top8_verified_rate": round(float(np.mean(t8)), 4) if sub else 0.0,
                "violation_rate": round(float(np.mean(viol)), 4) if sub else 0.0,
                "abstention_rate": round(float(np.mean(abst)), 4) if sub else 0.0,
                "brier_pass": round(float(np.mean(brier)), 4) if sub else 0.0,
                "sel_end_err_median_m": round(float(np.median(end_e)), 4) if sub else 0.0,
                "sel_path_rmse_median_m": round(float(np.median(path_e)), 4) if sub else 0.0,
                "pool_end_err_median_m": round(float(np.median(pool_e)), 4) if sub else 0.0,
                "sel_contact_order_rate": round(float(np.mean(con_m)), 4) if sub else 0.0,
                "update_ms": _p50_p95(upd_ms),
            }
        return out

    # Paired bootstrap CIs (aggregated by independent world_id!)
    def _pair(sub: list[dict[str, Any]], ma: str, mb: str) -> dict[str, Any]:
        va = [float(w["pool_results"][ma]["first_choice_pass_nom"]) for w in sub]
        vb = [float(w["pool_results"][mb]["first_choice_pass_nom"]) for w in sub]
        return paired_bootstrap_ci(va, vb)

    paired_comparisons = {
        "all_worlds": {
            "retry_local_vs_no_update": _pair(world_records, "retry_refit_plus_local", "no_update"),
            "fresh_refit_vs_no_update": _pair(world_records, "fresh_refit_extended", "no_update"),
            "retry_local_vs_fresh_refit": _pair(world_records, "retry_refit_plus_local", "fresh_refit_extended"),
            "fd_guard_vs_full_fresh": _pair(world_records, "fd_response_contact_guard", "full_fresh_recompute"),
            "privileged_vs_retry_local": _pair(world_records, "privileged_true_physics", "retry_refit_plus_local"),
        },
        "unfamiliar_unmodeled_mechanisms": {
            "retry_local_vs_no_update": _pair(unfam, "retry_refit_plus_local", "no_update"),
            "retry_local_vs_fresh_refit": _pair(unfam, "retry_refit_plus_local", "fresh_refit_extended"),
            "privileged_vs_retry_local": _pair(unfam, "privileged_true_physics", "retry_refit_plus_local"),
            "privileged_vs_fresh_refit": _pair(unfam, "privileged_true_physics", "fresh_refit_extended"),
        },
        "ordinary_controls": {
            "retry_local_vs_no_update": _pair(ordinary, "retry_refit_plus_local", "no_update"),
            "fresh_refit_vs_no_update": _pair(ordinary, "fresh_refit_extended", "no_update"),
        },
    }

    # Ceiling #2: Evidence-swap summary
    ev_swaps_agg = {}
    sw_worlds = [w for w in world_records if w.get("ceiling2_evidence_swaps")]
    for subset_name, sub in [
        ("all_worlds", sw_worlds),
        ("observable_anomalies", [w for w in sw_worlds if w["observably_distinguishable"]]),
        ("unfamiliar_unmodeled", [w for w in sw_worlds if w["observably_distinguishable"] and not w["can_extended_baseline_model"]]),
        ("ambiguous_unobservable", [w for w in sw_worlds if not w["observably_distinguishable"] and w["mechanism_family"] != "ordinary"]),
        ("ordinary_controls", [w for w in sw_worlds if w["mechanism_family"] == "ordinary"]),
    ]:
        if not sub:
            continue
        ev_swaps_agg[subset_name] = {}
        for vname in ("absent_evidence", "duplicated_evidence", "matched_wrong_world_evidence", "right_evidence"):
            fit_p = [int(w["ceiling2_evidence_swaps"][vname]["fresh_refit_pass"]) for w in sub]
            loc_p = [int(w["ceiling2_evidence_swaps"][vname]["retry_local_pass"]) for w in sub]
            end_e = [float(w["ceiling2_evidence_swaps"][vname]["retry_local_sel_end_err_m"]) for w in sub]
            ev_swaps_agg[subset_name][vname] = {
                "n": len(sub),
                "fresh_refit_rate": round(float(np.mean(fit_p)), 4),
                "retry_local_rate": round(float(np.mean(loc_p)), 4),
                "sel_end_err_median_m": round(float(np.median(end_e)), 4),
            }
        # Also include privileged ceiling for direct comparison on the exact same subset
        priv_p = [int(w["pool_results"]["privileged_true_physics"]["first_choice_pass_nom"]) for w in sub]
        ev_swaps_agg[subset_name]["privileged_true_physics"] = {
            "n": len(sub),
            "rate": round(float(np.mean(priv_p)), 4),
            "count": int(sum(priv_p)),
        }

    # Ceiling #3: Refresh-decision headroom
    c3_vars = {}
    for vname in ("refresh_none", "fd_guard", "offline_refresh_oracle", "refresh_all"):
        p_t = [int(w["ceiling3_refresh"]["variants"][vname]["pass_true"]) for w in world_records]
        f_reuse = [int(w["ceiling3_refresh"]["variants"][vname]["false_reuse"]) for w in world_records]
        sel_e = [float(w["ceiling3_refresh"]["variants"][vname]["sel_end_err_vs_fresh_m"]) for w in world_records]
        sel_cm = [int(w["ceiling3_refresh"]["variants"][vname]["sel_contact_match_fresh"]) for w in world_records]
        c3_vars[vname] = {
            "first_choice_pass_rate": round(float(np.mean(p_t)), 4),
            "first_choice_pass_count": int(sum(p_t)),
            "false_reuse_rate": round(float(np.mean(f_reuse)), 4),
            "false_reuse_count": int(sum(f_reuse)),
            "sel_end_err_vs_fresh_median_m": round(float(np.median(sel_e)), 4),
            "sel_contact_match_fresh_rate": round(float(np.mean(sel_cm)), 4),
        }

    multi_rev_summary = {}
    for rk in ("rev_1", "rev_2", "rev_5"):
        multi_rev_summary[rk] = {
            "mean_guard_sims": round(float(np.mean([w["ceiling3_refresh"]["multi_revision_costs"][rk]["guard_total_sims"] for w in world_records])), 1),
            "mean_full_sims": round(float(np.mean([w["ceiling3_refresh"]["multi_revision_costs"][rk]["full_total_sims"] for w in world_records])), 1),
            "mean_sim_ratio": round(float(np.mean([w["ceiling3_refresh"]["multi_revision_costs"][rk]["sim_ratio_guard_vs_full"] for w in world_records])), 3),
            "guard_ms": _p50_p95([w["ceiling3_refresh"]["multi_revision_costs"][rk]["guard_total_ms"] for w in world_records]),
            "full_ms": _p50_p95([w["ceiling3_refresh"]["multi_revision_costs"][rk]["full_total_ms"] for w in world_records]),
        }

    # Matched wall-time budget comparison: how often is each method ready within 150 ms / 300 ms / 600 ms?
    matched_wall = {}
    for budget_ms in (150.0, 300.0, 600.0):
        matched_wall[f"under_{int(budget_ms)}ms"] = {}
        for m in ("no_update", "fd_response_contact_guard", "fresh_refit_extended", "retry_refit_plus_local"):
            ok_within = [
                int(w["pool_results"][m]["first_choice_pass_nom"] and w["pool_results"][m]["update_ms"] <= budget_ms)
                for w in world_records
            ]
            ready = [int(w["pool_results"][m]["update_ms"] <= budget_ms) for w in world_records]
            matched_wall[f"under_{int(budget_ms)}ms"][m] = {
                "ready_rate": round(float(np.mean(ready)), 4),
                "pass_within_budget_rate": round(float(np.mean(ok_within)), 4),
                "pass_within_budget_count": int(sum(ok_within)),
            }

    # Interactive retries summary
    retries_summary = {}
    ret_worlds = [w for w in world_records if w.get("interactive_retries")]
    if ret_worlds:
        for m in ("no_update", "fresh_refit_extended", "retry_refit_plus_local"):
            s3 = [int(w["interactive_retries"][m]["solved_within_3"]) for w in ret_worlds]
            tr = [int(w["interactive_retries"][m]["tries_used"]) for w in ret_worlds]
            retries_summary[m] = {
                "n": len(ret_worlds),
                "solved_within_3_rate": round(float(np.mean(s3)), 4),
                "solved_within_3_count": int(sum(s3)),
                "mean_tries": round(float(np.mean(tr)), 2),
            }

    # Per-mechanism breakdown
    by_mech = {}
    mechs = sorted(set((w["domain"], w["mechanism_family"]) for w in world_records))
    for dom, mf in mechs:
        sub = [w for w in world_records if w["domain"] == dom and w["mechanism_family"] == mf]
        by_mech[f"{dom}:{mf}"] = {
            "n": len(sub),
            "solvable": int(sum(w["ceiling1_pool_oracle"]["solvable"] for w in sub)),
            "no_update": int(sum(w["pool_results"]["no_update"]["first_choice_pass_nom"] for w in sub)),
            "fresh_refit": int(sum(w["pool_results"]["fresh_refit_extended"]["first_choice_pass_nom"] for w in sub)),
            "retry_local": int(sum(w["pool_results"]["retry_refit_plus_local"]["first_choice_pass_nom"] for w in sub)),
            "fd_guard": int(sum(w["pool_results"]["fd_response_contact_guard"]["first_choice_pass_nom"] for w in sub)),
            "privileged": int(sum(w["pool_results"]["privileged_true_physics"]["first_choice_pass_nom"] for w in sub)),
        }

    # Failure gallery: collect concrete failures (solvable worlds where retry_refit_plus_local FAILED!)
    failures = []
    for w in world_records:
        if w["ceiling1_pool_oracle"]["solvable"] and not w["pool_results"]["retry_refit_plus_local"]["first_choice_pass_nom"]:
            rl = w["pool_results"]["retry_refit_plus_local"]
            pr = w["pool_results"]["privileged_true_physics"]
            failures.append({
                "world_id": w["world_id"],
                "domain": w["domain"],
                "mechanism_family": w["mechanism_family"],
                "observably_distinguishable": w["observably_distinguishable"],
                "fit_rmse_m": w["fit_rmse_m"],
                "retry_local_choice": rl["first_choice_id"],
                "retry_local_dist_m": rl["first_choice_dist_m"],
                "retry_local_end_err_m": rl["sel_end_err_m"],
                "retry_local_contact_match": rl["sel_contact_order_match"],
                "privileged_choice": pr["first_choice_id"],
                "privileged_pass": pr["first_choice_pass_nom"],
                "top8_rescued": rl["top8_recall_verified"],
                "retry3_rescued": w["interactive_retries"].get("retry_refit_plus_local", {}).get("solved_within_3"),
            })

    return {
        "n_worlds": n_all,
        "shared_attempt_passed_initial_goal": int(sum(w["shared_attempt_initial_goal_pass"] for w in world_records)),
        "ceiling1_pool_feasibility": {
            "all_solvable_count": len(feas),
            "all_solvable_rate": round(len(feas) / max(1, n_all), 4),
            "tabletop_solvable": f"{sum(w['ceiling1_pool_oracle']['solvable'] for w in world_records if w['domain']=='tabletop')}/{sum(1 for w in world_records if w['domain']=='tabletop')}",
            "arm_solvable": f"{sum(w['ceiling1_pool_oracle']['solvable'] for w in world_records if w['domain']=='arm')}/{sum(1 for w in world_records if w['domain']=='arm')}",
            "new_commands_solvable_count": int(sum(w["ceiling1_pool_oracle"]["new_commands_solvable"] for w in world_records)),
        },
        "previously_forecast_all": _summarize_subset(world_records, "pool_results"),
        "previously_forecast_feasible": _summarize_subset(feas, "pool_results"),
        "previously_forecast_unfamiliar_unmodeled": _summarize_subset(unfam, "pool_results"),
        "previously_forecast_unfamiliar_feasible": _summarize_subset(unfam_feas, "pool_results"),
        "previously_forecast_extended_covered": _summarize_subset(ext_cov, "pool_results"),
        "previously_forecast_ordinary_controls": _summarize_subset(ordinary, "pool_results"),
        "previously_forecast_ambiguous_controls": _summarize_subset(ambig, "pool_results"),
        "previously_forecast_regime_shift_controls": _summarize_subset(regime_shift, "pool_results"),
        "genuinely_new_commands_all": _summarize_subset(world_records, "new_cmd_results"),
        "genuinely_new_commands_unfamiliar": _summarize_subset(unfam, "new_cmd_results"),
        "interactive_retries_summary": retries_summary,
        "paired_bootstrap_95ci": paired_comparisons,
        "ceiling2_observable_evidence": ev_swaps_agg,
        "ceiling3_refresh_headroom": {
            "variants": c3_vars,
            "mean_guard_refresh_fraction": round(float(np.mean([w["ceiling3_refresh"]["guard_refresh_fraction"] for w in world_records])), 4),
            "mean_cache_kib": round(float(np.mean([w["ceiling3_refresh"]["cache_bytes"] for w in world_records])) / 1024.0, 1),
            "retained_mean_end_err_vs_fresh_m": round(float(np.mean([w["ceiling3_refresh"]["retained_mean_end_err_vs_fresh_m"] for w in world_records])), 4),
            "retained_total_contact_changes": int(sum(w["ceiling3_refresh"]["retained_contact_change_count"] for w in world_records)),
            "multi_revision_costs": multi_rev_summary,
        },
        "matched_wall_time_budgets": matched_wall,
        "by_mechanism_family": by_mech,
        "failure_gallery": failures,
    }


def main() -> None:
    t_start = time.perf_counter()
    out_dir = Path("outputs_track_b")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze manifest & split hashes BEFORE generating/evaluating any outcomes!
    manifest = build_frozen_manifest()
    public_manifest = copy.deepcopy(manifest)
    for w in public_manifest["worlds"]:
        # Keep privileged hidden_mechanism tagged clearly as evaluator-only
        w["privileged_evaluator_truth_redacted_from_planners"] = True
        w.pop("true_world", None)
    (out_dir / "manifest.json").write_text(json.dumps(public_manifest, indent=2), encoding="utf-8")
    print(f"[Track B] Froze manifest ({manifest['total_worlds']} worlds), SHA256={manifest['manifest_sha256'][:16]}...")

    worlds = manifest["worlds"]
    # Precompute matched wrong-world observations strictly from a DIFFERENT mechanism family in the same domain
    obs_by_world: dict[str, list[dict[str, Any]]] = {}
    with RapierTabletopBridge() as rapier:
        for w in worlds:
            ev_tmp = HiddenWorldEvaluator(w, pool_size=64, rapier=rapier if w["domain"] == "tabletop" else None)
            pub_tmp = ev_tmp.get_public_bundle()
            ev_tmp.commit_pre_evidence_forecasts("obs_extract", {aid: {} for aid in pub_tmp["action_ids"]})
            att_tmp = ev_tmp.reveal_shared_attempt()
            obs_by_world[w["world_id"]] = pub_tmp["demos"] + [att_tmp]

        def _pick_wrong_world_obs(w: dict[str, Any]) -> list[dict[str, Any]]:
            # Pick a matched world in the SAME domain with a DIFFERENT mechanism family (prefer observable anomaly vs another!)
            candidates = [
                o for o in worlds
                if o["domain"] == w["domain"]
                and o["mechanism_family"] != w["mechanism_family"]
                and o["observably_distinguishable"]
            ]
            pick = candidates[w["seed"] % len(candidates)]
            return copy.deepcopy(obs_by_world[pick["world_id"]])

        # 2. Run full 52-world 64-candidate benchmark
        print("[Track B] Running 52-world 64-candidate benchmark...")
        records_64: list[dict[str, Any]] = []
        for idx, w in enumerate(worlds, 1):
            rec = evaluate_world(
                w,
                _pick_wrong_world_obs(w),
                pool_size=64,
                rapier=rapier if w["domain"] == "tabletop" else None,
                run_controls=True,
            )
            records_64.append(rec)
            if idx % 10 == 0 or idx == len(worlds):
                print(f"  completed {idx}/{len(worlds)} worlds ({time.perf_counter()-t_start:.1f}s)")

        # 3. Run Control B (Declared physical edit: known 1.75x mass edit) across 16 stratified worlds (8 tabletop + 8 arm)
        print("[Track B] Running Control B (declared known mass edit 1.75x)...")
        mass_edit_worlds = [w for w in worlds if w["domain"] == "tabletop"][:8] + [w for w in worlds if w["domain"] == "arm"][:8]
        mass_edit_rows = [
            run_declared_mass_edit_control(w, rapier=rapier if w["domain"] == "tabletop" else None)
            for w in mass_edit_worlds
        ]

        # 4. Run 256-candidate scale verification on 8 representative worlds (4 tabletop + 4 arm)
        print("[Track B] Running 256-candidate scale verification (8 worlds)...")
        scale_ids = {"tt_71001", "tt_71005", "tt_71009", "tt_71013", "arm_72001", "arm_72005", "arm_72017", "arm_72021"}
        records_256 = [
            evaluate_world(
                w,
                _pick_wrong_world_obs(w),
                pool_size=256,
                rapier=rapier if w["domain"] == "tabletop" else None,
                run_controls=False,
            )
            for w in worlds if w["world_id"] in scale_ids
        ]

    # 5. Profile untrained DenseLateConditionedMLPInterface on RTX 3050 (NO prediction scoring!)
    print("[Track B] Profiling untrained DenseLateConditionedMLPInterface (5M & 18M) on local GPU...")
    mlp_5m = DenseLateConditionedMLPInterface(width=512)
    mlp_18m = DenseLateConditionedMLPInterface(width=1024)
    mlp_profiles = {
        "policy_notice": "UNTRAINED INTERFACE ONLY (training strictly PAUSED). Random weights are NEVER scored for prediction quality.",
        "mlp_5m_64": mlp_5m.profile_interface(batch_candidates=64, active_slots=8),
        "mlp_5m_256": mlp_5m.profile_interface(batch_candidates=256, active_slots=8),
        "mlp_18m_256": mlp_18m.profile_interface(batch_candidates=256, active_slots=8),
    }

    # 6. Run anonymized real-recording audit
    real_audit = run_real_audit()
    (out_dir / "real_audit.json").write_text(json.dumps(real_audit, indent=2), encoding="utf-8")

    # 7. Write per-request JSONL rows
    jsonl_path = out_dir / "per_request_rows.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in records_64:
            for cmd_group, key in (("previously_forecast_64", "pool_results"), ("genuinely_new_16", "new_cmd_results")):
                for mname, mres in rec[key].items():
                    row = {
                        "world_id": rec["world_id"],
                        "domain": rec["domain"],
                        "geometry_family": rec["geometry_family"],
                        "mechanism_family": rec["mechanism_family"],
                        "split_group": rec["split_group"],
                        "observably_distinguishable": rec["observably_distinguishable"],
                        "can_extended_baseline_model": rec["can_extended_baseline_model"],
                        "pool_solvable": rec["ceiling1_pool_oracle"]["solvable"],
                        "command_group": cmd_group,
                        **mres,
                    }
                    fh.write(json.dumps(row) + "\n")

    # 8. Aggregate & save benchmark_summary.json
    agg_64 = _aggregate_suite(records_64)
    agg_256 = _aggregate_suite(records_256)
    mass_summary = {
        "n_worlds": len(mass_edit_rows),
        "mean_endpoint_shift_m": round(float(np.mean([r["mean_endpoint_shift_m"] for r in mass_edit_rows])), 4),
        "total_contact_order_changes": int(sum(r["contact_order_changes"] for r in mass_edit_rows)),
        "stale_no_update_pass_count": int(sum(r["stale_no_update_pass"] for r in mass_edit_rows)),
        "declared_edit_known_sim_pass_count": int(sum(r["declared_edit_known_sim_pass"] for r in mass_edit_rows)),
        "choice_changed_count": int(sum(r["choice_changed"] for r in mass_edit_rows)),
        "recompute_ms": _p50_p95([r["recompute_ms"] for r in mass_edit_rows]),
        "rows": mass_edit_rows,
    }

    summary = {
        "schema_version": "track_b_summary_v1",
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "gpu_profiled": mlp_profiles["mlp_5m_64"]["device"],
        },
        "elapsed_total_s": round(time.perf_counter() - t_start, 2),
        "manifest_sha256": manifest["manifest_sha256"],
        "split_hashes": manifest["split_hashes"],
        "split_counts": manifest["split_counts"],
        "confirmation_partition_status": manifest["confirmation_partition_status"],
        "suite_64": agg_64,
        "suite_256_scale_check": agg_256,
        "control_b_declared_mass_edit": mass_summary,
        "mlp_interface_profiles": mlp_profiles,
        "real_recordings_audit_summary": {
            "so100_earlier_only_queries": real_audit["real_arm_so100"].get("causal_ordering_audit", {}).get("strictly_earlier_only_3shot_queries"),
            "so100_total_queries": real_audit["real_arm_so100"].get("total_queries"),
            "pushing_trials": real_audit["real_planar_pushing"].get("total_trials"),
            "fixed_camera_tabletop": real_audit["real_fixed_camera_tabletop"]["status"],
        },
    }
    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Track B] Done in {summary['elapsed_total_s']}s! Wrote benchmark_summary.json and per_request_rows.jsonl.")

    # Print crisp executive summary to stdout
    s64 = agg_64
    print("\n=== TRACK B 64-CANDIDATE SUMMARY (52 INDEPENDENT WORLDS) ===")
    print(f"Ceiling #1 Pool Feasibility: {s64['ceiling1_pool_feasibility']}")
    for label, blk in [
        ("ALL 52 WORLDS (prev-forecast)", s64["previously_forecast_all"]),
        ("UNFAMILIAR UNMODELED (n=24)", s64["previously_forecast_unfamiliar_unmodeled"]),
        ("ORDINARY CONTROLS (n=8)", s64["previously_forecast_ordinary_controls"]),
        ("GENUINELY NEW CMDS (all 52)", s64["genuinely_new_commands_all"]),
    ]:
        print(f"\n  [{label}]")
        for m, st in blk.items():
            print(f"    {m:28s}: 1st={st['first_choice_count']:2d}/{st['n']} ({st['first_choice_rate']*100:5.1f}%) "
                  f"top8={st['top8_verified_rate']*100:5.1f}% end_med={st['sel_end_err_median_m']*100:5.1f}cm "
                  f"p50={st['update_ms']['p50']:6.1f}ms")
    print("\n  [Ceiling #3 Refresh Headroom]")
    for vn, vst in s64["ceiling3_refresh_headroom"]["variants"].items():
        print(f"    {vn:24s}: pass={vst['first_choice_pass_count']:2d}/52 ({vst['first_choice_pass_rate']*100:5.1f}%) "
              f"false_reuse={vst['false_reuse_count']:2d} sel_err_vs_fresh={vst['sel_end_err_vs_fresh_median_m']*100:4.1f}cm")
    print("  [Paired 95% CIs on Unfamiliar Unmodeled]:", s64["paired_bootstrap_95ci"]["unfamiliar_unmodeled_mechanisms"])
    print("  [MLP Interface RTX 3050]:", mlp_profiles["mlp_5m_256"], mlp_profiles["mlp_18m_256"])


if __name__ == "__main__":
    main()
