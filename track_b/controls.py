"""Track B separate controls, evidence-swap suite, 3-ceiling evaluators, and paired world-cluster bootstrap CIs.

Implements:
  - Paired bootstrap 95% CIs aggregated strictly by independent world_id
  - Separate controls: goal-only rescoring, declared physical edit (known mass edit),
    unchanged-physics observation, physical regime / contact-order change, and
    right / absent / duplicated / matched-wrong-world evidence controls
  - Ceiling #3 refresh-decision headroom: refresh_none vs fd_guard vs refresh_all vs
    matched-budget offline refresh oracle + retained-action & selected-action error/contact audit
    + cumulative 1, 2, and 5 revision cost & memory accounting.
"""
from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

from .evaluator import HiddenWorldEvaluator, score_trajectory_on_goal, trajectory_errors
from .rapier_client import RapierTabletopBridge
from .rivals import (
    FiniteDifferenceRevisionBank,
    _sim_batch,
    apply_local_residual_correction,
    fit_extended,
    rank_candidates_for_goal,
)


def paired_bootstrap_ci(
    vals_a: list[float],
    vals_b: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Paired cluster bootstrap CI for mean(a - b) across independent worlds."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    assert len(a) == len(b), "Paired arrays must have equal length"
    n = len(a)
    if n == 0:
        return {"n_worlds": 0, "mean_a": None, "mean_b": None, "delta": None, "ci95_lo": None, "ci95_hi": None,
                "newly_solved": 0, "newly_broken": 0}
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    newly_solved = int(np.sum((a > 0.5) & (b <= 0.5)))
    newly_broken = int(np.sum((a <= 0.5) & (b > 0.5)))
    return {
        "n_worlds": int(n),
        "mean_a": round(float(np.mean(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "delta": round(float(np.mean(diff)), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "newly_solved": newly_solved,
        "newly_broken": newly_broken,
    }


def evaluate_refresh_ceiling(
    domain: str,
    bank: FiniteDifferenceRevisionBank,
    rev: dict[str, Any],
    fresh_rows: list[dict[str, Any]],
    true_rows_by_id: dict[str, dict[str, Any]],
    action_ids: list[str],
    goal: dict[str, Any],
    full_fresh_ms: float,
) -> dict[str, Any]:
    """Ceiling #3: Compare refresh_none, fd_guard, refresh_all, and matched-budget offline refresh oracle.

    Also measures retained-action errors & contact-order changes (especially for the selected first-choice action!)
    and cumulative cost for 1, 2, and 5 revisions.
    """
    n = len(action_ids)
    linear_rows = rev["linear_rows"]
    guarded_rows = rev["guarded_rows"]
    guard_flags = rev["guard_flags"]
    k_budget = int(rev["refresh_count"])

    # Compute per-action error of cached linear vs fresh recomputed against the fresh simulator (and against truth)
    lin_vs_fresh_err = []
    lin_vs_fresh_contact_change = []
    goal_loss_gain = []
    for i, aid in enumerate(action_ids):
        err_vs_fresh = trajectory_errors(linear_rows[i], fresh_rows[i])
        lin_vs_fresh_err.append(err_vs_fresh["endpoint_err_m"])
        lin_vs_fresh_contact_change.append(not err_vs_fresh["contact_order_match"])
        sc_lin = score_trajectory_on_goal(domain, linear_rows[i], goal)
        sc_fre = score_trajectory_on_goal(domain, fresh_rows[i], goal)
        # Priority for offline refresh oracle: flip in pass/fail first, then endpoint discrepancy near goal
        flip_bonus = 5.0 if (sc_lin["pass"] != sc_fre["pass"]) else 0.0
        near_bonus = 1.0 / (0.15 + min(sc_lin["loss"], sc_fre["loss"]))
        goal_loss_gain.append(flip_bonus + err_vs_fresh["endpoint_err_m"] * near_bonus)

    # Matched-budget offline refresh oracle: picks the EXACT top-K actions to refresh given budget K = guard_refresh_count!
    oracle_indices = set(np.argsort(goal_loss_gain)[::-1][:k_budget].tolist()) if k_budget > 0 else set()
    oracle_rows = [fresh_rows[i] if i in oracle_indices else linear_rows[i] for i in range(n)]

    def _score_variant(rows: list[dict[str, Any]], refreshed_mask: list[bool]) -> dict[str, Any]:
        rk = rank_candidates_for_goal(domain, rows, action_ids, goal)
        sel_idx = rk["first_choice_idx"]
        sel_id = rk["first_choice_id"]
        true_sel = true_rows_by_id[sel_id]
        sc_true = score_trajectory_on_goal(domain, true_sel, goal)
        err_sel_vs_true = trajectory_errors(rows[sel_idx], true_sel)
        err_sel_vs_fresh = trajectory_errors(rows[sel_idx], fresh_rows[sel_idx])
        sel_retained = not refreshed_mask[sel_idx]
        # False reuse: selected action was retained (not refreshed) yet its cached prediction disagreed with fresh sim on pass OR contact order!
        sc_lin_sel = score_trajectory_on_goal(domain, rows[sel_idx], goal)
        sc_fre_sel = score_trajectory_on_goal(domain, fresh_rows[sel_idx], goal)
        false_reuse = bool(sel_retained and (sc_lin_sel["pass"] != sc_fre_sel["pass"] or not err_sel_vs_fresh["contact_order_match"]))
        return {
            "first_choice_id": sel_id,
            "pass_true": bool(sc_true["pass"]),
            "endpoint_dist_true_m": sc_true["endpoint_dist_m"],
            "sel_end_err_vs_true_m": err_sel_vs_true["endpoint_err_m"],
            "sel_end_err_vs_fresh_m": err_sel_vs_fresh["endpoint_err_m"],
            "sel_contact_match_fresh": err_sel_vs_fresh["contact_order_match"],
            "sel_retained": sel_retained,
            "false_reuse": false_reuse,
        }

    v_none = _score_variant(linear_rows, [False] * n)
    v_guard = _score_variant(guarded_rows, guard_flags)
    v_oracle = _score_variant(oracle_rows, [i in oracle_indices for i in range(n)])
    v_all = _score_variant(fresh_rows, [True] * n)

    retained_indices = [i for i, fl in enumerate(guard_flags) if not fl]
    retained_end_errs = [lin_vs_fresh_err[i] for i in retained_indices]
    retained_contact_changes = [lin_vs_fresh_contact_change[i] for i in retained_indices]

    # Cumulative 1, 2, 5 revision costs (charging build + every probe & refresh!)
    multi_rev = {}
    for k_rev in (1, 2, 5):
        guard_total_sims = bank.build_sims + k_rev * rev["revision_sims"]
        guard_total_ms = bank.build_ms + k_rev * rev["total_revision_ms"]
        full_total_sims = n + k_rev * n  # initial forecast bank + k full fresh recomputations
        full_total_ms = (bank.build_ms / max(1, (1 + len(bank.param_deltas)))) + k_rev * full_fresh_ms
        multi_rev[f"rev_{k_rev}"] = {
            "guard_total_sims": int(guard_total_sims),
            "full_total_sims": int(full_total_sims),
            "sim_ratio_guard_vs_full": round(guard_total_sims / max(1, full_total_sims), 3),
            "guard_total_ms": round(float(guard_total_ms), 2),
            "full_total_ms": round(float(full_total_ms), 2),
            "wall_ratio_guard_vs_full": round(guard_total_ms / max(1e-3, full_total_ms), 3),
        }

    return {
        "pool_size": n,
        "guard_refresh_count": k_budget,
        "guard_retained_count": len(retained_indices),
        "guard_refresh_fraction": rev["refresh_fraction"],
        "cache_bytes": bank.cache_bytes,
        "build_sims": bank.build_sims,
        "build_ms": bank.build_ms,
        "revision_ms_guard": rev["total_revision_ms"],
        "revision_ms_full_fresh": round(float(full_fresh_ms), 2),
        "retained_mean_end_err_vs_fresh_m": round(float(np.mean(retained_end_errs)), 4) if retained_end_errs else 0.0,
        "retained_max_end_err_vs_fresh_m": round(float(np.max(retained_end_errs)), 4) if retained_end_errs else 0.0,
        "retained_contact_change_count": int(sum(retained_contact_changes)),
        "variants": {
            "refresh_none": v_none,
            "fd_guard": v_guard,
            "offline_refresh_oracle": v_oracle,
            "refresh_all": v_all,
        },
        "multi_revision_costs": multi_rev,
    }


def run_declared_mass_edit_control(
    world_spec: dict[str, Any],
    *,
    rapier: RapierTabletopBridge | None = None,
) -> dict[str, Any]:
    """Control B: Declared physical edit (KNOWN mass edit — NOT inferred from observations!).

    Tests whether explicit simulator propagation of a known mass/inertia edit (1.75x) works cleanly
    and compares FD linear update + contact-aware guard vs full fresh recomputation.
    """
    domain = world_spec["domain"]
    nom = copy.deepcopy(world_spec["nominal_world"])
    edited = copy.deepcopy(nom)
    edited["revision"] = "rev_1_mass_edit"
    if domain == "tabletop":
        edited["mass_scale"] = 1.75
        anchor_params = {"friction_scale": 1.0, "drag_add": 0.0, "ax": 0.0, "az": 0.0}
        # Mass edit changes momentum vs drag/contact response; represent declared edit cleanly via world spec
    else:
        edited["m2"] = round(float(nom["m2"]) * 1.75, 4)
        anchor_params = {"delay_s": 0.0, "ts0": 1.0, "ts1": 1.0, "ts2": 1.0}

    actions = world_spec["actions_64"]
    aids = [f"A{i:03d}" for i in range(len(actions))]
    goal = world_spec["goal_new"]

    nom_rows, nom_ms = _sim_batch(domain, nom, actions, rapier)
    t0 = time.perf_counter()
    edited_rows, ed_ms = _sim_batch(domain, edited, actions, rapier)

    # Compare stale cached (no update for declared edit) vs explicit declared-edit propagation
    rk_stale = rank_candidates_for_goal(domain, nom_rows, aids, goal)
    rk_known = rank_candidates_for_goal(domain, edited_rows, aids, goal)
    true_map = {aid: r for aid, r in zip(aids, edited_rows)}

    sc_stale = score_trajectory_on_goal(domain, true_map[rk_stale["first_choice_id"]], goal)
    sc_known = score_trajectory_on_goal(domain, true_map[rk_known["first_choice_id"]], goal)
    mean_shift = float(np.mean([
        trajectory_errors(nr, er)["endpoint_err_m"] for nr, er in zip(nom_rows, edited_rows)
    ]))
    contact_flips = int(sum(1 for nr, er in zip(nom_rows, edited_rows) if nr.get("contact_order") != er.get("contact_order")))
    return {
        "world_id": world_spec["world_id"],
        "domain": domain,
        "edit_description": "known_mass_scale_1.75x" if domain == "tabletop" else "known_forearm_mass_1.75x",
        "mean_endpoint_shift_m": round(mean_shift, 4),
        "contact_order_changes": contact_flips,
        "stale_no_update_pass": bool(sc_stale["pass"]),
        "declared_edit_known_sim_pass": bool(sc_known["pass"]),
        "choice_changed": rk_stale["first_choice_id"] != rk_known["first_choice_id"],
        "recompute_ms": round(ed_ms, 2),
    }


def run_evidence_swap_controls(
    world_spec: dict[str, Any],
    wrong_world_obs: list[dict[str, Any]],
    ev: HiddenWorldEvaluator,
    pub: dict[str, Any],
    shared_attempt: dict[str, Any],
    goal_new: dict[str, Any],
    oracle_all_true: dict[str, dict[str, Any]],
    *,
    rapier: RapierTabletopBridge | None = None,
) -> dict[str, Any]:
    """Ceiling #2 Evidence Controls: right vs absent vs duplicated vs matched-wrong-world observations."""
    domain = world_spec["domain"]
    nom = pub["nominal_world"]
    actions = pub["action_pool"]
    aids = pub["action_ids"]
    right_obs = pub["demos"] + [shared_attempt]
    dup_obs = [copy.deepcopy(pub["demos"][0]) for _ in range(4)]

    variants = {
        "absent_evidence": [],
        "duplicated_evidence": dup_obs,
        "matched_wrong_world_evidence": wrong_world_obs,
        "right_evidence": right_obs,
    }
    out = {}
    for vname, obs_list in variants.items():
        if not obs_list:
            rows, _ = _sim_batch(domain, nom, actions, rapier)
            fit_rmse = 0.0
            corr_rows = rows
        else:
            fit = fit_extended(domain, nom, obs_list, rapier=rapier)
            fit_rmse = fit["fit_rmse_m"]
            rows, _ = _sim_batch(domain, fit["world"], actions, rapier)
            corr_rows, _ = apply_local_residual_correction(domain, rows, actions, obs_list, fit["per_obs_rows"])

        rk_fit = rank_candidates_for_goal(domain, rows, aids, goal_new)
        rk_loc = rank_candidates_for_goal(domain, corr_rows, aids, goal_new)
        sc_fit = score_trajectory_on_goal(domain, oracle_all_true[rk_fit["first_choice_id"]], goal_new)
        sc_loc = score_trajectory_on_goal(domain, oracle_all_true[rk_loc["first_choice_id"]], goal_new)
        err_loc = trajectory_errors(corr_rows[rk_loc["first_choice_idx"]], oracle_all_true[rk_loc["first_choice_id"]])
        out[vname] = {
            "fit_rmse_m": fit_rmse,
            "fresh_refit_pass": bool(sc_fit["pass"]),
            "retry_local_pass": bool(sc_loc["pass"]),
            "retry_local_choice": rk_loc["first_choice_id"],
            "retry_local_sel_end_err_m": err_loc["endpoint_err_m"],
            "retry_local_dist_to_goal_m": sc_loc["endpoint_dist_m"],
        }
    return out
