"""Track B v2 Frozen Development Benchmark Runner (NO Model Training!).

Executes the exact 5-phase protocol on all 36 frozen independent twin pairs (72 worlds):
  fit 3 demos -> commit 64 forecasts -> observe shared 4th attempt -> update belief ->
  receive hidden-law-neutral new goal & 32 disjoint new commands -> commit choices ->
  grade via isolated PrivilegedGraderV2 with uncached dual-rate verification!

Saves:
  - outputs_track_b_v2/per_world_results.jsonl
  - outputs_track_b_v2/per_action_results.jsonl
  - outputs_track_b_v2/v2_benchmark_summary.json
  - outputs_track_b_v2/replay_pairs_data.json (full trajectory data for interactive replay_v2.html)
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

from track_b.evaluator import score_trajectory_on_goal, trajectory_errors
from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch, apply_local_residual_correction, fit_extended

from .evaluator import PlannerSessionV2, PrivilegedGraderV2
from .generator import build_frozen_v2_manifest
from .rivals import (
    apply_overlap_or_regime_correction,
    calibrated_pass_probability,
    compute_ece,
    rank_with_calibration,
)


def _p50_p95(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "p50": round(float(np.median(a)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "mean": round(float(np.mean(a)), 2),
    }


def twin_pair_bootstrap_ci(
    pair_scores_a: list[float],
    pair_scores_b: list[float],
    world_flags_a: list[int],
    world_flags_b: list[int],
    *,
    n_boot: int = 2000,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Paired 95% bootstrap CI strictly aggregated at the independent twin-pair level."""
    pa = np.asarray(pair_scores_a, dtype=np.float64)
    pb = np.asarray(pair_scores_b, dtype=np.float64)
    n = len(pa)
    if n == 0:
        return {"n_pairs": 0, "mean_a": None, "mean_b": None, "delta": None, "ci95_lo": None, "ci95_hi": None,
                "newly_solved_worlds": 0, "newly_broken_worlds": 0}
    diff = pa - pb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    wa = np.asarray(world_flags_a, dtype=np.int64)
    wb = np.asarray(world_flags_b, dtype=np.int64)
    return {
        "n_pairs": int(n),
        "n_worlds": int(len(wa)),
        "mean_a": round(float(np.mean(pa)), 4),
        "mean_b": round(float(np.mean(pb)), 4),
        "delta": round(float(np.mean(diff)), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "newly_solved_worlds": int(np.sum((wa == 1) & (wb == 0))),
        "newly_broken_worlds": int(np.sum((wa == 0) & (wb == 1))),
    }


def _score_and_verify_method(
    domain: str,
    method_name: str,
    pred_rows: list[dict[str, Any]],
    actions: list[list[float]],
    action_ids: list[str],
    goal: dict[str, Any],
    grader: PrivilegedGraderV2,
    feas: dict[str, Any],
    uncertainties: list[float] | None,
    *,
    verify_budget: int = 8,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Rank candidates, grade committed top-1 & top-8 with honest uncached cold verification, return summary + per-action rows."""
    rk = rank_with_calibration(domain, pred_rows, action_ids, goal, uncertainties)
    sel_id = rk["first_choice_id"]
    sel_idx = rk["first_choice_idx"]
    sel_act = actions[sel_idx]

    # Honest uncached cold dual-rate verification of committed first choice!
    g1 = grader.grade_committed_action(sel_id, sel_act, goal, verify_dual_rate=True)

    # Top-8 recall under matched verification budget (cold uncached check per candidate!)
    top8_ver = bool(g1["pass_verified"])
    top8_nom = bool(g1["pass_nom"])
    cold_top8_ms = g1["cold_verify_ms"]
    for cid, cidx in zip(rk["top8_ids"][1:verify_budget], rk["top8_indices"][1:verify_budget]):
        gc = grader.grade_committed_action(cid, actions[cidx], goal, verify_dual_rate=True)
        cold_top8_ms += gc["cold_verify_ms"]
        if gc["pass_nom"]:
            top8_nom = True
        if gc["pass_verified"]:
            top8_ver = True
            break

    err_sel = trajectory_errors(pred_rows[sel_idx], feas["true_rows_by_id"][sel_id])
    # Per-action calibration & accuracy rows
    per_action: list[dict[str, Any]] = []
    all_end_errs = []
    all_path_rmses = []
    all_cm = []
    for i, aid in enumerate(action_ids):
        te = trajectory_errors(pred_rows[i], feas["true_rows_by_id"][aid])
        all_end_errs.append(te["endpoint_err_m"])
        all_path_rmses.append(te["path_rmse_m"])
        all_cm.append(1.0 if te["contact_order_match"] else 0.0)
        unc_i = uncertainties[i] if uncertainties is not None else (0.08 if domain == "tabletop" else 0.025)
        prob_i = calibrated_pass_probability(domain, pred_rows[i], goal, unc_i)
        per_action.append({
            "action_id": aid,
            "pred_pass_prob": prob_i,
            "true_pass_nom": bool(feas["pass_nom_by_id"][aid]),
            "true_pass_ver": bool(feas["pass_ver_by_id"][aid]),
            "end_err_m": te["endpoint_err_m"],
            "path_rmse_m": te["path_rmse_m"],
            "contact_order_match": bool(te["contact_order_match"]),
        })

    prob_sel = rk["first_choice_pred_prob"]
    brier_cont = round(float((prob_sel - int(g1["pass_verified"])) ** 2), 4)

    summary = {
        "method": method_name,
        "first_choice_id": sel_id,
        "first_choice_pass_nom": bool(g1["pass_nom"]),
        "first_choice_pass_verified": bool(g1["pass_verified"]),
        "rate_agreed": bool(g1["rate_agreed"]),
        "first_choice_violation": bool(g1["score"]["violation"]),
        "first_choice_dist_m": g1["score"]["endpoint_dist_m"],
        "first_choice_pred_prob": prob_sel,
        "brier_continuous": brier_cont,
        "top8_recall_nom": top8_nom,
        "top8_recall_verified": top8_ver,
        "sel_end_err_m": err_sel["endpoint_err_m"],
        "sel_path_rmse_m": err_sel["path_rmse_m"],
        "sel_contact_order_match": bool(err_sel["contact_order_match"]),
        "pool_mean_end_err_m": round(float(np.mean(all_end_errs)), 4),
        "pool_mean_path_rmse_m": round(float(np.mean(all_path_rmses)), 4),
        "pool_contact_order_rate": round(float(np.mean(all_cm)), 4),
        "cold_verify1_ms": g1["cold_verify_ms"],
        "cold_verify8_ms": round(cold_top8_ms, 2),
    }
    return summary, per_action


def _evaluate_world_with_evidence(
    w: dict[str, Any],
    demos: list[dict[str, Any]],
    att4: dict[str, Any],
    grader: PrivilegedGraderV2,
    feas64: dict[str, Any],
    feas32: dict[str, Any],
    rapier: RapierTabletopBridge | None,
    *,
    run_full_methods: bool = True,
) -> dict[str, Any]:
    """Run strict 5-phase PlannerSessionV2 on one world with supplied observations."""
    dom = w["domain"]
    sess = PlannerSessionV2(w, demos, att4)
    pub = sess.get_initial_bundle()
    nom = pub["nominal_world"]
    acts64 = pub["action_pool"]
    aids64 = pub["action_ids"]

    # Phase 1: Fit 3 demos & commit 64 pre-attempt forecasts (cold & warm timing measured!)
    t_f3 = time.perf_counter()
    fit3 = fit_extended(dom, nom, pub["demos"], rapier=rapier) if pub["demos"] else {
        "world": copy.deepcopy(nom), "params": {}, "fit_rmse_m": 0.0, "sims_used": 0, "elapsed_ms": 0.0, "per_obs_rows": []
    }
    rows64_3d, sim64_3d_ms = _sim_batch(dom, fit3["world"], acts64, rapier)
    fit3_total_ms = (time.perf_counter() - t_f3) * 1000.0
    # Warm repeat timing of a single batch rollout (measures warm vs cold overhead!)
    _, warm64_ms = _sim_batch(dom, fit3["world"], acts64, rapier)

    sess.commit_3demo_forecasts({aid: r["end_pos"] for aid, r in zip(aids64, rows64_3d)})

    # Phase 2: Reveal shared 4th observation & update belief BEFORE seeing new_goal / new_commands_32!
    shared_att = sess.reveal_shared_attempt()
    obs4 = (pub["demos"] + [shared_att]) if shared_att is not None else list(pub["demos"])

    # Method B: refit_4obs
    t_f4 = time.perf_counter()
    fit4 = fit_extended(dom, nom, obs4, rapier=rapier) if obs4 else fit3
    rows64_4f, _ = _sim_batch(dom, fit4["world"], acts64, rapier)
    refit4_ms = (time.perf_counter() - t_f4) * 1000.0

    # Method C: refit_4obs_plus_local
    t_loc = time.perf_counter()
    rows64_4l, unc64_4l = apply_local_residual_correction(dom, rows64_4f, acts64, obs4, fit4["per_obs_rows"]) if obs4 else (copy.deepcopy(rows64_4f), [0.08] * len(acts64))
    loc4_ms = refit4_ms + (time.perf_counter() - t_loc) * 1000.0

    # Method D: overlap_or_regime_correction (built cleanly on 3-demo fit + 4 obs spatial/torque residuals!)
    t_ov = time.perf_counter()
    obs4_base_rows, _ = _sim_batch(dom, fit3["world"], [o["action"] for o in obs4], rapier) if obs4 else ([], 0.0)
    rows64_ov, unc64_ov = apply_overlap_or_regime_correction(dom, nom, rows64_3d, acts64, obs4, obs4_base_rows) if obs4 else (copy.deepcopy(rows64_3d), [0.08] * len(acts64))
    ov4_ms = (time.perf_counter() - t_ov) * 1000.0

    sess.commit_4obs_belief_update({"fit4_rmse_m": fit4["fit_rmse_m"], "n_obs": len(obs4)})

    # Phase 3: Reveal hidden-law-neutral new goal & 32 disjoint new commands
    obj = sess.reveal_new_objective()
    goal_new = obj["new_goal"]
    acts32 = obj["new_commands"]
    aids32 = obj["new_command_ids"]

    rows32_3d, _ = _sim_batch(dom, fit3["world"], acts32, rapier)
    rows32_4f, _ = _sim_batch(dom, fit4["world"], acts32, rapier)
    rows32_4l, unc32_4l = apply_local_residual_correction(dom, rows32_4f, acts32, obs4, fit4["per_obs_rows"]) if obs4 else (copy.deepcopy(rows32_4f), [0.08] * len(acts32))
    rows32_ov, unc32_ov = apply_overlap_or_regime_correction(dom, nom, rows32_3d, acts32, obs4, obs4_base_rows) if obs4 else (copy.deepcopy(rows32_3d), [0.08] * len(acts32))

    # Commit choices BEFORE grading!
    method_packs_64 = [
        ("keep_3demo_fit", rows64_3d, None, 0.0),
        ("refit_4obs", rows64_4f, None, refit4_ms),
        ("refit_4obs_plus_local", rows64_4l, unc64_4l, loc4_ms),
        ("overlap_or_regime_correction", rows64_ov, unc64_ov, ov4_ms),
    ]
    method_packs_32 = [
        ("keep_3demo_fit", rows32_3d, None, 0.0),
        ("refit_4obs", rows32_4f, None, refit4_ms),
        ("refit_4obs_plus_local", rows32_4l, unc32_4l, loc4_ms),
        ("overlap_or_regime_correction", rows32_ov, unc32_ov, ov4_ms),
    ]
    if run_full_methods:
        # Diagnostic upper bound ONLY (from grader's true_rows_by_id, NEVER visible to PlannerSessionV2!)
        priv64 = [feas64["true_rows_by_id"][aid] for aid in aids64]
        priv32 = [feas32["true_rows_by_id"][nid] for nid in aids32]
        method_packs_64.append(("privileged_true_physics", priv64, [0.01] * 64, warm64_ms))
        method_packs_32.append(("privileged_true_physics", priv32, [0.01] * 32, warm64_ms * 0.5))

    sess.commit_action_choices({
        "orig64": {m: rank_with_calibration(dom, r, aids64, goal_new, u)["first_choice_id"] for m, r, u, _ in method_packs_64[:4]},
        "new32": {m: rank_with_calibration(dom, r, aids32, goal_new, u)["first_choice_id"] for m, r, u, _ in method_packs_32[:4]},
    })

    # Phase 4: Isolated Grading
    res64: dict[str, Any] = {}
    res32: dict[str, Any] = {}
    per_action_out: list[dict[str, Any]] = []

    for mname, mrows, muncs, mms in method_packs_64:
        st, pa = _score_and_verify_method(dom, mname, mrows, acts64, aids64, goal_new, grader, feas64, muncs)
        st["update_ms"] = round(float(mms), 2)
        st["cold_3demo_build_ms"] = round(float(fit3_total_ms), 2)
        st["warm_batch64_ms"] = round(float(warm64_ms), 2)
        res64[mname] = st
        if run_full_methods and mname in ("keep_3demo_fit", "refit_4obs", "refit_4obs_plus_local", "overlap_or_regime_correction"):
            for item in pa:
                per_action_out.append({"world_id": w["world_id"], "pair_id": w["pair_id"], "command_group": "orig64", "method": mname, **item})

    for mname, mrows, muncs, mms in method_packs_32:
        st, pa = _score_and_verify_method(dom, mname, mrows, acts32, aids32, goal_new, grader, feas32, muncs)
        st["update_ms"] = round(float(mms), 2)
        res32[mname] = st
        if run_full_methods and mname in ("keep_3demo_fit", "refit_4obs", "refit_4obs_plus_local", "overlap_or_regime_correction"):
            for item in pa:
                per_action_out.append({"world_id": w["world_id"], "pair_id": w["pair_id"], "command_group": "new32", "method": mname, **item})

    return {
        "fit3_rmse_m": fit3["fit_rmse_m"],
        "fit4_rmse_m": fit4["fit_rmse_m"],
        "orig64": res64,
        "new32": res32,
        "per_action": per_action_out,
        "raw_rows_for_replay": {
            "rows64_3d": rows64_3d,
            "rows64_ov": rows64_ov,
        } if run_full_methods else None,
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("outputs_track_b_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen manifest and assert canonical digest matches Commit 2!
    pub_manifest, priv_manifest = build_frozen_v2_manifest()
    saved_digest = json.loads((out_dir / "private_eval_digest.json").read_text(encoding="utf-8"))
    if priv_manifest["full_private_canonical_sha256"] != saved_digest["full_private_canonical_sha256"]:
        raise RuntimeError("Canonical manifest digest drifted since Commit 2 freeze!")
    pairs = priv_manifest["pairs"]
    print(f"[Track B v2] Verified frozen canonical SHA-256={saved_digest['full_private_canonical_sha256'][:16]}... ({len(pairs)} pairs = {len(pairs)*2} worlds)")

    per_world_rows: list[dict[str, Any]] = []
    pair_records: list[dict[str, Any]] = []
    replay_pairs: list[dict[str, Any]] = []
    per_action_fh = (out_dir / "per_action_results.jsonl").open("w", encoding="utf-8")

    # Pre-collect observations per pair so twin-swaps AND changed-geometry swaps are exact!
    pair_obs_cache: dict[str, dict[str, Any]] = {}

    with RapierTabletopBridge() as rapier:
        # Step A: Generate observations & feasibility per pair (zero peeking by planners!)
        for p in pairs:
            dom = p["domain"]
            rp = rapier if dom == "tabletop" else None
            wa, wb = p["twins"]
            ga = PrivilegedGraderV2(wa, rapier=rp)
            gb = PrivilegedGraderV2(wb, rapier=rp)
            demos_a = [ga.observe_action(d, f"demo_{i}", i + 1) for i, d in enumerate(wa["demo_actions"])]
            att4_a = ga.observe_action(wa["shared_attempt_action"], "shared_attempt", 99)
            demos_b = [gb.observe_action(d, f"demo_{i}", i + 1) for i, d in enumerate(wb["demo_actions"])]
            att4_b = gb.observe_action(wb["shared_attempt_action"], "shared_attempt", 99)
            pair_obs_cache[p["pair_id"]] = {
                "demos_a": demos_a, "att4_a": att4_a,
                "demos_b": demos_b, "att4_b": att4_b,
                "setup_family": p["setup_family"], "domain": dom, "pair_regime": p["pair_regime"],
            }

        def _pick_changed_geom_obs(p: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            # Pick a pair in SAME domain with DIFFERENT setup_family (informative Twin B)!
            cands = [
                q for q in pairs
                if q["domain"] == p["domain"]
                and q["setup_family"] != p["setup_family"]
                and q["pair_regime"] == "informative_hidden"
            ]
            pick = cands[p["pair_seed"] % len(cands)]
            po = pair_obs_cache[pick["pair_id"]]
            return copy.deepcopy(po["demos_b"]), copy.deepcopy(po["att4_b"])

        # Step B: Evaluate all 36 twin pairs cleanly!
        # Pick 4 showcase pairs for replay_v2.html (tabletop rough, tabletop crosswind, arm slip, inconclusive!)
        replay_picked: set[str] = set()

        for pidx, p in enumerate(pairs, 1):
            dom = p["domain"]
            rp = rapier if dom == "tabletop" else None
            wa, wb = p["twins"]
            ga = PrivilegedGraderV2(wa, rapier=rp)
            gb = PrivilegedGraderV2(wb, rapier=rp)
            po = pair_obs_cache[p["pair_id"]]

            # Noiseless signal separation check
            d_diffs = []
            for d in wa["demo_actions"]:
                ra, _ = ga.simulate_true_uncached(d)
                rb, _ = gb.simulate_true_uncached(d)
                d_diffs.append(float(np.max(np.linalg.norm(np.asarray(ra["actor_path"]) - np.asarray(rb["actor_path"]), axis=1))))
            ra4, _ = ga.simulate_true_uncached(wa["shared_attempt_action"])
            rb4, _ = gb.simulate_true_uncached(wb["shared_attempt_action"])
            att4_diff = float(np.max(np.linalg.norm(np.asarray(ra4["actor_path"]) - np.asarray(rb4["actor_path"]), axis=1)))

            # Dual-rate feasibility & shared-vs-separate twin decision gap for BOTH 64 and 32
            aids64 = [f"A{i:03d}" for i in range(64)]
            aids32 = [f"N{i:02d}" for i in range(32)]
            fa64 = ga.compute_dual_rate_feasibility(wa["actions_64"], aids64, wa["goal_new"])
            fb64 = gb.compute_dual_rate_feasibility(wb["actions_64"], aids64, wb["goal_new"])
            fa32 = ga.compute_dual_rate_feasibility(wa["new_commands_32"], aids32, wa["goal_new"])
            fb32 = gb.compute_dual_rate_feasibility(wb["new_commands_32"], aids32, wb["goal_new"])

            def _pair_gap(fa: dict[str, Any], fb: dict[str, Any], ids: list[str]) -> dict[str, Any]:
                best_shared = max((int(fa["pass_ver_by_id"][i]) + int(fb["pass_ver_by_id"][i])) / 2.0 for i in ids)
                best_sep = (int(fa["dual_rate_feasible"]) + int(fb["dual_rate_feasible"])) / 2.0
                shared_cnt = sum(1 for i in ids if fa["pass_ver_by_id"][i] and fb["pass_ver_by_id"][i])
                return {
                    "nom_feas_count": int(fa["nom_feasible"]) + int(fb["nom_feasible"]),
                    "ver_feas_count": int(fa["dual_rate_feasible"]) + int(fb["dual_rate_feasible"]),
                    "best_shared_ver_rate": best_shared,
                    "best_separate_ver_rate": best_sep,
                    "evidence_decision_gap": round(best_sep - best_shared, 4),
                    "mutually_incompatible": bool(fa["dual_rate_feasible"] and fb["dual_rate_feasible"] and shared_cnt == 0),
                }

            gap64 = _pair_gap(fa64, fb64, aids64)
            gap32 = _pair_gap(fa32, fb32, aids32)

            # Evaluate Twin A & Twin B with right evidence + evidence-swap controls!
            cg_demos, cg_att = _pick_changed_geom_obs(p)
            twin_evals = {}
            for slot, wcur, gcur, f64, f32, my_d, my_a, sw_d, sw_a in [
                ("twin_a", wa, ga, fa64, fa32, po["demos_a"], po["att4_a"], po["demos_b"], po["att4_b"]),
                ("twin_b", wb, gb, fb64, fb32, po["demos_b"], po["att4_b"], po["demos_a"], po["att4_a"]),
            ]:
                ev_right = _evaluate_world_with_evidence(wcur, my_d, my_a, gcur, f64, f32, rp, run_full_methods=True)
                for pa_row in ev_right["per_action"]:
                    per_action_fh.write(json.dumps(pa_row) + "\n")

                # Evidence controls (strictly matched!): twin swap, duplicated (4x demo_0), absent, changed-geometry stress
                ev_swap = _evaluate_world_with_evidence(wcur, sw_d, sw_a, gcur, f64, f32, rp, run_full_methods=False)
                ev_dup = _evaluate_world_with_evidence(wcur, [copy.deepcopy(my_d[0])] * 3, copy.deepcopy(my_d[0]), gcur, f64, f32, rp, run_full_methods=False)
                ev_abs = _evaluate_world_with_evidence(wcur, [], None, gcur, f64, f32, rp, run_full_methods=False)
                ev_cg = _evaluate_world_with_evidence(wcur, cg_demos, cg_att, gcur, f64, f32, rp, run_full_methods=False)

                w_rec = {
                    "world_id": wcur["world_id"],
                    "pair_id": p["pair_id"],
                    "twin_slot": slot,
                    "domain": dom,
                    "split_name": wcur["split_name"],
                    "setup_family": p["setup_family"],
                    "pair_regime": p["pair_regime"],
                    "hidden_kind": wcur["hidden_kind"],
                    "orig64_nom_feasible": f64["nom_feasible"],
                    "orig64_dual_rate_feasible": f64["dual_rate_feasible"],
                    "new32_nom_feasible": f32["nom_feasible"],
                    "new32_dual_rate_feasible": f32["dual_rate_feasible"],
                    "fit3_rmse_m": ev_right["fit3_rmse_m"],
                    "fit4_rmse_m": ev_right["fit4_rmse_m"],
                    "orig64": ev_right["orig64"],
                    "new32": ev_right["new32"],
                    "evidence_controls_64": {
                        "right_evidence": {m: ev_right["orig64"][m]["first_choice_pass_verified"] for m in ("refit_4obs", "refit_4obs_plus_local", "overlap_or_regime_correction")},
                        "twin_swapped_evidence": {m: ev_swap["orig64"][m]["first_choice_pass_verified"] for m in ("refit_4obs", "refit_4obs_plus_local", "overlap_or_regime_correction")},
                        "duplicated_evidence": {m: ev_dup["orig64"][m]["first_choice_pass_verified"] for m in ("refit_4obs", "refit_4obs_plus_local", "overlap_or_regime_correction")},
                        "absent_evidence": {m: ev_abs["orig64"][m]["first_choice_pass_verified"] for m in ("refit_4obs", "refit_4obs_plus_local", "overlap_or_regime_correction")},
                        "changed_geometry_swap": {m: ev_cg["orig64"][m]["first_choice_pass_verified"] for m in ("refit_4obs", "refit_4obs_plus_local", "overlap_or_regime_correction")},
                    },
                }
                per_world_rows.append(w_rec)
                twin_evals[slot] = (w_rec, ev_right["raw_rows_for_replay"], f64)

            pair_records.append({
                "pair_id": p["pair_id"],
                "domain": dom,
                "split_name": p["split_name"],
                "setup_family": p["setup_family"],
                "pair_regime": p["pair_regime"],
                "hidden_kind": p["hidden_kind"],
                "max_demo3_noiseless_diff_m": round(max(d_diffs), 5),
                "attempt4_noiseless_diff_m": round(att4_diff, 5),
                "gap64": gap64,
                "gap32": gap32,
                "twin_a_id": wa["world_id"],
                "twin_b_id": wb["world_id"],
            })

            # Save 4 clean showcase pairs for replay_v2.html (1 rough, 1 crosswind, 1 arm slip, 1 inconclusive!)
            rk_tag = f"{dom}:{p['pair_regime']}:{p['hidden_kind']}"
            want_tags = {
                "tabletop:informative_hidden:localized_rough_patch",
                "tabletop:informative_hidden:localized_crosswind_patch",
                "arm:informative_hidden:slipping_belt_threshold",
                "tabletop:uninformative_fourth:localized_rough_patch",
            }
            if rk_tag in want_tags and rk_tag not in replay_picked:
                replay_picked.add(rk_tag)
                wa_rec, wa_raw, fa = twin_evals["twin_a"]
                wb_rec, wb_raw, fb = twin_evals["twin_b"]
                c_3d_a = wa_rec["orig64"]["keep_3demo_fit"]["first_choice_id"]
                c_ov_a = wa_rec["orig64"]["overlap_or_regime_correction"]["first_choice_id"]
                c_3d_b = wb_rec["orig64"]["keep_3demo_fit"]["first_choice_id"]
                c_ov_b = wb_rec["orig64"]["overlap_or_regime_correction"]["first_choice_id"]
                replay_pairs.append({
                    "tag": rk_tag,
                    "pair_id": p["pair_id"],
                    "domain": dom,
                    "pair_regime": p["pair_regime"],
                    "hidden_kind": p["hidden_kind"],
                    "goal_new": wa["goal_new"],
                    "demo3_max_diff_m": round(max(d_diffs), 5),
                    "attempt4_diff_m": round(att4_diff, 5),
                    "gap64": gap64,
                    "twin_a": {
                        "world_id": wa["world_id"],
                        "label": "Twin A (Ordinary)",
                        "attempt4_obs_path": po["att4_a"]["actor_path"],
                        "choice_3demo": wa_rec["orig64"]["keep_3demo_fit"],
                        "choice_overlap": wa_rec["orig64"]["overlap_or_regime_correction"],
                        "choice_refit": wa_rec["orig64"]["refit_4obs"],
                        "path_3demo_true": fa["true_rows_by_id"][c_3d_a]["actor_path"],
                        "path_overlap_true": fa["true_rows_by_id"][c_ov_a]["actor_path"],
                    },
                    "twin_b": {
                        "world_id": wb["world_id"],
                        "label": f"Twin B ({p['hidden_kind']})",
                        "attempt4_obs_path": po["att4_b"]["actor_path"],
                        "choice_3demo": wb_rec["orig64"]["keep_3demo_fit"],
                        "choice_overlap": wb_rec["orig64"]["overlap_or_regime_correction"],
                        "choice_refit": wb_rec["orig64"]["refit_4obs"],
                        "path_3demo_true": fb["true_rows_by_id"][c_3d_b]["actor_path"],
                        "path_overlap_true": fb["true_rows_by_id"][c_ov_b]["actor_path"],
                    },
                })

            if pidx % 6 == 0 or pidx == len(pairs):
                print(f"  completed {pidx}/{len(pairs)} twin pairs ({time.perf_counter()-t0:.1f}s)")

    per_action_fh.close()

    # Save per-world JSONL & replay data
    with (out_dir / "per_world_results.jsonl").open("w", encoding="utf-8") as fh:
        for r in per_world_rows:
            fh.write(json.dumps(r) + "\n")
    (out_dir / "replay_pairs_data.json").write_text(json.dumps({"pairs": replay_pairs}, indent=2), encoding="utf-8")

    # ---- Aggregate Summary & Twin-Pair-Level 95% Bootstrap CIs ----
    methods_all = ["keep_3demo_fit", "refit_4obs", "refit_4obs_plus_local", "overlap_or_regime_correction", "privileged_true_physics"]
    worlds_by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for w in per_world_rows:
        worlds_by_pair[w["pair_id"]].append(w)

    def _agg_worlds(sub_worlds: list[dict[str, Any]], cmd_key: str) -> dict[str, Any]:
        out = {}
        for m in methods_all:
            p_nom = [int(w[cmd_key][m]["first_choice_pass_nom"]) for w in sub_worlds]
            p_ver = [int(w[cmd_key][m]["first_choice_pass_verified"]) for w in sub_worlds]
            t8_v = [int(w[cmd_key][m]["top8_recall_verified"]) for w in sub_worlds]
            viol = [int(w[cmd_key][m]["first_choice_violation"]) for w in sub_worlds]
            probs = [float(w[cmd_key][m]["first_choice_pred_prob"]) for w in sub_worlds]
            brier = [float(w[cmd_key][m]["brier_continuous"]) for w in sub_worlds]
            end_e = [float(w[cmd_key][m]["sel_end_err_m"]) for w in sub_worlds]
            path_e = [float(w[cmd_key][m]["sel_path_rmse_m"]) for w in sub_worlds]
            cm = [int(w[cmd_key][m]["sel_contact_order_match"]) for w in sub_worlds]
            ums = [float(w[cmd_key][m]["update_ms"]) for w in sub_worlds]
            c1ms = [float(w[cmd_key][m]["cold_verify1_ms"]) for w in sub_worlds]
            out[m] = {
                "n_worlds": len(sub_worlds),
                "pass_nom_count": int(sum(p_nom)),
                "pass_nom_rate": round(float(np.mean(p_nom)), 4) if sub_worlds else 0.0,
                "pass_ver_count": int(sum(p_ver)),
                "pass_ver_rate": round(float(np.mean(p_ver)), 4) if sub_worlds else 0.0,
                "top8_ver_rate": round(float(np.mean(t8_v)), 4) if sub_worlds else 0.0,
                "violation_rate": round(float(np.mean(viol)), 4) if sub_worlds else 0.0,
                "brier_continuous": round(float(np.mean(brier)), 4) if sub_worlds else 0.0,
                "ece_5bin": compute_ece(probs, p_ver, n_bins=5),
                "sel_end_err_median_m": round(float(np.median(end_e)), 4) if sub_worlds else 0.0,
                "sel_path_rmse_median_m": round(float(np.median(path_e)), 4) if sub_worlds else 0.0,
                "sel_contact_order_rate": round(float(np.mean(cm)), 4) if sub_worlds else 0.0,
                "update_ms": _p50_p95(ums),
                "cold_verify1_ms": _p50_p95(c1ms),
            }
        return out

    def _pair_ci_subset(sub_pairs: list[dict[str, Any]], cmd_key: str, ma: str, mb: str) -> dict[str, Any]:
        pa, pb, wa_f, wb_f = [], [], [], []
        for pr in sub_pairs:
            tws = worlds_by_pair[pr["pair_id"]]
            fa = [int(w[cmd_key][ma]["first_choice_pass_verified"]) for w in tws]
            fb = [int(w[cmd_key][mb]["first_choice_pass_verified"]) for w in tws]
            pa.append(float(np.mean(fa)))
            pb.append(float(np.mean(fb)))
            wa_f.extend(fa)
            wb_f.extend(fb)
        return twin_pair_bootstrap_ci(pa, pb, wa_f, wb_f)

    inf_pairs = [p for p in pair_records if p["pair_regime"] == "informative_hidden"]
    inf_tt_pairs = [p for p in inf_pairs if p["domain"] == "tabletop"]
    inf_arm_pairs = [p for p in inf_pairs if p["domain"] == "arm"]
    av_pairs = [p for p in pair_records if p["pair_regime"] == "already_visible"]
    ord_pairs = [p for p in pair_records if p["pair_regime"] == "ordinary_pair"]
    uninf_pairs = [p for p in pair_records if p["pair_regime"] == "uninformative_fourth"]

    def _worlds_of(plist: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pids = {p["pair_id"] for p in plist}
        return [w for w in per_world_rows if w["pair_id"] in pids]

    inf_worlds = _worlds_of(inf_pairs)
    inf_feas64_worlds = [w for w in inf_worlds if w["orig64_dual_rate_feasible"]]
    inf_feas32_worlds = [w for w in inf_worlds if w["new32_dual_rate_feasible"]]

    # Aggregate twin-gap diagnostics
    def _gap_agg(plist: list[dict[str, Any]], gk: str) -> dict[str, Any]:
        if not plist:
            return {}
        return {
            "n_pairs": len(plist),
            "n_worlds": len(plist) * 2,
            "nom_feasible_worlds": int(sum(p[gk]["nom_feas_count"] for p in plist)),
            "dual_rate_feasible_worlds": int(sum(p[gk]["ver_feas_count"] for p in plist)),
            "mutually_incompatible_pairs": int(sum(p[gk]["mutually_incompatible"] for p in plist)),
            "mean_best_shared_ver_rate": round(float(np.mean([p[gk]["best_shared_ver_rate"] for p in plist])), 4),
            "mean_best_separate_ver_rate": round(float(np.mean([p[gk]["best_separate_ver_rate"] for p in plist])), 4),
            "mean_evidence_decision_gap": round(float(np.mean([p[gk]["evidence_decision_gap"] for p in plist])), 4),
            "zero_demo3_signal_pairs": int(sum(p["max_demo3_noiseless_diff_m"] < 1e-4 for p in plist)),
            "strong_attempt4_signal_pairs": int(sum(p["attempt4_noiseless_diff_m"] > 0.03 for p in plist)),
        }

    # Evidence-swap controls summary on informative_hidden worlds (n=48)
    ev_ctrl_summary = {}
    for ename in ("right_evidence", "twin_swapped_evidence", "duplicated_evidence", "absent_evidence", "changed_geometry_swap"):
        ev_ctrl_summary[ename] = {}
        for m in ("refit_4obs", "refit_4obs_plus_local", "overlap_or_regime_correction"):
            vals = [int(w["evidence_controls_64"][ename][m]) for w in inf_worlds]
            ev_ctrl_summary[ename][m] = {
                "ver_pass_count": int(sum(vals)),
                "n_worlds": len(vals),
                "ver_pass_rate": round(float(np.mean(vals)), 4),
            }

    # Matched wall-time budget on informative_hidden 64-pool
    matched_wall = {}
    for b_ms in (50.0, 200.0, 600.0):
        matched_wall[f"under_{int(b_ms)}ms"] = {}
        for m in ("keep_3demo_fit", "overlap_or_regime_correction", "refit_4obs", "refit_4obs_plus_local"):
            ok = [int(w["orig64"][m]["first_choice_pass_verified"] and w["orig64"][m]["update_ms"] <= b_ms) for w in inf_worlds]
            rd = [int(w["orig64"][m]["update_ms"] <= b_ms) for w in inf_worlds]
            matched_wall[f"under_{int(b_ms)}ms"][m] = {
                "ready_rate": round(float(np.mean(rd)), 4),
                "ver_pass_within_budget_count": int(sum(ok)),
                "ver_pass_within_budget_rate": round(float(np.mean(ok)), 4),
            }

    summary = {
        "schema_version": "track_b_v2_benchmark_summary_v1",
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "hardware": {"platform": platform.platform(), "processor": platform.processor()},
        "canonical_digests": {
            "public_manifest_sha256": pub_manifest["public_manifest_sha256"],
            "full_private_canonical_sha256": priv_manifest["full_private_canonical_sha256"],
            "evaluator_source_sha256": priv_manifest["evaluator_source_sha256"],
        },
        "twin_diagnostics_64": {
            "all_36_pairs": _gap_agg(pair_records, "gap64"),
            "informative_hidden_24_pairs": _gap_agg(inf_pairs, "gap64"),
            "informative_tabletop_12_pairs": _gap_agg(inf_tt_pairs, "gap64"),
            "informative_arm_12_pairs": _gap_agg(inf_arm_pairs, "gap64"),
            "already_visible_4_pairs": _gap_agg(av_pairs, "gap64"),
            "ordinary_4_pairs": _gap_agg(ord_pairs, "gap64"),
            "uninformative_fourth_4_pairs": _gap_agg(uninf_pairs, "gap64"),
        },
        "twin_diagnostics_32": {
            "all_36_pairs": _gap_agg(pair_records, "gap32"),
            "informative_hidden_24_pairs": _gap_agg(inf_pairs, "gap32"),
            "informative_tabletop_12_pairs": _gap_agg(inf_tt_pairs, "gap32"),
            "informative_arm_12_pairs": _gap_agg(inf_arm_pairs, "gap32"),
        },
        "orig64_all_72": _agg_worlds(per_world_rows, "orig64"),
        "orig64_informative_48": _agg_worlds(inf_worlds, "orig64"),
        "orig64_informative_feasible": _agg_worlds(inf_feas64_worlds, "orig64"),
        "orig64_informative_tabletop_24": _agg_worlds(_worlds_of(inf_tt_pairs), "orig64"),
        "orig64_informative_arm_24": _agg_worlds(_worlds_of(inf_arm_pairs), "orig64"),
        "orig64_already_visible_8": _agg_worlds(_worlds_of(av_pairs), "orig64"),
        "orig64_ordinary_controls_8": _agg_worlds(_worlds_of(ord_pairs), "orig64"),
        "orig64_uninformative_fourth_8": _agg_worlds(_worlds_of(uninf_pairs), "orig64"),
        "new32_all_72": _agg_worlds(per_world_rows, "new32"),
        "new32_informative_48": _agg_worlds(inf_worlds, "new32"),
        "new32_informative_feasible": _agg_worlds(inf_feas32_worlds, "new32"),
        "twin_pair_bootstrap_95ci": {
            "informative_24_orig64": {
                "refit4_vs_keep3": _pair_ci_subset(inf_pairs, "orig64", "refit_4obs", "keep_3demo_fit"),
                "local4_vs_keep3": _pair_ci_subset(inf_pairs, "orig64", "refit_4obs_plus_local", "keep_3demo_fit"),
                "overlap_vs_keep3": _pair_ci_subset(inf_pairs, "orig64", "overlap_or_regime_correction", "keep_3demo_fit"),
                "overlap_vs_refit4": _pair_ci_subset(inf_pairs, "orig64", "overlap_or_regime_correction", "refit_4obs"),
                "privileged_vs_overlap": _pair_ci_subset(inf_pairs, "orig64", "privileged_true_physics", "overlap_or_regime_correction"),
                "privileged_vs_local4": _pair_ci_subset(inf_pairs, "orig64", "privileged_true_physics", "refit_4obs_plus_local"),
                "privileged_vs_refit4": _pair_ci_subset(inf_pairs, "orig64", "privileged_true_physics", "refit_4obs"),
            },
            "informative_tabletop_12_orig64": {
                "overlap_vs_keep3": _pair_ci_subset(inf_tt_pairs, "orig64", "overlap_or_regime_correction", "keep_3demo_fit"),
                "privileged_vs_overlap": _pair_ci_subset(inf_tt_pairs, "orig64", "privileged_true_physics", "overlap_or_regime_correction"),
                "privileged_vs_refit4": _pair_ci_subset(inf_tt_pairs, "orig64", "privileged_true_physics", "refit_4obs"),
            },
            "informative_arm_12_orig64": {
                "overlap_vs_keep3": _pair_ci_subset(inf_arm_pairs, "orig64", "overlap_or_regime_correction", "keep_3demo_fit"),
                "privileged_vs_overlap": _pair_ci_subset(inf_arm_pairs, "orig64", "privileged_true_physics", "overlap_or_regime_correction"),
                "privileged_vs_refit4": _pair_ci_subset(inf_arm_pairs, "orig64", "privileged_true_physics", "refit_4obs"),
            },
            "informative_24_new32": {
                "overlap_vs_keep3": _pair_ci_subset(inf_pairs, "new32", "overlap_or_regime_correction", "keep_3demo_fit"),
                "privileged_vs_overlap": _pair_ci_subset(inf_pairs, "new32", "privileged_true_physics", "overlap_or_regime_correction"),
                "privileged_vs_refit4": _pair_ci_subset(inf_pairs, "new32", "privileged_true_physics", "refit_4obs"),
            },
            "ordinary_4_orig64": {
                "overlap_vs_keep3": _pair_ci_subset(ord_pairs, "orig64", "overlap_or_regime_correction", "keep_3demo_fit"),
                "refit4_vs_keep3": _pair_ci_subset(ord_pairs, "orig64", "refit_4obs", "keep_3demo_fit"),
            },
        },
        "evidence_controls_informative_48_orig64": ev_ctrl_summary,
        "matched_wall_time_informative_48": matched_wall,
        "cold_vs_warm_timing_ms": {
            "cold_3demo_build_ms": _p50_p95([w["orig64"]["keep_3demo_fit"]["cold_3demo_build_ms"] for w in per_world_rows]),
            "warm_batch64_ms": _p50_p95([w["orig64"]["keep_3demo_fit"]["warm_batch64_ms"] for w in per_world_rows]),
            "cold_dual_rate_verify1_ms": _p50_p95([w["orig64"]["overlap_or_regime_correction"]["cold_verify1_ms"] for w in per_world_rows]),
            "cold_dual_rate_verify8_ms": _p50_p95([w["orig64"]["overlap_or_regime_correction"]["cold_verify8_ms"] for w in per_world_rows]),
        },
        "pair_records": pair_records,
    }
    (out_dir / "v2_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Track B v2] Completed 36 pairs (72 worlds) in {summary['elapsed_total_s']}s!")

    # Crisp executive printout
    print("\n=== TRACK B v2 TWIN DIAGNOSTICS (INFORMATIVE 24 PAIRS = 48 WORLDS) ===")
    print("  orig64:", summary["twin_diagnostics_64"]["informative_hidden_24_pairs"])
    print("  new32 :", summary["twin_diagnostics_32"]["informative_hidden_24_pairs"])
    for lbl, blk in [
        ("INFORMATIVE 48 WORLDS (orig64)", summary["orig64_informative_48"]),
        ("INFORMATIVE TABLETOP 24 (orig64)", summary["orig64_informative_tabletop_24"]),
        ("INFORMATIVE ARM 24 (orig64)", summary["orig64_informative_arm_24"]),
        ("INFORMATIVE 48 WORLDS (new32)", summary["new32_informative_48"]),
        ("ORDINARY CONTROLS 8 (orig64)", summary["orig64_ordinary_controls_8"]),
        ("UNINFORMATIVE 4TH 8 (orig64)", summary["orig64_uninformative_fourth_8"]),
    ]:
        print(f"\n  [{lbl}]")
        for m, st in blk.items():
            print(f"    {m:30s}: ver={st['pass_ver_count']:2d}/{st['n_worlds']} ({st['pass_ver_rate']*100:5.1f}%) "
                  f"nom={st['pass_nom_count']:2d}/{st['n_worlds']} top8={st['top8_ver_rate']*100:5.1f}% "
                  f"brier={st['brier_continuous']:.3f} ece={st['ece_5bin']:.3f} end={st['sel_end_err_median_m']*100:5.1f}cm p50={st['update_ms']['p50']:6.1f}ms")
    print("\n  [Twin-Pair 95% CIs (Informative 24 Pairs, orig64)]:")
    for k, v in summary["twin_pair_bootstrap_95ci"]["informative_24_orig64"].items():
        print(f"    {k:26s}: {v['delta']*100:+5.1f} pp [{v['ci95_lo']*100:+5.1f}, {v['ci95_hi']*100:+5.1f}] (+{v['newly_solved_worlds']}/-{v['newly_broken_worlds']})")
    print("\n  [Evidence Controls (Informative 48, orig64)]:")
    for ename, emap in ev_ctrl_summary.items():
        print(f"    {ename:24s}: refit4={emap['refit_4obs']['ver_pass_count']}/48  local4={emap['refit_4obs_plus_local']['ver_pass_count']}/48  overlap={emap['overlap_or_regime_correction']['ver_pass_count']}/48")


if __name__ == "__main__":
    main()
