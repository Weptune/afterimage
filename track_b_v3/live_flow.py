"""Unified Live, Reusable Afterimage Revision Flow (Arm + Tabletop).

Runs paired identical-looking scenes (Twin A vs Twin B) through ONE public-facing lifecycle:
  1. load_pair(scenario_key)   -> Live 3-demo fit & 64 nominal forecasts (both twins identical!)
  2. run_experiment()          -> Live execution of shared 4th test action + live revision
                                  (spatial overlap on tabletop; fast coarse-to-fine motor limit + reuse on arm)
  3. retarget_or_select(...)   -> Live rescoring for ANY user-chosen target goal or custom action A000..A063
  4. verify_action(...)        -> Live independent dual-rate native verification (120/240 Hz or 250/500 Hz)
                                  bound strictly to (action_id, action, world_revision, goal).

Epistemic boundaries are strictly preserved in every payload:
  - observed != nominal_3demo_forecast != inferred_parameters != revised_forecast != simulator_dual_rate_verification
  - Never labels a native replay with estimated parameters as proof of the real world!
  - Explicitly reports inability to identify an effect when observations do not diverge above noise!
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
import uuid
from typing import Any

import numpy as np

from track_b.evaluator import score_trajectory_on_goal
from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch, fit_extended
from track_b_v2.evaluator import PrivilegedGraderV2
from track_b_v2.generator import build_frozen_v2_manifest
from track_b_v2.rivals import rank_with_calibration

from .predictors import (
    apply_tabletop_spatial_correction_v3,
    bind_selection_for_verification,
    fit_arm_motor_limit_fast,
    revise_arm_pool_with_reuse,
    simulate_arm_batch_isolated_capped,
    verify_bound_selection,
)


def _curate_live_scenarios() -> dict[str, dict[str, Any]]:
    """Select 5 live twin scenarios from the frozen v2 manifest (no pre-recorded answers — specs only!)."""
    _, priv = build_frozen_v2_manifest()
    pairs = priv["pairs"]

    def _find(dom: str, reg: str, hkind: str | None = None, idx: int = 0) -> dict[str, Any]:
        cands = [p for p in pairs if p["domain"] == dom and p["pair_regime"] == reg and (hkind is None or p["hidden_kind"] == hkind)]
        return cands[min(idx, len(cands) - 1)]

    return {
        "tabletop_rough_patch": {
            "title": "[v2 Simulation] Tabletop · Hidden Rough Patch (Informative Twin Pair)",
            "subtitle": "v2 simulated twin pair: two visually identical tables. Demos 1–3 stay in the smooth left lane; Test 4 crosses the right lane and exposes hidden drag.",
            "category": "informative",
            "source_suite": "v2_simulation",
            "pair": _find("tabletop", "informative_hidden", "localized_rough_patch", 0),
        },
        "arm_slipping_belt": {
            "title": "[v2 Simulation] Articulated Arm · Hidden Motor Torque Limit (Informative Twin Pair)",
            "subtitle": "v2 simulated twin pair: two identical 3-DOF arms. Gentle demos 1–3 stay below threshold; fast Test 4 exposes torque clipping and changes the optimal reach.",
            "category": "informative",
            "source_suite": "v2_simulation",
            "pair": _find("arm", "informative_hidden", "slipping_belt_threshold", 0),
        },
        "tabletop_crosswind_failure": {
            "title": "[v2 Simulation] Tabletop · Hidden Crosswind (Preserved Hard / Failure Case)",
            "subtitle": "v2 simulated twin pair (preserved failure): lateral crosswind shifts trajectories and can cause non-neural local correction to miss.",
            "category": "preserved_failure",
            "source_suite": "v2_simulation",
            "pair": _find("tabletop", "informative_hidden", "localized_crosswind_patch", 1),
        },
        "tabletop_inconclusive": {
            "title": "[v2 Simulation] Tabletop · Unobservable Patch (Inconclusive Observation)",
            "subtitle": "v2 simulated twin pair (inconclusive): Test 4 misses the hidden corner patch; Afterimage reports insufficient evidence rather than hallucinating an effect.",
            "category": "inconclusive",
            "source_suite": "v2_simulation",
            "pair": _find("tabletop", "uninformative_fourth", None, 0),
        },
        "arm_inconclusive": {
            "title": "[v2 Simulation] Articulated Arm · Gentle Test 4 (Inconclusive Observation)",
            "subtitle": "v2 simulated twin pair (inconclusive): Test 4 stays below the motor threshold; scenes remain indistinguishable and Afterimage abstains.",
            "category": "inconclusive",
            "source_suite": "v2_simulation",
            "pair": _find("arm", "uninformative_fourth", None, 0),
        },
    }


def _goal_hash(goal: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(goal, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]


class LiveRevisionSession:
    """Stateful live revision session executing real Rapier 3D and MuJoCo 3.17.0 simulations on demand."""

    def __init__(self, session_id: str | None = None) -> None:
        self.session_id = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        self._scenarios = _curate_live_scenarios()
        self._rapier = RapierTabletopBridge()
        self._active: dict[str, Any] | None = None
        self._state_version = 0

    def close(self) -> None:
        self._rapier.close()

    def list_scenarios(self) -> list[dict[str, Any]]:
        return [
            {
                "key": k,
                "title": v["title"],
                "subtitle": v["subtitle"],
                "category": v["category"],
                "domain": v["pair"]["domain"],
                "pair_id": v["pair"]["pair_id"],
            }
            for k, v in self._scenarios.items()
        ]

    def load_pair(self, scenario_key: str) -> dict[str, Any]:
        """Step 1: Load two identical-looking twin scenes, run live 3-demo fit & 64 nominal forecasts."""
        if scenario_key not in self._scenarios:
            raise KeyError(f"Unknown scenario: {scenario_key}")
        sc = self._scenarios[scenario_key]
        pair = sc["pair"]
        dom = pair["domain"]
        rp = self._rapier if dom == "tabletop" else None
        wa, wb = pair["twins"]
        ga = PrivilegedGraderV2(wa, rapier=rp)
        gb = PrivilegedGraderV2(wb, rapier=rp)

        t0 = time.perf_counter()
        # Observe 3 initial demos live in Twin A and Twin B
        demos_a = [ga.observe_action(d, f"demo_{i}", i + 1) for i, d in enumerate(wa["demo_actions"])]
        demos_b = [gb.observe_action(d, f"demo_{i}", i + 1) for i, d in enumerate(wb["demo_actions"])]

        acts64 = wa["actions_64"]
        aids64 = [f"A{i:03d}" for i in range(len(acts64))]
        goal_new = copy.deepcopy(wa["goal_new"])

        # Fit 3-demo nominal model LIVE (identical priors for Twin A & Twin B when demos match!)
        twins_state: dict[str, Any] = {}
        for slot, w, grader, demos in (("twin_a", wa, ga, demos_a), ("twin_b", wb, gb, demos_b)):
            nom = copy.deepcopy(w["nominal_world"])
            fit3 = fit_extended(dom, nom, demos, rapier=rp)
            if dom == "tabletop":
                pre64, _ = _sim_batch(dom, fit3["world"], acts64, rp)
            else:
                pre64 = simulate_arm_batch_isolated_capped(fit3["world"], acts64, torque_limit_nm=24.0)
            rk_old = rank_with_calibration(dom, pre64, aids64, goal_new)
            twins_state[slot] = {
                "world_spec": w,
                "grader": grader,
                "nominal_world": nom,
                "fitted_3demo_world": fit3["world"],
                "fit3_params": fit3["params"],
                "fit3_rmse_m": fit3["fit_rmse_m"],
                "demos_observed": demos,
                "pre64": pre64,
                "revised64": None,
                "revised_uncs": None,
                "attempt4_observed": None,
                "inferred": None,
                "revision_meta": None,
                "rank_old": rk_old,
                "rank_new": None,
            }

        load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._state_version += 1
        self._active = {
            "scenario_key": scenario_key,
            "scenario_meta": {k: sc[k] for k in ("title", "subtitle", "category", "source_suite")},
            "domain": dom,
            "pair": pair,
            "actions_64": acts64,
            "action_ids": aids64,
            "current_goal": goal_new,
            "selected_action_id": None,  # None == authoritative Auto mode
            "experiment_run": False,
            "twins": twins_state,
        }
        return self._serialize_state(extra={"live_load_ms": load_ms})

    def run_experiment(self) -> dict[str, Any]:
        """Step 2: Run the shared 4th test action live on BOTH twins and revise all 64 futures!"""
        if self._active is None:
            raise RuntimeError("No active pair loaded; call load_pair() first.")
        st = self._active
        dom = st["domain"]
        rp = self._rapier if dom == "tabletop" else None
        acts64 = st["actions_64"]
        aids64 = st["action_ids"]
        goal = st["current_goal"]

        for slot in ("twin_a", "twin_b"):
            ts = st["twins"][slot]
            w = ts["world_spec"]
            grader: PrivilegedGraderV2 = ts["grader"]
            att4 = grader.observe_action(w["shared_attempt_action"], "shared_attempt", 99)
            ts["attempt4_observed"] = att4

            t_rev = time.perf_counter()
            if dom == "tabletop":
                obs4 = ts["demos_observed"] + [att4]
                obs4_base, _ = _sim_batch(dom, ts["fitted_3demo_world"], [o["action"] for o in obs4], rp)
                corr = apply_tabletop_spatial_correction_v3(
                    ts["nominal_world"], ts["pre64"], acts64, obs4, obs4_base
                )
                ts["revised64"] = corr["rows"]
                ts["revised_uncs"] = corr["uncertainties"]
                ts["inferred"] = {
                    "epistemic_label": "inferred_from_observations",
                    "estimator": "spatial_trajectory_overlap_v3",
                    "effect_detected": corr["effect_detected"],
                    "status_message": (
                        f"Localized physical divergence detected ({corr['max_obs_end_err_m']*100:.1f} cm on Test 4); "
                        f"revised {len(corr['changed_indices'])}/64 overlapping futures (contacts marked uncertain until verified)."
                        if corr["effect_detected"] else
                        f"Insufficient evidence ({corr['max_obs_end_err_m']*100:.1f} cm residual within noise): cannot distinguish from nominal physics."
                    ),
                    "max_obs_residual_m": corr["max_obs_end_err_m"],
                }
                ts["revision_meta"] = {
                    "changed_indices": corr["changed_indices"],
                    "reused_count": corr["reused_count"],
                    "resimulated_count": corr["resimulated_count"],
                    "revision_ms": round((time.perf_counter() - t_rev) * 1000.0, 2),
                }
            else:
                fit_lim = fit_arm_motor_limit_fast(ts["fitted_3demo_world"], att4)
                cap = fit_lim["torque_limit_nm"]
                rev = revise_arm_pool_with_reuse(ts["fitted_3demo_world"], acts64, ts["pre64"], cap)
                ts["revised64"] = rev["rows"]
                ts["revised_uncs"] = [max(0.018, fit_lim["final_rms_m"] * 1.4)] * len(acts64)
                ts["inferred"] = {
                    "epistemic_label": "inferred_from_observations",
                    "estimator": "fast_coarse_to_fine_common_motor_limit_isolated",
                    "effect_detected": fit_lim["effect_detected"],
                    "fitted_torque_limit_nm": cap,
                    "initial_rms_m": fit_lim["initial_rms_m"],
                    "final_rms_m": fit_lim["final_rms_m"],
                    "fit_sims": fit_lim["fit_sims"],
                    "status_message": (
                        f"High-torque divergence detected ({fit_lim['initial_rms_m']*100:.1f} cm -> {fit_lim['final_rms_m']*100:.1f} cm RMS); "
                        f"inferred common torque cap {cap:.1f} N·m in {fit_lim['fit_sims']} probes, re-simulating {rev['resimulated_count']}/64 high-torque futures and reusing {rev['reused_count']}/64."
                        if fit_lim["effect_detected"] else
                        f"Insufficient evidence ({fit_lim['initial_rms_m']*100:.1f} cm RMS within noise): cannot distinguish from nominal actuator."
                    ),
                }
                ts["revision_meta"] = {
                    "changed_indices": rev["changed_indices"],
                    "reused_count": rev["reused_count"],
                    "resimulated_count": rev["resimulated_count"],
                    "revision_ms": round((time.perf_counter() - t_rev) * 1000.0, 2),
                }

            ts["rank_new"] = rank_with_calibration(dom, ts["revised64"], aids64, goal, ts["revised_uncs"])

        st["experiment_run"] = True
        self._state_version += 1
        return self._serialize_state()

    def retarget_or_select(
        self,
        *,
        target_coords: list[float] | None = None,
        radius_m: float | None = None,
        selected_action_id: str | None = "__KEEP__",
    ) -> dict[str, Any]:
        """Step 3: Live goal change or user candidate selection — preserves authoritative selection unless explicitly changed."""
        if self._active is None:
            raise RuntimeError("No active pair loaded; call load_pair() first.")
        st = self._active
        dom = st["domain"]
        aids64 = st["action_ids"]
        t0 = time.perf_counter()

        if selected_action_id != "__KEEP__":
            if selected_action_id is not None and selected_action_id != "":
                if selected_action_id not in aids64:
                    raise ValueError(f"Unknown selected_action_id: {selected_action_id}")
                st["selected_action_id"] = str(selected_action_id)
            else:
                st["selected_action_id"] = None

        if target_coords is not None:
            if dom == "tabletop":
                st["current_goal"]["target_xz"] = [round(float(target_coords[0]), 3), round(float(target_coords[1]), 3)]
            else:
                st["current_goal"]["target_xyz"] = [round(float(c), 3) for c in target_coords[:3]]
        if radius_m is not None:
            st["current_goal"]["radius_m"] = round(float(np.clip(radius_m, 0.05, 1.2)), 3)

        goal = st["current_goal"]
        for slot in ("twin_a", "twin_b"):
            ts = st["twins"][slot]
            ts["rank_old"] = rank_with_calibration(dom, ts["pre64"], aids64, goal)
            if ts["revised64"] is not None:
                ts["rank_new"] = rank_with_calibration(dom, ts["revised64"], aids64, goal, ts["revised_uncs"])

        self._state_version += 1
        rescore_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self._serialize_state(extra={"live_rescore_ms": rescore_ms})

    def verify_action(
        self,
        twin_slot: str,
        action_id: str | None = None,
        *,
        expected_state_version: int | None = None,
        expected_pair_id: str | None = None,
        expected_goal_hash: str | None = None,
        expected_experiment_run: bool | None = None,
    ) -> dict[str, Any]:
        """Step 4: Live independent dual-rate native verification strictly bound to session, state_version, pair, twin, goal, evidence & action."""
        if self._active is None:
            raise RuntimeError("No active pair loaded.")
        if twin_slot not in ("twin_a", "twin_b"):
            raise ValueError(f"Invalid twin_slot: {twin_slot}")
        st = self._active
        cur_gh = _goal_hash(st["current_goal"])
        if expected_state_version is not None and int(expected_state_version) != self._state_version:
            raise ValueError(f"Stale state_version {expected_state_version} != current {self._state_version}")
        if expected_pair_id is not None and str(expected_pair_id) != st["pair"]["pair_id"]:
            raise ValueError(f"Stale pair_id {expected_pair_id} != current {st['pair']['pair_id']}")
        if expected_goal_hash is not None and str(expected_goal_hash) != cur_gh:
            raise ValueError(f"Stale goal_hash {expected_goal_hash} != current {cur_gh}")
        if expected_experiment_run is not None and bool(expected_experiment_run) != bool(st["experiment_run"]):
            raise ValueError("Stale experiment evidence state!")

        aids64 = st["action_ids"]
        ts = st["twins"][twin_slot]
        # Authoritative selection: explicit user selection if active, otherwise current slot's recommended action!
        auth_auto = (ts["rank_new"] or ts["rank_old"])["first_choice_id"]
        authoritative_id = st["selected_action_id"] or auth_auto
        if action_id is not None and action_id != "" and action_id != authoritative_id:
            raise ValueError(f"Action mismatch: requested {action_id} != authoritative selection {authoritative_id}")
        aid = authoritative_id
        if aid not in aids64:
            raise ValueError(f"Unknown action_id: {aid}")
        idx = aids64.index(aid)
        action = st["actions_64"][idx]
        rev_id = ts["nominal_world"]["revision"]
        goal = st["current_goal"]
        map64 = dict(zip(aids64, st["actions_64"]))

        ticket = bind_selection_for_verification(aid, action, rev_id, goal)
        ver = verify_bound_selection(
            ticket,
            rev_id,
            map64,
            lambda a_id, a, g: ts["grader"].grade_committed_action(a_id, a, g, verify_dual_rate=True),
        )
        old_row = ts["pre64"][idx]
        rev_row = ts["revised64"][idx] if ts["revised64"] is not None else old_row
        return {
            "session_id": self.session_id,
            "state_version": self._state_version,
            "pair_id": st["pair"]["pair_id"],
            "twin_slot": twin_slot,
            "world_revision": rev_id,
            "goal_hash": cur_gh,
            "experiment_run": bool(st["experiment_run"]),
            "action_id": aid,
            "action": action,
            "epistemic_label": "simulated_hidden_world_dual_rate_grade",
            "disclaimer": (
                "SIMULATED HIDDEN-WORLD GRADE (2x native rate: 120/240 Hz or 250/500 Hz in the hidden v2 twin simulator). "
                "Distinct from what is possible on an imported real-world scene with unknown parameters — a simulated test "
                "of an estimated model cannot prove how a physical object will move."
            ),
            "pass_nom": ver["pass_nom"],
            "pass_verified": ver["pass_verified"],
            "rate_agreed": ver["rate_agreed"],
            "endpoint_dist_m": ver["score"]["endpoint_dist_m"],
            "violation": ver["score"]["violation"],
            "cold_verify_ms": ver["cold_verify_ms"],
            "true_path": ver["true_row"]["actor_path"],
            "old_pred_path": old_row["actor_path"],
            "revised_pred_path": rev_row["actor_path"],
            "contacts_uncertain_in_forecast": bool(rev_row.get("contacts_uncertain", False)),
        }

    def _serialize_state(self, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self._active is not None
        st = self._active
        dom = st["domain"]
        aids = st["action_ids"]
        goal = st["current_goal"]
        selected_action_id = st["selected_action_id"]

        twins_out = {}
        for slot in ("twin_a", "twin_b"):
            ts = st["twins"][slot]
            rk_old = ts["rank_old"]
            rk_new = ts["rank_new"]
            old_id = rk_old["first_choice_id"]
            old_idx = rk_old["first_choice_idx"]
            new_id = rk_new["first_choice_id"] if rk_new else old_id
            new_idx = rk_new["first_choice_idx"] if rk_new else old_idx
            focus_id = selected_action_id if (selected_action_id in aids) else new_id
            focus_idx = aids.index(focus_id)

            pre_f = ts["pre64"][focus_idx]
            rev_f = ts["revised64"][focus_idx] if ts["revised64"] is not None else pre_f
            sc_old_on_old = score_trajectory_on_goal(dom, ts["pre64"][old_idx], goal)
            sc_rev_on_old = score_trajectory_on_goal(dom, (ts["revised64"] or ts["pre64"])[old_idx], goal)
            sc_rev_on_new = score_trajectory_on_goal(dom, (ts["revised64"] or ts["pre64"])[new_idx], goal)

            # Lightweight summary of all 64 futures (endpoints + changed flag + top candidates)
            changed_set = set(ts["revision_meta"]["changed_indices"]) if ts["revision_meta"] else set()
            futures_64 = []
            for i, aid in enumerate(aids):
                r_pre = ts["pre64"][i]
                r_rev = ts["revised64"][i] if ts["revised64"] is not None else r_pre
                futures_64.append({
                    "id": aid,
                    "changed": i in changed_set,
                    "old_end": r_pre["end_pos"],
                    "rev_end": r_rev["end_pos"],
                    "contacts_uncertain": bool(r_rev.get("contacts_uncertain", False)),
                    "rev_forbidden_hit": bool(r_rev.get("forbidden_hit", False)),
                })

            twins_out[slot] = {
                "world_id": ts["nominal_world"]["world_id"],
                "world_revision": ts["nominal_world"]["revision"],
                "public_label": "Scene A (Visually Identical)" if slot == "twin_a" else "Scene B (Visually Identical)",
                "observations": {
                    "epistemic_label": "observed",
                    "demos_paths": [d["actor_path"] for d in ts["demos_observed"]],
                    "attempt4_path": ts["attempt4_observed"]["actor_path"] if ts["attempt4_observed"] else None,
                },
                "nominal_3demo_forecast": {
                    "epistemic_label": "nominal_3demo_forecast",
                    "fit3_rmse_m": ts["fit3_rmse_m"],
                    "old_first_choice_id": old_id,
                    "old_first_choice_path": ts["pre64"][old_idx]["actor_path"],
                    "old_first_choice_dist_m": sc_old_on_old["endpoint_dist_m"],
                },
                "inferred_parameters": ts["inferred"],
                "revision_summary": ts["revision_meta"],
                "cached_score_changes": {
                    "choice_changed": bool(rk_new is not None and new_id != old_id),
                    "old_choice_id": old_id,
                    "old_choice_dist_after_revision_m": sc_rev_on_old["endpoint_dist_m"],
                    "old_choice_pass_after_revision": sc_rev_on_old["pass"],
                    "new_choice_id": new_id,
                    "new_choice_dist_m": sc_rev_on_new["endpoint_dist_m"],
                    "new_choice_pred_pass": sc_rev_on_new["pass"],
                    "new_choice_pred_prob": rk_new["first_choice_pred_prob"] if rk_new else rk_old["first_choice_pred_prob"],
                    "new_choice_path": (ts["revised64"] or ts["pre64"])[new_idx]["actor_path"],
                    "why_changed": (
                        f"After revising forecasts, old choice {old_id} drifted to {sc_rev_on_old['endpoint_dist_m']*100:.1f} cm "
                        f"({'FAIL' if not sc_rev_on_old['pass'] else 'PASS'}); switched to {new_id} ({sc_rev_on_new['endpoint_dist_m']*100:.1f} cm)."
                        if (rk_new is not None and new_id != old_id) else
                        f"Retained {old_id} ({sc_rev_on_new['endpoint_dist_m']*100:.1f} cm predicted)."
                    ),
                },
                "focused_candidate": {
                    "action_id": focus_id,
                    "action": st["actions_64"][focus_idx],
                    "old_path": pre_f["actor_path"],
                    "revised_path": rev_f["actor_path"],
                    "contacts_uncertain": bool(rev_f.get("contacts_uncertain", False)),
                    "contact_prediction_status": rev_f.get("contact_prediction_status", "nominal_unchanged"),
                    "forbidden_hit_revised": bool(rev_f.get("forbidden_hit", False)),
                },
                "futures_64": futures_64,
            }

        return {
            "session_id": self.session_id,
            "state_version": self._state_version,
            "pair_id": st["pair"]["pair_id"],
            "goal_hash": _goal_hash(goal),
            "selected_action_id": selected_action_id,
            "scenario_key": st["scenario_key"],
            "scenario_meta": st["scenario_meta"],
            "domain": dom,
            "experiment_run": st["experiment_run"],
            "current_goal": goal,
            "nominal_geometry": {
                "items": st["twins"]["twin_a"]["nominal_world"].get("items", []),
                "obstacle": st["twins"]["twin_a"]["nominal_world"].get("obstacle"),
                "forbidden_zone": st["twins"]["twin_a"]["nominal_world"].get("forbidden_zone"),
            },
            "action_ids": aids,
            "twins": twins_out,
            **(extra or {}),
        }
