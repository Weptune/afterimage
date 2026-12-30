"""Two complete, concrete Track B worked examples built FIRST before scaling to the full benchmark:

Example 1 (Tabletop — Rapier 3D):
  - Case 1A: Localized rough strip (observation reveals strip -> changes optimal action for new goal!)
  - Case 1B: Matched ordinary surface (same layout/goal, no strip -> evidence should not harm!)
  - Case 1C: Ambiguous unobservable strip (strip lies outside observed footprint -> observation cannot reveal it!)
  Shows: original prediction, observed attempt, updated prediction for a different command,
  old & new first choices for the new goal, and withheld evaluator outcome (preserving failures!).

Example 2 (Articulated Arm — MuJoCo 3.17.0):
  - Unfamiliar drive effect (motor cross-coupling + hidden joint spring, AND actuation delay comparison)
  Shows the exact same pre-commit -> observe -> update -> new-goal decision trace.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .evaluator import HiddenWorldEvaluator, score_trajectory_on_goal, trajectory_errors
from .manifest import build_arm_world_spec, build_tabletop_world_spec
from .rapier_client import RapierTabletopBridge
from .rivals import (
    _sim_batch,
    apply_local_residual_correction,
    fit_extended,
    rank_candidates_for_goal,
)


def run_one_worked_example(
    spec: dict[str, Any],
    *,
    label: str,
    rapier: RapierTabletopBridge | None = None,
) -> dict[str, Any]:
    ev = HiddenWorldEvaluator(spec, pool_size=64, rapier=rapier)
    pub = ev.get_public_bundle()
    domain = pub["domain"]
    nom_world = pub["nominal_world"]
    actions = pub["action_pool"]
    aids = pub["action_ids"]

    # 1. Pre-evidence nominal forecast committed BEFORE revealing shared attempt
    nom_rows, _ = _sim_batch(domain, nom_world, actions, rapier)
    ev.commit_pre_evidence_forecasts("worked_example", {aid: r for aid, r in zip(aids, nom_rows)})

    # 2. Reveal ONE shared measured attempt (selected without consulting hidden outcomes)
    attempt_obs = ev.reveal_shared_attempt()
    all_obs = pub["demos"] + [attempt_obs]

    # 3. Update world estimate (extended refit + retry-style local correction) BEFORE seeing new goal
    fit_res = fit_extended(domain, nom_world, all_obs, rapier)
    fit_rows, _ = _sim_batch(domain, fit_res["world"], actions, rapier)
    corr_rows, uncs = apply_local_residual_correction(domain, fit_rows, actions, all_obs, fit_res["per_obs_rows"])

    # 4. Now reveal DIFFERENT world-frame goal + genuinely new commands
    rev = ev.reveal_new_goal_and_commands()
    new_goal = rev["new_goal"]
    new_cmd = rev["new_commands"][0]
    new_cmd_id = rev["new_command_ids"][0]

    # Original vs updated prediction for a DIFFERENT (genuinely new) command!
    orig_new_cmd_pred = _sim_batch(domain, nom_world, [new_cmd], rapier)[0][0]
    fit_new_cmd_pred = _sim_batch(domain, fit_res["world"], [new_cmd], rapier)[0][0]
    upd_new_cmd_pred = apply_local_residual_correction(domain, [fit_new_cmd_pred], [new_cmd], all_obs, fit_res["per_obs_rows"])[0][0]
    true_new_cmd = ev.grade_candidate(new_cmd_id, new_cmd, new_goal, verify_dual_rate=True)

    # Old first choice (no_update) vs new first choices (extended refit & retry+local) for the new goal
    old_rank = rank_candidates_for_goal(domain, nom_rows, aids, new_goal)
    fit_rank = rank_candidates_for_goal(domain, fit_rows, aids, new_goal)
    upd_rank = rank_candidates_for_goal(domain, corr_rows, aids, new_goal, uncertainties=uncs)

    old_grade = ev.grade_candidate(old_rank["first_choice_id"], actions[old_rank["first_choice_idx"]], new_goal, verify_dual_rate=True)
    fit_grade = ev.grade_candidate(fit_rank["first_choice_id"], actions[fit_rank["first_choice_idx"]], new_goal, verify_dual_rate=True)
    upd_grade = ev.grade_candidate(upd_rank["first_choice_id"], actions[upd_rank["first_choice_idx"]], new_goal, verify_dual_rate=True)
    oracle = ev.compute_pool_oracle(new_goal)

    # Also check initial goal vs new goal on old choice (demonstrates reaching one goal while missing another!)
    old_on_init = ev.grade_candidate(old_rank["first_choice_id"], actions[old_rank["first_choice_idx"]], pub["initial_goal"], verify_dual_rate=False)

    return {
        "example_label": label,
        "world_id": spec["world_id"],
        "domain": domain,
        "geometry_family": spec["geometry_family"],
        "mechanism_family": spec["mechanism_family"],
        "observably_distinguishable": spec["observably_distinguishable"],
        "new_goal": new_goal,
        "pool_oracle_solvable": oracle["solvable"],
        "pool_oracle_passing_count": oracle["passing_count"],
        "observed_attempt": {
            "epistemic_label": "observed",
            "action": attempt_obs["action"],
            "observed_end_pos": attempt_obs["end_pos"],
            "nominal_pred_end_pos": _sim_batch(domain, nom_world, [attempt_obs["action"]], rapier)[0][0]["end_pos"],
            "observed_path": attempt_obs["actor_path"],
        },
        "fitted_model": {
            "epistemic_label": "inferred",
            "params": fit_res["params"],
            "fit_rmse_m": fit_res["fit_rmse_m"],
            "sims_used": fit_res["sims_used"],
        },
        "different_command_prediction": {
            "command_id": new_cmd_id,
            "command": new_cmd,
            "original_pred_err": trajectory_errors(orig_new_cmd_pred, true_new_cmd["true_row"]),
            "updated_pred_err": trajectory_errors(upd_new_cmd_pred, true_new_cmd["true_row"]),
            "original_path": orig_new_cmd_pred["actor_path"],
            "updated_path": upd_new_cmd_pred["actor_path"],
            "evaluator_true_path": true_new_cmd["true_row"]["actor_path"],
        },
        "first_choice_comparison": {
            "old_choice_no_update": {
                "action_id": old_rank["first_choice_id"],
                "action": actions[old_rank["first_choice_idx"]],
                "pred_pass": old_rank["first_choice_pred_pass"],
                "evaluator_pass_verified": old_grade["pass_verified"],
                "evaluator_endpoint_dist_m": old_grade["score"]["endpoint_dist_m"],
                "evaluator_initial_goal_pass": old_on_init["pass_nom"],
                "pred_path": nom_rows[old_rank["first_choice_idx"]]["actor_path"],
                "true_path": old_grade["true_row"]["actor_path"],
            },
            "new_choice_fresh_refit": {
                "action_id": fit_rank["first_choice_id"],
                "action": actions[fit_rank["first_choice_idx"]],
                "pred_pass": fit_rank["first_choice_pred_pass"],
                "evaluator_pass_verified": fit_grade["pass_verified"],
                "evaluator_endpoint_dist_m": fit_grade["score"]["endpoint_dist_m"],
                "pred_path": fit_rows[fit_rank["first_choice_idx"]]["actor_path"],
                "true_path": fit_grade["true_row"]["actor_path"],
            },
            "new_choice_retry_local": {
                "action_id": upd_rank["first_choice_id"],
                "action": actions[upd_rank["first_choice_idx"]],
                "pred_pass": upd_rank["first_choice_pred_pass"],
                "evaluator_pass_verified": upd_grade["pass_verified"],
                "evaluator_endpoint_dist_m": upd_grade["score"]["endpoint_dist_m"],
                "choice_changed": upd_rank["first_choice_id"] != old_rank["first_choice_id"],
                "pred_path": corr_rows[upd_rank["first_choice_idx"]]["actor_path"],
                "true_path": upd_grade["true_row"]["actor_path"],
            },
        },
    }


def run_worked_examples(out_dir: Path | None = None) -> dict[str, Any]:
    with RapierTabletopBridge() as rapier:
        ex_rough = run_one_worked_example(
            build_tabletop_world_spec(71005, 0, "localized_rough_strip"),
            label="Tabletop 1A: Localized Rough Strip (observable anomaly)",
            rapier=rapier,
        )
        ex_ord = run_one_worked_example(
            build_tabletop_world_spec(71001, 0, "ordinary"),
            label="Tabletop 1B: Matched Ordinary Surface (control)",
            rapier=rapier,
        )
        ex_ambig = run_one_worked_example(
            build_tabletop_world_spec(71021, 0, "ambiguous_unobservable_strip"),
            label="Tabletop 1C: Unobservable Rough Strip (ambiguous control)",
            rapier=rapier,
        )
    ex_arm_coup = run_one_worked_example(
        build_arm_world_spec(72017, 0, "motor_cross_coupling"),
        label="Arm 2A: Unfamiliar Drive (Motor Cross-Coupling + Spring)",
    )
    ex_arm_delay = run_one_worked_example(
        build_arm_world_spec(72005, 0, "actuation_delay"),
        label="Arm 2B: Extended-Baseline Covered Drive (Actuation Delay)",
    )

    bundle = {
        "examples": [ex_rough, ex_ord, ex_ambig, ex_arm_coup, ex_arm_delay],
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "worked_examples.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "outputs_track_b"
    res = run_worked_examples(out)
    for ex in res["examples"]:
        fc = ex["first_choice_comparison"]
        dc = ex["different_command_prediction"]
        print(f"\n=== {ex['example_label']} ({ex['world_id']}) ===")
        print(f"  Pool solvable={ex['pool_oracle_solvable']} ({ex['pool_oracle_passing_count']}/64) | fit_rmse={ex['fitted_model']['fit_rmse_m']}m | params={ex['fitted_model']['params']}")
        print(f"  Diff cmd {dc['command_id']}: orig_end_err={dc['original_pred_err']['endpoint_err_m']*100:.1f}cm -> upd_end_err={dc['updated_pred_err']['endpoint_err_m']*100:.1f}cm")
        print(f"  Old choice ({fc['old_choice_no_update']['action_id']}): pass={fc['old_choice_no_update']['evaluator_pass_verified']} dist={fc['old_choice_no_update']['evaluator_endpoint_dist_m']*100:.1f}cm")
        print(f"  Fresh refit ({fc['new_choice_fresh_refit']['action_id']}): pass={fc['new_choice_fresh_refit']['evaluator_pass_verified']} dist={fc['new_choice_fresh_refit']['evaluator_endpoint_dist_m']*100:.1f}cm")
        print(f"  Retry+local ({fc['new_choice_retry_local']['action_id']}): pass={fc['new_choice_retry_local']['evaluator_pass_verified']} dist={fc['new_choice_retry_local']['evaluator_endpoint_dist_m']*100:.1f}cm (changed={fc['new_choice_retry_local']['choice_changed']})")
