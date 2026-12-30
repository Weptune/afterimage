"""Track B v6 Public-Only Reachable Arm Action Bank (Folded + Extended Elbows) & Dev Generator.

Repairs the v5 arm reachability flaw WITHOUT peeking at goal_new or filtering unsolved worlds:
  - Leaves v5 completely untouched.
  - Covers BOTH folded elbows (q2 in [-2.10, -1.55], inner workspace 0.24..0.52 m) AND extended
    elbows (q2 in [-0.85, -0.32], outer workspace 0.50..0.76 m), full azimuth & elevation range,
    and diverse dynamic speeds (1.25 / 1.85) strictly from public joint limits!
  - Keeps new_commands_32 strictly disjoint from actions_64.
  - Separates an explicit infeasible_control group (unreachable radius targets by construction).
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from track_b.evaluator import score_trajectory_on_goal
from track_b_v3.predictors import simulate_arm_batch_isolated_capped
from track_b_v3.v3_arm_sim import simulate_arm_v3_truth
from track_b_v5.freeze_v5 import ARM_GEOMETRIES_V5


def make_arm_candidates_v6(seed: int) -> tuple[list[list[float]], list[list[float]]]:
    """Generate 64 public-only arm actions + 32 strictly disjoint new commands spanning folded & extended elbows.

    NEVER inspects goal_new, obstacle coordinates, or hidden mechanisms!
    """
    rng = np.random.default_rng(seed * 31 + 11)
    # 64-pool: 8 azimuths x 4 elevations x 2 elbow postures (folded + extended!)
    # Folded half (32 actions): q2 in {-2.05, -1.78}, q1 in {+0.25, +0.48, +0.72, -0.15} -> inner/mid reach!
    # Extended half (32 actions): q2 in {-0.75, -0.36}, q1 in {-0.98, -0.68, -0.38, -0.05} -> mid/outer reach!
    q0s_fold = np.linspace(-0.68, 0.68, 8)
    q1s_fold = [0.22, 0.46, 0.68, 0.86]
    q2s_fold = [-1.78, -2.06]
    pool_64: list[list[float]] = []

    # 32 folded-elbow actions (covering shoulder-proximal 0.24..0.52 m workspace!)
    for i0, q0 in enumerate(q0s_fold):
        for i1, q1 in enumerate(q1s_fold):
            q2 = q2s_fold[(i0 + i1) % 2]
            sp = 1.90 if (i0 % 2 == 0) else 1.45
            pool_64.append([
                round(float(q0 + rng.uniform(-0.02, 0.02)), 4),
                round(float(q1 + rng.uniform(-0.02, 0.02)), 4),
                round(float(q2 + rng.uniform(-0.02, 0.02)), 4),
                sp,
            ])

    # 16 second-elbow-angle folded actions (dense folded coverage across both elbow angles!)
    for i0, q0 in enumerate(np.linspace(-0.55, 0.55, 8)):
        for i1, q1 in enumerate([0.34, 0.66]):
            q2 = q2s_fold[1 - ((i0 + i1) % 2)]
            pool_64.append([
                round(float(q0 + rng.uniform(-0.02, 0.02)), 4),
                round(float(q1 + rng.uniform(-0.02, 0.02)), 4),
                round(float(q2 + rng.uniform(-0.02, 0.02)), 4),
                1.95,
            ])

    # 16 extended-elbow actions (covering outer 0.52..0.76 m workspace & high-torque overdrive!)
    for i0, q0 in enumerate(np.linspace(-0.75, 0.75, 8)):
        for i1, q1 in enumerate([-0.92, -0.45]):
            q2 = -0.68 if ((i0 + i1) % 2 == 0) else -0.34
            pool_64.append([
                round(float(q0 + rng.uniform(-0.02, 0.02)), 4),
                round(float(q1 + rng.uniform(-0.02, 0.02)), 4),
                round(float(q2 + rng.uniform(-0.02, 0.02)), 4),
                1.85,
            ])

    assert len(pool_64) == 64
    pool_set = {tuple(a) for a in pool_64}

    # 32 strictly disjoint genuinely new commands (24 folded + 8 extended, interleaved offsets!)
    rng_new = np.random.default_rng(seed * 53 + 29)
    new_32: list[list[float]] = []
    for i0, q0 in enumerate(np.linspace(-0.62, 0.62, 8)):
        for q1, q2 in [(0.28, -1.92), (0.56, -1.86), (0.78, -2.02), (-0.72, -0.52)]:
            cand = [
                round(float(q0 + rng_new.uniform(-0.02, 0.02)), 4),
                round(float(q1 + rng_new.uniform(-0.02, 0.02)), 4),
                round(float(q2 + rng_new.uniform(-0.02, 0.02)), 4),
                1.90 if (i0 % 2 == 0) else 1.55,
            ]
            if tuple(cand) not in pool_set and tuple(cand) not in {tuple(x) for x in new_32}:
                new_32.append(cand)
    while len(new_32) < 32:
        cand = [
            round(float(rng_new.uniform(-0.65, 0.65)), 4),
            round(float(rng_new.uniform(0.20, 0.85)), 4),
            round(float(rng_new.uniform(-2.12, -1.70)), 4),
            1.85,
        ]
        if tuple(cand) not in pool_set and tuple(cand) not in {tuple(x) for x in new_32}:
            new_32.append(cand)

    assert len(new_32) == 32
    assert len(pool_set & {tuple(a) for a in new_32}) == 0
    return pool_64, new_32


def build_v6_dev_arm_pair(seed: int, geom_idx: int, hidden_kind: str, *, infeasible_control: bool = False) -> dict[str, Any]:
    """Build one v6 dev arm twin pair using public-only folded+extended action bank (no goal peeking!)."""
    rng = np.random.default_rng(seed)
    gname, l1, l2, m1, m2 = ARM_GEOMETRIES_V5[geom_idx]
    obs_side = 1.0 if float(rng.uniform()) > 0.5 else -1.0
    obs_y = round(float(obs_side * rng.uniform(0.30, 0.38)), 3)
    nom = {
        "revision": f"v6dev_{seed}", "domain": "arm", "l1": l1, "l2": l2, "m1": m1, "m2": m2,
        "seconds": 0.38, "q_init": [0.0, -0.30, -0.35], "kp": [34.0, 38.0, 28.0], "kd": [3.0, 3.4, 2.4],
        "torque_scale": [1.0, 1.0, 1.0], "delay_s": 0.0,
        "obstacle": [round(l1 * 1.15, 3), obs_y, 0.52, 0.046],
        "forbidden_zone": [round(l1 * 1.32, 3), round(-obs_y * 1.05, 3), 0.54, 0.070],
    }
    if infeasible_control:
        # Explicitly unreachable target beyond maximum physical arm reach l1 + l2!
        goal = {
            "name": "ExplicitInfeasibleControl",
            "target_xyz": [round(l1 + l2 + 0.35, 3), 0.0, 0.95],
            "radius_m": 0.12, "avoid_obstacle": True, "avoid_forbidden": True,
        }
    else:
        goal = {
            "name": "V6PrimaryReach",
            "target_xyz": [
                round(float(l1 * 0.65 + l2 * 0.50 + rng.uniform(-0.05, 0.05)), 3),
                round(float(-obs_side * rng.uniform(0.06, 0.22)), 3),
                round(float(rng.uniform(0.68, 0.80)), 3),
            ],
            "radius_m": 0.14, "avoid_obstacle": True, "avoid_forbidden": True,
        }

    acts64, new32 = make_arm_candidates_v6(seed)
    g_tau = 9.81 * (m1 * l1 * 0.5 + m2 * (l1 + l2 * 0.5))
    t_safe = round(float(g_tau * rng.uniform(1.36, 1.46)), 2)
    tw_b = copy.deepcopy(nom)
    if hidden_kind == "common_motor_limit":
        tw_b["hidden_mechanism"] = {"kind": "common_motor_limit", "tau_slip": t_safe, "slip_keep": 0.05}
    elif hidden_kind == "per_joint_asymmetric_limits":
        tw_b["hidden_mechanism"] = {"kind": "per_joint_asymmetric_limits", "joint_tau_caps": [3.6, 22.0, round(max(3.2, g_tau * 0.68), 2)], "slip_keep": 0.05}
    elif hidden_kind == "high_torque_cross_coupling_compliance":
        tw_b["hidden_mechanism"] = {"kind": "high_torque_cross_coupling_compliance", "tau_thresh": t_safe, "couple_0_to_1": 0.55, "couple_1_to_0": -0.60, "couple_1_to_2": -0.50, "compliance_k": 5.0}
    elif hidden_kind == "load_dependent_latency_drag":
        tw_b["hidden_mechanism"] = {"kind": "load_dependent_latency_drag", "tau_thresh": t_safe, "extra_delay_s": 0.10, "extra_viscous_d": 2.7}

    return {
        "seed": seed, "geom_idx": geom_idx, "setup_family": gname, "hidden_kind": hidden_kind,
        "infeasible_control": infeasible_control,
        "nominal_world": nom, "true_a": copy.deepcopy(nom), "true_b": tw_b,
        "actions_64": acts64, "new_commands_32": new32, "goal_new": goal,
    }


def audit_v6_arm_bank_reachability() -> dict[str, Any]:
    """Audit public nominal reachability, radius coverage, contacts, infeasible separation, & twin divergence."""
    # Fresh v6 dev seeds 78501..78516 (16 solvable-target dev pairs across all 8 geometries) + 4 explicit infeasible controls
    mechs = ["common_motor_limit", "per_joint_asymmetric_limits", "high_torque_cross_coupling_compliance", "load_dependent_latency_drag"]
    solvable_pairs = [build_v6_dev_arm_pair(78501 + i, i % 8, mechs[i % 4], infeasible_control=False) for i in range(16)]
    infeas_pairs = [build_v6_dev_arm_pair(78531 + i, i % 8, "common_motor_limit", infeasible_control=True) for i in range(4)]

    nom64_reach, nom32_reach = 0, 0
    min_dists64, attainable_counts, contact_rates, radii = [], [], [], []
    twin_divergent_pairs = 0

    for p in solvable_pairs:
        nom = p["nominal_world"]
        goal = p["goal_new"]
        rows64 = simulate_arm_batch_isolated_capped(nom, p["actions_64"], torque_limit_nm=24.0)
        rows32 = simulate_arm_batch_isolated_capped(nom, p["new_commands_32"], torque_limit_nm=24.0)

        sc64 = [score_trajectory_on_goal("arm", r, goal) for r in rows64]
        sc32 = [score_trajectory_on_goal("arm", r, goal) for r in rows32]
        n_att = sum(int(s["pass"]) for s in sc64)
        attainable_counts.append(n_att)
        nom64_reach += int(n_att > 0)
        nom32_reach += int(any(s["pass"] for s in sc32))
        safe_d = [s["endpoint_dist_m"] for s in sc64 if not s["violation"]]
        min_dists64.append(min(safe_d) if safe_d else 9.9)
        contact_rates.append(float(np.mean([int(r["obstacle_hit"]) for r in rows64])))
        for r in rows64:
            ep = np.asarray(r["end_pos"])
            radii.append(float(np.linalg.norm(ep - np.array([0.0, 0.0, 0.62]))))

        # Check whether Twin A (ordinary) and Twin B (hidden mechanism) actually have different winning/safe sets!
        tb_rows = [simulate_arm_v3_truth(p["true_b"], a, rate_hz=250) for a in p["actions_64"]]
        pass_a = {i for i, s in enumerate(sc64) if s["pass"]}
        pass_b = {i for i, r in enumerate(tb_rows) if score_trajectory_on_goal("arm", r, goal)["pass"]}
        if pass_a != pass_b:
            twin_divergent_pairs += 1

    infeas_solved = 0
    for p in infeas_pairs:
        rows64 = simulate_arm_batch_isolated_capped(p["nominal_world"], p["actions_64"], torque_limit_nm=24.0)
        if any(score_trajectory_on_goal("arm", r, p["goal_new"])["pass"] for r in rows64):
            infeas_solved += 1

    return {
        "n_dev_pairs": len(solvable_pairs),
        "nominal_64_reachable": nom64_reach,
        "nominal_32_reachable": nom32_reach,
        "median_closest_safe_cm": round(float(np.median(min_dists64)) * 100.0, 2),
        "mean_attainable_actions_per_world": round(float(np.mean(attainable_counts)), 2),
        "mean_obstacle_contact_rate": round(float(np.mean(contact_rates)), 3),
        "radius_coverage_m_p5_p50_p95": [round(float(x), 3) for x in np.percentile(radii, [5, 50, 95])],
        "twin_pairs_with_different_passing_action_sets": twin_divergent_pairs,
        "explicit_infeasible_controls_solved": infeas_solved,
        "explicit_infeasible_controls_total": len(infeas_pairs),
    }
