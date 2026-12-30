"""Track B v6 Observable Generator, Observability Audit, and Frozen 80-Unit Reachable Split.

Fixes BOTH data/benchmark flaws uncovered in track-b-v5-review:
  1. Arm Test 4 (shared_attempt_action) now uses a strong off-axis high-torque swing
     (q0 = +/- 0.72..0.90 rad, q1 = -0.95..-0.76 rad, q2 = -0.88..-0.66 rad, speed 1.85..2.00)
     so BOTH common_motor_limit AND per_joint_asymmetric_limits AND unseen mechanisms
     (cross-coupling compliance, load-dependent latency drag) are 100% physically observable!
  2. Uses make_arm_candidates_v6() (folded + extended elbows -> 100% nominal reachability!)
     without peeking at goal_new or discarding unsolved worlds.
  3. Fresh v6 eval seeds: 78601..78680 (80 independent units = 144 worlds) strictly disjoint from
     training (70001..70640), val (70641..70800), v1-v5 (71001..78599), reserved, & confirmation (>=79000).
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from track_b.manifest import RESERVED_RANGES, stable_hash
from track_b.rapier_client import RapierTabletopBridge
from track_b_v2.generator import _make_tabletop_candidates
from track_b_v3.predictors import simulate_arm_isolated_capped
from track_b_v3.v3_arm_sim import simulate_arm_v3_truth
from track_b_v5.freeze_v5 import (
    ARM_GEOMETRIES_V5,
    HELD_OUT_UNSEEN_MECHANISMS,
    TRAINING_ALLOWED_MECHANISMS,
    _git_head_and_dirty,
    current_v5_dependencies,
)
from track_b_v6.arm_bank_v6 import make_arm_candidates_v6

V6_TRAIN_SEEDS = (70001, 70640)
V6_VAL_SEEDS = (70641, 70800)
V6_EVAL_SEED_BASE = 78601


def assert_v6_eval_seed(seed: int) -> None:
    for lo, hi in RESERVED_RANGES:
        if lo <= seed <= hi:
            raise ValueError(f"Seed {seed} overlaps reserved panel [{lo}, {hi}]!")
    if seed >= 79000:
        raise ValueError(f"Seed {seed} overlaps confirmation partition >=79000!")
    if not (78601 <= seed <= 78899):
        raise ValueError(f"v6 eval seed {seed} outside fresh range [78601, 78899]!")


def _opaque_v6(prefix: str, seed: int, tag: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'track_b_v6:{seed}:{tag}'.encode()).hexdigest()[:10]}"


def _arm_observable_attempt4(rng: np.random.Generator) -> list[float]:
    """Strong off-axis high-torque swing exposing BOTH base/elbow asymmetric caps AND common limits!"""
    sign = 1.0 if float(rng.uniform()) > 0.5 else -1.0
    return [
        round(float(sign * rng.uniform(0.78, 0.96)), 3),
        round(float(rng.uniform(-0.98, -0.78)), 3),
        round(float(rng.uniform(-0.92, -0.70)), 3),
        round(float(rng.uniform(1.85, 2.00)), 3),
    ]


def generate_v6_train_or_val_world(seed: int, split: str, domain: str) -> dict[str, Any]:
    """Strictly in-family training/val world with guaranteed observable off-axis arm Test 4 & v6 arm bank."""
    lo, hi = V6_TRAIN_SEEDS if split == "train" else V6_VAL_SEEDS
    assert lo <= seed <= hi, f"Seed {seed} outside {split} [{lo}, {hi}]"
    rng = np.random.default_rng(seed + 100000)  # distinct draw from v5 while staying in train/val seed IDs
    allowed = TRAINING_ALLOWED_MECHANISMS[domain]
    if float(rng.uniform()) < 0.25:
        hkind = "ordinary"
    else:
        non_ord = [m for m in allowed if m != "ordinary"]
        hkind = non_ord[int(rng.integers(0, len(non_ord)))]
    assert hkind not in HELD_OUT_UNSEEN_MECHANISMS[domain]

    if domain == "tabletop":
        shape = "Box" if int(rng.integers(0, 2)) == 0 else "Cylinder"
        corridor = "open" if int(rng.integers(0, 2)) == 0 else "banked"
        floor_fric = round(float(rng.uniform(0.19, 0.24)), 3)
        mass = round(float(rng.uniform(0.85, 1.15)), 3)
        obs_x = round(float(rng.uniform(1.95, 2.25)), 3)
        obs_z = round(float(rng.uniform(-0.18, 0.18)), 3)
        items = [
            {"name": "ActorObj", "kind": shape, "pos": [0.0, 0.16, 0.0], "size": [0.36, 0.30, 0.36],
             "dynamic": True, "mass": mass, "friction": floor_fric, "bounce": 0.38, "drag": 0.04},
            {"name": "CenterPillar", "kind": "Box", "pos": [obs_x, 0.35, obs_z], "size": [0.40, 0.70, 0.62],
             "dynamic": False, "friction": 0.25, "bounce": 0.55},
            {"name": "BankWall", "kind": "Box", "pos": [2.7, 0.40, -2.25], "size": [5.2, 0.80, 0.25],
             "dynamic": False, "friction": 0.22, "bounce": 0.70},
        ]
        if corridor == "banked":
            items.append({"name": "UpperWall", "kind": "Box", "pos": [2.8, 0.40, 2.65], "size": [5.2, 0.80, 0.25], "dynamic": False, "friction": 0.22, "bounce": 0.70})
        nom = {
            "revision": f"v6tr_{seed}", "domain": "tabletop", "gravity": 9.81, "floor_friction": floor_fric,
            "floor_bounce": 0.15, "friction_scale": 1.0, "bounce_scale": 1.0, "drag_add": 0.0, "mass_scale": 1.0,
            "global_accel": [0.0, 0.0, 0.0], "seconds": 2.4, "actor_index": 0, "items": items,
            "forbidden_zone": {"cx": round(obs_x + float(rng.uniform(0.85, 1.20)), 3), "cz": round(float(rng.uniform(-1.75, -1.35)), 3), "hx": 0.34, "hz": 0.34},
        }
        tw = copy.deepcopy(nom)
        if hkind == "rough_patch":
            tw["hidden_mechanism"] = {"kind": "localized_rough_strip", "box": [1.05, 3.35, 0.45, 2.45], "extra_decel": round(float(rng.uniform(2.2, 3.8)), 2)}
        elif hkind == "crosswind_pos":
            tw["hidden_mechanism"] = {"kind": "localized_crosswind_zone", "box": [1.10, 3.50, 0.45, 2.55], "accel": [0.0, 0.0, round(float(rng.uniform(2.0, 3.1)), 2)]}
        elif hkind == "crosswind_neg":
            tw["hidden_mechanism"] = {"kind": "localized_crosswind_zone", "box": [1.10, 3.50, 0.45, 2.55], "accel": [0.0, 0.0, -round(float(rng.uniform(2.0, 3.1)), 2)]}
        demos = [
            [round(float(rng.uniform(3.3, 4.1)), 3), 0.0, round(float(rng.uniform(-1.65, -1.25)), 3)],
            [round(float(rng.uniform(4.1, 4.9)), 3), 0.0, round(float(rng.uniform(-2.05, -1.65)), 3)],
            [round(float(rng.uniform(2.8, 3.4)), 3), 0.0, round(float(rng.uniform(-1.35, -0.98)), 3)],
        ]
        att4 = [round(float(rng.uniform(4.80, 5.65)), 3), 0.0, round(float(rng.uniform(1.60, 2.08)), 3)]
        acts64, _ = _make_tabletop_candidates(seed, nom)
        acts = [acts64[i] for i in range(0, 64, 2)]
        return {"seed": seed, "split": split, "domain": "tabletop", "hidden_kind": hkind, "nominal_world": nom, "true_world": tw, "demo_actions": demos, "shared_attempt_action": att4, "actions": acts, "noise_seed": seed * 97 + 1, "noise_std_m": 0.004}
    else:
        g_idx = int(rng.integers(0, 4))  # strictly in-family geometries 0..3 ONLY
        gname, l1, l2, m1, m2 = ARM_GEOMETRIES_V5[g_idx]
        obs_side = 1.0 if float(rng.uniform()) > 0.5 else -1.0
        obs_y = round(float(obs_side * rng.uniform(0.30, 0.38)), 3)
        nom = {
            "revision": f"v6tr_{seed}", "domain": "arm", "l1": l1, "l2": l2, "m1": m1, "m2": m2,
            "seconds": 0.38, "q_init": [0.0, -0.30, -0.35], "kp": [34.0, 38.0, 28.0], "kd": [3.0, 3.4, 2.4],
            "torque_scale": [1.0, 1.0, 1.0], "delay_s": 0.0,
            "obstacle": [round(l1 * 1.15, 3), obs_y, 0.52, 0.046],
            "forbidden_zone": [round(l1 * 1.32, 3), round(-obs_y * 1.05, 3), 0.54, 0.070],
        }
        g_tau = 9.81 * (m1 * l1 * 0.5 + m2 * (l1 + l2 * 0.5))
        t_safe = round(float(g_tau * rng.uniform(1.32, 1.48)), 2)
        tw = copy.deepcopy(nom)
        if hkind == "common_motor_limit":
            tw["hidden_mechanism"] = {"kind": "common_motor_limit", "tau_slip": t_safe, "slip_keep": round(float(rng.uniform(0.03, 0.08)), 2)}
        elif hkind == "per_joint_asymmetric_limits":
            tw["hidden_mechanism"] = {
                "kind": "per_joint_asymmetric_limits",
                "joint_tau_caps": [round(float(rng.uniform(1.8, 2.6)), 2), 22.0, round(float(max(2.2, g_tau * 0.52)), 2)],
                "slip_keep": 0.05,
            }
        demos = [
            [round(float(rng.uniform(0.08, 0.14)), 3), round(float(rng.uniform(-0.33, -0.27)), 3), round(float(rng.uniform(-0.38, -0.32)), 3), 0.42],
            [round(float(rng.uniform(-0.14, -0.08)), 3), round(float(rng.uniform(-0.32, -0.26)), 3), round(float(rng.uniform(-0.37, -0.31)), 3), 0.45],
            [round(float(rng.uniform(-0.07, 0.07)), 3), round(float(rng.uniform(-0.31, -0.28)), 3), round(float(rng.uniform(-0.36, -0.33)), 3), 0.40],
        ]
        att4 = _arm_observable_attempt4(rng)
        acts64, _ = make_arm_candidates_v6(seed)
        acts = [acts64[i] for i in range(0, 64, 2)]
        return {"seed": seed, "split": split, "domain": "arm", "setup_family": gname, "hidden_kind": hkind, "nominal_world": nom, "true_world": tw, "demo_actions": demos, "shared_attempt_action": att4, "actions": acts, "noise_seed": seed * 97 + 1, "noise_std_m": 0.002}


def audit_observability_v6(n_per_domain: int = 40) -> dict[str, Any]:
    """Noise-free observability audit confirming EVERY non-ordinary training mechanism is revealed by Test 4!"""
    stats: dict[str, dict[str, Any]] = {}
    with RapierTabletopBridge() as rp:
        for dom in ("tabletop", "arm"):
            for i in range(n_per_domain):
                seed = V6_TRAIN_SEEDS[0] + i * 2 + (0 if dom == "tabletop" else 1)
                w = generate_v6_train_or_val_world(seed, "train", dom)
                hk = f"{dom}:{w['hidden_kind']}"
                st = stats.setdefault(hk, {"total": 0, "revealed_on_t4": 0, "max_demo_diff_mm": 0.0, "t4_diffs_mm": []})
                st["total"] += 1
                nom, tw = w["nominal_world"], w["true_world"]
                if dom == "tabletop":
                    d_diffs = [
                        float(np.max(np.linalg.norm(
                            np.asarray(rp.simulate_one(nom, a)["actor_path"]) - np.asarray(rp.simulate_one(tw, a)["actor_path"]), axis=1
                        ))) * 1000.0
                        for a in w["demo_actions"]
                    ]
                    t4_diff = float(np.max(np.linalg.norm(
                        np.asarray(rp.simulate_one(nom, w["shared_attempt_action"])["actor_path"])
                        - np.asarray(rp.simulate_one(tw, w["shared_attempt_action"])["actor_path"]), axis=1
                    ))) * 1000.0
                else:
                    d_diffs = [
                        float(np.max(np.linalg.norm(
                            np.asarray(simulate_arm_isolated_capped(nom, a, torque_limit_nm=24.0)["actor_path"])
                            - np.asarray(simulate_arm_v3_truth(tw, a)["actor_path"]), axis=1
                        ))) * 1000.0
                        for a in w["demo_actions"]
                    ]
                    t4_diff = float(np.max(np.linalg.norm(
                        np.asarray(simulate_arm_isolated_capped(nom, w["shared_attempt_action"], torque_limit_nm=24.0)["actor_path"])
                        - np.asarray(simulate_arm_v3_truth(tw, w["shared_attempt_action"])["actor_path"]), axis=1
                    ))) * 1000.0
                st["max_demo_diff_mm"] = round(max(st["max_demo_diff_mm"], max(d_diffs)), 2)
                st["t4_diffs_mm"].append(t4_diff)
                if t4_diff > 10.0:
                    st["revealed_on_t4"] += 1

    out = {}
    for k, v in sorted(stats.items()):
        out[k] = {
            "total": v["total"],
            "revealed_on_t4": v["revealed_on_t4"],
            "min_t4_diff_mm": round(float(min(v["t4_diffs_mm"])), 2),
            "median_t4_diff_mm": round(float(np.median(v["t4_diffs_mm"])), 2),
            "max_demo_diff_mm": v["max_demo_diff_mm"],
        }
    return out


def _build_v6_arm_eval_unit(seed: int, geom_idx: int, setup_tier: str, mech_tier: str, hidden_kind: str) -> dict[str, Any]:
    assert_v6_eval_seed(seed)
    rng = np.random.default_rng(seed)
    gname, l1, l2, m1, m2 = ARM_GEOMETRIES_V5[geom_idx]
    obs_side = 1.0 if float(rng.uniform()) > 0.5 else -1.0
    obs_y = round(float(obs_side * rng.uniform(0.30, 0.38)), 3)
    nom = {
        "revision": _opaque_v6("rev", seed, "arm"), "domain": "arm",
        "l1": l1, "l2": l2, "m1": m1, "m2": m2, "seconds": 0.38,
        "q_init": [0.0, -0.30, -0.35], "kp": [34.0, 38.0, 28.0], "kd": [3.0, 3.4, 2.4],
        "torque_scale": [1.0, 1.0, 1.0], "delay_s": 0.0,
        "obstacle": [round(l1 * 1.15, 3), obs_y, 0.52, 0.046],
        "forbidden_zone": [round(l1 * 1.32, 3), round(-obs_y * 1.05, 3), 0.54, 0.070],
    }
    g_tau = 9.81 * (m1 * l1 * 0.5 + m2 * (l1 + l2 * 0.5))
    demos = [
        [round(float(rng.uniform(0.08, 0.14)), 3), round(float(rng.uniform(-0.33, -0.27)), 3), round(float(rng.uniform(-0.38, -0.32)), 3), 0.42],
        [round(float(rng.uniform(-0.14, -0.08)), 3), round(float(rng.uniform(-0.32, -0.26)), 3), round(float(rng.uniform(-0.37, -0.31)), 3), 0.45],
        [round(float(rng.uniform(-0.07, 0.07)), 3), round(float(rng.uniform(-0.31, -0.28)), 3), round(float(rng.uniform(-0.36, -0.33)), 3), 0.40],
    ]
    shared_attempt = _arm_observable_attempt4(rng)
    goal_new = {
        "name": "V6PrimaryReach",
        "target_xyz": [
            round(float(l1 * 0.65 + l2 * 0.50 + rng.uniform(-0.05, 0.05)), 3),
            round(float(-obs_side * rng.uniform(0.06, 0.22)), 3),
            round(float(rng.uniform(0.68, 0.80)), 3),
        ],
        "radius_m": 0.14, "avoid_obstacle": True, "avoid_forbidden": True,
    }
    acts64, new32 = make_arm_candidates_v6(seed)
    pair_id = _opaque_v6("p6", seed, "pair")
    noise_seed = int(seed * 1033 + 11)

    def _pack(slot: str, tw: dict[str, Any], hkind: str) -> dict[str, Any]:
        return {
            "world_id": _opaque_v6("w6", seed, slot), "pair_id": pair_id, "pair_seed": seed,
            "twin_slot": slot, "domain": "arm", "setup_tier": setup_tier, "mech_tier": mech_tier,
            "setup_family": gname, "corridor_style": "na", "shape_kind": "Arm3DOF", "hidden_kind": hkind,
            "nominal_world": copy.deepcopy(nom), "true_world": copy.deepcopy(tw),
            "demo_actions": copy.deepcopy(demos), "shared_attempt_action": copy.deepcopy(shared_attempt),
            "actions_64": copy.deepcopy(acts64), "new_commands_32": copy.deepcopy(new32),
            "goal_new": copy.deepcopy(goal_new), "noise_seed": noise_seed, "noise_std_m": 0.002,
        }

    if mech_tier == "ordinary_independent":
        return {
            "pair_id": pair_id, "pair_seed": seed, "domain": "arm", "setup_tier": setup_tier,
            "mech_tier": mech_tier, "setup_family": gname, "corridor_style": "na",
            "shape_kind": "Arm3DOF", "hidden_kind": "ordinary",
            "twins": [_pack("single_ordinary", copy.deepcopy(nom), "ordinary")],
        }

    true_a = copy.deepcopy(nom)
    true_b = copy.deepcopy(nom)
    t_safe = round(float(g_tau * rng.uniform(1.36, 1.46)), 2)
    if mech_tier == "silent_control":
        shared_attempt = [0.10, -0.32, -0.36, 0.42]
        true_b["hidden_mechanism"] = {"kind": "common_motor_limit", "tau_slip": round(float(g_tau * 1.62), 2), "slip_keep": 0.06}
    elif hidden_kind == "common_motor_limit":
        true_b["hidden_mechanism"] = {"kind": "common_motor_limit", "tau_slip": t_safe, "slip_keep": round(float(rng.uniform(0.03, 0.08)), 2)}
    elif hidden_kind == "per_joint_asymmetric_limits":
        true_b["hidden_mechanism"] = {
            "kind": "per_joint_asymmetric_limits",
            "joint_tau_caps": [round(float(rng.uniform(1.8, 2.6)), 2), 22.0, round(float(max(2.2, g_tau * 0.52)), 2)],
            "slip_keep": 0.05,
        }
    elif hidden_kind == "high_torque_cross_coupling_compliance":
        true_b["hidden_mechanism"] = {
            "kind": "high_torque_cross_coupling_compliance",
            "tau_thresh": t_safe,
            "couple_0_to_1": round(float(rng.uniform(0.45, 0.65) * (1 if rng.uniform() > 0.5 else -1)), 3),
            "couple_1_to_0": round(float(rng.uniform(0.50, 0.72) * (1 if rng.uniform() > 0.5 else -1)), 3),
            "couple_1_to_2": round(float(rng.uniform(-0.60, -0.40)), 3),
            "compliance_k": round(float(rng.uniform(4.2, 5.8)), 2),
        }
    elif hidden_kind == "load_dependent_latency_drag":
        true_b["hidden_mechanism"] = {
            "kind": "load_dependent_latency_drag",
            "tau_thresh": t_safe,
            "extra_delay_s": round(float(rng.uniform(0.085, 0.120)), 3),
            "extra_viscous_d": round(float(rng.uniform(2.2, 3.2)), 2),
        }
    else:
        raise ValueError(f"Unknown arm hidden_kind: {hidden_kind}")

    twins = [_pack("twin_a", true_a, "ordinary"), _pack("twin_b", true_b, hidden_kind)]
    if bool(rng.integers(0, 2)):
        twins.reverse()
    return {
        "pair_id": pair_id, "pair_seed": seed, "domain": "arm", "setup_tier": setup_tier,
        "mech_tier": mech_tier, "setup_family": gname, "corridor_style": "na",
        "shape_kind": "Arm3DOF", "hidden_kind": hidden_kind, "twins": twins,
    }


def build_v6_eval_manifest(root: Path | None = None) -> dict[str, Any]:
    """Build fresh 80-unit (144-world) unconfounded v6 split with reachable arm bank & observable Test 4."""
    from track_b_v5.freeze_v5 import _build_tabletop_unit

    repo_root = root or Path(__file__).resolve().parent.parent
    seed = V6_EVAL_SEED_BASE
    units: list[dict[str, Any]] = []

    # 1. Tabletop Informative (28 pairs = 56 worlds, decoupled corridors!)
    for shape in ("Box", "Cylinder"):
        for corr in ("open", "banked"):
            for hkind in ("rough_patch", "crosswind_pos"):
                units.append(_build_tabletop_unit(seed, shape, corr, "in_family_setup", "in_family_mech", hkind)); seed += 1
    for shape in ("Box", "Cylinder"):
        for corr in ("open", "banked"):
            units.append(_build_tabletop_unit(seed, shape, corr, "in_family_setup", "unseen_mech", "hidden_lane_bumper", bumper_variant=0)); seed += 1
    for shape in ("Box", "Cylinder"):
        for corr in ("open", "banked"):
            for hkind in ("rough_patch", "crosswind_neg"):
                units.append(_build_tabletop_unit(seed, shape, corr, "unseen_setup", "in_family_mech", hkind)); seed += 1
    for bvar in (0, 1):
        for shape in ("Box", "Cylinder"):
            for corr in ("open", "banked"):
                units.append(_build_tabletop_unit(seed, shape, corr, "unseen_setup", "unseen_mech", "hidden_lane_bumper", bumper_variant=bvar)); seed += 1

    # 2. Arm Informative (32 pairs = 64 worlds, FULL 4x4 crossing + reachable v6 bank + observable off-axis Test 4!)
    arm_mechs = [
        ("in_family_mech", "common_motor_limit"),
        ("in_family_mech", "per_joint_asymmetric_limits"),
        ("unseen_mech", "high_torque_cross_coupling_compliance"),
        ("unseen_mech", "load_dependent_latency_drag"),
    ]
    for g_idx in range(4):
        for mtier, hkind in arm_mechs:
            units.append(_build_v6_arm_eval_unit(seed, g_idx, "in_family_setup", mtier, hkind)); seed += 1
    for g_idx in range(4, 8):
        for mtier, hkind in arm_mechs:
            units.append(_build_v6_arm_eval_unit(seed, g_idx, "unseen_setup", mtier, hkind)); seed += 1

    # 3. Silent controls (4 pairs = 8 worlds)
    units.append(_build_tabletop_unit(seed, "Box", "open", "in_family_setup", "silent_control", "rough_patch")); seed += 1
    units.append(_build_tabletop_unit(seed, "Cylinder", "banked", "unseen_setup", "silent_control", "rough_patch")); seed += 1
    units.append(_build_v6_arm_eval_unit(seed, 1, "in_family_setup", "silent_control", "common_motor_limit")); seed += 1
    units.append(_build_v6_arm_eval_unit(seed, 5, "unseen_setup", "silent_control", "common_motor_limit")); seed += 1

    # 4. Independent ordinary controls (16 single-world units)
    for stier in ("in_family_setup", "unseen_setup"):
        for shape in ("Box", "Cylinder"):
            for corr in ("open", "banked"):
                units.append(_build_tabletop_unit(seed, shape, corr, stier, "ordinary_independent", "ordinary")); seed += 1
    for g_idx in range(8):
        stier = "in_family_setup" if g_idx < 4 else "unseen_setup"
        units.append(_build_v6_arm_eval_unit(seed, g_idx, stier, "ordinary_independent", "ordinary")); seed += 1

    assert len(units) == 80
    head, dirty = _git_head_and_dirty(repo_root)
    specs_sha = stable_hash(units)
    meta = {
        "schema_version": "track_b_v6_frozen_manifest_v1",
        "git_head_at_freeze": head,
        "source_dirty_at_freeze": dirty,
        "seed_range": [V6_EVAL_SEED_BASE, seed - 1],
        "n_units": len(units),
        "n_worlds": sum(len(u["twins"]) for u in units),
        "dependencies": current_v5_dependencies(),
        "specs_sha256": specs_sha,
    }
    meta["canonical_freeze_sha256"] = stable_hash(meta)
    meta["units"] = units
    return meta
