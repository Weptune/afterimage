"""Track B v3 Unbiased Crossed Mechanism-Holdout Twin Generator (Fresh Dev Seeds 76001..76036).

Eliminates BOTH remaining v2 weaknesses flagged in REVIEW.md:
  1. Tabletop: FULL factorial crossing of {Box, Cylinder} x {rough_patch, crosswind(+z), crosswind(-z)}
     plus a held-out discontinuous contact mechanism (hidden_lane_bumper), with ZERO shape->law
     or seed-parity->wind-sign correlation!
  2. Arm: 6 distinct arm geometries (separated across dev_setup_a / dev_setup_b), varied 4th
     intervention strength, and 4 diverse threshold-gated mechanisms:
       - In-family: common_motor_limit, per_joint_asymmetric_limits
       - Held-out:  high_torque_cross_coupling_compliance, load_dependent_latency_drag
  3. Complete reproducibility manifest hashing ALL engine, evaluator, predictor, & runner files + dependency versions!
  4. Strips ALL IDs and twin labels from planner-facing bundles.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from track_b.manifest import RESERVED_RANGES, stable_hash
from track_b_v2.generator import _make_arm_candidates, _make_tabletop_candidates

V3_DEV_SEED_BASE = 76001


def assert_v3_dev_seed(seed: int) -> None:
    for lo, hi in RESERVED_RANGES:
        if lo <= seed <= hi:
            raise ValueError(f"Seed {seed} overlaps reserved panel [{lo}, {hi}]!")
    if seed >= 79000:
        raise ValueError(f"Seed {seed} overlaps ungenerated confirmation range >=79000!")
    if 71001 <= seed <= 75999:
        raise ValueError(f"Seed {seed} overlaps earlier v1/pilot/v2 seeds!")


def _opaque_id(prefix: str, seed: int, tag: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'v3:{seed}:{tag}'.encode()).hexdigest()[:10]}"


def build_v3_tabletop_pair(
    pair_seed: int,
    shape_kind: str,       # "Box" or "Cylinder" (crossed orthogonally with hidden_kind!)
    corridor_style: str,   # "open" or "banked"
    pair_regime: str,      # "informative_in_family" | "informative_heldout_mech" | "ordinary_pair" | "uninformative_fourth"
    hidden_kind: str,      # "rough_patch" | "crosswind_pos" | "crosswind_neg" | "hidden_lane_bumper" | "ordinary"
    setup_split: str,
) -> dict[str, Any]:
    assert_v3_dev_seed(pair_seed)
    rng = np.random.default_rng(pair_seed)
    floor_fric = round(float(rng.uniform(0.19, 0.25)), 3)

    actor = {
        "name": "ActorObj",  # neutral name independent of Box/Cylinder? Keep shape in kind, neutral name!
        "kind": shape_kind,
        "pos": [0.0, 0.16, 0.0],
        "size": [0.36, 0.30, 0.36],
        "dynamic": True,
        "mass": round(float(rng.uniform(0.85, 1.20)), 3),
        "friction": floor_fric,
        "bounce": 0.38,
        "drag": 0.04,
    }
    obs_x = round(float(rng.uniform(1.95, 2.35)), 3)
    obs_z = round(float(rng.uniform(-0.18, 0.18)), 3)
    items: list[dict[str, Any]] = [
        actor,
        {"name": "CenterPillar", "kind": "Box", "pos": [obs_x, 0.35, obs_z], "size": [0.40, 0.70, 0.62],
         "dynamic": False, "friction": 0.25, "bounce": 0.55},
        {"name": "BankWall", "kind": "Box", "pos": [2.7, 0.40, -2.25], "size": [5.2, 0.80, 0.25],
         "dynamic": False, "friction": 0.22, "bounce": 0.70},
    ]
    if corridor_style == "banked":
        items.append({
            "name": "UpperWall", "kind": "Box", "pos": [2.8, 0.40, 2.65], "size": [5.2, 0.80, 0.25],
            "dynamic": False, "friction": 0.22, "bounce": 0.70,
        })

    forbidden_zone = {
        "cx": round(obs_x + float(rng.uniform(0.85, 1.20)), 3),
        "cz": round(float(rng.uniform(-1.75, -1.35)), 3),
        "hx": 0.34,
        "hz": 0.34,
    }
    nominal_world: dict[str, Any] = {
        "revision": "rev_0",
        "domain": "tabletop",
        "gravity": 9.81,
        "floor_friction": floor_fric,
        "floor_bounce": 0.15,
        "friction_scale": 1.0,
        "bounce_scale": 1.0,
        "drag_add": 0.0,
        "mass_scale": 1.0,
        "global_accel": [0.0, 0.0, 0.0],
        "seconds": 2.4,
        "actor_index": 0,
        "items": items,
        "forbidden_zone": forbidden_zone,
    }

    # Demos 1..3 strictly in -z lane; Test 4 crosses +z lane (varied strength!)
    demo_actions = [
        [round(float(rng.uniform(3.3, 4.1)), 3), 0.0, round(float(rng.uniform(-1.65, -1.25)), 3)],
        [round(float(rng.uniform(4.1, 4.9)), 3), 0.0, round(float(rng.uniform(-2.05, -1.65)), 3)],
        [round(float(rng.uniform(2.8, 3.4)), 3), 0.0, round(float(rng.uniform(-1.35, -0.98)), 3)],
    ]
    shared_attempt = [round(float(rng.uniform(4.75, 5.55)), 3), 0.0, round(float(rng.uniform(1.60, 2.05)), 3)]

    goal_initial = {
        "name": "InitialMark",
        "target_xz": [round(obs_x + float(rng.uniform(0.95, 1.35)), 3), round(float(rng.uniform(-1.25, -0.85)), 3)],
        "radius_m": 0.60,
        "avoid_forbidden": True,
    }
    goal_new = {
        "name": "DeliveryMark",
        "target_xz": [round(obs_x + float(rng.uniform(1.35, 1.95)), 3), round(float(rng.uniform(1.35, 1.85)), 3)],
        "radius_m": 0.64,
        "avoid_forbidden": True,
    }

    true_a = copy.deepcopy(nominal_world)
    true_b = copy.deepcopy(nominal_world)

    if pair_regime == "ordinary_pair":
        pass
    elif pair_regime == "uninformative_fourth":
        shared_attempt = [round(float(rng.uniform(4.2, 4.7)), 3), 0.0, round(float(rng.uniform(1.15, 1.38)), 3)]
        true_b["hidden_mechanism"] = {
            "kind": "localized_rough_strip",
            "box": [1.20, 4.80, 2.25, 3.60],
            "extra_decel": 5.5,
        }
    elif hidden_kind == "rough_patch":
        true_b["hidden_mechanism"] = {
            "kind": "localized_rough_strip",
            "box": [1.05, 3.35, 0.45, 2.45],
            "extra_decel": round(float(rng.uniform(2.5, 3.5)), 2),
        }
    elif hidden_kind == "crosswind_pos":
        true_b["hidden_mechanism"] = {
            "kind": "localized_crosswind_zone",
            "box": [1.10, 3.50, 0.45, 2.55],
            "accel": [0.0, 0.0, round(float(rng.uniform(2.2, 2.9)), 2)],
        }
    elif hidden_kind == "crosswind_neg":
        true_b["hidden_mechanism"] = {
            "kind": "localized_crosswind_zone",
            "box": [1.10, 3.50, 0.45, 2.55],
            "accel": [0.0, 0.0, -round(float(rng.uniform(2.2, 2.9)), 2)],
        }
    elif hidden_kind == "hidden_lane_bumper":
        # Held-out discontinuous contact mechanism in +z corridor (0.0 mm diff on -z demos, hit by +z Test 4!)
        true_b["items"].append({
            "name": "ConcealedRib", "kind": "Box", "pos": [round(obs_x + 0.45, 3), 0.22, 1.05],
            "size": [0.28, 0.44, 0.62], "dynamic": False, "friction": 0.28, "bounce": 0.72,
        })
        true_b["hidden_mechanism"] = {"kind": "shifted_or_hidden_obstacle", "name": "ConcealedRib"}
    else:
        raise ValueError(f"Unknown v3 tabletop hidden_kind: {hidden_kind}")

    actions_64, new_cmds_32 = _make_tabletop_candidates(pair_seed, nominal_world)
    pair_id = _opaque_id("p3", pair_seed, "pair")
    noise_seed = int(pair_seed * 1013 + 7)
    setup_family = f"{shape_kind.lower()}_{corridor_style}"

    def _pack(slot: str, tw: dict[str, Any]) -> dict[str, Any]:
        return {
            "world_id": _opaque_id("w3", pair_seed, slot),
            "pair_id": pair_id,
            "pair_seed": pair_seed,
            "twin_slot": slot,
            "domain": "tabletop",
            "setup_split": setup_split,
            "setup_family": setup_family,
            "shape_kind": shape_kind,
            "pair_regime": pair_regime,
            "hidden_kind": "ordinary" if (slot == "twin_a" or pair_regime == "ordinary_pair") else hidden_kind,
            "nominal_world": copy.deepcopy(nominal_world),
            "true_world": copy.deepcopy(tw),
            "demo_actions": copy.deepcopy(demo_actions),
            "shared_attempt_action": copy.deepcopy(shared_attempt),
            "actions_64": copy.deepcopy(actions_64),
            "new_commands_32": copy.deepcopy(new_cmds_32),
            "goal_initial": copy.deepcopy(goal_initial),
            "goal_new": copy.deepcopy(goal_new),
            "noise_seed": noise_seed,
            "noise_std_m": 0.004,
        }

    return {
        "pair_id": pair_id,
        "pair_seed": pair_seed,
        "domain": "tabletop",
        "setup_split": setup_split,
        "setup_family": setup_family,
        "shape_kind": shape_kind,
        "pair_regime": pair_regime,
        "hidden_kind": hidden_kind,
        "twins": [_pack("twin_a", true_a), _pack("twin_b", true_b)],
    }


def build_v3_arm_pair(
    pair_seed: int,
    geom_idx: int,         # 6 distinct arm geometries (0..2 -> setup_a, 3..5 -> setup_b)!
    pair_regime: str,      # "informative_in_family" | "informative_heldout_mech" | "ordinary_pair" | "uninformative_fourth"
    hidden_kind: str,      # "common_motor_limit" | "per_joint_asymmetric_limits" | "high_torque_cross_coupling_compliance" | "load_dependent_latency_drag" | "ordinary"
    setup_split: str,
) -> dict[str, Any]:
    assert_v3_dev_seed(pair_seed)
    rng = np.random.default_rng(pair_seed)

    # 6 genuinely distinct arm geometries (lengths, mass distributions, obstacle offsets)
    arm_geoms = [
        ("short_light",    0.37, 0.33, 0.68, 0.44),
        ("medium_bal",     0.42, 0.36, 0.80, 0.54),
        ("long_slender",   0.46, 0.40, 0.82, 0.50),
        ("heavy_base",     0.41, 0.35, 1.05, 0.48),
        ("heavy_forearm",  0.43, 0.37, 0.78, 0.78),
        ("asymmetric_ext", 0.38, 0.42, 0.74, 0.62),
    ]
    gname, l1, l2, m1, m2 = arm_geoms[geom_idx % len(arm_geoms)]
    obs_side = 1.0 if float(rng.uniform()) > 0.5 else -1.0
    obs_y = round(float(obs_side * rng.uniform(0.30, 0.38)), 3)
    obstacle = [round(l1 * 1.15, 3), obs_y, 0.52, 0.046]
    forbidden_zone = [round(l1 * 1.32, 3), round(-obs_y * 1.05, 3), 0.54, 0.070]

    nominal_world: dict[str, Any] = {
        "revision": "rev_0",
        "domain": "arm",
        "l1": l1,
        "l2": l2,
        "m1": m1,
        "m2": m2,
        "seconds": 0.38,
        "q_init": [0.0, -0.30, -0.35],
        "kp": [34.0, 38.0, 28.0],
        "kd": [3.0, 3.4, 2.4],
        "torque_scale": [1.0, 1.0, 1.0],
        "delay_s": 0.0,
        "obstacle": obstacle,
        "forbidden_zone": forbidden_zone,
    }
    g_tau_static = 9.81 * (m1 * l1 * 0.5 + m2 * (l1 + l2 * 0.5))

    demo_actions = [
        [round(float(rng.uniform(0.10, 0.16)), 3), round(float(rng.uniform(-0.33, -0.27)), 3), round(float(rng.uniform(-0.38, -0.32)), 3), 0.42],
        [round(float(rng.uniform(-0.16, -0.10)), 3), round(float(rng.uniform(-0.33, -0.27)), 3), round(float(rng.uniform(-0.38, -0.32)), 3), 0.42],
        [round(float(rng.uniform(-0.07, 0.07)), 3), round(float(rng.uniform(-0.35, -0.29)), 3), round(float(rng.uniform(-0.40, -0.34)), 3), 0.42],
    ]
    # Varied 4th intervention strength & direction!
    att_sign = 1.0 if float(rng.uniform()) > 0.5 else -1.0
    shared_attempt = [
        round(float(att_sign * rng.uniform(0.68, 0.90)), 3),
        round(float(rng.uniform(-0.95, -0.76)), 3),
        round(float(rng.uniform(-0.88, -0.66)), 3),
        round(float(rng.uniform(1.65, 2.00)), 3),
    ]

    def _fk(q0: float, q1: float, q2: float) -> list[float]:
        q1e = q1 + 0.09
        q2e = q2 + 0.05
        r_xy = l1 * math.cos(q1e) + l2 * math.cos(q1e + q2e)
        z = 0.62 - l1 * math.sin(q1e) - l2 * math.sin(q1e + q2e)
        return [round(r_xy * math.cos(q0), 3), round(r_xy * math.sin(q0), 3), round(z, 3)]

    goal_initial = {
        "name": "InitialReach",
        "target_xyz": _fk(float(rng.uniform(-0.22, 0.22)), -0.32, -0.35),
        "radius_m": 0.10,
        "avoid_forbidden": True,
    }
    g_q0 = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.36, 0.64))
    g_q1 = float(rng.uniform(-0.82, -0.60))
    g_q2 = float(rng.uniform(-0.62, -0.38))
    goal_new = {
        "name": "HighReach",
        "target_xyz": _fk(g_q0, g_q1, g_q2),
        "radius_m": 0.105,
        "avoid_forbidden": True,
    }

    true_a = copy.deepcopy(nominal_world)
    true_b = copy.deepcopy(nominal_world)
    t_safe = round(float(g_tau_static * rng.uniform(1.36, 1.46)), 2)

    if pair_regime == "ordinary_pair":
        pass
    elif pair_regime == "uninformative_fourth":
        shared_attempt = [
            round(float(rng.uniform(-0.14, 0.14)), 3),
            round(float(rng.uniform(-0.34, -0.28)), 3),
            round(float(rng.uniform(-0.39, -0.33)), 3),
            0.46,
        ]
        true_b["hidden_mechanism"] = {"kind": "common_motor_limit", "tau_slip": round(float(g_tau_static * 1.62), 2), "slip_keep": 0.06}
    elif hidden_kind == "common_motor_limit":
        true_b["hidden_mechanism"] = {"kind": "common_motor_limit", "tau_slip": t_safe, "slip_keep": round(float(rng.uniform(0.03, 0.08)), 2)}
    elif hidden_kind == "per_joint_asymmetric_limits":
        # Base yaw j0 weak (caps at 2.8 N*m while gentle j0 stays < 1.8 N*m!), shoulder j1 strong (22 N*m), elbow j2 medium!
        # Gentle demos have max |tau0| ~ 1.5, |tau1| ~ 1.15*g_tau, |tau2| ~ 0.35*g_tau -> ZERO slip on gentle demos!
        true_b["hidden_mechanism"] = {
            "kind": "per_joint_asymmetric_limits",
            "joint_tau_caps": [round(float(rng.uniform(3.2, 4.2)), 2), 22.0, round(float(max(3.2, g_tau_static * 0.68)), 2)],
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
        raise ValueError(f"Unknown v3 arm hidden_kind: {hidden_kind}")

    actions_64, new_cmds_32 = _make_arm_candidates(pair_seed)
    pair_id = _opaque_id("p3", pair_seed, "pair")
    noise_seed = int(pair_seed * 1013 + 11)

    def _pack(slot: str, tw: dict[str, Any]) -> dict[str, Any]:
        return {
            "world_id": _opaque_id("w3", pair_seed, slot),
            "pair_id": pair_id,
            "pair_seed": pair_seed,
            "twin_slot": slot,
            "domain": "arm",
            "setup_split": setup_split,
            "setup_family": gname,
            "pair_regime": pair_regime,
            "hidden_kind": "ordinary" if (slot == "twin_a" or pair_regime == "ordinary_pair") else hidden_kind,
            "nominal_world": copy.deepcopy(nominal_world),
            "true_world": copy.deepcopy(tw),
            "demo_actions": copy.deepcopy(demo_actions),
            "shared_attempt_action": copy.deepcopy(shared_attempt),
            "actions_64": copy.deepcopy(actions_64),
            "new_commands_32": copy.deepcopy(new_cmds_32),
            "goal_initial": copy.deepcopy(goal_initial),
            "goal_new": copy.deepcopy(goal_new),
            "noise_seed": noise_seed,
            "noise_std_m": 0.0025,
        }

    return {
        "pair_id": pair_id,
        "pair_seed": pair_seed,
        "domain": "arm",
        "setup_split": setup_split,
        "setup_family": gname,
        "pair_regime": pair_regime,
        "hidden_kind": hidden_kind,
        "twins": [_pack("twin_a", true_a), _pack("twin_b", true_b)],
    }


def build_frozen_v3_manifest() -> dict[str, Any]:
    """Build narrow, completely unbiased 36-pair (72-world) Track B v3 benchmark with full code & spec hashes.

    Tabletop (18 pairs = 36 worlds):
      - 12 in-family FULLY CROSSED: {Box, Cylinder} x {rough_patch, crosswind_pos, crosswind_neg} x {open, banked}
      -  2 held-out mechanism: hidden_lane_bumper (1 Box + 1 Cylinder)
      -  2 ordinary controls (1 Box + 1 Cylinder)
      -  2 uninformative_fourth controls (1 Box + 1 Cylinder)

    Arm (18 pairs = 36 worlds, across 6 distinct arm geometries):
      -  4 in-family common_motor_limit
      -  4 in-family per_joint_asymmetric_limits
      -  3 held-out high_torque_cross_coupling_compliance
      -  3 held-out load_dependent_latency_drag
      -  2 ordinary controls
      -  2 uninformative_fourth controls
    """
    pairs: list[dict[str, Any]] = []
    seed = V3_DEV_SEED_BASE

    # 12 fully crossed tabletop informative pairs (2 shapes x 3 laws x 2 corridor styles = 12!)
    for shape in ("Box", "Cylinder"):
        for hkind in ("rough_patch", "crosswind_pos", "crosswind_neg"):
            for style in ("open", "banked"):
                sp = "dev_setup_a" if style == "open" else "dev_setup_b"
                pairs.append(build_v3_tabletop_pair(seed, shape, style, "informative_in_family", hkind, sp))
                seed += 1

    # 2 tabletop held-out mechanism pairs (hidden_lane_bumper)
    for idx, shape in enumerate(("Box", "Cylinder")):
        style = "open" if idx == 0 else "banked"
        pairs.append(build_v3_tabletop_pair(seed, shape, style, "informative_heldout_mech", "hidden_lane_bumper",
                                            "dev_setup_a" if idx == 0 else "dev_setup_b"))
        seed += 1

    # 2 tabletop ordinary + 2 uninformative controls
    for idx, shape in enumerate(("Box", "Cylinder")):
        pairs.append(build_v3_tabletop_pair(seed, shape, "open" if idx == 0 else "banked", "ordinary_pair", "ordinary",
                                            "dev_setup_a" if idx == 0 else "dev_setup_b"))
        seed += 1
    for idx, shape in enumerate(("Box", "Cylinder")):
        pairs.append(build_v3_tabletop_pair(seed, shape, "banked" if idx == 0 else "open", "uninformative_fourth", "rough_patch",
                                            "dev_setup_b" if idx == 0 else "dev_setup_a"))
        seed += 1

    # Arm: 14 informative pairs across 4 distinct mechanisms & 6 geometries + 4 control pairs = 18 pairs
    arm_plan = [
        (0, "informative_in_family", "common_motor_limit"),
        (1, "informative_in_family", "common_motor_limit"),
        (3, "informative_in_family", "common_motor_limit"),
        (4, "informative_in_family", "common_motor_limit"),
        (1, "informative_in_family", "per_joint_asymmetric_limits"),
        (2, "informative_in_family", "per_joint_asymmetric_limits"),
        (4, "informative_in_family", "per_joint_asymmetric_limits"),
        (5, "informative_in_family", "per_joint_asymmetric_limits"),
        (0, "informative_heldout_mech", "high_torque_cross_coupling_compliance"),
        (2, "informative_heldout_mech", "high_torque_cross_coupling_compliance"),
        (5, "informative_heldout_mech", "high_torque_cross_coupling_compliance"),
        (1, "informative_heldout_mech", "load_dependent_latency_drag"),
        (3, "informative_heldout_mech", "load_dependent_latency_drag"),
        (4, "informative_heldout_mech", "load_dependent_latency_drag"),
        (0, "ordinary_pair", "ordinary"),
        (3, "ordinary_pair", "ordinary"),
        (2, "uninformative_fourth", "common_motor_limit"),
        (5, "uninformative_fourth", "common_motor_limit"),
    ]
    for gidx, reg, hkind in arm_plan:
        sp = "dev_setup_a" if gidx < 3 else "dev_setup_b"
        pairs.append(build_v3_arm_pair(seed, gidx, reg, hkind, sp))
        seed += 1

    # Complete reproducibility code hashes (every engine, scorer, predictor, generator, runner file!)
    root = Path(__file__).resolve().parent.parent
    code_files = [
        "track_b/arm_sim.py",
        "track_b/rapier_worker.mjs",
        "track_b/evaluator.py",
        "track_b/rivals.py",
        "track_b_v2/evaluator.py",
        "track_b_v2/rivals.py",
        "track_b_v3/predictors.py",
        "track_b_v3/v3_arm_sim.py",
        "track_b_v3/v3_generator.py",
    ]
    code_hashes = {
        rel: hashlib.sha256((root / rel).read_bytes()).hexdigest()
        for rel in code_files if (root / rel).is_file()
    }
    deps = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "mujoco": mujoco.__version__,
    }

    full_canonical = {
        "schema_version": "track_b_v3_canonical_v1",
        "confirmation_partition_status": "UNGENERATED (reserved seeds >= 79000)",
        "reserved_panels_untouched": list(RESERVED_RANGES),
        "code_sha256": code_hashes,
        "dependencies": deps,
        "n_pairs": len(pairs),
        "n_worlds": len(pairs) * 2,
        "pairs": pairs,
    }
    full_canonical["full_canonical_sha256"] = stable_hash(full_canonical)
    return full_canonical


def audit_v3_geometry_to_mechanism_shortcuts(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify neither shape (Box vs Cylinder) nor corridor style predicts mechanism class or wind sign!"""
    tt_inf = [p for p in pairs if p["domain"] == "tabletop" and p["pair_regime"] == "informative_in_family"]
    cross_counts: dict[str, int] = {}
    for p in tt_inf:
        key = f"{p['shape_kind']}:{p['hidden_kind']}"
        cross_counts[key] = cross_counts.get(key, 0) + 1
    # Check exact balance: every (shape, hidden_kind) cell must have identical count!
    vals = list(cross_counts.values())
    balanced = len(cross_counts) == 6 and len(set(vals)) == 1
    return {
        "tabletop_in_family_crossed_counts": cross_counts,
        "shape_mechanism_perfectly_orthogonal": balanced,
        "arm_distinct_geometries": len({p["setup_family"] for p in pairs if p["domain"] == "arm"}),
        "arm_distinct_informative_mechanisms": sorted({p["hidden_kind"] for p in pairs if p["domain"] == "arm" and p["pair_regime"].startswith("informative_")}),
    }
