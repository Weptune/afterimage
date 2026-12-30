"""Track B v4 Independent Development Split Generator & Immutable Freeze Command.

Fresh independent development seeds ONLY: 77001..77048 (48 independent twin pairs = 96 worlds).
  - Strictly disjoint from v1 (71001..72999), pilot (74001..74999), v2 (75001..75999),
    v3 (76001..76999, dev forever), reserved panels, and confirmation (>=79000).
  - Reserves GENUINELY UNSEEN setups as well as GENUINELY UNSEEN mechanisms across BOTH domains:
      * Arm: 4 in-family setups (g0..g3) vs 4 completely disjoint unseen setups (g4..g7),
             crossed with in-family mechanisms (common_motor_limit, per_joint_asymmetric_limits)
             AND unseen mechanisms (high_torque_cross_coupling_compliance, load_dependent_latency_drag)!
      * Tabletop: {Box, Cylinder} x {rough_patch, crosswind_pos, crosswind_neg} crossed across
             in-family setups vs unseen setups, PLUS unseen mechanism (hidden_lane_bumper)!
  - Includes 8 ordinary control pairs (16 worlds) + 4 uninformative/silent control pairs (8 worlds).
  - Randomized twin presentation order, unique per-world revision strings, zero ID/order shortcuts.
  - One predeclared primary objective (goal_new) per independent pair for pair-clustered inference.
  - Separate freeze command: refuses to overwrite any existing manifest file!
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from track_b.manifest import RESERVED_RANGES, stable_hash
from track_b_v2.generator import _make_arm_candidates, _make_tabletop_candidates

V4_DEV_SEED_BASE = 77001

FORBIDDEN_HISTORICAL_RANGES = (
    (71001, 72999),  # v1
    (74001, 74999),  # v2 pilot
    (75001, 75999),  # v2 dev
    (76001, 76999),  # v3 dev (kept as development forever!)
)

TRACKED_SOURCE_FILES = [
    "track_b/manifest.py",
    "track_b/arm_sim.py",
    "track_b/rapier_client.py",
    "track_b/rapier_worker.mjs",
    "track_b/evaluator.py",
    "track_b/rivals.py",
    "track_b_v2/generator.py",
    "track_b_v2/evaluator.py",
    "track_b_v2/rivals.py",
    "track_b_v3/predictors.py",
    "track_b_v3/v3_arm_sim.py",
    "track_b_v4/harness.py",
    "track_b_v4/freeze_v4.py",
    "track_b_v4/scorer_v4.py",
]


def assert_v4_fresh_dev_seed(seed: int) -> None:
    for lo, hi in RESERVED_RANGES:
        if lo <= seed <= hi:
            raise ValueError(f"Seed {seed} overlaps reserved panel [{lo}, {hi}]!")
    if seed >= 79000:
        raise ValueError(f"Seed {seed} falls in ungenerated confirmation partition >=79000!")
    for lo, hi in FORBIDDEN_HISTORICAL_RANGES:
        if lo <= seed <= hi:
            raise ValueError(f"Seed {seed} overlaps historical dev range [{lo}, {hi}]!")


def _opaque(prefix: str, seed: int, tag: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'track_b_v4:{seed}:{tag}'.encode()).hexdigest()[:10]}"


def _build_v4_tabletop_pair(
    pair_seed: int,
    shape_kind: str,
    setup_tier: str,     # "in_family_setup" | "unseen_setup"
    mech_tier: str,      # "in_family_mech" | "unseen_mech" | "ordinary_control" | "silent_control"
    hidden_kind: str,
) -> dict[str, Any]:
    assert_v4_fresh_dev_seed(pair_seed)
    rng = np.random.default_rng(pair_seed)

    if setup_tier == "in_family_setup":
        corridor = "open" if (pair_seed % 2 == 0) else "banked"
        floor_fric = round(float(rng.uniform(0.19, 0.24)), 3)
        mass = round(float(rng.uniform(0.85, 1.15)), 3)
        obs_x = round(float(rng.uniform(1.95, 2.25)), 3)
        wall_z = -2.25
        setup_family = f"tt_in_{shape_kind.lower()}_{corridor}"
    else:
        # Genuinely unseen tabletop setup: wider/shifted geometry, higher mass/friction regime!
        corridor = "banked_wide" if (pair_seed % 2 == 0) else "open_shifted"
        floor_fric = round(float(rng.uniform(0.245, 0.29)), 3)
        mass = round(float(rng.uniform(1.22, 1.55)), 3)
        obs_x = round(float(rng.uniform(2.30, 2.55)), 3)
        wall_z = -2.45
        setup_family = f"tt_unseen_{shape_kind.lower()}_{corridor}"

    obs_z = round(float(rng.uniform(-0.18, 0.18)), 3)
    items: list[dict[str, Any]] = [
        {"name": "ActorObj", "kind": shape_kind, "pos": [0.0, 0.16, 0.0], "size": [0.36, 0.30, 0.36],
         "dynamic": True, "mass": mass, "friction": floor_fric, "bounce": 0.38, "drag": 0.04},
        {"name": "CenterPillar", "kind": "Box", "pos": [obs_x, 0.35, obs_z], "size": [0.40, 0.70, 0.62],
         "dynamic": False, "friction": 0.25, "bounce": 0.55},
        {"name": "BankWall", "kind": "Box", "pos": [2.7, 0.40, wall_z], "size": [5.2, 0.80, 0.25],
         "dynamic": False, "friction": 0.22, "bounce": 0.70},
    ]
    if "banked" in corridor:
        items.append({
            "name": "UpperWall", "kind": "Box", "pos": [2.8, 0.40, 2.75 if "wide" in corridor else 2.65],
            "size": [5.2, 0.80, 0.25], "dynamic": False, "friction": 0.22, "bounce": 0.70,
        })

    forbidden_zone = {
        "cx": round(obs_x + float(rng.uniform(0.85, 1.20)), 3),
        "cz": round(float(rng.uniform(-1.75, -1.35)), 3),
        "hx": 0.34, "hz": 0.34,
    }
    rev_str = _opaque("rev", pair_seed, "tt")
    nominal_world: dict[str, Any] = {
        "revision": rev_str,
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

    demo_actions = [
        [round(float(rng.uniform(3.3, 4.1)), 3), 0.0, round(float(rng.uniform(-1.65, -1.25)), 3)],
        [round(float(rng.uniform(4.1, 4.9)), 3), 0.0, round(float(rng.uniform(-2.05, -1.65)), 3)],
        [round(float(rng.uniform(2.8, 3.4)), 3), 0.0, round(float(rng.uniform(-1.35, -0.98)), 3)],
    ]
    shared_attempt = [round(float(rng.uniform(4.80, 5.65)), 3), 0.0, round(float(rng.uniform(1.60, 2.08)), 3)]
    goal_new = {
        "name": "PrimaryDeliveryMark",
        "target_xz": [round(obs_x + float(rng.uniform(1.30, 1.90)), 3), round(float(rng.uniform(1.35, 1.85)), 3)],
        "radius_m": 0.64,
        "avoid_forbidden": True,
    }

    true_a = copy.deepcopy(nominal_world)
    true_b = copy.deepcopy(nominal_world)
    if mech_tier == "ordinary_control":
        pass
    elif mech_tier == "silent_control":
        shared_attempt = [round(float(rng.uniform(4.2, 4.7)), 3), 0.0, round(float(rng.uniform(1.15, 1.38)), 3)]
        true_b["hidden_mechanism"] = {"kind": "localized_rough_strip", "box": [1.20, 4.80, 2.25, 3.60], "extra_decel": 5.5}
    elif hidden_kind == "rough_patch":
        true_b["hidden_mechanism"] = {"kind": "localized_rough_strip", "box": [1.05, 3.35, 0.45, 2.45], "extra_decel": round(float(rng.uniform(2.5, 3.5)), 2)}
    elif hidden_kind == "crosswind_pos":
        true_b["hidden_mechanism"] = {"kind": "localized_crosswind_zone", "box": [1.10, 3.50, 0.45, 2.55], "accel": [0.0, 0.0, round(float(rng.uniform(2.2, 2.9)), 2)]}
    elif hidden_kind == "crosswind_neg":
        true_b["hidden_mechanism"] = {"kind": "localized_crosswind_zone", "box": [1.10, 3.50, 0.45, 2.55], "accel": [0.0, 0.0, -round(float(rng.uniform(2.2, 2.9)), 2)]}
    elif hidden_kind == "hidden_lane_bumper":
        true_b["items"].append({
            "name": "ConcealedRib", "kind": "Box", "pos": [round(obs_x + 0.45, 3), 0.22, 1.05],
            "size": [0.28, 0.44, 0.62], "dynamic": False, "friction": 0.28, "bounce": 0.72,
        })
        true_b["hidden_mechanism"] = {"kind": "shifted_or_hidden_obstacle", "name": "ConcealedRib"}
    else:
        raise ValueError(f"Unknown tabletop hidden_kind: {hidden_kind}")

    actions_64, new_cmds_32 = _make_tabletop_candidates(pair_seed, nominal_world)
    pair_id = _opaque("p4", pair_seed, "pair")
    noise_seed = int(pair_seed * 1019 + 5)

    def _pack(slot: str, tw: dict[str, Any]) -> dict[str, Any]:
        return {
            "world_id": _opaque("w4", pair_seed, slot),
            "pair_id": pair_id,
            "pair_seed": pair_seed,
            "twin_slot": slot,
            "domain": "tabletop",
            "setup_tier": setup_tier,
            "mech_tier": mech_tier,
            "setup_family": setup_family,
            "shape_kind": shape_kind,
            "hidden_kind": "ordinary" if (slot == "twin_a" or mech_tier == "ordinary_control") else hidden_kind,
            "nominal_world": copy.deepcopy(nominal_world),
            "true_world": copy.deepcopy(tw),
            "demo_actions": copy.deepcopy(demo_actions),
            "shared_attempt_action": copy.deepcopy(shared_attempt),
            "actions_64": copy.deepcopy(actions_64),
            "new_commands_32": copy.deepcopy(new_cmds_32),
            "goal_new": copy.deepcopy(goal_new),
            "noise_seed": noise_seed,
            "noise_std_m": 0.004,
        }

    # Randomize twin presentation order per pair!
    twins = [_pack("twin_a", true_a), _pack("twin_b", true_b)]
    if bool(rng.integers(0, 2)):
        twins.reverse()
    return {
        "pair_id": pair_id, "pair_seed": pair_seed, "domain": "tabletop",
        "setup_tier": setup_tier, "mech_tier": mech_tier, "setup_family": setup_family,
        "shape_kind": shape_kind, "hidden_kind": hidden_kind, "twins": twins,
    }


def _build_v4_arm_pair(
    pair_seed: int,
    geom_idx: int,       # 0..3 = in_family_setup, 4..7 = genuinely unseen_setup!
    setup_tier: str,
    mech_tier: str,      # "in_family_mech" | "unseen_mech" | "ordinary_control" | "silent_control"
    hidden_kind: str,
) -> dict[str, Any]:
    assert_v4_fresh_dev_seed(pair_seed)
    rng = np.random.default_rng(pair_seed)

    # 8 disjoint arm setups: 0..3 strictly in-family, 4..7 strictly unseen!
    arm_geoms = [
        ("arm_in_short",    0.37, 0.33, 0.68, 0.44),
        ("arm_in_medium",   0.42, 0.36, 0.80, 0.54),
        ("arm_in_long",     0.46, 0.40, 0.82, 0.50),
        ("arm_in_hbase",    0.41, 0.35, 1.02, 0.48),
        # Genuinely unseen arm setups (disjoint geometries & mass ratios!)
        ("arm_un_hfore",    0.43, 0.38, 0.76, 0.84),
        ("arm_un_asym",     0.36, 0.43, 0.74, 0.64),
        ("arm_un_ultral",   0.48, 0.36, 0.92, 0.60),
        ("arm_un_compacth", 0.35, 0.34, 0.96, 0.70),
    ]
    gname, l1, l2, m1, m2 = arm_geoms[geom_idx]
    obs_side = 1.0 if float(rng.uniform()) > 0.5 else -1.0
    obs_y = round(float(obs_side * rng.uniform(0.30, 0.38)), 3)
    obstacle = [round(l1 * 1.15, 3), obs_y, 0.52, 0.046]
    forbidden_zone = [round(l1 * 1.32, 3), round(-obs_y * 1.05, 3), 0.54, 0.070]
    rev_str = _opaque("rev", pair_seed, "arm")

    nominal_world: dict[str, Any] = {
        "revision": rev_str,
        "domain": "arm",
        "l1": l1, "l2": l2, "m1": m1, "m2": m2,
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

    g_q0 = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.36, 0.64))
    g_q1 = float(rng.uniform(-0.82, -0.60))
    g_q2 = float(rng.uniform(-0.62, -0.38))
    goal_new = {
        "name": "PrimaryHighReach",
        "target_xyz": _fk(g_q0, g_q1, g_q2),
        "radius_m": 0.105,
        "avoid_forbidden": True,
    }

    true_a = copy.deepcopy(nominal_world)
    true_b = copy.deepcopy(nominal_world)
    t_safe = round(float(g_tau_static * rng.uniform(1.36, 1.46)), 2)

    if mech_tier == "ordinary_control":
        pass
    elif mech_tier == "silent_control":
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
        raise ValueError(f"Unknown arm hidden_kind: {hidden_kind}")

    actions_64, new_cmds_32 = _make_arm_candidates(pair_seed)
    pair_id = _opaque("p4", pair_seed, "pair")
    noise_seed = int(pair_seed * 1019 + 11)

    def _pack(slot: str, tw: dict[str, Any]) -> dict[str, Any]:
        return {
            "world_id": _opaque("w4", pair_seed, slot),
            "pair_id": pair_id,
            "pair_seed": pair_seed,
            "twin_slot": slot,
            "domain": "arm",
            "setup_tier": setup_tier,
            "mech_tier": mech_tier,
            "setup_family": gname,
            "hidden_kind": "ordinary" if (slot == "twin_a" or mech_tier == "ordinary_control") else hidden_kind,
            "nominal_world": copy.deepcopy(nominal_world),
            "true_world": copy.deepcopy(tw),
            "demo_actions": copy.deepcopy(demo_actions),
            "shared_attempt_action": copy.deepcopy(shared_attempt),
            "actions_64": copy.deepcopy(actions_64),
            "new_commands_32": copy.deepcopy(new_cmds_32),
            "goal_new": copy.deepcopy(goal_new),
            "noise_seed": noise_seed,
            "noise_std_m": 0.0025,
        }

    twins = [_pack("twin_a", true_a), _pack("twin_b", true_b)]
    if bool(rng.integers(0, 2)):
        twins.reverse()
    return {
        "pair_id": pair_id, "pair_seed": pair_seed, "domain": "arm",
        "setup_tier": setup_tier, "mech_tier": mech_tier, "setup_family": gname,
        "hidden_kind": hidden_kind, "twins": twins,
    }


def _git_head_and_dirty(root: Path) -> tuple[str, bool]:
    try:
        head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--", "track_b", "track_b_v2", "track_b_v3", "track_b_v4"], text=True).strip())
        return head, dirty
    except Exception:
        return "unknown", True


def _node_version() -> str:
    try:
        return subprocess.check_output(["node", "--version"], text=True).strip()
    except Exception:
        return "unknown"


def build_v4_manifest_object(root: Path | None = None) -> dict[str, Any]:
    """Build the 48-pair (96-world) independent v4 dev comparison manifest with complete code & dep hashes."""
    repo_root = root or Path(__file__).resolve().parent.parent
    pairs: list[dict[str, Any]] = []
    seed = V4_DEV_SEED_BASE

    # ---- Tabletop (24 pairs = 48 worlds) ----
    # 12 in-family mech crossed {Box, Cylinder} x {rough, wind+, wind-} x {in_family_setup, unseen_setup}
    for shape in ("Box", "Cylinder"):
        for hk in ("rough_patch", "crosswind_pos", "crosswind_neg"):
            for stier in ("in_family_setup", "unseen_setup"):
                pairs.append(_build_v4_tabletop_pair(seed, shape, stier, "in_family_mech", hk))
                seed += 1
    # 4 unseen tabletop mechanism (hidden_lane_bumper) crossed {Box, Cylinder} x {in_family_setup, unseen_setup}
    for shape in ("Box", "Cylinder"):
        for stier in ("in_family_setup", "unseen_setup"):
            pairs.append(_build_v4_tabletop_pair(seed, shape, stier, "unseen_mech", "hidden_lane_bumper"))
            seed += 1
    # 4 ordinary tabletop controls + 2 silent tabletop controls -> wait: 12+4+6=22, add 2 more ordinary to make 24!
    for idx, (shape, stier) in enumerate([
        ("Box", "in_family_setup"), ("Cylinder", "in_family_setup"),
        ("Box", "unseen_setup"), ("Cylinder", "unseen_setup"),
        ("Box", "unseen_setup"), ("Cylinder", "in_family_setup"),
    ]):
        pairs.append(_build_v4_tabletop_pair(seed, shape, stier, "ordinary_control", "ordinary"))
        seed += 1
    for shape, stier in [("Box", "in_family_setup"), ("Cylinder", "unseen_setup")]:
        pairs.append(_build_v4_tabletop_pair(seed, shape, stier, "silent_control", "rough_patch"))
        seed += 1

    # ---- Arm (24 pairs = 48 worlds) ----
    # 2x2 crossed: {in_family_setup g0..g3, unseen_setup g4..g7} x {common_limit, asym_limits, cross_coupling, latency_drag}
    arm_plan = [
        # In-family mechanisms across in_family_setups (4) & unseen_setups (4)
        (0, "in_family_setup", "in_family_mech", "common_motor_limit"),
        (1, "in_family_setup", "in_family_mech", "common_motor_limit"),
        (4, "unseen_setup",    "in_family_mech", "common_motor_limit"),
        (5, "unseen_setup",    "in_family_mech", "common_motor_limit"),
        (2, "in_family_setup", "in_family_mech", "per_joint_asymmetric_limits"),
        (3, "in_family_setup", "in_family_mech", "per_joint_asymmetric_limits"),
        (6, "unseen_setup",    "in_family_mech", "per_joint_asymmetric_limits"),
        (7, "unseen_setup",    "in_family_mech", "per_joint_asymmetric_limits"),
        # Unseen mechanisms across in_family_setups (4) & unseen_setups (4)
        (0, "in_family_setup", "unseen_mech", "high_torque_cross_coupling_compliance"),
        (2, "in_family_setup", "unseen_mech", "high_torque_cross_coupling_compliance"),
        (4, "unseen_setup",    "unseen_mech", "high_torque_cross_coupling_compliance"),
        (6, "unseen_setup",    "unseen_mech", "high_torque_cross_coupling_compliance"),
        (1, "in_family_setup", "unseen_mech", "load_dependent_latency_drag"),
        (3, "in_family_setup", "unseen_mech", "load_dependent_latency_drag"),
        (5, "unseen_setup",    "unseen_mech", "load_dependent_latency_drag"),
        (7, "unseen_setup",    "unseen_mech", "load_dependent_latency_drag"),
        # 6 ordinary arm controls + 2 silent arm controls (total 12 ordinary pairs = 24 worlds!)
        (0, "in_family_setup", "ordinary_control", "ordinary"),
        (1, "in_family_setup", "ordinary_control", "ordinary"),
        (4, "unseen_setup",    "ordinary_control", "ordinary"),
        (5, "unseen_setup",    "ordinary_control", "ordinary"),
        (6, "unseen_setup",    "ordinary_control", "ordinary"),
        (7, "unseen_setup",    "ordinary_control", "ordinary"),
        (2, "in_family_setup", "silent_control", "common_motor_limit"),
        (6, "unseen_setup",    "silent_control", "common_motor_limit"),
    ]
    for gidx, stier, mtier, hk in arm_plan:
        pairs.append(_build_v4_arm_pair(seed, gidx, stier, mtier, hk))
        seed += 1

    code_hashes = {}
    for rel in TRACKED_SOURCE_FILES:
        fp = repo_root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Required tracked source file missing: {rel}")
        code_hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()

    try:
        import torch
        torch_ver = torch.__version__
    except Exception:
        torch_ver = "unavailable"

    head, dirty = _git_head_and_dirty(repo_root)
    deps = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "mujoco": mujoco.__version__,
        "torch": torch_ver,
        "node": _node_version(),
    }

    manifest = {
        "schema_version": "track_b_v4_frozen_manifest_v1",
        "git_head_at_freeze": head,
        "source_dirty_at_freeze": dirty,
        "confirmation_partition_status": "UNGENERATED (reserved seeds >= 79000)",
        "reserved_panels_untouched": list(RESERVED_RANGES),
        "historical_dev_ranges_disjoint": list(FORBIDDEN_HISTORICAL_RANGES),
        "seed_range": [V4_DEV_SEED_BASE, seed - 1],
        "primary_objective_policy": "Exactly one predeclared primary goal (goal_new) per independent twin pair; pair-clustered inference.",
        "n_pairs": len(pairs),
        "n_worlds": len(pairs) * 2,
        "counts_by_tier": {
            f"{dom}:{st}:{mt}": sum(1 for p in pairs if p["domain"] == dom and p["setup_tier"] == st and p["mech_tier"] == mt)
            for dom in ("tabletop", "arm")
            for st in ("in_family_setup", "unseen_setup")
            for mt in ("in_family_mech", "unseen_mech", "ordinary_control", "silent_control")
        },
        "code_sha256": code_hashes,
        "dependencies": deps,
        "specs_sha256": stable_hash(pairs),
        "pairs": pairs,
    }
    manifest["canonical_freeze_sha256"] = stable_hash({k: v for k, v in manifest.items() if k != "pairs"})
    return manifest


def freeze_to_disk(out_path: Path, *, allow_existing: bool = False) -> dict[str, Any]:
    """Write an immutable frozen v4 manifest to disk. Refuses to overwrite existing manifests!"""
    if out_path.exists() and not allow_existing:
        raise FileExistsError(f"Refusing to overwrite immutable historical manifest: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m = build_v4_manifest_object()
    # Save public-safe summary metadata + canonical specs hash separately from full private specs!
    out_path.write_text(json.dumps({k: v for k, v in m.items() if k != "pairs"}, indent=2), encoding="utf-8")
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs_track_b_v4/v4_frozen_manifest.json")
    args = ap.parse_args()
    m = freeze_to_disk(Path(args.out), allow_existing=False)
    print(f"Froze immutable v4 manifest ({m['n_pairs']} pairs = {m['n_worlds']} worlds) -> {args.out}")
    print(f"  git_head={m['git_head_at_freeze'][:12]} dirty={m['source_dirty_at_freeze']}")
    print(f"  canonical_freeze_sha256={m['canonical_freeze_sha256']}")
    print(f"  specs_sha256={m['specs_sha256']}")


if __name__ == "__main__":
    main()
