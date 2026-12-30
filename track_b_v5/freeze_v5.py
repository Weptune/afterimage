"""Track B v5 Auditable, Unconfounded Independent Evaluation Split & Immutable Freeze.

Fixes EVERY split/audit issue identified in track-b-v4-review/REVIEW.md:
  - Fresh seeds 78001..78080 (80 independent seed units = 64 twin pairs + 16 genuinely
    independent ordinary control worlds = 144 worlds total). Strictly disjoint from
    training (70001..70999), v1-v4 (71001..77999), reserved panels, & confirmation (>=79000).
  - Arm (32 informative pairs): FULL 4x4 crossing of ALL 4 in-family setups x ALL 4 mechanisms
    AND ALL 4 unseen setups x ALL 4 mechanisms (zero geometry->mechanism shortcuts!).
  - Tabletop (28 informative pairs): corridor style ('open' vs 'banked') passed EXPLICITLY
    (100% decoupled from seed parity!); BOTH open & banked appear in EVERY tier!
  - Doubly-unseen intersection (unseen_setup AND unseen_mech): 16 independent pairs
    (8 tabletop + 8 arm = 32 worlds), cleanly separated from unseen_union (44 pairs = 88 worlds).
  - 16 genuinely independent ordinary control worlds (8 tabletop + 8 arm) — each has its OWN
    seed, noise draw, commands, and goal (zero duplicated twins!) so gross regressions and gross
    gains are counted without cancellation.
  - Pre-declares primary group ('unseen_union') & identical denominator for effect size and CI.
  - NEVER overwrites an existing frozen manifest; NEVER scores v5 worlds during freeze.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from track_b.manifest import RESERVED_RANGES, stable_hash
from track_b_v2.generator import _make_arm_candidates, _make_tabletop_candidates

V5_EVAL_SEED_BASE = 78001

FORBIDDEN_RANGES_V5 = (
    (70001, 70999),  # Training-only partition
    (71001, 72999),  # v1 dev
    (74001, 74999),  # v2 pilot
    (75001, 75999),  # v2 dev
    (76001, 76999),  # v3 dev (kept dev forever)
    (77001, 77999),  # v4 historical frozen reference
)

TRAINING_ALLOWED_MECHANISMS = {
    "tabletop": ["ordinary", "rough_patch", "crosswind_pos", "crosswind_neg"],
    "arm": ["ordinary", "common_motor_limit", "per_joint_asymmetric_limits"],
}
HELD_OUT_UNSEEN_MECHANISMS = {
    "tabletop": ["hidden_lane_bumper"],
    "arm": ["high_torque_cross_coupling_compliance", "load_dependent_latency_drag"],
}

TRACKED_V5_SOURCE_FILES = [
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
    "track_b_v4/model_v4.py",
    "track_b_v5/model_v5.py",
    "track_b_v5/harness_v5.py",
    "track_b_v5/freeze_v5.py",
    "track_b_v5/scorer_v5.py",
]

ARM_GEOMETRIES_V5 = [
    # 0..3 strictly in-family training/dev setups
    ("arm_in_short",    0.37, 0.33, 0.68, 0.44),
    ("arm_in_medium",   0.42, 0.36, 0.80, 0.54),
    ("arm_in_long",     0.46, 0.40, 0.82, 0.50),
    ("arm_in_hbase",    0.41, 0.35, 1.02, 0.48),
    # 4..7 genuinely unseen geometries & mass ratios (excluded from training!)
    ("arm_un_hfore",    0.43, 0.38, 0.76, 0.84),
    ("arm_un_asym",     0.36, 0.43, 0.74, 0.64),
    ("arm_un_ultral",   0.48, 0.36, 0.92, 0.60),
    ("arm_un_compacth", 0.35, 0.34, 0.96, 0.70),
]


def assert_v5_eval_seed(seed: int) -> None:
    for lo, hi in RESERVED_RANGES:
        if lo <= seed <= hi:
            raise ValueError(f"Seed {seed} overlaps reserved panel [{lo}, {hi}]!")
    if seed >= 79000:
        raise ValueError(f"Seed {seed} overlaps confirmation partition >=79000!")
    for lo, hi in FORBIDDEN_RANGES_V5:
        if lo <= seed <= hi:
            raise ValueError(f"Seed {seed} overlaps forbidden range [{lo}, {hi}]!")


def _opaque(prefix: str, seed: int, tag: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'track_b_v5:{seed}:{tag}'.encode()).hexdigest()[:10]}"


def _build_tabletop_unit(
    seed: int,
    shape_kind: str,
    corridor_style: str,  # EXPLICIT: "open" | "banked" — 100% decoupled from seed parity!
    setup_tier: str,      # "in_family_setup" | "unseen_setup"
    mech_tier: str,       # "in_family_mech" | "unseen_mech" | "silent_control" | "ordinary_independent"
    hidden_kind: str,
    *,
    bumper_variant: int = 0,
) -> dict[str, Any]:
    assert_v5_eval_seed(seed)
    assert corridor_style in ("open", "banked")
    rng = np.random.default_rng(seed)

    if setup_tier == "in_family_setup":
        floor_fric = round(float(rng.uniform(0.19, 0.24)), 3)
        mass = round(float(rng.uniform(0.85, 1.15)), 3)
        obs_x = round(float(rng.uniform(1.95, 2.25)), 3)
        wall_z = -2.25
        upper_z = 2.65
        setup_family = f"tt_in_{shape_kind.lower()}_{corridor_style}"
    else:
        floor_fric = round(float(rng.uniform(0.245, 0.29)), 3)
        mass = round(float(rng.uniform(1.22, 1.55)), 3)
        obs_x = round(float(rng.uniform(2.30, 2.55)), 3)
        wall_z = -2.45
        upper_z = 2.75
        setup_family = f"tt_unseen_{shape_kind.lower()}_{corridor_style}"

    obs_z = round(float(rng.uniform(-0.18, 0.18)), 3)
    items: list[dict[str, Any]] = [
        {"name": "ActorObj", "kind": shape_kind, "pos": [0.0, 0.16, 0.0], "size": [0.36, 0.30, 0.36],
         "dynamic": True, "mass": mass, "friction": floor_fric, "bounce": 0.38, "drag": 0.04},
        {"name": "CenterPillar", "kind": "Box", "pos": [obs_x, 0.35, obs_z], "size": [0.40, 0.70, 0.62],
         "dynamic": False, "friction": 0.25, "bounce": 0.55},
        {"name": "BankWall", "kind": "Box", "pos": [2.7, 0.40, wall_z], "size": [5.2, 0.80, 0.25],
         "dynamic": False, "friction": 0.22, "bounce": 0.70},
    ]
    if corridor_style == "banked":
        items.append({
            "name": "UpperWall", "kind": "Box", "pos": [2.8, 0.40, upper_z],
            "size": [5.2, 0.80, 0.25], "dynamic": False, "friction": 0.22, "bounce": 0.70,
        })

    forbidden_zone = {
        "cx": round(obs_x + float(rng.uniform(0.85, 1.20)), 3),
        "cz": round(float(rng.uniform(-1.75, -1.35)), 3),
        "hx": 0.34, "hz": 0.34,
    }
    rev_str = _opaque("rev", seed, "tt")
    nominal_world: dict[str, Any] = {
        "revision": rev_str, "domain": "tabletop", "gravity": 9.81,
        "floor_friction": floor_fric, "floor_bounce": 0.15,
        "friction_scale": 1.0, "bounce_scale": 1.0, "drag_add": 0.0, "mass_scale": 1.0,
        "global_accel": [0.0, 0.0, 0.0], "seconds": 2.4, "actor_index": 0,
        "items": items, "forbidden_zone": forbidden_zone,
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
        "radius_m": 0.64, "avoid_forbidden": True,
    }

    actions_64, new_cmds_32 = _make_tabletop_candidates(seed, nominal_world)
    pair_id = _opaque("p5", seed, "pair")
    noise_seed = int(seed * 1031 + 7)

    def _pack(slot: str, tw: dict[str, Any], hkind: str) -> dict[str, Any]:
        return {
            "world_id": _opaque("w5", seed, slot), "pair_id": pair_id, "pair_seed": seed,
            "twin_slot": slot, "domain": "tabletop",
            "setup_tier": setup_tier, "mech_tier": mech_tier,
            "setup_family": setup_family, "corridor_style": corridor_style,
            "shape_kind": shape_kind, "hidden_kind": hkind,
            "nominal_world": copy.deepcopy(nominal_world), "true_world": copy.deepcopy(tw),
            "demo_actions": copy.deepcopy(demo_actions), "shared_attempt_action": copy.deepcopy(shared_attempt),
            "actions_64": copy.deepcopy(actions_64), "new_commands_32": copy.deepcopy(new_cmds_32),
            "goal_new": copy.deepcopy(goal_new), "noise_seed": noise_seed, "noise_std_m": 0.004,
        }

    if mech_tier == "ordinary_independent":
        return {
            "pair_id": pair_id, "pair_seed": seed, "domain": "tabletop",
            "setup_tier": setup_tier, "mech_tier": mech_tier,
            "setup_family": setup_family, "corridor_style": corridor_style,
            "shape_kind": shape_kind, "hidden_kind": "ordinary",
            "twins": [_pack("single_ordinary", copy.deepcopy(nominal_world), "ordinary")],
        }

    true_a = copy.deepcopy(nominal_world)
    true_b = copy.deepcopy(nominal_world)
    if mech_tier == "silent_control":
        shared_attempt = [round(float(rng.uniform(4.2, 4.7)), 3), 0.0, round(float(rng.uniform(1.15, 1.38)), 3)]
        true_b["hidden_mechanism"] = {"kind": "localized_rough_strip", "box": [1.20, 4.80, 2.25, 3.60], "extra_decel": 5.5}
    elif hidden_kind == "rough_patch":
        true_b["hidden_mechanism"] = {"kind": "localized_rough_strip", "box": [1.05, 3.35, 0.45, 2.45], "extra_decel": round(float(rng.uniform(2.5, 3.5)), 2)}
    elif hidden_kind == "crosswind_pos":
        true_b["hidden_mechanism"] = {"kind": "localized_crosswind_zone", "box": [1.10, 3.50, 0.45, 2.55], "accel": [0.0, 0.0, round(float(rng.uniform(2.2, 2.9)), 2)]}
    elif hidden_kind == "crosswind_neg":
        true_b["hidden_mechanism"] = {"kind": "localized_crosswind_zone", "box": [1.10, 3.50, 0.45, 2.55], "accel": [0.0, 0.0, -round(float(rng.uniform(2.2, 2.9)), 2)]}
    elif hidden_kind == "hidden_lane_bumper":
        bx_off = 0.42 if bumper_variant == 0 else 0.72
        bz_pos = 1.02 if bumper_variant == 0 else 1.28
        true_b["items"].append({
            "name": "ConcealedRib", "kind": "Box", "pos": [round(obs_x + bx_off, 3), 0.22, bz_pos],
            "size": [0.28, 0.44, 0.62], "dynamic": False, "friction": 0.28, "bounce": 0.72,
        })
        true_b["hidden_mechanism"] = {"kind": "shifted_or_hidden_obstacle", "name": "ConcealedRib"}
    else:
        raise ValueError(f"Unknown tabletop hidden_kind: {hidden_kind}")

    twins = [_pack("twin_a", true_a, "ordinary"), _pack("twin_b", true_b, hidden_kind)]
    if bool(rng.integers(0, 2)):
        twins.reverse()
    return {
        "pair_id": pair_id, "pair_seed": seed, "domain": "tabletop",
        "setup_tier": setup_tier, "mech_tier": mech_tier,
        "setup_family": setup_family, "corridor_style": corridor_style,
        "shape_kind": shape_kind, "hidden_kind": hidden_kind, "twins": twins,
    }


def _build_arm_unit(
    seed: int,
    geom_idx: int,
    setup_tier: str,
    mech_tier: str,  # "in_family_mech" | "unseen_mech" | "silent_control" | "ordinary_independent"
    hidden_kind: str,
) -> dict[str, Any]:
    assert_v5_eval_seed(seed)
    rng = np.random.default_rng(seed)
    gname, l1, l2, m1, m2 = ARM_GEOMETRIES_V5[geom_idx]
    obs_side = 1.0 if float(rng.uniform()) > 0.5 else -1.0
    obs_y = round(float(obs_side * rng.uniform(0.30, 0.38)), 3)
    obstacle = [round(l1 * 1.15, 3), obs_y, 0.52, 0.046]
    forbidden_zone = [round(l1 * 1.32, 3), round(-obs_y * 1.05, 3), 0.54, 0.070]
    rev_str = _opaque("rev", seed, "arm")

    nominal_world: dict[str, Any] = {
        "revision": rev_str, "domain": "arm", "l1": l1, "l2": l2, "m1": m1, "m2": m2,
        "seconds": 0.38, "q_init": [0.0, -0.30, -0.35],
        "kp": [34.0, 38.0, 28.0], "kd": [3.0, 3.4, 2.4],
        "torque_scale": [1.0, 1.0, 1.0], "delay_s": 0.0,
        "obstacle": obstacle, "forbidden_zone": forbidden_zone,
    }
    g_tau_static = 9.81 * (m1 * l1 * 0.5 + m2 * (l1 + l2 * 0.5))

    demo_actions = [
        [round(float(rng.uniform(0.10, 0.16)), 3), round(float(rng.uniform(-0.33, -0.27)), 3), round(float(rng.uniform(-0.38, -0.32)), 3), 0.42],
        [round(float(rng.uniform(-0.16, -0.10)), 3), round(float(rng.uniform(-0.32, -0.26)), 3), round(float(rng.uniform(-0.37, -0.31)), 3), 0.45],
        [round(float(rng.uniform(-0.08, 0.08)), 3), round(float(rng.uniform(-0.31, -0.28)), 3), round(float(rng.uniform(-0.36, -0.33)), 3), 0.40],
    ]
    shared_attempt = [
        round(float(rng.uniform(-0.12, 0.12)), 3),
        round(float(rng.uniform(-1.02, -0.92)), 3),
        round(float(rng.uniform(-0.72, -0.58)), 3),
        1.90,
    ]
    goal_new = {
        "name": "PrimaryReachMark",
        "target_xyz": [
            round(float(l1 * 0.65 + l2 * 0.50 + rng.uniform(-0.05, 0.05)), 3),
            round(float(-obs_side * rng.uniform(0.06, 0.22)), 3),
            round(float(rng.uniform(0.68, 0.80)), 3),
        ],
        "radius_m": 0.14, "avoid_obstacle": True, "avoid_forbidden": True,
    }

    actions_64, new_cmds_32 = _make_arm_candidates(seed)
    pair_id = _opaque("p5", seed, "pair")
    noise_seed = int(seed * 1031 + 7)

    def _pack(slot: str, tw: dict[str, Any], hkind: str) -> dict[str, Any]:
        return {
            "world_id": _opaque("w5", seed, slot), "pair_id": pair_id, "pair_seed": seed,
            "twin_slot": slot, "domain": "arm",
            "setup_tier": setup_tier, "mech_tier": mech_tier,
            "setup_family": gname, "corridor_style": "na",
            "shape_kind": "Arm3DOF", "hidden_kind": hkind,
            "nominal_world": copy.deepcopy(nominal_world), "true_world": copy.deepcopy(tw),
            "demo_actions": copy.deepcopy(demo_actions), "shared_attempt_action": copy.deepcopy(shared_attempt),
            "actions_64": copy.deepcopy(actions_64), "new_commands_32": copy.deepcopy(new_cmds_32),
            "goal_new": copy.deepcopy(goal_new), "noise_seed": noise_seed, "noise_std_m": 0.002,
        }

    if mech_tier == "ordinary_independent":
        return {
            "pair_id": pair_id, "pair_seed": seed, "domain": "arm",
            "setup_tier": setup_tier, "mech_tier": mech_tier,
            "setup_family": gname, "corridor_style": "na",
            "shape_kind": "Arm3DOF", "hidden_kind": "ordinary",
            "twins": [_pack("single_ordinary", copy.deepcopy(nominal_world), "ordinary")],
        }

    true_a = copy.deepcopy(nominal_world)
    true_b = copy.deepcopy(nominal_world)
    t_safe = round(float(g_tau_static * rng.uniform(1.36, 1.46)), 2)
    if mech_tier == "silent_control":
        shared_attempt = [0.12, -0.32, -0.36, 0.42]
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

    twins = [_pack("twin_a", true_a, "ordinary"), _pack("twin_b", true_b, hidden_kind)]
    if bool(rng.integers(0, 2)):
        twins.reverse()
    return {
        "pair_id": pair_id, "pair_seed": seed, "domain": "arm",
        "setup_tier": setup_tier, "mech_tier": mech_tier,
        "setup_family": gname, "corridor_style": "na",
        "shape_kind": "Arm3DOF", "hidden_kind": hidden_kind, "twins": twins,
    }


def _git_head_and_dirty(root: Path) -> tuple[str, bool]:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, text=True).strip())
        return head, dirty
    except Exception:
        return "UNKNOWN", True


def current_v5_dependencies() -> dict[str, str]:
    import torch
    try:
        node_v = subprocess.check_output(["node", "--version"], text=True).strip()
    except Exception:
        node_v = "UNKNOWN"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "mujoco": mujoco.__version__,
        "torch": torch.__version__,
        "node": node_v,
    }


def build_v5_manifest_object(root: Path | None = None) -> dict[str, Any]:
    """Deterministically build the unconfounded 80-unit (144-world) v5 development split."""
    repo_root = root or Path(__file__).resolve().parent.parent
    seed = V5_EVAL_SEED_BASE
    units: list[dict[str, Any]] = []

    # 1. Tabletop Informative: 28 twin pairs (56 worlds) — open & banked balanced in EVERY tier!
    #   - 8 in_family_setup x in_family_mech
    for shape in ("Box", "Cylinder"):
        for corr in ("open", "banked"):
            for hkind in ("rough_patch", "crosswind_pos"):
                units.append(_build_tabletop_unit(seed, shape, corr, "in_family_setup", "in_family_mech", hkind))
                seed += 1
    #   - 4 in_family_setup x unseen_mech
    for shape in ("Box", "Cylinder"):
        for corr in ("open", "banked"):
            units.append(_build_tabletop_unit(seed, shape, corr, "in_family_setup", "unseen_mech", "hidden_lane_bumper", bumper_variant=0))
            seed += 1
    #   - 8 unseen_setup x in_family_mech
    for shape in ("Box", "Cylinder"):
        for corr in ("open", "banked"):
            for hkind in ("rough_patch", "crosswind_neg"):
                units.append(_build_tabletop_unit(seed, shape, corr, "unseen_setup", "in_family_mech", hkind))
                seed += 1
    #   - 8 unseen_setup x unseen_mech (doubly-unseen!)
    for bvar in (0, 1):
        for shape in ("Box", "Cylinder"):
            for corr in ("open", "banked"):
                units.append(_build_tabletop_unit(seed, shape, corr, "unseen_setup", "unseen_mech", "hidden_lane_bumper", bumper_variant=bvar))
                seed += 1

    # 2. Arm Informative: 32 twin pairs (64 worlds) — FULL 4x4 crossing in BOTH setup tiers!
    arm_mechs = [
        ("in_family_mech", "common_motor_limit"),
        ("in_family_mech", "per_joint_asymmetric_limits"),
        ("unseen_mech", "high_torque_cross_coupling_compliance"),
        ("unseen_mech", "load_dependent_latency_drag"),
    ]
    for g_idx in range(4):
        for mtier, hkind in arm_mechs:
            units.append(_build_arm_unit(seed, g_idx, "in_family_setup", mtier, hkind))
            seed += 1
    for g_idx in range(4, 8):
        for mtier, hkind in arm_mechs:
            units.append(_build_arm_unit(seed, g_idx, "unseen_setup", mtier, hkind))
            seed += 1

    # 3. Silent-fourth controls: 4 twin pairs (8 worlds)
    units.append(_build_tabletop_unit(seed, "Box", "open", "in_family_setup", "silent_control", "rough_patch")); seed += 1
    units.append(_build_tabletop_unit(seed, "Cylinder", "banked", "unseen_setup", "silent_control", "rough_patch")); seed += 1
    units.append(_build_arm_unit(seed, 1, "in_family_setup", "silent_control", "common_motor_limit")); seed += 1
    units.append(_build_arm_unit(seed, 5, "unseen_setup", "silent_control", "common_motor_limit")); seed += 1

    # 4. Genuinely independent ordinary control worlds: 16 single-world units (8 tabletop + 8 arm)
    for stier in ("in_family_setup", "unseen_setup"):
        for shape in ("Box", "Cylinder"):
            for corr in ("open", "banked"):
                units.append(_build_tabletop_unit(seed, shape, corr, stier, "ordinary_independent", "ordinary"))
                seed += 1
    for g_idx in range(8):
        stier = "in_family_setup" if g_idx < 4 else "unseen_setup"
        units.append(_build_arm_unit(seed, g_idx, stier, "ordinary_independent", "ordinary"))
        seed += 1

    assert len(units) == 80
    total_worlds = sum(len(u["twins"]) for u in units)
    assert total_worlds == 144

    code_hashes: dict[str, str] = {}
    for rel in TRACKED_V5_SOURCE_FILES:
        fp = repo_root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Required v5 tracked source missing: {rel}")
        code_hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()

    head, dirty = _git_head_and_dirty(repo_root)
    deps = current_v5_dependencies()
    specs_digest = stable_hash(units)

    counts = collections.Counter(f"{u['domain']}:{u['setup_tier']}:{u['mech_tier']}" for u in units)
    manifest = {
        "schema_version": "track_b_v5_frozen_manifest_v1",
        "evaluation_role": "exploratory_go_nogo_dev_split_unscored_until_approval",
        "primary_group_definition": "unseen_union: all informative pairs where setup_tier=='unseen_setup' OR mech_tier=='unseen_mech' (identical denominator for effect size & pair-cluster CI)",
        "secondary_intersection_definition": "unseen_intersection: all informative pairs where setup_tier=='unseen_setup' AND mech_tier=='unseen_mech' (16 independent pairs = 32 worlds)",
        "ordinary_control_definition": "16 genuinely independent single-world ordinary units (8 tabletop + 8 arm); report gross regressions & gross gains separately without cancellation",
        "training_allowed_mechanisms": TRAINING_ALLOWED_MECHANISMS,
        "heldout_unseen_mechanisms": HELD_OUT_UNSEEN_MECHANISMS,
        "git_head_at_freeze": head,
        "source_dirty_at_freeze": dirty,
        "confirmation_partition_status": "UNGENERATED (reserved seeds >= 79000)",
        "seed_range": [V5_EVAL_SEED_BASE, seed - 1],
        "n_independent_units": len(units),
        "n_twin_pairs": sum(1 for u in units if len(u["twins"]) == 2),
        "n_independent_ordinary_worlds": sum(1 for u in units if u["mech_tier"] == "ordinary_independent"),
        "n_total_worlds": total_worlds,
        "tier_counts": dict(sorted(counts.items())),
        "code_sha256": code_hashes,
        "dependencies": deps,
        "specs_sha256": specs_digest,
        "units": units,
    }
    manifest_no_units = {k: v for k, v in manifest.items() if k != "units"}
    manifest["canonical_freeze_sha256"] = stable_hash(manifest_no_units)
    return manifest


def validate_v5_manifest_design(manifest: dict[str, Any]) -> dict[str, Any]:
    """Executable split & unconfounded-design validator asserting every anti-shortcut invariant."""
    units = manifest["units"]
    # 1. Seed disjointness & non-overlap
    seeds = [u["pair_seed"] for u in units]
    assert len(seeds) == len(set(seeds)) == 80
    for s in seeds:
        assert_v5_eval_seed(s)

    # 2. Tabletop: BOTH open and banked corridors appear in EVERY informative tier!
    tt_inf = [u for u in units if u["domain"] == "tabletop" and u["mech_tier"] in ("in_family_mech", "unseen_mech")]
    assert len(tt_inf) == 28
    for st in ("in_family_setup", "unseen_setup"):
        for mt in ("in_family_mech", "unseen_mech"):
            cell = [u for u in tt_inf if u["setup_tier"] == st and u["mech_tier"] == mt]
            corrs = collections.Counter(u["corridor_style"] for u in cell)
            shapes = collections.Counter(u["shape_kind"] for u in cell)
            assert corrs["open"] >= 2 and corrs["banked"] >= 2, f"Tabletop corridor confounded in {st}x{mt}: {corrs}"
            assert shapes["Box"] >= 2 and shapes["Cylinder"] >= 2, f"Tabletop shape confounded in {st}x{mt}: {shapes}"

    # 3. Arm: EVERY geometry crossed with ALL 4 mechanisms (zero 1:1 geometry->mechanism shortcut!)
    arm_inf = [u for u in units if u["domain"] == "arm" and u["mech_tier"] in ("in_family_mech", "unseen_mech")]
    assert len(arm_inf) == 32
    by_geom = collections.defaultdict(set)
    for u in arm_inf:
        by_geom[u["setup_family"]].add(u["hidden_kind"])
    assert len(by_geom) == 8
    expected_4_mechs = set(TRAINING_ALLOWED_MECHANISMS["arm"][1:] + HELD_OUT_UNSEEN_MECHANISMS["arm"])
    for gname, mset in by_geom.items():
        assert mset == expected_4_mechs, f"Arm geometry {gname} missing mechanisms: {mset} != {expected_4_mechs}"

    # 4. Doubly-unseen intersection & union exact counts
    unseen_inter = [u for u in units if u["setup_tier"] == "unseen_setup" and u["mech_tier"] == "unseen_mech"]
    unseen_union = [
        u for u in units
        if u["mech_tier"] in ("in_family_mech", "unseen_mech")
        and (u["setup_tier"] == "unseen_setup" or u["mech_tier"] == "unseen_mech")
    ]
    assert len(unseen_inter) == 16, f"Expected 16 doubly-unseen pairs, got {len(unseen_inter)}"
    assert len(unseen_union) == 44, f"Expected 44 unseen-union pairs, got {len(unseen_union)}"

    # 5. Ordinary controls genuinely independent (unique seeds, noise seeds, goals, actions)
    ords = [u for u in units if u["mech_tier"] == "ordinary_independent"]
    assert len(ords) == 16
    assert all(len(u["twins"]) == 1 for u in ords)
    assert len({u["twins"][0]["noise_seed"] for u in ords}) == 16
    assert len({u["twins"][0]["world_id"] for u in ords}) == 16

    # 6. Coupled compliance strictly excluded from training allowed mechanisms
    assert "high_torque_cross_coupling_compliance" not in TRAINING_ALLOWED_MECHANISMS["arm"]
    assert "load_dependent_latency_drag" not in TRAINING_ALLOWED_MECHANISMS["arm"]
    assert "hidden_lane_bumper" not in TRAINING_ALLOWED_MECHANISMS["tabletop"]

    return {
        "valid": True,
        "n_units": len(units),
        "n_worlds": sum(len(u["twins"]) for u in units),
        "unseen_union_pairs": len(unseen_union),
        "unseen_intersection_pairs": len(unseen_inter),
        "independent_ordinary_worlds": len(ords),
        "arm_geoms_full_4x4_crossed": True,
        "tabletop_corridor_decoupled_all_tiers": True,
    }


def freeze_v5_manifest(out_path: Path, root: Path | None = None) -> dict[str, Any]:
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing frozen manifest: {out_path}")
    manifest = build_v5_manifest_object(root)
    val = validate_v5_manifest_design(manifest)
    manifest["design_validation"] = val
    # Recompute canonical digest including design_validation
    manifest_no_units = {k: v for k, v in manifest.items() if k not in ("units", "canonical_freeze_sha256")}
    manifest["canonical_freeze_sha256"] = stable_hash(manifest_no_units)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved = {k: v for k, v in manifest.items() if k != "units"}
    out_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Freeze immutable Track B v5 evaluation split (no scoring).")
    ap.add_argument("--out", default="outputs_track_b_v5/v5_frozen_manifest.json")
    args = ap.parse_args()
    m = freeze_v5_manifest(Path(args.out))
    print(f"Frozen Track B v5 manifest -> {args.out}")
    print(f"  git_head_at_freeze     : {m['git_head_at_freeze']} (dirty={m['source_dirty_at_freeze']})")
    print(f"  canonical_freeze_sha256: {m['canonical_freeze_sha256']}")
    print(f"  specs_sha256           : {m['specs_sha256']}")
    print(f"  design_validation      : {m['design_validation']}")


if __name__ == "__main__":
    main()
