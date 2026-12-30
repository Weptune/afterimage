"""Track B v2 Paired Twin-World Generator & Canonical Manifest Builder.

Constructs paired worlds (Twin A and Twin B) that share BIT-IDENTICAL:
  - nominal_world (geometry, masses, obstacles, forbidden zone)
  - demo_actions (3 initial demonstrations)
  - shared_attempt_action (fixed 4th intervention)
  - actions_64 (64 geometry-guided + broad exploration actions from public nominal info ONLY)
  - new_commands_32 (32 physically diverse, strictly disjoint new commands from public nominal info ONLY)
  - goal_initial & goal_new (drawn 100% independently of the hidden mechanism!)
  - noise_seed (identical observation noise draws)

And differ ONLY in the hidden physical effect (or not at all for ordinary_pair controls).
All world IDs are randomized opaque hashes; setup/geometry families are separated across dev splits
while keeping twin pairs together. Zero worlds are ever discarded based on hidden outcomes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from track_b.manifest import RESERVED_RANGES, stable_hash

EVALUATOR_VERSION = "track_b_v2_eval_1.0"
V2_PILOT_SEED_BASE = 74001
V2_DEV_SEED_BASE = 75001


def assert_v2_dev_seed(seed: int) -> None:
    for lo, hi in RESERVED_RANGES:
        if lo <= seed <= hi:
            raise ValueError(f"Seed {seed} overlaps reserved panel [{lo}, {hi}]!")
    if seed >= 79000:
        raise ValueError(f"Seed {seed} overlaps ungenerated confirmation partition >=79000!")
    if 71001 <= seed <= 72999:
        raise ValueError(f"Seed {seed} overlaps v1 inspected development seeds!")


def _opaque_world_id(pair_seed: int, slot: str) -> str:
    h = hashlib.sha256(f"track_b_v2:{pair_seed}:{slot}".encode("utf-8")).hexdigest()[:10]
    return f"w_{h}"


def _opaque_pair_id(pair_seed: int) -> str:
    h = hashlib.sha256(f"track_b_v2_pair:{pair_seed}".encode("utf-8")).hexdigest()[:8]
    return f"p_{h}"


def _make_tabletop_candidates(seed: int, nominal_world: dict[str, Any]) -> tuple[list[list[float]], list[list[float]]]:
    """Geometry-guided + broad exploration actions derived STRICTLY from public nominal_world (never peeks at goal_new or truth!)."""
    rng = np.random.default_rng(seed * 19 + 3)
    mu = float(nominal_world["floor_friction"])
    g = float(nominal_world["gravity"])
    # 64-pool: 10 finely-spaced stopping distances (2.2..9.4m, step 0.80m) x 5 clean corridor angles = 50 + 14 broad exploration
    dists = np.linspace(2.2, 9.4, 10)
    angles = [-0.42, 0.16, 0.30, 0.45, 0.62]
    pool_64: list[list[float]] = []
    for d in dists:
        sp = math.sqrt(d * 2.0 * mu * g)
        for ang in angles:
            vx = round(float(sp * math.cos(ang) + rng.uniform(-0.03, 0.03)), 4)
            vz = round(float(sp * math.sin(ang) + rng.uniform(-0.03, 0.03)), 4)
            pool_64.append([vx, 0.0, vz])
    # 14 broad exploration shots (banked wall & wide flanks)
    while len(pool_64) < 64:
        d = float(rng.uniform(2.0, 10.4))
        sp = math.sqrt(d * 2.0 * mu * g)
        ang = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.74))
        cand = [round(float(sp * math.cos(ang)), 4), 0.0, round(float(sp * math.sin(ang)), 4)]
        if cand not in pool_64:
            pool_64.append(cand)

    # 32 genuinely new commands (strictly disjoint, interleaved geometry-guided grid covering both corridors!)
    pool_set = {tuple(a) for a in pool_64}
    new_32: list[list[float]] = []
    rng_new = np.random.default_rng(seed * 41 + 17)
    new_dists = np.linspace(2.55, 9.20, 8)
    new_angles = [0.20, 0.35, 0.50, 0.66]
    for d in new_dists:
        sp = math.sqrt(d * 2.0 * mu * g)
        for ang in new_angles:
            cand = [round(float(sp * math.cos(ang + rng_new.uniform(-0.02, 0.02))), 4),
                    0.0,
                    round(float(sp * math.sin(ang + rng_new.uniform(-0.02, 0.02))), 4)]
            if tuple(cand) not in pool_set and tuple(cand) not in {tuple(x) for x in new_32}:
                new_32.append(cand)
    while len(new_32) < 32:
        d = float(rng_new.uniform(2.3, 9.8))
        sp = math.sqrt(d * 2.0 * mu * g)
        ang = float(rng_new.uniform(0.25, 0.60)) if (len(new_32) % 3 != 0) else float(rng_new.uniform(-0.55, -0.26))
        cand = [round(float(sp * math.cos(ang)), 4), 0.0, round(float(sp * math.sin(ang)), 4)]
        if tuple(cand) not in pool_set and tuple(cand) not in {tuple(x) for x in new_32}:
            new_32.append(cand)
    return pool_64, new_32


def _make_arm_candidates(seed: int) -> tuple[list[list[float]], list[list[float]]]:
    """Geometry-guided + broad exploration 3-DOF arm commands derived STRICTLY from public nominal limits.

    Allocates finer resolution to base azimuth q0 (largest Cartesian lever arm ~0.75m) so the reachable
    upper-front workspace is densely covered without ever peeking at goal_new or hidden truth!
    """
    rng = np.random.default_rng(seed * 23 + 7)
    # 64-pool: 8 azimuths q0 x 4 shoulder elevations q1 x 2 elbow flexions q2 = 64
    # Covers both nominal targets AND strong overdrive (q1 down to -1.10, sp up to 1.90) for slip compensation!
    q0s = np.linspace(-0.82, 0.82, 8)
    q1s = np.linspace(-1.08, -0.38, 4)
    q2s = [-0.66, -0.30]
    pool_64: list[list[float]] = []
    for i0, q0 in enumerate(q0s):
        for i1, q1 in enumerate(q1s):
            for i2, q2 in enumerate(q2s):
                # Pair each (q0, q1) with brisk reaches (1.45 / 1.95) for dynamic 0.38s horizon
                sp = 1.45 if ((i0 + i1 + i2) % 2 == 0) else 1.95
                pool_64.append([
                    round(float(q0 + rng.uniform(-0.025, 0.025)), 4),
                    round(float(q1 + rng.uniform(-0.025, 0.025)), 4),
                    round(float(q2 + rng.uniform(-0.025, 0.025)), 4),
                    round(float(sp), 3),
                ])

    pool_set = {tuple(a) for a in pool_64}
    new_32: list[list[float]] = []
    rng_new = np.random.default_rng(seed * 47 + 29)
    # 32 disjoint interleaved azimuth x elevation commands across the same public upper-front workspace
    nq0 = np.linspace(-0.74, 0.74, 8)
    nq1 = np.linspace(-1.02, -0.44, 4)
    for i0, q0 in enumerate(nq0):
        for i1, q1 in enumerate(nq1):
            q2 = -0.48 + rng_new.uniform(-0.06, 0.06)
            sp = 1.50 if ((i0 + i1) % 2 == 0) else 2.00
            cand = [
                round(float(q0 + rng_new.uniform(-0.02, 0.02)), 4),
                round(float(q1 + rng_new.uniform(-0.02, 0.02)), 4),
                round(float(q2), 4),
                round(float(sp), 3),
            ]
            if tuple(cand) not in pool_set and tuple(cand) not in {tuple(x) for x in new_32}:
                new_32.append(cand)
    while len(new_32) < 32:
        cand = [
            round(float(rng_new.uniform(-0.80, 0.80)), 4),
            round(float(rng_new.uniform(-1.05, -0.40)), 4),
            round(float(rng_new.uniform(-0.68, -0.28)), 4),
            round(float(rng_new.uniform(1.15, 1.85)), 3),
        ]
        if tuple(cand) not in pool_set and tuple(cand) not in {tuple(x) for x in new_32}:
            new_32.append(cand)
    return pool_64, new_32


def build_tabletop_twin_pair(
    pair_seed: int,
    setup_family_idx: int,
    pair_regime: str,
    hidden_kind: str,
    split_name: str,
) -> dict[str, Any]:
    """Build one tabletop twin pair (Twin A = ordinary, Twin B = hidden effect unless ordinary_pair).

    BOTH twins share 100% IDENTICAL nominal_world, demos, shared_attempt, actions_64, new_commands_32,
    goal_initial, goal_new, and noise_seed!
    """
    assert_v2_dev_seed(pair_seed)
    rng = np.random.default_rng(pair_seed)

    geom_families = ["sliding_box_open", "rolling_cylinder_open", "sliding_box_banked", "rolling_cylinder_banked"]
    geom_fam = geom_families[setup_family_idx % len(geom_families)]
    floor_fric = round(float(rng.uniform(0.19, 0.25)), 3)

    is_cyl = "cylinder" in geom_fam
    actor = {
        "name": "PuckCyl" if is_cyl else "SliderBox",
        "kind": "Cylinder" if is_cyl else "Box",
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
    if "banked" in geom_fam:
        items.append({
            "name": "UpperWall", "kind": "Box", "pos": [2.8, 0.40, 2.65], "size": [5.2, 0.80, 0.25],
            "dynamic": False, "friction": 0.22, "bounce": 0.70,
        })

    # Forbidden hazard placed strictly independent of hidden mechanism (always drawn from rng!)
    forb_x = round(obs_x + float(rng.uniform(0.85, 1.20)), 3)
    forb_z = round(float(rng.uniform(-1.75, -1.35)), 3)
    forbidden_zone = {"cx": forb_x, "cz": forb_z, "hx": 0.34, "hz": 0.34}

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

    # Initial 3 demos + shared 4th intervention (IDENTICAL for Twin A and Twin B!)
    # For informative_hidden & ordinary_pair & uninformative_fourth:
    #   Demos 1..3 traverse strictly the -z lane (z < 0), NEVER entering the +z anomaly zone [1.0..3.6, z in 0.45..2.45]!
    #   Shared 4th intervention is a cross-lane +z push directly through [1.0..3.6, z in 0.45..2.45]!
    demo_actions = [
        [round(float(rng.uniform(3.4, 4.1)), 3), 0.0, round(float(rng.uniform(-1.65, -1.30)), 3)],
        [round(float(rng.uniform(4.2, 4.9)), 3), 0.0, round(float(rng.uniform(-2.05, -1.65)), 3)],
        [round(float(rng.uniform(2.8, 3.4)), 3), 0.0, round(float(rng.uniform(-1.35, -1.00)), 3)],
    ]
    shared_attempt = [round(float(rng.uniform(4.85, 5.45)), 3), 0.0, round(float(rng.uniform(1.65, 2.05)), 3)]

    # Independent hidden-law-neutral goals drawn purely from shared workspace (NEVER depends on Twin A vs Twin B!)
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

    # Construct Twin A (ordinary) and Twin B (hidden effect by regime)
    true_a = copy.deepcopy(nominal_world)
    true_b = copy.deepcopy(nominal_world)

    if pair_regime == "ordinary_pair":
        # Both twins ordinary!
        mech_b = None
    elif pair_regime == "informative_hidden":
        if hidden_kind == "localized_rough_patch":
            mech_b = {
                "kind": "localized_rough_strip",
                "box": [1.05, 3.35, 0.45, 2.45],
                "extra_decel": round(float(rng.uniform(2.5, 3.5)), 2),
            }
        elif hidden_kind == "localized_crosswind_patch":
            mech_b = {
                "kind": "localized_crosswind_zone",
                "box": [1.10, 3.50, 0.45, 2.55],
                "accel": [0.0, 0.0, round(float(rng.uniform(2.1, 2.9) * (1 if pair_seed % 2 else -1)), 2)],
            }
        else:
            raise ValueError(f"Unsupported tabletop informative hidden_kind: {hidden_kind}")
    elif pair_regime == "already_visible":
        # Patch spans BOTH -z and +z so demos 1..3 ALREADY observe it!
        mech_b = {
            "kind": "localized_rough_strip",
            "box": [0.95, 3.45, -2.20, 2.45],
            "extra_decel": round(float(rng.uniform(2.4, 3.4)), 2),
        }
    elif pair_regime == "uninformative_fourth":
        # Patch sits strictly beyond x = 3.9 m where NEITHER demos 1..3 NOR the 4th push reaches
        # (shared_attempt has speed ~5.1 -> wait: 5.1 m/s on mu=0.22 slides ~5.8 m! So place patch in far +z corner z in [2.15..3.2] OR x in [5.5..8.0]!)
        # Actually, let's place patch at z in [2.15, 3.40] AND keep shared_attempt at z <= 1.55 so shared_attempt stays strictly z < 1.95!
        shared_attempt = [round(float(rng.uniform(4.2, 4.7)), 3), 0.0, round(float(rng.uniform(1.15, 1.38)), 3)]
        mech_b = {
            "kind": "localized_rough_strip",
            "box": [1.20, 4.80, 2.20, 3.60],
            "extra_decel": 5.5,
        }
        # Goal sits at z ~ 1.65..2.05 (so fast wide shots enter z>2.2, while demos & 4th stay strictly z<2.0!)
    else:
        raise ValueError(f"Unknown pair_regime: {pair_regime}")

    if mech_b is not None:
        true_b["hidden_mechanism"] = mech_b

    actions_64, new_cmds_32 = _make_tabletop_candidates(pair_seed, nominal_world)

    # Randomize which opaque world ID is Twin A vs Twin B so ID order carries ZERO information!
    swap_order = bool(pair_seed % 2 == 1)
    id_a = _opaque_world_id(pair_seed, "slot_1" if swap_order else "slot_0")
    id_b = _opaque_world_id(pair_seed, "slot_0" if swap_order else "slot_1")
    pair_id = _opaque_pair_id(pair_seed)
    noise_seed = int(pair_seed * 1009 + 13)

    def _pack(wid: str, slot_label: str, true_w: dict[str, Any]) -> dict[str, Any]:
        nw = copy.deepcopy(nominal_world)
        nw["world_id"] = wid
        tw = copy.deepcopy(true_w)
        tw["world_id"] = wid
        return {
            "world_id": wid,
            "pair_id": pair_id,
            "pair_seed": pair_seed,
            "twin_slot": slot_label,
            "domain": "tabletop",
            "split_name": split_name,
            "setup_family": geom_fam,
            "pair_regime": pair_regime,
            "hidden_kind": "ordinary" if slot_label == "twin_a" or mech_b is None else hidden_kind,
            "nominal_world": nw,
            "true_world": tw,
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
        "split_name": split_name,
        "setup_family": geom_fam,
        "pair_regime": pair_regime,
        "hidden_kind": hidden_kind,
        "twins": [_pack(id_a, "twin_a", true_a), _pack(id_b, "twin_b", true_b)],
    }


def build_arm_twin_pair(
    pair_seed: int,
    setup_family_idx: int,
    pair_regime: str,
    hidden_kind: str,
    split_name: str,
) -> dict[str, Any]:
    """Build one 3-DOF MuJoCo arm twin pair (Twin A = ordinary, Twin B = hidden drive threshold/effect)."""
    assert_v2_dev_seed(pair_seed)
    rng = np.random.default_rng(pair_seed)

    geom_families = ["compact_arm", "long_reach_arm", "heavy_forearm_arm", "offset_obstacle_arm"]
    geom_fam = geom_families[setup_family_idx % len(geom_families)]
    if geom_fam == "compact_arm":
        l1, l2, m1, m2 = 0.39, 0.35, 0.72, 0.46
    elif geom_fam == "long_reach_arm":
        l1, l2, m1, m2 = 0.45, 0.39, 0.88, 0.56
    elif geom_fam == "heavy_forearm_arm":
        l1, l2, m1, m2 = 0.42, 0.36, 0.84, 0.76
    else:
        l1, l2, m1, m2 = 0.43, 0.36, 0.78, 0.52

    obs_side = 1.0 if (pair_seed % 2 == 0) else -1.0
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

    # Static shoulder gravity torque proxy (from public masses & link lengths) so gentle demos NEVER cross tau_slip!
    g_tau_static = 9.81 * (m1 * l1 * 0.5 + m2 * (l1 + l2 * 0.5))

    # Gentle initial 3 demos around q_init=[0.0, -0.30, -0.35] stay strictly below 1.25 * g_tau_static!
    demo_actions = [
        [round(float(rng.uniform(0.10, 0.16)), 3), round(float(rng.uniform(-0.33, -0.27)), 3), round(float(rng.uniform(-0.38, -0.32)), 3), 0.42],
        [round(float(rng.uniform(-0.16, -0.10)), 3), round(float(rng.uniform(-0.33, -0.27)), 3), round(float(rng.uniform(-0.38, -0.32)), 3), 0.42],
        [round(float(rng.uniform(-0.07, 0.07)), 3), round(float(rng.uniform(-0.35, -0.29)), 3), round(float(rng.uniform(-0.40, -0.34)), 3), 0.42],
    ]
    # Strong fast 4th intervention trips the slipping-belt threshold cleanly across all 4 arm families!
    shared_attempt = [
        round(float(rng.uniform(0.75, 0.88) * (1 if pair_seed % 2 else -1)), 3),
        round(float(rng.uniform(-0.92, -0.78)), 3),
        round(float(rng.uniform(-0.86, -0.70)), 3),
        1.85,
    ]

    # Forward kinematics helper for independent hidden-law-neutral workspace goals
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
    # High-excursion neutral goal (same for Twin A and Twin B!) where fast reaches cross torque threshold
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
    mech_b = None

    if pair_regime == "ordinary_pair":
        mech_b = None
    elif pair_regime == "informative_hidden":
        # Belt slips strictly above ~1.36 * g_tau_static: ZERO slip on gentle demos (<1.25x), strong slip (>12 cm!) on fast reaches!
        mech_b = {
            "kind": "slipping_belt_threshold",
            "tau_slip": round(float(g_tau_static * rng.uniform(1.34, 1.44)), 2),
            "slip_keep": round(float(rng.uniform(0.03, 0.08)), 2),
        }
    elif pair_regime == "already_visible":
        if hidden_kind == "actuation_delay":
            mech_b = {"kind": "actuation_delay", "extra_delay_s": round(float(rng.uniform(0.075, 0.105)), 3)}
        else:
            mech_b = {
                "kind": "torque_loss",
                "loss_scale": [
                    round(float(rng.uniform(0.58, 0.68)), 3),
                    round(float(rng.uniform(0.58, 0.68)), 3),
                    round(float(rng.uniform(0.56, 0.66)), 3),
                ],
            }
    elif pair_regime == "uninformative_fourth":
        # Gentle 4th attempt also stays strictly below tau_slip (~1.60 * g_tau_static), so all 4 obs are identical!
        shared_attempt = [
            round(float(rng.uniform(-0.14, 0.14)), 3),
            round(float(rng.uniform(-0.34, -0.28)), 3),
            round(float(rng.uniform(-0.39, -0.33)), 3),
            0.48,
        ]
        mech_b = {
            "kind": "slipping_belt_threshold",
            "tau_slip": round(float(g_tau_static * 1.62), 2),
            "slip_keep": 0.16,
        }
    else:
        raise ValueError(f"Unknown arm pair_regime: {pair_regime}")

    if mech_b is not None:
        true_b["hidden_mechanism"] = mech_b

    actions_64, new_cmds_32 = _make_arm_candidates(pair_seed)
    swap_order = bool(pair_seed % 2 == 1)
    id_a = _opaque_world_id(pair_seed, "slot_1" if swap_order else "slot_0")
    id_b = _opaque_world_id(pair_seed, "slot_0" if swap_order else "slot_1")
    pair_id = _opaque_pair_id(pair_seed)
    noise_seed = int(pair_seed * 1009 + 19)

    def _pack(wid: str, slot_label: str, true_w: dict[str, Any]) -> dict[str, Any]:
        nw = copy.deepcopy(nominal_world)
        nw["world_id"] = wid
        tw = copy.deepcopy(true_w)
        tw["world_id"] = wid
        return {
            "world_id": wid,
            "pair_id": pair_id,
            "pair_seed": pair_seed,
            "twin_slot": slot_label,
            "domain": "arm",
            "split_name": split_name,
            "setup_family": geom_fam,
            "pair_regime": pair_regime,
            "hidden_kind": "ordinary" if slot_label == "twin_a" or mech_b is None else hidden_kind,
            "nominal_world": nw,
            "true_world": tw,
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
        "split_name": split_name,
        "setup_family": geom_fam,
        "pair_regime": pair_regime,
        "hidden_kind": hidden_kind,
        "twins": [_pack(id_a, "twin_a", true_a), _pack(id_b, "twin_b", true_b)],
    }


def build_pilot_pairs() -> list[dict[str, Any]]:
    """8-pair engineering pilot (seeds 74001..74008, strictly disjoint from dev 75001+)."""
    s = V2_PILOT_SEED_BASE
    return [
        build_tabletop_twin_pair(s + 0, 0, "informative_hidden", "localized_rough_patch", "pilot"),
        build_tabletop_twin_pair(s + 1, 1, "informative_hidden", "localized_crosswind_patch", "pilot"),
        build_tabletop_twin_pair(s + 2, 2, "already_visible", "localized_rough_patch", "pilot"),
        build_tabletop_twin_pair(s + 3, 3, "uninformative_fourth", "localized_rough_patch", "pilot"),
        build_arm_twin_pair(s + 4, 0, "informative_hidden", "slipping_belt_threshold", "pilot"),
        build_arm_twin_pair(s + 5, 1, "informative_hidden", "slipping_belt_threshold", "pilot"),
        build_arm_twin_pair(s + 6, 2, "already_visible", "torque_loss", "pilot"),
        build_arm_twin_pair(s + 7, 3, "uninformative_fourth", "slipping_belt_threshold", "pilot"),
    ]


def build_frozen_v2_manifest(n_informative_per_domain: int = 12) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build complete v2 frozen development manifest, returning (public_manifest, private_eval_manifest).

    Separates setup/geometry families across dev_split_a (setup_family_idx in {0, 1})
    and dev_split_b (setup_family_idx in {2, 3}), keeping twin pairs strictly together!
    Default: 36 independent twin pairs (72 worlds):
      - 24 informative_hidden pairs (12 tabletop [6 rough + 6 crosswind] + 12 arm [slipping belt])
      -  4 already_visible pairs (2 tabletop + 2 arm)
      -  4 ordinary_pair controls (2 tabletop + 2 arm)
      -  4 uninformative_fourth inconclusive pairs (2 tabletop + 2 arm)
    """
    pairs: list[dict[str, Any]] = []
    seed = V2_DEV_SEED_BASE

    # Tabletop informative_hidden (half split_a setup 0/1, half split_b setup 2/3)
    for i in range(n_informative_per_domain):
        fam_idx = i % 4
        split_name = "dev_split_a" if fam_idx in (0, 1) else "dev_split_b"
        hkind = "localized_rough_patch" if (i % 2 == 0) else "localized_crosswind_patch"
        pairs.append(build_tabletop_twin_pair(seed, fam_idx, "informative_hidden", hkind, split_name))
        seed += 1

    # Arm informative_hidden
    for i in range(n_informative_per_domain):
        fam_idx = i % 4
        split_name = "dev_split_a" if fam_idx in (0, 1) else "dev_split_b"
        pairs.append(build_arm_twin_pair(seed, fam_idx, "informative_hidden", "slipping_belt_threshold", split_name))
        seed += 1

    # Already visible (2 tabletop + 2 arm)
    for i in range(2):
        fam_idx = 0 if i == 0 else 2
        sp = "dev_split_a" if fam_idx < 2 else "dev_split_b"
        pairs.append(build_tabletop_twin_pair(seed, fam_idx, "already_visible", "localized_rough_patch", sp))
        seed += 1
    for i in range(2):
        fam_idx = 1 if i == 0 else 3
        sp = "dev_split_a" if fam_idx < 2 else "dev_split_b"
        hk = "actuation_delay" if i == 0 else "torque_loss"
        pairs.append(build_arm_twin_pair(seed, fam_idx, "already_visible", hk, sp))
        seed += 1

    # Ordinary pair controls (2 tabletop + 2 arm)
    for i in range(2):
        fam_idx = 1 if i == 0 else 3
        sp = "dev_split_a" if fam_idx < 2 else "dev_split_b"
        pairs.append(build_tabletop_twin_pair(seed, fam_idx, "ordinary_pair", "ordinary", sp))
        seed += 1
    for i in range(2):
        fam_idx = 0 if i == 0 else 2
        sp = "dev_split_a" if fam_idx < 2 else "dev_split_b"
        pairs.append(build_arm_twin_pair(seed, fam_idx, "ordinary_pair", "ordinary", sp))
        seed += 1

    # Uninformative fourth inconclusive controls (2 tabletop + 2 arm)
    for i in range(2):
        fam_idx = 0 if i == 0 else 2
        sp = "dev_split_a" if fam_idx < 2 else "dev_split_b"
        pairs.append(build_tabletop_twin_pair(seed, fam_idx, "uninformative_fourth", "localized_rough_patch", sp))
        seed += 1
    for i in range(2):
        fam_idx = 1 if i == 0 else 3
        sp = "dev_split_a" if fam_idx < 2 else "dev_split_b"
        pairs.append(build_arm_twin_pair(seed, fam_idx, "uninformative_fourth", "slipping_belt_threshold", sp))
        seed += 1

    # Compute evaluator source hash so canonical private digest covers code + full specs!
    eval_path = Path(__file__).parent / "evaluator.py"
    eval_code_hash = hashlib.sha256(eval_path.read_bytes()).hexdigest() if eval_path.is_file() else "pending"

    # Build strictly planner-visible public manifest (NO hidden physics, NO twin_slot, NO pair_regime!)
    public_worlds = []
    for p in pairs:
        for w in p["twins"]:
            public_worlds.append({
                "world_id": w["world_id"],
                "domain": w["domain"],
                "split_name": w["split_name"],
                "setup_family": w["setup_family"],
                "nominal_world": w["nominal_world"],
                "demo_actions": w["demo_actions"],
                "shared_attempt_action": w["shared_attempt_action"],
                "actions_64": w["actions_64"],
                "new_commands_32": w["new_commands_32"],
                "goal_initial": w["goal_initial"],
                "goal_new": w["goal_new"],
            })
    # Sort public worlds by opaque world_id so ordering leaks ZERO pair/twin/regime information!
    public_worlds.sort(key=lambda x: x["world_id"])
    public_digest = stable_hash(public_worlds)

    private_canonical = {
        "schema_version": "track_b_v2_private_canonical_v1",
        "evaluator_version": EVALUATOR_VERSION,
        "evaluator_source_sha256": eval_code_hash,
        "confirmation_partition_status": "UNGENERATED (reserved seeds >= 79000)",
        "reserved_panels_untouched": list(RESERVED_RANGES),
        "n_pairs": len(pairs),
        "n_worlds": len(pairs) * 2,
        "regime_pair_counts": {
            reg: sum(1 for p in pairs if p["pair_regime"] == reg)
            for reg in sorted({p["pair_regime"] for p in pairs})
        },
        "public_manifest_sha256": public_digest,
        "pairs": pairs,
    }
    full_private_digest = stable_hash(private_canonical)
    private_canonical["full_private_canonical_sha256"] = full_private_digest

    public_manifest = {
        "schema_version": "track_b_v2_public_manifest_v1",
        "evaluator_version": EVALUATOR_VERSION,
        "confirmation_partition_status": "UNGENERATED (reserved seeds >= 79000)",
        "n_worlds": len(public_worlds),
        "public_manifest_sha256": public_digest,
        "private_canonical_sha256_reference": full_private_digest,
        "worlds": public_worlds,
    }
    return public_manifest, private_canonical
