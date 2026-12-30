"""Frozen grouping, split manifest, and world generators for Track B.

Strictly uses fresh development seeds ONLY:
  - Tabletop (Rapier 3D): seeds 71001..71024 (24 independent worlds, 6 mechanism families)
  - Articulated Arm (MuJoCo 3.17): seeds 72001..72028 (28 independent worlds, 7 mechanism families)
  - Reserved evaluation panels (<1000, 2001-2060, 2101-2160, 9001-9060) are NEVER touched.
  - Final confirmation partition (79001+) is explicitly UNGENERATED.

All split hashes are computed deterministically BEFORE any example is evaluated.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

RESERVED_RANGES = ((0, 999), (2001, 2060), (2101, 2160), (9001, 9060))


def assert_fresh_dev_seed(seed: int) -> None:
    for lo, hi in RESERVED_RANGES:
        if lo <= seed <= hi:
            raise ValueError(f"Seed {seed} overlaps reserved panel [{lo}, {hi}]!")
    if seed >= 79000:
        raise ValueError(f"Seed {seed} falls in ungenerated confirmation range >=79000!")


def stable_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _make_tabletop_actions(seed: int, n_pool: int, n_new: int = 16) -> tuple[list[list[float]], list[list[float]]]:
    """Generate deterministic diverse tabletop launch velocities [vx, vy, vz] spaced by stopping distance across both lanes."""
    rng = np.random.default_rng(seed * 13 + 7)
    pool: list[list[float]] = []
    # Space by nominal stopping distance d = v^2 / (2 * 0.22 * 9.81) so 1.8..9.5 m covers both ordinary & high-drag regimes!
    dists = np.linspace(1.8, 9.5, 8)
    speeds = [math.sqrt(d * 2.0 * 0.22 * 9.81) for d in dists]
    # Cover -z bank/lower lane, +z upper lane, and wide curves without wasting shots straight into CenterPillar
    angles = [-0.66, -0.48, -0.35, -0.22, 0.22, 0.35, 0.48, 0.66]
    if n_pool > 64:
        dists = np.linspace(1.6, 9.8, 16)
        speeds = [math.sqrt(d * 2.0 * 0.22 * 9.81) for d in dists]
        angles = list(np.linspace(-0.72, -0.16, 8)) + list(np.linspace(0.16, 0.72, 8))
    for sp in speeds:
        for ang in angles:
            if len(pool) >= n_pool:
                break
            vx = round(float(sp * math.cos(ang)), 4)
            vz = round(float(sp * math.sin(ang)), 4)
            pool.append([vx, 0.0, vz])
        if len(pool) >= n_pool:
            break
    while len(pool) < n_pool:
        d = float(rng.uniform(1.6, 7.0))
        sp = math.sqrt(d * 2.0 * 0.22 * 9.81)
        ang = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.70))
        pool.append([round(sp * math.cos(ang), 4), 0.0, round(sp * math.sin(ang), 4)])

    # Genuinely new commands (strictly disjoint from pool, revealed ONLY with new goal!)
    new_cmds: list[list[float]] = []
    rng_new = np.random.default_rng(seed * 31 + 99)
    for k in range(n_new):
        d = float(rng_new.uniform(2.2, 6.4))
        sp = math.sqrt(d * 2.0 * 0.22 * 9.81)
        side = 1.0 if (k % 2 == 0) else -1.0
        ang = side * float(rng_new.uniform(0.22, 0.62))
        new_cmds.append([round(sp * math.cos(ang), 4), 0.0, round(sp * math.sin(ang), 4)])
    return pool, new_cmds


def _make_arm_actions(seed: int, n_pool: int, n_new: int = 16) -> tuple[list[list[float]], list[list[float]]]:
    """Generate deterministic diverse 3-DOF arm target commands [q0, q1, q2, speed_scale]."""
    rng = np.random.default_rng(seed * 17 + 11)
    pool: list[list[float]] = []
    # Stratified 3D joint-space grid covering reachable workspace cleanly (including overdrive for stiction/spring!)
    q0s = np.linspace(-0.98, 0.98, 4)
    q1s = np.linspace(-0.78, 0.12, 4)
    q2s = np.linspace(-0.75, 0.22, 4)
    for q0 in q0s:
        for q1 in q1s:
            for q2 in q2s:
                if len(pool) >= n_pool:
                    break
                sp = float(rng.uniform(0.85, 1.55))
                pool.append([
                    round(float(q0 + rng.uniform(-0.05, 0.05)), 4),
                    round(float(q1 + rng.uniform(-0.04, 0.04)), 4),
                    round(float(q2 + rng.uniform(-0.04, 0.04)), 4),
                    round(sp, 3),
                ])
    while len(pool) < n_pool:
        pool.append([
            round(float(rng.uniform(-0.90, 0.90)), 4),
            round(float(rng.uniform(-0.70, 0.10)), 4),
            round(float(rng.uniform(-0.70, 0.22)), 4),
            round(float(rng.uniform(0.80, 1.65)), 3),
        ])
    new_cmds: list[list[float]] = []
    rng_new = np.random.default_rng(seed * 37 + 101)
    for _ in range(n_new):
        new_cmds.append([
            round(float(rng_new.uniform(-0.82, 0.82)), 4),
            round(float(rng_new.uniform(-0.62, 0.05)), 4),
            round(float(rng_new.uniform(-0.62, 0.15)), 4),
            round(float(rng_new.uniform(0.85, 1.55)), 3),
        ])
    return pool, new_cmds


def build_tabletop_world_spec(seed: int, family_idx: int, mech_family: str) -> dict[str, Any]:
    """Construct one independent tabletop world (non-sphere dynamic bodies, obstacles, forbidden zone, hidden mechanism)."""
    assert_fresh_dev_seed(seed)
    rng = np.random.default_rng(seed)

    # Four distinct geometry & object-shape families (preventing near-duplicate layouts!)
    shape_families = ["sliding_box", "rolling_cylinder", "box_with_relay_crate", "banked_corridor_box"]
    shape_fam = shape_families[family_idx % len(shape_families)]

    floor_fric = round(float(rng.uniform(0.18, 0.26)), 3)
    if shape_fam == "sliding_box":
        actor = {"name": "SliderBox", "kind": "Box", "pos": [0.0, 0.16, 0.0], "size": [0.36, 0.30, 0.36],
                 "dynamic": True, "mass": round(float(rng.uniform(0.85, 1.25)), 3), "friction": floor_fric, "bounce": 0.35, "drag": 0.04}
    elif shape_fam == "rolling_cylinder":
        actor = {"name": "PuckCyl", "kind": "Cylinder", "pos": [0.0, 0.16, 0.0], "size": [0.36, 0.30, 0.36],
                 "dynamic": True, "mass": round(float(rng.uniform(0.75, 1.15)), 3), "friction": floor_fric, "bounce": 0.40, "drag": 0.04}
    elif shape_fam == "box_with_relay_crate":
        actor = {"name": "StrikerBox", "kind": "Box", "pos": [0.0, 0.16, 0.0], "size": [0.34, 0.30, 0.34],
                 "dynamic": True, "mass": 1.1, "friction": floor_fric, "bounce": 0.45, "drag": 0.04}
    else:
        actor = {"name": "CornerSlider", "kind": "Box", "pos": [0.0, 0.16, 0.0], "size": [0.34, 0.28, 0.34],
                 "dynamic": True, "mass": 1.0, "friction": floor_fric, "bounce": 0.60, "drag": 0.03}

    obs_x = round(float(rng.uniform(2.0, 2.5)), 3)
    obs_z = round(float(rng.uniform(-0.25, 0.25)), 3)
    items: list[dict[str, Any]] = [
        actor,
        # Central divider obstacle (creates multiple routes: +z lane, -z lane, or banked side wall!)
        {"name": "CenterPillar", "kind": "Box", "pos": [obs_x, 0.35, obs_z], "size": [0.42, 0.70, 0.72],
         "dynamic": False, "friction": 0.25, "bounce": 0.55},
        # Side bank wall (enables genuine rebound routes!)
        {"name": "BankWall", "kind": "Box", "pos": [2.6, 0.40, -1.95], "size": [4.8, 0.80, 0.25],
         "dynamic": False, "friction": 0.22, "bounce": 0.72},
    ]
    if shape_fam == "box_with_relay_crate":
        # Movable secondary dynamic object sitting in the +z lane!
        items.append({
            "name": "RelayCrate", "kind": "Box", "pos": [obs_x + 0.55, 0.18, 0.95], "size": [0.36, 0.34, 0.36],
            "dynamic": True, "mass": 0.65, "friction": 0.22, "bounce": 0.45, "drag": 0.05,
        })
    elif shape_fam == "banked_corridor_box":
        items.append({
            "name": "UpperWall", "kind": "Box", "pos": [2.7, 0.40, 2.05], "size": [4.6, 0.80, 0.25],
            "dynamic": False, "friction": 0.22, "bounce": 0.72,
        })

    # Forbidden hazard zone sitting behind CenterPillar off on the opposite flank (never overlapping target bay!)
    forb_z = round(float(rng.uniform(1.65, 1.95) * (-1 if mech_family in ("localized_rough_strip", "ordinary") else 1)), 3)
    forbidden_zone = {"cx": round(obs_x + 1.05, 3), "cz": forb_z, "hx": 0.34, "hz": 0.34}

    nominal_world: dict[str, Any] = {
        "world_id": f"tt_{seed}",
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
        "seconds": 2.3,
        "actor_index": 0,
        "items": items,
        "forbidden_zone": forbidden_zone,
    }

    # Build privileged true world (hidden mechanism kept strictly inside evaluator!)
    true_world = json.loads(json.dumps(nominal_world))
    observably_distinguishable = True
    can_extended_baseline_model = False
    if mech_family == "ordinary":
        observably_distinguishable = False
        can_extended_baseline_model = True
    elif mech_family == "localized_rough_strip":
        # Rough strip sits across the +z corridor [1.15..3.15, z in 0.25..2.05] (where +z demo & attempt pass!)
        true_world["hidden_mechanism"] = {
            "kind": "localized_rough_strip",
            "box": [1.15, 3.15, 0.25, 2.05],
            "extra_decel": round(float(rng.uniform(3.2, 4.4)), 2),
        }
    elif mech_family == "velocity_threshold_bounce":
        # Nonlinear velocity-threshold bounce on wall/obstacle impacts above 3.4 m/s!
        true_world["hidden_mechanism"] = {
            "kind": "velocity_threshold_bounce",
            "v_thresh": round(float(rng.uniform(3.1, 3.7)), 2),
            "bounce_mult": round(float(rng.uniform(1.45, 1.72)), 2),
            "tangential_kick_z": round(float(rng.uniform(1.3, 2.0) * (1 if seed % 2 else -1)), 2),
        }
    elif mech_family == "localized_crosswind_zone":
        # Localized lateral crosswind beyond x = 1.65 m
        true_world["hidden_mechanism"] = {
            "kind": "localized_crosswind_zone",
            "box": [1.65, 5.2, -2.5, 2.5],
            "accel": [0.0, 0.0, round(float(rng.uniform(2.6, 3.8) * (1 if seed % 2 else -1)), 2)],
        }
    elif mech_family == "shifted_or_hidden_obstacle":
        # Hidden low bumper blocking the inner -z lane (leaving the outer BankWall rebound lane open; changes contact order!)
        true_world["items"].append({
            "name": "HiddenBumper", "kind": "Box", "pos": [round(obs_x + 0.55, 3), 0.25, -1.00],
            "size": [0.28, 0.50, 0.54], "dynamic": False, "friction": 0.30, "bounce": 0.75,
        })
        true_world["hidden_mechanism"] = {"kind": "shifted_or_hidden_obstacle", "name": "HiddenBumper"}
    elif mech_family == "ambiguous_unobservable_strip":
        # Rough strip placed strictly in far -z corner [-2.5..-1.0] untouched by the +z/center demos & attempt!
        true_world["hidden_mechanism"] = {
            "kind": "ambiguous_unobservable_strip",
            "box": [2.2, 4.5, -2.3, -1.05],
            "extra_decel": 9.5,
        }
        observably_distinguishable = False
    else:
        raise ValueError(f"Unknown tabletop mechanism family: {mech_family}")

    # Fixed 3 demonstrations + 1 shared attempt (chosen purely by geometry, NEVER consulting hidden outcomes!)
    # Demos explore center-right (+z), center-left (-z low speed), and bank wall bounce.
    demo_actions = [
        [4.9, 0.0, 1.55],   # passes through +z lane (reveals localized_rough_strip & crosswind!)
        [4.4, 0.0, -2.15],  # banks off BankWall at speed > 4.2 (reveals velocity_threshold_bounce!)
        [5.2, 0.0, -1.05],  # passes near lower corridor (reveals HiddenBumper & crosswind!)
    ]
    if mech_family == "ambiguous_unobservable_strip":
        # Keep demos & shared attempt strictly in the +z / center lane so the far -z strip is genuinely unobservable!
        demo_actions = [
            [4.5, 0.0, 1.35],
            [3.6, 0.0, 0.85],
            [5.1, 0.0, 1.65],
        ]
        shared_attempt = [4.1, 0.0, 1.10]
    else:
        shared_attempt = [5.6, 0.0, 1.35]

    # Initial goal vs DIFFERENT world-frame new goal (revealed ONLY after forecast commit + evidence update!)
    goal_initial = {
        "name": "InitialBay",
        "target_xz": [round(obs_x + 1.25, 3), 1.25],
        "radius_m": 0.60,
        "avoid_forbidden": True,
    }
    # New world-frame goal placed cleanly along the reachable +z / -z corridors (separate from pillar shadow & forbidden zone!)
    if mech_family == "localized_rough_strip":
        # Past the +z rough strip: nominal mid-speed lands here, rough strip stops it short so a faster throw is needed!
        new_t = [round(obs_x + 1.45, 3), 1.38]
    elif mech_family == "velocity_threshold_bounce":
        # BankWall rebound landing zone (fast shots trigger velocity-threshold bounce & overshoot far past nominal!)
        new_t = [round(obs_x + 3.55, 3), -0.15]
    elif mech_family == "localized_crosswind_zone":
        new_t = [round(obs_x + 1.45, 3), round(1.25 if seed % 2 else -1.25, 3)]
    elif mech_family == "shifted_or_hidden_obstacle":
        # Reachable via outer BankWall rebound or wide lane; inner -z nominal shot slams into HiddenBumper!
        new_t = [round(obs_x + 2.85, 3), -0.45]
    elif mech_family == "ambiguous_unobservable_strip":
        new_t = [round(obs_x + 1.35, 3), -1.35]
    else:
        new_t = [round(obs_x + 1.25, 3), round(1.25 if seed % 2 else 1.15, 3)]

    goal_new = {
        "name": "RevisedBay",
        "target_xz": new_t,
        "radius_m": 0.65,
        "avoid_forbidden": True,
    }

    split_group = (
        "dev_ordinary_control" if mech_family == "ordinary"
        else "dev_ambiguous_control" if mech_family == "ambiguous_unobservable_strip"
        else "dev_heldout_mech" if mech_family in ("velocity_threshold_bounce", "shifted_or_hidden_obstacle")
        else "dev_in_family_mech"
    )

    actions_64, new_cmds_16 = _make_tabletop_actions(seed, 64, 16)
    actions_256, _ = _make_tabletop_actions(seed, 256, 16)

    return {
        "world_id": f"tt_{seed}",
        "seed": seed,
        "domain": "tabletop",
        "geometry_family": shape_fam,
        "mechanism_family": mech_family,
        "split_group": split_group,
        "observably_distinguishable": observably_distinguishable,
        "can_extended_baseline_model": can_extended_baseline_model,
        "nominal_world": nominal_world,
        "true_world": true_world,
        "demo_actions": demo_actions,
        "shared_attempt_action": shared_attempt,
        "actions_64": actions_64,
        "actions_256": actions_256,
        "new_commands": new_cmds_16,
        "goal_initial": goal_initial,
        "goal_new": goal_new,
        "noise_std_m": 0.004,
    }


def build_arm_world_spec(seed: int, family_idx: int, mech_family: str) -> dict[str, Any]:
    """Construct one independent 3-DOF MuJoCo articulated arm world with unfamiliar drive effect."""
    assert_fresh_dev_seed(seed)
    rng = np.random.default_rng(seed)

    arm_geom_fams = ["compact_fast", "long_reach", "heavy_forearm", "offset_obstacle"]
    geom_fam = arm_geom_fams[family_idx % len(arm_geom_fams)]
    if geom_fam == "compact_fast":
        l1, l2, m1, m2 = 0.38, 0.34, 0.72, 0.45
    elif geom_fam == "long_reach":
        l1, l2, m1, m2 = 0.46, 0.40, 0.90, 0.58
    elif geom_fam == "heavy_forearm":
        l1, l2, m1, m2 = 0.42, 0.36, 0.85, 0.82
    else:
        l1, l2, m1, m2 = 0.44, 0.35, 0.80, 0.52

    # Place obstacle and forbidden zone off the center axis so q_init=[0, 0.1, -0.3] starts completely clear!
    obs_side = 1.0 if (seed % 2 == 0) else -1.0
    obs_y = round(float(obs_side * rng.uniform(0.28, 0.36)), 3)
    obstacle = [round(l1 * 1.15, 3), obs_y, 0.52, 0.048]
    forbidden_zone = [round(l1 * 1.30, 3), round(-obs_y * 1.05, 3), 0.54, 0.075]

    nominal_world: dict[str, Any] = {
        "world_id": f"arm_{seed}",
        "revision": "rev_0",
        "domain": "arm",
        "l1": l1,
        "l2": l2,
        "m1": m1,
        "m2": m2,
        "seconds": 0.50,
        "q_init": [0.0, 0.10, -0.30],
        "kp": [22.0, 26.0, 18.0],
        "kd": [2.8, 3.2, 2.2],
        "torque_scale": [1.0, 1.0, 1.0],
        "delay_s": 0.0,
        "obstacle": obstacle,
        "forbidden_zone": forbidden_zone,
    }

    true_world = json.loads(json.dumps(nominal_world))
    observably_distinguishable = True
    can_extended_baseline_model = False

    if mech_family == "ordinary":
        observably_distinguishable = False
        can_extended_baseline_model = True
    elif mech_family == "actuation_delay":
        true_world["hidden_mechanism"] = {
            "kind": "actuation_delay",
            "extra_delay_s": round(float(rng.uniform(0.065, 0.105)), 3),
        }
        can_extended_baseline_model = True
    elif mech_family == "torque_loss":
        true_world["hidden_mechanism"] = {
            "kind": "torque_loss",
            "loss_scale": [
                round(float(rng.uniform(0.55, 0.72)), 3),
                round(float(rng.uniform(0.55, 0.72)), 3),
                round(float(rng.uniform(0.52, 0.70)), 3),
            ],
        }
        can_extended_baseline_model = True
    elif mech_family == "joint_stiction_deadzone":
        true_world["hidden_mechanism"] = {
            "kind": "joint_stiction_deadzone",
            "deadzone_tau": [
                round(float(rng.uniform(2.8, 3.8)), 2),
                round(float(rng.uniform(3.0, 4.2)), 2),
                round(float(rng.uniform(2.2, 3.2)), 2),
            ],
        }
    elif mech_family == "motor_cross_coupling":
        true_world["hidden_mechanism"] = {
            "kind": "motor_cross_coupling",
            "couple_0_to_1": round(float(rng.uniform(0.45, 0.65) * (1 if seed % 2 else -1)), 3),
            "couple_1_to_2": round(float(rng.uniform(-0.65, -0.45)), 3),
            "spring_k": round(float(rng.uniform(3.2, 4.4)), 2),
        }
    elif mech_family == "slipping_belt_threshold":
        true_world["hidden_mechanism"] = {
            "kind": "slipping_belt_threshold",
            "tau_slip": round(float(rng.uniform(4.4, 5.6)), 2),
            "slip_keep": round(float(rng.uniform(0.18, 0.30)), 2),
        }
    elif mech_family == "ambiguous_unobservable_drive":
        # High slip threshold (10.5 N*m) NEVER exceeded by the gentle demos/attempt, triggered only by fast commands!
        true_world["hidden_mechanism"] = {
            "kind": "ambiguous_unobservable_drive",
            "tau_slip": 10.5,
            "slip_keep": 0.20,
        }
        observably_distinguishable = False
    else:
        raise ValueError(f"Unknown arm mechanism family: {mech_family}")

    if mech_family == "ambiguous_unobservable_drive":
        demo_actions = [
            [0.25, -0.10, -0.20, 0.65],
            [-0.25, -0.05, -0.15, 0.65],
            [0.15, -0.18, -0.25, 0.60],
        ]
        shared_attempt = [-0.15, -0.12, -0.22, 0.65]
    else:
        demo_actions = [
            [0.75, -0.45, -0.35, 1.25],
            [-0.70, -0.35, 0.10, 1.15],
            [0.40, -0.60, -0.55, 1.35],
        ]
        shared_attempt = [0.85, -0.50, -0.40, 1.40]

    # Compute reachable world-frame goals directly on the arm's 3D kinematic workspace (fixed in world frame!)
    # Forward kinematics of the 3-DOF arm including nominal gravity sag (~+0.14 rad on shoulder, +0.08 on elbow):
    def _fk(q0: float, q1: float, q2: float) -> list[float]:
        q1e = q1 + 0.14
        q2e = q2 + 0.08
        r_xy = l1 * math.cos(q1e) + l2 * math.cos(q1e + q2e)
        z = 0.62 - l1 * math.sin(q1e) - l2 * math.sin(q1e + q2e)
        return [round(r_xy * math.cos(q0), 3), round(r_xy * math.sin(q0), 3), round(z, 3)]

    g_q0 = float(rng.uniform(-0.55, 0.55))
    g_q1 = float(rng.uniform(-0.42, -0.10))
    g_q2 = float(rng.uniform(-0.42, 0.00))
    goal_initial = {
        "name": "InitialReach",
        "target_xyz": _fk(0.38 if seed % 2 else -0.38, -0.25, -0.22),
        "radius_m": 0.115,
        "avoid_forbidden": True,
    }
    goal_new = {
        "name": "RevisedReach",
        "target_xyz": _fk(g_q0, g_q1, g_q2),
        "radius_m": 0.115,
        "avoid_forbidden": True,
    }

    split_group = (
        "dev_ordinary_control" if mech_family == "ordinary"
        else "dev_ambiguous_control" if mech_family == "ambiguous_unobservable_drive"
        else "dev_extended_baseline_covered" if mech_family in ("actuation_delay", "torque_loss")
        else "dev_heldout_mech"
    )

    actions_64, new_cmds_16 = _make_arm_actions(seed, 64, 16)
    actions_256, _ = _make_arm_actions(seed, 256, 16)

    return {
        "world_id": f"arm_{seed}",
        "seed": seed,
        "domain": "arm",
        "geometry_family": geom_fam,
        "mechanism_family": mech_family,
        "split_group": split_group,
        "observably_distinguishable": observably_distinguishable,
        "can_extended_baseline_model": can_extended_baseline_model,
        "nominal_world": nominal_world,
        "true_world": true_world,
        "demo_actions": demo_actions,
        "shared_attempt_action": shared_attempt,
        "actions_64": actions_64,
        "actions_256": actions_256,
        "new_commands": new_cmds_16,
        "goal_initial": goal_initial,
        "goal_new": goal_new,
        "noise_std_m": 0.0025,
    }


def build_frozen_manifest() -> dict[str, Any]:
    """Build and hash the complete Track B development manifest BEFORE generating/evaluating any outcomes."""
    tabletop_fams = [
        "ordinary",
        "localized_rough_strip",
        "velocity_threshold_bounce",
        "localized_crosswind_zone",
        "shifted_or_hidden_obstacle",
        "ambiguous_unobservable_strip",
    ]
    arm_fams = [
        "ordinary",
        "actuation_delay",
        "torque_loss",
        "joint_stiction_deadzone",
        "motor_cross_coupling",
        "slipping_belt_threshold",
        "ambiguous_unobservable_drive",
    ]

    worlds: list[dict[str, Any]] = []
    seed_tt = 71001
    for mf in tabletop_fams:
        for fi in range(4):
            worlds.append(build_tabletop_world_spec(seed_tt, fi, mf))
            seed_tt += 1

    seed_arm = 72001
    for mf in arm_fams:
        for fi in range(4):
            worlds.append(build_arm_world_spec(seed_arm, fi, mf))
            seed_arm += 1

    # Compute split-level SHA-256 hashes strictly over metadata + nominal worlds + action pools
    split_records = {}
    for w in worlds:
        sg = w["split_group"]
        split_records.setdefault(sg, []).append({
            "world_id": w["world_id"],
            "seed": w["seed"],
            "domain": w["domain"],
            "geometry_family": w["geometry_family"],
            "mechanism_family": w["mechanism_family"],
            "nominal_hash": stable_hash(w["nominal_world"]),
            "actions_64_hash": stable_hash(w["actions_64"]),
            "new_commands_hash": stable_hash(w["new_commands"]),
            "goal_new_hash": stable_hash(w["goal_new"]),
        })

    split_hashes = {sg: stable_hash(recs) for sg, recs in sorted(split_records.items())}
    manifest_hash = stable_hash(split_hashes)

    return {
        "schema_version": "track_b_manifest_v1",
        "confirmation_partition_status": "UNGENERATED (reserved seeds >= 79000)",
        "reserved_panels_untouched": list(RESERVED_RANGES),
        "total_worlds": len(worlds),
        "tabletop_worlds": sum(1 for w in worlds if w["domain"] == "tabletop"),
        "arm_worlds": sum(1 for w in worlds if w["domain"] == "arm"),
        "split_counts": {sg: len(recs) for sg, recs in sorted(split_records.items())},
        "split_hashes": split_hashes,
        "manifest_sha256": manifest_hash,
        "worlds": worlds,
    }
