"""Single canonical source of truth for motion pricing, episode scoring, and physical feasibility checks.

Every discrete bank, continuous CEM objective, differentiable PyTorch Adam objective, and final
realized episode scorer MUST call functions in this module so pricing can never diverge across planners.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

PI_JAM: float = 0.25
C_DEFECT: float = 18.0
C_REWORK: float = 4.0
C_CHECK: float = 0.20
C_LOCK: float = 2.60
C_MOVE: float = 4.50
C_ROT: float = 0.45
C_PROBE: float = 2.0 * C_CHECK  # $0.40 per paired seated+jammed calibration probe

TABLE_HALF_BOUND: float = 0.36
FRAG_CLEAR_RADIUS: float = 0.082  # physical minimum clearance matching project_feasible_meta


def wrap_angle_np(a: float | np.ndarray) -> float | np.ndarray:
    res = np.arctan2(np.sin(a), np.cos(a))
    return float(res) if np.ndim(a) == 0 else res


def motion_cost_np(
    nom_yaw: float,
    new_yaw: float,
    nom_xy: np.ndarray,
    new_xy: np.ndarray,
    c_move: float = C_MOVE,
    c_rot: float = C_ROT,
) -> float:
    """Canonical motion cost: C_MOVE * sum_k ||dx_k||_2 + C_ROT * (|wrap(new_yaw - nom_yaw)| / pi)."""
    nom_arr = np.asarray(nom_xy, dtype=np.float64)
    new_arr = np.asarray(new_xy, dtype=np.float64)
    dm = float(np.linalg.norm(new_arr - nom_arr, axis=-1).sum()) if nom_arr.size else 0.0
    dr = abs(float(wrap_angle_np(float(new_yaw) - float(nom_yaw)))) / math.pi
    return float(c_move * dm + c_rot * dr)


def motion_cost_torch(
    nom_yaw: Any,
    new_yaw: Any,
    nom_xy: Any,
    new_xy: Any,
    obs_mask: Any,
    c_move: float = C_MOVE,
    c_rot: float = C_ROT,
    eps: float = 1e-12,
) -> Any:
    """Exact differentiable PyTorch mirror of `motion_cost_np` (normalizes rotation by pi!)."""
    import torch

    dy = torch.abs(torch.atan2(torch.sin(new_yaw - nom_yaw), torch.cos(new_yaw - nom_yaw))) / math.pi
    sq_dist = ((new_xy - nom_xy) ** 2).sum(dim=-1)
    mv = (torch.sqrt(sq_dist + eps) * obs_mask).sum(dim=-1)
    return c_move * mv + c_rot * dy


def expected_post_cost_np(
    p_seated_given_ok: float,
    p_seated_given_jam: float,
    pi_jam: float = PI_JAM,
    c_check: float = C_CHECK,
    c_rework: float = C_REWORK,
    c_defect: float = C_DEFECT,
) -> float:
    return float(
        c_check
        + (1.0 - pi_jam) * (1.0 - p_seated_given_ok) * c_rework
        + pi_jam * p_seated_given_jam * c_defect
    )


def score_episode_components(
    use_clamp: bool,
    motion_usd: float,
    r0: int | None,
    r1: int | None,
    pi_jam: float = PI_JAM,
    c_check: float = C_CHECK,
    c_rework: float = C_REWORK,
    c_defect: float = C_DEFECT,
    c_lock: float = C_LOCK,
) -> dict[str, float | int]:
    """Exact decomposed episode metrics separating economics, defects, conditional missed jams, rework, and escalation."""
    if use_clamp:
        return {
            "total_cost": float(c_lock),
            "motion_cost": 0.0,
            "check_cost": 0.0,
            "escalation_cost": float(c_lock),
            "expected_rework_cost": 0.0,
            "expected_defect_cost": 0.0,
            "expected_shipped_defect": 0.0,   # P(jam & ship)
            "cond_missed_jam": 0.0,           # P(report==SEATED | jammed, inspected); NaN-free 0 when clamped, track inspected separately!
            "false_rework": 0.0,              # P(report!=SEATED | seated)
            "escalated": 1,
            "inspected": 0,
        }
    assert r0 is not None and r1 is not None
    missed_jam = 1.0 if int(r1) == 0 else 0.0
    false_rew = 1.0 if int(r0) != 0 else 0.0
    exp_def_prob = pi_jam * missed_jam
    exp_rew_prob = (1.0 - pi_jam) * false_rew
    exp_def_usd = exp_def_prob * c_defect
    exp_rew_usd = exp_rew_prob * c_rework
    tot = float(motion_usd) + float(c_check) + exp_rew_usd + exp_def_usd
    return {
        "total_cost": float(tot),
        "motion_cost": float(motion_usd),
        "check_cost": float(c_check),
        "escalation_cost": 0.0,
        "expected_rework_cost": float(exp_rew_usd),
        "expected_defect_cost": float(exp_def_usd),
        "expected_shipped_defect": float(exp_def_prob),
        "cond_missed_jam": float(missed_jam),
        "false_rework": float(false_rew),
        "escalated": 0,
        "inspected": 1,
    }


def verify_action_feasibility(
    frag_xy: tuple[float, float],
    obs_xy: np.ndarray,
    obs_dims: np.ndarray,
    use_clamp: bool = False,
    table_half: float = TABLE_HALF_BOUND,
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Verify tabletop bounds and non-overlap clearance matching `project_feasible_meta`."""
    if use_clamp or len(obs_xy) == 0:
        return {"feasible": True, "max_bound_viol": 0.0, "max_frag_overlap": 0.0, "max_pair_overlap": 0.0}
    xy = np.asarray(obs_xy, dtype=np.float64)
    dims = np.asarray(obs_dims, dtype=np.float64)
    fxy = np.asarray(frag_xy, dtype=np.float64)

    max_bv = 0.0
    max_fo = 0.0
    max_po = 0.0
    M = len(xy)
    for k in range(M):
        lim_x = table_half - dims[k, 0]
        lim_y = table_half - dims[k, 1]
        max_bv = max(max_bv, abs(xy[k, 0]) - lim_x, abs(xy[k, 1]) - lim_y)
        r_obs = float(math.hypot(dims[k, 0], dims[k, 1]))
        min_df = 0.068 + r_obs * 0.72
        df = float(np.linalg.norm(xy[k] - fxy))
        max_fo = max(max_fo, min_df - df)
    for i in range(M):
        for j in range(i + 1, M):
            ri = float(math.hypot(dims[i, 0], dims[i, 1]))
            rj = float(math.hypot(dims[j, 0], dims[j, 1]))
            min_dp = (ri + rj) * 0.78
            dp = float(np.linalg.norm(xy[i] - xy[j]))
            max_po = max(max_po, min_dp - dp)
    ok = (max_bv <= tol) and (max_fo <= 0.015) and (max_po <= 0.015)
    return {
        "feasible": bool(ok),
        "max_bound_viol": round(float(max_bv), 5),
        "max_frag_overlap": round(float(max_fo), 5),
        "max_pair_overlap": round(float(max_po), 5),
    }
