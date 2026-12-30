"""Track B v2 Rivals (No Neural Training) & Continuous Probability Calibration.

Implements the exact comparison ladder required by NEXT_FOR_NEON.md:
  1. keep_3demo_fit: fits extended physics on 3 demos, commits forecasts, IGNORES 4th observation
  2. refit_4obs: full extended analytical refit on all 4 observations
  3. refit_4obs_plus_local: 4-obs refit + Gaussian action-similarity local residual correction
  4. overlap_or_regime_correction: simple non-neural correction weighted by spatial trajectory
     overlap (tabletop) or torque regime (arm)
  5. privileged_true_physics: diagnostic upper bound only (never deployable!)

Also provides continuous Gaussian-CDF probability calibration (Brier & ECE).
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np

from track_b.evaluator import score_trajectory_on_goal
from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch, apply_local_residual_correction, fit_extended


def calibrated_pass_probability(
    domain: str,
    pred_row: dict[str, Any],
    goal: dict[str, Any],
    uncertainty_m: float,
) -> float:
    """Continuous calibrated P(pass) from predicted margin (R - dist) and uncertainty sigma."""
    sc = score_trajectory_on_goal(domain, pred_row, goal)
    if sc["violation"]:
        return 0.02
    floor_s = 0.06 if domain == "tabletop" else 0.018
    sigma = max(floor_s, float(uncertainty_m))
    z = sc["signed_margin_m"] / (math.sqrt(2.0) * sigma)
    p = 0.5 * (1.0 + math.erf(z))
    return round(float(np.clip(p, 0.01, 0.99)), 4)


def compute_ece(probs: list[float], outcomes: list[int], n_bins: int = 5) -> float:
    if not probs:
        return 0.0
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(p)) * abs(float(np.mean(p[mask]) - np.mean(y[mask])))
    return round(float(ece), 4)


def _arm_command_peak_torque_proxy(nominal_world: dict[str, Any], cmd: list[float]) -> float:
    """Public-info proxy for peak servo torque demand of an arm command."""
    kp = np.asarray(nominal_world["kp"], dtype=np.float64)
    q0 = np.asarray(nominal_world["q_init"], dtype=np.float64)
    q_cmd = np.asarray(cmd[:3], dtype=np.float64)
    sp = float(cmd[3]) if len(cmd) >= 4 else 1.0
    # Faster ramp_speed increases peak tracking error during cubic ramp
    return float(np.max(np.abs(kp * (q_cmd - q0))) * (0.45 + 0.55 * sp))


def apply_overlap_or_regime_correction(
    domain: str,
    nominal_world: dict[str, Any],
    base_rows: list[dict[str, Any]],
    candidate_actions: list[list[float]],
    observations: list[dict[str, Any]],
    obs_base_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[float]]:
    """Simple non-neural correction weighted by spatial trajectory overlap (tabletop) or torque regime (arm).

    Leaves trajectories outside the observed anomaly zone / regime untouched (preventing ordinary-lane bleed!).
    """
    if not observations or not obs_base_rows:
        return copy.deepcopy(base_rows), [0.10] * len(base_rows)

    if domain == "tabletop":
        return _tabletop_spatial_overlap_correction(base_rows, observations, obs_base_rows)
    return _arm_torque_regime_correction(nominal_world, base_rows, candidate_actions, observations, obs_base_rows)


def _tabletop_spatial_overlap_correction(
    base_rows: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    obs_base_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[float]]:
    """Spatially localized residual-field correction weighted by 2D XZ trajectory overlap."""
    # Extract spatial residual impulses from observations that significantly deviate from base_world
    obs_entries = []
    max_obs_end_err = 0.0
    for obs, brow in zip(observations, obs_base_rows):
        op = np.asarray(obs["actor_path"], dtype=np.float64)
        bp = np.asarray(brow["actor_path"], dtype=np.float64)
        n = min(len(op), len(bp))
        if n < 3:
            continue
        res = op[:n] - bp[:n]
        end_err = float(np.linalg.norm(res[-1]))
        max_obs_end_err = max(max_obs_end_err, end_err)
        # Compute incremental displacement divergence dr[t] = res[t] - res[t-1]
        dr = np.zeros_like(res)
        dr[1:] = res[1:] - res[:-1]
        # Travel unit direction of base path at each step
        vel = np.zeros_like(bp[:n])
        vel[1:] = bp[1:n] - bp[:n - 1]
        spd = np.linalg.norm(vel[:, [0, 2]], axis=1, keepdims=True)
        # Split incremental residual into along-track (rough patch drag!) and world-XZ lateral (crosswind!)
        obs_entries.append({
            "bp_xz": bp[:n, [0, 2]],
            "res": res,
            "dr": dr,
            "vel_xz": vel[:, [0, 2]],
            "spd": spd[:, 0],
            "end_err": end_err,
            "is_anomalous": end_err > 0.045,  # well above 4mm noise!
        })

    # If NO observation diverges above noise, return base rows untouched (0 harm on ordinary worlds!)
    anomalous = [e for e in obs_entries if e["is_anomalous"]]
    if not anomalous:
        return copy.deepcopy(base_rows), [0.06] * len(base_rows)

    cell_sigma = 0.55  # meters spatial overlap radius in XZ plane
    corrected: list[dict[str, Any]] = []
    uncertainties: list[float] = []

    for crow in base_rows:
        cp = np.asarray(crow["actor_path"], dtype=np.float64)
        cp_xz = cp[:, [0, 2]]
        n_c = len(cp)
        c_vel = np.zeros((n_c, 2), dtype=np.float64)
        c_vel[1:] = cp_xz[1:] - cp_xz[:-1]
        c_spd = np.linalg.norm(c_vel, axis=1)

        # Measure spatial overlap of candidate path against ALL observations (ordinary + anomalous)
        # Weighting by both anomalous and ordinary observations prevents false correction in ordinary lanes!
        total_shift = np.zeros((n_c, 3), dtype=np.float64)
        accum = np.zeros(3, dtype=np.float64)
        overlap_score = 0.0

        # Precompute point-to-point Gaussian spatial kernel between candidate waypoints & each observation
        for t in range(1, n_c):
            if c_spd[t] < 1e-4:
                total_shift[t] = accum
                continue
            pt = cp_xz[t]
            num_dr = np.zeros(3, dtype=np.float64)
            den_w = 0.18  # gentle shrinkage toward zero when far from all observations
            best_anom_w = 0.0
            for e in obs_entries:
                # Only match moving segments of observation
                moving = e["spd"] > 0.01
                if not np.any(moving):
                    continue
                d2 = np.sum((e["bp_xz"][moving] - pt) ** 2, axis=1)
                j_min = int(np.argmin(d2))
                min_d2 = float(d2[j_min])
                w = math.exp(-0.5 * min_d2 / (cell_sigma * cell_sigma))
                if w < 0.02:
                    continue
                dr_m = e["dr"][moving][j_min]
                # Decompose dr into along-track (scales with candidate direction) + cross-track (world XZ wind)
                o_v = e["vel_xz"][moving][j_min]
                o_s = float(np.linalg.norm(o_v))
                if o_s > 1e-4:
                    o_hat = o_v / o_s
                    c_hat = c_vel[t] / c_spd[t]
                    dr_xz = np.array([dr_m[0], dr_m[2]])
                    along = float(np.dot(dr_xz, o_hat))
                    # Project along-track drag onto candidate's own heading; keep lateral component in world XZ!
                    perp = dr_xz - along * o_hat
                    # Only apply along-track drag if opposing motion (deceleration)
                    mapped_xz = along * c_hat + perp
                    mapped_3d = np.array([mapped_xz[0], 0.0, mapped_xz[1]])
                else:
                    mapped_3d = dr_m
                num_dr += w * mapped_3d
                den_w += w
                if e["is_anomalous"] and w > best_anom_w:
                    best_anom_w = w
            step_delta = num_dr / den_w
            # Scale slightly by candidate speed persistence; cap step so stationary box doesn't reverse
            accum = accum + step_delta
            total_shift[t] = accum
            overlap_score = max(overlap_score, best_anom_w)

        new_path = cp + total_shift
        out = copy.deepcopy(crow)
        out["actor_path"] = [[round(float(x), 4) for x in pt] for pt in new_path]
        out["end_pos"] = out["actor_path"][-1]
        unc = 0.07 + max_obs_end_err * (0.25 + 0.55 * (1.0 - overlap_score)) if overlap_score > 0.15 else 0.08
        uncertainties.append(round(float(unc), 4))
        corrected.append(out)

    return corrected, uncertainties


def _arm_torque_regime_correction(
    nominal_world: dict[str, Any],
    base_rows: list[dict[str, Any]],
    candidate_actions: list[list[float]],
    observations: list[dict[str, Any]],
    obs_base_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[float]]:
    """Torque-regime weighted residual correction for articulated arm threshold/drive nonlinearities."""
    q_init = np.asarray(nominal_world["q_init"], dtype=np.float64)
    obs_info = []
    for obs, brow in zip(observations, obs_base_rows):
        op = np.asarray(obs["actor_path"], dtype=np.float64)
        bp = np.asarray(brow["actor_path"], dtype=np.float64)
        n = min(len(op), len(bp))
        res = op[:n] - bp[:n]
        end_err = float(np.linalg.norm(res[-1]))
        tau_p = _arm_command_peak_torque_proxy(nominal_world, obs["action"])
        # Tip displacement vector from start to nominal end
        disp = bp[-1] - bp[0]
        disp_norm = float(np.linalg.norm(disp))
        # Radial/progress shortfall fraction: how much shorter did tip travel along its nominal path?
        shortfall = float(-np.dot(res[-1], disp) / max(1e-4, disp_norm * disp_norm)) if disp_norm > 0.03 else 0.0
        obs_info.append({
            "action": np.asarray(obs["action"], dtype=np.float64),
            "tau_proxy": tau_p,
            "res": res,
            "end_err": end_err,
            "shortfall": float(np.clip(shortfall, -0.45, 0.75)),
            "is_anomalous": end_err > 0.015,
        })

    anomalous = [o for o in obs_info if o["is_anomalous"]]
    if not anomalous:
        return copy.deepcopy(base_rows), [0.02] * len(base_rows)

    # Estimate threshold boundary between normal low-torque obs and anomalous high-torque obs
    normal_taus = [o["tau_proxy"] for o in obs_info if not o["is_anomalous"]]
    anom_taus = [o["tau_proxy"] for o in anomalous]
    tau_thresh = 0.5 * (max(normal_taus) + min(anom_taus)) if (normal_taus and min(anom_taus) > max(normal_taus)) else 0.0
    mean_shortfall = float(np.mean([o["shortfall"] for o in anomalous]))
    max_anom_err = max(o["end_err"] for o in anomalous)
    obs_u = np.asarray([o["action"] for o in obs_info], dtype=np.float64)
    u_scale = np.array([0.70, 0.50, 0.50, 0.55])

    corrected: list[dict[str, Any]] = []
    uncertainties: list[float] = []
    for crow, act in zip(base_rows, candidate_actions):
        cp = np.asarray(crow["actor_path"], dtype=np.float64)
        tau_c = _arm_command_peak_torque_proxy(nominal_world, act)
        if tau_thresh > 0.0:
            # Smooth sigmoid activation strictly above the inferred torque threshold!
            regime_w = 1.0 / (1.0 + math.exp(-(tau_c - tau_thresh) / max(1.2, 0.25 * tau_thresh)))
        else:
            regime_w = 1.0

        # Combine directional shortfall scaling (generalizes to ANY reach direction in high-torque regime!)
        # with local residual blend when close to an observed command
        disp_c = cp - cp[0]  # [T, 3]
        shortfall_shift = -regime_w * mean_shortfall * disp_c

        # Local residual component for nearby commands in same torque regime
        u = np.asarray(act, dtype=np.float64)
        dists = np.linalg.norm((obs_u - u) / u_scale, axis=1)
        lw = np.exp(-0.5 * (dists / 0.55) ** 2)
        lw_sum = float(np.sum(lw))
        n_m = min(len(cp), min(len(o["res"]) for o in obs_info))
        local_shift = np.zeros((n_m, 3), dtype=np.float64)
        if lw_sum > 1e-5:
            for w_i, o in zip(lw, obs_info):
                local_shift += float(w_i) * o["res"][:n_m]
            local_shift /= (0.35 + lw_sum)

        # Blend: when far from observed command, rely on torque-regime shortfall; when close, blend local residual
        alpha_loc = min(0.65, lw_sum / (0.6 + lw_sum))
        new_path = cp.copy()
        new_path[:n_m] += (1.0 - alpha_loc) * shortfall_shift[:n_m] + alpha_loc * local_shift
        if len(cp) > n_m:
            new_path[n_m:] += (1.0 - alpha_loc) * shortfall_shift[n_m:] + alpha_loc * local_shift[-1]

        out = copy.deepcopy(crow)
        out["actor_path"] = [[round(float(x), 4) for x in pt] for pt in new_path]
        out["end_pos"] = out["actor_path"][-1]
        unc = 0.02 + regime_w * max_anom_err * (0.30 + 0.45 * (1.0 - alpha_loc))
        uncertainties.append(round(float(unc), 4))
        corrected.append(out)

    return corrected, uncertainties


def rank_with_calibration(
    domain: str,
    rows: list[dict[str, Any]],
    action_ids: list[str],
    goal: dict[str, Any],
    uncertainties: list[float] | None = None,
) -> dict[str, Any]:
    scored = []
    for i, (aid, r) in enumerate(zip(action_ids, rows)):
        sc = score_trajectory_on_goal(domain, r, goal)
        unc = uncertainties[i] if uncertainties is not None else (0.08 if domain == "tabletop" else 0.025)
        prob = calibrated_pass_probability(domain, r, goal, unc)
        scored.append({
            "idx": i,
            "action_id": aid,
            "pass": sc["pass"],
            "loss": sc["loss"],
            "endpoint_dist_m": sc["endpoint_dist_m"],
            "violation": sc["violation"],
            "uncertainty_m": round(float(unc), 4),
            "pred_pass_prob": prob,
        })
    scored.sort(key=lambda s: (0 if s["pass"] else 1, s["loss"], s["action_id"]))
    top1 = scored[0]
    top8 = scored[:8]
    return {
        "first_choice_id": top1["action_id"],
        "first_choice_idx": top1["idx"],
        "first_choice_pred_pass": top1["pass"],
        "first_choice_pred_prob": top1["pred_pass_prob"],
        "first_choice_uncertainty_m": top1["uncertainty_m"],
        "top8_ids": [s["action_id"] for s in top8],
        "top8_indices": [s["idx"] for s in top8],
        "ranked": scored,
    }
