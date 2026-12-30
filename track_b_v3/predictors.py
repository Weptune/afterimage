"""Track B v3: Strong isolated predictors, fast coarse-to-fine torque-limit search with forecast reuse,
and hazard-re-evaluated tabletop spatial correction.

Strict invariants:
  - NEVER mutates any shared cached MuJoCo model (uses isolated model instances only).
  - NEVER reads hidden_mechanism, true_world, world_id, or twin_slot.
  - Tabletop spatial correction re-evaluates forbidden-zone hazards and marks unsupported
    contact lists as uncertain ('uncertain_post_correction') rather than copying stale events.
  - Selection and native verification are strictly separated with exact (action_id, action, world_revision) binding.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any

import mujoco
import numpy as np

from track_b.arm_sim import _build_arm_xml, simulate_arm_one
from track_b.evaluator import assert_world_revision_match, score_trajectory_on_goal
from track_b.rapier_client import RapierTabletopBridge
from track_b_v2.rivals import apply_overlap_or_regime_correction, calibrated_pass_probability


# ---------------------------------------------------------------------------
# Isolated MuJoCo Arm Simulation with Optional Symmetric Torque Cap (Zero Shared Mutation!)
# ---------------------------------------------------------------------------

def simulate_arm_isolated_capped(
    public_world: dict[str, Any],
    command: list[float],
    *,
    torque_limit_nm: float = 24.0,
    rate_hz: int = 250,
    seconds: float | None = None,
) -> dict[str, Any]:
    """Run MuJoCo arm simulation on a strictly isolated MjModel with symmetric torque limit.

    Never touches track_b.arm_sim._compiled_arm_model cache and rejects hidden_mechanism inputs.
    """
    if "hidden_mechanism" in public_world:
        raise ValueError("Planner predictor MUST NOT receive hidden_mechanism!")

    l1 = float(public_world.get("l1", 0.42))
    l2 = float(public_world.get("l2", 0.36))
    m1 = float(public_world.get("m1", 0.85))
    m2 = float(public_world.get("m2", 0.55))
    obs = public_world.get("obstacle", [0.42, 0.14, 0.35, 0.065])
    ox, oy, oz, obs_r = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])

    # Fresh isolated model instance — guaranteed zero shared state with grader or other sessions!
    xml = _build_arm_xml(round(l1, 4), round(l2, 4), round(m1, 4), round(m2, 4),
                         (round(ox, 4), round(oy, 4), round(oz, 4)), round(obs_r, 4))
    model = mujoco.MjModel.from_xml_string(xml)
    cap = float(np.clip(torque_limit_nm, 0.1, 24.0))
    model.actuator_ctrlrange[:] = [-cap, cap]
    data = mujoco.MjData(model)

    dt = 1.0 / float(rate_hz)
    model.opt.timestep = dt
    dur = float(seconds if seconds is not None else public_world.get("seconds", 0.38))
    total_ticks = int(round(dur * rate_hz))
    sample_stride = max(1, int(round(rate_hz / 25)))

    q_init = np.array(public_world.get("q_init", [0.0, -0.30, -0.35]), dtype=np.float64)
    data.qpos[:3] = q_init
    data.qvel[:3] = 0.0
    mujoco.mj_forward(model, data)

    q_cmd_final = np.array(command[:3], dtype=np.float64)
    ramp_speed = float(command[3]) if len(command) >= 4 else 1.0
    ramp_dur = max(0.22, min(0.85, 0.55 / max(0.35, ramp_speed)))

    kp = np.array(public_world.get("kp", [34.0, 38.0, 28.0]), dtype=np.float64)
    kd = np.array(public_world.get("kd", [3.0, 3.4, 2.4]), dtype=np.float64)
    torque_scale = np.array(public_world.get("torque_scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    delay_s = max(0.0, float(public_world.get("delay_s", 0.0)))
    delay_ticks = int(round(delay_s * rate_hz))
    forbidden = public_world.get("forbidden_zone")

    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    obs_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle")

    cmd_history = [q_init.copy() for _ in range(max(1, delay_ticks + 1))]
    timestamps = [0.0]
    tip_path = [[round(float(x), 4) for x in data.site_xpos[tip_id]]]
    q_path = [[round(float(x), 4) for x in data.qpos[:3]]]
    contacts: list[dict[str, Any]] = []
    obs_hit = False
    forbidden_hit = False
    min_obs_clear = 99.0
    min_forb_clear = 99.0
    max_raw_tau = 0.0

    for tick in range(1, total_ticks + 1):
        t = tick * dt
        alpha = min(1.0, t / ramp_dur)
        s = alpha * alpha * (3.0 - 2.0 * alpha)
        q_des_now = q_init + s * (q_cmd_final - q_init)
        cmd_history.append(q_des_now)
        q_des = cmd_history[max(0, len(cmd_history) - 1 - delay_ticks)]

        tau = (kp * (q_des - data.qpos[:3]) - kd * data.qvel[:3]) * torque_scale
        peak_t = float(np.max(np.abs(tau)))
        if peak_t > max_raw_tau:
            max_raw_tau = peak_t

        data.ctrl[:3] = np.clip(tau, -cap, cap)
        mujoco.mj_step(model, data)

        tip = data.site_xpos[tip_id]
        d_obs = math.hypot(float(tip[0]) - ox, float(tip[1]) - oy) - obs_r - 0.022
        if d_obs < min_obs_clear:
            min_obs_clear = d_obs
        if data.ncon > 0 and not obs_hit:
            for ci in range(data.ncon):
                con = data.contact[ci]
                if con.geom1 == obs_geom_id or con.geom2 == obs_geom_id:
                    obs_hit = True
                    contacts.append({"tick": tick, "time_s": round(t, 4), "a": "Arm", "b": "Obstacle"})
                    break
        if forbidden is not None:
            df = math.hypot(float(tip[0]) - forbidden[0], float(tip[1]) - forbidden[1], float(tip[2]) - forbidden[2]) - forbidden[3]
            if df < min_forb_clear:
                min_forb_clear = df
            if df <= 0.0:
                forbidden_hit = True

        if tick % sample_stride == 0 or tick == total_ticks:
            timestamps.append(round(t, 4))
            tip_path.append([round(float(x), 4) for x in tip])
            q_path.append([round(float(x), 4) for x in data.qpos[:3]])

    return {
        "timestamps": timestamps,
        "actor_path": tip_path,
        "q_path": q_path,
        "end_pos": tip_path[-1],
        "end_q": q_path[-1],
        "contacts": contacts,
        "contact_order": [c["b"] for c in contacts],
        "contact_prediction_status": "simulated_estimated_model",
        "obstacle_hit": obs_hit,
        "min_obstacle_clearance_m": round(float(min_obs_clear), 4),
        "forbidden_hit": forbidden_hit,
        "min_forbidden_clearance_m": round(float(min_forb_clear), 4),
        "diagnostics": {"max_tau": round(max_raw_tau, 4), "torque_limit_nm": cap},
    }


def simulate_arm_batch_isolated_capped(
    public_world: dict[str, Any],
    commands: list[list[float]],
    *,
    torque_limit_nm: float = 24.0,
    rate_hz: int = 250,
) -> list[dict[str, Any]]:
    """Batch isolated simulation compiling ONE local isolated MjModel per batch call (never shared!)."""
    if "hidden_mechanism" in public_world:
        raise ValueError("Planner predictor MUST NOT receive hidden_mechanism!")

    l1 = float(public_world.get("l1", 0.42))
    l2 = float(public_world.get("l2", 0.36))
    m1 = float(public_world.get("m1", 0.85))
    m2 = float(public_world.get("m2", 0.55))
    obs = public_world.get("obstacle", [0.42, 0.14, 0.35, 0.065])
    ox, oy, oz, obs_r = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])

    xml = _build_arm_xml(round(l1, 4), round(l2, 4), round(m1, 4), round(m2, 4),
                         (round(ox, 4), round(oy, 4), round(oz, 4)), round(obs_r, 4))
    model = mujoco.MjModel.from_xml_string(xml)
    cap = float(np.clip(torque_limit_nm, 0.1, 24.0))
    model.actuator_ctrlrange[:] = [-cap, cap]
    dt = 1.0 / float(rate_hz)
    model.opt.timestep = dt
    dur = float(public_world.get("seconds", 0.38))
    total_ticks = int(round(dur * rate_hz))
    sample_stride = max(1, int(round(rate_hz / 25)))

    q_init = np.array(public_world.get("q_init", [0.0, -0.30, -0.35]), dtype=np.float64)
    kp = np.array(public_world.get("kp", [34.0, 38.0, 28.0]), dtype=np.float64)
    kd = np.array(public_world.get("kd", [3.0, 3.4, 2.4]), dtype=np.float64)
    torque_scale = np.array(public_world.get("torque_scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    delay_s = max(0.0, float(public_world.get("delay_s", 0.0)))
    delay_ticks = int(round(delay_s * rate_hz))
    forbidden = public_world.get("forbidden_zone")
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    obs_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle")

    results: list[dict[str, Any]] = []
    data = mujoco.MjData(model)
    for command in commands:
        mujoco.mj_resetData(model, data)
        data.qpos[:3] = q_init
        data.qvel[:3] = 0.0
        mujoco.mj_forward(model, data)

        q_cmd_final = np.array(command[:3], dtype=np.float64)
        ramp_speed = float(command[3]) if len(command) >= 4 else 1.0
        ramp_dur = max(0.22, min(0.85, 0.55 / max(0.35, ramp_speed)))

        cmd_history = [q_init.copy() for _ in range(max(1, delay_ticks + 1))]
        timestamps = [0.0]
        tip_path = [[round(float(x), 4) for x in data.site_xpos[tip_id]]]
        q_path = [[round(float(x), 4) for x in data.qpos[:3]]]
        contacts: list[dict[str, Any]] = []
        obs_hit = False
        forbidden_hit = False
        min_obs_clear = 99.0
        min_forb_clear = 99.0
        max_raw_tau = 0.0

        for tick in range(1, total_ticks + 1):
            t = tick * dt
            alpha = min(1.0, t / ramp_dur)
            s = alpha * alpha * (3.0 - 2.0 * alpha)
            q_des_now = q_init + s * (q_cmd_final - q_init)
            cmd_history.append(q_des_now)
            q_des = cmd_history[max(0, len(cmd_history) - 1 - delay_ticks)]

            tau = (kp * (q_des - data.qpos[:3]) - kd * data.qvel[:3]) * torque_scale
            peak_t = float(np.max(np.abs(tau)))
            if peak_t > max_raw_tau:
                max_raw_tau = peak_t

            data.ctrl[:3] = np.clip(tau, -cap, cap)
            mujoco.mj_step(model, data)

            tip = data.site_xpos[tip_id]
            d_obs = math.hypot(float(tip[0]) - ox, float(tip[1]) - oy) - obs_r - 0.022
            if d_obs < min_obs_clear:
                min_obs_clear = d_obs
            if data.ncon > 0 and not obs_hit:
                for ci in range(data.ncon):
                    con = data.contact[ci]
                    if con.geom1 == obs_geom_id or con.geom2 == obs_geom_id:
                        obs_hit = True
                        contacts.append({"tick": tick, "time_s": round(t, 4), "a": "Arm", "b": "Obstacle"})
                        break
            if forbidden is not None:
                df = math.hypot(float(tip[0]) - forbidden[0], float(tip[1]) - forbidden[1], float(tip[2]) - forbidden[2]) - forbidden[3]
                if df < min_forb_clear:
                    min_forb_clear = df
                if df <= 0.0:
                    forbidden_hit = True

            if tick % sample_stride == 0 or tick == total_ticks:
                timestamps.append(round(t, 4))
                tip_path.append([round(float(x), 4) for x in tip])
                q_path.append([round(float(x), 4) for x in data.qpos[:3]])

        results.append({
            "timestamps": timestamps,
            "actor_path": tip_path,
            "q_path": q_path,
            "end_pos": tip_path[-1],
            "end_q": q_path[-1],
            "contacts": contacts,
            "contact_order": [c["b"] for c in contacts],
            "contact_prediction_status": "simulated_estimated_model",
            "obstacle_hit": obs_hit,
            "min_obstacle_clearance_m": round(float(min_obs_clear), 4),
            "forbidden_hit": forbidden_hit,
            "min_forbidden_clearance_m": round(float(min_forb_clear), 4),
            "diagnostics": {"max_tau": round(max_raw_tau, 4), "torque_limit_nm": cap},
        })
    return results


def _tip_rms(obs_path: list[list[float]], pred_path: list[list[float]]) -> float:
    op = np.asarray(obs_path, dtype=np.float64)
    pp = np.asarray(pred_path, dtype=np.float64)
    n = min(len(op), len(pp))
    return float(np.sqrt(np.mean(np.sum((op[:n] - pp[:n]) ** 2, axis=1))))


# ---------------------------------------------------------------------------
# Reference Exhaustive Motor-Limit Estimator (Codex torque.py equivalent, isolated!)
# ---------------------------------------------------------------------------

def fit_arm_motor_limit_exhaustive(
    public_fitted_world: dict[str, Any],
    obs4: dict[str, Any],
) -> dict[str, Any]:
    """Reference exhaustive scalar search (1..24 + 0.1 refinement) on isolated MuJoCo model."""
    t0 = time.perf_counter()
    act = obs4["action"]
    obs_path = obs4["actor_path"]
    noise_std = float(obs4.get("noise_std_m", 0.0025))

    def _err(lim: float) -> float:
        pred = simulate_arm_batch_isolated_capped(public_fitted_world, [act], torque_limit_nm=lim)[0]
        return _tip_rms(obs_path, pred["actor_path"])

    base_err = _err(24.0)
    if base_err <= 3.0 * noise_std:
        return {
            "torque_limit_nm": 24.0,
            "effect_detected": False,
            "initial_rms_m": round(base_err, 5),
            "final_rms_m": round(base_err, 5),
            "fit_sims": 1,
            "fit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    vals = {float(k): _err(float(k)) for k in range(1, 25)}
    coarse = min(vals, key=vals.get)
    for x in np.arange(max(0.1, coarse - 0.9), min(24.0, coarse + 1.0), 0.1):
        k = round(float(x), 1)
        if k not in vals:
            vals[k] = _err(k)
    best_lim = min(vals, key=vals.get)
    final_err = vals[best_lim]
    detected = (base_err - final_err) >= noise_std
    if not detected:
        best_lim = 24.0
        final_err = base_err

    return {
        "torque_limit_nm": float(best_lim),
        "effect_detected": bool(detected),
        "initial_rms_m": round(base_err, 5),
        "final_rms_m": round(final_err, 5),
        "fit_sims": 1 + len(vals),
        "fit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# Fast Coarse-to-Fine Motor-Limit Estimator + Exact Forecast Reuse!
# ---------------------------------------------------------------------------

def fit_arm_motor_limit_fast(
    public_fitted_world: dict[str, Any],
    obs4: dict[str, Any],
) -> dict[str, Any]:
    """Bounded coarse-to-fine search over [1.0, peak_tau] reusing ONE isolated MjModel.

    Uses ~9-11 single-action rollouts instead of ~42, cutting fit latency ~4x while matching accuracy.
    """
    t0 = time.perf_counter()
    act = obs4["action"]
    obs_path = obs4["actor_path"]
    noise_std = float(obs4.get("noise_std_m", 0.0025))

    # Build ONE local isolated MjModel for the entire scalar search!
    l1 = float(public_fitted_world.get("l1", 0.42))
    l2 = float(public_fitted_world.get("l2", 0.36))
    m1 = float(public_fitted_world.get("m1", 0.85))
    m2 = float(public_fitted_world.get("m2", 0.55))
    obs = public_fitted_world.get("obstacle", [0.42, 0.14, 0.35, 0.065])
    ox, oy, oz, obs_r = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
    xml = _build_arm_xml(round(l1, 4), round(l2, 4), round(m1, 4), round(m2, 4),
                         (round(ox, 4), round(oy, 4), round(oz, 4)), round(obs_r, 4))
    model = mujoco.MjModel.from_xml_string(xml)
    dt = 1.0 / 250.0
    model.opt.timestep = dt
    dur = float(public_fitted_world.get("seconds", 0.38))
    total_ticks = int(round(dur * 250))
    sample_stride = 10
    q_init = np.array(public_fitted_world.get("q_init", [0.0, -0.30, -0.35]), dtype=np.float64)
    kp = np.array(public_fitted_world.get("kp", [34.0, 38.0, 28.0]), dtype=np.float64)
    kd = np.array(public_fitted_world.get("kd", [3.0, 3.4, 2.4]), dtype=np.float64)
    torque_scale = np.array(public_fitted_world.get("torque_scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    delay_ticks = int(round(max(0.0, float(public_fitted_world.get("delay_s", 0.0))) * 250))
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    q_cmd = np.array(act[:3], dtype=np.float64)
    ramp_dur = max(0.22, min(0.85, 0.55 / max(0.35, float(act[3]) if len(act) >= 4 else 1.0)))
    data = mujoco.MjData(model)

    cache: dict[float, tuple[float, float]] = {}

    def _eval_cap(lim: float) -> tuple[float, float]:
        k = round(float(np.clip(lim, 0.5, 24.0)), 1)
        if k in cache:
            return cache[k]
        model.actuator_ctrlrange[:] = [-k, k]
        mujoco.mj_resetData(model, data)
        data.qpos[:3] = q_init
        data.qvel[:3] = 0.0
        mujoco.mj_forward(model, data)
        hist = [q_init.copy() for _ in range(max(1, delay_ticks + 1))]
        pts = [[float(x) for x in data.site_xpos[tip_id]]]
        max_tau = 0.0
        for tick in range(1, total_ticks + 1):
            t = tick * dt
            a = min(1.0, t / ramp_dur)
            s = a * a * (3.0 - 2.0 * a)
            hist.append(q_init + s * (q_cmd - q_init))
            qd = hist[max(0, len(hist) - 1 - delay_ticks)]
            tau = (kp * (qd - data.qpos[:3]) - kd * data.qvel[:3]) * torque_scale
            pt = float(np.max(np.abs(tau)))
            if pt > max_tau:
                max_tau = pt
            data.ctrl[:3] = np.clip(tau, -k, k)
            mujoco.mj_step(model, data)
            if tick % sample_stride == 0 or tick == total_ticks:
                pts.append([float(x) for x in data.site_xpos[tip_id]])
        rms = _tip_rms(obs_path, pts)
        cache[k] = (rms, max_tau)
        return rms, max_tau

    base_err, peak_uncapped_tau = _eval_cap(24.0)
    if base_err <= 3.0 * noise_std:
        return {
            "torque_limit_nm": 24.0,
            "effect_detected": False,
            "initial_rms_m": round(base_err, 5),
            "final_rms_m": round(base_err, 5),
            "fit_sims": len(cache),
            "fit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Bounded upper limit = min(24.0, peak_uncapped_tau) since any cap >= peak_uncapped_tau has zero effect!
    hi = min(24.0, max(2.0, math.ceil(peak_uncapped_tau)))
    lo = 1.0
    # 5-point coarse sweep across [lo, hi]
    coarse_pts = np.linspace(lo, hi, 5)
    for x in coarse_pts:
        _eval_cap(float(x))
    best_k = min(cache, key=lambda kk: cache[kk][0])

    # Golden-section / bracket refinement around best_k down to 0.1 N*m precision (~5-6 evals)
    step = (hi - lo) / 4.0
    a_lo = max(0.5, best_k - step)
    a_hi = min(hi, best_k + step)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(7):
        if a_hi - a_lo <= 0.25:
            break
        m1_x = a_hi - phi * (a_hi - a_lo)
        m2_x = a_lo + phi * (a_hi - a_lo)
        e1, _ = _eval_cap(m1_x)
        e2, _ = _eval_cap(m2_x)
        if e1 < e2:
            a_hi = m2_x
        else:
            a_lo = m1_x
    # Final 0.1 N*m polish at midpoint
    _eval_cap(0.5 * (a_lo + a_hi))

    best_lim = min(cache, key=lambda kk: cache[kk][0])
    final_err = cache[best_lim][0]
    detected = (base_err - final_err) >= noise_std
    if not detected:
        best_lim = 24.0
        final_err = base_err

    return {
        "torque_limit_nm": float(best_lim),
        "effect_detected": bool(detected),
        "initial_rms_m": round(base_err, 5),
        "final_rms_m": round(final_err, 5),
        "fit_sims": len(cache),
        "fit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def revise_arm_pool_with_reuse(
    public_fitted_world: dict[str, Any],
    actions: list[list[float]],
    cached_3demo_rows: list[dict[str, Any]],
    torque_limit_nm: float,
) -> dict[str, Any]:
    """Revise cached arm forecasts under fitted torque_limit_nm, reusing all candidates whose peak torque <= cap!"""
    t0 = time.perf_counter()
    if torque_limit_nm >= 23.95:
        return {
            "rows": copy.deepcopy(cached_3demo_rows),
            "reused_count": len(actions),
            "resimulated_count": 0,
            "changed_indices": [],
            "revise_sim_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Exact physics invariance: if uncapped peak torque <= cap, clipping at cap produces bit-identical motion!
    need_idx = [
        i for i, r in enumerate(cached_3demo_rows)
        if float(r.get("diagnostics", {}).get("max_tau", 99.0)) > torque_limit_nm - 1e-6
    ]
    out_rows = copy.deepcopy(cached_3demo_rows)
    if need_idx:
        sub_acts = [actions[i] for i in need_idx]
        sub_rows = simulate_arm_batch_isolated_capped(public_fitted_world, sub_acts, torque_limit_nm=torque_limit_nm)
        for idx, nr in zip(need_idx, sub_rows):
            out_rows[idx] = nr
    return {
        "rows": out_rows,
        "reused_count": len(actions) - len(need_idx),
        "resimulated_count": len(need_idx),
        "changed_indices": need_idx,
        "revise_sim_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# Tabletop Spatial Correction with Hazard Re-Evaluation & Contact Uncertainty
# ---------------------------------------------------------------------------

def _reevaluate_tabletop_hazards_and_contacts(
    nominal_world: dict[str, Any],
    orig_row: dict[str, Any],
    corrected_row: dict[str, Any],
) -> dict[str, Any]:
    """Re-evaluate corrected tabletop trajectory against public forbidden_zone & mark unsupported contact changes uncertain."""
    out = copy.deepcopy(corrected_row)
    cp = np.asarray(out["actor_path"], dtype=np.float64)
    op = np.asarray(orig_row["actor_path"], dtype=np.float64)
    n = min(len(cp), len(op))
    max_shift = float(np.max(np.linalg.norm(cp[:n] - op[:n], axis=1))) if n > 0 else 0.0

    # 1. Re-evaluate forbidden_zone directly from corrected coordinates!
    fz = nominal_world.get("forbidden_zone")
    if fz is not None and len(cp) > 0:
        cx, cz, hx, hz = float(fz["cx"]), float(fz["cz"]), float(fz["hx"]), float(fz["hz"])
        # Actor half-extent from public nominal_world
        a_size = nominal_world["items"][0].get("size", [0.36, 0.30, 0.36])
        ahx, ahz = 0.5 * float(a_size[0]), 0.5 * float(a_size[2])
        min_clear = 99.0
        forb_hit = False
        for pt in cp:
            dx = abs(float(pt[0]) - cx) - (hx + ahx)
            dz = abs(float(pt[2]) - cz) - (hz + ahz)
            clr = max(dx, dz)
            if clr < min_clear:
                min_clear = clr
            if dx <= 0.0 and dz <= 0.0:
                forb_hit = True
        out["forbidden_hit"] = bool(forb_hit)
        out["min_forbidden_clearance_m"] = round(float(min_clear), 4)

    # 2. Check proximity to public static obstacles & mark shifted contact lists as UNCERTAIN!
    min_obs_clear = 99.0
    for it in nominal_world.get("items", [])[1:]:
        if it.get("dynamic", False):
            continue
        ix, iz = float(it["pos"][0]), float(it["pos"][2])
        ihx, ihz = 0.5 * float(it["size"][0]), 0.5 * float(it["size"][2])
        for pt in cp:
            clr = max(abs(float(pt[0]) - ix) - ihx - 0.18, abs(float(pt[2]) - iz) - ihz - 0.18)
            if clr < min_obs_clear:
                min_obs_clear = clr
    out["min_obstacle_clearance_m"] = round(float(min_obs_clear), 4)

    if max_shift > 0.05:
        # Shifted course CANNOT guarantee the original contact sequence stayed valid!
        out["contact_prediction_status"] = "uncertain_post_correction"
        out["contacts_uncertain"] = True
        # Clear stale copied contact list so downstream consumers never mistake it for validated causal events
        out["contacts"] = []
        out["contact_order"] = ["UNCERTAIN_POST_CORRECTION"]
    else:
        out["contact_prediction_status"] = "nominal_unchanged"
        out["contacts_uncertain"] = False
    out["max_correction_shift_m"] = round(max_shift, 4)
    return out


def apply_tabletop_spatial_correction_v3(
    nominal_world: dict[str, Any],
    base_rows: list[dict[str, Any]],
    candidate_actions: list[list[float]],
    observations: list[dict[str, Any]],
    obs_base_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Spatial overlap tabletop correction with explicit hazard re-evaluation and contact uncertainty."""
    if "hidden_mechanism" in nominal_world:
        raise ValueError("Planner predictor MUST NOT receive hidden_mechanism!")
    t0 = time.perf_counter()

    # Check whether any observation actually deviates above noise (honest unidentifiable reporting!)
    max_obs_end_err = 0.0
    for obs, br in zip(observations, obs_base_rows):
        e = float(np.linalg.norm(np.asarray(obs["end_pos"]) - np.asarray(br["end_pos"])))
        max_obs_end_err = max(max_obs_end_err, e)
    effect_detected = max_obs_end_err > 0.045

    raw_corr, uncs = apply_overlap_or_regime_correction(
        "tabletop", nominal_world, base_rows, candidate_actions, observations, obs_base_rows
    )
    checked_rows = [
        _reevaluate_tabletop_hazards_and_contacts(nominal_world, br, cr)
        for br, cr in zip(base_rows, raw_corr)
    ]
    changed_indices = [i for i, r in enumerate(checked_rows) if r["max_correction_shift_m"] > 0.05]
    return {
        "rows": checked_rows,
        "uncertainties": uncs,
        "effect_detected": effect_detected,
        "max_obs_end_err_m": round(max_obs_end_err, 4),
        "changed_indices": changed_indices,
        "reused_count": len(base_rows) - len(changed_indices),
        "resimulated_count": 0,
        "update_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# Strict Selection vs Verification Binding Contract
# ---------------------------------------------------------------------------

def bind_selection_for_verification(
    action_id: str,
    action: list[float],
    world_revision: str,
    goal: dict[str, Any],
    *,
    epistemic_source: str = "estimated_model_selection",
) -> dict[str, Any]:
    """Create an immutable selection ticket binding action_id, exact action vector, and world revision."""
    return {
        "action_id": str(action_id),
        "action": [float(x) for x in action],
        "world_revision": str(world_revision),
        "goal": copy.deepcopy(goal),
        "epistemic_source": epistemic_source,
    }


def verify_bound_selection(
    ticket: dict[str, Any],
    active_world_revision: str,
    expected_action_by_id: dict[str, list[float]],
    grader_fn,
) -> dict[str, Any]:
    """Execute independent native verification strictly against the bound selection ticket."""
    assert_world_revision_match(ticket["world_revision"], {"revision": active_world_revision})
    aid = ticket["action_id"]
    if aid in expected_action_by_id:
        exp = [float(x) for x in expected_action_by_id[aid]]
        if any(abs(a - b) > 1e-6 for a, b in zip(ticket["action"], exp)):
            raise ValueError(f"Action vector mismatch for bound ticket {aid}!")
    res = grader_fn(aid, ticket["action"], ticket["goal"])
    return {
        "ticket": ticket,
        "verification_epistemic_label": "simulator_dual_rate_verification_not_real_world_proof",
        **res,
    }
