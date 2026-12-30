"""Track B v3 Grader-Only Isolated Arm Simulator supporting diverse threshold-gated hidden mechanisms.

Strictly for PrivilegedGraderV3 (NEVER exposed to planners!).
Supports 4 distinct threshold-gated hidden arm mechanisms that stay 100% silent (0.0 mm diff)
during gentle initial demonstrations and activate cleanly on stronger interventions:
  1. common_motor_limit (symmetric torque slip above tau_slip)
  2. per_joint_asymmetric_limits (independent per-joint torque caps [t0, t1, t2])
  3. high_torque_cross_coupling_compliance (held-out: load-dependent cross-coupling + compliance above threshold)
  4. load_dependent_latency_drag (held-out: torque-triggered command delay + viscous drag above threshold)
"""
from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from track_b.arm_sim import _build_arm_xml


def simulate_arm_v3_truth(
    world_spec: dict[str, Any],
    command: list[float],
    *,
    rate_hz: int = 250,
    seconds: float | None = None,
) -> dict[str, Any]:
    """Isolated native MuJoCo rollout for Track B v3 hidden truth (never shares MjModel with planners)."""
    l1 = float(world_spec.get("l1", 0.42))
    l2 = float(world_spec.get("l2", 0.36))
    m1 = float(world_spec.get("m1", 0.85))
    m2 = float(world_spec.get("m2", 0.55))
    obs = world_spec.get("obstacle", [0.42, 0.14, 0.35, 0.065])
    ox, oy, oz, obs_r = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])

    xml = _build_arm_xml(round(l1, 4), round(l2, 4), round(m1, 4), round(m2, 4),
                         (round(ox, 4), round(oy, 4), round(oz, 4)), round(obs_r, 4))
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    dt = 1.0 / float(rate_hz)
    model.opt.timestep = dt

    dur = float(seconds if seconds is not None else world_spec.get("seconds", 0.38))
    total_ticks = int(round(dur * rate_hz))
    sample_stride = max(1, int(round(rate_hz / 25)))

    q_init = np.array(world_spec.get("q_init", [0.0, -0.30, -0.35]), dtype=np.float64)
    data.qpos[:3] = q_init
    data.qvel[:3] = 0.0
    mujoco.mj_forward(model, data)

    q_cmd_final = np.array(command[:3], dtype=np.float64)
    ramp_speed = float(command[3]) if len(command) >= 4 else 1.0
    ramp_dur = max(0.22, min(0.85, 0.55 / max(0.35, ramp_speed)))

    kp = np.array(world_spec.get("kp", [34.0, 38.0, 28.0]), dtype=np.float64)
    kd = np.array(world_spec.get("kd", [3.0, 3.4, 2.4]), dtype=np.float64)
    torque_scale = np.array(world_spec.get("torque_scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    delay_ticks = int(round(max(0.0, float(world_spec.get("delay_s", 0.0))) * rate_hz))
    hidden = world_spec.get("hidden_mechanism")
    forbidden = world_spec.get("forbidden_zone")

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
    latched_high_load = False

    for tick in range(1, total_ticks + 1):
        t = tick * dt
        alpha = min(1.0, t / ramp_dur)
        s = alpha * alpha * (3.0 - 2.0 * alpha)
        q_des_now = q_init + s * (q_cmd_final - q_init)
        cmd_history.append(q_des_now)

        # Compute base nominal servo demand first to check load threshold!
        q_des_base = cmd_history[max(0, len(cmd_history) - 1 - delay_ticks)]
        q = data.qpos[:3].copy()
        qd = data.qvel[:3].copy()
        tau = (kp * (q_des_base - q) - kd * qd) * torque_scale

        if hidden:
            hkind = hidden.get("kind")
            if hkind == "common_motor_limit":
                ts = float(hidden["tau_slip"])
                sk = float(hidden["slip_keep"])
                for j in range(3):
                    if abs(tau[j]) > ts:
                        tau[j] = math.copysign(ts + (abs(tau[j]) - ts) * sk, tau[j])
            elif hkind == "per_joint_asymmetric_limits":
                caps = hidden["joint_tau_caps"]
                sk = float(hidden.get("slip_keep", 0.05))
                for j in range(3):
                    c = float(caps[j])
                    if abs(tau[j]) > c:
                        tau[j] = math.copysign(c + (abs(tau[j]) - c) * sk, tau[j])
            elif hkind == "high_torque_cross_coupling_compliance":
                thresh = float(hidden["tau_thresh"])
                if float(np.max(np.abs(tau))) > thresh:
                    latched_high_load = True
                if latched_high_load:
                    # Coupled nonlinear cross-axis torque bleed + elastic compliance twist!
                    c01 = float(hidden["couple_0_to_1"])
                    c10 = float(hidden["couple_1_to_0"])
                    c12 = float(hidden["couple_1_to_2"])
                    comp_k = float(hidden["compliance_k"])
                    t0, t1, t2 = tau[0], tau[1], tau[2]
                    tau = np.array([
                        t0 + c10 * t1 - comp_k * (q[0] - q_init[0]),
                        t1 + c01 * t0 - comp_k * 0.7 * (q[1] - q_init[1]),
                        t2 + c12 * t1 - comp_k * 0.6 * (q[2] - q_init[2]),
                    ], dtype=np.float64)
            elif hkind == "load_dependent_latency_drag":
                thresh = float(hidden["tau_thresh"])
                if float(np.max(np.abs(tau))) > thresh:
                    latched_high_load = True
                if latched_high_load:
                    extra_d = int(round(float(hidden["extra_delay_s"]) * rate_hz))
                    q_del = cmd_history[max(0, len(cmd_history) - 1 - delay_ticks - extra_d)]
                    drag_d = float(hidden["extra_viscous_d"])
                    tau = (kp * (q_del - q) - (kd + drag_d) * qd) * torque_scale

        data.ctrl[:3] = np.clip(tau, -24.0, 24.0)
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
        "obstacle_hit": obs_hit,
        "min_obstacle_clearance_m": round(float(min_obs_clear), 4),
        "forbidden_hit": forbidden_hit,
        "min_forbidden_clearance_m": round(float(min_forb_clear), 4),
    }
