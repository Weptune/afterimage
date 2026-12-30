"""Native MuJoCo 3.17.0 3-DOF articulated robot arm simulator for Track B.

Supports:
  - Variable link lengths, inertias, obstacles, and forbidden workspace zones
  - Nominal & extended-baseline servo parameters: kp, kd, delay_steps, torque_scale[3]
  - Hidden unfamiliar drive mechanisms strictly inside privileged evaluator configs:
      * ordinary                  (nominal control)
      * actuation_delay           (40-100 ms command lag — extended baseline CAN model)
      * torque_loss               (per-joint torque loss — extended baseline CAN model)
      * joint_stiction_deadzone   (nonlinear dry stiction + deadzone — unmodeled by linear servo!)
      * motor_cross_coupling      (cross-joint torque leak + hidden joint spring — unmodeled!)
      * slipping_belt_threshold   (discontinuous torque slip above tau_slip — unmodeled!)
      * ambiguous_unobservable_drive (high-torque slip activated only outside demo torque envelope!)
  - Multi-rate verification (250 Hz nominal and 500 Hz independent rate check)
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import mujoco
import numpy as np


def _build_arm_xml(l1: float, l2: float, m1: float, m2: float, obs_pos: tuple[float, float, float], obs_r: float) -> str:
    ox, oy, oz = obs_pos
    return f"""<mujoco model="track_b_arm">
  <compiler angle="radian"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="RK4"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="3 3 0.1" contype="2" conaffinity="2"/>
    <geom name="obstacle" type="cylinder" pos="{ox:.4f} {oy:.4f} {oz:.4f}" size="{obs_r:.4f} 0.35" rgba="0.8 0.2 0.2 1" contype="2" conaffinity="2"/>
    <body name="base" pos="0 0 0.58">
      <geom name="pedestal" type="cylinder" pos="0 0 -0.29" size="0.05 0.29" contype="0" conaffinity="0"/>
      <joint name="j0" type="hinge" axis="0 0 1" damping="0.18" range="-2.6 2.6"/>
      <geom name="turret" type="sphere" size="0.045" contype="0" conaffinity="0"/>
      <body name="link1" pos="0 0 0.04">
        <joint name="j1" type="hinge" axis="0 1 0" damping="0.22" range="-1.4 1.6"/>
        <geom name="arm1" type="capsule" fromto="0.04 0 0 {l1:.4f} 0 0" size="0.025" mass="{m1:.4f}" contype="1" conaffinity="2"/>
        <body name="link2" pos="{l1:.4f} 0 0">
          <joint name="j2" type="hinge" axis="0 1 0" damping="0.16" range="-2.1 2.1"/>
          <geom name="arm2" type="capsule" fromto="0.03 0 0 {l2:.4f} 0 0" size="0.022" mass="{m2:.4f}" contype="1" conaffinity="2"/>
          <site name="tip" pos="{l2:.4f} 0 0" size="0.022"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m0" joint="j0" gear="1" ctrlrange="-25 25"/>
    <motor name="m1" joint="j1" gear="1" ctrlrange="-25 25"/>
    <motor name="m2" joint="j2" gear="1" ctrlrange="-25 25"/>
  </actuator>
</mujoco>"""


@lru_cache(maxsize=64)
def _compiled_arm_model(
    l1: float, l2: float, m1: float, m2: float, ox: float, oy: float, oz: float, obs_r: float
) -> mujoco.MjModel:
    xml = _build_arm_xml(l1, l2, m1, m2, (ox, oy, oz), obs_r)
    return mujoco.MjModel.from_xml_string(xml)


def simulate_arm_one(
    world_spec: dict[str, Any],
    command: list[float],
    *,
    rate_hz: int = 250,
    seconds: float | None = None,
) -> dict[str, Any]:
    """Simulate one 3-DOF arm command [q0_target, q1_target, q2_target, speed_scale].

    `command` specifies target joint angles (rad) and ramp speed scale (0.4..1.8).
    """
    l1 = float(world_spec.get("l1", 0.42))
    l2 = float(world_spec.get("l2", 0.36))
    m1 = float(world_spec.get("m1", 0.85))
    m2 = float(world_spec.get("m2", 0.55))
    obs = world_spec.get("obstacle", [0.42, 0.14, 0.35, 0.065])
    ox, oy, oz, obs_r = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])

    model = _compiled_arm_model(
        round(l1, 4), round(l2, 4), round(m1, 4), round(m2, 4),
        round(ox, 4), round(oy, 4), round(oz, 4), round(obs_r, 4),
    )
    data = mujoco.MjData(model)
    dt = 1.0 / float(rate_hz)
    model.opt.timestep = dt

    dur = float(seconds if seconds is not None else world_spec.get("seconds", 0.75))
    total_ticks = int(round(dur * rate_hz))
    sample_stride = max(1, int(round(rate_hz / 25)))  # 25 Hz trajectory output

    q_init = np.array(world_spec.get("q_init", [0.0, 0.15, -0.35]), dtype=np.float64)
    data.qpos[:3] = q_init
    data.qvel[:3] = 0.0
    mujoco.mj_forward(model, data)

    q_cmd_final = np.array(command[:3], dtype=np.float64)
    ramp_speed = float(command[3]) if len(command) >= 4 else 1.0
    ramp_dur = max(0.22, min(0.85, 0.55 / max(0.35, ramp_speed)))

    # Extended baseline servo parameters (can be fitted by strong analytical baseline!)
    kp = np.array(world_spec.get("kp", [16.0, 18.0, 12.0]), dtype=np.float64)
    kd = np.array(world_spec.get("kd", [2.4, 2.8, 1.8]), dtype=np.float64)
    torque_scale = np.array(world_spec.get("torque_scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    delay_s = max(0.0, float(world_spec.get("delay_s", 0.0)))
    delay_ticks = int(round(delay_s * rate_hz))

    hidden = world_spec.get("hidden_mechanism")
    forbidden = world_spec.get("forbidden_zone")  # [cx, cy, cz, r]

    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    obs_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle")

    cmd_history: list[np.ndarray] = [q_init.copy() for _ in range(max(1, delay_ticks + 1))]
    timestamps: list[float] = [0.0]
    tip_path: list[list[float]] = [[round(float(x), 4) for x in data.site_xpos[tip_id]]]
    q_path: list[list[float]] = [[round(float(x), 4) for x in data.qpos[:3]]]
    contacts: list[dict[str, Any]] = []
    obs_hit = False
    forbidden_hit = False
    min_obs_clear = 99.0
    min_forb_clear = 99.0
    slip_ticks = 0
    max_raw_tau = 0.0

    for tick in range(1, total_ticks + 1):
        t = tick * dt
        alpha = min(1.0, t / ramp_dur)
        # Smooth cubic ramp from q_init to q_cmd_final
        s = alpha * alpha * (3.0 - 2.0 * alpha)
        q_des_now = q_init + s * (q_cmd_final - q_init)
        cmd_history.append(q_des_now)

        # Effective delay = fitted delay + optional hidden delay
        eff_delay = delay_ticks
        if hidden and hidden.get("kind") == "actuation_delay":
            eff_delay += int(round(float(hidden.get("extra_delay_s", 0.07)) * rate_hz))
        q_des = cmd_history[max(0, len(cmd_history) - 1 - eff_delay)]

        q = data.qpos[:3].copy()
        qd = data.qvel[:3].copy()
        tau = kp * (q_des - q) - kd * qd
        tau = tau * torque_scale

        # Apply hidden unfamiliar drive effects (ONLY present inside privileged evaluator!)
        if hidden:
            hkind = hidden.get("kind")
            if hkind == "torque_loss":
                loss_vec = np.array(hidden.get("loss_scale", [0.65, 0.72, 0.62]), dtype=np.float64)
                tau = tau * loss_vec
            elif hkind == "joint_stiction_deadzone":
                thresh = np.array(hidden.get("deadzone_tau", [2.6, 3.0, 2.0]), dtype=np.float64)
                tau = np.where(np.abs(tau) < thresh, 0.0, tau - np.sign(tau) * thresh * 0.65)
            elif hkind == "motor_cross_coupling":
                c01 = float(hidden.get("couple_0_to_1", 0.38))
                c12 = float(hidden.get("couple_1_to_2", -0.45))
                k_spring = float(hidden.get("spring_k", 3.5))
                t0, t1, t2 = tau[0], tau[1], tau[2]
                tau = np.array([
                    t0 - k_spring * (q[0] - q_init[0]),
                    t1 + c01 * t0 - k_spring * 0.8 * (q[1] - q_init[1]),
                    t2 + c12 * t1 - k_spring * 0.6 * (q[2] - q_init[2]),
                ], dtype=np.float64)
            elif hkind in ("slipping_belt_threshold", "ambiguous_unobservable_drive"):
                tau_slip = float(hidden.get("tau_slip", 6.5))
                slip_keep = float(hidden.get("slip_keep", 0.32))
                for j in range(3):
                    if abs(tau[j]) > tau_slip:
                        slip_ticks += 1
                        tau[j] = math.copysign(tau_slip + (abs(tau[j]) - tau_slip) * slip_keep, tau[j])

        peak_t = float(np.max(np.abs(tau)))
        if peak_t > max_raw_tau:
            max_raw_tau = peak_t

        data.ctrl[:3] = np.clip(tau, -24.0, 24.0)
        mujoco.mj_step(model, data)

        tip = data.site_xpos[tip_id]
        # Track obstacle contact & clearance
        d_obs = math.hypot(float(tip[0]) - ox, float(tip[1]) - oy) - obs_r - 0.022
        if d_obs < min_obs_clear:
            min_obs_clear = d_obs
        if data.ncon > 0 and not obs_hit:
            for ci in range(data.ncon):
                con = data.contact[ci]
                if con.geom1 == obs_geom_id or con.geom2 == obs_geom_id:
                    obs_hit = True
                    contacts.append({
                        "tick": tick,
                        "time_s": round(t, 4),
                        "a": "Arm",
                        "b": "Obstacle",
                        "speed": round(float(np.linalg.norm(data.qvel[:3])), 3),
                    })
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

    end_tip = [round(float(x), 4) for x in data.site_xpos[tip_id]]
    end_q = [round(float(x), 4) for x in data.qpos[:3]]
    return {
        "timestamps": timestamps,
        "actor_path": tip_path,
        "q_path": q_path,
        "end_pos": end_tip,
        "end_q": end_q,
        "end_speed": round(float(np.linalg.norm(data.qvel[:3])), 4),
        "contacts": contacts,
        "contact_order": [c["b"] for c in contacts],
        "obstacle_hit": obs_hit,
        "min_obstacle_clearance_m": round(float(min_obs_clear), 4),
        "forbidden_hit": forbidden_hit,
        "min_forbidden_clearance_m": round(float(min_forb_clear), 4),
        "diagnostics": {"slip_ticks": slip_ticks, "max_tau": round(max_raw_tau, 3)},
    }


def simulate_arm_batch(
    world_spec: dict[str, Any],
    commands: list[list[float]],
    *,
    rate_hz: int = 250,
    seconds: float | None = None,
) -> list[dict[str, Any]]:
    return [simulate_arm_one(world_spec, cmd, rate_hz=rate_hz, seconds=seconds) for cmd in commands]
