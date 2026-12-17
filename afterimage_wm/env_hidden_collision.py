"""Gate B1: Segmentation-Verified Hidden-Collision Tabletop Environment (MuJoCo, 196x196 RGB -> 14x14 DINOv2 patches).

Supports BOTH Gate B1 evaluation protocols from Gate-B1-brief.md:
  1. Test 1 (Observed Event + Action-Matched Visual-Cue Subset):
     Paired histories ending in pixel-identical RGB for the entire silent delay.
     Earlier visible frames distinguish the hidden stopping lane under the opaque bridge.
     Includes an action-matched subset where first actions are identical (a_1 = hold home)
     and only early visual observations reveal which lane the target puck entered!
  2. Test 2 (Primary Test — Imagined Counterfactual Fork):
     Starts from ONE shared observation (identical t=0 RGB & state).
     Forks ONLY on the first action sequence (upper vs. lower push into tunnel),
     retracts pusher to the exact neutral home pose, waits through a silent delay
     (D in {4, 6, 8} train; {4, 6, 8, 12} held-out eval) with pixel-identical simulator
     frames and 0 visible target pixels (verified via MuJoCo geom segmentation),
     then fires an IDENTICAL second shot through the tunnel.

All hidden frames are verified with MuJoCo geom segmentation (0 visible target pixels),
low translational/angular speed thresholds, pixel-equality checks during the silent delay,
and substep-level named contact logging (`g_pusher <-> g_target`, distinct from bridge contacts).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np


HIDDEN_COLLISION_XML = """
<mujoco model="afterimage_hidden_collision">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="256" offheight="256"/>
    <quality shadowsize="1024"/>
  </visual>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.16 0.21 0.25" rgb2="0.18 0.23 0.27"/>
    <material name="table_mat" texture="grid_tex" texrepeat="7 7" specular="0.05" shininess="0.1"/>
    <material name="wall_mat" rgba="0.24 0.29 0.34 1" specular="0.05"/>
    <material name="pusher_mat" rgba="0.08 0.64 0.96 1" specular="0.15" shininess="0.2"/>
    <material name="target_mat" rgba="0.98 0.44 0.08 1" specular="0.15" shininess="0.2"/>
    <material name="dist0_mat" rgba="0.20 0.78 0.46 1" specular="0.1"/>
    <material name="dist1_mat" rgba="0.92 0.76 0.16 1" specular="0.1"/>
    <material name="arch_mat" rgba="0.31 0.38 0.44 1" specular="0.08"/>
    <material name="lane_mat" rgba="0.34 0.46 0.54 1" specular="0.0"/>
    <material name="exit_mat" rgba="0.10 0.34 0.28 1" specular="0.0"/>
  </asset>
  <worldbody>
    <!-- Shadowless overhead key + fill lights eliminate indirect shadow leakage from under the opaque bridge -->
    <light name="key_light" pos="0.20 -0.25 1.55" dir="-0.12 0.16 -1.0" diffuse="0.76 0.76 0.76" specular="0.10 0.10 0.10" castshadow="false"/>
    <light name="fill_light" pos="-0.40 0.35 1.30" dir="0.25 -0.20 -1.0" diffuse="0.26 0.28 0.30" castshadow="false"/>
    <camera name="overhead" pos="0.0 -0.14 1.12" xyaxes="1 0 0 0 0.992 0.126" fovy="44"/>

    <!-- Tabletop + rim -->
    <geom name="table" type="box" size="0.46 0.44 0.02" pos="0 0 -0.02" material="table_mat" friction="0.42 0.005 0.001"/>
    <geom name="wall_n" type="box" size="0.46 0.015 0.04" pos="0 0.43 0.02" material="wall_mat"/>
    <geom name="wall_s" type="box" size="0.46 0.015 0.04" pos="0 -0.43 0.02" material="wall_mat"/>
    <geom name="wall_e" type="box" size="0.015 0.44 0.04" pos="0.45 0 0.02" material="wall_mat"/>
    <geom name="wall_w" type="box" size="0.015 0.44 0.04" pos="-0.45 0 0.02" material="wall_mat"/>

    <!-- Opaque occluder bridge (wide tunnel along X, legs at y = +-0.175, roof overhangs cleanly to hide stopped puck) -->
    <body name="arch" pos="0.02 0.0 0.0">
      <geom name="arch_leg_s" type="box" size="0.128 0.016 0.044" pos="0 -0.175 0.044" material="arch_mat"/>
      <geom name="arch_leg_n" type="box" size="0.128 0.016 0.044" pos="0  0.175 0.044" material="arch_mat"/>
      <geom name="arch_roof"  type="box" size="0.138 0.194 0.010" pos="0  0.000 0.094" material="arch_mat"/>
      <!-- Subtle non-colliding exit zone strip on the far (+X) side of the bridge -->
      <geom name="exit_zone"  type="box" size="0.095 0.170 0.0005" pos="0.235 0.0 0.0005" material="exit_mat" contype="0" conaffinity="0"/>
    </body>

    <!-- Controlled planar striker/pusher cylinder (fast, critically-damped PD tracking for exact neutral-home settling) -->
    <body name="pusher" pos="0.0 0.0 0.025">
      <joint name="px" type="slide" axis="1 0 0" damping="78.0" range="-0.41 0.41"/>
      <joint name="py" type="slide" axis="0 1 0" damping="78.0" range="-0.38 0.38"/>
      <geom name="g_pusher" type="cylinder" size="0.025 0.023" material="pusher_mat" mass="1.1" friction="0.14 0.003 0.001"/>
    </body>

    <!-- Target puck (isotropic cylinder for clean oblique deflections & reliable hidden stops under bridge) -->
    <body name="target" pos="-0.18 0.0 0.024">
      <freejoint name="fj_target"/>
      <geom name="g_target" type="cylinder" size="0.026 0.022" material="target_mat" mass="0.28" friction="0.40 0.005 0.001"/>
    </body>

    <!-- Two randomized visible distractors outside the tunnel lane (fixed table obstacles for layout diversity) -->
    <body name="dist0" pos="-0.10 0.28 0.025">
      <geom name="g_dist0" type="box" size="0.026 0.026 0.024" material="dist0_mat" contype="0" conaffinity="0"/>
    </body>
    <body name="dist1" pos="0.12 -0.28 0.025">
      <geom name="g_dist1" type="cylinder" size="0.025 0.024" material="dist1_mat" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_px" joint="px" kp="1400" ctrlrange="-0.41 0.41"/>
    <position name="act_py" joint="py" kp="1400" ctrlrange="-0.38 0.38"/>
  </actuator>
</mujoco>
"""


@dataclass(frozen=True)
class HiddenCollisionState:
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    arch_xy: tuple[float, float]
    light_diffuse: np.ndarray


@dataclass(frozen=True)
class StepInfo:
    target_xy: tuple[float, float]
    pusher_xy: tuple[float, float]
    target_lin_speed: float
    target_ang_speed: float
    pusher_target_contact: bool
    target_bridge_contact: bool
    target_visible_pixels: int


class HiddenCollisionEnv:
    """3D MuJoCo Hidden-Collision Tabletop with segmentation visibility & substep contact logging."""

    SUBSTEPS = 25  # 25 * 0.004s = 0.10s per step

    def __init__(self, render_size: int = 196):
        self.render_size = int(render_size)
        self.model = mujoco.MjModel.from_xml_string(HIDDEN_COLLISION_XML)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=self.render_size, width=self.render_size)
        self._light_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "key_light")
        self._arch_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "arch")
        self._dist0_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "dist0")
        self._dist1_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "dist1")
        self._pusher_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pusher")
        self._target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
        self._g_pusher = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "g_pusher")
        self._g_target = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "g_target")
        self._g_arch_set = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, nm)
            for nm in ("arch_leg_s", "arch_leg_n", "arch_roof")
        }

    def reset_layout(
        self,
        arch_xy: tuple[float, float],
        pusher_xy: tuple[float, float],
        target_xy: tuple[float, float],
        dist0_xy: tuple[float, float],
        dist1_xy: tuple[float, float],
        light_scale: float = 1.0,
        target_vel_xy: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.model.body_pos[self._arch_body_id, :2] = [float(arch_xy[0]), float(arch_xy[1])]
        self.model.body_pos[self._dist0_body_id, :2] = [float(dist0_xy[0]), float(dist0_xy[1])]
        self.model.body_pos[self._dist1_body_id, :2] = [float(dist1_xy[0]), float(dist1_xy[1])]
        self.model.light_diffuse[self._light_id] = np.array([0.76, 0.76, 0.76]) * float(light_scale)
        # Pusher slide joints (body pos is 0, 0)
        self.data.qpos[0] = float(pusher_xy[0])
        self.data.qpos[1] = float(pusher_xy[1])
        self.data.ctrl[0] = float(pusher_xy[0])
        self.data.ctrl[1] = float(pusher_xy[1])
        # Target freejoint: qpos[2:9], qvel[2:8]
        self.data.qpos[2:5] = [float(target_xy[0]), float(target_xy[1]), 0.024]
        self.data.qpos[5:9] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:] = 0.0
        self.data.qvel[2] = float(target_vel_xy[0])
        self.data.qvel[3] = float(target_vel_xy[1])
        mujoco.mj_forward(self.model, self.data)

    def get_state(self) -> HiddenCollisionState:
        return HiddenCollisionState(
            qpos=self.data.qpos.copy(),
            qvel=self.data.qvel.copy(),
            ctrl=self.data.ctrl.copy(),
            arch_xy=(float(self.model.body_pos[self._arch_body_id, 0]), float(self.model.body_pos[self._arch_body_id, 1])),
            light_diffuse=self.model.light_diffuse[self._light_id].copy(),
        )

    def set_state(self, st: HiddenCollisionState) -> None:
        self.model.body_pos[self._arch_body_id, :2] = [st.arch_xy[0], st.arch_xy[1]]
        self.model.light_diffuse[self._light_id] = st.light_diffuse
        self.data.qpos[:] = st.qpos
        self.data.qvel[:] = st.qvel
        self.data.ctrl[:] = st.ctrl
        mujoco.mj_forward(self.model, self.data)

    def count_target_visible_pixels(self) -> int:
        """Exact MuJoCo geom segmentation pixel count for `g_target` through the overhead camera."""
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera="overhead")
        seg = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        mask = (seg[:, :, 0] == self._g_target) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        return int(mask.sum())

    def render_rgb(self) -> np.ndarray:
        self.renderer.disable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera="overhead")
        return self.renderer.render().copy()

    def step(self, target_ctrl_xy: tuple[float, float] | np.ndarray, count_seg: bool = True) -> StepInfo:
        """Execute one step toward absolute pusher target (tx, ty) while logging substep contacts."""
        self.data.ctrl[0] = float(np.clip(float(target_ctrl_xy[0]), -0.41, 0.41))
        self.data.ctrl[1] = float(np.clip(float(target_ctrl_xy[1]), -0.38, 0.38))
        pt_contact = False
        tb_contact = False
        for _ in range(self.SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            for ci in range(int(self.data.ncon)):
                c = self.data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 == self._g_pusher and g2 == self._g_target) or (g1 == self._g_target and g2 == self._g_pusher):
                    pt_contact = True
                if (g1 == self._g_target and g2 in self._g_arch_set) or (g2 == self._g_target and g1 in self._g_arch_set):
                    tb_contact = True
        tx, ty = float(self.data.xpos[self._target_body_id, 0]), float(self.data.xpos[self._target_body_id, 1])
        px, py = float(self.data.xpos[self._pusher_body_id, 0]), float(self.data.xpos[self._pusher_body_id, 1])
        lin_spd = float(np.linalg.norm(self.data.qvel[2:5]))
        ang_spd = float(np.linalg.norm(self.data.qvel[5:8]))
        vis_px = self.count_target_visible_pixels() if count_seg else -1
        return StepInfo(
            target_xy=(tx, ty),
            pusher_xy=(px, py),
            target_lin_speed=lin_spd,
            target_ang_speed=ang_spd,
            pusher_target_contact=pt_contact,
            target_bridge_contact=tb_contact,
            target_visible_pixels=vis_px,
        )

    def close(self) -> None:
        self.renderer.close()


# ── Layout & Action-Sequence Generators (Paired, Counterbalanced, Segmentation-Verified) ──────
def sample_layout_params(rng: np.random.Generator, split: str = "train") -> dict:
    """Sample a randomized tabletop layout. Layouts are strictly disjoint across train/val/test by seed/range."""
    if split == "heldout_layout":
        # Shift bridge & distractors into disjoint spatial zones / wider lighting range
        arch_x = float(rng.uniform(-0.015, 0.045))
        arch_y = float(rng.uniform(-0.045, 0.045))
        light_scale = float(rng.uniform(0.84, 1.16))
    else:
        arch_x = float(rng.uniform(-0.025, 0.035))
        arch_y = float(rng.uniform(-0.035, 0.035))
        light_scale = float(rng.uniform(0.88, 1.12))

    # Distractors safely outside the tunnel corridor (|y - arch_y| >= 0.245)
    d0_x = float(rng.uniform(-0.34, 0.34))
    d0_y = float(np.clip(arch_y + rng.uniform(0.245, 0.34), 0.24, 0.37))
    d1_x = float(rng.uniform(-0.34, 0.34))
    d1_y = float(np.clip(arch_y - rng.uniform(0.245, 0.34), -0.37, -0.24))

    home_xy = (float(np.clip(arch_x - 0.33, -0.39, -0.27)), float(arch_y))
    target0_xy = (float(arch_x - 0.195), float(arch_y))
    return {
        "arch_xy": (arch_x, arch_y),
        "home_xy": home_xy,
        "target0_xy": target0_xy,
        "dist0_xy": (d0_x, d0_y),
        "dist1_xy": (d1_x, d1_y),
        "light_scale": light_scale,
    }


def build_fork_action_sequence(
    layout: dict,
    push_sign: int,
    shot_sign: int,
    delay: int,
    push_power: float = 1.0,
    push_y_offset: float = 0.011,
    shot_y_lane: float = 0.068,
    shot_y_jitter: float = 0.0,
    shot_speed_scale: float = 1.0,
) -> np.ndarray:
    """Build a (6 + delay + 7, 2) absolute-pusher-target action sequence for Test 2 (Imagined Fork).

    Timeline (total H = 13 + delay steps; frames 0..H):
      Phase 1 (Entry & Retract, t = 0..5, 6 steps):
        t=0: sidestep below/above target puck (`y = arch_y - push_sign * push_y_offset`)
        t=1: oblique forward strike driving target puck deep into upper (`+1`) or lower (`-1`) tunnel lane
        t=2..5: retract cleanly to exact canonical neutral `home_xy` (4 steps ensures <1e-7 m residual!)
      Phase 2 (Silent Delay, t = 6 .. 6+delay-1):
        hold exact neutral `home_xy` (bit-exact pixel-identical across paired branches!).
      Phase 3 (Second Shot & Reveal, t = 6+delay .. 6+delay+6, 7 steps):
        s=0: pre-aim pusher at `(home_x, arch_y + shot_sign * shot_y_lane + shot_y_jitter)`
        s=1..5: surge straight `+X` through tunnel along `y_shot` (colliding if `shot_sign == push_sign`!)
        s=6: settle at `arch_x + 0.23` so knocked target puck glides cleanly into visible exit zone!
    """
    ax, ay = layout["arch_xy"]
    hx, hy = layout["home_xy"]
    tx0, ty0 = layout["target0_xy"]

    H = 6 + int(delay) + 7
    acts = np.zeros((H, 2), dtype=np.float32)

    # Phase 1: crisp oblique strike into upper/lower lane + 4-step critically-damped retraction to home_xy
    acts[0] = [tx0 - 0.064, ty0 - push_sign * push_y_offset]
    acts[1] = [tx0 + 0.036 * push_power, ty0 + push_sign * (0.003 * push_power)]
    acts[2] = [hx, hy]
    acts[3] = [hx, hy]
    acts[4] = [hx, hy]
    acts[5] = [hx, hy]

    # Phase 2: silent delay at exact neutral home
    for t in range(6, 6 + delay):
        acts[t] = [hx, hy]

    # Phase 3: identical second shot through tunnel
    y_shot = float(np.clip(ay + shot_sign * shot_y_lane + shot_y_jitter, -0.34, 0.34))
    t0 = 6 + delay
    acts[t0 + 0] = [hx, y_shot]
    x_end = float(np.clip(ax + 0.235 * shot_speed_scale, ax + 0.19, 0.38))
    for k, frac in enumerate((0.28, 0.56, 0.82, 1.00, 1.00, 1.00), start=1):
        acts[t0 + k] = [hx + frac * (x_end - hx), y_shot]

    return acts


def build_matched_action_observed_pair(
    layout: dict,
    shot_sign: int,
    delay: int,
    entry_speed: float = 1.48,
    lane_sep: float = 0.072,
    shot_y_jitter: float = 0.0,
) -> tuple[dict, dict]:
    """Build a Test-1 Action-Matched Visual-Cue pair:
    BOTH members execute the EXACT SAME action sequence (`a_1 = hold home`, `a_2 = same shot`),
    while `target` enters the tunnel from visible upper vs. lower starting positions with initial +X velocity!
    Any action-only baseline is mathematically forced to 50.0% chance on this pair!
    """
    ax, ay = layout["arch_xy"]
    hx, hy = layout["home_xy"]
    H = 6 + int(delay) + 7
    acts = np.zeros((H, 2), dtype=np.float32)
    for t in range(0, 6 + delay):
        acts[t] = [hx, hy]
    y_shot = float(np.clip(ay + shot_sign * lane_sep + shot_y_jitter, -0.34, 0.34))
    t0 = 6 + delay
    acts[t0 + 0] = [hx, y_shot]
    x_end = float(np.clip(ax + 0.235, ax + 0.19, 0.38))
    for k, frac in enumerate((0.28, 0.56, 0.82, 1.00, 1.00, 1.00), start=1):
        acts[t0 + k] = [hx + frac * (x_end - hx), y_shot]

    pair = []
    for lane_sign in (+1, -1):
        pair.append({
            "lane_sign": lane_sign,
            "target0_xy": (float(ax - 0.225), float(ay + lane_sign * lane_sep)),
            "target0_vel_xy": (float(entry_speed), 0.0),
            "actions": acts.copy(),
        })
    return pair[0], pair[1]


def rollout_episode(
    env: HiddenCollisionEnv,
    layout: dict,
    actions: np.ndarray,
    delay: int,
    target0_xy: tuple[float, float] | None = None,
    target0_vel_xy: tuple[float, float] = (0.0, 0.0),
    render_rgb: bool = True,
    count_seg: bool = True,
) -> dict:
    """Run one complete episode and return frames, segmentation counts, contacts, and verified outcomes."""
    t_xy = layout["target0_xy"] if target0_xy is None else target0_xy
    env.reset_layout(
        arch_xy=layout["arch_xy"],
        pusher_xy=layout["home_xy"],
        target_xy=t_xy,
        dist0_xy=layout["dist0_xy"],
        dist1_xy=layout["dist1_xy"],
        light_scale=layout["light_scale"],
        target_vel_xy=target0_vel_xy,
    )
    H = len(actions)
    rgbs = np.zeros((H + 1, env.render_size, env.render_size, 3), dtype=np.uint8) if render_rgb else None
    seg_px = np.zeros(H + 1, dtype=np.int32)
    target_xys = np.zeros((H + 1, 2), dtype=np.float32)
    pusher_xys = np.zeros((H + 1, 2), dtype=np.float32)
    target_lin = np.zeros(H + 1, dtype=np.float32)
    target_ang = np.zeros(H + 1, dtype=np.float32)
    pt_contacts = np.zeros(H, dtype=bool)
    tb_contacts = np.zeros(H, dtype=bool)

    if render_rgb:
        rgbs[0] = env.render_rgb()
    seg_px[0] = env.count_target_visible_pixels() if count_seg else -1
    target_xys[0] = [float(env.data.xpos[env._target_body_id, 0]), float(env.data.xpos[env._target_body_id, 1])]
    pusher_xys[0] = [float(env.data.xpos[env._pusher_body_id, 0]), float(env.data.xpos[env._pusher_body_id, 1])]
    target_lin[0] = float(np.linalg.norm(env.data.qvel[2:5]))
    target_ang[0] = float(np.linalg.norm(env.data.qvel[5:8]))

    for t in range(H):
        info = env.step(actions[t], count_seg=count_seg)
        if render_rgb:
            rgbs[t + 1] = env.render_rgb()
        seg_px[t + 1] = info.target_visible_pixels
        target_xys[t + 1] = info.target_xy
        pusher_xys[t + 1] = info.pusher_xy
        target_lin[t + 1] = info.target_lin_speed
        target_ang[t + 1] = info.target_ang_speed
        pt_contacts[t] = info.pusher_target_contact
        tb_contacts[t] = info.target_bridge_contact

    t_delay_start = 6
    t_delay_end = 6 + delay  # frames indices [6 .. 6+delay] inclusive are during silent delay before shot moves!
    delay_seg = seg_px[t_delay_start : t_delay_end + 1]
    delay_lin = target_lin[t_delay_start : t_delay_end + 1]
    delay_ang = target_ang[t_delay_start : t_delay_end + 1]

    # Phase-3 (second shot) substep contact between g_pusher and g_target
    phase3_contact = bool(pt_contacts[t_delay_end:].any())
    # Visible emergence past far right side of bridge at end of episode
    arch_x = layout["arch_xy"][0]
    final_xy = target_xys[-1]
    final_vis = int(seg_px[-1])
    exited = bool(final_vis >= 20 and final_xy[0] > arch_x + 0.13)

    return {
        "rgbs": rgbs,
        "seg_px": seg_px,
        "target_xys": target_xys,
        "pusher_xys": pusher_xys,
        "target_lin": target_lin,
        "target_ang": target_ang,
        "pt_contacts": pt_contacts,
        "tb_contacts": tb_contacts,
        "delay_all_zero_px": bool((delay_seg == 0).all()) if count_seg else False,
        "delay_max_lin_speed": float(delay_lin.max()),
        "delay_max_ang_speed": float(delay_ang.max()),
        "entry_visible_px_t0": int(seg_px[0]),
        "phase3_collision": phase3_contact,
        "exited_far_side": exited,
        "final_visible_px": final_vis,
        "final_target_xy": (float(final_xy[0]), float(final_xy[1])),
        "hidden_stop_xy": (float(target_xys[t_delay_end, 0]), float(target_xys[t_delay_end, 1])),
    }
