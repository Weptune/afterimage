"""3D Multi-Object Tabletop MuJoCo Environment with Contact, Stopped Objects, Occlusion/Disocclusion & Background Shifts.

Renders crisp 196x196 3D RGB frames (exact 14x14 = 196 DINOv2-Small patch tokens!) with bit-exact MuJoCo
state cloning (`qpos`, `qvel`, `act`) so sibling counterfactual trajectories branch cleanly from identical physics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np


TABLETOP_XML = """
<mujoco model="afterimage_tabletop">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="256" offheight="256"/>
    <quality shadowsize="1024"/>
  </visual>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.88 0.89 0.91" rgb2="0.82 0.84 0.87"/>
    <material name="table_mat" texture="grid_tex" texrepeat="6 6" specular="0.15" shininess="0.2"/>
    <material name="wall_mat" rgba="0.32 0.36 0.42 1" specular="0.1"/>
    <material name="pusher_mat" rgba="0.18 0.45 0.92 1" specular="0.4" shininess="0.5"/>
    <material name="obj0_mat" rgba="0.88 0.22 0.24 1" specular="0.3"/>
    <material name="obj1_mat" rgba="0.18 0.72 0.42 1" specular="0.3"/>
    <material name="obj2_mat" rgba="0.95 0.65 0.14 1" specular="0.3"/>
    <material name="obj3_mat" rgba="0.62 0.28 0.82 1" specular="0.3"/>
    <material name="arch_mat" rgba="0.22 0.25 0.30 1" specular="0.1"/>
  </asset>
  <worldbody>
    <light name="key_light" pos="0.5 -0.4 1.35" dir="-0.3 0.25 -1.0" diffuse="0.85 0.85 0.85" specular="0.25 0.25 0.25" castshadow="true"/>
    <light name="fill_light" pos="-0.6 0.5 1.1" dir="0.4 -0.3 -1.0" diffuse="0.32 0.34 0.38" castshadow="false"/>
    <camera name="overhead" pos="0.0 -0.42 0.98" xyaxes="1 0 0 0 0.91 0.41" fovy="46"/>

    <!-- Tabletop + rim -->
    <geom name="table" type="box" size="0.44 0.44 0.02" pos="0 0 -0.02" material="table_mat" friction="0.45 0.005 0.001"/>
    <geom name="wall_n" type="box" size="0.45 0.015 0.04" pos="0 0.44 0.02" material="wall_mat"/>
    <geom name="wall_s" type="box" size="0.45 0.015 0.04" pos="0 -0.44 0.02" material="wall_mat"/>
    <geom name="wall_e" type="box" size="0.015 0.45 0.04" pos="0.44 0 0.02" material="wall_mat"/>
    <geom name="wall_w" type="box" size="0.015 0.45 0.04" pos="-0.44 0 0.02" material="wall_mat"/>

    <!-- Opaque occluder bridge/arch (tunnel opens along X-axis so blocks pushed +X slide cleanly underneath!) -->
    <body name="arch" pos="0.14 0.06 0.0">
      <geom name="arch_leg_s" type="box" size="0.095 0.018 0.048" pos="0 -0.088 0.048" material="arch_mat"/>
      <geom name="arch_leg_n" type="box" size="0.095 0.018 0.048" pos="0 0.088 0.048" material="arch_mat"/>
      <geom name="arch_roof" type="box" size="0.098 0.108 0.012" pos="0 0 0.098" material="arch_mat"/>
    </body>

    <!-- Controlled pusher puck (2D planar slide joints) -->
    <body name="pusher" pos="-0.20 0.0 0.028">
      <joint name="px" type="slide" axis="1 0 0" damping="6.0" range="-0.38 0.38"/>
      <joint name="py" type="slide" axis="0 1 0" damping="6.0" range="-0.38 0.38"/>
      <geom name="pusher_geom" type="cylinder" size="0.032 0.026" material="pusher_mat" mass="1.6" friction="0.3 0.005 0.001"/>
    </body>

    <!-- 4 movable rigid tabletop objects (free planar motion + rotation) -->
    <body name="obj0" pos="-0.06 0.0 0.030">
      <freejoint name="fj0"/>
      <geom name="g_obj0" type="box" size="0.030 0.030 0.028" material="obj0_mat" mass="0.35" friction="0.38 0.005 0.001"/>
    </body>
    <body name="obj1" pos="0.05 0.02 0.030">
      <freejoint name="fj1"/>
      <geom name="g_obj1" type="box" size="0.030 0.030 0.028" material="obj1_mat" mass="0.35" friction="0.38 0.005 0.001"/>
    </body>
    <body name="obj2" pos="-0.02 0.16 0.030">
      <freejoint name="fj2"/>
      <geom name="g_obj2" type="cylinder" size="0.030 0.028" material="obj2_mat" mass="0.35" friction="0.38 0.005 0.001"/>
    </body>
    <body name="obj3" pos="-0.14 -0.16 0.030">
      <freejoint name="fj3"/>
      <geom name="g_obj3" type="box" size="0.032 0.024 0.028" material="obj3_mat" mass="0.35" friction="0.38 0.005 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_px" joint="px" kp="85" ctrlrange="-0.38 0.38"/>
    <position name="act_py" joint="py" kp="85" ctrlrange="-0.38 0.38"/>
  </actuator>
</mujoco>
"""


@dataclass(frozen=True)
class TabletopState:
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    light_diffuse: np.ndarray


class CloneableTabletopMJ:
    """3D MuJoCo multi-object tabletop with exact cloning, contacts, occlusion arch, and optional lighting shifts."""

    SUBSTEPS = 25  # 25 * 0.004s = 0.10s per action step

    def __init__(self, render_size: int = 196):
        self.render_size = int(render_size)
        self.model = mujoco.MjModel.from_xml_string(TABLETOP_XML)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=self.render_size, width=self.render_size)
        self._light_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "key_light")
        self._arch_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "arch")
        self._obj_body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj{i}") for i in range(4)]

    def set_arch_pos(self, x: float, y: float) -> None:
        self.model.body_pos[self._arch_body_id, :2] = [float(x), float(y)]
        mujoco.mj_forward(self.model, self.data)

    def reset_layout(
        self,
        pusher_xy: tuple[float, float],
        obj_xys: list[tuple[float, float]],
        arch_xy: tuple[float, float] = (0.14, 0.06),
        light_scale: float = 1.0,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.model.body_pos[self._arch_body_id, :2] = [float(arch_xy[0]), float(arch_xy[1])]
        self.model.light_diffuse[self._light_id] = np.array([0.85, 0.85, 0.85]) * float(light_scale)
        # Pusher slide joints: qpos[0], qpos[1] (offset from body pos (-0.20, 0.0))
        self.data.qpos[0] = float(pusher_xy[0]) - (-0.20)
        self.data.qpos[1] = float(pusher_xy[1]) - 0.0
        self.data.ctrl[0] = self.data.qpos[0]
        self.data.ctrl[1] = self.data.qpos[1]
        for i, (ox, oy) in enumerate(obj_xys):
            base = 2 + i * 7
            self.data.qpos[base : base + 3] = [float(ox), float(oy), 0.030]
            self.data.qpos[base + 3 : base + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def get_state(self) -> TabletopState:
        return TabletopState(
            qpos=self.data.qpos.copy(),
            qvel=self.data.qvel.copy(),
            ctrl=self.data.ctrl.copy(),
            light_diffuse=self.model.light_diffuse[self._light_id].copy(),
        )

    def set_state(self, st: TabletopState) -> None:
        self.data.qpos[:] = st.qpos
        self.data.qvel[:] = st.qvel
        self.data.ctrl[:] = st.ctrl
        self.model.light_diffuse[self._light_id] = st.light_diffuse
        mujoco.mj_forward(self.model, self.data)

    def step(self, action_dxy: np.ndarray | tuple[float, float], light_scale: float | None = None) -> None:
        if light_scale is not None:
            self.model.light_diffuse[self._light_id] = np.array([0.85, 0.85, 0.85]) * float(light_scale)
        self.data.ctrl[0] = float(np.clip(self.data.qpos[0] + float(action_dxy[0]), -0.38, 0.38))
        self.data.ctrl[1] = float(np.clip(self.data.qpos[1] + float(action_dxy[1]), -0.38, 0.38))
        for _ in range(self.SUBSTEPS):
            mujoco.mj_step(self.model, self.data)

    def get_obj_positions(self) -> np.ndarray:
        return np.array([self.data.xpos[bid, :2] for bid in self._obj_body_ids], dtype=np.float64)

    def render(self) -> np.ndarray:
        self.renderer.update_scene(self.data, camera="overhead")
        return self.renderer.render().copy()

    def close(self) -> None:
        self.renderer.close()
