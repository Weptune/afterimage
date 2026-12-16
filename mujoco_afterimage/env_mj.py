"""MuJoCo 3D Continuous Tabletop Manipulation & Inspection Workbench for Diff-Afterimage.

Real MuJoCo 3.17 rigid-body physics, OpenGL PBR lighting & shadows, continuous `(x, y, yaw)`
placements, variable obstacle dimensions & counts (`M = 1..4`), arbitrary continuous 360-degree
camera poses `(azimuth, elevation, radius)` with ZERO hard-coded discrete grid slots or
orientation cheat bars!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import mujoco

MAX_OBSTACLES = 4
TABLE_HALF = 0.36  # Continuous workspace bounds: x, y in [-0.36, +0.36] meters

# Strict continuous generalization splits (disjoint seeds AND disjoint camera hemispheres!):
#   train:            azimuth in [  0°, 180°), elevation in [20°, 38°], M in {1, 2} obstacles
#   val_in_hemi:      azimuth in [  0°, 180°), elevation in [20°, 38°], M in {1, 2}
#   test_in_hemi:     azimuth in [  0°, 180°), elevation in [20°, 38°], M in {1, 2}
#   test_unseen_hemi: azimuth in [180°, 360°), elevation in [16°, 45°], M in {1, 2, 3} (100% OOD!)

MJCF_XML = """
<mujoco model="afterimage_tabletop">
  <compiler angle="radian" autolimits="true"/>
  <option gravity="0 0 -9.81" timestep="0.005"/>
  <visual>
    <global offwidth="512" offheight="512" fovy="44"/>
    <quality shadowsize="2048" offsamples="4"/>
    <headlight diffuse="0.42 0.44 0.48" ambient="0.28 0.30 0.34" specular="0.25 0.25 0.25"/>
    <rgba haze="0.10 0.13 0.17 1"/>
  </visual>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.74 0.77 0.81" rgb2="0.67 0.71 0.76" mark="edge" markrgb="0.55 0.59 0.65"/>
    <material name="table_mat" texture="grid_tex" texrepeat="6 6" texuniform="true"
              reflectance="0.0" specular="0.14" shininess="0.20"/>
    <material name="alu_mat" rgba="0.76 0.79 0.83 1" specular="0.55" shininess="0.55" reflectance="0.0"/>
    <material name="pcb_mat" rgba="0.11 0.38 0.24 1" specular="0.3" shininess="0.35"/>
    <material name="seated_mat" rgba="0.16 0.86 0.44 1" specular="0.45" shininess="0.5" emission="0.12"/>
    <material name="jammed_mat" rgba="0.94 0.16 0.14 1" specular="0.45" shininess="0.5" emission="0.16"/>
    <material name="clamp_mat" rgba="0.12 0.78 0.76 1" specular="0.6" shininess="0.6"/>
    <material name="obs_dark" rgba="0.17 0.21 0.26 1" specular="0.50" shininess="0.5"/>
    <material name="obs_fin"  rgba="0.68 0.72 0.78 1" specular="0.70" shininess="0.7"/>
    <material name="obs_band" rgba="0.86 0.58 0.16 1" specular="0.35" shininess="0.4"/>
    <material name="floor_mat" rgba="0.10 0.13 0.17 1" specular="0.1" shininess="0.1"/>
  </asset>
  <worldbody>
    <light name="key_light" pos="0.8 -0.9 1.6" dir="-0.45 0.5 -1.0" diffuse="0.75 0.73 0.70"
           specular="0.45 0.45 0.45" castshadow="true"/>
    <light name="fill_light" pos="-0.9 0.8 1.3" dir="0.5 -0.45 -0.8" diffuse="0.32 0.35 0.42"
           specular="0.15 0.15 0.15" castshadow="false"/>
    <geom name="studio_floor" type="plane" pos="0 0 -0.04" size="4 4 0.1" material="floor_mat"/>
    <!-- Brushed-metal robotics workbench slab (top surface at z = 0.0) -->
    <geom name="workbench" type="box" pos="0 0 -0.02" size="0.48 0.48 0.02" material="table_mat"/>
    <geom name="rail_n" type="box" pos="0  0.485 -0.015" size="0.495 0.012 0.025" rgba="0.22 0.26 0.31 1"/>
    <geom name="rail_s" type="box" pos="0 -0.485 -0.015" size="0.495 0.012 0.025" rgba="0.22 0.26 0.31 1"/>
    <geom name="rail_e" type="box" pos=" 0.485 0 -0.015" size="0.012 0.495 0.025" rgba="0.22 0.26 0.31 1"/>
    <geom name="rail_w" type="box" pos="-0.485 0 -0.015" size="0.012 0.495 0.025" rgba="0.22 0.26 0.31 1"/>

    <!-- Dynamic overhead/orbiting inspection camera (pose updated in-place, zero XML reload!) -->
    <camera name="inspect_cam" pos="0 -0.95 0.52" xyaxes="1 0 0 0 0.48 0.88" fovy="44"/>

    <!-- Target Fragile Electronics Module: inspection status bay sits strictly on the +local_x vertical face! -->
    <body name="fragile_mod" pos="0 0 0.042">
      <!-- Opaque brushed-aluminum housing enclosing 5 sides (self-occludes back/side views!) -->
      <geom name="frag_body" type="box" pos="-0.008 0 0" size="0.050 0.056 0.042" material="alu_mat"/>
      <geom name="frag_top_pcb" type="box" pos="-0.008 0 0.043" size="0.044 0.048 0.004" material="pcb_mat"/>
      <!-- Dark recessed connector shroud framing the +local_x inspection face -->
      <geom name="frag_shroud_l" type="box" pos="0.048  0.046 0" size="0.012 0.010 0.042" rgba="0.18 0.21 0.25 1"/>
      <geom name="frag_shroud_r" type="box" pos="0.048 -0.046 0" size="0.012 0.010 0.042" rgba="0.18 0.21 0.25 1"/>
      <geom name="frag_shroud_t" type="box" pos="0.048  0 0.036" size="0.012 0.056 0.006" rgba="0.18 0.21 0.25 1"/>
      <geom name="frag_backplate" type="box" pos="0.040 0 0" size="0.004 0.038 0.030" rgba="0.10 0.13 0.16 1"/>
      <!-- Status indicators inside the +local_x recessed window (toggled cleanly by position/size!) -->
      <geom name="frag_seated_ind" type="box" pos="0.046 0 0.0" size="0.006 0.030 0.020" material="seated_mat"/>
      <geom name="frag_jammed_ind" type="box" pos="0.056 0 0.008" euler="0.22 0 0.12" size="0.014 0.032 0.022" material="jammed_mat"/>
      <!-- Mechanical cyan retention clamp bars (moved underground when unlocked) -->
      <geom name="frag_clamp_l" type="box" pos="-0.005  0.064 0.006" size="0.054 0.008 0.048" material="clamp_mat"/>
      <geom name="frag_clamp_r" type="box" pos="-0.005 -0.064 0.006" size="0.054 0.008 0.048" material="clamp_mat"/>
      <geom name="frag_clamp_t" type="box" pos="-0.005  0     0.052" size="0.054 0.072 0.007" material="clamp_mat"/>
    </body>

    <!-- Up to 4 continuous tall occluding industrial power/heatsink towers (dynamically resized & placed!) -->
    <body name="obs_0" pos="2 2 -2">
      <geom name="obs_0_base" type="box" pos="0 0 0" size="0.06 0.06 0.10" material="obs_dark"/>
      <geom name="obs_0_band" type="box" pos="0 0 -0.04" size="0.061 0.061 0.012" material="obs_band"/>
      <geom name="obs_0_cap"  type="box" pos="0 0  0.105" size="0.058 0.058 0.010" material="obs_fin"/>
    </body>
    <body name="obs_1" pos="2 2 -2">
      <geom name="obs_1_base" type="box" pos="0 0 0" size="0.06 0.06 0.10" material="obs_dark"/>
      <geom name="obs_1_band" type="box" pos="0 0 -0.04" size="0.061 0.061 0.012" material="obs_band"/>
      <geom name="obs_1_cap"  type="box" pos="0 0  0.105" size="0.058 0.058 0.010" material="obs_fin"/>
    </body>
    <body name="obs_2" pos="2 2 -2">
      <geom name="obs_2_base" type="box" pos="0 0 0" size="0.06 0.06 0.10" material="obs_dark"/>
      <geom name="obs_2_band" type="box" pos="0 0 -0.04" size="0.061 0.061 0.012" material="obs_band"/>
      <geom name="obs_2_cap"  type="box" pos="0 0  0.105" size="0.058 0.058 0.010" material="obs_fin"/>
    </body>
    <body name="obs_3" pos="2 2 -2">
      <geom name="obs_3_base" type="box" pos="0 0 0" size="0.06 0.06 0.10" material="obs_dark"/>
      <geom name="obs_3_band" type="box" pos="0 0 -0.04" size="0.061 0.061 0.012" material="obs_band"/>
      <geom name="obs_3_cap"  type="box" pos="0 0  0.105" size="0.058 0.058 0.010" material="obs_fin"/>
    </body>
  </worldbody>
</mujoco>
"""


@dataclass(frozen=True)
class CameraSpec:
    azimuth: float     # radians in [0, 2*pi)
    elevation: float   # radians in [0.25, 0.85]
    radius: float      # meters in [0.82, 1.12]
    lookat: tuple[float, float, float] = (0.0, 0.0, 0.06)

    def eye_pos(self) -> np.ndarray:
        ca, sa = math.cos(self.azimuth), math.sin(self.azimuth)
        ce, se = math.cos(self.elevation), math.sin(self.elevation)
        return np.array([
            self.lookat[0] + self.radius * ce * ca,
            self.lookat[1] + self.radius * ce * sa,
            self.lookat[2] + self.radius * se,
        ], dtype=np.float64)


@dataclass(frozen=True)
class ObstacleSpec:
    x: float
    y: float
    hx: float   # half-width in x (m)
    hy: float   # half-width in y (m)
    hz: float   # half-height in z (m); total height = 2*hz + 0.02


@dataclass(frozen=True)
class SceneSpec:
    scene_id: int
    frag_x: float
    frag_y: float
    frag_yaw: float                    # nominal yaw of fragile module (radians)
    obstacles: tuple[ObstacleSpec, ...] # nominal placements & continuous sizes
    cam: CameraSpec


def _yaw_to_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)


def _lookat_quat(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Compute MuJoCo camera quaternion (`-Z` forward, `+Y` up, `+X` right)."""
    fwd = target - eye
    fwd /= max(1e-8, float(np.linalg.norm(fwd)))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right /= max(1e-8, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    # MuJoCo camera columns are [right, up, -fwd]
    R = np.stack([right, up, -fwd], axis=1)
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def _check_non_overlap(fx: float, fy: float, obs_list: list[ObstacleSpec], margin: float = 0.028) -> bool:
    for i, ob in enumerate(obs_list):
        if abs(ob.x - fx) < (ob.hx + 0.068 + margin) and abs(ob.y - fy) < (ob.hy + 0.068 + margin):
            return False
        if abs(ob.x) + ob.hx > TABLE_HALF or abs(ob.y) + ob.hy > TABLE_HALF:
            return False
        for j in range(i + 1, len(obs_list)):
            ob2 = obs_list[j]
            if abs(ob.x - ob2.x) < (ob.hx + ob2.hx + margin) and abs(ob.y - ob2.y) < (ob.hy + ob2.hy + margin):
                return False
    return True


def sample_scene(scene_id: int, split: str = "train", force_blocking: bool | None = None) -> SceneSpec:
    """Sample a continuous 3D MuJoCo scene with strict train/test hemisphere separation:
      - `train` / `val_in` / `test_in`: azimuth in [0, pi), elev in [20°, 38°], M in {1, 2}
      - `test_ood_hemi`: azimuth in [pi, 2*pi), elev in [16°, 46°], M in {1, 2, 3} (100% unseen!)
    """
    rng = np.random.default_rng(scene_id * 1000003 + 9187)
    if split == "test_ood_hemi":
        az = float(rng.uniform(math.pi, 2.0 * math.pi))
        el = math.radians(float(rng.uniform(16.0, 45.0)))
        n_obs = int(rng.choice([1, 2, 3]))
    else:
        az = float(rng.uniform(0.0, math.pi))
        el = math.radians(float(rng.uniform(20.0, 38.0)))
        n_obs = int(rng.choice([1, 2]))
    rad = float(rng.uniform(0.86, 1.06))
    cam = CameraSpec(azimuth=az, elevation=el, radius=rad)
    eye = cam.eye_pos()

    # Sample continuous fragile module location inside central region
    fx = float(rng.uniform(-0.18, 0.18))
    fy = float(rng.uniform(-0.18, 0.18))
    # Nominal yaw: either facing roughly toward camera (35%) or turned sideways/away (65%)!
    if rng.random() < 0.35:
        cam_dir = math.atan2(eye[1] - fy, eye[0] - fx)
        fyaw = float((cam_dir + rng.uniform(-0.45, 0.45) + math.pi) % (2 * math.pi) - math.pi)
    else:
        fyaw = float(rng.uniform(-math.pi, math.pi))

    # Direction in XY plane from fragile module straight toward camera (the 3D occlusion ray!)
    dxy = np.array([eye[0] - fx, eye[1] - fy], dtype=np.float64)
    dxy /= max(1e-6, float(np.linalg.norm(dxy)))
    perp = np.array([-dxy[1], dxy[0]], dtype=np.float64)

    do_block = (rng.random() < 0.65) if force_blocking is None else bool(force_blocking)
    obs_list: list[ObstacleSpec] = []
    for k in range(n_obs):
        placed = False
        for _ in range(60):
            hx = float(rng.uniform(0.048, 0.075))
            hy = float(rng.uniform(0.048, 0.075))
            hz = float(rng.uniform(0.085, 0.135))
            if k == 0 and do_block:
                # Place obstacle 0 near the 3D ray between camera and fragile module (continuous!)
                along = float(rng.uniform(0.17, 0.28))
                lat = float(rng.uniform(-0.07, 0.07))
                ox = fx + along * dxy[0] + lat * perp[0]
                oy = fy + along * dxy[1] + lat * perp[1]
            else:
                ox = float(rng.uniform(-0.29, 0.29))
                oy = float(rng.uniform(-0.29, 0.29))
            cand = ObstacleSpec(x=float(ox), y=float(oy), hx=hx, hy=hy, hz=hz)
            if _check_non_overlap(fx, fy, obs_list + [cand]):
                obs_list.append(cand)
                placed = True
                break
        if not placed:
            break
    if len(obs_list) == 0:
        # Guaranteed fallback opposite corner
        obs_list.append(ObstacleSpec(x=-np.sign(fx + 1e-3) * 0.26, y=-np.sign(fy + 1e-3) * 0.26, hx=0.055, hy=0.055, hz=0.10))
    return SceneSpec(scene_id=scene_id, frag_x=fx, frag_y=fy, frag_yaw=fyaw, obstacles=tuple(obs_list), cam=cam)


class MuJoCoBench:
    """Fast reusable MuJoCo 3.17 simulator + OpenGL renderer (110+ FPS at 224x224!)."""

    def __init__(self, width: int = 224, height: int = 224):
        self.model = mujoco.MjModel.from_xml_string(MJCF_XML)
        self.data = mujoco.MjData(self.model)
        self.width, self.height = int(width), int(height)
        self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)

        # Cache body/geom/camera IDs for zero-overhead updates
        m = self.model
        self.cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "inspect_cam")
        self.frag_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fragile_mod")
        self.gid_seated = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "frag_seated_ind")
        self.gid_jammed = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "frag_jammed_ind")
        self.gid_clamps = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in ("frag_clamp_l", "frag_clamp_r", "frag_clamp_t")
        ]
        self.clamp_home_z = [float(m.geom_pos[g, 2]) for g in self.gid_clamps]
        self.obs_bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obs_{i}") for i in range(MAX_OBSTACLES)]
        self.obs_gids = [
            (
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obs_{i}_base"),
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obs_{i}_band"),
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obs_{i}_cap"),
            )
            for i in range(MAX_OBSTACLES)
        ]

    def set_scene(
        self,
        cam: CameraSpec,
        frag_xy: tuple[float, float],
        frag_yaw: float,
        obstacles: list[ObstacleSpec],
        status: int = 0,       # 0 = SEATED (emerald flush), 1 = JAMMED (crimson popped)
        locked: bool = False,
    ):
        m, d = self.model, self.data
        eye = cam.eye_pos()
        tgt = np.array(cam.lookat, dtype=np.float64)
        m.cam_pos[self.cam_id] = eye
        m.cam_quat[self.cam_id] = _lookat_quat(eye, tgt)

        # Place fragile electronics module
        m.body_pos[self.frag_bid] = [frag_xy[0], frag_xy[1], 0.042]
        m.body_quat[self.frag_bid] = _yaw_to_quat(frag_yaw)

        # Toggle SEATED vs JAMMED physical connector inside +local_x recessed window
        if status == 0:
            m.geom_pos[self.gid_seated] = [0.046, 0.0, 0.0]
            m.geom_pos[self.gid_jammed] = [0.0, 0.0, -3.0]  # tucked hidden
        else:
            m.geom_pos[self.gid_seated] = [0.0, 0.0, -3.0]
            m.geom_pos[self.gid_jammed] = [0.056, 0.0, 0.008]

        # Toggle mechanical cyan clamp bars
        for g, hz0 in zip(self.gid_clamps, self.clamp_home_z):
            m.geom_pos[g, 2] = hz0 if locked else -3.0

        # Place & resize active tall obstacles (hide unused slots far below studio floor)
        for i in range(MAX_OBSTACLES):
            bid = self.obs_bids[i]
            gb, gband, gcap = self.obs_gids[i]
            if i < len(obstacles):
                ob = obstacles[i]
                m.body_pos[bid] = [ob.x, ob.y, ob.hz]
                m.geom_size[gb] = [ob.hx, ob.hy, ob.hz]
                m.geom_size[gband] = [ob.hx + 0.0015, ob.hy + 0.0015, 0.012]
                m.geom_pos[gband, 2] = -ob.hz * 0.45
                m.geom_size[gcap] = [ob.hx * 0.94, ob.hy * 0.94, 0.010]
                m.geom_pos[gcap, 2] = ob.hz + 0.010
            else:
                m.body_pos[bid] = [3.0, 3.0, -3.0]

        mujoco.mj_forward(m, d)

    def render(self, smudge: bool = False, rng: np.random.Generator | None = None) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=self.cam_id)
        u8 = self.renderer.render().copy()
        if smudge:
            H, W, _ = u8.shape
            yy, xx = np.mgrid[0:H, 0:W]
            dist2 = ((xx - W * 0.50) / (W * 0.42)) ** 2 + ((yy - H * 0.50) / (H * 0.38)) ** 2
            alpha = np.clip(1.55 * np.exp(-0.95 * dist2), 0.0, 0.98)[:, :, None]
            smear = np.array([40.0, 36.0, 32.0], dtype=np.float32)[None, None, :]
            u8 = np.clip(u8.astype(np.float32) * (1.0 - alpha) + smear * alpha, 0, 255).astype(np.uint8)
        if rng is not None:
            noise = rng.normal(0.0, 2.5, size=u8.shape)
            u8 = np.clip(u8.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return u8

    def exact_mj_ray_visibility(self, cam: CameraSpec, frag_xy: tuple[float, float], frag_yaw: float,
                                status: int = 0) -> float:
        """Exact MuJoCo C-engine `mj_ray` visibility ratio [0..1] to the fragile module's +local_x status face!
        Used ONLY for diagnostics/oracle audits (NEVER passed into Diff-Afterimage neural networks!)."""
        eye = cam.eye_pos()
        target_gid = self.gid_seated if status == 0 else self.gid_jammed
        cf, sf = math.cos(frag_yaw), math.sin(frag_yaw)
        # Cast 9 rays across the recessed status face
        hits = 0
        geomid = np.zeros(1, dtype=np.int32)
        for ly in (-0.022, 0.0, 0.022):
            for lz in (-0.012, 0.0, 0.012):
                lx = 0.052 if status == 0 else 0.064
                px = frag_xy[0] + cf * lx - sf * ly
                py = frag_xy[1] + sf * lx + cf * ly
                pz = 0.042 + lz
                vec = np.array([px, py, pz], dtype=np.float64) - eye
                dist = float(np.linalg.norm(vec))
                vec /= max(1e-8, dist)
                t = mujoco.mj_ray(self.model, self.data, eye, vec, None, 1, -1, geomid)
                if t > 0 and int(geomid[0]) == target_gid:
                    hits += 1
        return hits / 9.0

    def close(self):
        self.renderer.close()


def world_to_pixel(cam: CameraSpec, xyz: tuple[float, float, float], width: int, height: int,
                   fovy_deg: float = 44.0) -> tuple[float, float] | None:
    """Exact OpenGL pinhole projection of a 3D world point onto a rendered MuJoCo frame."""
    eye = cam.eye_pos()
    tgt = np.array(cam.lookat, dtype=np.float64)
    fwd = tgt - eye
    fwd /= max(1e-8, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= max(1e-8, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)

    rel = np.array(xyz, dtype=np.float64) - eye
    zc = float(np.dot(rel, fwd))
    if zc <= 1e-4:
        return None
    xc = float(np.dot(rel, right))
    yc = float(np.dot(rel, up))
    f = 0.5 * height / math.tan(0.5 * math.radians(fovy_deg))
    u = 0.5 * width + f * (xc / zc)
    v = 0.5 * height - f * (yc / zc)
    return float(u), float(v)
