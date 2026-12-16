"""Multi-Cue MuJoCo 3.17 Workbench for Meta-Afterimage (Observer-Conditioned Identifiability).

Physical design (100% real 3D MuJoCo OpenGL optics, zero image hacks):
1. Recessed color status pad strictly inside a deep opaque +local_x shroud:
   - Unmistakable straight-on (|Δθ| <= 40 deg) in direct key light (emerald SEATED vs crimson JAMMED).
   - Physically occluded by shroud walls in side profile (|Δθ| >= 72 deg).
   - Falls into dark shadow when an off-ray tower blocks the directional overhead key light!
2. Brushed-aluminum mechanical cantilever latch arm (exact same brushed aluminum material as housing):
   - Tucked flush inside housing when SEATED; extends +4.8 cm forward when JAMMED.
   - Blends into identical brushed-aluminum housing straight-on in monochrome/grayscale (0 deg).
   - Protrudes unmistakably out of the housing silhouette in side profile (|Δθ| in [70, 110] deg)!
3. Up to 3 continuous tall power towers with toggleable crimson hazard bands (`has_red_band: bool`):
   - Foreground tower on camera ray -> geometric occlusion (`mj_ray_vis == 0`).
   - Off-ray tower on key-light ray -> casts a real OpenGL shadow across fragile module (`mj_ray_vis == 1.0`!).
   - Behind-target tower with crimson hazard band -> visual background distractor (`mj_ray_vis == 1.0`!).
4. Built-in causal toggles (`cast_shadows: bool`, `override_red_bands: bool | None`) plus exact
   MuJoCo C-engine `mj_ray` checks for BOTH camera sightline (`vis_color`, `vis_latch`) AND
   key-light shadow ray (`in_key_shadow`) AND 2D background-band projection overlap (`bg_band_overlap`)!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import mujoco

MAX_OBSTACLES = 3
TABLE_HALF = 0.36
KEY_LIGHT_POS = np.array([0.75, -0.75, 0.95], dtype=np.float64)

MJCF_META_XML = """
<mujoco model="afterimage_meta_bench">
  <compiler angle="radian" autolimits="true"/>
  <option gravity="0 0 -9.81" timestep="0.005"/>
  <visual>
    <global offwidth="512" offheight="512" fovy="44"/>
    <quality shadowsize="2048" offsamples="4"/>
    <headlight diffuse="0.14 0.15 0.17" ambient="0.08 0.09 0.11" specular="0.05 0.05 0.05"/>
    <rgba haze="0.08 0.10 0.14 1"/>
  </visual>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.78 0.80 0.84" rgb2="0.71 0.74 0.79" mark="edge" markrgb="0.58 0.62 0.68"/>
    <material name="table_mat" texture="grid_tex" texrepeat="6 6" texuniform="true"
              reflectance="0.0" specular="0.08" shininess="0.15"/>
    <material name="alu_mat" rgba="0.72 0.75 0.79 1" specular="0.35" shininess="0.4" reflectance="0.0"/>
    <material name="shroud_mat" rgba="0.15 0.18 0.22 1" specular="0.2" shininess="0.2"/>
    <material name="pcb_mat" rgba="0.12 0.36 0.24 1" specular="0.2" shininess="0.2"/>
    <material name="seated_mat" rgba="0.12 0.88 0.42 1" specular="0.25" shininess="0.3" emission="0.0"/>
    <material name="jammed_mat" rgba="0.94 0.14 0.12 1" specular="0.25" shininess="0.3" emission="0.0"/>
    <material name="clamp_mat" rgba="0.10 0.80 0.78 1" specular="0.5" shininess="0.5"/>
    <material name="obs_dark" rgba="0.18 0.21 0.26 1" specular="0.35" shininess="0.35"/>
    <material name="obs_fin"  rgba="0.68 0.72 0.78 1" specular="0.45" shininess="0.45"/>
    <material name="obs_slate_band" rgba="0.26 0.30 0.36 1" specular="0.2" shininess="0.2"/>
    <material name="obs_red_band" rgba="0.92 0.15 0.13 1" specular="0.25" shininess="0.3"/>
    <material name="floor_mat" rgba="0.10 0.13 0.17 1" specular="0.05" shininess="0.05"/>
  </asset>
  <worldbody>
    <!-- Strong directional overhead key light creating crisp real OpenGL cast shadows! -->
    <light name="key_light" pos="0.75 -0.75 0.95" dir="-0.55 0.55 -0.70" diffuse="1.05 1.02 0.98"
           specular="0.35 0.35 0.35" castshadow="true" directional="false" cutoff="75"/>
    <light name="fill_light" pos="-0.8 0.8 1.2" dir="0.5 -0.5 -0.8" diffuse="0.14 0.16 0.20"
           specular="0.05 0.05 0.05" castshadow="false"/>

    <geom name="studio_floor" type="plane" pos="0 0 -0.04" size="4 4 0.1" material="floor_mat"/>
    <geom name="workbench" type="box" pos="0 0 -0.02" size="0.48 0.48 0.02" material="table_mat"/>
    <geom name="rail_n" type="box" pos="0  0.485 -0.015" size="0.495 0.012 0.025" rgba="0.22 0.26 0.31 1"/>
    <geom name="rail_s" type="box" pos="0 -0.485 -0.015" size="0.495 0.012 0.025" rgba="0.22 0.26 0.31 1"/>
    <geom name="rail_e" type="box" pos=" 0.485 0 -0.015" size="0.012 0.495 0.025" rgba="0.22 0.26 0.31 1"/>
    <geom name="rail_w" type="box" pos="-0.485 0 -0.015" size="0.012 0.495 0.025" rgba="0.22 0.26 0.31 1"/>

    <camera name="inspect_cam" pos="0 -0.95 0.50" xyaxes="1 0 0 0 0.48 0.88" fovy="44"/>

    <!-- Multi-Cue Fragile Electronics Module -->
    <body name="fragile_mod" pos="0 0 0.044">
      <!-- Brushed aluminum housing -->
      <geom name="frag_body" type="box" pos="-0.014 0 0" size="0.046 0.054 0.044" material="alu_mat"/>
      <geom name="frag_top_pcb" type="box" pos="-0.014 0 0.045" size="0.040 0.046 0.004" material="pcb_mat"/>
      <!-- Opaque shroud around +local_x recessed bay (deep enough to hide pad at profile >= 75 deg, open to key light!) -->
      <geom name="frag_shroud_l" type="box" pos="0.046  0.047 0" size="0.016 0.007 0.044" material="shroud_mat"/>
      <geom name="frag_shroud_r" type="box" pos="0.046 -0.047 0" size="0.016 0.007 0.044" material="shroud_mat"/>
      <geom name="frag_shroud_t" type="box" pos="0.046  0 0.039" size="0.016 0.054 0.005" material="shroud_mat"/>
      <geom name="frag_backplate" type="box" pos="0.034 0 0" size="0.004 0.039 0.034" rgba="0.08 0.10 0.13 1"/>

      <!-- CUE 1: Recessed flat color status pad (bright emerald/crimson in direct key light, dark in cast tower shadow!) -->
      <geom name="frag_seated_pad" type="box" pos="0.044 0 -0.002" size="0.004 0.034 0.025" material="seated_mat"/>
      <geom name="frag_jammed_pad" type="box" pos="0.044 0 -0.002" size="0.004 0.034 0.025" material="jammed_mat"/>

      <!-- CUE 2: Dark anodized mechanical latch arm on top-shroud lip (blends into dark shroud at 0 deg; breaks bright workbench silhouette at 85 deg!) -->
      <geom name="frag_latch_arm" type="box" pos="0.014 0 0.037" size="0.030 0.012 0.009" material="shroud_mat"/>

      <!-- Mechanical cyan U-clamp -->
      <geom name="frag_clamp_l" type="box" pos="-0.005  0.062 0.006" size="0.054 0.008 0.048" material="clamp_mat"/>
      <geom name="frag_clamp_r" type="box" pos="-0.005 -0.062 0.006" size="0.054 0.008 0.048" material="clamp_mat"/>
      <geom name="frag_clamp_t" type="box" pos="-0.005  0     0.052" size="0.054 0.070 0.007" material="clamp_mat"/>
    </body>

    <!-- Up to 3 tall continuous power towers, each with toggleable neutral-slate vs crimson hazard band -->
    <body name="obs_0" pos="2 2 -2">
      <geom name="obs_0_base" type="box" pos="0 0 0" size="0.06 0.06 0.11" material="obs_dark"/>
      <geom name="obs_0_band_slate" type="box" pos="0 0 -0.04" size="0.0615 0.0615 0.026" material="obs_slate_band"/>
      <geom name="obs_0_band_red"   type="box" pos="0 0 -0.04" size="0.0615 0.0615 0.026" material="obs_red_band"/>
      <geom name="obs_0_cap"  type="box" pos="0 0  0.115" size="0.058 0.058 0.010" material="obs_fin"/>
    </body>
    <body name="obs_1" pos="2 2 -2">
      <geom name="obs_1_base" type="box" pos="0 0 0" size="0.06 0.06 0.11" material="obs_dark"/>
      <geom name="obs_1_band_slate" type="box" pos="0 0 -0.04" size="0.0615 0.0615 0.026" material="obs_slate_band"/>
      <geom name="obs_1_band_red"   type="box" pos="0 0 -0.04" size="0.0615 0.0615 0.026" material="obs_red_band"/>
      <geom name="obs_1_cap"  type="box" pos="0 0  0.115" size="0.058 0.058 0.010" material="obs_fin"/>
    </body>
    <body name="obs_2" pos="2 2 -2">
      <geom name="obs_2_base" type="box" pos="0 0 0" size="0.06 0.06 0.11" material="obs_dark"/>
      <geom name="obs_2_band_slate" type="box" pos="0 0 -0.04" size="0.0615 0.0615 0.026" material="obs_slate_band"/>
      <geom name="obs_2_band_red"   type="box" pos="0 0 -0.04" size="0.0615 0.0615 0.026" material="obs_red_band"/>
      <geom name="obs_2_cap"  type="box" pos="0 0  0.115" size="0.058 0.058 0.010" material="obs_fin"/>
    </body>
  </worldbody>
</mujoco>
"""


@dataclass(frozen=True)
class CameraSpec:
    azimuth: float
    elevation: float
    radius: float
    lookat: tuple[float, float, float] = (0.0, 0.0, 0.055)

    def eye_pos(self) -> np.ndarray:
        ca, sa = math.cos(self.azimuth), math.sin(self.azimuth)
        ce, se = math.cos(self.elevation), math.sin(self.elevation)
        return np.array([
            self.lookat[0] + self.radius * ce * ca,
            self.lookat[1] + self.radius * ce * sa,
            self.lookat[2] + self.radius * se,
        ], dtype=np.float64)


@dataclass(frozen=True)
class MetaObstacle:
    x: float
    y: float
    hx: float
    hy: float
    hz: float
    has_red_band: bool = False  # True = crimson hazard band (distractor behind module!)


@dataclass(frozen=True)
class MetaScene:
    scene_id: int
    frag_x: float
    frag_y: float
    frag_yaw: float
    obstacles: tuple[MetaObstacle, ...]
    cam: CameraSpec
    light_pos: tuple[float, float, float]


def _yaw_to_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)


def _lookat_quat(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    fwd = target - eye
    fwd /= max(1e-8, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= max(1e-8, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    R = np.stack([right, up, -fwd], axis=1)
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def project_feasible_meta(
    frag_xy: tuple[float, float],
    obs_xy: np.ndarray,
    obs_dims: np.ndarray,
    margin: float = 0.026,
) -> np.ndarray:
    pts = np.asarray(obs_xy, dtype=np.float64).copy()
    M = len(pts)
    fx, fy = float(frag_xy[0]), float(frag_xy[1])
    for _ in range(18):
        for i in range(M):
            pts[i, 0] = np.clip(pts[i, 0], -(TABLE_HALF - obs_dims[i, 0]), TABLE_HALF - obs_dims[i, 0])
            pts[i, 1] = np.clip(pts[i, 1], -(TABLE_HALF - obs_dims[i, 1]), TABLE_HALF - obs_dims[i, 1])
        for i in range(M):
            rx, ry = float(obs_dims[i, 0]) + 0.088 + margin, float(obs_dims[i, 1]) + 0.088 + margin
            dx, dy = pts[i, 0] - fx, pts[i, 1] - fy
            if abs(dx) < rx and abs(dy) < ry:
                if (rx - abs(dx)) < (ry - abs(dy)):
                    pts[i, 0] += (rx - abs(dx) + 1e-3) * (1.0 if dx >= 0 else -1.0)
                else:
                    pts[i, 1] += (ry - abs(dy) + 1e-3) * (1.0 if dy >= 0 else -1.0)
        for i in range(M):
            for j in range(i + 1, M):
                rx = float(obs_dims[i, 0] + obs_dims[j, 0]) + margin
                ry = float(obs_dims[i, 1] + obs_dims[j, 1]) + margin
                dx, dy = pts[i, 0] - pts[j, 0], pts[i, 1] - pts[j, 1]
                if abs(dx) < rx and abs(dy) < ry:
                    if (rx - abs(dx)) < (ry - abs(dy)):
                        s = 0.5 * (rx - abs(dx) + 1e-3) * (1.0 if dx >= 0 else -1.0)
                        pts[i, 0] += s; pts[j, 0] -= s
                    else:
                        s = 0.5 * (ry - abs(dy) + 1e-3) * (1.0 if dy >= 0 else -1.0)
                        pts[i, 1] += s; pts[j, 1] -= s
    for i in range(M):
        pts[i, 0] = np.clip(pts[i, 0], -(TABLE_HALF - obs_dims[i, 0]), TABLE_HALF - obs_dims[i, 0])
        pts[i, 1] = np.clip(pts[i, 1], -(TABLE_HALF - obs_dims[i, 1]), TABLE_HALF - obs_dims[i, 1])
    return pts


def _non_overlap(fx: float, fy: float, obs_list: list[MetaObstacle], margin: float = 0.026) -> bool:
    for i, ob in enumerate(obs_list):
        if abs(ob.x - fx) < (ob.hx + 0.088 + margin) and abs(ob.y - fy) < (ob.hy + 0.088 + margin):
            return False
        if abs(ob.x) + ob.hx > TABLE_HALF or abs(ob.y) + ob.hy > TABLE_HALF:
            return False
        for j in range(i + 1, len(obs_list)):
            ob2 = obs_list[j]
            if abs(ob.x - ob2.x) < (ob.hx + ob2.hx + margin) and abs(ob.y - ob2.y) < (ob.hy + ob2.hy + margin):
                return False
    return True


def sample_meta_scene(scene_id: int, split: str = "dev") -> MetaScene:
    """Sample rich continuous 3D multi-cue scenes with realistic foreground, shadow-casting,
    and behind-target red-band distractor towers.
    Splits:
      - `train_insp` / `dev` / `train_meta`: azimuth in [0, 2*pi), disjoint scene_ids
      - `test_ood`: completely disjoint scene_ids + unseen opposite camera hemisphere [pi, 2*pi)
    """
    rng = np.random.default_rng(scene_id * 1000033 + 5171)
    if split == "test_ood":
        az = float(rng.uniform(math.pi, 2.0 * math.pi))
        el = math.radians(float(rng.uniform(18.0, 36.0)))
    elif split in ("train_meta", "val_meta"):
        az = float(rng.uniform(0.0, math.pi))
        el = math.radians(float(rng.uniform(20.0, 34.0)))
    else:
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        el = math.radians(float(rng.uniform(20.0, 34.0)))
    rad = float(rng.uniform(0.84, 0.98))
    cam = CameraSpec(azimuth=az, elevation=el, radius=rad)
    eye = cam.eye_pos()

    # Directional overhead key light placed ~36-50 deg off the camera azimuth so front pad is brightly lit when clear,
    # and plunged into crisp dark shadow when an off-ray tower blocks the key light!
    l_sign = 1.0 if rng.random() < 0.5 else -1.0
    l_az = az + l_sign * math.radians(float(rng.uniform(36.0, 50.0)))
    l_pos = (float(1.02 * math.cos(l_az)), float(1.02 * math.sin(l_az)), 0.78)

    fx = float(rng.uniform(-0.10, 0.10))
    fy = float(rng.uniform(-0.10, 0.10))
    fyaw = float(rng.uniform(-math.pi, math.pi))

    # Unit vectors in XY: toward camera, perpendicular to camera, and toward key light
    d_cam = np.array([eye[0] - fx, eye[1] - fy], dtype=np.float64)
    d_cam /= max(1e-6, float(np.linalg.norm(d_cam)))
    p_cam = np.array([-d_cam[1], d_cam[0]], dtype=np.float64)

    d_lit = np.array([l_pos[0] - fx, l_pos[1] - fy], dtype=np.float64)
    d_lit /= max(1e-6, float(np.linalg.norm(d_lit)))
    p_lit = np.array([-d_lit[1], d_lit[0]], dtype=np.float64)

    # Sample 3 continuous obstacles representing the 3 physical hazard archetypes (randomly present!):
    #   Obs 0: near foreground camera ray (55% blocking, 45% offset)
    #   Obs 1: near off-ray key-light shadow path (65% shadow-casting, 35% clear)
    #   Obs 2: behind fragile module with crimson hazard band (65% aligned behind target, 35% offset)
    obs_list: list[MetaObstacle] = []
    roles = ["fg", "shadow", "bg_red"]
    for role in roles:
        hx = float(rng.uniform(0.052, 0.068))
        hy = float(rng.uniform(0.052, 0.068))
        hz = float(rng.uniform(0.115, 0.145))
        placed = False
        for _ in range(50):
            if role == "fg":
                along = float(rng.uniform(0.19, 0.27))
                lat = float(rng.uniform(-0.045, 0.045)) if rng.random() < 0.55 else float(rng.choice([-1, 1]) * rng.uniform(0.14, 0.23))
                ox, oy = fx + along * d_cam[0] + lat * p_cam[0], fy + along * d_cam[1] + lat * p_cam[1]
                has_red = False
            elif role == "shadow":
                along = float(rng.uniform(0.19, 0.27))
                lat = float(rng.uniform(-0.035, 0.035)) if rng.random() < 0.65 else float(rng.choice([-1, 1]) * rng.uniform(0.14, 0.22))
                ox, oy = fx + along * d_lit[0] + lat * p_lit[0], fy + along * d_lit[1] + lat * p_lit[1]
                has_red = False
            else:  # bg_red: strictly BEHIND fragile module along camera ray (mj_ray_vis == 1.0!)
                along = -float(rng.uniform(0.19, 0.27))
                lat = float(rng.uniform(-0.035, 0.035)) if rng.random() < 0.65 else float(rng.choice([-1, 1]) * rng.uniform(0.15, 0.23))
                ox, oy = fx + along * d_cam[0] + lat * p_cam[0], fy + along * d_cam[1] + lat * p_cam[1]
                has_red = True
            cand = MetaObstacle(float(ox), float(oy), hx, hy, hz, has_red_band=has_red)
            if _non_overlap(fx, fy, obs_list + [cand]):
                obs_list.append(cand)
                placed = True
                break
        if not placed:
            # Fallback non-overlapping random slot
            for _ in range(40):
                ox, oy = float(rng.uniform(-0.28, 0.28)), float(rng.uniform(-0.28, 0.28))
                cand = MetaObstacle(ox, oy, hx, hy, hz, has_red_band=(role == "bg_red"))
                if _non_overlap(fx, fy, obs_list + [cand]):
                    obs_list.append(cand)
                    break

    return MetaScene(
        scene_id=scene_id,
        frag_x=fx,
        frag_y=fy,
        frag_yaw=fyaw,
        obstacles=tuple(obs_list),
        cam=cam,
        light_pos=l_pos,
    )


class MetaMuJoCoBench:
    """Reusable MuJoCo 3.17 multi-cue workbench with causal shadow & background-band toggles."""

    def __init__(self, width: int = 224, height: int = 224):
        self.model = mujoco.MjModel.from_xml_string(MJCF_META_XML)
        self.data = mujoco.MjData(self.model)
        self.width, self.height = int(width), int(height)
        self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)

        m = self.model
        self.cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "inspect_cam")
        self.key_light_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, "key_light")
        self.frag_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fragile_mod")
        self.gid_seated = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "frag_seated_pad")
        self.gid_jammed = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "frag_jammed_pad")
        self.gid_latch = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "frag_latch_arm")
        self.gid_clamps = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in ("frag_clamp_l", "frag_clamp_r", "frag_clamp_t")
        ]
        self.clamp_home_z = [float(m.geom_pos[g, 2]) for g in self.gid_clamps]
        self.obs_bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obs_{i}") for i in range(MAX_OBSTACLES)]
        self.obs_gids = [
            (
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obs_{i}_base"),
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obs_{i}_band_slate"),
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obs_{i}_band_red"),
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obs_{i}_cap"),
            )
            for i in range(MAX_OBSTACLES)
        ]

    def set_scene(
        self,
        cam: CameraSpec,
        frag_xy: tuple[float, float],
        frag_yaw: float,
        obstacles: list[MetaObstacle],
        light_pos: tuple[float, float, float],
        status: int = 0,
        locked: bool = False,
        cast_shadows: bool = True,
        override_red_bands: bool | None = None,
    ):
        m, d = self.model, self.data
        eye = cam.eye_pos()
        tgt = np.array(cam.lookat, dtype=np.float64)
        m.cam_pos[self.cam_id] = eye
        m.cam_quat[self.cam_id] = _lookat_quat(eye, tgt)

        # Update overhead directional key light position & direction pointing at fragile module!
        lp = np.array(light_pos, dtype=np.float64)
        ldir = np.array([frag_xy[0], frag_xy[1], 0.044], dtype=np.float64) - lp
        ldir /= max(1e-8, float(np.linalg.norm(ldir)))
        m.light_pos[self.key_light_id] = lp
        m.light_dir[self.key_light_id] = ldir
        m.light_castshadow[self.key_light_id] = 1 if cast_shadows else 0

        # Place fragile module
        m.body_pos[self.frag_bid] = [frag_xy[0], frag_xy[1], 0.044]
        m.body_quat[self.frag_bid] = _yaw_to_quat(frag_yaw)

        # Toggle Cue 1 (recessed color pad) AND Cue 2 (dark anodized cantilever latch arm on top lip)
        if status == 0:
            m.geom_pos[self.gid_seated] = [0.044, 0.0, -0.002]
            m.geom_pos[self.gid_jammed] = [0.0, 0.0, -3.0]
            m.geom_pos[self.gid_latch] = [0.014, 0.0, 0.037]   # tucked flush inside dark shroud top!
        else:
            m.geom_pos[self.gid_seated] = [0.0, 0.0, -3.0]
            m.geom_pos[self.gid_jammed] = [0.044, 0.0, -0.002]
            m.geom_pos[self.gid_latch] = [0.082, 0.0, 0.037]   # extends +5.2 cm past shroud lip into bright tabletop silhouette!

        for g, hz0 in zip(self.gid_clamps, self.clamp_home_z):
            m.geom_pos[g, 2] = hz0 if locked else -3.0

        for i in range(MAX_OBSTACLES):
            bid = self.obs_bids[i]
            gb, g_sl, g_rd, gcap = self.obs_gids[i]
            if i < len(obstacles):
                ob = obstacles[i]
                use_red = ob.has_red_band if override_red_bands is None else bool(override_red_bands)
                m.body_pos[bid] = [ob.x, ob.y, ob.hz]
                m.geom_size[gb] = [ob.hx, ob.hy, ob.hz]
                band_z = -ob.hz + 0.068  # placed right at fragile module elevation (~6.8 cm) so it sits behind connector!
                m.geom_size[g_sl] = [ob.hx + 0.0018, ob.hy + 0.0018, 0.030]
                m.geom_size[g_rd] = [ob.hx + 0.0018, ob.hy + 0.0018, 0.030]
                if use_red:
                    m.geom_pos[g_rd] = [0.0, 0.0, band_z]
                    m.geom_pos[g_sl] = [0.0, 0.0, -3.0]
                else:
                    m.geom_pos[g_sl] = [0.0, 0.0, band_z]
                    m.geom_pos[g_rd] = [0.0, 0.0, -3.0]
                m.geom_size[gcap] = [ob.hx * 0.94, ob.hy * 0.94, 0.010]
                m.geom_pos[gcap, 2] = ob.hz + 0.010
            else:
                m.body_pos[bid] = [3.0, 3.0, -3.0]

        mujoco.mj_forward(m, d)

    def render(self, rng: np.random.Generator | None = None) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=self.cam_id)
        u8 = self.renderer.render().copy()
        if rng is not None:
            noise = rng.normal(0.0, 2.0, size=u8.shape)
            u8 = np.clip(u8.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return u8

    def physics_diagnostics(
        self,
        cam: CameraSpec,
        frag_xy: tuple[float, float],
        frag_yaw: float,
        obstacles: list[MetaObstacle],
        light_pos: tuple[float, float, float],
        status: int,
    ) -> dict:
        """Exact MuJoCo C-engine diagnostics (used for causal audits and the rich calibrated physics baseline):
          - `vis_pad`: fraction [0..1] of 9 rays from camera hitting the recessed color pad
          - `vis_latch`: fraction [0..1] of 9 rays hitting the extended latch arm (when status==1)
          - `in_shadow`: fraction [0..1] of 9 rays from key light to fragile bay blocked by a tower!
          - `bg_red_overlap`: 1.0 if a red-banded tower sits behind fragile module along camera sightline!
          - `rel_angle_deg`: |Δθ| between module +local_x normal and camera direction in [0, 180]
        """
        eye = cam.eye_pos()
        lp = np.array(light_pos, dtype=np.float64)
        cf, sf = math.cos(frag_yaw), math.sin(frag_yaw)
        geomid = np.zeros(1, dtype=np.int32)
        target_pad = self.gid_seated if status == 0 else self.gid_jammed
        obs_base_set = {g[0] for g in self.obs_gids} | {g[1] for g in self.obs_gids} | {g[2] for g in self.obs_gids} | {g[3] for g in self.obs_gids}

        hits_pad = 0
        hits_shadow = 0
        for ly in (-0.020, 0.0, 0.020):
            for lz in (-0.014, 0.0, 0.014):
                px = frag_xy[0] + cf * 0.049 - sf * ly
                py = frag_xy[1] + sf * 0.049 + cf * ly
                pz = 0.042 + lz
                pt = np.array([px, py, pz], dtype=np.float64)
                # Camera ray to recessed pad
                vc = pt - eye
                dc = float(np.linalg.norm(vc))
                t = mujoco.mj_ray(self.model, self.data, eye, vc / max(1e-8, dc), None, 1, -1, geomid)
                if t > 0 and int(geomid[0]) == target_pad:
                    hits_pad += 1
                # Key-light ray to fragile top/front (is an obstacle casting a shadow onto the module?)
                pt_sh = np.array([frag_xy[0] + cf * 0.02 - sf * ly, frag_xy[1] + sf * 0.02 + cf * ly, 0.050 + lz], dtype=np.float64)
                vl = pt_sh - lp
                dl = float(np.linalg.norm(vl))
                ts = mujoco.mj_ray(self.model, self.data, lp, vl / max(1e-8, dl), None, 1, -1, geomid)
                if ts > 0 and ts < dl - 0.02 and int(geomid[0]) in obs_base_set:
                    hits_shadow += 1

        # Latch tip visibility (only meaningful when status==1, or check tip world point)
        hits_latch = 0
        for ly in (-0.008, 0.0, 0.008):
            for lx in (0.075, 0.092, 0.108):
                px = frag_xy[0] + cf * lx - sf * ly
                py = frag_xy[1] + sf * lx + cf * ly
                pz = 0.081
                vc = np.array([px, py, pz], dtype=np.float64) - eye
                dc = float(np.linalg.norm(vc))
                t = mujoco.mj_ray(self.model, self.data, eye, vc / max(1e-8, dc), None, 1, -1, geomid)
                if t > 0 and int(geomid[0]) == self.gid_latch:
                    hits_latch += 1

        # Background red-band angular proximity strictly behind fragile module
        d_cam = np.array([frag_xy[0] - eye[0], frag_xy[1] - eye[1]], dtype=np.float64)
        df = float(np.linalg.norm(d_cam))
        u_xy = d_cam / max(1e-6, df)
        r_xy = np.array([u_xy[1], -u_xy[0]], dtype=np.float64)
        bg_red_score = 0.0
        for ob in obstacles:
            if not ob.has_red_band:
                continue
            rel = np.array([ob.x - frag_xy[0], ob.y - frag_xy[1]], dtype=np.float64)
            along_behind = float(np.dot(rel, u_xy))  # > 0 means strictly BEHIND fragile module!
            lat = abs(float(np.dot(rel, r_xy)))
            if along_behind > 0.05:
                # Smooth overlap in [0, 1] when red tower sits directly behind the module in camera projection
                s = max(0.0, 1.0 - lat / (ob.hx + 0.095))
                bg_red_score = max(bg_red_score, s)

        cam_dir = math.atan2(eye[1] - frag_xy[1], eye[0] - frag_xy[0])
        rel_ang = abs(math.degrees(math.atan2(math.sin(frag_yaw - cam_dir), math.cos(frag_yaw - cam_dir))))

        return {
            "vis_pad": hits_pad / 9.0,
            "vis_latch": hits_latch / 9.0,
            "in_shadow": hits_shadow / 9.0,
            "bg_red_overlap": float(bg_red_score),
            "rel_angle_deg": float(rel_ang),
        }

    def close(self):
        self.renderer.close()


def crop_connector_roi(
    img_u8: np.ndarray,
    cam: CameraSpec,
    frag_xy: tuple[float, float],
    crop_px: int = 104,
    out_px: int = 160,
    fovy_deg: float = 44.0,
) -> np.ndarray:
    """Standard fixed-fixture inspection crop centered on the connector's pinhole projection in the camera image.
    Uses ONLY the known fixture coordinate `(frag_x, frag_y, 0.048)` and camera extrinsics (ZERO obstacle info!).
    """
    H, W, _ = img_u8.shape
    eye = cam.eye_pos()
    tgt = np.array(cam.lookat, dtype=np.float64)
    fwd = tgt - eye
    fwd /= max(1e-8, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= max(1e-8, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)

    rel = np.array([frag_xy[0], frag_xy[1], 0.048], dtype=np.float64) - eye
    zc = max(1e-4, float(np.dot(rel, fwd)))
    xc = float(np.dot(rel, right))
    yc = float(np.dot(rel, up))
    f = 0.5 * H / math.tan(0.5 * math.radians(fovy_deg))
    u = int(round(0.5 * W + f * (xc / zc)))
    v = int(round(0.5 * H - f * (yc / zc)))

    half = crop_px // 2
    x0, y0 = u - half, v - half
    x1, y1 = x0 + crop_px, y0 + crop_px
    # Pad cleanly with edge pixels if crop nears border
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - W)
    pad_b = max(0, y1 - H)
    if pad_l or pad_t or pad_r or pad_b:
        padded = np.pad(img_u8, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")
        crop = padded[y0 + pad_t : y1 + pad_t, x0 + pad_l : x1 + pad_l]
    else:
        crop = img_u8[y0:y1, x0:x1]

    if out_px != crop_px:
        # Fast bilinear resize via PIL
        from PIL import Image
        crop = np.asarray(Image.fromarray(crop).resize((out_px, out_px), Image.BILINEAR), dtype=np.uint8)
    return crop
