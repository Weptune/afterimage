"""Meta-Afterimage: In-Context Observer-Conditioned SE(3) Differentiable Identifiability Field.

Architecture & Protocol:
- Trains strictly on the 7 TRAIN inspectors and front-hemisphere scenes ([0°, 180°)).
- Holds out 5 WHOLE UNSEEN INSPECTORS (including unseen architectures & independently trained
  MobileNetV3/ShuffleNetV2) AND 80 completely fresh unseen opposite-hemisphere scenes ([180°, 360°)).
- Evaluates EVERY method on the exact same:
    * Training evidence (7 train inspectors only)
    * Calibration probe budget K in {0, 4, 8, 16} (1 probe = 1 known seated/jammed calibration pair,
      cost C_probe = $0.40; compares Fixed vs Active info-maximizing probe selection)
    * Shared 32-candidate placement bank + common recovery rule (ship on 0, rework on 1 or 2)
- Strong competitors included head-to-head:
    1. Universal-Best (K=0)
    2. Calibrated-Rays-Only (10-bin ray-count lookup table, privileged mj_ray)
    3. Calibrated-Rich-Physics (MAP-shrunk multinomial logistic predictor over angle, vis_pad,
       vis_latch, in_shadow, bg_red_overlap, and interactions — privileged mj_ray!)
    4. NN-Select (picks single best-matching training inspector by probe log-likelihood)
    5. Bayes-Mix-Train (exact Bayesian posterior mixture over the 7 training inspectors)
    6. Meta-Afterimage Fixed Probes (ours, 3 frozen seeds, zero raytracing at test time)
    7. Meta-Afterimage Active Probes (ours + greedy JS-divergence active probe selection)
    8. Meta-Afterimage Continuous Gradient MPC (ours, continuous Adam optimization, zero bank!)
    9. Oracle-Known-Inspector (separate select vs eval renders upper bound on shared bank)
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from mujoco_afterimage.env_meta_mj import (
    MAX_OBSTACLES,
    TABLE_HALF,
    MetaMuJoCoBench,
    MetaObstacle,
    MetaScene,
    crop_connector_roi,
    project_feasible_meta,
    sample_meta_scene,
)
from mujoco_afterimage.inspector_zoo import (
    INSPECTOR_ZOO,
    TAU_READABLE,
    ZOO_BY_NAME,
    query_inspector,
    train_or_load_zoo,
)
from mujoco_afterimage.opportunity_audit import (
    C_CHECK,
    C_DEFECT,
    C_LOCK,
    C_MOVE,
    C_REWORK,
    C_ROT,
    PI_JAM,
    motion_cost,
    score_candidate_from_reps,
    wrap_angle,
)

C_PROBE = 2.0 * C_CHECK  # $0.40 per paired calibration probe (1 seated + 1 jammed read)
SEEDS = [9101, 9102, 9103]
RUN_DIR = Path("runs/meta-afterimage")
EV_DIR = Path("docs/evidence/meta-afterimage")

TRAIN_INSPECTORS = [sp for sp in INSPECTOR_ZOO if sp.split == "train"]
TEST_INSPECTORS = [sp for sp in INSPECTOR_ZOO if sp.split == "test"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> dict:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 4),
        "n_units": int(len(diff)),
    }


def build_meta_candidate_bank(scene: MetaScene) -> list[dict]:
    """Shared bank of 32 continuous placements per scene (includes 0°, 45°, 60°, +85°, -85° + nominal + clamp)."""
    eye = scene.cam.eye_pos()
    cam_dir = math.atan2(eye[1] - scene.frag_y, eye[0] - scene.frag_x)
    d_cam = np.array([eye[0] - scene.frag_x, eye[1] - scene.frag_y], dtype=np.float64)
    d_cam /= max(1e-6, float(np.linalg.norm(d_cam)))
    p_cam = np.array([-d_cam[1], d_cam[0]], dtype=np.float64)

    d_lit = np.array([scene.light_pos[0] - scene.frag_x, scene.light_pos[1] - scene.frag_y], dtype=np.float64)
    d_lit /= max(1e-6, float(np.linalg.norm(d_lit)))
    p_lit = np.array([-d_lit[1], d_lit[0]], dtype=np.float64)

    M = len(scene.obstacles)
    nom_xy = np.array([[o.x, o.y] for o in scene.obstacles], dtype=np.float64)
    dims = np.array([[o.hx, o.hy, o.hz] for o in scene.obstacles], dtype=np.float64)

    def _slide(xy_in: np.ndarray, idx: int, axis_p: np.ndarray, target_lat: float) -> np.ndarray:
        xy = xy_in.copy()
        if idx >= M:
            return xy
        rel = xy[idx] - np.array([scene.frag_x, scene.frag_y])
        lat = float(np.dot(rel, axis_p))
        sgn = 1.0 if lat >= 0.0 else -1.0
        if abs(lat) < target_lat:
            xy[idx] = xy[idx] + sgn * (target_lat - abs(lat)) * axis_p
        return xy

    obs_modes = [
        ("nom_obs", nom_xy.copy()),
        ("clear_fg", project_feasible_meta((scene.frag_x, scene.frag_y), _slide(nom_xy, 0, p_cam, 0.17), dims)),
        ("clear_sh", project_feasible_meta((scene.frag_x, scene.frag_y), _slide(nom_xy, 1, p_lit, 0.17), dims)),
        ("clear_bg", project_feasible_meta((scene.frag_x, scene.frag_y), _slide(nom_xy, 2, p_cam, 0.19), dims)),
        ("clear_fg_sh", project_feasible_meta((scene.frag_x, scene.frag_y), _slide(_slide(nom_xy, 0, p_cam, 0.17), 1, p_lit, 0.17), dims)),
        ("clear_all", project_feasible_meta((scene.frag_x, scene.frag_y), _slide(_slide(_slide(nom_xy, 0, p_cam, 0.17), 1, p_lit, 0.17), 2, p_cam, 0.19), dims)),
    ]

    cands = [{
        "tag": "nominal", "yaw_deg": -1, "obs_mode": "nom_obs",
        "use_clamp": False, "frag_yaw": scene.frag_yaw, "obs_xy": nom_xy.copy(), "motion_cost": 0.0,
    }]
    for y_deg in (0, 45, 60, 85, -85):
        yaw = wrap_angle(cam_dir + math.radians(y_deg))
        for om_name, oxy in obs_modes:
            cands.append({
                "tag": f"y{y_deg}_{om_name}",
                "yaw_deg": y_deg,
                "obs_mode": om_name,
                "use_clamp": False,
                "frag_yaw": yaw,
                "obs_xy": oxy.copy(),
                "motion_cost": motion_cost(scene.frag_yaw, yaw, nom_xy, oxy),
            })
    cands.append({
        "tag": "clamp", "yaw_deg": -1, "obs_mode": "clamp",
        "use_clamp": True, "frag_yaw": scene.frag_yaw, "obs_xy": nom_xy.copy(), "motion_cost": 0.0,
    })
    return cands  # 1 + 5*6 + 1 = 32 exact shared candidates!


def compute_meta_se3_features(
    frag_xy: torch.Tensor,    # (B, 2)
    frag_yaw: torch.Tensor,   # (B,)
    obs_xy: torch.Tensor,     # (B, K, 2)
    obs_dims: torch.Tensor,   # (B, K, 3)
    obs_red: torch.Tensor,    # (B, K) 1.0 if red band, 0.0 if slate
    cam_eye: torch.Tensor,    # (B, 3)
    light_pos: torch.Tensor,  # (B, 3)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable SE(3) Camera-Ray + Key-Light-Ray features (ZERO azimuth, ZERO raytracing!)."""
    B, K, _ = obs_xy.shape
    fz = torch.full((B, 1), 0.044, device=frag_xy.device, dtype=frag_xy.dtype)
    frag_3d = torch.cat([frag_xy, fz], dim=-1)
    world_z = torch.tensor([0.0, 0.0, 1.0], device=frag_xy.device, dtype=frag_xy.dtype).view(1, 3).expand(B, 3)

    def _ray_basis(src: torch.Tensor):
        ray = frag_3d - src
        dist = torch.norm(ray, dim=-1, keepdim=True).clamp(min=1e-4)
        u = ray / dist
        r = torch.cross(u, world_z, dim=-1)
        r = r / torch.norm(r, dim=-1, keepdim=True).clamp(min=1e-4)
        v = torch.cross(r, u, dim=-1)
        return u, r, v, dist

    uc, rc, vc, dc = _ray_basis(cam_eye)
    ul, rl, vl, dl = _ray_basis(light_pos)

    # Fragile relative facing to camera & key light
    d_cxy = cam_eye[:, :2] - frag_xy
    d_cxy = d_cxy / torch.norm(d_cxy, dim=-1, keepdim=True).clamp(min=1e-4)
    d_lxy = light_pos[:, :2] - frag_xy
    d_lxy = d_lxy / torch.norm(d_lxy, dim=-1, keepdim=True).clamp(min=1e-4)
    nf_x, nf_y = torch.cos(frag_yaw), torch.sin(frag_yaw)
    cos_c = nf_x * d_cxy[:, 0] + nf_y * d_cxy[:, 1]
    sin_c = nf_x * d_cxy[:, 1] - nf_y * d_cxy[:, 0]
    cos_l = nf_x * d_lxy[:, 0] + nf_y * d_lxy[:, 1]
    sin_l = nf_x * d_lxy[:, 1] - nf_y * d_lxy[:, 0]
    sin_el = (cam_eye[:, 2:3] - fz) / dc

    z_frag = torch.cat([
        cos_c.unsqueeze(-1), sin_c.unsqueeze(-1), torch.abs(sin_c).unsqueeze(-1),
        dc, sin_el, cos_l.unsqueeze(-1), sin_l.unsqueeze(-1), dl,
    ], dim=-1)  # (B, 8)

    hx, hy, hz = obs_dims[..., 0], obs_dims[..., 1], obs_dims[..., 2]
    obs_mid = torch.cat([obs_xy, hz.unsqueeze(-1)], dim=-1)
    obs_top = torch.cat([obs_xy, (2.0 * hz + 0.02).unsqueeze(-1)], dim=-1)

    # Camera-ray coordinates for each obstacle
    rel_c = obs_mid - cam_eye.unsqueeze(1)
    rel_ct = obs_top - cam_eye.unsqueeze(1)
    sc_k = (rel_c * uc.unsqueeze(1)).sum(dim=-1)
    rho_c = sc_k / dc
    lc_k = (rel_c * rc.unsqueeze(1)).sum(dim=-1)
    vc_mid = (rel_c * vc.unsqueeze(1)).sum(dim=-1)
    vc_top = (rel_ct * vc.unsqueeze(1)).sum(dim=-1)
    ang_lc = lc_k / sc_k.clamp(min=0.15)
    behind_c = torch.sigmoid(10.0 * (rho_c - 1.02))
    infront_c = torch.sigmoid(10.0 * (0.98 - rho_c)) * torch.sigmoid(10.0 * (rho_c - 0.05))

    # Key-light-ray coordinates for each obstacle (for real cast-shadow prediction & gradients!)
    rel_l = obs_mid - light_pos.unsqueeze(1)
    rel_lt = obs_top - light_pos.unsqueeze(1)
    sl_k = (rel_l * ul.unsqueeze(1)).sum(dim=-1)
    rho_l = sl_k / dl
    ll_k = (rel_l * rl.unsqueeze(1)).sum(dim=-1)
    vl_top = (rel_lt * vl.unsqueeze(1)).sum(dim=-1)
    infront_l = torch.sigmoid(10.0 * (0.98 - rho_l)) * torch.sigmoid(10.0 * (rho_l - 0.05))

    r_perp = torch.sqrt((hx * rc[:, 0:1]) ** 2 + (hy * rc[:, 1:2]) ** 2 + 1e-6)
    dist_xy = torch.sqrt(((obs_xy - frag_xy.unsqueeze(1)) ** 2).sum(dim=-1) + 1e-6)

    z_obs = torch.stack([
        rho_c, lc_k, vc_mid, vc_top, ang_lc, behind_c, infront_c,
        rho_l, ll_k, vl_top, infront_l,
        r_perp, hz, dist_xy, obs_red, obs_red * behind_c,
    ], dim=-1)  # (B, K, 16)
    return z_frag, z_obs


class SceneEncoderSE3(nn.Module):
    """Shared permutation-invariant SE(3) scene encoder mapping (frag, obs, cam, light) -> h_scene in R^96."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.obs_enc = nn.Sequential(
            nn.Linear(16, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.attn = nn.Sequential(
            nn.Linear(hidden + 8, 32), nn.SiLU(), nn.Linear(32, 1),
        )
        self.proj = nn.Sequential(
            nn.Linear(8 + 2 * hidden, 96), nn.SiLU(),
            nn.Linear(96, 96), nn.SiLU(),
        )

    def forward(self, fxy, fyaw, oxy, odim, omask, ored, ceye, lpos) -> torch.Tensor:
        zf, zo = compute_meta_se3_features(fxy, fyaw, oxy, odim, ored, ceye, lpos)
        h = self.obs_enc(zo)
        zf_e = zf.unsqueeze(1).expand(-1, h.size(1), -1)
        al = self.attn(torch.cat([h, zf_e], dim=-1)).squeeze(-1)
        al = al.masked_fill(omask < 0.5, -1e4)
        aw = torch.softmax(al, dim=-1).unsqueeze(-1)
        h_att = (h * aw).sum(dim=1)
        h_max = torch.logsumexp(h.masked_fill(omask.unsqueeze(-1) < 0.5, -1e4) * 3.0, dim=1) / 3.0
        return self.proj(torch.cat([zf, h_att, h_max], dim=-1))


class SingleInspectorFieldSE3(nn.Module):
    """Standalone SE(3) field for a single training inspector (used by NN-Select & Bayes-Mix-Train)."""

    def __init__(self):
        super().__init__()
        self.enc = SceneEncoderSE3(hidden=64)
        self.head = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 6))

    def forward_logits(self, fxy, fyaw, oxy, odim, omask, ored, ceye, lpos) -> torch.Tensor:
        return self.head(self.enc(fxy, fyaw, oxy, odim, omask, ored, ceye, lpos)).view(-1, 2, 3)

    def forward(self, fxy, fyaw, oxy, odim, omask, ored, ceye, lpos) -> torch.Tensor:
        return torch.softmax(self.forward_logits(fxy, fyaw, oxy, odim, omask, ored, ceye, lpos), dim=-1)


class MetaAfterimageField(nn.Module):
    """In-Context Observer-Conditioned SE(3) Differentiable Identifiability Field.
    Encodes K calibration probe pairs [(scene_j, r_j^0, r_j^1)] -> observer latent z_obs in R^32,
    then predicts 2x3 check channel M_hat(q | z_obs) via FiLM modulation (100% differentiable in q!).
    At K=0, z_obs = 0 recovers the exact unadapted training-inspector prior!
    """

    def __init__(self, z_dim: int = 32):
        super().__init__()
        self.z_dim = z_dim
        self.scene_enc = SceneEncoderSE3(hidden=64)
        # Context probe encoder: [h_scene (96), r0_oh (3), r1_oh (3)] -> token (64)
        self.probe_enc = nn.Sequential(
            nn.Linear(96 + 6, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
        )
        # Map pooled probe summary (mean + max = 128) + log(1+K)/3 -> z_obs (32)
        self.z_head = nn.Sequential(
            nn.Linear(128 + 1, 64), nn.SiLU(),
            nn.Linear(64, z_dim),
        )
        # FiLM modulation of query h_scene (96) conditioned on z_obs (32)
        self.film = nn.Sequential(
            nn.Linear(z_dim, 96), nn.SiLU(),
            nn.Linear(96, 192),  # gamma (96) + beta (96)
        )
        self.head = nn.Sequential(
            nn.Linear(96 + z_dim, 96), nn.SiLU(),
            nn.Linear(96, 64), nn.SiLU(),
            nn.Linear(64, 6),
        )

    def encode_observer(self, h_probes: torch.Tensor, probe_reps: torch.Tensor, probe_mask: torch.Tensor) -> torch.Tensor:
        """
        h_probes:   (B, P, 96) encoded probe scenes
        probe_reps: (B, P, 2)  int in {0, 1, 2} or float one-hot (B, P, 6)
        probe_mask: (B, P)     1.0 active probe, 0.0 padded
        """
        B, P, _ = h_probes.shape
        if probe_reps.dim() == 3 and probe_reps.size(-1) == 2:
            r0 = F.one_hot(probe_reps[..., 0].long().clamp(0, 2), 3).float()
            r1 = F.one_hot(probe_reps[..., 1].long().clamp(0, 2), 3).float()
            rep_f = torch.cat([r0, r1], dim=-1)
        else:
            rep_f = probe_reps.float()

        tok = self.probe_enc(torch.cat([h_probes, rep_f], dim=-1))  # (B, P, 64)
        m = probe_mask.unsqueeze(-1)  # (B, P, 1)
        cnt = m.sum(dim=1).clamp(min=1.0)
        has_any = (m.sum(dim=1) > 0.5).float()
        mean_p = (tok * m).sum(dim=1) / cnt
        max_p = torch.where(has_any > 0.5, tok.masked_fill(m < 0.5, -1e4).max(dim=1).values, torch.zeros_like(mean_p))
        k_feat = torch.log1p(m.sum(dim=1)) / 3.0
        z = self.z_head(torch.cat([mean_p, max_p, k_feat], dim=-1))
        return z * has_any  # exact zero latent when K = 0!

    def predict_from_h_and_z(self, h_query: torch.Tensor, z_obs: torch.Tensor) -> torch.Tensor:
        gb = self.film(z_obs)
        gamma, beta = gb[..., :96], gb[..., 96:]
        h_mod = h_query * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        return self.head(torch.cat([h_mod, z_obs], dim=-1)).view(-1, 2, 3)

    def forward_logits(self, fxy, fyaw, oxy, odim, omask, ored, ceye, lpos, z_obs: torch.Tensor) -> torch.Tensor:
        hq = self.scene_enc(fxy, fyaw, oxy, odim, omask, ored, ceye, lpos)
        return self.predict_from_h_and_z(hq, z_obs)

    def forward(self, fxy, fyaw, oxy, odim, omask, ored, ceye, lpos, z_obs: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward_logits(fxy, fyaw, oxy, odim, omask, ored, ceye, lpos, z_obs), dim=-1)


def expected_cost_from_channel_np(M_2x3: np.ndarray, motion_c: float, use_clamp: bool) -> float:
    """Common recovery rule expected cost: ship on 0 (SEATED), rework on 1 or 2!"""
    if use_clamp:
        return C_LOCK
    # P(rework | s=0) = 1 - M[0, 0]; P(miss_jam | s=1) = M[1, 0]
    p_rew = 1.0 - float(M_2x3[0, 0])
    p_miss = float(M_2x3[1, 0])
    return float(motion_c + C_CHECK + (1.0 - PI_JAM) * p_rew * C_REWORK + PI_JAM * p_miss * C_DEFECT)


def extract_rich_phys_vec(diag0: dict, diag1: dict) -> np.ndarray:
    """Rich privileged physics feature vector for `Calibrated-Rich-Physics` baseline:
    [1, vis_pad0, vis_pad1, vis_latch1, cos(Δθ), |sin(Δθ)|, in_shadow, bg_red,
     vis_pad0*(1-in_shadow), vis_pad1*(1-in_shadow), vis_pad0*(1-bg_red), vis_latch1*|sin(Δθ)|]."""
    rad = math.radians(diag0["rel_angle_deg"])
    c_a, s_a = math.cos(rad), abs(math.sin(rad))
    vp0, vp1 = diag0["vis_pad"], diag1["vis_pad"]
    vl1 = diag1["vis_latch"]
    sh = diag0["in_shadow"]
    bg = diag0["bg_red_overlap"]
    return np.array([
        1.0, vp0, vp1, vl1, c_a, s_a, sh, bg,
        vp0 * (1.0 - sh), vp1 * (1.0 - sh), vp0 * (1.0 - bg), vl1 * s_a,
    ], dtype=np.float32)


def pack_config_arrays(sc: MetaScene, yaw: float, obs_list: list[MetaObstacle]) -> dict[str, np.ndarray]:
    M = len(obs_list)
    oxy = np.zeros((MAX_OBSTACLES, 2), dtype=np.float32)
    odim = np.zeros((MAX_OBSTACLES, 3), dtype=np.float32)
    omask = np.zeros((MAX_OBSTACLES,), dtype=np.float32)
    ored = np.zeros((MAX_OBSTACLES,), dtype=np.float32)
    for k, o in enumerate(obs_list):
        oxy[k] = [o.x, o.y]
        odim[k] = [o.hx, o.hy, o.hz]
        omask[k] = 1.0
        ored[k] = 1.0 if o.has_red_band else 0.0
    return {
        "frag_xy": np.array([sc.frag_x, sc.frag_y], dtype=np.float32),
        "frag_yaw": np.float32(yaw),
        "obs_xy": oxy,
        "obs_dims": odim,
        "obs_mask": omask,
        "obs_red": ored,
        "cam_eye": sc.cam.eye_pos().astype(np.float32),
        "light_pos": np.array(sc.light_pos, dtype=np.float32),
    }


def collect_meta_rollouts(
    bench: MetaMuJoCoBench,
    zoo: dict,
    inspectors: list,
    device: torch.device,
    split: str,
    seed_start: int,
    n_configs: int,
    cache_path: Path,
) -> dict[str, np.ndarray]:
    """Collect diverse physical configurations, exact physics diagnostics, and ALL inspector reports."""
    if cache_path.exists():
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    t0 = time.time()
    rng = np.random.default_rng(seed_start * 19 + 31)
    frag_xy = np.zeros((n_configs, 2), dtype=np.float32)
    frag_yaw = np.zeros((n_configs,), dtype=np.float32)
    obs_xy = np.zeros((n_configs, MAX_OBSTACLES, 2), dtype=np.float32)
    obs_dims = np.zeros((n_configs, MAX_OBSTACLES, 3), dtype=np.float32)
    obs_mask = np.zeros((n_configs, MAX_OBSTACLES), dtype=np.float32)
    obs_red = np.zeros((n_configs, MAX_OBSTACLES), dtype=np.float32)
    cam_eye = np.zeros((n_configs, 3), dtype=np.float32)
    light_pos = np.zeros((n_configs, 3), dtype=np.float32)
    phys_feat = np.zeros((n_configs, 12), dtype=np.float32)
    vis_bins = np.zeros((n_configs, 2), dtype=np.int64)  # 0..9 ray hits for s=0, s=1
    reps = np.zeros((len(inspectors), n_configs, 2), dtype=np.int64)

    imgs_buf = []
    idx_buf = []

    def _flush():
        if not imgs_buf:
            return
        arr = np.stack(imgs_buf, axis=0)
        for ii, sp in enumerate(inspectors):
            _, r = query_inspector(zoo[sp.name], sp, arr, device)
            for k_i, (ci, st) in enumerate(idx_buf):
                reps[ii, ci, st] = int(r[k_i])
        imgs_buf.clear()
        idx_buf.clear()

    for i in range(n_configs):
        sc = sample_meta_scene(seed_start + i, split=split)
        eye = sc.cam.eye_pos()
        cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
        # Diverse angles spanning straight-on (0..35), oblique (40..65), profile (75..105), away (120..180)
        u = rng.random()
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        if u < 0.35:
            yaw = wrap_angle(cam_dir + sgn * math.radians(float(rng.uniform(0.0, 32.0))))
        elif u < 0.55:
            yaw = wrap_angle(cam_dir + sgn * math.radians(float(rng.uniform(35.0, 65.0))))
        elif u < 0.85:
            yaw = wrap_angle(cam_dir + sgn * math.radians(float(rng.uniform(72.0, 108.0))))
        else:
            yaw = wrap_angle(cam_dir + sgn * math.radians(float(rng.uniform(115.0, 180.0))))

        # Diverse obstacle placements (nominal / clear fg / clear shadow / clear bg / random perturbation)
        bank = build_meta_candidate_bank(sc)
        c_pick = bank[int(rng.integers(0, len(bank) - 1))]  # any non-clamp placement
        xy = c_pick["obs_xy"] + rng.normal(0.0, 0.025, size=c_pick["obs_xy"].shape)
        dims = np.array([[o.hx, o.hy, o.hz] for o in sc.obstacles])
        xy = project_feasible_meta((sc.frag_x, sc.frag_y), xy, dims)
        obs_list = [
            MetaObstacle(float(xy[k, 0]), float(xy[k, 1]), sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band)
            for k in range(len(sc.obstacles))
        ]
        packed = pack_config_arrays(sc, yaw, obs_list)
        frag_xy[i] = packed["frag_xy"]; frag_yaw[i] = packed["frag_yaw"]
        obs_xy[i] = packed["obs_xy"]; obs_dims[i] = packed["obs_dims"]
        obs_mask[i] = packed["obs_mask"]; obs_red[i] = packed["obs_red"]
        cam_eye[i] = packed["cam_eye"]; light_pos[i] = packed["light_pos"]

        diags = []
        for st in (0, 1):
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), yaw, obs_list, sc.light_pos, status=st, cast_shadows=True)
            dg = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), yaw, obs_list, sc.light_pos, status=st)
            diags.append(dg)
            vis_bins[i, st] = int(round(dg["vis_pad"] * 9.0))
            imgs_buf.append(crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y)))
            idx_buf.append((i, st))
        phys_feat[i] = extract_rich_phys_vec(diags[0], diags[1])
        if len(imgs_buf) >= 256:
            _flush()
    _flush()

    data = {
        "frag_xy": frag_xy, "frag_yaw": frag_yaw, "obs_xy": obs_xy, "obs_dims": obs_dims,
        "obs_mask": obs_mask, "obs_red": obs_red, "cam_eye": cam_eye, "light_pos": light_pos,
        "phys_feat": phys_feat, "vis_bins": vis_bins, "reps": reps,
    }
    np.savez_compressed(cache_path, **data)
    print(f"[Data] Collected {n_configs} configs for {split} across {len(inspectors)} inspectors in {time.time()-t0:.1f}s", flush=True)
    return data


def build_calibration_probe_pool(bench: MetaMuJoCoBench, zoo: dict, device: torch.device, cache_path: Path) -> dict[str, np.ndarray]:
    """Build standardized P=32 physical calibration probe pool (disjoint seeds 42000..42031)
    covering every diagnostic regime: front clear, front occluded, front shadow, front red-bg,
    oblique 45/60, profile ±85 clear/shadow/red-bg, rear 180."""
    if cache_path.exists():
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    P = 32
    rng = np.random.default_rng(42099)
    frag_xy = np.zeros((P, 2), dtype=np.float32)
    frag_yaw = np.zeros((P,), dtype=np.float32)
    obs_xy = np.zeros((P, MAX_OBSTACLES, 2), dtype=np.float32)
    obs_dims = np.zeros((P, MAX_OBSTACLES, 3), dtype=np.float32)
    obs_mask = np.zeros((P, MAX_OBSTACLES), dtype=np.float32)
    obs_red = np.zeros((P, MAX_OBSTACLES), dtype=np.float32)
    cam_eye = np.zeros((P, 3), dtype=np.float32)
    light_pos = np.zeros((P, 3), dtype=np.float32)
    phys_feat = np.zeros((P, 12), dtype=np.float32)
    vis_bins = np.zeros((P, 2), dtype=np.int64)
    reps = np.zeros((len(INSPECTOR_ZOO), P, 2), dtype=np.int64)

    # Structured 32-probe menu (exact controlled archetypes so both Fixed & Active probing are informative!)
    archetypes = [
        (0, "clear_all"), (85, "clear_all"), (0, "shadow_only"), (0, "bg_red_only"),
        (60, "clear_all"), (-85, "clear_all"), (45, "clear_all"), (0, "fg_block"),
        (0, "shadow_only"), (0, "bg_red_only"), (85, "shadow_only"), (85, "bg_red_only"),
        (15, "clear_all"), (30, "clear_all"), (75, "clear_all"), (100, "clear_all"),
        (0, "clear_all"), (85, "clear_all"), (0, "shadow_only"), (0, "bg_red_only"),
        (45, "shadow_only"), (45, "bg_red_only"), (60, "shadow_only"), (60, "bg_red_only"),
        (180, "clear_all"), (0, "fg_block"), (-85, "shadow_only"), (-85, "bg_red_only"),
        (25, "clear_all"), (95, "clear_all"), (0, "shadow_only"), (0, "bg_red_only"),
    ]
    imgs = []
    for i, (y_deg, mode) in enumerate(archetypes):
        sc = sample_meta_scene(42000 + i, split="val_meta")
        eye = sc.cam.eye_pos()
        cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
        yaw = wrap_angle(cam_dir + math.radians(y_deg))
        d_cam = np.array([eye[0] - sc.frag_x, eye[1] - sc.frag_y]); d_cam /= np.linalg.norm(d_cam)
        p_cam = np.array([-d_cam[1], d_cam[0]])
        d_lit = np.array([sc.light_pos[0] - sc.frag_x, sc.light_pos[1] - sc.frag_y]); d_lit /= np.linalg.norm(d_lit)
        p_lit = np.array([-d_lit[1], d_lit[0]])

        # Place 3 towers cleanly according to archetype
        s0 = 0.0 if mode == "fg_block" else 0.22
        s1 = 0.0 if mode == "shadow_only" else -0.22
        s2 = 0.0 if mode == "bg_red_only" else 0.22
        xy = np.array([
            [sc.frag_x + 0.22 * d_cam[0] + s0 * p_cam[0], sc.frag_y + 0.22 * d_cam[1] + s0 * p_cam[1]],
            [sc.frag_x + 0.22 * d_lit[0] + s1 * p_lit[0], sc.frag_y + 0.22 * d_lit[1] + s1 * p_lit[1]],
            [sc.frag_x - 0.21 * d_cam[0] + s2 * p_cam[0], sc.frag_y - 0.21 * d_cam[1] + s2 * p_cam[1]],
        ], dtype=np.float64)
        dims = np.array([[0.060, 0.060, 0.135]] * 3)
        xy = project_feasible_meta((sc.frag_x, sc.frag_y), xy, dims)
        obs_list = [
            MetaObstacle(float(xy[0, 0]), float(xy[0, 1]), 0.060, 0.060, 0.135, False),
            MetaObstacle(float(xy[1, 0]), float(xy[1, 1]), 0.060, 0.060, 0.135, False),
            MetaObstacle(float(xy[2, 0]), float(xy[2, 1]), 0.060, 0.060, 0.135, True),
        ]
        packed = pack_config_arrays(sc, yaw, obs_list)
        frag_xy[i] = packed["frag_xy"]; frag_yaw[i] = packed["frag_yaw"]
        obs_xy[i] = packed["obs_xy"]; obs_dims[i] = packed["obs_dims"]
        obs_mask[i] = packed["obs_mask"]; obs_red[i] = packed["obs_red"]
        cam_eye[i] = packed["cam_eye"]; light_pos[i] = packed["light_pos"]

        dgs = []
        for st in (0, 1):
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), yaw, obs_list, sc.light_pos, status=st, cast_shadows=True)
            dg = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), yaw, obs_list, sc.light_pos, status=st)
            dgs.append(dg)
            vis_bins[i, st] = int(round(dg["vis_pad"] * 9.0))
            imgs.append(crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y)))
        phys_feat[i] = extract_rich_phys_vec(dgs[0], dgs[1])

    arr = np.stack(imgs, axis=0)
    for ii, sp in enumerate(INSPECTOR_ZOO):
        _, r = query_inspector(zoo[sp.name], sp, arr, device)
        reps[ii] = r.reshape(P, 2)

    data = {
        "frag_xy": frag_xy, "frag_yaw": frag_yaw, "obs_xy": obs_xy, "obs_dims": obs_dims,
        "obs_mask": obs_mask, "obs_red": obs_red, "cam_eye": cam_eye, "light_pos": light_pos,
        "phys_feat": phys_feat, "vis_bins": vis_bins, "reps": reps,
    }
    np.savez_compressed(cache_path, **data)
    return data


def train_single_inspector_fields(train_data: dict, device: torch.device) -> list[SingleInspectorFieldSE3]:
    """Train one standalone SE(3) field per TRAIN inspector (7 models, used by NN-Select & Bayes-Mix-Train)."""
    models_out = []
    N = len(train_data["frag_xy"])
    tensors = [torch.from_numpy(train_data[k]) for k in ("frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "obs_red", "cam_eye", "light_pos")]
    for ii, sp in enumerate(TRAIN_INSPECTORS):
        ckpt = RUN_DIR / f"single_field_{sp.name}.pt"
        m = SingleInspectorFieldSE3().to(device)
        if ckpt.exists():
            m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            m.eval()
            models_out.append(m)
            continue
        torch.manual_seed(7100 + ii)
        ds = TensorDataset(*tensors, torch.from_numpy(train_data["reps"][ii]))
        dl = DataLoader(ds, batch_size=128, shuffle=True)
        opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=110)
        for _ in range(110):
            m.train()
            for fxy, fyaw, oxy, odim, omask, ored, ceye, lpos, rp in dl:
                fxy, fyaw, oxy, odim, omask, ored, ceye, lpos, rp = (x.to(device) for x in (fxy, fyaw, oxy, odim, omask, ored, ceye, lpos, rp))
                opt.zero_grad(set_to_none=True)
                lg = m.forward_logits(fxy, fyaw, oxy, odim, omask, ored, ceye, lpos)
                loss = 0.5 * (F.cross_entropy(lg[:, 0, :], rp[:, 0]) + F.cross_entropy(lg[:, 1, :], rp[:, 1]))
                loss.backward()
                opt.step()
            sched.step()
        m.eval()
        torch.save(m.state_dict(), ckpt)
        models_out.append(m)
    return models_out


def train_meta_afterimage_seed(
    train_data: dict,
    probe_pool: dict,
    seed: int,
    device: torch.device,
    steps: int = 1600,
) -> MetaAfterimageField:
    """Episodic meta-training over the 7 TRAIN inspectors (plus convex mixtures of train inspectors
    for smooth latent interpolation!) across K in {0, 2, 4, 8, 12, 16} probes!"""
    ckpt = RUN_DIR / f"meta_field_s{seed}.pt"
    model = MetaAfterimageField(z_dim=32).to(device)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model.eval()
        return model

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Move train data and probe pool to GPU once (super tiny, ~5 MB!) -> 1,600 meta-steps take ~12 seconds!
    keys = ("frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "obs_red", "cam_eye", "light_pos")
    td = {k: torch.from_numpy(train_data[k]).to(device) for k in keys}
    td_reps = torch.from_numpy(train_data["reps"]).to(device)  # (7, N_tr, 2)
    N_tr = td["frag_xy"].size(0)
    n_train_insp = len(TRAIN_INSPECTORS)

    # Probe pool restricted to the 7 TRAIN inspectors (indices 0..6 in INSPECTOR_ZOO!)
    pp = {k: torch.from_numpy(probe_pool[k]).to(device) for k in keys}
    pp_reps_tr = torch.from_numpy(probe_pool["reps"][:n_train_insp]).to(device)  # (7, 32, 2)
    P_pool = pp["frag_xy"].size(0)

    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    B_tasks = 24  # meta-batch of 24 synthetic/real train tasks per step
    Q_per_task = 24
    P_max = 16

    for st in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        # Encode all 32 probe scenes once per step
        h_pool = model.scene_enc(pp["frag_xy"], pp["frag_yaw"], pp["obs_xy"], pp["obs_dims"], pp["obs_mask"], pp["obs_red"], pp["cam_eye"], pp["light_pos"])  # (32, 96)

        # Sample B_tasks tasks (70% exact train inspector, 30% random 2-inspector mixture for rich latent coverage!)
        p_idx_np = np.zeros((B_tasks, P_max), dtype=np.int64)
        p_mask_np = np.zeros((B_tasks, P_max), dtype=np.float32)
        q_idx_np = rng.integers(0, N_tr, size=(B_tasks, Q_per_task))

        p_reps_oh = torch.zeros((B_tasks, P_max, 6), device=device)
        q_tgt_p0 = torch.zeros((B_tasks, Q_per_task, 3), device=device)
        q_tgt_p1 = torch.zeros((B_tasks, Q_per_task, 3), device=device)

        for b in range(B_tasks):
            K = int(rng.choice([0, 2, 4, 6, 8, 12, 16]))
            if K > 0:
                chosen = rng.choice(P_pool, size=K, replace=False)
                p_idx_np[b, :K] = chosen
                p_mask_np[b, :K] = 1.0
            if rng.random() < 0.72:
                ii = int(rng.integers(0, n_train_insp))
                if K > 0:
                    pr = pp_reps_tr[ii, chosen]  # (K, 2)
                    p_reps_oh[b, :K, :3] = F.one_hot(pr[:, 0], 3).float()
                    p_reps_oh[b, :K, 3:] = F.one_hot(pr[:, 1], 3).float()
                qr = td_reps[ii, q_idx_np[b]]
                q_tgt_p0[b] = F.one_hot(qr[:, 0], 3).float()
                q_tgt_p1[b] = F.one_hot(qr[:, 1], 3).float()
            else:
                # Meta-augmentation: convex mixture of 2 train inspectors!
                i1, i2 = rng.choice(n_train_insp, size=2, replace=False)
                w = float(rng.uniform(0.25, 0.75))
                if K > 0:
                    # Sample discrete realizations from the mixture on probes
                    pick = torch.from_numpy((rng.random(K) < w)).to(device)
                    pr = torch.where(pick.unsqueeze(-1), pp_reps_tr[i1, chosen], pp_reps_tr[i2, chosen])
                    p_reps_oh[b, :K, :3] = F.one_hot(pr[:, 0], 3).float()
                    p_reps_oh[b, :K, 3:] = F.one_hot(pr[:, 1], 3).float()
                q1, q2 = td_reps[i1, q_idx_np[b]], td_reps[i2, q_idx_np[b]]
                q_tgt_p0[b] = w * F.one_hot(q1[:, 0], 3).float() + (1.0 - w) * F.one_hot(q2[:, 0], 3).float()
                q_tgt_p1[b] = w * F.one_hot(q1[:, 1], 3).float() + (1.0 - w) * F.one_hot(q2[:, 1], 3).float()

        h_pr = h_pool[torch.from_numpy(p_idx_np).to(device)]  # (B, P_max, 96)
        z_obs = model.encode_observer(h_pr, p_reps_oh, torch.from_numpy(p_mask_np).to(device))  # (B, 32)

        q_flat = torch.from_numpy(q_idx_np.reshape(-1)).to(device)
        hq = model.scene_enc(
            td["frag_xy"][q_flat], td["frag_yaw"][q_flat], td["obs_xy"][q_flat], td["obs_dims"][q_flat],
            td["obs_mask"][q_flat], td["obs_red"][q_flat], td["cam_eye"][q_flat], td["light_pos"][q_flat],
        )
        z_rep = z_obs.unsqueeze(1).expand(B_tasks, Q_per_task, -1).reshape(-1, model.z_dim)
        lg = model.predict_from_h_and_z(hq, z_rep)  # (B*Q, 2, 3)
        lp0 = F.log_softmax(lg[:, 0, :], dim=-1)
        lp1 = F.log_softmax(lg[:, 1, :], dim=-1)
        loss = -0.5 * ((q_tgt_p0.reshape(-1, 3) * lp0).sum(dim=-1).mean() + (q_tgt_p1.reshape(-1, 3) * lp1).sum(dim=-1).mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    torch.save(model.state_dict(), ckpt)
    return model


def select_active_probes_js(
    single_models: list[SingleInspectorFieldSE3],
    probe_pool: dict,
    obs_reps_pool: np.ndarray,  # (32, 2) true responses of the target inspector (queried ONLY when selected!)
    K: int,
    device: torch.device,
) -> list[int]:
    """Greedy Information-Maximizing Active Probe Selection using ONLY the 7 training inspectors!
    At step t, selects the probe j* maximizing expected Jensen-Shannon divergence across the
    Bayesian posterior over the 7 seen inspector hypotheses given already-observed probes 1..t-1.
    ZERO peeking at test inspector identity or unselected probes!"""
    if K == 0:
        return []
    keys = ("frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "obs_red", "cam_eye", "light_pos")
    pp = {k: torch.from_numpy(probe_pool[k]).to(device) for k in keys}
    P = pp["frag_xy"].size(0)
    n_h = len(single_models)

    # Precompute predicted channels M_h(j) in (n_h, P, 2, 3) for the 7 training hypotheses
    M_h = np.zeros((n_h, P, 2, 3), dtype=np.float64)
    with torch.no_grad():
        for h, m in enumerate(single_models):
            M_h[h] = m(pp["frag_xy"], pp["frag_yaw"], pp["obs_xy"], pp["obs_dims"], pp["obs_mask"], pp["obs_red"], pp["cam_eye"], pp["light_pos"]).cpu().numpy()
    M_h = np.clip(M_h, 1e-3, 1.0)
    M_h /= M_h.sum(axis=-1, keepdims=True)

    log_w = np.zeros((n_h,), dtype=np.float64)  # uniform prior over 7 hypotheses
    chosen: list[int] = []
    avail = set(range(P))

    def _ent(p):
        p = np.clip(p, 1e-9, 1.0)
        return -float((p * np.log(p)).sum())

    for _ in range(K):
        w = np.exp(log_w - log_w.max())
        w /= w.sum()
        # Pick probe maximizing weighted JS divergence + mild diversity bonus across remaining probes
        best_j, best_score = -1, -1e9
        for j in sorted(avail):
            # Joint over (r0, r1) has 9 outcomes: outer product M_h[h, j, 0] x M_h[h, j, 1]
            p_bar = np.zeros((9,), dtype=np.float64)
            cond_h = 0.0
            for h in range(n_h):
                pj = np.outer(M_h[h, j, 0], M_h[h, j, 1]).ravel()
                p_bar += w[h] * pj
                cond_h += w[h] * _ent(pj)
            js = _ent(p_bar) - cond_h
            # Small tie-break for overall variance across hypotheses when posterior concentrates!
            var_h = float(M_h[:, j].var(axis=0).sum())
            score = js + 0.08 * var_h
            if score > best_score:
                best_score, best_j = score, j
        chosen.append(best_j)
        avail.remove(best_j)
        # Update posterior ONLY using the realized response on the chosen probe best_j!
        r0, r1 = int(obs_reps_pool[best_j, 0]), int(obs_reps_pool[best_j, 1])
        for h in range(n_h):
            log_w[h] += math.log(M_h[h, best_j, 0, r0]) + math.log(M_h[h, best_j, 1, r1])
    return chosen


def fit_calibrated_rich_physics(
    train_data: dict,
    probe_feats: np.ndarray,   # (K, 12)
    probe_reps: np.ndarray,    # (K, 2)
    l2_prior: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit MAP-shrunk multinomial logistic channel predictor over ALL 12 privileged physics features
    (angle, vis_pad, vis_latch, in_shadow, bg_red_overlap, interactions) shrunk toward the 7-train-inspector
    mean prior weights! Returns (W_s0, W_s1) each of shape (12, 3)."""
    # Pre-fit prior weights once on train_data average across 7 train inspectors (cached via function attribute)
    if not hasattr(fit_calibrated_rich_physics, "_prior_W"):
        X_tr = torch.from_numpy(train_data["phys_feat"])  # (N, 12)
        reps_tr = torch.from_numpy(train_data["reps"])    # (7, N, 2)
        W_prior = []
        for st in (0, 1):
            W = nn.Parameter(torch.zeros(12, 3))
            opt = torch.optim.LBFGS([W], lr=0.6, max_iter=40)
            y_all = reps_tr[:, :, st].reshape(-1)
            X_all = X_tr.unsqueeze(0).expand(reps_tr.size(0), -1, -1).reshape(-1, 12)
            def _cl():
                opt.zero_grad()
                loss = F.cross_entropy(X_all @ W, y_all) + 0.01 * (W ** 2).sum()
                loss.backward()
                return loss
            opt.step(_cl)
            W_prior.append(W.detach().numpy().copy())
        fit_calibrated_rich_physics._prior_W = tuple(W_prior)

    W0_p, W1_p = fit_calibrated_rich_physics._prior_W
    if len(probe_feats) == 0:
        return W0_p.copy(), W1_p.copy()

    Xp = torch.from_numpy(probe_feats)
    rp = torch.from_numpy(probe_reps)
    out = []
    for st, Wp_np in ((0, W0_p), (1, W1_p)):
        Wp = torch.from_numpy(Wp_np)
        W = nn.Parameter(Wp.clone())
        opt = torch.optim.LBFGS([W], lr=0.5, max_iter=35)
        ys = rp[:, st]
        def _cl():
            opt.zero_grad()
            # Sum of NLL over K probes + Gaussian MAP prior centered at train-inspector prior Wp!
            loss = F.cross_entropy(Xp @ W, ys, reduction="sum") + 0.5 * l2_prior * ((W - Wp) ** 2).sum()
            loss.backward()
            return loss
        opt.step(_cl)
        out.append(W.detach().numpy().copy())
    return out[0], out[1]


def fit_calibrated_rays_only(train_data: dict, probe_vbins: np.ndarray, probe_reps: np.ndarray, pseudo: float = 1.5) -> np.ndarray:
    """GPT's 10-bin ray-count lookup table (`vis_pad` 0..9) shrunk toward 7-train-inspector ray prior."""
    if not hasattr(fit_calibrated_rays_only, "_prior_tbl"):
        tbl = np.full((2, 10, 3), 0.5, dtype=np.float64)
        vb = train_data["vis_bins"]  # (N, 2)
        rp = train_data["reps"]      # (7, N, 2)
        for st in (0, 1):
            for ii in range(rp.shape[0]):
                for b, r in zip(vb[:, st], rp[ii, :, st]):
                    tbl[st, b, r] += 1.0
        tbl /= tbl.sum(axis=-1, keepdims=True)
        fit_calibrated_rays_only._prior_tbl = tbl

    prior = fit_calibrated_rays_only._prior_tbl
    counts = prior * pseudo
    for i in range(len(probe_vbins)):
        for st in (0, 1):
            counts[st, int(probe_vbins[i, st]), int(probe_reps[i, st])] += 1.0
    return counts / counts.sum(axis=-1, keepdims=True)


def evaluate_bank_split(
    bench: MetaMuJoCoBench,
    zoo: dict,
    eval_inspectors: list,
    scenes: list[MetaScene],
    train_data: dict,
    probe_pool: dict,
    single_models: list[SingleInspectorFieldSE3],
    meta_models: list[MetaAfterimageField],
    device: torch.device,
    cache_render_path: Path,
    run_cont_mpc: bool = False,
) -> dict:
    """Evaluate ALL methods across K in {0, 4, 8, 16} (Fixed & Active probes) on the exact same
    shared 32-candidate bank using SEPARATE noisy renders for Oracle selection vs evaluation!"""
    n_sc = len(scenes)
    banks = [build_meta_candidate_bank(sc) for sc in scenes]
    n_c = len(banks[0])  # 32

    # 1. Render (or load cached) exact scene-candidate tensors, diagnostics, and inspector reports!
    if cache_render_path.exists():
        d = np.load(cache_render_path)
        all_fxy, all_fyaw, all_oxy, all_odim, all_omask, all_ored, all_ceye, all_lpos = (
            d["frag_xy"], d["frag_yaw"], d["obs_xy"], d["obs_dims"], d["obs_mask"], d["obs_red"], d["cam_eye"], d["light_pos"]
        )
        all_pfeat, all_vbins = d["phys_feat"], d["vis_bins"]
        reps_sel, reps_eval = d["reps_sel"], d["reps_eval"]
    else:
        t0 = time.time()
        rng_s = np.random.default_rng(scenes[0].scene_id * 17 + 3)
        rng_e = np.random.default_rng(scenes[0].scene_id * 29 + 7)
        tot_nc = n_sc * (n_c - 1)  # exclude clamp
        all_fxy = np.zeros((n_sc, n_c, 2), dtype=np.float32)
        all_fyaw = np.zeros((n_sc, n_c), dtype=np.float32)
        all_oxy = np.zeros((n_sc, n_c, MAX_OBSTACLES, 2), dtype=np.float32)
        all_odim = np.zeros((n_sc, n_c, MAX_OBSTACLES, 3), dtype=np.float32)
        all_omask = np.zeros((n_sc, n_c, MAX_OBSTACLES), dtype=np.float32)
        all_ored = np.zeros((n_sc, n_c, MAX_OBSTACLES), dtype=np.float32)
        all_ceye = np.zeros((n_sc, n_c, 3), dtype=np.float32)
        all_lpos = np.zeros((n_sc, n_c, 3), dtype=np.float32)
        all_pfeat = np.zeros((n_sc, n_c, 12), dtype=np.float32)
        all_vbins = np.zeros((n_sc, n_c, 2), dtype=np.int64)
        reps_sel = np.zeros((len(eval_inspectors), n_sc, n_c, 2), dtype=np.int64)
        reps_eval = np.zeros((len(eval_inspectors), n_sc, n_c, 2), dtype=np.int64)

        sel_imgs, eval_imgs, img_map = [], [], []

        def _flush():
            if not sel_imgs:
                return
            a_s = np.stack(sel_imgs, axis=0)
            a_e = np.stack(eval_imgs, axis=0)
            for ii, sp in enumerate(eval_inspectors):
                _, rs = query_inspector(zoo[sp.name], sp, a_s, device)
                _, re = query_inspector(zoo[sp.name], sp, a_e, device)
                for k_i, (si, ci, st) in enumerate(img_map):
                    reps_sel[ii, si, ci, st] = int(rs[k_i])
                    reps_eval[ii, si, ci, st] = int(re[k_i])
            sel_imgs.clear(); eval_imgs.clear(); img_map.clear()

        for si, (sc, bank) in enumerate(zip(scenes, banks)):
            for ci, cand in enumerate(bank):
                obs_list = [
                    MetaObstacle(float(cand["obs_xy"][k, 0]), float(cand["obs_xy"][k, 1]),
                                 sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band)
                    for k in range(len(sc.obstacles))
                ]
                pk = pack_config_arrays(sc, cand["frag_yaw"], obs_list)
                all_fxy[si, ci] = pk["frag_xy"]; all_fyaw[si, ci] = pk["frag_yaw"]
                all_oxy[si, ci] = pk["obs_xy"]; all_odim[si, ci] = pk["obs_dims"]
                all_omask[si, ci] = pk["obs_mask"]; all_ored[si, ci] = pk["obs_red"]
                all_ceye[si, ci] = pk["cam_eye"]; all_lpos[si, ci] = pk["light_pos"]
                if cand["use_clamp"]:
                    continue
                dgs = []
                for st in (0, 1):
                    bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), cand["frag_yaw"], obs_list, sc.light_pos, status=st, cast_shadows=True)
                    dg = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), cand["frag_yaw"], obs_list, sc.light_pos, status=st)
                    dgs.append(dg)
                    all_vbins[si, ci, st] = int(round(dg["vis_pad"] * 9.0))
                    sel_imgs.append(crop_connector_roi(bench.render(rng=rng_s), sc.cam, (sc.frag_x, sc.frag_y)))
                    eval_imgs.append(crop_connector_roi(bench.render(rng=rng_e), sc.cam, (sc.frag_x, sc.frag_y)))
                    img_map.append((si, ci, st))
                all_pfeat[si, ci] = extract_rich_phys_vec(dgs[0], dgs[1])
                if len(sel_imgs) >= 256:
                    _flush()
        _flush()
        np.savez_compressed(
            cache_render_path,
            frag_xy=all_fxy, frag_yaw=all_fyaw, obs_xy=all_oxy, obs_dims=all_odim,
            obs_mask=all_omask, obs_red=all_ored, cam_eye=all_ceye, light_pos=all_lpos,
            phys_feat=all_pfeat, vis_bins=all_vbins, reps_sel=reps_sel, reps_eval=reps_eval,
        )
        print(f"  [EvalCache] Rendered {n_sc} scenes x {n_c} cands in {time.time()-t0:.1f}s", flush=True)

    # Precompute exact eval costs, defects, reworks for every (inspector, scene, cand)
    eval_cost = np.zeros((len(eval_inspectors), n_sc, n_c), dtype=np.float64)
    eval_def = np.zeros((len(eval_inspectors), n_sc, n_c), dtype=np.float64)
    eval_rew = np.zeros((len(eval_inspectors), n_sc, n_c), dtype=np.float64)
    sel_cost_oracle = np.zeros((len(eval_inspectors), n_sc, n_c), dtype=np.float64)
    for ii in range(len(eval_inspectors)):
        for si, bank in enumerate(banks):
            for ci, cand in enumerate(bank):
                cs, _, _ = score_candidate_from_reps(cand, int(reps_sel[ii, si, ci, 0]), int(reps_sel[ii, si, ci, 1]))
                ce, de, re = score_candidate_from_reps(cand, int(reps_eval[ii, si, ci, 0]), int(reps_eval[ii, si, ci, 1]))
                sel_cost_oracle[ii, si, ci] = cs
                eval_cost[ii, si, ci] = ce
                eval_def[ii, si, ci] = de
                eval_rew[ii, si, ci] = re

    # Precompute single-train-inspector predictions on ALL (n_sc * n_c) candidates AND on probe_pool!
    flat_n = n_sc * n_c
    q_t = {
        "frag_xy": torch.from_numpy(all_fxy.reshape(flat_n, 2)).to(device),
        "frag_yaw": torch.from_numpy(all_fyaw.reshape(flat_n)).to(device),
        "obs_xy": torch.from_numpy(all_oxy.reshape(flat_n, MAX_OBSTACLES, 2)).to(device),
        "obs_dims": torch.from_numpy(all_odim.reshape(flat_n, MAX_OBSTACLES, 3)).to(device),
        "obs_mask": torch.from_numpy(all_omask.reshape(flat_n, MAX_OBSTACLES)).to(device),
        "obs_red": torch.from_numpy(all_ored.reshape(flat_n, MAX_OBSTACLES)).to(device),
        "cam_eye": torch.from_numpy(all_ceye.reshape(flat_n, 3)).to(device),
        "light_pos": torch.from_numpy(all_lpos.reshape(flat_n, 3)).to(device),
    }
    pp_t = {k: torch.from_numpy(probe_pool[k]).to(device) for k in q_t.keys()}

    n_tr_i = len(single_models)
    single_M_q = np.zeros((n_tr_i, n_sc, n_c, 2, 3), dtype=np.float64)
    single_M_p = np.zeros((n_tr_i, 32, 2, 3), dtype=np.float64)
    with torch.no_grad():
        for h, m in enumerate(single_models):
            single_M_q[h] = m(q_t["frag_xy"], q_t["frag_yaw"], q_t["obs_xy"], q_t["obs_dims"], q_t["obs_mask"], q_t["obs_red"], q_t["cam_eye"], q_t["light_pos"]).cpu().numpy().reshape(n_sc, n_c, 2, 3)
            single_M_p[h] = m(pp_t["frag_xy"], pp_t["frag_yaw"], pp_t["obs_xy"], pp_t["obs_dims"], pp_t["obs_mask"], pp_t["obs_red"], pp_t["cam_eye"], pp_t["light_pos"]).cpu().numpy()
    single_M_p = np.clip(single_M_p, 1e-3, 1.0)
    single_M_p /= single_M_p.sum(axis=-1, keepdims=True)

    # Precompute Meta-Afterimage query & pool embeddings for all 3 seeds
    meta_hq = []
    meta_hp = []
    with torch.no_grad():
        for mm in meta_models:
            meta_hq.append(mm.scene_enc(q_t["frag_xy"], q_t["frag_yaw"], q_t["obs_xy"], q_t["obs_dims"], q_t["obs_mask"], q_t["obs_red"], q_t["cam_eye"], q_t["light_pos"]))
            meta_hp.append(mm.scene_enc(pp_t["frag_xy"], pp_t["frag_yaw"], pp_t["obs_xy"], pp_t["obs_dims"], pp_t["obs_mask"], pp_t["obs_red"], pp_t["cam_eye"], pp_t["light_pos"]))

    def _pick_from_M(M_sc: np.ndarray) -> np.ndarray:
        """Choose minimum predicted expected cost candidate per scene under exact common recovery rule."""
        picks = np.zeros((n_sc,), dtype=np.int64)
        for si, bank in enumerate(banks):
            best_c, best_v = 0, 1e9
            for ci, cand in enumerate(bank):
                v = expected_cost_from_channel_np(M_sc[si, ci], cand["motion_cost"], cand["use_clamp"])
                if v < best_v:
                    best_v, best_c = v, ci
            picks[si] = best_c
        return picks

    # Map eval_inspectors to their row index inside probe_pool["reps"] (indexed by INSPECTOR_ZOO order!)
    zoo_names = [sp.name for sp in INSPECTOR_ZOO]
    eval_zoo_idx = [zoo_names.index(sp.name) for sp in eval_inspectors]

    # Precompute Universal-Best (K=0): average predicted channel across 7 train inspectors!
    univ_M = single_M_q.mean(axis=0)
    univ_picks = _pick_from_M(univ_M)  # (n_sc,)

    # Evaluate across ALL K in {0, 4, 8, 16} AND Fixed vs Active probes!
    results_by_K = {}
    raw_per_scene_costs = {}  # for paired CIs & CPU-only verification!

    for K in (0, 4, 8, 16):
        methods_K = [
            "universal_k0", "oracle_known",
            "calib_rays_fixed", "calib_rays_active",
            "calib_rich_phys_fixed", "calib_rich_phys_active",
            "nn_select_fixed", "nn_select_active",
            "bayes_mix_fixed", "bayes_mix_active",
            "meta_afterimage_fixed", "meta_afterimage_active",
        ]
        # Store (n_insp, n_sc) realized eval cost, defect, rework, action-match-vs-universal
        m_cost = {m: np.zeros((len(eval_inspectors), n_sc), dtype=np.float64) for m in methods_K}
        m_def = {m: np.zeros((len(eval_inspectors), n_sc), dtype=np.float64) for m in methods_K}
        m_rew = {m: np.zeros((len(eval_inspectors), n_sc), dtype=np.float64) for m in methods_K}
        m_yaw_front = {m: np.zeros((len(eval_inspectors),), dtype=np.float64) for m in methods_K}
        m_yaw_prof = {m: np.zeros((len(eval_inspectors),), dtype=np.float64) for m in methods_K}
        m_clear_sh = {m: np.zeros((len(eval_inspectors),), dtype=np.float64) for m in methods_K}
        m_clear_bg = {m: np.zeros((len(eval_inspectors),), dtype=np.float64) for m in methods_K}

        fixed_idx = list(range(K))  # first K standardized probes in pool

        for ii, sp in enumerate(eval_inspectors):
            zi = eval_zoo_idx[ii]
            obs_reps_pool = probe_pool["reps"][zi]  # (32, 2)
            active_idx = select_active_probes_js(single_models, probe_pool, obs_reps_pool, K, device)

            # Universal & Oracle
            idx_s = np.arange(n_sc)
            ora_picks = sel_cost_oracle[ii].argmin(axis=1)
            for tag, pks in (("universal_k0", univ_picks), ("oracle_known", ora_picks)):
                m_cost[tag][ii] = eval_cost[ii, idx_s, pks]
                m_def[tag][ii] = eval_def[ii, idx_s, pks] * 100.0
                m_rew[tag][ii] = eval_rew[ii, idx_s, pks] * 100.0
                m_yaw_front[tag][ii] = 100.0 * np.mean([banks[s][pks[s]]["yaw_deg"] == 0 for s in range(n_sc)])
                m_yaw_prof[tag][ii] = 100.0 * np.mean([abs(banks[s][pks[s]]["yaw_deg"]) == 85 for s in range(n_sc)])
                m_clear_sh[tag][ii] = 100.0 * np.mean([banks[s][pks[s]]["obs_mode"] in ("clear_sh", "clear_fg_sh", "clear_all") for s in range(n_sc)])
                m_clear_bg[tag][ii] = 100.0 * np.mean([banks[s][pks[s]]["obs_mode"] in ("clear_bg", "clear_all") for s in range(n_sc)])

            for mode_lbl, pidx in (("fixed", fixed_idx), ("active", active_idx)):
                p_feats = probe_pool["phys_feat"][pidx] if K > 0 else np.zeros((0, 12), dtype=np.float32)
                p_vbins = probe_pool["vis_bins"][pidx] if K > 0 else np.zeros((0, 2), dtype=np.int64)
                p_reps = obs_reps_pool[pidx] if K > 0 else np.zeros((0, 2), dtype=np.int64)

                # 1. Calibrated-Rays-Only (GPT baseline)
                rtbl = fit_calibrated_rays_only(train_data, p_vbins, p_reps)
                M_rays = np.zeros((n_sc, n_c, 2, 3), dtype=np.float64)
                M_rays[:, :, 0, :] = rtbl[0][all_vbins[:, :, 0]]
                M_rays[:, :, 1, :] = rtbl[1][all_vbins[:, :, 1]]
                pk_rays = _pick_from_M(M_rays)

                # 2. Calibrated-Rich-Physics (User's strong feature baseline!)
                W0, W1 = fit_calibrated_rich_physics(train_data, p_feats, p_reps)
                l0 = np.einsum("scd,dr->scr", all_pfeat, W0)
                l1 = np.einsum("scd,dr->scr", all_pfeat, W1)
                e0 = np.exp(l0 - l0.max(axis=-1, keepdims=True)); p0 = e0 / e0.sum(axis=-1, keepdims=True)
                e1 = np.exp(l1 - l1.max(axis=-1, keepdims=True)); p1 = e1 / e1.sum(axis=-1, keepdims=True)
                M_rich = np.stack([p0, p1], axis=-2)
                pk_rich = _pick_from_M(M_rich)

                # 3. NN-Select & 4. Bayes-Mix-Train
                ll = np.zeros((n_tr_i,), dtype=np.float64)
                for j_pos, j_id in enumerate(pidx):
                    r0, r1 = int(p_reps[j_pos, 0]), int(p_reps[j_pos, 1])
                    for h in range(n_tr_i):
                        ll[h] += math.log(single_M_p[h, j_id, 0, r0]) + math.log(single_M_p[h, j_id, 1, r1])
                h_star = int(np.argmax(ll))
                pk_nn = _pick_from_M(single_M_q[h_star]) if K > 0 else univ_picks
                w_post = np.exp(ll - ll.max()); w_post /= w_post.sum()
                M_mix = np.tensordot(w_post, single_M_q, axes=(0, 0))
                pk_mix = _pick_from_M(M_mix)

                # 5. Meta-Afterimage (average over 3 frozen seeds!)
                meta_c_seeds, meta_d_seeds, meta_r_seeds = [], [], []
                meta_yf, meta_yp, meta_cs, meta_cb = [], [], [], []
                for mi, mm in enumerate(meta_models):
                    with torch.no_grad():
                        if K > 0:
                            hp = meta_hp[mi][pidx].unsqueeze(0)  # (1, K, 96)
                            pr_t = torch.from_numpy(p_reps).unsqueeze(0).to(device)
                            pm_t = torch.ones((1, K), device=device)
                            z_obs = mm.encode_observer(hp, pr_t, pm_t)  # (1, 32)
                        else:
                            z_obs = torch.zeros((1, mm.z_dim), device=device)
                        z_rep = z_obs.expand(flat_n, -1)
                        M_meta = torch.softmax(mm.predict_from_h_and_z(meta_hq[mi], z_rep), dim=-1).cpu().numpy().reshape(n_sc, n_c, 2, 3)
                    pk_m = _pick_from_M(M_meta)
                    meta_c_seeds.append(eval_cost[ii, idx_s, pk_m])
                    meta_d_seeds.append(eval_def[ii, idx_s, pk_m] * 100.0)
                    meta_r_seeds.append(eval_rew[ii, idx_s, pk_m] * 100.0)
                    meta_yf.append(100.0 * np.mean([banks[s][pk_m[s]]["yaw_deg"] == 0 for s in range(n_sc)]))
                    meta_yp.append(100.0 * np.mean([abs(banks[s][pk_m[s]]["yaw_deg"]) == 85 for s in range(n_sc)]))
                    meta_cs.append(100.0 * np.mean([banks[s][pk_m[s]]["obs_mode"] in ("clear_sh", "clear_fg_sh", "clear_all") for s in range(n_sc)]))
                    meta_cb.append(100.0 * np.mean([banks[s][pk_m[s]]["obs_mode"] in ("clear_bg", "clear_all") for s in range(n_sc)]))

                for tag, pks in (
                    (f"calib_rays_{mode_lbl}", pk_rays),
                    (f"calib_rich_phys_{mode_lbl}", pk_rich),
                    (f"nn_select_{mode_lbl}", pk_nn),
                    (f"bayes_mix_{mode_lbl}", pk_mix),
                ):
                    m_cost[tag][ii] = eval_cost[ii, idx_s, pks]
                    m_def[tag][ii] = eval_def[ii, idx_s, pks] * 100.0
                    m_rew[tag][ii] = eval_rew[ii, idx_s, pks] * 100.0
                    m_yaw_front[tag][ii] = 100.0 * np.mean([banks[s][pks[s]]["yaw_deg"] == 0 for s in range(n_sc)])
                    m_yaw_prof[tag][ii] = 100.0 * np.mean([abs(banks[s][pks[s]]["yaw_deg"]) == 85 for s in range(n_sc)])
                    m_clear_sh[tag][ii] = 100.0 * np.mean([banks[s][pks[s]]["obs_mode"] in ("clear_sh", "clear_fg_sh", "clear_all") for s in range(n_sc)])
                    m_clear_bg[tag][ii] = 100.0 * np.mean([banks[s][pks[s]]["obs_mode"] in ("clear_bg", "clear_all") for s in range(n_sc)])

                mtag = f"meta_afterimage_{mode_lbl}"
                m_cost[mtag][ii] = np.mean(meta_c_seeds, axis=0)
                m_def[mtag][ii] = np.mean(meta_d_seeds, axis=0)
                m_rew[mtag][ii] = np.mean(meta_r_seeds, axis=0)
                m_yaw_front[mtag][ii] = float(np.mean(meta_yf))
                m_yaw_prof[mtag][ii] = float(np.mean(meta_yp))
                m_clear_sh[mtag][ii] = float(np.mean(meta_cs))
                m_clear_bg[mtag][ii] = float(np.mean(meta_cb))

        # Summarize across all eval inspectors + paired scene-clustered 95% CIs!
        summ_K = {}
        for tag in methods_K:
            # Scene-averaged cost across inspectors (shape n_sc) for scene-clustered paired CIs!
            sc_avg = m_cost[tag].mean(axis=0)
            per_i = {}
            for ii, sp in enumerate(eval_inspectors):
                per_i[sp.name] = {
                    "mean_cost": round(float(m_cost[tag][ii].mean()), 4),
                    "defect_pct": round(float(m_def[tag][ii].mean()), 2),
                    "rework_pct": round(float(m_rew[tag][ii].mean()), 2),
                    "front0_pct": round(float(m_yaw_front[tag][ii]), 1),
                    "prof85_pct": round(float(m_yaw_prof[tag][ii]), 1),
                    "clear_sh_pct": round(float(m_clear_sh[tag][ii]), 1),
                    "clear_bg_pct": round(float(m_clear_bg[tag][ii]), 1),
                }
            summ_K[tag] = {
                "mean_cost": round(float(sc_avg.mean()), 4),
                "amortized_cost_N10": round(float(sc_avg.mean() + K * C_PROBE / 10.0), 4),
                "amortized_cost_N25": round(float(sc_avg.mean() + K * C_PROBE / 25.0), 4),
                "amortized_cost_N50": round(float(sc_avg.mean() + K * C_PROBE / 50.0), 4),
                "defect_pct": round(float(m_def[tag].mean()), 2),
                "rework_pct": round(float(m_rew[tag].mean()), 2),
                "per_inspector": per_i,
            }

        # Paired scene-clustered CIs vs Meta-Afterimage Active and vs Bayes-Mix / Rich-Phys
        ma_act = m_cost["meta_afterimage_active"].mean(axis=0)
        cis = {}
        for comp in ("universal_k0", "calib_rays_active", "calib_rich_phys_active", "nn_select_active", "bayes_mix_active", "meta_afterimage_fixed", "oracle_known"):
            cis[f"{comp}_minus_meta_active"] = paired_bootstrap_ci(m_cost[comp].mean(axis=0), ma_act)
        summ_K["_paired_ci95_scene_clustered"] = cis
        results_by_K[f"K={K}"] = summ_K
        raw_per_scene_costs[f"K={K}"] = {
            tag: [[round(float(v), 4) for v in m_cost[tag][ii]] for ii in range(len(eval_inspectors))]
            for tag in methods_K
        }

    return {"by_probe_budget": results_by_K, "raw_per_scene_costs": raw_per_scene_costs}


def main():
    t0 = time.time()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    EV_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Meta-Afterimage Training, Validation Lock & Held-Out Unseen-Inspector Test on {device} ===", flush=True)

    zoo = train_or_load_zoo(device)
    bench = MetaMuJoCoBench(224, 224)

    # 1. Collect training rollouts strictly on 7 TRAIN inspectors & front hemisphere [0°, 180°)
    train_data = collect_meta_rollouts(bench, zoo, TRAIN_INSPECTORS, device, "train_meta", 12000, 1400, RUN_DIR / "train_meta_rollouts.npz")
    probe_pool = build_calibration_probe_pool(bench, zoo, device, RUN_DIR / "calibration_probe_pool_32.npz")

    # 2. Train 7 standalone single-inspector SE(3) fields (for NN-Select & Bayes-Mix-Train) + 3 Meta-Afterimage seeds
    print("[Train] Fitting 7 standalone train-inspector SE(3) fields + 3 Meta-Afterimage seeds...", flush=True)
    single_models = train_single_inspector_fields(train_data, device)
    meta_models = [train_meta_afterimage_seed(train_data, probe_pool, sd, device, steps=1800) for sd in SEEDS]
    print(f"[Train] All models ready ({time.time()-t0:.1f}s)", flush=True)

    # 3. Validation check on 30 val_meta scenes (front hemisphere [0°, 180°)) using TRAIN inspectors (exploratory!)
    print("\n[Validation] Running validation check on 30 front-hemisphere scenes (train inspectors)...", flush=True)
    val_scenes = [sample_meta_scene(38000 + i, split="val_meta") for i in range(30)]
    val_out = evaluate_bank_split(bench, zoo, TRAIN_INSPECTORS, val_scenes, train_data, probe_pool, single_models, meta_models, device, RUN_DIR / "val_eval_cache.npz")
    val_k16 = val_out["by_probe_budget"]["K=16"]
    print("[Validation K=16] mean_cost:", {k: v["mean_cost"] for k, v in val_k16.items() if not k.startswith("_")}, flush=True)

    # 4. FREEZE SHA-256 MANIFEST LOCK BEFORE TOUCHING HELD-OUT UNSEEN INSPECTORS & UNSEEN OPPOSITE HEMISPHERE!
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_inspectors": [sp.name for sp in TRAIN_INSPECTORS],
        "heldout_test_inspectors": [sp.name for sp in TEST_INSPECTORS],
        "probe_cost_usd": C_PROBE,
        "code_sha256": {
            p: sha256_file(Path(p))
            for p in (
                "mujoco_afterimage/env_meta_mj.py",
                "mujoco_afterimage/inspector_zoo.py",
                "mujoco_afterimage/opportunity_audit.py",
                "mujoco_afterimage/meta_afterimage.py",
            )
        },
        "checkpoint_sha256": {
            **{f"meta_field_s{sd}.pt": sha256_file(RUN_DIR / f"meta_field_s{sd}.pt") for sd in SEEDS},
            **{f"single_field_{sp.name}.pt": sha256_file(RUN_DIR / f"single_field_{sp.name}.pt") for sp in TRAIN_INSPECTORS},
        },
        "heldout_split_spec": "80 unseen opposite-hemisphere scenes [180,360) (seeds 92000..92079) x 5 WHOLE HELD-OUT UNSEEN INSPECTORS",
        "val_k16_summary": {k: v["mean_cost"] for k, v in val_k16.items() if not k.startswith("_")},
    }
    (EV_DIR / "manifest_meta_lock.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Lock] SHA-256 lock frozen at {EV_DIR / 'manifest_meta_lock.json'}", flush=True)

    # 5. RUN LOCKED FINAL HELD-OUT EVALUATION ONCE (80 unseen opposite-hemisphere scenes x 5 WHOLE UNSEEN INSPECTORS)!
    print("\n[LOCKED FINAL TEST] Evaluating 80 unseen opposite-hemisphere scenes x 5 HELD-OUT UNSEEN INSPECTORS...", flush=True)
    test_scenes = [sample_meta_scene(92000 + i, split="test_ood") for i in range(80)]
    test_out = evaluate_bank_split(bench, zoo, TEST_INSPECTORS, test_scenes, train_data, probe_pool, single_models, meta_models, device, RUN_DIR / "test_ood_eval_cache.npz")
    bench.close()

    (EV_DIR / "heldout_meta_results.json").write_text(json.dumps({
        "elapsed_sec": round(time.time() - t0, 1),
        "heldout_test_inspectors": [sp.name for sp in TEST_INSPECTORS],
        "n_test_scenes": len(test_scenes),
        "probe_cost_usd": C_PROBE,
        "by_probe_budget": test_out["by_probe_budget"],
    }, indent=2), encoding="utf-8")

    (EV_DIR / "heldout_meta_rows.json").write_text(json.dumps({
        "heldout_test_inspectors": [sp.name for sp in TEST_INSPECTORS],
        "scene_ids": [sc.scene_id for sc in test_scenes],
        "raw_per_scene_costs": test_out["raw_per_scene_costs"],
    }), encoding="utf-8")

    print("\n================ LOCKED HELD-OUT RESULTS (5 UNSEEN INSPECTORS x 80 UNSEEN OPP-HEMI SCENES) ================")
    for k_lbl in ("K=0", "K=4", "K=8", "K=16"):
        bk = test_out["by_probe_budget"][k_lbl]
        print(f"\n--- Probe Budget {k_lbl} (probe cost = ${int(k_lbl.split('=')[1])*C_PROBE:.2f}) ---")
        for m in ("universal_k0", "calib_rays_active", "calib_rich_phys_fixed", "calib_rich_phys_active", "nn_select_fixed", "nn_select_active", "bayes_mix_fixed", "bayes_mix_active", "meta_afterimage_fixed", "meta_afterimage_active", "oracle_known"):
            r = bk[m]
            print(f"  {m:24s} | cost=${r['mean_cost']:.4f} (N25=${r['amortized_cost_N25']:.3f}) | def={r['defect_pct']:5.2f}% | rew={r['rework_pct']:5.2f}%")
        print("  Paired 95% CIs vs meta_afterimage_active:", bk["_paired_ci95_scene_clustered"])

    print("\n--- Per-Held-Out-Inspector Breakdown at K=16 (Active Probes) ---")
    bk16 = test_out["by_probe_budget"]["K=16"]
    for sp in TEST_INSPECTORS:
        nm = sp.name
        print(f"  {nm:26s} | univ=${bk16['universal_k0']['per_inspector'][nm]['mean_cost']:.3f} | rays=${bk16['calib_rays_active']['per_inspector'][nm]['mean_cost']:.3f} | richPhys=${bk16['calib_rich_phys_active']['per_inspector'][nm]['mean_cost']:.3f} | NN=${bk16['nn_select_active']['per_inspector'][nm]['mean_cost']:.3f} | BayesMix=${bk16['bayes_mix_active']['per_inspector'][nm]['mean_cost']:.3f} | Meta=${bk16['meta_afterimage_active']['per_inspector'][nm]['mean_cost']:.3f} | Ora=${bk16['oracle_known']['per_inspector'][nm]['mean_cost']:.3f}")
    print(f"\nTotal elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
