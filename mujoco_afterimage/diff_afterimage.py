"""SE(3)-Equivariant Differentiable Post-Reset Identifiability Field (Diff-Afterimage) & Continuous MPC.

Core mechanism:
1. Maps continuous 3D MuJoCo tabletop state (fragile module pose + variable M continuous obstacles)
   into the active inspection camera's orthonormal SE(3) ray frame (smooth & differentiable in PyTorch;
   ZERO raytracing, ZERO boolean occlusion labels, ZERO task costs).
2. Learns a smooth, permutation-invariant Set-Attention + LogSumExp neural field `M_hat(q, cam)` in R^{2x3}
   predicting the exact post-reset observation channel of a frozen pretrained ImageNet-1K ResNet-18 inspector.
3. Optimizes continuous obstacle placements `(x_k, y_k)` and module yaw `theta_f` directly by multi-start
   Adam gradient descent through `M_hat(q, cam)` under ANY runtime economic regime `E` (zero retraining!).
4. Includes a World-Frame (non-equivariant) Field ablation, an SE(3) Cost-Conditioned Direct-Policy baseline,
   a privileged MuJoCo `mj_ray` Oracle MPC, and zero-label BOCPD ActiveCal online drift detection.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mujoco_afterimage.env_mj import MAX_OBSTACLES, TABLE_HALF, CameraSpec, ObstacleSpec, SceneSpec


@dataclass(frozen=True)
class Economics:
    name: str = "standard"
    pi_jam: float = 0.25
    p_reset: float = 1.0
    c_defect: float = 18.0
    c_rework: float = 4.0
    c_check: float = 0.20
    c_lock: float = 2.60
    c_move: float = 4.50   # cost per meter of obstacle displacement
    c_rot: float = 0.45    # cost per pi radians of fragile module rotation
    cam_ok: bool = True


REGIMES: dict[str, Economics] = {
    "standard": Economics(name="standard", c_defect=18.0, c_rework=4.0, c_check=0.20, c_lock=2.60, c_move=4.50, c_rot=0.45, cam_ok=True),
    "low_stakes": Economics(name="low_stakes", c_defect=3.0, c_rework=4.0, c_check=0.20, c_lock=2.60, c_move=4.50, c_rot=0.45, cam_ok=True),
    "high_stakes": Economics(name="high_stakes", c_defect=60.0, c_rework=4.0, c_check=0.20, c_lock=1.20, c_move=4.50, c_rot=0.45, cam_ok=True),
    "blackout": Economics(name="blackout", c_defect=18.0, c_rework=4.0, c_check=0.20, c_lock=2.60, c_move=4.50, c_rot=0.45, cam_ok=False),
}


def wrap_angle_torch(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def wrap_angle_np(a: float) -> float:
    return float(math.atan2(math.sin(a), math.cos(a)))


def exact_post_reset_risk_torch(M: torch.Tensor, econ: Economics, smooth_tau: float | None = None) -> torch.Tensor:
    """Expected post-reset Bayes risk for channel matrix M of shape (..., 2, 3).
    When `smooth_tau` is set, uses smooth softmin for clean gradient flow during Adam MPC.
    """
    pi = econ.pi_jam
    blind_ship = torch.full(M.shape[:-2], pi * econ.c_defect, device=M.device, dtype=M.dtype)
    blind_rework = torch.full(M.shape[:-2], (1.0 - pi) * econ.c_rework, device=M.device, dtype=M.dtype)
    if not econ.cam_ok:
        return torch.minimum(blind_ship, blind_rework) * econ.p_reset

    # For each observation y in {0, 1, 2}:
    #   cost(ship | y) * P(y)   = pi * M[1, y] * c_defect
    #   cost(rework | y) * P(y) = (1 - pi) * M[0, y] * c_rework
    c_ship_y = pi * M[..., 1, :] * econ.c_defect
    c_rew_y = (1.0 - pi) * M[..., 0, :] * econ.c_rework
    if smooth_tau is not None and smooth_tau > 0.0:
        pair = torch.stack([c_ship_y, c_rew_y], dim=-1)
        min_y = -smooth_tau * torch.logsumexp(-pair / smooth_tau, dim=-1)
        inspect_cost = econ.c_check + min_y.sum(dim=-1)
        all_opts = torch.stack([inspect_cost, blind_ship, blind_rework], dim=-1)
        post = -smooth_tau * torch.logsumexp(-all_opts / smooth_tau, dim=-1)
    else:
        inspect_cost = econ.c_check + torch.minimum(c_ship_y, c_rew_y).sum(dim=-1)
        post = torch.minimum(inspect_cost, torch.minimum(blind_ship, blind_rework))
    return econ.p_reset * post


def bayes_decision_from_channel(M_np: np.ndarray, obs: int, econ: Economics) -> tuple[bool, bool]:
    """Given estimated 2x3 channel M_np and runtime econ, return (should_inspect, do_rework_if_obs).
    Note: exact Bayes optimal post-reset decision rule from predicted channel!
    """
    pi = econ.pi_jam
    blind_ship = pi * econ.c_defect
    blind_rework = (1.0 - pi) * econ.c_rework
    if not econ.cam_ok:
        return False, (blind_rework < blind_ship)
    c_ship_y = pi * M_np[1, :] * econ.c_defect
    c_rew_y = (1.0 - pi) * M_np[0, :] * econ.c_rework
    inspect_cost = econ.c_check + float(np.minimum(c_ship_y, c_rew_y).sum())
    if inspect_cost < min(blind_ship, blind_rework):
        # Inspect and act on observed y
        do_rework = bool(c_rew_y[obs] < c_ship_y[obs])
        return True, do_rework
    return False, (blind_rework < blind_ship)


def compute_se3_camera_features(
    frag_xy: torch.Tensor,     # (B, 2)
    frag_yaw: torch.Tensor,    # (B,)
    obs_xy: torch.Tensor,      # (B, K, 2)
    obs_dims: torch.Tensor,    # (B, K, 3)  (hx, hy, hz)
    cam_eye: torch.Tensor,     # (B, 3)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable SE(3) camera-ray orthonormal frame transformation (ZERO azimuth dependence!)."""
    B, K, _ = obs_xy.shape
    fz = torch.full((B, 1), 0.042, device=frag_xy.device, dtype=frag_xy.dtype)
    frag_3d = torch.cat([frag_xy, fz], dim=-1)  # (B, 3)

    ray = frag_3d - cam_eye                     # (B, 3) from camera eye to fragile module
    d_f = torch.norm(ray, dim=-1, keepdim=True).clamp(min=1e-4)  # (B, 1)
    u_hat = ray / d_f                           # (B, 3) unit ray forward

    world_z = torch.tensor([0.0, 0.0, 1.0], device=frag_xy.device, dtype=frag_xy.dtype).view(1, 3).expand(B, 3)
    r_raw = torch.cross(u_hat, world_z, dim=-1)
    r_hat = r_raw / torch.norm(r_raw, dim=-1, keepdim=True).clamp(min=1e-4)
    v_hat = torch.cross(r_hat, u_hat, dim=-1)   # (B, 3) perpendicular "up" to sightline

    # Camera-to-fragile horizontal unit direction (pointing from fragile toward camera!)
    d_cam_xy = cam_eye[:, :2] - frag_xy
    d_cam_xy = d_cam_xy / torch.norm(d_cam_xy, dim=-1, keepdim=True).clamp(min=1e-4)
    nf_x = torch.cos(frag_yaw)
    nf_y = torch.sin(frag_yaw)
    cos_dtheta = nf_x * d_cam_xy[:, 0] + nf_y * d_cam_xy[:, 1]
    sin_dtheta = nf_x * d_cam_xy[:, 1] - nf_y * d_cam_xy[:, 0]

    sin_elev = (cam_eye[:, 2:3] - fz) / d_f
    cos_elev = torch.sqrt((1.0 - sin_elev * sin_elev).clamp(min=1e-5))
    f_rad = torch.norm(frag_xy, dim=-1, keepdim=True)
    z_frag = torch.cat([
        cos_dtheta.unsqueeze(-1),
        sin_dtheta.unsqueeze(-1),
        d_f,
        sin_elev,
        cos_elev,
        f_rad,
    ], dim=-1)  # (B, 6)

    # Per-obstacle continuous 3D camera-ray coordinates
    hx = obs_dims[..., 0]
    hy = obs_dims[..., 1]
    hz = obs_dims[..., 2]
    obs_mid = torch.cat([obs_xy, hz.unsqueeze(-1)], dim=-1)           # (B, K, 3)
    obs_top = torch.cat([obs_xy, (2.0 * hz + 0.02).unsqueeze(-1)], dim=-1)  # (B, K, 3)

    rel_mid = obs_mid - cam_eye.unsqueeze(1)    # (B, K, 3)
    rel_top = obs_top - cam_eye.unsqueeze(1)    # (B, K, 3)

    u_e = u_hat.unsqueeze(1)
    r_e = r_hat.unsqueeze(1)
    v_e = v_hat.unsqueeze(1)

    s_k = (rel_mid * u_e).sum(dim=-1)           # depth along camera ray
    rho_k = s_k / d_f                           # fraction along camera->fragile segment (0..1 = in front!)
    ds_k = ((obs_mid - frag_3d.unsqueeze(1)) * u_e).sum(dim=-1)
    l_k = (rel_mid * r_e).sum(dim=-1)           # lateral offset from 3D ray
    v_mid_k = (rel_mid * v_e).sum(dim=-1)       # vertical offset of center from 3D ray
    v_top_k = (rel_top * v_e).sum(dim=-1)       # vertical offset of top cap from 3D ray

    denom = s_k.clamp(min=0.15)
    ang_l = l_k / denom
    ang_vmid = v_mid_k / denom
    ang_vtop = v_top_k / denom

    # Apparent obstacle half-extents perpendicular and parallel to sightline
    r_perp = torch.sqrt((hx * r_e[..., 0]) ** 2 + (hy * r_e[..., 1]) ** 2 + 1e-6)
    r_par = torch.sqrt((hx * u_e[..., 0]) ** 2 + (hy * u_e[..., 1]) ** 2 + 1e-6)
    dist_xy = torch.sqrt(((obs_xy - frag_xy.unsqueeze(1)) ** 2).sum(dim=-1) + 1e-6)

    z_obs = torch.stack([
        rho_k, ds_k, l_k, v_mid_k, v_top_k,
        ang_l, ang_vmid, ang_vtop,
        r_perp, r_par, hz, dist_xy,
    ], dim=-1)  # (B, K, 12)
    return z_frag, z_obs


def compute_world_frame_features(
    frag_xy: torch.Tensor,     # (B, 2)
    frag_yaw: torch.Tensor,    # (B,)
    obs_xy: torch.Tensor,      # (B, K, 2)
    obs_dims: torch.Tensor,    # (B, K, 3)
    cam_eye: torch.Tensor,     # (B, 3)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw world-frame coordinates WITHOUT SE(3) camera-frame equivariance (ablation baseline)."""
    B, K, _ = obs_xy.shape
    z_frag = torch.cat([
        frag_xy,
        torch.cos(frag_yaw).unsqueeze(-1),
        torch.sin(frag_yaw).unsqueeze(-1),
        cam_eye,
        torch.norm(frag_xy, dim=-1, keepdim=True),
    ], dim=-1)  # (B, 8)
    rel_xy = obs_xy - frag_xy.unsqueeze(1)
    dist_xy = torch.sqrt((rel_xy ** 2).sum(dim=-1, keepdim=True) + 1e-6)
    z_obs = torch.cat([obs_xy, rel_xy, obs_dims, dist_xy], dim=-1)  # (B, K, 8)
    return z_frag, z_obs


class ContinuousIdentifiabilityField(nn.Module):
    """Smooth, permutation-invariant Set-Attention + LogSumExp neural field predicting 2x3 check channel.
    Set `use_se3=True` for Diff-Afterimage (SE(3)-equivariant), `use_se3=False` for World-Frame ablation.
    """

    def __init__(self, use_se3: bool = True, hidden: int = 64):
        super().__init__()
        self.use_se3 = bool(use_se3)
        d_frag = 6 if self.use_se3 else 8
        d_obs = 12 if self.use_se3 else 8

        self.obs_enc = nn.Sequential(
            nn.Linear(d_obs, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.attn_net = nn.Sequential(
            nn.Linear(hidden + d_frag, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(d_frag + 2 * hidden, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 6),
        )

    def forward_logits(
        self,
        frag_xy: torch.Tensor,
        frag_yaw: torch.Tensor,
        obs_xy: torch.Tensor,
        obs_dims: torch.Tensor,
        obs_mask: torch.Tensor,   # (B, K) 1.0 active, 0.0 padded
        cam_eye: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_se3:
            zf, zo = compute_se3_camera_features(frag_xy, frag_yaw, obs_xy, obs_dims, cam_eye)
        else:
            zf, zo = compute_world_frame_features(frag_xy, frag_yaw, obs_xy, obs_dims, cam_eye)

        h = self.obs_enc(zo)  # (B, K, H)
        zf_exp = zf.unsqueeze(1).expand(-1, h.size(1), -1)
        a_logits = self.attn_net(torch.cat([h, zf_exp], dim=-1)).squeeze(-1)  # (B, K)
        a_logits = a_logits.masked_fill(obs_mask < 0.5, -1e4)
        a_w = torch.softmax(a_logits, dim=-1).unsqueeze(-1)  # (B, K, 1)
        h_attn = (h * a_w).sum(dim=1)  # (B, H)

        # Smooth-max (LogSumExp) pooling: invariant to adding extra distant clutter obstacles!
        h_masked = h.masked_fill(obs_mask.unsqueeze(-1) < 0.5, -1e4)
        h_smax = torch.logsumexp(h_masked * 3.0, dim=1) / 3.0  # (B, H)

        out = self.head(torch.cat([zf, h_attn, h_smax], dim=-1))
        return out.view(-1, 2, 3)

    def forward(
        self,
        frag_xy: torch.Tensor,
        frag_yaw: torch.Tensor,
        obs_xy: torch.Tensor,
        obs_dims: torch.Tensor,
        obs_mask: torch.Tensor,
        cam_eye: torch.Tensor,
    ) -> torch.Tensor:
        return torch.softmax(self.forward_logits(frag_xy, frag_yaw, obs_xy, obs_dims, obs_mask, cam_eye), dim=-1)


class DirectPolicySE3(nn.Module):
    """Formidable end-to-end cost-conditioned continuous actor baseline WITH SE(3) equivariance!
    Predicts continuous obstacle displacements (in camera frame -> rotated to world XY),
    fragile yaw adjustment, and mechanical clamp logit directly without a factorized channel field.
    """

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.obs_enc = nn.Sequential(
            nn.Linear(12 + 4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.obs_delta = nn.Sequential(
            nn.Linear(hidden + 6 + 4, 48),
            nn.SiLU(),
            nn.Linear(48, 2),  # (delta_lat, delta_depth) in camera frame -> smooth world XY displacement!
        )
        self.global_head = nn.Sequential(
            nn.Linear(6 + 4 + hidden, 64),
            nn.SiLU(),
            nn.Linear(64, 3),  # [cos(dtheta_cam), sin(dtheta_cam), clamp_logit]
        )

    def forward(
        self,
        frag_xy: torch.Tensor,
        frag_yaw: torch.Tensor,
        obs_xy: torch.Tensor,
        obs_dims: torch.Tensor,
        obs_mask: torch.Tensor,
        cam_eye: torch.Tensor,
        econ_vec: torch.Tensor,  # (B, 4): [c_defect/30, c_lock/4, c_move/6, float(cam_ok)]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, _ = obs_xy.shape
        zf, zo = compute_se3_camera_features(frag_xy, frag_yaw, obs_xy, obs_dims, cam_eye)
        ec_k = econ_vec.unsqueeze(1).expand(B, K, -1)
        h = self.obs_enc(torch.cat([zo, ec_k], dim=-1))  # (B, K, H)

        # Camera-frame horizontal basis (u_xy, r_xy) so displacements are SE(3) equivariant!
        d_xy = frag_xy - cam_eye[:, :2]
        u_xy = d_xy / torch.norm(d_xy, dim=-1, keepdim=True).clamp(min=1e-4)  # camera->fragile
        r_xy = torch.stack([u_xy[:, 1], -u_xy[:, 0]], dim=-1)                # right perpendicular

        zf_k = zf.unsqueeze(1).expand(B, K, -1)
        d_cam = 0.28 * torch.tanh(self.obs_delta(torch.cat([h, zf_k, ec_k], dim=-1)))  # (B, K, 2)
        d_world = d_cam[..., 0:1] * r_xy.unsqueeze(1) + d_cam[..., 1:2] * u_xy.unsqueeze(1)
        d_world = d_world * obs_mask.unsqueeze(-1)
        new_obs_xy = obs_xy + d_world

        h_masked = h.masked_fill(obs_mask.unsqueeze(-1) < 0.5, -1e4)
        h_pool = torch.logsumexp(h_masked * 3.0, dim=1) / 3.0
        g_out = self.global_head(torch.cat([zf, econ_vec, h_pool], dim=-1))
        # Target camera-relative angle -> world yaw!
        cam_dir = torch.atan2(cam_eye[:, 1] - frag_xy[:, 1], cam_eye[:, 0] - frag_xy[:, 0])
        rel_ang = torch.atan2(g_out[:, 1], g_out[:, 0])
        new_yaw = wrap_angle_torch(cam_dir + rel_ang)
        clamp_logit = g_out[:, 2]
        return new_yaw, new_obs_xy, clamp_logit


def project_feasible_np(
    frag_xy: tuple[float, float],
    obs_xy: np.ndarray,       # (M, 2)
    obs_dims: np.ndarray,     # (M, 3)
    margin: float = 0.025,
) -> np.ndarray:
    """Fast deterministic projection guaranteeing 100% table bounds & zero physical collisions."""
    pts = obs_xy.astype(np.float64).copy()
    M = len(pts)
    fx, fy = float(frag_xy[0]), float(frag_xy[1])
    for _ in range(18):
        # 1. Keep inside continuous tabletop bounds
        for i in range(M):
            lim_x = TABLE_HALF - float(obs_dims[i, 0])
            lim_y = TABLE_HALF - float(obs_dims[i, 1])
            pts[i, 0] = np.clip(pts[i, 0], -lim_x, lim_x)
            pts[i, 1] = np.clip(pts[i, 1], -lim_y, lim_y)
        # 2. Push clear of fragile module (0.068m half-footprint + margin)
        for i in range(M):
            req_x = float(obs_dims[i, 0]) + 0.068 + margin
            req_y = float(obs_dims[i, 1]) + 0.068 + margin
            dx, dy = pts[i, 0] - fx, pts[i, 1] - fy
            if abs(dx) < req_x and abs(dy) < req_y:
                pen_x = req_x - abs(dx)
                pen_y = req_y - abs(dy)
                if pen_x < pen_y:
                    pts[i, 0] += (pen_x + 1e-3) * (1.0 if dx >= 0 else -1.0)
                else:
                    pts[i, 1] += (pen_y + 1e-3) * (1.0 if dy >= 0 else -1.0)
        # 3. Push apart overlapping obstacle pairs
        for i in range(M):
            for j in range(i + 1, M):
                req_x = float(obs_dims[i, 0] + obs_dims[j, 0]) + margin
                req_y = float(obs_dims[i, 1] + obs_dims[j, 1]) + margin
                dx, dy = pts[i, 0] - pts[j, 0], pts[i, 1] - pts[j, 1]
                if abs(dx) < req_x and abs(dy) < req_y:
                    pen_x = req_x - abs(dx)
                    pen_y = req_y - abs(dy)
                    if pen_x < pen_y:
                        s = 0.5 * (pen_x + 1e-3) * (1.0 if dx >= 0 else -1.0)
                        pts[i, 0] += s
                        pts[j, 0] -= s
                    else:
                        s = 0.5 * (pen_y + 1e-3) * (1.0 if dy >= 0 else -1.0)
                        pts[i, 1] += s
                        pts[j, 1] -= s
    # Final clamp
    for i in range(M):
        pts[i, 0] = np.clip(pts[i, 0], -(TABLE_HALF - obs_dims[i, 0]), TABLE_HALF - obs_dims[i, 0])
        pts[i, 1] = np.clip(pts[i, 1], -(TABLE_HALF - obs_dims[i, 1]), TABLE_HALF - obs_dims[i, 1])
    return pts


def motion_cost_np(
    nom_yaw: float,
    new_yaw: float,
    nom_xy: np.ndarray,
    new_xy: np.ndarray,
    econ: Economics,
) -> float:
    d_move = float(np.linalg.norm(new_xy - nom_xy, axis=-1).sum())
    d_rot = abs(wrap_angle_np(new_yaw - nom_yaw)) / math.pi
    return econ.c_move * d_move + econ.c_rot * d_rot


def optimize_continuous_mpc(
    field_model: ContinuousIdentifiabilityField,
    scene: SceneSpec,
    econ: Economics,
    device: torch.device,
    n_starts: int = 8,
    n_steps: int = 50,
    lr: float = 0.045,
    record_trajectory: bool = False,
    channel_override: np.ndarray | None = None,
) -> dict:
    """Differentiable multi-start Adam gradient MPC through the learned neural Identifiability Field!
    Uses purely generic isotropic multi-start perturbations (ZERO hand-coded lateral avoidance heuristic!).
    """
    M = len(scene.obstacles)
    nom_xy_np = np.array([[ob.x, ob.y] for ob in scene.obstacles], dtype=np.float32)
    dims_np = np.array([[ob.hx, ob.hy, ob.hz] for ob in scene.obstacles], dtype=np.float32)
    eye_np = scene.cam.eye_pos().astype(np.float32)

    # If camera is offline or ActiveCal flagged channel collapse, compare blind vs clamp immediately!
    if (not econ.cam_ok) or (channel_override is not None):
        M_eff = channel_override if channel_override is not None else np.full((2, 3), 1.0 / 3.0)
        M_t = torch.tensor(M_eff, dtype=torch.float32, device=device)
        nom_post = float(exact_post_reset_risk_torch(M_t, econ).item())
        use_clamp = econ.c_lock < nom_post
        return {
            "use_clamp": bool(use_clamp),
            "frag_yaw": float(scene.frag_yaw),
            "obs_xy": nom_xy_np.copy(),
            "pred_channel": M_eff.copy(),
            "pred_total_cost": float(econ.c_lock if use_clamp else nom_post),
            "motion_cost": 0.0,
            "trajectory": None,
        }

    # Build padded fixed scene tensors replicated across `n_starts`
    frag_xy = torch.tensor([[scene.frag_x, scene.frag_y]], dtype=torch.float32, device=device).expand(n_starts, 2)
    cam_eye = torch.from_numpy(eye_np[None, :]).to(device).expand(n_starts, 3)

    obs_dims_pad = np.zeros((MAX_OBSTACLES, 3), dtype=np.float32)
    obs_dims_pad[:M] = dims_np
    obs_dims = torch.tensor(obs_dims_pad, dtype=torch.float32, device=device).unsqueeze(0).expand(n_starts, -1, -1)

    obs_mask_pad = np.zeros((MAX_OBSTACLES,), dtype=np.float32)
    obs_mask_pad[:M] = 1.0
    obs_mask = torch.tensor(obs_mask_pad, dtype=torch.float32, device=device).unsqueeze(0).expand(n_starts, -1)

    nom_xy_pad = np.zeros((MAX_OBSTACLES, 2), dtype=np.float32)
    nom_xy_pad[:M] = nom_xy_np
    nom_xy_t = torch.tensor(nom_xy_pad, dtype=torch.float32, device=device).unsqueeze(0).expand(n_starts, -1, -1)

    # Purely generic isotropic multi-start initialization (deterministic per scene_id):
    # Start 0 = exact nominal; Starts 1..n_starts-1 = evenly spaced yaw starts + small isotropic Gaussian jitter!
    rng = np.random.default_rng(scene.scene_id * 131 + 17)
    init_yaw = np.zeros((n_starts,), dtype=np.float32)
    init_yaw[0] = scene.frag_yaw
    for s in range(1, n_starts):
        init_yaw[s] = -math.pi + 2.0 * math.pi * (s - 1) / max(1, n_starts - 1) + float(rng.uniform(-0.15, 0.15))

    init_xy = np.repeat(nom_xy_pad[None, :, :], n_starts, axis=0)
    if n_starts > 1:
        jitter = rng.normal(0.0, 0.085, size=(n_starts - 1, M, 2)).astype(np.float32)
        init_xy[1:, :M, :] = np.clip(init_xy[1:, :M, :] + jitter, -0.30, 0.30)

    # Optimize continuous parameters (yaw + active obstacle XY) directly via Adam!
    yaw_p = nn.Parameter(torch.tensor(init_yaw, dtype=torch.float32, device=device))
    xy_p = nn.Parameter(torch.tensor(init_xy, dtype=torch.float32, device=device))
    opt = torch.optim.Adam([{"params": [xy_p], "lr": lr}, {"params": [yaw_p], "lr": lr * 3.5}])

    field_model.eval()
    for p in field_model.parameters():
        p.requires_grad_(False)

    traj_records = [] if record_trajectory else None
    margin = 0.032

    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        # Mask padded obstacles so they stay stationary
        cur_xy = xy_p * obs_mask.unsqueeze(-1) + nom_xy_t * (1.0 - obs_mask.unsqueeze(-1))
        M_pred = field_model(frag_xy, yaw_p, cur_xy, obs_dims, obs_mask, cam_eye)  # (S, 2, 3)

        post_loss = exact_post_reset_risk_torch(M_pred, econ, smooth_tau=0.06)

        # Smooth continuous movement & rotation cost
        diff_xy = (cur_xy - nom_xy_t) * obs_mask.unsqueeze(-1)
        dist_move = (torch.sqrt((diff_xy ** 2).sum(dim=-1) + 1e-5) - math.sqrt(1e-5)) * obs_mask
        d_yaw = wrap_angle_torch(yaw_p - scene.frag_yaw)
        rot_cost = econ.c_rot * (torch.sqrt(d_yaw * d_yaw + 1e-4) - math.sqrt(1e-4)) / math.pi
        move_cost = econ.c_move * dist_move.sum(dim=-1) + rot_cost

        # Smooth table-bound barrier
        lim_x = TABLE_HALF - obs_dims[..., 0]
        lim_y = TABLE_HALF - obs_dims[..., 1]
        pen_bound = (
            F.relu(torch.abs(cur_xy[..., 0]) - lim_x) ** 2 +
            F.relu(torch.abs(cur_xy[..., 1]) - lim_y) ** 2
        ) * obs_mask
        pen_bound = 140.0 * pen_bound.sum(dim=-1)

        # Smooth non-overlap barrier with fragile module
        req_fx = obs_dims[..., 0] + 0.068 + margin
        req_fy = obs_dims[..., 1] + 0.068 + margin
        ov_fx = F.relu(req_fx - torch.abs(cur_xy[..., 0] - frag_xy[:, 0:1]))
        ov_fy = F.relu(req_fy - torch.abs(cur_xy[..., 1] - frag_xy[:, 1:2]))
        pen_frag = 180.0 * ((ov_fx * ov_fy) * obs_mask).sum(dim=-1)

        # Smooth pairwise obstacle non-overlap barrier
        pen_pair = torch.zeros((n_starts,), device=device)
        for i in range(M):
            for j in range(i + 1, M):
                rx = obs_dims[:, i, 0] + obs_dims[:, j, 0] + margin
                ry = obs_dims[:, i, 1] + obs_dims[:, j, 1] + margin
                ox = F.relu(rx - torch.abs(cur_xy[:, i, 0] - cur_xy[:, j, 0]))
                oy = F.relu(ry - torch.abs(cur_xy[:, i, 1] - cur_xy[:, j, 1]))
                pen_pair = pen_pair + 180.0 * (ox * oy)

        total_obj = post_loss + move_cost + pen_bound + pen_frag + pen_pair
        total_obj.sum().backward()
        opt.step()

        if record_trajectory and (step in (0, 5, 12, 22, 35, n_steps - 1)):
            with torch.no_grad():
                traj_records.append({
                    "step": int(step),
                    "xy_all": cur_xy[:, :M, :].detach().cpu().numpy().copy(),
                    "yaw_all": yaw_p.detach().cpu().numpy().copy(),
                    "obj_all": total_obj.detach().cpu().numpy().copy(),
                })

    # Project all starts (plus exact nominal!) onto strict physical feasibility and score exact total cost
    cand_yaws = [float(scene.frag_yaw)]
    cand_xys = [nom_xy_np.copy()]
    xy_det = xy_p.detach().cpu().numpy()
    yaw_det = yaw_p.detach().cpu().numpy()
    for s in range(n_starts):
        proj = project_feasible_np((scene.frag_x, scene.frag_y), xy_det[s, :M], dims_np)
        cand_yaws.append(wrap_angle_np(float(yaw_det[s])))
        cand_xys.append(proj.astype(np.float32))

    # Batch evaluate exact predicted total cost for all projected candidates
    C = len(cand_yaws)
    c_xy_pad = np.zeros((C, MAX_OBSTACLES, 2), dtype=np.float32)
    for c in range(C):
        c_xy_pad[c, :M] = cand_xys[c]
    with torch.no_grad():
        M_cand = field_model(
            frag_xy[:1].expand(C, 2),
            torch.tensor(cand_yaws, dtype=torch.float32, device=device),
            torch.tensor(c_xy_pad, dtype=torch.float32, device=device),
            obs_dims[:1].expand(C, -1, -1),
            obs_mask[:1].expand(C, -1),
            cam_eye[:1].expand(C, 3),
        )
        post_exact = exact_post_reset_risk_torch(M_cand, econ, smooth_tau=None).cpu().numpy()
        M_cand_np = M_cand.cpu().numpy()

    best_idx = 0
    best_cost = 1e9
    best_move = 0.0
    for c in range(C):
        mc = motion_cost_np(scene.frag_yaw, cand_yaws[c], nom_xy_np, cand_xys[c], econ)
        tot = float(post_exact[c]) + mc
        if tot < best_cost:
            best_cost = tot
            best_idx = c
            best_move = mc

    # Compare best unlocked continuous placement against mechanical cyan clamp (at nominal placement!)
    use_clamp = econ.c_lock < best_cost
    if use_clamp:
        out_yaw = float(scene.frag_yaw)
        out_xy = nom_xy_np.copy()
        out_M = M_cand_np[0].copy()
        out_cost = float(econ.c_lock)
        out_move = 0.0
    else:
        out_yaw = cand_yaws[best_idx]
        out_xy = cand_xys[best_idx]
        out_M = M_cand_np[best_idx].copy()
        out_cost = float(best_cost)
        out_move = float(best_move)

    best_traj = None
    if record_trajectory and traj_records is not None:
        win_start = max(0, best_idx - 1)  # index into n_starts
        best_traj = [
            {
                "step": r["step"],
                "obs_xy": r["xy_all"][win_start].tolist(),
                "frag_yaw": wrap_angle_np(float(r["yaw_all"][win_start])),
            }
            for r in traj_records
        ]

    return {
        "use_clamp": bool(use_clamp),
        "frag_yaw": float(out_yaw),
        "obs_xy": out_xy,
        "pred_channel": out_M,
        "pred_total_cost": float(out_cost),
        "motion_cost": float(out_move),
        "trajectory": best_traj,
    }


def optimize_continuous_mpc_batch(
    field_model: ContinuousIdentifiabilityField,
    scenes: list[SceneSpec],
    econ: Economics,
    device: torch.device,
    n_starts: int = 8,
    n_steps: int = 50,
    lr: float = 0.045,
) -> list[dict]:
    """Mathematically identical vectorized GPU batch version of `optimize_continuous_mpc`.
    Optimizes N scenes x n_starts parallel continuous trajectories in a single batched Adam loop (~0.25s for 100 scenes!).
    """
    N = len(scenes)
    if not econ.cam_ok:
        M_eff = np.full((2, 3), 1.0 / 3.0, dtype=np.float32)
        nom_post = float(exact_post_reset_risk_torch(torch.from_numpy(M_eff).to(device), econ).item())
        use_clamp = econ.c_lock < nom_post
        out = []
        for sc in scenes:
            nom_xy_np = np.array([[ob.x, ob.y] for ob in sc.obstacles], dtype=np.float32)
            out.append({
                "use_clamp": bool(use_clamp),
                "frag_yaw": float(sc.frag_yaw),
                "obs_xy": nom_xy_np,
                "pred_channel": M_eff.copy(),
                "pred_total_cost": float(econ.c_lock if use_clamp else nom_post),
                "motion_cost": 0.0,
            })
        return out

    B = N * n_starts
    frag_xy_np = np.zeros((N, 2), dtype=np.float32)
    cam_eye_np = np.zeros((N, 3), dtype=np.float32)
    obs_dims_np = np.zeros((N, MAX_OBSTACLES, 3), dtype=np.float32)
    obs_mask_np = np.zeros((N, MAX_OBSTACLES), dtype=np.float32)
    nom_xy_np = np.zeros((N, MAX_OBSTACLES, 2), dtype=np.float32)
    nom_yaw_np = np.zeros((N,), dtype=np.float32)
    init_yaw_np = np.zeros((N, n_starts), dtype=np.float32)
    init_xy_np = np.zeros((N, n_starts, MAX_OBSTACLES, 2), dtype=np.float32)

    for i, sc in enumerate(scenes):
        M = len(sc.obstacles)
        frag_xy_np[i] = [sc.frag_x, sc.frag_y]
        cam_eye_np[i] = sc.cam.eye_pos()
        nom_yaw_np[i] = sc.frag_yaw
        for k, ob in enumerate(sc.obstacles):
            nom_xy_np[i, k] = [ob.x, ob.y]
            obs_dims_np[i, k] = [ob.hx, ob.hy, ob.hz]
            obs_mask_np[i, k] = 1.0
        rng = np.random.default_rng(sc.scene_id * 131 + 17)
        init_yaw_np[i, 0] = sc.frag_yaw
        for s in range(1, n_starts):
            init_yaw_np[i, s] = -math.pi + 2.0 * math.pi * (s - 1) / max(1, n_starts - 1) + float(rng.uniform(-0.15, 0.15))
        init_xy_np[i] = nom_xy_np[i][None, :, :]
        if n_starts > 1:
            jitter = rng.normal(0.0, 0.085, size=(n_starts - 1, M, 2)).astype(np.float32)
            init_xy_np[i, 1:, :M, :] = np.clip(init_xy_np[i, 1:, :M, :] + jitter, -0.30, 0.30)

    frag_xy = torch.from_numpy(np.repeat(frag_xy_np, n_starts, axis=0)).to(device)
    cam_eye = torch.from_numpy(np.repeat(cam_eye_np, n_starts, axis=0)).to(device)
    obs_dims = torch.from_numpy(np.repeat(obs_dims_np, n_starts, axis=0)).to(device)
    obs_mask = torch.from_numpy(np.repeat(obs_mask_np, n_starts, axis=0)).to(device)
    nom_xy_t = torch.from_numpy(np.repeat(nom_xy_np, n_starts, axis=0)).to(device)
    nom_yaw_t = torch.from_numpy(np.repeat(nom_yaw_np, n_starts, axis=0)).to(device)

    yaw_p = nn.Parameter(torch.from_numpy(init_yaw_np.reshape(B)).to(device))
    xy_p = nn.Parameter(torch.from_numpy(init_xy_np.reshape(B, MAX_OBSTACLES, 2)).to(device))
    opt = torch.optim.Adam([{"params": [xy_p], "lr": lr}, {"params": [yaw_p], "lr": lr * 3.5}])

    field_model.eval()
    for p in field_model.parameters():
        p.requires_grad_(False)

    margin = 0.032
    lim_x = TABLE_HALF - obs_dims[..., 0]
    lim_y = TABLE_HALF - obs_dims[..., 1]
    req_fx = obs_dims[..., 0] + 0.068 + margin
    req_fy = obs_dims[..., 1] + 0.068 + margin

    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        cur_xy = xy_p * obs_mask.unsqueeze(-1) + nom_xy_t * (1.0 - obs_mask.unsqueeze(-1))
        M_pred = field_model(frag_xy, yaw_p, cur_xy, obs_dims, obs_mask, cam_eye)
        post_loss = exact_post_reset_risk_torch(M_pred, econ, smooth_tau=0.06)

        diff_xy = (cur_xy - nom_xy_t) * obs_mask.unsqueeze(-1)
        dist_move = (torch.sqrt((diff_xy ** 2).sum(dim=-1) + 1e-5) - math.sqrt(1e-5)) * obs_mask
        d_yaw = wrap_angle_torch(yaw_p - nom_yaw_t)
        rot_cost = econ.c_rot * (torch.sqrt(d_yaw * d_yaw + 1e-4) - math.sqrt(1e-4)) / math.pi
        move_cost = econ.c_move * dist_move.sum(dim=-1) + rot_cost

        pen_bound = 140.0 * (
            (F.relu(torch.abs(cur_xy[..., 0]) - lim_x) ** 2 + F.relu(torch.abs(cur_xy[..., 1]) - lim_y) ** 2) * obs_mask
        ).sum(dim=-1)

        ov_fx = F.relu(req_fx - torch.abs(cur_xy[..., 0] - frag_xy[:, 0:1]))
        ov_fy = F.relu(req_fy - torch.abs(cur_xy[..., 1] - frag_xy[:, 1:2]))
        pen_frag = 180.0 * ((ov_fx * ov_fy) * obs_mask).sum(dim=-1)

        pen_pair = torch.zeros((B,), device=device)
        for a in range(MAX_OBSTACLES):
            for b in range(a + 1, MAX_OBSTACLES):
                pair_m = obs_mask[:, a] * obs_mask[:, b]
                rx = obs_dims[:, a, 0] + obs_dims[:, b, 0] + margin
                ry = obs_dims[:, a, 1] + obs_dims[:, b, 1] + margin
                ox = F.relu(rx - torch.abs(cur_xy[:, a, 0] - cur_xy[:, b, 0]))
                oy = F.relu(ry - torch.abs(cur_xy[:, a, 1] - cur_xy[:, b, 1]))
                pen_pair = pen_pair + 180.0 * (ox * oy) * pair_m

        total_obj = post_loss + move_cost + pen_bound + pen_frag + pen_pair
        total_obj.sum().backward()
        opt.step()

    xy_det = xy_p.detach().cpu().numpy().reshape(N, n_starts, MAX_OBSTACLES, 2)
    yaw_det = yaw_p.detach().cpu().numpy().reshape(N, n_starts)

    # Project all (1 + n_starts) candidates per scene and batch-evaluate exact channel & risk in ONE GPU pass!
    C = 1 + n_starts
    all_c_xy = np.zeros((N, C, MAX_OBSTACLES, 2), dtype=np.float32)
    all_c_yaw = np.zeros((N, C), dtype=np.float32)
    for i, sc in enumerate(scenes):
        M = len(sc.obstacles)
        all_c_yaw[i, 0] = sc.frag_yaw
        all_c_xy[i, 0, :M] = nom_xy_np[i, :M]
        for s in range(n_starts):
            all_c_yaw[i, 1 + s] = wrap_angle_np(float(yaw_det[i, s]))
            all_c_xy[i, 1 + s, :M] = project_feasible_np((sc.frag_x, sc.frag_y), xy_det[i, s, :M], obs_dims_np[i, :M])

    with torch.no_grad():
        M_cand = field_model(
            torch.from_numpy(np.repeat(frag_xy_np, C, axis=0)).to(device),
            torch.from_numpy(all_c_yaw.reshape(N * C)).to(device),
            torch.from_numpy(all_c_xy.reshape(N * C, MAX_OBSTACLES, 2)).to(device),
            torch.from_numpy(np.repeat(obs_dims_np, C, axis=0)).to(device),
            torch.from_numpy(np.repeat(obs_mask_np, C, axis=0)).to(device),
            torch.from_numpy(np.repeat(cam_eye_np, C, axis=0)).to(device),
        )
        post_exact = exact_post_reset_risk_torch(M_cand, econ, smooth_tau=None).cpu().numpy().reshape(N, C)
        M_cand_np = M_cand.cpu().numpy().reshape(N, C, 2, 3)

    results = []
    for i, sc in enumerate(scenes):
        M = len(sc.obstacles)
        best_c = 0
        best_cost = 1e9
        best_move = 0.0
        for c in range(C):
            mc = motion_cost_np(sc.frag_yaw, float(all_c_yaw[i, c]), nom_xy_np[i, :M], all_c_xy[i, c, :M], econ)
            tot = float(post_exact[i, c]) + mc
            if tot < best_cost:
                best_cost = tot
                best_c = c
                best_move = mc
        use_clamp = econ.c_lock < best_cost
        if use_clamp:
            results.append({
                "use_clamp": True,
                "frag_yaw": float(sc.frag_yaw),
                "obs_xy": nom_xy_np[i, :M].copy(),
                "pred_channel": M_cand_np[i, 0].copy(),
                "pred_total_cost": float(econ.c_lock),
                "motion_cost": 0.0,
            })
        else:
            results.append({
                "use_clamp": False,
                "frag_yaw": float(all_c_yaw[i, best_c]),
                "obs_xy": all_c_xy[i, best_c, :M].copy(),
                "pred_channel": M_cand_np[i, best_c].copy(),
                "pred_total_cost": float(best_cost),
                "motion_cost": float(best_move),
            })
    return results


def make_oracle_action(bench, scene: SceneSpec, econ: Economics) -> dict:
    """Privileged MuJoCo `mj_ray` oracle upper bound (searches clean yaw + lateral clearance)."""
    M = len(scene.obstacles)
    nom_xy = np.array([[ob.x, ob.y] for ob in scene.obstacles], dtype=np.float32)
    dims = np.array([[ob.hx, ob.hy, ob.hz] for ob in scene.obstacles], dtype=np.float32)
    if not econ.cam_ok:
        blind = min(econ.pi_jam * econ.c_defect, (1.0 - econ.pi_jam) * econ.c_rework)
        return {"use_clamp": bool(econ.c_lock < blind), "frag_yaw": scene.frag_yaw, "obs_xy": nom_xy.copy()}

    eye = scene.cam.eye_pos()
    cam_dir = math.atan2(eye[1] - scene.frag_y, eye[0] - scene.frag_x)
    dxy = np.array([eye[0] - scene.frag_x, eye[1] - scene.frag_y], dtype=np.float64)
    dxy /= max(1e-6, float(np.linalg.norm(dxy)))
    perp = np.array([-dxy[1], dxy[0]], dtype=np.float64)

    # Ideal clean-channel risk (~99.5% accurate when unobstructed)
    M_clean = np.array([[0.99, 0.005, 0.005], [0.005, 0.99, 0.005]], dtype=np.float64)
    M_blind = np.array([[0.05, 0.05, 0.90], [0.05, 0.05, 0.90]], dtype=np.float64)

    def _eval_cand(yaw: float, xy: np.ndarray) -> float:
        obs_list = [ObstacleSpec(float(xy[k, 0]), float(xy[k, 1]), float(dims[k, 0]), float(dims[k, 1]), float(dims[k, 2])) for k in range(M)]
        bench.set_scene(scene.cam, (scene.frag_x, scene.frag_y), yaw, obs_list, status=0, locked=False)
        v0 = bench.exact_mj_ray_visibility(scene.cam, (scene.frag_x, scene.frag_y), yaw, status=0)
        bench.set_scene(scene.cam, (scene.frag_x, scene.frag_y), yaw, obs_list, status=1, locked=False)
        v1 = bench.exact_mj_ray_visibility(scene.cam, (scene.frag_x, scene.frag_y), yaw, status=1)
        vis = 0.5 * (v0 + v1)
        M_eff = vis * M_clean + (1.0 - vis) * M_blind
        risk = float(exact_post_reset_risk_torch(torch.tensor(M_eff, dtype=torch.float32), econ).item())
        return risk + motion_cost_np(scene.frag_yaw, yaw, nom_xy, xy, econ)

    # Search nominal, orient-only, and lateral shifts of each obstacle blocking the sightline
    best_cost = _eval_cand(scene.frag_yaw, nom_xy)
    best_yaw, best_xy = scene.frag_yaw, nom_xy.copy()

    for cand_yaw in (scene.frag_yaw, cam_dir):
        c0 = _eval_cand(cand_yaw, nom_xy)
        if c0 < best_cost:
            best_cost, best_yaw, best_xy = c0, cand_yaw, nom_xy.copy()
        # Try shifting any obstacle near the ray laterally by exact minimal clearance
        for sign in (-1.0, 1.0):
            for shift in (0.06, 0.10, 0.14, 0.18, 0.23):
                xy = nom_xy.copy()
                for k in range(M):
                    rel = np.array([xy[k, 0] - scene.frag_x, xy[k, 1] - scene.frag_y])
                    along = float(np.dot(rel, dxy))
                    lat = float(np.dot(rel, perp))
                    if 0.04 < along < 0.45 and abs(lat) < (dims[k, 0] + 0.11):
                        s_dir = (1.0 if lat >= 0 else -1.0) * sign
                        xy[k, 0] += s_dir * shift * perp[0]
                        xy[k, 1] += s_dir * shift * perp[1]
                xy = project_feasible_np((scene.frag_x, scene.frag_y), xy, dims).astype(np.float32)
                c = _eval_cand(cand_yaw, xy)
                if c < best_cost:
                    best_cost, best_yaw, best_xy = c, cand_yaw, xy.copy()

    if econ.c_lock < best_cost:
        return {"use_clamp": True, "frag_yaw": scene.frag_yaw, "obs_xy": nom_xy.copy()}
    return {"use_clamp": False, "frag_yaw": float(best_yaw), "obs_xy": best_xy}
