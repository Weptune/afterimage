"""Afterimage-TTT: Test-Time MAP Adaptation on a Learned Differentiable SE(3) Perceptual Basis.

Addresses the exact empirical finding from our Phase-1 locked study:
- Purely amortized in-context encoders (`Meta-Afterimage Amortized`), `NN-Select`, and `Bayes-Mix`
  overfit to the 7-inspector training simplex and miss spontaneous out-of-distribution failure modes
  in held-out architectures (e.g., independently trained MobileNetV3-Small collapsing on cast shadows
  and behind-target red bands).
- `Afterimage-TTT` learns a compact, 100% differentiable SE(3) perceptual basis `phi_theta(q, cam, light)`
  strictly on the 7 training inspectors (ZERO MuJoCo raytracing at deployment!), selects `K` probes via
  Bayesian D-Optimal experimental design (spanning all orthogonal perceptual axes without assuming the
  new inspector lies inside the training simplex), and performs fast (~4 ms) test-time MAP logistic
  adaptation of a linear channel head directly on the `K` probe responses.
- Evaluated ONCE on a BRAND-NEW fresh held-out opposite-hemisphere split (`seeds 95000..95079`, n=80)
  x ALL 5 WHOLE HELD-OUT UNSEEN INSPECTORS, on BOTH the exact shared 32-candidate bank AND continuous
  differentiable Adam gradient MPC (zero candidate bank, zero ray queries!).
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
from mujoco_afterimage.meta_afterimage import (
    C_PROBE,
    EV_DIR,
    RUN_DIR,
    SEEDS,
    TEST_INSPECTORS,
    TRAIN_INSPECTORS,
    MetaAfterimageField,
    SceneEncoderSE3,
    SingleInspectorFieldSE3,
    build_calibration_probe_pool,
    build_meta_candidate_bank,
    collect_meta_rollouts,
    compute_meta_se3_features,
    expected_cost_from_channel_np,
    extract_rich_phys_vec,
    fit_calibrated_rays_only,
    fit_calibrated_rich_physics,
    pack_config_arrays,
    paired_bootstrap_ci,
    select_active_probes_js,
    sha256_file,
    train_meta_afterimage_seed,
    train_single_inspector_fields,
)


class SE3BasisNet(nn.Module):
    """Differentiable SE(3) Perceptual Basis Network (ZERO raytracing at deployment!).
    Combines an 8-dim learned multi-inspector SE(3) bottleneck with 5 smooth differentiable
    camera/light/red-band coordinate invariants -> 14-dim basis (including bias) for fast
    test-time MAP logistic adaptation + smooth continuous Adam gradient MPC!
    """

    def __init__(self, n_train_insp: int = 7, learn_dim: int = 8):
        super().__init__()
        self.learn_dim = learn_dim
        self.basis_dim = 1 + learn_dim + 5  # 14 dims total
        self.enc = SceneEncoderSE3(hidden=64)
        self.bottleneck = nn.Sequential(
            nn.Linear(96, 48), nn.SiLU(),
            nn.Linear(48, learn_dim), nn.Tanh(),
        )
        # Multi-head linear classifiers during training (one per training inspector, 2 states x 3 reports)
        self.train_heads = nn.Linear(self.basis_dim, n_train_insp * 6, bias=False)

    def basis(self, fxy, fyaw, oxy, odim, omask, ored, ceye, lpos) -> torch.Tensor:
        """Compute smooth, 100% differentiable 14-dim perceptual basis (ZERO raytracing!)."""
        B = fxy.size(0)
        h = self.enc(fxy, fyaw, oxy, odim, omask, ored, ceye, lpos)
        b_learn = self.bottleneck(h)  # (B, 8)

        # 5 smooth differentiable SE(3) geometric coordinate summaries (pure pose math, ZERO mj_ray!)
        zf, zo = compute_meta_se3_features(fxy, fyaw, oxy, odim, ored, ceye, lpos)
        cos_c = zf[:, 0:1]
        abs_sin_c = zf[:, 2:3]
        # Smooth foreground ray proximity (infront_c * gaussian(lat_c))
        lc = zo[..., 1]
        infront_c = zo[..., 6]
        r_perp = zo[..., 11]
        fg_prox = (infront_c * torch.exp(-0.5 * (lc / (r_perp + 0.055)) ** 2) * omask).max(dim=1, keepdim=True).values
        # Smooth key-light shadow ray proximity (infront_l * gaussian(lat_l))
        ll = zo[..., 8]
        infront_l = zo[..., 10]
        sh_prox = (infront_l * torch.exp(-0.5 * (ll / (r_perp + 0.055)) ** 2) * omask).max(dim=1, keepdim=True).values
        # Smooth behind-target red-band proximity (obs_red * behind_c * gaussian(lat_c))
        red_behind = zo[..., 15]
        bg_red_prox = (red_behind * torch.exp(-0.5 * (lc / (r_perp + 0.065)) ** 2) * omask).max(dim=1, keepdim=True).values

        ones = torch.ones((B, 1), device=fxy.device, dtype=fxy.dtype)
        return torch.cat([ones, b_learn, cos_c, abs_sin_c, fg_prox, sh_prox, bg_red_prox], dim=-1)  # (B, 14)

    def forward_train_heads(self, fxy, fyaw, oxy, odim, omask, ored, ceye, lpos) -> torch.Tensor:
        phi = self.basis(fxy, fyaw, oxy, odim, omask, ored, ceye, lpos)
        return self.train_heads(phi).view(fxy.size(0), -1, 2, 3)


def train_se3_basis_seed(train_data: dict, seed: int, device: torch.device, epochs: int = 120) -> SE3BasisNet:
    ckpt = RUN_DIR / f"se3_basis_s{seed}.pt"
    net = SE3BasisNet(n_train_insp=len(TRAIN_INSPECTORS), learn_dim=8).to(device)
    if ckpt.exists():
        net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        net.eval()
        return net

    torch.manual_seed(seed)
    np.random.seed(seed)
    keys = ("frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "obs_red", "cam_eye", "light_pos")
    td = [torch.from_numpy(train_data[k]).to(device) for k in keys]
    reps = torch.from_numpy(train_data["reps"]).to(device)  # (7, N, 2)
    N = td[0].size(0)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        net.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, 128):
            idx = perm[i : i + 128]
            opt.zero_grad(set_to_none=True)
            lg = net.forward_train_heads(*(t[idx] for t in td))  # (B, 7, 2, 3)
            # Multi-inspector cross-entropy across all 7 training inspectors simultaneously!
            r_b = reps[:, idx, :].permute(1, 0, 2)  # (B, 7, 2)
            loss = 0.5 * (
                F.cross_entropy(lg[:, :, 0, :].reshape(-1, 3), r_b[:, :, 0].reshape(-1)) +
                F.cross_entropy(lg[:, :, 1, :].reshape(-1, 3), r_b[:, :, 1].reshape(-1))
            )
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    torch.save(net.state_dict(), ckpt)
    return net


def select_d_optimal_probes(phi_pool: np.ndarray, K: int, reg: float = 0.5) -> list[int]:
    """Bayesian D-Optimal Active Probe Selection over the SE(3) basis `phi_pool` (P, d):
    Greedily picks K probes maximizing log det(reg * I + sum phi_j phi_j^T) — spans EVERY
    perceptual axis (occlusion, angle, silhouette, shadow, red-band) orthogonally WITHOUT
    assuming the new inspector lies inside the 7-inspector training simplex!"""
    if K == 0:
        return []
    P, d = phi_pool.shape
    cov = np.eye(d, dtype=np.float64) * reg
    chosen: list[int] = []
    avail = set(range(P))
    for _ in range(K):
        cov_inv = np.linalg.inv(cov)
        best_j, best_gain = -1, -1e9
        for j in sorted(avail):
            v = phi_pool[j].astype(np.float64)
            gain = float(v @ cov_inv @ v)  # exact rank-1 matrix determinant lemma gain!
            if gain > best_gain:
                best_gain, best_j = gain, j
        chosen.append(best_j)
        avail.remove(best_j)
        v = phi_pool[best_j].astype(np.float64)
        cov += np.outer(v, v)
    return chosen


def fit_map_linear_head(
    phi_train: np.ndarray,    # (N_tr, d)
    reps_train: np.ndarray,   # (7, N_tr, 2)
    phi_probes: np.ndarray,   # (K, d)
    reps_probes: np.ndarray,  # (K, 2)
    l2_prior: float = 1.2,
    prior_cache: dict | None = None,
    cache_key: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Fast (~3 ms) test-time MAP logistic adaptation of linear head W in R^{d x 3} shrunk toward
    the mean 7-train-inspector prior weights W_prior!"""
    d = phi_train.shape[1]
    if prior_cache is not None and cache_key in prior_cache:
        W0_p, W1_p = prior_cache[cache_key]
    else:
        X_tr = torch.from_numpy(phi_train)
        r_tr = torch.from_numpy(reps_train)
        Wp = []
        for st in (0, 1):
            W = nn.Parameter(torch.zeros(d, 3))
            opt = torch.optim.LBFGS([W], lr=0.6, max_iter=40)
            y_all = r_tr[:, :, st].reshape(-1)
            X_all = X_tr.unsqueeze(0).expand(r_tr.size(0), -1, -1).reshape(-1, d)
            def _cl():
                opt.zero_grad()
                loss = F.cross_entropy(X_all @ W, y_all) + 0.01 * (W ** 2).sum()
                loss.backward()
                return loss
            opt.step(_cl)
            Wp.append(W.detach().numpy().copy())
        W0_p, W1_p = Wp[0], Wp[1]
        if prior_cache is not None:
            prior_cache[cache_key] = (W0_p, W1_p)

    if len(phi_probes) == 0:
        return W0_p.copy(), W1_p.copy()

    Xp = torch.from_numpy(phi_probes)
    rp = torch.from_numpy(reps_probes)
    out = []
    for st, Wp_np in ((0, W0_p), (1, W1_p)):
        Wp = torch.from_numpy(Wp_np)
        W = nn.Parameter(Wp.clone())
        opt = torch.optim.LBFGS([W], lr=0.5, max_iter=35)
        ys = rp[:, st]
        def _cl():
            opt.zero_grad()
            loss = F.cross_entropy(Xp @ W, ys, reduction="sum") + 0.5 * l2_prior * ((W - Wp) ** 2).sum()
            loss.backward()
            return loss
        opt.step(_cl)
        out.append(W.detach().numpy().copy())
    return out[0], out[1]


def optimize_ttt_continuous_mpc_batch(
    basis_net: SE3BasisNet,
    W0_np: np.ndarray,   # (14, 3)
    W1_np: np.ndarray,   # (14, 3)
    scenes: list[MetaScene],
    device: torch.device,
    n_starts: int = 8,
    n_steps: int = 50,
    lr: float = 0.045,
) -> list[dict]:
    """Continuous differentiable Adam gradient MPC directly through the MAP-adapted SE(3) field!
    ZERO candidate bank, ZERO MuJoCo ray queries at deployment!"""
    N = len(scenes)
    B = N * n_starts
    W0 = torch.from_numpy(W0_np).to(device)
    W1 = torch.from_numpy(W1_np).to(device)

    fxy_np = np.zeros((N, 2), dtype=np.float32)
    ceye_np = np.zeros((N, 3), dtype=np.float32)
    lpos_np = np.zeros((N, 3), dtype=np.float32)
    odim_np = np.zeros((N, MAX_OBSTACLES, 3), dtype=np.float32)
    omask_np = np.zeros((N, MAX_OBSTACLES), dtype=np.float32)
    ored_np = np.zeros((N, MAX_OBSTACLES), dtype=np.float32)
    nom_xy_np = np.zeros((N, MAX_OBSTACLES, 2), dtype=np.float32)
    nom_yaw_np = np.zeros((N,), dtype=np.float32)
    init_yaw_np = np.zeros((N, n_starts), dtype=np.float32)
    init_xy_np = np.zeros((N, n_starts, MAX_OBSTACLES, 2), dtype=np.float32)

    for i, sc in enumerate(scenes):
        M = len(sc.obstacles)
        fxy_np[i] = [sc.frag_x, sc.frag_y]
        ceye_np[i] = sc.cam.eye_pos()
        lpos_np[i] = sc.light_pos
        nom_yaw_np[i] = sc.frag_yaw
        for k, o in enumerate(sc.obstacles):
            nom_xy_np[i, k] = [o.x, o.y]
            odim_np[i, k] = [o.hx, o.hy, o.hz]
            omask_np[i, k] = 1.0
            ored_np[i, k] = 1.0 if o.has_red_band else 0.0
        rng = np.random.default_rng(sc.scene_id * 73 + 9)
        init_yaw_np[i, 0] = sc.frag_yaw
        for s in range(1, n_starts):
            init_yaw_np[i, s] = -math.pi + 2.0 * math.pi * (s - 1) / max(1, n_starts - 1)
        init_xy_np[i] = nom_xy_np[i][None, :, :]
        init_xy_np[i, 1:, :M, :] = np.clip(init_xy_np[i, 1:, :M, :] + rng.normal(0.0, 0.075, size=(n_starts - 1, M, 2)), -0.30, 0.30)

    fxy = torch.from_numpy(np.repeat(fxy_np, n_starts, axis=0)).to(device)
    ceye = torch.from_numpy(np.repeat(ceye_np, n_starts, axis=0)).to(device)
    lpos = torch.from_numpy(np.repeat(lpos_np, n_starts, axis=0)).to(device)
    odim = torch.from_numpy(np.repeat(odim_np, n_starts, axis=0)).to(device)
    omask = torch.from_numpy(np.repeat(omask_np, n_starts, axis=0)).to(device)
    ored = torch.from_numpy(np.repeat(ored_np, n_starts, axis=0)).to(device)
    nom_xy_t = torch.from_numpy(np.repeat(nom_xy_np, n_starts, axis=0)).to(device)
    nom_yaw_t = torch.from_numpy(np.repeat(nom_yaw_np, n_starts, axis=0)).to(device)

    yaw_p = nn.Parameter(torch.from_numpy(init_yaw_np.reshape(B)).to(device))
    xy_p = nn.Parameter(torch.from_numpy(init_xy_np.reshape(B, MAX_OBSTACLES, 2)).to(device))
    opt = torch.optim.Adam([{"params": [xy_p], "lr": lr}, {"params": [yaw_p], "lr": lr * 3.5}])

    basis_net.eval()
    for p in basis_net.parameters():
        p.requires_grad_(False)

    margin = 0.028
    lim_x = TABLE_HALF - odim[..., 0]
    lim_y = TABLE_HALF - odim[..., 1]
    req_fx = odim[..., 0] + 0.088 + margin
    req_fy = odim[..., 1] + 0.088 + margin

    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        cur_xy = xy_p * omask.unsqueeze(-1) + nom_xy_t * (1.0 - omask.unsqueeze(-1))
        phi = basis_net.basis(fxy, yaw_p, cur_xy, odim, omask, ored, ceye, lpos)  # (B, 14)
        p0 = torch.softmax(phi @ W0, dim=-1)
        p1 = torch.softmax(phi @ W1, dim=-1)
        # Common recovery rule expected post-reset loss: C_check + (1-pi)*(1-p0[0])*C_rework + pi*p1[0]*C_defect
        post = C_CHECK + (1.0 - PI_JAM) * (1.0 - p0[:, 0]) * C_REWORK + PI_JAM * p1[:, 0] * C_DEFECT

        diff_xy = (cur_xy - nom_xy_t) * omask.unsqueeze(-1)
        dist_m = (torch.sqrt((diff_xy ** 2).sum(dim=-1) + 1e-5) - math.sqrt(1e-5)) * omask
        dy = torch.atan2(torch.sin(yaw_p - nom_yaw_t), torch.cos(yaw_p - nom_yaw_t))
        mc = C_MOVE * dist_m.sum(dim=-1) + C_ROT * (torch.sqrt(dy * dy + 1e-4) - math.sqrt(1e-4)) / math.pi

        pen_b = 140.0 * ((F.relu(torch.abs(cur_xy[..., 0]) - lim_x) ** 2 + F.relu(torch.abs(cur_xy[..., 1]) - lim_y) ** 2) * omask).sum(dim=-1)
        ov_fx = F.relu(req_fx - torch.abs(cur_xy[..., 0] - fxy[:, 0:1]))
        ov_fy = F.relu(req_fy - torch.abs(cur_xy[..., 1] - fxy[:, 1:2]))
        pen_f = 180.0 * ((ov_fx * ov_fy) * omask).sum(dim=-1)
        pen_p = torch.zeros((B,), device=device)
        for a in range(MAX_OBSTACLES):
            for b in range(a + 1, MAX_OBSTACLES):
                pm = omask[:, a] * omask[:, b]
                rx = odim[:, a, 0] + odim[:, b, 0] + margin
                ry = odim[:, a, 1] + odim[:, b, 1] + margin
                ox = F.relu(rx - torch.abs(cur_xy[:, a, 0] - cur_xy[:, b, 0]))
                oy = F.relu(ry - torch.abs(cur_xy[:, a, 1] - cur_xy[:, b, 1]))
                pen_p = pen_p + 180.0 * (ox * oy) * pm

        (post + mc + pen_b + pen_f + pen_p).sum().backward()
        opt.step()

    xy_det = xy_p.detach().cpu().numpy().reshape(N, n_starts, MAX_OBSTACLES, 2)
    yaw_det = yaw_p.detach().cpu().numpy().reshape(N, n_starts)

    C = 1 + n_starts
    all_xy = np.zeros((N, C, MAX_OBSTACLES, 2), dtype=np.float32)
    all_yaw = np.zeros((N, C), dtype=np.float32)
    for i, sc in enumerate(scenes):
        M = len(sc.obstacles)
        all_yaw[i, 0] = sc.frag_yaw
        all_xy[i, 0, :M] = nom_xy_np[i, :M]
        for s in range(n_starts):
            all_yaw[i, 1 + s] = wrap_angle(float(yaw_det[i, s]))
            all_xy[i, 1 + s, :M] = project_feasible_meta((sc.frag_x, sc.frag_y), xy_det[i, s, :M], odim_np[i, :M])

    with torch.no_grad():
        phi_c = basis_net.basis(
            torch.from_numpy(np.repeat(fxy_np, C, axis=0)).to(device),
            torch.from_numpy(all_yaw.reshape(N * C)).to(device),
            torch.from_numpy(all_xy.reshape(N * C, MAX_OBSTACLES, 2)).to(device),
            torch.from_numpy(np.repeat(odim_np, C, axis=0)).to(device),
            torch.from_numpy(np.repeat(omask_np, C, axis=0)).to(device),
            torch.from_numpy(np.repeat(ored_np, C, axis=0)).to(device),
            torch.from_numpy(np.repeat(ceye_np, C, axis=0)).to(device),
            torch.from_numpy(np.repeat(lpos_np, C, axis=0)).to(device),
        )
        p0_c = torch.softmax(phi_c @ W0, dim=-1).cpu().numpy().reshape(N, C, 3)
        p1_c = torch.softmax(phi_c @ W1, dim=-1).cpu().numpy().reshape(N, C, 3)

    out = []
    for i, sc in enumerate(scenes):
        M = len(sc.obstacles)
        best_c, best_tot = 0, 1e9
        for c in range(C):
            mc = motion_cost(sc.frag_yaw, float(all_yaw[i, c]), nom_xy_np[i, :M], all_xy[i, c, :M])
            M_c = np.stack([p0_c[i, c], p1_c[i, c]], axis=0)
            tot = expected_cost_from_channel_np(M_c, mc, False)
            if tot < best_tot:
                best_tot, best_c = tot, c
        if C_LOCK < best_tot:
            out.append({"use_clamp": True, "frag_yaw": sc.frag_yaw, "obs_xy": nom_xy_np[i, :M].copy(), "motion_cost": 0.0})
        else:
            mc = motion_cost(sc.frag_yaw, float(all_yaw[i, best_c]), nom_xy_np[i, :M], all_xy[i, best_c, :M])
            out.append({"use_clamp": False, "frag_yaw": float(all_yaw[i, best_c]), "obs_xy": all_xy[i, best_c, :M].copy(), "motion_cost": mc})
    return out


def eval_all_methods_with_ttt(
    bench: MetaMuJoCoBench,
    zoo: dict,
    eval_inspectors: list,
    scenes: list[MetaScene],
    train_data: dict,
    probe_pool: dict,
    single_models: list[SingleInspectorFieldSE3],
    meta_models: list[MetaAfterimageField],
    basis_models: list[SE3BasisNet],
    device: torch.device,
    cache_path: Path,
    l2_ttt: float = 1.2,
    run_cont_mpc: bool = False,
) -> dict:
    """Evaluate ALL methods (including Afterimage-TTT Fixed, D-Optimal Active, and Continuous Gradient MPC!)
    on identical shared 32-candidate bank + fresh MuJoCo renders."""
    n_sc = len(scenes)
    banks = [build_meta_candidate_bank(sc) for sc in scenes]
    n_c = len(banks[0])

    # Load or render scene-candidate cache
    if cache_path.exists():
        d = np.load(cache_path)
        all_fxy, all_fyaw, all_oxy, all_odim, all_omask, all_ored, all_ceye, all_lpos = (
            d["frag_xy"], d["frag_yaw"], d["obs_xy"], d["obs_dims"], d["obs_mask"], d["obs_red"], d["cam_eye"], d["light_pos"]
        )
        all_pfeat, all_vbins = d["phys_feat"], d["vis_bins"]
        reps_sel, reps_eval = d["reps_sel"], d["reps_eval"]
    else:
        t0 = time.time()
        rng_s = np.random.default_rng(scenes[0].scene_id * 17 + 3)
        rng_e = np.random.default_rng(scenes[0].scene_id * 29 + 7)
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
            a_s, a_e = np.stack(sel_imgs), np.stack(eval_imgs)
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
            cache_path,
            frag_xy=all_fxy, frag_yaw=all_fyaw, obs_xy=all_oxy, obs_dims=all_odim,
            obs_mask=all_omask, obs_red=all_ored, cam_eye=all_ceye, light_pos=all_lpos,
            phys_feat=all_pfeat, vis_bins=all_vbins, reps_sel=reps_sel, reps_eval=reps_eval,
        )
        print(f"  [EvalCache] Rendered {n_sc} fresh scenes x {n_c} cands in {time.time()-t0:.1f}s", flush=True)

    eval_cost = np.zeros((len(eval_inspectors), n_sc, n_c), dtype=np.float64)
    eval_def = np.zeros((len(eval_inspectors), n_sc, n_c), dtype=np.float64)
    eval_rew = np.zeros((len(eval_inspectors), n_sc, n_c), dtype=np.float64)
    sel_ora = np.zeros((len(eval_inspectors), n_sc, n_c), dtype=np.float64)
    for ii in range(len(eval_inspectors)):
        for si, bank in enumerate(banks):
            for ci, cand in enumerate(bank):
                cs, _, _ = score_candidate_from_reps(cand, int(reps_sel[ii, si, ci, 0]), int(reps_sel[ii, si, ci, 1]))
                ce, de, re = score_candidate_from_reps(cand, int(reps_eval[ii, si, ci, 0]), int(reps_eval[ii, si, ci, 1]))
                sel_ora[ii, si, ci] = cs
                eval_cost[ii, si, ci] = ce
                eval_def[ii, si, ci] = de
                eval_rew[ii, si, ci] = re

    flat_n = n_sc * n_c
    keys = ("frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "obs_red", "cam_eye", "light_pos")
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
    pp_t = {k: torch.from_numpy(probe_pool[k]).to(device) for k in keys}
    tr_t = {k: torch.from_numpy(train_data[k]).to(device) for k in keys}

    # Precompute single-inspector predictions, Meta-Amortized embeddings, and SE3Basis features!
    n_tr_i = len(single_models)
    single_M_q = np.zeros((n_tr_i, n_sc, n_c, 2, 3), dtype=np.float64)
    single_M_p = np.zeros((n_tr_i, 32, 2, 3), dtype=np.float64)
    with torch.no_grad():
        for h, m in enumerate(single_models):
            single_M_q[h] = m(*(q_t[k] for k in keys)).cpu().numpy().reshape(n_sc, n_c, 2, 3)
            single_M_p[h] = m(*(pp_t[k] for k in keys)).cpu().numpy()
    single_M_p = np.clip(single_M_p, 1e-3, 1.0); single_M_p /= single_M_p.sum(axis=-1, keepdims=True)

    meta_hq, meta_hp = [], []
    basis_q, basis_p, basis_tr = [], [], []
    with torch.no_grad():
        for mm in meta_models:
            meta_hq.append(mm.scene_enc(*(q_t[k] for k in keys)))
            meta_hp.append(mm.scene_enc(*(pp_t[k] for k in keys)))
        for bm in basis_models:
            basis_q.append(bm.basis(*(q_t[k] for k in keys)).cpu().numpy().reshape(n_sc, n_c, -1))
            basis_p.append(bm.basis(*(pp_t[k] for k in keys)).cpu().numpy())
            basis_tr.append(bm.basis(*(tr_t[k] for k in keys)).cpu().numpy())

    def _pick(M_sc: np.ndarray) -> np.ndarray:
        picks = np.zeros((n_sc,), dtype=np.int64)
        for si, bank in enumerate(banks):
            best_c, best_v = 0, 1e9
            for ci, cand in enumerate(bank):
                v = expected_cost_from_channel_np(M_sc[si, ci], cand["motion_cost"], cand["use_clamp"])
                if v < best_v:
                    best_v, best_c = v, ci
            picks[si] = best_c
        return picks

    zoo_names = [sp.name for sp in INSPECTOR_ZOO]
    eval_zi = [zoo_names.index(sp.name) for sp in eval_inspectors]
    univ_picks = _pick(single_M_q.mean(axis=0))
    prior_cache = {}

    results_by_K = {}
    raw_costs = {}
    cont_mpc_summary = None

    for K in (0, 4, 8, 16):
        methods_K = [
            "universal_k0", "oracle_known",
            "calib_rays_dopt",
            "calib_rich_phys_fixed", "calib_rich_phys_dopt",
            "nn_select_js", "bayes_mix_js",
            "meta_amortized_fixed",
            "afterimage_ttt_fixed", "afterimage_ttt_dopt",
        ]
        m_cost = {m: np.zeros((len(eval_inspectors), n_sc), dtype=np.float64) for m in methods_K}
        m_def = {m: np.zeros((len(eval_inspectors), n_sc), dtype=np.float64) for m in methods_K}
        m_rew = {m: np.zeros((len(eval_inspectors), n_sc), dtype=np.float64) for m in methods_K}
        m_stats = {m: {} for m in methods_K}

        fixed_idx = list(range(K))
        dopt_phys_idx = select_d_optimal_probes(probe_pool["phys_feat"], K, reg=0.5)
        dopt_se3_idx_per_seed = [select_d_optimal_probes(basis_p[si], K, reg=0.5) for si in range(len(basis_models))]

        # Save K=16 adapted TTT heads for optional continuous MPC evaluation!
        ttt_heads_k16 = []

        for ii, sp in enumerate(eval_inspectors):
            zi = eval_zi[ii]
            obs_pool = probe_pool["reps"][zi]
            idx_s = np.arange(n_sc)
            js_idx = select_active_probes_js(single_models, probe_pool, obs_pool, K, device)

            # Universal & Oracle
            ora_pk = sel_ora[ii].argmin(axis=1)
            for tag, pk in (("universal_k0", univ_picks), ("oracle_known", ora_pk)):
                m_cost[tag][ii] = eval_cost[ii, idx_s, pk]
                m_def[tag][ii] = eval_def[ii, idx_s, pk] * 100.0
                m_rew[tag][ii] = eval_rew[ii, idx_s, pk] * 100.0
                m_stats[tag][sp.name] = {
                    "mean_cost": round(float(m_cost[tag][ii].mean()), 4),
                    "defect_pct": round(float(m_def[tag][ii].mean()), 2),
                    "rework_pct": round(float(m_rew[tag][ii].mean()), 2),
                    "front0_pct": round(100.0 * float(np.mean([banks[s][pk[s]]["yaw_deg"] == 0 for s in range(n_sc)])), 1),
                    "prof85_pct": round(100.0 * float(np.mean([abs(banks[s][pk[s]]["yaw_deg"]) == 85 for s in range(n_sc)])), 1),
                    "clear_sh_pct": round(100.0 * float(np.mean([banks[s][pk[s]]["obs_mode"] in ("clear_sh", "clear_fg_sh", "clear_all") for s in range(n_sc)])), 1),
                    "clear_bg_pct": round(100.0 * float(np.mean([banks[s][pk[s]]["obs_mode"] in ("clear_bg", "clear_all") for s in range(n_sc)])), 1),
                }

            # 1. Calibrated-Rays (D-Opt)
            p_vb = probe_pool["vis_bins"][dopt_phys_idx] if K > 0 else np.zeros((0, 2), dtype=np.int64)
            p_rp = obs_pool[dopt_phys_idx] if K > 0 else np.zeros((0, 2), dtype=np.int64)
            rtbl = fit_calibrated_rays_only(train_data, p_vb, p_rp)
            M_rays = np.zeros((n_sc, n_c, 2, 3), dtype=np.float64)
            M_rays[:, :, 0, :] = rtbl[0][all_vbins[:, :, 0]]; M_rays[:, :, 1, :] = rtbl[1][all_vbins[:, :, 1]]
            pk_rays = _pick(M_rays)

            # 2. Calibrated-Rich-Physics (Fixed & D-Opt Active!)
            pk_rich_map = {}
            for lbl, pidx in (("fixed", fixed_idx), ("dopt", dopt_phys_idx)):
                pf = probe_pool["phys_feat"][pidx] if K > 0 else np.zeros((0, 12), dtype=np.float32)
                pr = obs_pool[pidx] if K > 0 else np.zeros((0, 2), dtype=np.int64)
                W0, W1 = fit_calibrated_rich_physics(train_data, pf, pr, l2_prior=l2_ttt)
                l0 = np.einsum("scd,dr->scr", all_pfeat, W0); l1 = np.einsum("scd,dr->scr", all_pfeat, W1)
                e0 = np.exp(l0 - l0.max(axis=-1, keepdims=True)); p0 = e0 / e0.sum(axis=-1, keepdims=True)
                e1 = np.exp(l1 - l1.max(axis=-1, keepdims=True)); p1 = e1 / e1.sum(axis=-1, keepdims=True)
                pk_rich_map[lbl] = _pick(np.stack([p0, p1], axis=-2))

            # 3. NN-Select & Bayes-Mix (JS Active)
            ll = np.zeros((n_tr_i,), dtype=np.float64)
            for j_id in js_idx:
                r0, r1 = int(obs_pool[j_id, 0]), int(obs_pool[j_id, 1])
                for h in range(n_tr_i):
                    ll[h] += math.log(single_M_p[h, j_id, 0, r0]) + math.log(single_M_p[h, j_id, 1, r1])
            pk_nn = _pick(single_M_q[int(np.argmax(ll))]) if K > 0 else univ_picks
            wp = np.exp(ll - ll.max()); wp /= wp.sum()
            pk_mix = _pick(np.tensordot(wp, single_M_q, axes=(0, 0)))

            for tag, pk in (
                ("calib_rays_dopt", pk_rays),
                ("calib_rich_phys_fixed", pk_rich_map["fixed"]),
                ("calib_rich_phys_dopt", pk_rich_map["dopt"]),
                ("nn_select_js", pk_nn),
                ("bayes_mix_js", pk_mix),
            ):
                m_cost[tag][ii] = eval_cost[ii, idx_s, pk]
                m_def[tag][ii] = eval_def[ii, idx_s, pk] * 100.0
                m_rew[tag][ii] = eval_rew[ii, idx_s, pk] * 100.0
                m_stats[tag][sp.name] = {
                    "mean_cost": round(float(m_cost[tag][ii].mean()), 4),
                    "defect_pct": round(float(m_def[tag][ii].mean()), 2),
                    "rework_pct": round(float(m_rew[tag][ii].mean()), 2),
                    "front0_pct": round(100.0 * float(np.mean([banks[s][pk[s]]["yaw_deg"] == 0 for s in range(n_sc)])), 1),
                    "prof85_pct": round(100.0 * float(np.mean([abs(banks[s][pk[s]]["yaw_deg"]) == 85 for s in range(n_sc)])), 1),
                    "clear_sh_pct": round(100.0 * float(np.mean([banks[s][pk[s]]["obs_mode"] in ("clear_sh", "clear_fg_sh", "clear_all") for s in range(n_sc)])), 1),
                    "clear_bg_pct": round(100.0 * float(np.mean([banks[s][pk[s]]["obs_mode"] in ("clear_bg", "clear_all") for s in range(n_sc)])), 1),
                }

            # 4. Meta-Amortized (Fixed, 3 seeds)
            ma_cs, ma_ds, ma_rs = [], [], []
            for mi, mm in enumerate(meta_models):
                with torch.no_grad():
                    if K > 0:
                        z_o = mm.encode_observer(meta_hp[mi][fixed_idx].unsqueeze(0), torch.from_numpy(obs_pool[fixed_idx]).unsqueeze(0).to(device), torch.ones((1, K), device=device))
                    else:
                        z_o = torch.zeros((1, mm.z_dim), device=device)
                    M_m = torch.softmax(mm.predict_from_h_and_z(meta_hq[mi], z_o.expand(flat_n, -1)), dim=-1).cpu().numpy().reshape(n_sc, n_c, 2, 3)
                pk = _pick(M_m)
                ma_cs.append(eval_cost[ii, idx_s, pk]); ma_ds.append(eval_def[ii, idx_s, pk] * 100.0); ma_rs.append(eval_rew[ii, idx_s, pk] * 100.0)
            m_cost["meta_amortized_fixed"][ii] = np.mean(ma_cs, axis=0)
            m_def["meta_amortized_fixed"][ii] = np.mean(ma_ds, axis=0)
            m_rew["meta_amortized_fixed"][ii] = np.mean(ma_rs, axis=0)
            m_stats["meta_amortized_fixed"][sp.name] = {
                "mean_cost": round(float(m_cost["meta_amortized_fixed"][ii].mean()), 4),
                "defect_pct": round(float(m_def["meta_amortized_fixed"][ii].mean()), 2),
                "rework_pct": round(float(m_rew["meta_amortized_fixed"][ii].mean()), 2),
            }

            # 5. Afterimage-TTT (OURS — Fixed & D-Optimal Active, 3 frozen seeds, ZERO raytracing!)
            for lbl in ("fixed", "dopt"):
                tag = f"afterimage_ttt_{lbl}"
                cs_l, ds_l, rs_l, yf_l, yp_l, sh_l, bg_l = [], [], [], [], [], [], []
                seed_heads = []
                for bi in range(len(basis_models)):
                    pidx = fixed_idx if lbl == "fixed" else dopt_se3_idx_per_seed[bi]
                    p_phi = basis_p[bi][pidx] if K > 0 else np.zeros((0, basis_p[bi].shape[1]), dtype=np.float32)
                    p_rep = obs_pool[pidx] if K > 0 else np.zeros((0, 2), dtype=np.int64)
                    W0, W1 = fit_map_linear_head(basis_tr[bi], train_data["reps"], p_phi, p_rep, l2_prior=l2_ttt, prior_cache=prior_cache, cache_key=f"s{bi}")
                    seed_heads.append((W0, W1))
                    l0 = np.einsum("scd,dr->scr", basis_q[bi], W0)
                    l1 = np.einsum("scd,dr->scr", basis_q[bi], W1)
                    e0 = np.exp(l0 - l0.max(axis=-1, keepdims=True)); p0 = e0 / e0.sum(axis=-1, keepdims=True)
                    e1 = np.exp(l1 - l1.max(axis=-1, keepdims=True)); p1 = e1 / e1.sum(axis=-1, keepdims=True)
                    pk = _pick(np.stack([p0, p1], axis=-2))
                    cs_l.append(eval_cost[ii, idx_s, pk]); ds_l.append(eval_def[ii, idx_s, pk] * 100.0); rs_l.append(eval_rew[ii, idx_s, pk] * 100.0)
                    yf_l.append(100.0 * float(np.mean([banks[s][pk[s]]["yaw_deg"] == 0 for s in range(n_sc)])))
                    yp_l.append(100.0 * float(np.mean([abs(banks[s][pk[s]]["yaw_deg"]) == 85 for s in range(n_sc)])))
                    sh_l.append(100.0 * float(np.mean([banks[s][pk[s]]["obs_mode"] in ("clear_sh", "clear_fg_sh", "clear_all") for s in range(n_sc)])))
                    bg_l.append(100.0 * float(np.mean([banks[s][pk[s]]["obs_mode"] in ("clear_bg", "clear_all") for s in range(n_sc)])))
                if K == 16 and lbl == "dopt":
                    ttt_heads_k16.append(seed_heads)
                m_cost[tag][ii] = np.mean(cs_l, axis=0)
                m_def[tag][ii] = np.mean(ds_l, axis=0)
                m_rew[tag][ii] = np.mean(rs_l, axis=0)
                m_stats[tag][sp.name] = {
                    "mean_cost": round(float(m_cost[tag][ii].mean()), 4),
                    "defect_pct": round(float(m_def[tag][ii].mean()), 2),
                    "rework_pct": round(float(m_rew[tag][ii].mean()), 2),
                    "front0_pct": round(float(np.mean(yf_l)), 1),
                    "prof85_pct": round(float(np.mean(yp_l)), 1),
                    "clear_sh_pct": round(float(np.mean(sh_l)), 1),
                    "clear_bg_pct": round(float(np.mean(bg_l)), 1),
                }

        # Aggregate K summary & paired CIs vs afterimage_ttt_dopt!
        summ_K = {}
        for tag in methods_K:
            sc_avg = m_cost[tag].mean(axis=0)
            summ_K[tag] = {
                "mean_cost": round(float(sc_avg.mean()), 4),
                "amortized_cost_N10": round(float(sc_avg.mean() + K * C_PROBE / 10.0), 4),
                "amortized_cost_N25": round(float(sc_avg.mean() + K * C_PROBE / 25.0), 4),
                "amortized_cost_N50": round(float(sc_avg.mean() + K * C_PROBE / 50.0), 4),
                "defect_pct": round(float(m_def[tag].mean()), 2),
                "rework_pct": round(float(m_rew[tag].mean()), 2),
                "per_inspector": m_stats[tag],
            }
        ttt_sc = m_cost["afterimage_ttt_dopt"].mean(axis=0)
        cis = {}
        for comp in ("universal_k0", "calib_rays_dopt", "calib_rich_phys_dopt", "nn_select_js", "bayes_mix_js", "meta_amortized_fixed", "afterimage_ttt_fixed", "oracle_known"):
            cis[f"{comp}_minus_ttt_dopt"] = paired_bootstrap_ci(m_cost[comp].mean(axis=0), ttt_sc)
        summ_K["_paired_ci95_vs_ttt_dopt"] = cis
        results_by_K[f"K={K}"] = summ_K
        raw_costs[f"K={K}"] = {tag: [[round(float(v), 4) for v in m_cost[tag][ii]] for ii in range(len(eval_inspectors))] for tag in methods_K}

        # Optional Continuous Differentiable Gradient MPC at K=16 (ZERO candidate bank, ZERO ray queries!)
        if run_cont_mpc and K == 16:
            print("  [Cont-MPC] Running continuous Adam gradient MPC through adapted Afterimage-TTT (K=16, 3 seeds, ZERO bank, ZERO rays)...", flush=True)
            rng_mpc = np.random.default_rng(95555)
            mpc_costs = np.zeros((len(eval_inspectors), n_sc), dtype=np.float64)
            mpc_defs = np.zeros((len(eval_inspectors), n_sc), dtype=np.float64)
            mpc_rews = np.zeros((len(eval_inspectors), n_sc), dtype=np.float64)
            mpc_per_i = {}
            t_mpc_ms = []
            for ii, sp in enumerate(eval_inspectors):
                c_s, d_s, r_s = [], [], []
                for bi, bm in enumerate(basis_models):
                    W0, W1 = ttt_heads_k16[ii][bi]
                    tp0 = time.perf_counter()
                    acts = optimize_ttt_continuous_mpc_batch(bm, W0, W1, scenes, device)
                    t_mpc_ms.append((time.perf_counter() - tp0) * 1000.0 / n_sc)
                    # Render non-clamp actions in real MuJoCo and query frozen unseen inspector!
                    imgs_m, imap = [], []
                    for si, (sc, act) in enumerate(zip(scenes, acts)):
                        if act["use_clamp"]:
                            continue
                        obs_l = [MetaObstacle(float(act["obs_xy"][k, 0]), float(act["obs_xy"][k, 1]),
                                              sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band)
                                 for k in range(len(sc.obstacles))]
                        for st in (0, 1):
                            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), act["frag_yaw"], obs_l, sc.light_pos, status=st, cast_shadows=True)
                            imgs_m.append(crop_connector_roi(bench.render(rng=rng_mpc), sc.cam, (sc.frag_x, sc.frag_y)))
                            imap.append((si, st))
                    rmap = {}
                    if imgs_m:
                        _, r_all = query_inspector(zoo[sp.name], sp, np.stack(imgs_m), device)
                        for ki, (si, st) in enumerate(imap):
                            rmap[(si, st)] = int(r_all[ki])
                    sc_c, sc_d, sc_r = np.zeros(n_sc), np.zeros(n_sc), np.zeros(n_sc)
                    for si, act in enumerate(acts):
                        if act["use_clamp"]:
                            sc_c[si] = C_LOCK
                        else:
                            ce, de, re = score_candidate_from_reps(act, rmap[(si, 0)], rmap[(si, 1)])
                            sc_c[si], sc_d[si], sc_r[si] = ce, de * 100.0, re * 100.0
                    c_s.append(sc_c); d_s.append(sc_d); r_s.append(sc_r)
                mpc_costs[ii] = np.mean(c_s, axis=0)
                mpc_defs[ii] = np.mean(d_s, axis=0)
                mpc_rews[ii] = np.mean(r_s, axis=0)
                mpc_per_i[sp.name] = {
                    "mean_cost": round(float(mpc_costs[ii].mean()), 4),
                    "defect_pct": round(float(mpc_defs[ii].mean()), 2),
                    "rework_pct": round(float(mpc_rews[ii].mean()), 2),
                }
            mpc_sc = mpc_costs.mean(axis=0)
            cont_mpc_summary = {
                "mean_cost": round(float(mpc_sc.mean()), 4),
                "amortized_cost_N25": round(float(mpc_sc.mean() + 16 * C_PROBE / 25.0), 4),
                "defect_pct": round(float(mpc_defs.mean()), 2),
                "rework_pct": round(float(mpc_rews.mean()), 2),
                "mean_latency_ms": round(float(np.mean(t_mpc_ms)), 2),
                "per_inspector": mpc_per_i,
                "paired_ci95_vs_bank_methods": {
                    f"{comp}_minus_ttt_cont_mpc": paired_bootstrap_ci(m_cost[comp].mean(axis=0), mpc_sc)
                    for comp in ("universal_k0", "calib_rays_dopt", "calib_rich_phys_dopt", "nn_select_js", "bayes_mix_js", "meta_amortized_fixed", "afterimage_ttt_dopt", "oracle_known")
                },
            }
            raw_costs["K=16"]["afterimage_ttt_cont_mpc"] = [[round(float(v), 4) for v in mpc_costs[ii]] for ii in range(len(eval_inspectors))]

    return {"by_probe_budget": results_by_K, "cont_mpc_k16": cont_mpc_summary, "raw_per_scene_costs": raw_costs}


def main():
    t0 = time.time()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    EV_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Afterimage-TTT (Test-Time MAP on SE(3) Basis + D-Opt Active Probing + Cont-MPC) on {device} ===", flush=True)

    zoo = train_or_load_zoo(device)
    bench = MetaMuJoCoBench(224, 224)

    train_data = collect_meta_rollouts(bench, zoo, TRAIN_INSPECTORS, device, "train_meta", 12000, 1400, RUN_DIR / "train_meta_rollouts.npz")
    probe_pool = build_calibration_probe_pool(bench, zoo, device, RUN_DIR / "calibration_probe_pool_32.npz")
    single_models = train_single_inspector_fields(train_data, device)
    meta_models = [train_meta_afterimage_seed(train_data, probe_pool, sd, device, steps=1800) for sd in SEEDS]
    basis_models = [train_se3_basis_seed(train_data, sd, device, epochs=120) for sd in SEEDS]
    print(f"[Train] 3 SE3BasisNet seeds ready ({time.time()-t0:.1f}s)", flush=True)

    # Tune l2_ttt strictly on val_meta (30 front-hemisphere scenes, train inspectors) BEFORE locking!
    val_scenes = [sample_meta_scene(38000 + i, split="val_meta") for i in range(30)]
    best_l2, best_val_c = 1.2, 1e9
    for l2_cand in (0.6, 1.2, 2.5):
        vo = eval_all_methods_with_ttt(bench, zoo, TRAIN_INSPECTORS, val_scenes, train_data, probe_pool, single_models, meta_models, basis_models, device, RUN_DIR / "val_eval_cache.npz", l2_ttt=l2_cand, run_cont_mpc=False)
        vc = vo["by_probe_budget"]["K=16"]["afterimage_ttt_dopt"]["mean_cost"]
        print(f"  [Val Tune] l2={l2_cand} -> afterimage_ttt_dopt K=16 val_cost=${vc:.4f} (rich_phys=${vo['by_probe_budget']['K=16']['calib_rich_phys_dopt']['mean_cost']:.4f})", flush=True)
        if vc < best_val_c:
            best_val_c, best_l2 = vc, l2_cand
    print(f"[Val Selected] l2_ttt = {best_l2}", flush=True)

    # Freeze clean SHA-256 Lock BEFORE touching BRAND-NEW fresh unseen opposite-hemisphere split (95000..95079)!
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "l2_ttt_selected_on_val": best_l2,
        "train_inspectors": [sp.name for sp in TRAIN_INSPECTORS],
        "heldout_test_inspectors": [sp.name for sp in TEST_INSPECTORS],
        "probe_cost_usd": C_PROBE,
        "fresh_test_split": "seeds 95000..95079 (n=80 completely untouched unseen opposite-hemisphere scenes [180,360)) x 5 WHOLE UNSEEN INSPECTORS",
        "code_sha256": {
            p: sha256_file(Path(p))
            for p in (
                "mujoco_afterimage/env_meta_mj.py",
                "mujoco_afterimage/inspector_zoo.py",
                "mujoco_afterimage/meta_afterimage.py",
                "mujoco_afterimage/afterimage_ttt.py",
            )
        },
        "checkpoint_sha256": {
            **{f"se3_basis_s{sd}.pt": sha256_file(RUN_DIR / f"se3_basis_s{sd}.pt") for sd in SEEDS},
            **{f"meta_field_s{sd}.pt": sha256_file(RUN_DIR / f"meta_field_s{sd}.pt") for sd in SEEDS},
            **{f"single_field_{sp.name}.pt": sha256_file(RUN_DIR / f"single_field_{sp.name}.pt") for sp in TRAIN_INSPECTORS},
        },
    }
    (EV_DIR / "manifest_ttt_lock.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Lock] SHA-256 lock written to {EV_DIR / 'manifest_ttt_lock.json'}", flush=True)

    # RUN LOCKED FINAL HELD-OUT TEST ONCE on BRAND-NEW fresh scenes (95000..95079) x 5 UNSEEN INSPECTORS!
    print("\n[LOCKED FRESH TEST] Evaluating 80 BRAND-NEW unseen opposite-hemisphere scenes (95000..95079) x 5 UNSEEN INSPECTORS...", flush=True)
    fresh_scenes = [sample_meta_scene(95000 + i, split="test_ood") for i in range(80)]
    out = eval_all_methods_with_ttt(
        bench, zoo, TEST_INSPECTORS, fresh_scenes, train_data, probe_pool,
        single_models, meta_models, basis_models, device,
        RUN_DIR / "test_ood_fresh95k_cache.npz", l2_ttt=best_l2, run_cont_mpc=True,
    )
    bench.close()

    (EV_DIR / "heldout_ttt_results.json").write_text(json.dumps({
        "elapsed_sec": round(time.time() - t0, 1),
        "l2_ttt": best_l2,
        "heldout_test_inspectors": [sp.name for sp in TEST_INSPECTORS],
        "n_test_scenes": len(fresh_scenes),
        "probe_cost_usd": C_PROBE,
        "by_probe_budget": out["by_probe_budget"],
        "cont_mpc_k16": out["cont_mpc_k16"],
    }, indent=2), encoding="utf-8")

    (EV_DIR / "heldout_ttt_rows.json").write_text(json.dumps({
        "heldout_test_inspectors": [sp.name for sp in TEST_INSPECTORS],
        "scene_ids": [sc.scene_id for sc in fresh_scenes],
        "raw_per_scene_costs": out["raw_per_scene_costs"],
    }), encoding="utf-8")

    print("\n================ LOCKED FRESH HELD-OUT RESULTS (5 UNSEEN INSPECTORS x 80 FRESH OPP-HEMI SCENES) ================")
    for kl in ("K=0", "K=4", "K=8", "K=16"):
        bk = out["by_probe_budget"][kl]
        print(f"\n--- Probe Budget {kl} ---")
        for m in ("universal_k0", "calib_rays_dopt", "nn_select_js", "bayes_mix_js", "meta_amortized_fixed", "calib_rich_phys_fixed", "calib_rich_phys_dopt", "afterimage_ttt_fixed", "afterimage_ttt_dopt", "oracle_known"):
            r = bk[m]
            print(f"  {m:23s} | cost=${r['mean_cost']:.4f} (N25=${r['amortized_cost_N25']:.3f}) | def={r['defect_pct']:5.2f}% | rew={r['rework_pct']:5.2f}%")
        print("  Paired 95% CIs vs afterimage_ttt_dopt:", bk["_paired_ci95_vs_ttt_dopt"])

    print("\n--- Continuous Gradient MPC (Afterimage-TTT K=16, ZERO bank, ZERO ray queries!) ---")
    print(json.dumps(out["cont_mpc_k16"], indent=2))

    print("\n--- Per-Unseen-Inspector Breakdown at K=16 ---")
    bk16 = out["by_probe_budget"]["K=16"]
    for sp in TEST_INSPECTORS:
        nm = sp.name
        print(f"  {nm:26s} | univ=${bk16['universal_k0']['per_inspector'][nm]['mean_cost']:.3f} | rays=${bk16['calib_rays_dopt']['per_inspector'][nm]['mean_cost']:.3f} | NN=${bk16['nn_select_js']['per_inspector'][nm]['mean_cost']:.3f} | Amort=${bk16['meta_amortized_fixed']['per_inspector'][nm]['mean_cost']:.3f} | richPhys=${bk16['calib_rich_phys_dopt']['per_inspector'][nm]['mean_cost']:.3f} | TTT-Bank=${bk16['afterimage_ttt_dopt']['per_inspector'][nm]['mean_cost']:.3f} | TTT-MPC=${out['cont_mpc_k16']['per_inspector'][nm]['mean_cost']:.3f} | Ora=${bk16['oracle_known']['per_inspector'][nm]['mean_cost']:.3f}")
    print(f"\nTotal elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
