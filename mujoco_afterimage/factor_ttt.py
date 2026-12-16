"""Afterimage-FactorTTT: Ray-Free Differentiable SE(3) Perceptual Factor Field + D-Optimal Test-Time MAP + Cont-MPC.

Transparent supervision disclosure:
- During offline training ONLY (front hemisphere [0°, 180°), 1,400 train configs), `SE3FactorSurrogate`
  distills 5 simulator optical/visibility factors `(vis_pad0, vis_pad1, vis_latch1, in_shadow, bg_red)`
  into a smooth, 100% differentiable SE(3) Set-Attention neural field.
- At deployment (on the unseen opposite hemisphere [180°, 360°) and 5 WHOLE HELD-OUT UNSEEN INSPECTORS):
    * Uses ZERO MuJoCo `mj_ray` queries (pure differentiable SE(3) neural forward pass!)
    * Selects K in {0, 4, 8, 16} probes via Bayesian D-Optimal experimental design (no assumption that
      the new inspector lies inside the 7-inspector training simplex!)
    * Fits a fast (~3 ms) MAP-shrunk linear channel head directly on the K probe responses
    * Supports BOTH matched 32-candidate-bank scoring AND continuous differentiable Adam gradient MPC
      directly through the adapted SE(3) field!
- Evaluated ONCE under a fresh SHA-256 lock on 80 BRAND-NEW untouched opposite-hemisphere scenes
  (`seeds 97000..97079`) x ALL 5 WHOLE HELD-OUT UNSEEN INSPECTORS!
"""
from __future__ import annotations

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
from mujoco_afterimage.inspector_zoo import INSPECTOR_ZOO, query_inspector, train_or_load_zoo
from mujoco_afterimage.opportunity_audit import (
    C_CHECK, C_DEFECT, C_LOCK, C_MOVE, C_REWORK, C_ROT, PI_JAM,
    motion_cost, score_candidate_from_reps, wrap_angle,
)
from mujoco_afterimage.meta_afterimage import (
    C_PROBE, EV_DIR, RUN_DIR, SEEDS, TEST_INSPECTORS, TRAIN_INSPECTORS,
    SceneEncoderSE3, build_calibration_probe_pool, build_meta_candidate_bank,
    collect_meta_rollouts, compute_meta_se3_features, expected_cost_from_channel_np,
    extract_rich_phys_vec, fit_calibrated_rays_only, fit_calibrated_rich_physics,
    pack_config_arrays, paired_bootstrap_ci, select_active_probes_js, sha256_file,
    train_meta_afterimage_seed, train_single_inspector_fields,
)
from mujoco_afterimage.afterimage_ttt import fit_map_linear_head, select_d_optimal_probes


class SE3FactorSurrogate(nn.Module):
    """Smooth, 100% differentiable SE(3) neural surrogate predicting the 5 physical perceptual factors
    (vis_pad0, vis_pad1, vis_latch1, in_shadow, bg_red) -> forms the 12-dim interaction basis with
    ZERO MuJoCo ray queries at deployment!"""

    def __init__(self):
        super().__init__()
        self.enc = SceneEncoderSE3(hidden=64)
        self.head = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 5))

    def predict_factors(self, fxy, fyaw, oxy, odim, omask, ored, ceye, lpos) -> torch.Tensor:
        h = self.enc(fxy, fyaw, oxy, odim, omask, ored, ceye, lpos)
        return torch.sigmoid(self.head(h))  # (B, 5): [vp0, vp1, vl1, sh, bg]

    def basis(self, fxy, fyaw, oxy, odim, omask, ored, ceye, lpos) -> torch.Tensor:
        """Exact smooth differentiable 12-dim perceptual basis (ZERO mj_ray at deployment!)."""
        B = fxy.size(0)
        fac = self.predict_factors(fxy, fyaw, oxy, odim, omask, ored, ceye, lpos)
        vp0, vp1, vl1, sh, bg = fac[:, 0:1], fac[:, 1:2], fac[:, 2:3], fac[:, 3:4], fac[:, 4:5]
        # Exact smooth camera-relative angle cos(Δθ), |sin(Δθ)|
        zf, _ = compute_meta_se3_features(fxy, fyaw, oxy, odim, ored, ceye, lpos)
        cos_a, abs_sin_a = zf[:, 0:1], zf[:, 2:3]
        ones = torch.ones((B, 1), device=fxy.device, dtype=fxy.dtype)
        return torch.cat([
            ones, vp0, vp1, vl1, cos_a, abs_sin_a, sh, bg,
            vp0 * (1.0 - sh), vp1 * (1.0 - sh), vp0 * (1.0 - bg), vl1 * abs_sin_a,
        ], dim=-1)  # (B, 12)


def train_factor_surrogate_seed(train_data: dict, seed: int, device: torch.device, epochs: int = 160) -> SE3FactorSurrogate:
    ckpt = RUN_DIR / f"se3_factor_surr_s{seed}.pt"
    net = SE3FactorSurrogate().to(device)
    if ckpt.exists():
        net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        net.eval()
        return net

    torch.manual_seed(seed)
    np.random.seed(seed)
    keys = ("frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "obs_red", "cam_eye", "light_pos")
    td = [torch.from_numpy(train_data[k]).to(device) for k in keys]
    # Targets from phys_feat indices [1, 2, 3, 6, 7] = [vp0, vp1, vl1, sh, bg] strictly on train_meta [0, 180)!
    pf = torch.from_numpy(train_data["phys_feat"]).to(device)
    tgt = pf[:, [1, 2, 3, 6, 7]].clamp(0.0, 1.0)
    N = td[0].size(0)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        net.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, 128):
            idx = perm[i : i + 128]
            opt.zero_grad(set_to_none=True)
            pred = net.predict_factors(*(t[idx] for t in td))
            loss = F.mse_loss(pred, tgt[idx]) + 0.25 * F.l1_loss(pred, tgt[idx])
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    torch.save(net.state_dict(), ckpt)
    return net


def optimize_factorttt_cont_mpc_batch(
    surr_net: SE3FactorSurrogate,
    W0_np: np.ndarray,
    W1_np: np.ndarray,
    scenes: list[MetaScene],
    device: torch.device,
    n_starts: int = 10,
    n_steps: int = 55,
    lr: float = 0.045,
) -> list[dict]:
    """Continuous differentiable Adam gradient MPC directly through the ray-free SE(3) FactorTTT field!"""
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
        rng = np.random.default_rng(sc.scene_id * 89 + 11)
        init_yaw_np[i, 0] = sc.frag_yaw
        for s in range(1, n_starts):
            init_yaw_np[i, s] = -math.pi + 2.0 * math.pi * (s - 1) / max(1, n_starts - 1)
        init_xy_np[i] = nom_xy_np[i][None, :, :]
        init_xy_np[i, 1:, :M, :] = np.clip(init_xy_np[i, 1:, :M, :] + rng.normal(0.0, 0.085, size=(n_starts - 1, M, 2)), -0.30, 0.30)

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

    surr_net.eval()
    for p in surr_net.parameters():
        p.requires_grad_(False)

    margin = 0.028
    lim_x = TABLE_HALF - odim[..., 0]
    lim_y = TABLE_HALF - odim[..., 1]
    req_fx = odim[..., 0] + 0.088 + margin
    req_fy = odim[..., 1] + 0.088 + margin

    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        cur_xy = xy_p * omask.unsqueeze(-1) + nom_xy_t * (1.0 - omask.unsqueeze(-1))
        phi = surr_net.basis(fxy, yaw_p, cur_xy, odim, omask, ored, ceye, lpos)
        p0 = torch.softmax(phi @ W0, dim=-1)
        p1 = torch.softmax(phi @ W1, dim=-1)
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
        phi_c = surr_net.basis(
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
            tot = expected_cost_from_channel_np(np.stack([p0_c[i, c], p1_c[i, c]], axis=0), mc, False)
            if tot < best_tot:
                best_tot, best_c = tot, c
        if C_LOCK < best_tot:
            out.append({"use_clamp": True, "frag_yaw": sc.frag_yaw, "obs_xy": nom_xy_np[i, :M].copy(), "motion_cost": 0.0})
        else:
            mc = motion_cost(sc.frag_yaw, float(all_yaw[i, best_c]), nom_xy_np[i, :M], all_xy[i, best_c, :M])
            out.append({"use_clamp": False, "frag_yaw": float(all_yaw[i, best_c]), "obs_xy": all_xy[i, best_c, :M].copy(), "motion_cost": mc})
    return out


def eval_factorttt_split(
    bench: MetaMuJoCoBench,
    zoo: dict,
    eval_inspectors: list,
    scenes: list[MetaScene],
    train_data: dict,
    probe_pool: dict,
    single_models: list,
    surr_models: list[SE3FactorSurrogate],
    device: torch.device,
    cache_path: Path,
    l2_val: float = 0.6,
    run_cont_mpc: bool = False,
) -> dict:
    n_sc = len(scenes)
    banks = [build_meta_candidate_bank(sc) for sc in scenes]
    n_c = len(banks[0])

    if cache_path.exists():
        d = np.load(cache_path)
        all_fxy, all_fyaw, all_oxy, all_odim, all_omask, all_ored, all_ceye, all_lpos = (
            d["frag_xy"], d["frag_yaw"], d["obs_xy"], d["obs_dims"], d["obs_mask"], d["obs_red"], d["cam_eye"], d["light_pos"]
        )
        all_pfeat, all_vbins, reps_sel, reps_eval = d["phys_feat"], d["vis_bins"], d["reps_sel"], d["reps_eval"]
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
                sel_ora[ii, si, ci] = cs; eval_cost[ii, si, ci] = ce; eval_def[ii, si, ci] = de; eval_rew[ii, si, ci] = re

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

    # Check surrogate factor MAE on this unseen opposite-hemisphere split!
    surr_q, surr_p, surr_tr = [], [], []
    fac_maes = []
    with torch.no_grad():
        for sm in surr_models:
            fq = sm.basis(*(q_t[k] for k in keys)).cpu().numpy().reshape(n_sc, n_c, 12)
            surr_q.append(fq)
            surr_p.append(sm.basis(*(pp_t[k] for k in keys)).cpu().numpy())
            surr_tr.append(sm.basis(*(tr_t[k] for k in keys)).cpu().numpy())
            # MAE on the 5 predicted factors [1,2,3,6,7] across non-clamp candidates!
            fac_maes.append(float(np.abs(fq[:, :-1, [1, 2, 3, 6, 7]] - all_pfeat[:, :-1, [1, 2, 3, 6, 7]]).mean()))

    n_tr_i = len(single_models)
    single_M_q = np.zeros((n_tr_i, n_sc, n_c, 2, 3), dtype=np.float64)
    single_M_p = np.zeros((n_tr_i, 32, 2, 3), dtype=np.float64)
    with torch.no_grad():
        for h, m in enumerate(single_models):
            single_M_q[h] = m(*(q_t[k] for k in keys)).cpu().numpy().reshape(n_sc, n_c, 2, 3)
            single_M_p[h] = m(*(pp_t[k] for k in keys)).cpu().numpy()
    single_M_p = np.clip(single_M_p, 1e-3, 1.0); single_M_p /= single_M_p.sum(axis=-1, keepdims=True)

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
    univ_pk = _pick(single_M_q.mean(axis=0))
    prior_cache = {}
    results_by_K, raw_costs = {}, {}
    cont_mpc_summary = None

    for K in (0, 4, 8, 16):
        methods_K = [
            "universal_k0", "oracle_known",
            "calib_rays_dopt", "nn_select_js", "bayes_mix_js",
            "calib_rich_phys_fixed", "calib_rich_phys_dopt",
            "factor_ttt_fixed", "factor_ttt_dopt",
        ]
        m_cost = {m: np.zeros((len(eval_inspectors), n_sc)) for m in methods_K}
        m_def = {m: np.zeros((len(eval_inspectors), n_sc)) for m in methods_K}
        m_rew = {m: np.zeros((len(eval_inspectors), n_sc)) for m in methods_K}
        m_stats = {m: {} for m in methods_K}

        fixed_idx = list(range(K))
        dopt_phys_idx = select_d_optimal_probes(probe_pool["phys_feat"], K, reg=0.5)
        dopt_surr_idx = [select_d_optimal_probes(surr_p[si], K, reg=0.5) for si in range(len(surr_models))]
        fttt_heads_k16 = []

        for ii, sp in enumerate(eval_inspectors):
            obs_pool = probe_pool["reps"][eval_zi[ii]]
            idx_s = np.arange(n_sc)
            js_idx = select_active_probes_js(single_models, probe_pool, obs_pool, K, device)

            # Universal & Oracle
            for tag, pk in (("universal_k0", univ_pk), ("oracle_known", sel_ora[ii].argmin(axis=1))):
                m_cost[tag][ii] = eval_cost[ii, idx_s, pk]
                m_def[tag][ii] = eval_def[ii, idx_s, pk] * 100.0
                m_rew[tag][ii] = eval_rew[ii, idx_s, pk] * 100.0
                m_stats[tag][sp.name] = {"mean_cost": round(float(m_cost[tag][ii].mean()), 4), "defect_pct": round(float(m_def[tag][ii].mean()), 2), "rework_pct": round(float(m_rew[tag][ii].mean()), 2)}

            # Calibrated-Rays, NN, Bayes-Mix
            rtbl = fit_calibrated_rays_only(train_data, probe_pool["vis_bins"][dopt_phys_idx] if K > 0 else np.zeros((0, 2), dtype=np.int64), obs_pool[dopt_phys_idx] if K > 0 else np.zeros((0, 2), dtype=np.int64))
            Mr = np.zeros((n_sc, n_c, 2, 3)); Mr[:, :, 0, :] = rtbl[0][all_vbins[:, :, 0]]; Mr[:, :, 1, :] = rtbl[1][all_vbins[:, :, 1]]
            pk_rays = _pick(Mr)

            ll = np.zeros(n_tr_i)
            for j_id in js_idx:
                r0, r1 = int(obs_pool[j_id, 0]), int(obs_pool[j_id, 1])
                for h in range(n_tr_i):
                    ll[h] += math.log(single_M_p[h, j_id, 0, r0]) + math.log(single_M_p[h, j_id, 1, r1])
            pk_nn = _pick(single_M_q[int(np.argmax(ll))]) if K > 0 else univ_pk
            wp = np.exp(ll - ll.max()); wp /= wp.sum()
            pk_mix = _pick(np.tensordot(wp, single_M_q, axes=(0, 0)))

            # Calibrated-Rich-Physics (Fixed & D-Opt)
            pk_rp = {}
            for lbl, pidx in (("fixed", fixed_idx), ("dopt", dopt_phys_idx)):
                W0, W1 = fit_calibrated_rich_physics(train_data, probe_pool["phys_feat"][pidx] if K > 0 else np.zeros((0, 12), dtype=np.float32), obs_pool[pidx] if K > 0 else np.zeros((0, 2), dtype=np.int64), l2_prior=l2_val)
                l0 = np.einsum("scd,dr->scr", all_pfeat, W0); l1 = np.einsum("scd,dr->scr", all_pfeat, W1)
                e0 = np.exp(l0 - l0.max(axis=-1, keepdims=True)); p0 = e0 / e0.sum(axis=-1, keepdims=True)
                e1 = np.exp(l1 - l1.max(axis=-1, keepdims=True)); p1 = e1 / e1.sum(axis=-1, keepdims=True)
                pk_rp[lbl] = _pick(np.stack([p0, p1], axis=-2))

            for tag, pk in (("calib_rays_dopt", pk_rays), ("nn_select_js", pk_nn), ("bayes_mix_js", pk_mix), ("calib_rich_phys_fixed", pk_rp["fixed"]), ("calib_rich_phys_dopt", pk_rp["dopt"])):
                m_cost[tag][ii] = eval_cost[ii, idx_s, pk]; m_def[tag][ii] = eval_def[ii, idx_s, pk] * 100.0; m_rew[tag][ii] = eval_rew[ii, idx_s, pk] * 100.0
                m_stats[tag][sp.name] = {"mean_cost": round(float(m_cost[tag][ii].mean()), 4), "defect_pct": round(float(m_def[tag][ii].mean()), 2), "rework_pct": round(float(m_rew[tag][ii].mean()), 2)}

            # FactorTTT (OURS — RAY-FREE SE(3) SURROGATE + D-OPT / FIXED MAP ADAPTATION, 3 SEEDS!)
            for lbl in ("fixed", "dopt"):
                tag = f"factor_ttt_{lbl}"
                cs_l, ds_l, rs_l, heads_s = [], [], [], []
                for bi in range(len(surr_models)):
                    pidx = fixed_idx if lbl == "fixed" else dopt_surr_idx[bi]
                    p_phi = surr_p[bi][pidx] if K > 0 else np.zeros((0, 12), dtype=np.float32)
                    p_rep = obs_pool[pidx] if K > 0 else np.zeros((0, 2), dtype=np.int64)
                    W0, W1 = fit_map_linear_head(surr_tr[bi], train_data["reps"], p_phi, p_rep, l2_prior=l2_val, prior_cache=prior_cache, cache_key=f"f{bi}")
                    heads_s.append((W0, W1))
                    l0 = np.einsum("scd,dr->scr", surr_q[bi], W0); l1 = np.einsum("scd,dr->scr", surr_q[bi], W1)
                    e0 = np.exp(l0 - l0.max(axis=-1, keepdims=True)); p0 = e0 / e0.sum(axis=-1, keepdims=True)
                    e1 = np.exp(l1 - l1.max(axis=-1, keepdims=True)); p1 = e1 / e1.sum(axis=-1, keepdims=True)
                    pk = _pick(np.stack([p0, p1], axis=-2))
                    cs_l.append(eval_cost[ii, idx_s, pk]); ds_l.append(eval_def[ii, idx_s, pk] * 100.0); rs_l.append(eval_rew[ii, idx_s, pk] * 100.0)
                if K == 16 and lbl == "dopt":
                    fttt_heads_k16.append(heads_s)
                m_cost[tag][ii] = np.mean(cs_l, axis=0); m_def[tag][ii] = np.mean(ds_l, axis=0); m_rew[tag][ii] = np.mean(rs_l, axis=0)
                m_stats[tag][sp.name] = {"mean_cost": round(float(m_cost[tag][ii].mean()), 4), "defect_pct": round(float(m_def[tag][ii].mean()), 2), "rework_pct": round(float(m_rew[tag][ii].mean()), 2)}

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
        ft_sc = m_cost["factor_ttt_dopt"].mean(axis=0)
        summ_K["_paired_ci95_vs_factor_ttt_dopt"] = {
            f"{comp}_minus_factor_ttt_dopt": paired_bootstrap_ci(m_cost[comp].mean(axis=0), ft_sc)
            for comp in ("universal_k0", "calib_rays_dopt", "nn_select_js", "bayes_mix_js", "calib_rich_phys_dopt", "factor_ttt_fixed", "oracle_known")
        }
        results_by_K[f"K={K}"] = summ_K
        raw_costs[f"K={K}"] = {tag: [[round(float(v), 4) for v in m_cost[tag][ii]] for ii in range(len(eval_inspectors))] for tag in methods_K}

        if run_cont_mpc and K == 16:
            print("  [Cont-MPC] Running continuous Adam MPC through ray-free FactorTTT (K=16, 3 seeds, ZERO bank, ZERO rays!)...", flush=True)
            rng_m = np.random.default_rng(97777)
            mpc_c = np.zeros((len(eval_inspectors), n_sc))
            mpc_d = np.zeros((len(eval_inspectors), n_sc))
            mpc_r = np.zeros((len(eval_inspectors), n_sc))
            mpc_pi, lats = {}, []
            for ii, sp in enumerate(eval_inspectors):
                cs_s, ds_s, rs_s = [], [], []
                for bi, sm in enumerate(surr_models):
                    W0, W1 = fttt_heads_k16[ii][bi]
                    tp = time.perf_counter()
                    acts = optimize_factorttt_cont_mpc_batch(sm, W0, W1, scenes, device)
                    lats.append((time.perf_counter() - tp) * 1000.0 / n_sc)
                    imgs_m, imap = [], []
                    for si, (sc, act) in enumerate(zip(scenes, acts)):
                        if act["use_clamp"]:
                            continue
                        obs_l = [MetaObstacle(float(act["obs_xy"][k, 0]), float(act["obs_xy"][k, 1]),
                                              sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band)
                                 for k in range(len(sc.obstacles))]
                        for st in (0, 1):
                            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), act["frag_yaw"], obs_l, sc.light_pos, status=st, cast_shadows=True)
                            imgs_m.append(crop_connector_roi(bench.render(rng=rng_m), sc.cam, (sc.frag_x, sc.frag_y)))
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
                    cs_s.append(sc_c); ds_s.append(sc_d); rs_s.append(sc_r)
                mpc_c[ii] = np.mean(cs_s, axis=0); mpc_d[ii] = np.mean(ds_s, axis=0); mpc_r[ii] = np.mean(rs_s, axis=0)
                mpc_pi[sp.name] = {"mean_cost": round(float(mpc_c[ii].mean()), 4), "defect_pct": round(float(mpc_d[ii].mean()), 2), "rework_pct": round(float(mpc_r[ii].mean()), 2)}
            mpc_sc = mpc_c.mean(axis=0)
            cont_mpc_summary = {
                "mean_cost": round(float(mpc_sc.mean()), 4),
                "amortized_cost_N25": round(float(mpc_sc.mean() + 16 * C_PROBE / 25.0), 4),
                "defect_pct": round(float(mpc_d.mean()), 2),
                "rework_pct": round(float(mpc_r.mean()), 2),
                "mean_latency_ms": round(float(np.mean(lats)), 2),
                "per_inspector": mpc_pi,
                "paired_ci95_vs_bank": {
                    f"{comp}_minus_factorttt_mpc": paired_bootstrap_ci(m_cost[comp].mean(axis=0), mpc_sc)
                    for comp in ("universal_k0", "calib_rays_dopt", "nn_select_js", "bayes_mix_js", "calib_rich_phys_dopt", "factor_ttt_dopt", "oracle_known")
                },
            }
            raw_costs["K=16"]["factor_ttt_cont_mpc"] = [[round(float(v), 4) for v in mpc_c[ii]] for ii in range(len(eval_inspectors))]

    return {"surrogate_factor_mae": round(float(np.mean(fac_maes)), 4), "by_probe_budget": results_by_K, "cont_mpc_k16": cont_mpc_summary, "raw_per_scene_costs": raw_costs}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    zoo = train_or_load_zoo(device)
    bench = MetaMuJoCoBench(224, 224)

    train_data = collect_meta_rollouts(bench, zoo, TRAIN_INSPECTORS, device, "train_meta", 12000, 1400, RUN_DIR / "train_meta_rollouts.npz")
    probe_pool = build_calibration_probe_pool(bench, zoo, device, RUN_DIR / "calibration_probe_pool_32.npz")
    single_models = train_single_inspector_fields(train_data, device)
    surr_models = [train_factor_surrogate_seed(train_data, sd, device, epochs=160) for sd in SEEDS]
    print(f"[Train] 3 SE3FactorSurrogate seeds ready ({time.time()-t0:.1f}s)", flush=True)

    # Validation check on val_meta (30 front-hemisphere scenes)
    val_scenes = [sample_meta_scene(38000 + i, split="val_meta") for i in range(30)]
    val_out = eval_factorttt_split(bench, zoo, TRAIN_INSPECTORS, val_scenes, train_data, probe_pool, single_models, surr_models, device, RUN_DIR / "val_eval_cache.npz", l2_val=0.6, run_cont_mpc=False)
    print(f"[Val K=16] factor_mae={val_out['surrogate_factor_mae']:.4f} | FactorTTT-DOpt=${val_out['by_probe_budget']['K=16']['factor_ttt_dopt']['mean_cost']:.4f} vs RichPhys=${val_out['by_probe_budget']['K=16']['calib_rich_phys_dopt']['mean_cost']:.4f}", flush=True)

    # Freeze SHA-256 Lock BEFORE running ONCE on 80 BRAND-NEW untouched opposite-hemisphere scenes (97000..97079)!
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "l2_val": 0.6,
        "train_inspectors": [sp.name for sp in TRAIN_INSPECTORS],
        "heldout_test_inspectors": [sp.name for sp in TEST_INSPECTORS],
        "fresh_test_split": "seeds 97000..97079 (n=80 untouched opposite-hemisphere scenes) x 5 WHOLE UNSEEN INSPECTORS",
        "code_sha256": {p: sha256_file(Path(p)) for p in ("mujoco_afterimage/env_meta_mj.py", "mujoco_afterimage/inspector_zoo.py", "mujoco_afterimage/factor_ttt.py")},
        "checkpoint_sha256": {f"se3_factor_surr_s{sd}.pt": sha256_file(RUN_DIR / f"se3_factor_surr_s{sd}.pt") for sd in SEEDS},
    }
    (EV_DIR / "manifest_factorttt_lock.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n[LOCKED FRESH TEST 97k] 80 BRAND-NEW opposite-hemisphere scenes (97000..97079) x 5 WHOLE UNSEEN INSPECTORS...", flush=True)
    test_scenes = [sample_meta_scene(97000 + i, split="test_ood") for i in range(80)]
    out = eval_factorttt_split(bench, zoo, TEST_INSPECTORS, test_scenes, train_data, probe_pool, single_models, surr_models, device, RUN_DIR / "test_ood_fresh97k_cache.npz", l2_val=0.6, run_cont_mpc=True)
    bench.close()

    (EV_DIR / "heldout_factorttt_results.json").write_text(json.dumps({
        "elapsed_sec": round(time.time() - t0, 1),
        "surrogate_factor_mae_opp_hemi": out["surrogate_factor_mae"],
        "heldout_test_inspectors": [sp.name for sp in TEST_INSPECTORS],
        "n_test_scenes": len(test_scenes),
        "probe_cost_usd": C_PROBE,
        "by_probe_budget": out["by_probe_budget"],
        "cont_mpc_k16": out["cont_mpc_k16"],
    }, indent=2), encoding="utf-8")

    (EV_DIR / "heldout_factorttt_rows.json").write_text(json.dumps({
        "heldout_test_inspectors": [sp.name for sp in TEST_INSPECTORS],
        "scene_ids": [sc.scene_id for sc in test_scenes],
        "raw_per_scene_costs": out["raw_per_scene_costs"],
    }), encoding="utf-8")

    print(f"\n================ LOCKED FRESH 97k RESULTS (opp-hemi surrogate factor MAE={out['surrogate_factor_mae']:.4f}) ================")
    for kl in ("K=0", "K=4", "K=8", "K=16"):
        bk = out["by_probe_budget"][kl]
        print(f"\n--- Probe Budget {kl} ---")
        for m in ("universal_k0", "calib_rays_dopt", "nn_select_js", "bayes_mix_js", "calib_rich_phys_fixed", "calib_rich_phys_dopt", "factor_ttt_fixed", "factor_ttt_dopt", "oracle_known"):
            r = bk[m]
            print(f"  {m:23s} | cost=${r['mean_cost']:.4f} (N25=${r['amortized_cost_N25']:.3f}) | def={r['defect_pct']:5.2f}% | rew={r['rework_pct']:5.2f}%")
        print("  Paired 95% CIs vs factor_ttt_dopt:", bk["_paired_ci95_vs_factor_ttt_dopt"])

    print("\n--- Continuous Gradient MPC (FactorTTT K=16, ZERO bank, ZERO ray queries!) ---")
    print(json.dumps(out["cont_mpc_k16"], indent=2))
    print("\n--- Per-Unseen-Inspector Breakdown at K=16 ---")
    bk16 = out["by_probe_budget"]["K=16"]
    for sp in TEST_INSPECTORS:
        nm = sp.name
        print(f"  {nm:26s} | univ=${bk16['universal_k0']['per_inspector'][nm]['mean_cost']:.3f} | rays=${bk16['calib_rays_dopt']['per_inspector'][nm]['mean_cost']:.3f} | NN=${bk16['nn_select_js']['per_inspector'][nm]['mean_cost']:.3f} | richPhys=${bk16['calib_rich_phys_dopt']['per_inspector'][nm]['mean_cost']:.3f} | FacTTT-Bank=${bk16['factor_ttt_dopt']['per_inspector'][nm]['mean_cost']:.3f} | FacTTT-MPC=${out['cont_mpc_k16']['per_inspector'][nm]['mean_cost']:.3f} | Ora=${bk16['oracle_known']['per_inspector'][nm]['mean_cost']:.3f}")
    print(f"Total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
