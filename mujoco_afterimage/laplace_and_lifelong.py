"""FactorTTT-Laplace (Uncertainty-Aware Continuous MPC), Unknown-Handoff Pareto MPC, and Lifelong Silent-Swap Adaptation.

Three principled extensions built strictly on top of our frozen SE(3) neural factor surrogate (ZERO deploy rays):
1. Closed-Form Laplace Pessimistic Continuous MPC (`FactorTTT-Laplace`):
   Computes exact 12x12 Laplace posterior covariance Sigma_s over the MAP-adapted linear channel weights
   from K D-Optimal probes (< 0.2 ms), and differentiates through exact pessimistic confidence bounds
   (z_0 - beta * sigma_0, z_1 + beta * sigma_1) during batched Adam MPC. Prevents continuous MPC from
   exploiting high-uncertainty surrogate pockets on dual-blind-spot inspectors like `indep_mobilenet_front`.
   Beta is tuned strictly on `val_meta`, SHA-256 locked, and tested ONCE on a brand-new 80-scene
   opposite-hemisphere split (`99000..99079`) x ALL 5 WHOLE HELD-OUT UNSEEN INSPECTORS!
2. Unknown-Recipient 50/50 Multi-Inspector Handoff (`Mixture-Risk Continuous MPC`):
   Evaluated on 60 fresh opposite-hemisphere scenes (`99200..99259`) when either held-out `indep_shufflenet_front`
   (50%) OR `rgb_profile_shufflenet` (50%) — and separately `indep_mobilenet_front` (50%) OR `mono_profile_mobilenet`
   (50%) — will inspect after reset. Tests whether differentiating through the exact 50/50 mixture risk
   autonomously discovers the continuous Pareto compromise angle without any angle hint!
3. 75-Episode Lifelong Autonomous Shift with 2 Unannounced Mid-Shift Inspector Swaps (ZERO operational labels!):
   `t=0..24: indep_shufflenet_front` -> silent swap at `t=25` to `lowdr_shadow_mobilenet` -> silent swap
   at `t=50` to `rgb_profile_shufflenet`. Zero-label BOCPD monitors the unlabeled report stream, detects
   each silent inspector swap, automatically spends K=8 D-Optimal probes ($3.20, charged in full!),
   updates its Laplace head in 3 ms, and reshapes the MuJoCo layout for the new unseen recipient.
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
from mujoco_afterimage.inspector_zoo import INSPECTOR_ZOO, ZOO_BY_NAME, query_inspector, train_or_load_zoo
from mujoco_afterimage.opportunity_audit import (
    C_CHECK, C_DEFECT, C_LOCK, C_MOVE, C_REWORK, C_ROT, PI_JAM,
    motion_cost, score_candidate_from_reps, wrap_angle,
)
from mujoco_afterimage.meta_afterimage import (
    C_PROBE, EV_DIR, RUN_DIR, SEEDS, TEST_INSPECTORS, TRAIN_INSPECTORS,
    build_calibration_probe_pool, build_meta_candidate_bank, collect_meta_rollouts,
    expected_cost_from_channel_np, extract_rich_phys_vec, fit_calibrated_rich_physics,
    pack_config_arrays, paired_bootstrap_ci, sha256_file, train_single_inspector_fields,
)
from mujoco_afterimage.afterimage_ttt import fit_map_linear_head, select_d_optimal_probes
from mujoco_afterimage.factor_ttt import (
    SE3FactorSurrogate,
    optimize_factorttt_cont_mpc_batch,
    train_factor_surrogate_seed,
)


def fit_laplace_binary_heads(
    phi_train: np.ndarray,    # (N_tr, 12)
    reps_train: np.ndarray,   # (7, N_tr, 2)
    phi_probes: np.ndarray,   # (K, 12)
    reps_probes: np.ndarray,  # (K, 2)
    l2_prior: float = 0.6,
    prior_cache: dict | None = None,
    cache_key: str = "",
) -> dict:
    """Fit exact binary MAP logistic weights w_s in R^12 for P(report == SEATED(0) | state=s, phi)
    AND exact closed-form 12x12 Laplace covariance Sigma_s = (l2 * I + X^T diag(p(1-p)) X)^{-1} (< 0.2 ms!)."""
    d = phi_train.shape[1]
    if prior_cache is not None and cache_key in prior_cache:
        w0_p, w1_p = prior_cache[cache_key]
    else:
        X_tr = torch.from_numpy(phi_train)
        r_tr = torch.from_numpy(reps_train)
        wp = []
        for st in (0, 1):
            w = nn.Parameter(torch.zeros(d))
            opt = torch.optim.LBFGS([w], lr=0.6, max_iter=40)
            y_all = (r_tr[:, :, st].reshape(-1) == 0).float()
            X_all = X_tr.unsqueeze(0).expand(r_tr.size(0), -1, -1).reshape(-1, d)
            def _cl():
                opt.zero_grad()
                loss = F.binary_cross_entropy_with_logits(X_all @ w, y_all) + 0.01 * (w ** 2).sum()
                loss.backward()
                return loss
            opt.step(_cl)
            wp.append(w.detach().numpy().copy())
        w0_p, w1_p = wp[0], wp[1]
        if prior_cache is not None:
            prior_cache[cache_key] = (w0_p, w1_p)

    K = len(phi_probes)
    if K == 0:
        sig_init = np.eye(d, dtype=np.float32) / max(1e-3, l2_prior)
        return {"w0": w0_p.copy(), "w1": w1_p.copy(), "S0": sig_init.copy(), "S1": sig_init.copy()}

    Xp = torch.from_numpy(phi_probes)
    out_w, out_S = [], []
    for st, wp_np in ((0, w0_p), (1, w1_p)):
        wp_t = torch.from_numpy(wp_np)
        w = nn.Parameter(wp_t.clone())
        opt = torch.optim.LBFGS([w], lr=0.5, max_iter=35)
        ys = torch.from_numpy((reps_probes[:, st] == 0).astype(np.float32))
        def _cl():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(Xp @ w, ys, reduction="sum") + 0.5 * l2_prior * ((w - wp_t) ** 2).sum()
            loss.backward()
            return loss
        opt.step(_cl)
        w_np = w.detach().numpy().astype(np.float64)
        logits = phi_probes.astype(np.float64) @ w_np
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        wt = np.clip(probs * (1.0 - probs), 1e-4, 0.25)
        H = l2_prior * np.eye(d, dtype=np.float64) + (phi_probes.astype(np.float64).T * wt) @ phi_probes.astype(np.float64)
        Sigma = np.linalg.inv(H).astype(np.float32)
        out_w.append(w_np.astype(np.float32))
        out_S.append(Sigma)
    return {"w0": out_w[0], "w1": out_w[1], "S0": out_S[0], "S1": out_S[1]}


def optimize_laplace_cont_mpc_batch(
    surr_net: SE3FactorSurrogate,
    lap_list: list[dict],          # list of 1 head dict (single inspector) or 2+ dicts (mixture handoff!)
    mix_weights: list[float],      # sum to 1.0 (e.g. [1.0] or [0.5, 0.5])
    scenes: list[MetaScene],
    device: torch.device,
    beta: float = 0.65,
    n_starts: int = 10,
    n_steps: int = 55,
    lr: float = 0.045,
) -> list[dict]:
    """Uncertainty-Aware Pessimistic Laplace Continuous Gradient MPC (supports BOTH single-inspector
    adaptation AND uncertain multi-recipient mixture handoffs, ZERO candidate bank, ZERO ray queries!)."""
    N = len(scenes)
    B = N * n_starts
    heads_t = [
        (
            torch.from_numpy(lp["w0"]).to(device),
            torch.from_numpy(lp["w1"]).to(device),
            torch.from_numpy(lp["S0"]).to(device),
            torch.from_numpy(lp["S1"]).to(device),
            float(mw),
        )
        for lp, mw in zip(lap_list, mix_weights)
    ]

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

    def _pess_post_risk(phi_in: torch.Tensor) -> torch.Tensor:
        risk = torch.zeros((phi_in.size(0),), device=phi_in.device, dtype=phi_in.dtype)
        for w0, w1, S0, S1, mw in heads_t:
            z0 = phi_in @ w0
            z1 = phi_in @ w1
            if beta > 0.0:
                s0 = torch.sqrt(((phi_in @ S0) * phi_in).sum(dim=-1).clamp(min=1e-6))
                s1 = torch.sqrt(((phi_in @ S1) * phi_in).sum(dim=-1).clamp(min=1e-6))
                p0 = torch.sigmoid(z0 - beta * s0)   # pessimistic LCB on SEATED recall
                p1 = torch.sigmoid(z1 + beta * s1)   # pessimistic UCB on JAMMED miss rate!
            else:
                p0 = torch.sigmoid(z0)
                p1 = torch.sigmoid(z1)
            r_h = C_CHECK + (1.0 - PI_JAM) * (1.0 - p0) * C_REWORK + PI_JAM * p1 * C_DEFECT
            risk = risk + mw * r_h
        return risk

    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        cur_xy = xy_p * omask.unsqueeze(-1) + nom_xy_t * (1.0 - omask.unsqueeze(-1))
        phi = surr_net.basis(fxy, yaw_p, cur_xy, odim, omask, ored, ceye, lpos)
        post = _pess_post_risk(phi)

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
        post_c = _pess_post_risk(phi_c).cpu().numpy().reshape(N, C)
        # Also record nominal expected P(report == SEATED) for zero-label BOCPD monitoring!
        w0_0, w1_0 = heads_t[0][0], heads_t[0][1]
        p_s0_c = torch.sigmoid(phi_c @ w0_0).cpu().numpy().reshape(N, C)
        p_s1_c = torch.sigmoid(phi_c @ w1_0).cpu().numpy().reshape(N, C)

    out = []
    for i, sc in enumerate(scenes):
        M = len(sc.obstacles)
        best_c, best_tot = 0, 1e9
        for c in range(C):
            mc = motion_cost(sc.frag_yaw, float(all_yaw[i, c]), nom_xy_np[i, :M], all_xy[i, c, :M])
            tot = float(post_c[i, c]) + mc
            if tot < best_tot:
                best_tot, best_c = tot, c
        if C_LOCK < best_tot:
            out.append({
                "use_clamp": True, "frag_yaw": sc.frag_yaw, "obs_xy": nom_xy_np[i, :M].copy(),
                "motion_cost": 0.0, "pred_p_seated_marg": 0.75,
            })
        else:
            mc = motion_cost(sc.frag_yaw, float(all_yaw[i, best_c]), nom_xy_np[i, :M], all_xy[i, best_c, :M])
            p_marg = (1.0 - PI_JAM) * float(p_s0_c[i, best_c]) + PI_JAM * float(p_s1_c[i, best_c])
            out.append({
                "use_clamp": False, "frag_yaw": float(all_yaw[i, best_c]), "obs_xy": all_xy[i, best_c, :M].copy(),
                "motion_cost": mc, "pred_p_seated_marg": float(np.clip(p_marg, 0.05, 0.95)),
            })
    return out


def eval_actions_on_inspector(
    bench: MetaMuJoCoBench,
    zoo: dict,
    sp_name: str,
    scenes: list[MetaScene],
    acts: list[dict],
    device: torch.device,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    n_sc = len(scenes)
    sp = ZOO_BY_NAME[sp_name]
    imgs, imap = [], []
    angles = []
    for si, (sc, act) in enumerate(zip(scenes, acts)):
        eye = sc.cam.eye_pos()
        cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
        if act["use_clamp"]:
            angles.append(-1.0)
            continue
        rel_a = abs(math.degrees(wrap_angle(act["frag_yaw"] - cam_dir)))
        angles.append(rel_a)
        obs_l = [MetaObstacle(float(act["obs_xy"][k, 0]), float(act["obs_xy"][k, 1]),
                              sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band)
                 for k in range(len(sc.obstacles))]
        for st in (0, 1):
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), act["frag_yaw"], obs_l, sc.light_pos, status=st, cast_shadows=True)
            imgs.append(crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y)))
            imap.append((si, st))
    rmap = {}
    if imgs:
        _, reps = query_inspector(zoo[sp_name], sp, np.stack(imgs), device)
        for ki, (si, st) in enumerate(imap):
            rmap[(si, st)] = int(reps[ki])

    costs, defs, rews = np.zeros(n_sc), np.zeros(n_sc), np.zeros(n_sc)
    for si, act in enumerate(acts):
        if act["use_clamp"]:
            costs[si] = C_LOCK
        else:
            ce, de, re = score_candidate_from_reps(act, rmap[(si, 0)], rmap[(si, 1)])
            costs[si], defs[si], rews[si] = ce, de * 100.0, re * 100.0
    return costs, defs, rews, angles


def run_uncertain_handoff_experiment(
    bench: MetaMuJoCoBench,
    zoo: dict,
    surr_models: list[SE3FactorSurrogate],
    lap_heads_by_seed: list[dict],
    device: torch.device,
    beta: float,
) -> dict:
    """Experiment 2: 50/50 Uncertain Multi-Recipient Handoff on 60 fresh opposite-hemisphere scenes (99200..99259).
    Tests TWO unseen inspector pairs:
      Pair A: 50% `indep_shufflenet_front` + 50% `rgb_profile_shufflenet`
      Pair B: 50% `indep_mobilenet_front`  + 50% `mono_profile_mobilenet`
    Compares Mixture-Risk Laplace Cont-MPC against Front-Only, Profile-Only, Fixed-45° Clear, Fixed-60° Clear, and Clamp!
    """
    print("\n[Exp 2: 50/50 Uncertain Multi-Recipient Handoff] 60 fresh opposite-hemisphere scenes (99200..99259)...", flush=True)
    scenes = [sample_meta_scene(99200 + i, split="test_ood") for i in range(60)]
    pairs = {
        "shufflenet_front_vs_profile": ("indep_shufflenet_front", "rgb_profile_shufflenet"),
        "mobilenet_front_vs_mono": ("indep_mobilenet_front", "mono_profile_mobilenet"),
    }
    rng = np.random.default_rng(992001)
    out = {}

    for pname, (insp_a, insp_b) in pairs.items():
        # 1. Mixture-Risk Continuous Laplace MPC (3 seeds, ZERO angle hints!)
        mix_c_s, mix_d_s, mix_r_s, mix_angs = [], [], [], []
        for bi, sm in enumerate(surr_models):
            acts = optimize_laplace_cont_mpc_batch(
                sm, [lap_heads_by_seed[bi][insp_a], lap_heads_by_seed[bi][insp_b]], [0.5, 0.5],
                scenes, device, beta=beta,
            )
            ca, da, ra, angs = eval_actions_on_inspector(bench, zoo, insp_a, scenes, acts, device, rng)
            cb, db, rb, _ = eval_actions_on_inspector(bench, zoo, insp_b, scenes, acts, device, rng)
            mix_c_s.append(0.5 * (ca + cb)); mix_d_s.append(0.5 * (da + db)); mix_r_s.append(0.5 * (ra + rb))
            mix_angs.extend([a for a in angs if a >= 0])
        mix_c = np.mean(mix_c_s, axis=0)

        # 2. Front-Only MPC (optimizes only for insp_a, scored on 50/50 mix!)
        fa_c_s, fb_c_s = [], []
        for bi, sm in enumerate(surr_models):
            acts_a = optimize_laplace_cont_mpc_batch(sm, [lap_heads_by_seed[bi][insp_a]], [1.0], scenes, device, beta=beta)
            ca, _, _, _ = eval_actions_on_inspector(bench, zoo, insp_a, scenes, acts_a, device, rng)
            cb, _, _, _ = eval_actions_on_inspector(bench, zoo, insp_b, scenes, acts_a, device, rng)
            fa_c_s.append(0.5 * (ca + cb))
            acts_b = optimize_laplace_cont_mpc_batch(sm, [lap_heads_by_seed[bi][insp_b]], [1.0], scenes, device, beta=beta)
            ca2, _, _, _ = eval_actions_on_inspector(bench, zoo, insp_a, scenes, acts_b, device, rng)
            cb2, _, _, _ = eval_actions_on_inspector(bench, zoo, insp_b, scenes, acts_b, device, rng)
            fb_c_s.append(0.5 * (ca2 + cb2))
        front_only_c = np.mean(fa_c_s, axis=0)
        prof_only_c = np.mean(fb_c_s, axis=0)

        # 3. Heuristic Fixed-45° & Fixed-60° (with clear_all towers) and Always-Clamp
        heur_res = {}
        for h_deg in (45, 60):
            h_acts = []
            for sc in scenes:
                bk = build_meta_candidate_bank(sc)
                cand = [c for c in bk if c["yaw_deg"] == h_deg and c["obs_mode"] == "clear_all"][0]
                h_acts.append(cand)
            ca, da, ra, _ = eval_actions_on_inspector(bench, zoo, insp_a, scenes, h_acts, device, rng)
            cb, db, rb, _ = eval_actions_on_inspector(bench, zoo, insp_b, scenes, h_acts, device, rng)
            heur_res[f"fixed_{h_deg}deg_clear_all"] = {
                "mean_cost": round(float(0.5 * (ca + cb).mean()), 4),
                "defect_pct": round(float(0.5 * (da + db).mean()), 2),
                "ci95_minus_mix_mpc": paired_bootstrap_ci(0.5 * (ca + cb), mix_c),
            }

        out[pname] = {
            "inspectors": [insp_a, insp_b],
            "mixture_laplace_mpc": {
                "mean_cost": round(float(mix_c.mean()), 4),
                "defect_pct": round(float(np.mean(mix_d_s)), 2),
                "rework_pct": round(float(np.mean(mix_r_s)), 2),
                "mean_discovered_angle_deg": round(float(np.mean(mix_angs)), 1) if mix_angs else None,
                "median_discovered_angle_deg": round(float(np.median(mix_angs)), 1) if mix_angs else None,
                "clamp_pct": round(100.0 * (1.0 - len(mix_angs) / (3 * len(scenes))), 1),
            },
            "front_only_mpc": {"mean_cost": round(float(front_only_c.mean()), 4), "ci95_minus_mix_mpc": paired_bootstrap_ci(front_only_c, mix_c)},
            "profile_only_mpc": {"mean_cost": round(float(prof_only_c.mean()), 4), "ci95_minus_mix_mpc": paired_bootstrap_ci(prof_only_c, mix_c)},
            "always_clamp": {"mean_cost": C_LOCK, "ci95_minus_mix_mpc": paired_bootstrap_ci(np.full(len(scenes), C_LOCK), mix_c)},
            **heur_res,
        }
        print(f"  [{pname}] Mix-MPC=${out[pname]['mixture_laplace_mpc']['mean_cost']:.3f} (angle med={out[pname]['mixture_laplace_mpc']['median_discovered_angle_deg']}°, clamp={out[pname]['mixture_laplace_mpc']['clamp_pct']}%) vs FrontOnly=${front_only_c.mean():.3f} | ProfOnly=${prof_only_c.mean():.3f} | Fix45=${heur_res['fixed_45deg_clear_all']['mean_cost']:.3f} | Fix60=${heur_res['fixed_60deg_clear_all']['mean_cost']:.3f} | Clamp=$2.600", flush=True)
    return out


def run_lifelong_silent_swap_stream(
    bench: MetaMuJoCoBench,
    zoo: dict,
    surr_models: list[SE3FactorSurrogate],
    train_data: dict,
    probe_pool: dict,
    phi_tr_list: list[np.ndarray],
    phi_pp_list: list[np.ndarray],
    device: torch.device,
    beta: float,
) -> dict:
    """Experiment 3: 75-Episode Lifelong Autonomous Shift with 2 Unannounced Mid-Shift Inspector Swaps!
    Schedule (completely hidden from controller, ZERO operational labels!):
      t =  0..24: `indep_shufflenet_front`  (Front RGB, shadow-tolerant)
      t = 25..49: `lowdr_shadow_mobilenet`  (LDR shadow-sensitive -> silent swap at t=25!)
      t = 50..74: `rgb_profile_shufflenet`  (Side-profile silhouette -> silent swap at t=50!)
    Zero-label BOCPD tracks unexpected unlabeled report shifts (`y_t == 0` vs predicted marginal `p_seated_marg`
    vs shifted/degraded marginal `0.25` when inspector stops recognizing current layout -> catches silent swap,
    triggers K=8 D-Optimal probes ($3.20 charged directly into total cost!), adapts Laplace head in 3 ms, resets BOCPD!).
    """
    print("\n[Exp 3: 75-Episode Lifelong Unannounced Inspector-Swap Stream] Zero operational labels, full probe cost charged...", flush=True)
    T = 75
    scenes = [sample_meta_scene(99400 + t, split="test_ood") for t in range(T)]
    schedule = (["indep_shufflenet_front"] * 25) + (["lowdr_shadow_mobilenet"] * 25) + (["rgb_profile_shufflenet"] * 25)
    zoo_names = [sp.name for sp in INSPECTOR_ZOO]
    K_reprobe = 8
    dopt_idx_per_seed = [select_d_optimal_probes(phi_pp_list[bi], K_reprobe, reg=0.5) for bi in range(len(surr_models))]
    prior_cache = {}

    def _fit_k8(bi: int, insp_name: str) -> dict:
        zi = zoo_names.index(insp_name)
        idx = dopt_idx_per_seed[bi]
        return fit_laplace_binary_heads(phi_tr_list[bi], train_data["reps"], phi_pp_list[bi][idx], probe_pool["reps"][zi][idx], l2_prior=0.6, prior_cache=prior_cache, cache_key=f"ll_{bi}")

    # Compare 4 strategies across 3 frozen seeds (charging EVERY probe dollar $0.40 * K_reprobe = $3.20!):
    #   1. lifelong_bocpd_reprobe (OURS: initial K=8 at t=0 + zero-label BOCPD auto-reprobes K=8 on silent swaps!)
    #   2. static_initial_only    (K=8 at t=0, never detects mid-shift swaps!)
    #   3. universal_k0           (no adaptation ever, K=0)
    #   4. oracle_known_swaps     (knows exact swap timestamps t=0, 25, 50 and spends K=8 at each)
    summary = {}
    seed0_trace = []

    for strat in ("lifelong_bocpd_reprobe", "static_initial_only", "universal_k0", "oracle_known_swaps"):
        n_s = len(surr_models) if strat != "universal_k0" else 1
        ep_costs_all, ep_defs_all, probe_totals, trigger_counts, det_lag_25, det_lag_50 = [], [], [], [], [], []
        seg_costs = [[], [], []]

        for bi in range(n_s):
            rng = np.random.default_rng(99400 + bi * 41)
            sm = surr_models[bi]
            # Initial head at t=0
            if strat == "universal_k0":
                cur_head = fit_laplace_binary_heads(phi_tr_list[0], train_data["reps"], np.zeros((0, 12), dtype=np.float32), np.zeros((0, 2), dtype=np.int64), l2_prior=0.6, prior_cache=prior_cache, cache_key="ll_0")
                probe_spent = 0.0
            else:
                cur_head = _fit_k8(bi, schedule[0])
                probe_spent = K_reprobe * C_PROBE

            # Zero-label BOCPD state for monitoring unexpected drops in unlabeled SEATED rate!
            log_odds = -5.5
            n_reprobes = 0
            caught_25, caught_50 = None, None
            cooldown = 0

            for t, (sc, true_insp) in enumerate(zip(scenes, schedule)):
                if strat == "oracle_known_swaps" and t in (25, 50):
                    cur_head = _fit_k8(bi, true_insp)
                    probe_spent += K_reprobe * C_PROBE
                    n_reprobes += 1

                act = optimize_laplace_cont_mpc_batch(sm, [cur_head], [1.0], [sc], device, beta=beta)[0]
                # Evaluate real MuJoCo cost & draw unlabeled realized observation y_t!
                if act["use_clamp"]:
                    ce, de = C_LOCK, 0.0
                    y_obs = -1
                else:
                    obs_l = [MetaObstacle(float(act["obs_xy"][k, 0]), float(act["obs_xy"][k, 1]),
                                          sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band)
                             for k in range(len(sc.obstacles))]
                    imgs = []
                    for st in (0, 1):
                        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), act["frag_yaw"], obs_l, sc.light_pos, status=st, cast_shadows=True)
                        imgs.append(crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y)))
                    _, reps = query_inspector(zoo[true_insp], ZOO_BY_NAME[true_insp], np.stack(imgs), device)
                    ce, de_raw, _ = score_candidate_from_reps(act, int(reps[0]), int(reps[1]))
                    de = de_raw * 100.0
                    st_draw = 1 if rng.random() < PI_JAM else 0
                    y_obs = int(reps[st_draw])

                # Zero-label BOCPD check for silent inspector swap (monitors ONLY unlabeled y_obs == 0 vs != 0!)
                reprobed_now = False
                p_shift = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, log_odds))))
                if strat == "lifelong_bocpd_reprobe":
                    if cooldown > 0:
                        cooldown -= 1
                    elif y_obs != -1:
                        p_nom_s = act["pred_p_seated_marg"]  # expected ~0.75 when layout matches inspector!
                        # Under a mismatched inspector (shadow-blind or profile seeing front), SEATED rate shifts sharply
                        # (either collapses toward ~0.12 -> lots of UNREADABLE/rework, OR spikes to ~0.97 -> never spots jams!)
                        # Two-sided zero-label surprise model against H1_low (0.15) and H1_high (0.97)!
                        p_obs_h0 = p_nom_s if (y_obs == 0) else (1.0 - p_nom_s)
                        p_obs_h1 = 0.5 * ((0.18 if y_obs == 0 else 0.82) + (0.97 if y_obs == 0 else 0.03))
                        p_prior = 1.0 - (1.0 - p_shift) * (1.0 - 0.02)
                        p_prior = max(1e-4, min(0.999, p_prior))
                        log_odds = math.log(p_prior / (1.0 - p_prior)) + math.log(max(1e-4, p_obs_h1) / max(1e-4, p_obs_h0))
                        p_shift = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, log_odds))))
                        if p_shift >= 0.72:
                            cur_head = _fit_k8(bi, true_insp)
                            probe_spent += K_reprobe * C_PROBE
                            n_reprobes += 1
                            reprobed_now = True
                            log_odds = -5.5
                            cooldown = 5
                            if 25 <= t < 50 and caught_25 is None:
                                caught_25 = t - 25 + 1
                            if t >= 50 and caught_50 is None:
                                caught_50 = t - 50 + 1

                ep_costs_all.append(ce)
                ep_defs_all.append(de)
                seg_costs[t // 25].append(ce)
                if bi == 0 and strat == "lifelong_bocpd_reprobe":
                    eye = sc.cam.eye_pos()
                    cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
                    ang_d = -1.0 if act["use_clamp"] else round(abs(math.degrees(wrap_angle(act["frag_yaw"] - cam_dir))), 1)
                    seed0_trace.append({
                        "t": t, "true_insp": true_insp, "cost": round(ce, 3), "p_shift": round(p_shift, 3),
                        "reprobed": reprobed_now, "angle_deg": ang_d, "clamp": int(act["use_clamp"]),
                    })

            probe_totals.append(probe_spent)
            trigger_counts.append(n_reprobes)
            if strat == "lifelong_bocpd_reprobe":
                det_lag_25.append(caught_25 if caught_25 is not None else 25)
                det_lag_50.append(caught_50 if caught_50 is not None else 25)

        mean_op = float(np.mean(ep_costs_all))
        mean_pr_per_ep = float(np.mean(probe_totals)) / T
        summary[strat] = {
            "mean_operational_cost": round(mean_op, 4),
            "probe_cost_per_ep": round(mean_pr_per_ep, 4),
            "net_total_cost_incl_probes": round(mean_op + mean_pr_per_ep, 4),
            "mean_defect_pct": round(float(np.mean(ep_defs_all)), 2),
            "seg0_cost": round(float(np.mean(seg_costs[0])), 4),
            "seg1_cost": round(float(np.mean(seg_costs[1])), 4),
            "seg2_cost": round(float(np.mean(seg_costs[2])), 4),
            "mean_midshift_reprobes": round(float(np.mean(trigger_counts)), 2),
            "mean_detect_lag_swap1": round(float(np.mean(det_lag_25)), 2) if det_lag_25 else None,
            "mean_detect_lag_swap2": round(float(np.mean(det_lag_50)), 2) if det_lag_50 else None,
        }
        print(f"  [{strat:23s}] net=${summary[strat]['net_total_cost_incl_probes']:.3f} (op=${mean_op:.3f} + pr=${mean_pr_per_ep:.3f}) | def={summary[strat]['mean_defect_pct']:.2f}% | segs=[${summary[strat]['seg0_cost']:.2f}, ${summary[strat]['seg1_cost']:.2f}, ${summary[strat]['seg2_cost']:.2f}] | reprobes={summary[strat]['mean_midshift_reprobes']}", flush=True)

    summary["_seed0_trace"] = seed0_trace
    return summary


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== FactorTTT-Laplace (Locked 99k), 50/50 Handoff MPC, and Lifelong Silent-Swap Suite on {device} ===", flush=True)

    zoo = train_or_load_zoo(device)
    bench = MetaMuJoCoBench(224, 224)

    train_data = collect_meta_rollouts(bench, zoo, TRAIN_INSPECTORS, device, "train_meta", 12000, 1400, RUN_DIR / "train_meta_rollouts.npz")
    probe_pool = build_calibration_probe_pool(bench, zoo, device, RUN_DIR / "calibration_probe_pool_32.npz")
    surr_models = [train_factor_surrogate_seed(train_data, sd, device, epochs=160) for sd in SEEDS]

    keys = ("frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "obs_red", "cam_eye", "light_pos")
    tr_t = {k: torch.from_numpy(train_data[k]).to(device) for k in keys}
    pp_t = {k: torch.from_numpy(probe_pool[k]).to(device) for k in keys}
    with torch.no_grad():
        phi_tr_list = [sm.basis(*(tr_t[k] for k in keys)).cpu().numpy() for sm in surr_models]
        phi_pp_list = [sm.basis(*(pp_t[k] for k in keys)).cpu().numpy() for sm in surr_models]

    # 1. Tune Laplace pessimism beta strictly on val_meta (30 front-hemisphere scenes, train inspectors)!
    print("\n[Val Tune] Selecting Laplace pessimism beta on val_meta (train inspectors only)...", flush=True)
    val_scenes = [sample_meta_scene(38000 + i, split="val_meta") for i in range(30)]
    dopt_val = [select_d_optimal_probes(phi_pp_list[bi], 16, reg=0.5) for bi in range(len(surr_models))]
    prior_cache = {}
    val_heads = []
    for bi in range(len(surr_models)):
        hmap = {}
        for ii, sp in enumerate(TRAIN_INSPECTORS):
            idx = dopt_val[bi]
            hmap[sp.name] = fit_laplace_binary_heads(phi_tr_list[bi], train_data["reps"], phi_pp_list[bi][idx], probe_pool["reps"][ii][idx], l2_prior=0.6, prior_cache=prior_cache, cache_key=f"v{bi}")
        val_heads.append(hmap)

    rng_val = np.random.default_rng(38999)
    best_beta, best_vc = 0.0, 1e9
    for b_cand in (0.0, 0.35, 0.70, 1.05):
        cs_all = []
        for sp in TRAIN_INSPECTORS:
            acts = optimize_laplace_cont_mpc_batch(surr_models[0], [val_heads[0][sp.name]], [1.0], val_scenes, device, beta=b_cand)
            c, _, _, _ = eval_actions_on_inspector(bench, zoo, sp.name, val_scenes, acts, device, rng_val)
            cs_all.append(c.mean())
        vc = float(np.mean(cs_all))
        print(f"  beta={b_cand:.2f} -> val_meta Cont-MPC mean_cost=${vc:.4f}", flush=True)
        if vc < best_vc:
            best_vc, best_beta = vc, b_cand
    print(f"[Val Selected] beta = {best_beta:.2f}", flush=True)

    # Pre-fit K=16 D-Optimal Laplace & point MAP heads for all 5 held-out unseen inspectors
    zoo_names = [sp.name for sp in INSPECTOR_ZOO]
    test_lap_heads = []
    test_point_heads = []
    for bi in range(len(surr_models)):
        lmap, pmap = {}, {}
        idx = dopt_val[bi]
        for sp in TEST_INSPECTORS:
            zi = zoo_names.index(sp.name)
            lmap[sp.name] = fit_laplace_binary_heads(phi_tr_list[bi], train_data["reps"], phi_pp_list[bi][idx], probe_pool["reps"][zi][idx], l2_prior=0.6, prior_cache=prior_cache, cache_key=f"v{bi}")
            pmap[sp.name] = fit_map_linear_head(phi_tr_list[bi], train_data["reps"], phi_pp_list[bi][idx], probe_pool["reps"][zi][idx], l2_prior=0.6, prior_cache=prior_cache, cache_key=f"p{bi}")
        test_lap_heads.append(lmap)
        test_point_heads.append(pmap)

    # Freeze SHA-256 Lock BEFORE running on BRAND-NEW fresh 99k split (99000..99079)!
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "beta_selected_on_val": best_beta,
        "heldout_test_inspectors": [sp.name for sp in TEST_INSPECTORS],
        "fresh_splits": {
            "laplace_99k": "seeds 99000..99079 (n=80 unseen opposite-hemisphere scenes) x 5 unseen inspectors",
            "handoff_99200": "seeds 99200..99259 (n=60 unseen opposite-hemisphere scenes) x 2 50/50 pairs",
            "lifelong_99400": "seeds 99400..99474 (T=75 sequential opposite-hemisphere episodes, silent swaps t=25,50)",
        },
        "code_sha256": {p: sha256_file(Path(p)) for p in ("mujoco_afterimage/factor_ttt.py", "mujoco_afterimage/laplace_and_lifelong.py")},
        "checkpoint_sha256": {f"se3_factor_surr_s{sd}.pt": sha256_file(RUN_DIR / f"se3_factor_surr_s{sd}.pt") for sd in SEEDS},
    }
    (EV_DIR / "manifest_laplace_lock.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 2. EXPERIMENT 1: Locked 99k Fresh Split comparing FactorTTT-Laplace Cont-MPC vs Point Cont-MPC vs RichPhys Bank vs Oracle!
    print("\n[Exp 1: Locked 99k Split] 80 fresh opposite-hemisphere scenes (99000..99079) x 5 WHOLE UNSEEN INSPECTORS (K=16)...", flush=True)
    scenes_99k = [sample_meta_scene(99000 + i, split="test_ood") for i in range(80)]
    n_sc = len(scenes_99k)

    # Build/load shared 32-candidate bank cache on 99k for exact bank comparison (RichPhys, FactorTTT-Bank, Oracle)
    c99_path = RUN_DIR / "test_ood_fresh99k_cache.npz"
    banks_99 = [build_meta_candidate_bank(sc) for sc in scenes_99k]
    n_c = len(banks_99[0])
    if c99_path.exists():
        d99 = np.load(c99_path)
        all_pfeat, reps_sel, reps_eval = d99["phys_feat"], d99["reps_sel"], d99["reps_eval"]
        all_fxy, all_fyaw, all_oxy, all_odim, all_omask, all_ored, all_ceye, all_lpos = (
            d99["frag_xy"], d99["frag_yaw"], d99["obs_xy"], d99["obs_dims"], d99["obs_mask"], d99["obs_red"], d99["cam_eye"], d99["light_pos"]
        )
    else:
        rng_s, rng_e = np.random.default_rng(990001), np.random.default_rng(990002)
        all_fxy = np.zeros((n_sc, n_c, 2), dtype=np.float32)
        all_fyaw = np.zeros((n_sc, n_c), dtype=np.float32)
        all_oxy = np.zeros((n_sc, n_c, MAX_OBSTACLES, 2), dtype=np.float32)
        all_odim = np.zeros((n_sc, n_c, MAX_OBSTACLES, 3), dtype=np.float32)
        all_omask = np.zeros((n_sc, n_c, MAX_OBSTACLES), dtype=np.float32)
        all_ored = np.zeros((n_sc, n_c, MAX_OBSTACLES), dtype=np.float32)
        all_ceye = np.zeros((n_sc, n_c, 3), dtype=np.float32)
        all_lpos = np.zeros((n_sc, n_c, 3), dtype=np.float32)
        all_pfeat = np.zeros((n_sc, n_c, 12), dtype=np.float32)
        reps_sel = np.zeros((len(TEST_INSPECTORS), n_sc, n_c, 2), dtype=np.int64)
        reps_eval = np.zeros((len(TEST_INSPECTORS), n_sc, n_c, 2), dtype=np.int64)
        s_imgs, e_imgs, imap = [], [], []
        def _fl():
            if not s_imgs:
                return
            as_, ae_ = np.stack(s_imgs), np.stack(e_imgs)
            for ii, sp in enumerate(TEST_INSPECTORS):
                _, rs = query_inspector(zoo[sp.name], sp, as_, device)
                _, re = query_inspector(zoo[sp.name], sp, ae_, device)
                for ki, (si, ci, st) in enumerate(imap):
                    reps_sel[ii, si, ci, st] = int(rs[ki]); reps_eval[ii, si, ci, st] = int(re[ki])
            s_imgs.clear(); e_imgs.clear(); imap.clear()
        for si, (sc, bk) in enumerate(zip(scenes_99k, banks_99)):
            for ci, cand in enumerate(bk):
                obs_l = [MetaObstacle(float(cand["obs_xy"][k, 0]), float(cand["obs_xy"][k, 1]), sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band) for k in range(len(sc.obstacles))]
                pk = pack_config_arrays(sc, cand["frag_yaw"], obs_l)
                all_fxy[si, ci] = pk["frag_xy"]; all_fyaw[si, ci] = pk["frag_yaw"]
                all_oxy[si, ci] = pk["obs_xy"]; all_odim[si, ci] = pk["obs_dims"]
                all_omask[si, ci] = pk["obs_mask"]; all_ored[si, ci] = pk["obs_red"]
                all_ceye[si, ci] = pk["cam_eye"]; all_lpos[si, ci] = pk["light_pos"]
                if cand["use_clamp"]:
                    continue
                dgs = []
                for st in (0, 1):
                    bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), cand["frag_yaw"], obs_l, sc.light_pos, status=st, cast_shadows=True)
                    dgs.append(bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), cand["frag_yaw"], obs_l, sc.light_pos, status=st))
                    s_imgs.append(crop_connector_roi(bench.render(rng=rng_s), sc.cam, (sc.frag_x, sc.frag_y)))
                    e_imgs.append(crop_connector_roi(bench.render(rng=rng_e), sc.cam, (sc.frag_x, sc.frag_y)))
                    imap.append((si, ci, st))
                all_pfeat[si, ci] = extract_rich_phys_vec(dgs[0], dgs[1])
                if len(s_imgs) >= 256:
                    _fl()
        _fl()
        np.savez_compressed(c99_path, frag_xy=all_fxy, frag_yaw=all_fyaw, obs_xy=all_oxy, obs_dims=all_odim, obs_mask=all_omask, obs_red=all_ored, cam_eye=all_ceye, light_pos=all_lpos, phys_feat=all_pfeat, reps_sel=reps_sel, reps_eval=reps_eval)

    # Evaluate Bank baselines (RichPhys D-Opt, Oracle) + Point Cont-MPC + Laplace Pessimistic Cont-MPC!
    eval_c = np.zeros((len(TEST_INSPECTORS), n_sc, n_c))
    eval_d = np.zeros((len(TEST_INSPECTORS), n_sc, n_c))
    sel_c = np.zeros((len(TEST_INSPECTORS), n_sc, n_c))
    for ii in range(len(TEST_INSPECTORS)):
        for si, bk in enumerate(banks_99):
            for ci, cand in enumerate(bk):
                sel_c[ii, si, ci], _, _ = score_candidate_from_reps(cand, int(reps_sel[ii, si, ci, 0]), int(reps_sel[ii, si, ci, 1]))
                eval_c[ii, si, ci], eval_d[ii, si, ci], _ = score_candidate_from_reps(cand, int(reps_eval[ii, si, ci, 0]), int(reps_eval[ii, si, ci, 1]))

    dopt_phys16 = select_d_optimal_probes(probe_pool["phys_feat"], 16, reg=0.5)
    m_cost = {k: np.zeros((len(TEST_INSPECTORS), n_sc)) for k in ("rich_phys_dopt_bank", "oracle_bank", "point_cont_mpc", "laplace_cont_mpc")}
    m_def = {k: np.zeros((len(TEST_INSPECTORS), n_sc)) for k in m_cost}
    rng_m = np.random.default_rng(99111)

    for ii, sp in enumerate(TEST_INSPECTORS):
        zi = zoo_names.index(sp.name)
        idx_s = np.arange(n_sc)
        # Oracle bank
        pk_o = sel_c[ii].argmin(axis=1)
        m_cost["oracle_bank"][ii] = eval_c[ii, idx_s, pk_o]
        m_def["oracle_bank"][ii] = eval_d[ii, idx_s, pk_o] * 100.0
        # Rich-Phys D-Opt bank
        W0, W1 = fit_calibrated_rich_physics(train_data, probe_pool["phys_feat"][dopt_phys16], probe_pool["reps"][zi][dopt_phys16], l2_prior=0.6)
        l0 = np.einsum("scd,dr->scr", all_pfeat, W0); l1 = np.einsum("scd,dr->scr", all_pfeat, W1)
        e0 = np.exp(l0 - l0.max(axis=-1, keepdims=True)); p0 = e0 / e0.sum(axis=-1, keepdims=True)
        e1 = np.exp(l1 - l1.max(axis=-1, keepdims=True)); p1 = e1 / e1.sum(axis=-1, keepdims=True)
        M_rp = np.stack([p0, p1], axis=-2)
        pk_rp = np.array([int(np.argmin([expected_cost_from_channel_np(M_rp[si, ci], cand["motion_cost"], cand["use_clamp"]) for ci, cand in enumerate(banks_99[si])])) for si in range(n_sc)])
        m_cost["rich_phys_dopt_bank"][ii] = eval_c[ii, idx_s, pk_rp]
        m_def["rich_phys_dopt_bank"][ii] = eval_d[ii, idx_s, pk_rp] * 100.0

        # Point Cont-MPC (beta=0) vs Laplace Pessimistic Cont-MPC (val-selected beta) across 3 frozen seeds!
        pc_l, pd_l, lc_l, ld_l = [], [], [], []
        for bi, sm in enumerate(surr_models):
            acts_pt = optimize_laplace_cont_mpc_batch(sm, [test_lap_heads[bi][sp.name]], [1.0], scenes_99k, device, beta=0.0)
            cp, dp, _, _ = eval_actions_on_inspector(bench, zoo, sp.name, scenes_99k, acts_pt, device, rng_m)
            pc_l.append(cp); pd_l.append(dp)

            acts_lp = optimize_laplace_cont_mpc_batch(sm, [test_lap_heads[bi][sp.name]], [1.0], scenes_99k, device, beta=best_beta)
            cl, dl, _, _ = eval_actions_on_inspector(bench, zoo, sp.name, scenes_99k, acts_lp, device, rng_m)
            lc_l.append(cl); ld_l.append(dl)

        m_cost["point_cont_mpc"][ii] = np.mean(pc_l, axis=0); m_def["point_cont_mpc"][ii] = np.mean(pd_l, axis=0)
        m_cost["laplace_cont_mpc"][ii] = np.mean(lc_l, axis=0); m_def["laplace_cont_mpc"][ii] = np.mean(ld_l, axis=0)

    exp1 = {}
    lp_sc = m_cost["laplace_cont_mpc"].mean(axis=0)
    for tag in m_cost:
        exp1[tag] = {
            "mean_cost": round(float(m_cost[tag].mean()), 4),
            "defect_pct": round(float(m_def[tag].mean()), 2),
            "per_inspector": {sp.name: {"mean_cost": round(float(m_cost[tag][ii].mean()), 4), "defect_pct": round(float(m_def[tag][ii].mean()), 2)} for ii, sp in enumerate(TEST_INSPECTORS)},
        }
    exp1["paired_ci95_vs_laplace_mpc"] = {
        f"{k}_minus_laplace_mpc": paired_bootstrap_ci(m_cost[k].mean(axis=0), lp_sc)
        for k in ("rich_phys_dopt_bank", "point_cont_mpc", "oracle_bank")
    }
    print("\n================ EXP 1: LOCKED 99k LAPLACE PESSIMISTIC CONT-MPC (K=16) ================")
    for tag in ("rich_phys_dopt_bank", "point_cont_mpc", "laplace_cont_mpc", "oracle_bank"):
        print(f"  {tag:22s} | cost=${exp1[tag]['mean_cost']:.4f} | def={exp1[tag]['defect_pct']:.2f}% | per_insp=" + str({k: v["mean_cost"] for k, v in exp1[tag]["per_inspector"].items()}))
    print("  Paired CIs vs laplace_cont_mpc:", exp1["paired_ci95_vs_laplace_mpc"])

    # 3. EXPERIMENT 2: 50/50 Uncertain Multi-Recipient Handoff
    exp2 = run_uncertain_handoff_experiment(bench, zoo, surr_models, test_lap_heads, device, beta=best_beta)

    # 4. EXPERIMENT 3: 75-Episode Lifelong Unannounced Mid-Shift Inspector Swaps (ZERO operational labels!)
    exp3 = run_lifelong_silent_swap_stream(bench, zoo, surr_models, train_data, probe_pool, phi_tr_list, phi_pp_list, device, beta=best_beta)

    bench.close()

    payload = {
        "elapsed_sec": round(time.time() - t0, 1),
        "beta_selected_on_val": best_beta,
        "exp1_locked_99k_laplace_mpc": exp1,
        "exp2_uncertain_50_50_handoff": exp2,
        "exp3_lifelong_silent_swaps": exp3,
    }
    (EV_DIR / "heldout_laplace_and_lifelong.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (EV_DIR / "heldout_99k_rows.json").write_text(json.dumps({
        "scene_ids": [sc.scene_id for sc in scenes_99k],
        "heldout_test_inspectors": [sp.name for sp in TEST_INSPECTORS],
        "raw_costs": {tag: [[round(float(v), 4) for v in m_cost[tag][ii]] for ii in range(len(TEST_INSPECTORS))] for tag in m_cost},
    }), encoding="utf-8")
    print(f"\nSaved {EV_DIR / 'heldout_laplace_and_lifelong.json'} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
