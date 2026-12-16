"""Phase 0 Foundation Repair & Isolated Attribution Audit.

Executes strictly Phase 0 (NO Phase 1 experiments, NO new model training):
  Part A: Isolated pi-fix-only rerun of the exact task-6552 protocol (same 17 checkpoints, same 60 scenes
          105000..105059, same original candidate bank, same random seeds, same K=16 probes), changing ONLY
          continuous rotation pricing from C_ROT * dy to centralized C_ROT * (dy / pi).
          Logs full per-episode decomposition: actions, feasibility, predicted cost, realized cost, motion,
          check, escalation, expected rework, expected defect, expected shipped defects, conditional missed-jam
          rate, false rework rate, inspection coverage, reports, confidences, physical visibilities, probe IDs.
  Part B: Separate bank-deduplication comparison (measuring exact duplicate counts per scene and comparing
          original vs. deduplicated bank/CEM cleanly without conflating with Part A).
  Part C: Exact reproduction of GPT's 5-policy veto decomposition (U, V, G, B, P) on archived 97k+99k caches.
  Part D: Programmatic seed-range audit across all historical and proposed Phase 1 ranges.

Preserves all historical evidence under `docs/evidence/fresh-cohort-v1/` intact.
Writes new outputs strictly under `docs/evidence/selective-personalization-p0/`.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mujoco_afterimage.afterimage_ttt import select_d_optimal_probes
from mujoco_afterimage.env_meta_mj import (
    MAX_OBSTACLES,
    TABLE_HALF,
    CameraSpec,
    MetaMuJoCoBench,
    MetaObstacle,
    MetaScene,
    crop_connector_roi,
    project_feasible_meta,
    sample_meta_scene,
)
from mujoco_afterimage.factor_ttt import SE3FactorSurrogate, train_factor_surrogate_seed
from mujoco_afterimage.fresh_cohort_eval import (
    FRESH_INSP_DIR,
    FRESH_SPECS,
    FreshSpec,
    build_fresh_backbone,
    fit_rays_only_bins,
    query_fresh_inspector,
)
from mujoco_afterimage.inspector_zoo import train_or_load_zoo
from mujoco_afterimage.laplace_and_lifelong import fit_laplace_binary_heads
from mujoco_afterimage.meta_afterimage import (
    RUN_DIR,
    SEEDS,
    TRAIN_INSPECTORS,
    build_meta_candidate_bank,
    collect_meta_rollouts,
    extract_rich_phys_vec,
    paired_bootstrap_ci,
)
from selective_personalization.pricing import (
    C_CHECK,
    C_DEFECT,
    C_LOCK,
    C_MOVE,
    C_PROBE,
    C_REWORK,
    C_ROT,
    PI_JAM,
    expected_post_cost_np,
    motion_cost_np,
    motion_cost_torch,
    score_episode_components,
    verify_action_feasibility,
    wrap_angle_np,
)
from selective_personalization.splits import audit_all_seed_ranges

OUT_DIR = Path("docs/evidence/selective-personalization-p0")
OLD_FRESH_DIR = Path("docs/evidence/fresh-cohort-v1")


def deduplicate_bank(bank: list[dict]) -> tuple[list[dict], int]:
    """Remove exact duplicate physical (frag_yaw, obs_xy) entries while preserving order and clamp."""
    seen = set()
    kept = []
    n_dups = 0
    for c in bank:
        if c["use_clamp"]:
            kept.append(c)
            continue
        key = (round(float(c["frag_yaw"]), 6), tuple(np.round(np.asarray(c["obs_xy"], dtype=np.float64).ravel(), 6)))
        if key in seen:
            n_dups += 1
            continue
        seen.add(key)
        kept.append(c)
    return kept, n_dups


def load_one_fresh_inspector(sp: FreshSpec, device: torch.device) -> nn.Module:
    net = build_fresh_backbone(sp.arch, pretrained=False).to(device)
    sd = torch.load(FRESH_INSP_DIR / f"{sp.name}.pt", map_location=device, weights_only=True)
    net.load_state_dict(sd["state_dict"])
    net.eval()
    return net


def rich_phys_predict_risk_batch_fixed(
    bench: MetaMuJoCoBench,
    sc: MetaScene,
    yaws: np.ndarray,
    obs_xys: np.ndarray,
    heads: list[dict],
    mix_weights: list[float],
    c_defect: float = C_DEFECT,
    rays_only_bins: np.ndarray | None = None,
) -> np.ndarray:
    """Exact MuJoCo mj_ray evaluation using CENTRALIZED `motion_cost_np` (normalizing rotation by pi!)."""
    N = len(yaws)
    M = len(sc.obstacles)
    init_xy = np.array([[o.x, o.y] for o in sc.obstacles], dtype=np.float64)
    risks = np.zeros(N, dtype=np.float64)

    for i in range(N):
        obs_l = [
            MetaObstacle(float(obs_xys[i, k, 0]), float(obs_xys[i, k, 1]),
                         sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band)
            for k in range(M)
        ]
        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(yaws[i]), obs_l, sc.light_pos, status=0, cast_shadows=True)
        d0 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(yaws[i]), obs_l, sc.light_pos, status=0)
        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(yaws[i]), obs_l, sc.light_pos, status=1, cast_shadows=True)
        d1 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(yaws[i]), obs_l, sc.light_pos, status=1)
        mc = motion_cost_np(sc.frag_yaw, float(yaws[i]), init_xy, obs_xys[i])
        if rays_only_bins is not None:
            b0 = int(np.clip(round(d0["vis_pad"] * 9.0), 0, 9))
            b1 = int(np.clip(round(d1["vis_pad"] * 9.0), 0, 9))
            post = expected_post_cost_np(float(rays_only_bins[0, b0]), float(rays_only_bins[1, b1]), c_defect=c_defect)
        else:
            phi = extract_rich_phys_vec(d0, d1)
            post = 0.0
            for hd, mw in zip(heads, mix_weights):
                z0 = float(np.dot(phi, hd["w0"]))
                z1 = float(np.dot(phi, hd["w1"]))
                p0 = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z0))))
                p1 = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z1))))
                post += mw * expected_post_cost_np(p0, p1, c_defect=c_defect)
        risks[i] = mc + post
    return risks


def optimize_exact_ray_cont_cem_fixed(
    bench: MetaMuJoCoBench,
    sc: MetaScene,
    heads: list[dict],
    mix_weights: list[float],
    rng: np.random.Generator,
    c_defect: float = C_DEFECT,
    rays_only_bins: np.ndarray | None = None,
    dedup_bank: bool = False,
    n_init_rand: int = 64,
    n_iters: int = 3,
    n_pop: int = 64,
    n_elite: int = 12,
) -> dict:
    """Matched continuous CEM using CENTRALIZED `motion_cost_np` (pi-normalized!)."""
    raw_bank = build_meta_candidate_bank(sc)
    if dedup_bank:
        raw_bank, _ = deduplicate_bank(raw_bank)
    bank = [c for c in raw_bank if not c["use_clamp"]]
    M = len(sc.obstacles)
    dims = np.array([[o.hx, o.hy, o.hz] for o in sc.obstacles], dtype=np.float64)
    init_xy = np.array([[o.x, o.y] for o in sc.obstacles], dtype=np.float64)

    yaws_l = [float(c["frag_yaw"]) for c in bank]
    xys_l = [np.asarray(c["obs_xy"], dtype=np.float64) for c in bank]
    for _ in range(n_init_rand):
        base = bank[int(rng.integers(0, len(bank)))]
        y_new = float(wrap_angle_np(float(base["frag_yaw"]) + float(rng.normal(0.0, 0.35))))
        xy_new = np.asarray(base["obs_xy"], dtype=np.float64) + rng.normal(0.0, 0.06, size=(M, 2))
        xy_new = project_feasible_meta((sc.frag_x, sc.frag_y), xy_new, dims)
        yaws_l.append(y_new)
        xys_l.append(xy_new)

    yaws = np.array(yaws_l, dtype=np.float64)
    xys = np.stack(xys_l, axis=0)
    risks = rich_phys_predict_risk_batch_fixed(bench, sc, yaws, xys, heads, mix_weights, c_defect=c_defect, rays_only_bins=rays_only_bins)

    best_idx = int(np.argmin(risks))
    best_cost = float(risks[best_idx])
    best_yaw = float(yaws[best_idx])
    best_xy = xys[best_idx].copy()

    for _ in range(n_iters):
        el_idx = np.argsort(risks)[:n_elite]
        el_yaws = yaws[el_idx]
        el_xys = xys[el_idx]
        mean_yaw = math.atan2(float(np.mean(np.sin(el_yaws))), float(np.mean(np.cos(el_yaws))))
        yaw_diffs = np.array([float(wrap_angle_np(float(y) - mean_yaw)) for y in el_yaws])
        std_yaw = max(0.05, float(np.std(yaw_diffs)))
        mean_xy = el_xys.mean(axis=0)
        std_xy = np.maximum(0.012, el_xys.std(axis=0))

        new_yaws = np.array([float(wrap_angle_np(mean_yaw + float(rng.normal(0.0, std_yaw)))) for _ in range(n_pop)], dtype=np.float64)
        new_xys = np.zeros((n_pop, M, 2), dtype=np.float64)
        for j in range(n_pop):
            cand_xy = mean_xy + rng.normal(0.0, std_xy)
            new_xys[j] = project_feasible_meta((sc.frag_x, sc.frag_y), cand_xy, dims)

        new_risks = rich_phys_predict_risk_batch_fixed(bench, sc, new_yaws, new_xys, heads, mix_weights, c_defect=c_defect, rays_only_bins=rays_only_bins)
        yaws = np.concatenate([el_yaws, new_yaws], axis=0)
        xys = np.concatenate([el_xys, new_xys], axis=0)
        risks = np.concatenate([risks[el_idx], new_risks], axis=0)
        bi = int(np.argmin(risks))
        if float(risks[bi]) < best_cost:
            best_cost = float(risks[bi])
            best_yaw = float(yaws[bi])
            best_xy = xys[bi].copy()

    if C_LOCK < best_cost:
        return {"use_clamp": True, "frag_yaw": sc.frag_yaw, "obs_xy": init_xy, "motion_cost": 0.0, "pred_cost": C_LOCK}
    mc = motion_cost_np(sc.frag_yaw, best_yaw, init_xy, best_xy)
    return {"use_clamp": False, "frag_yaw": best_yaw, "obs_xy": best_xy, "motion_cost": mc, "pred_cost": best_cost}


def optimize_surrogate_cont_adam_batch_fixed(
    surr: SE3FactorSurrogate,
    heads: list[dict],
    mix_weights: list[float],
    scenes: list[MetaScene],
    device: torch.device,
    beta: float = 0.0,
    c_defect: float = C_DEFECT,
    steps: int = 38,
    lr: float = 0.055,
) -> list[dict]:
    """Batched Adam continuous MPC using CENTRALIZED `motion_cost_torch` & `motion_cost_np` (pi-normalized!)."""
    surr.eval()
    B = len(scenes)
    S = 6
    w0_list = [torch.tensor(h["w0"], dtype=torch.float32, device=device) for h in heads]
    w1_list = [torch.tensor(h["w1"], dtype=torch.float32, device=device) for h in heads]
    S0_list = [torch.tensor(h["S0"], dtype=torch.float32, device=device) for h in heads]
    S1_list = [torch.tensor(h["S1"], dtype=torch.float32, device=device) for h in heads]

    frag_xy = np.zeros((B, 2), dtype=np.float32)
    frag_yaw0 = np.zeros((B,), dtype=np.float32)
    cam_eye = np.zeros((B, 3), dtype=np.float32)
    light_pos = np.zeros((B, 3), dtype=np.float32)
    obs_xy0 = np.zeros((B, MAX_OBSTACLES, 2), dtype=np.float32)
    obs_dims = np.zeros((B, MAX_OBSTACLES, 3), dtype=np.float32)
    obs_mask = np.zeros((B, MAX_OBSTACLES), dtype=np.float32)
    obs_red = np.zeros((B, MAX_OBSTACLES), dtype=np.float32)
    init_yaws = np.zeros((B, S), dtype=np.float32)
    init_xys = np.zeros((B, S, MAX_OBSTACLES, 2), dtype=np.float32)

    for b, sc in enumerate(scenes):
        frag_xy[b] = [sc.frag_x, sc.frag_y]
        frag_yaw0[b] = sc.frag_yaw
        cam_eye[b] = sc.cam.eye_pos()
        light_pos[b] = sc.light_pos
        eye = sc.cam.eye_pos()
        cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
        d_cam = np.array([eye[0] - sc.frag_x, eye[1] - sc.frag_y]); d_cam /= np.linalg.norm(d_cam)
        p_cam = np.array([-d_cam[1], d_cam[0]])
        d_lit = np.array([sc.light_pos[0] - sc.frag_x, sc.light_pos[1] - sc.frag_y]); d_lit /= np.linalg.norm(d_lit)
        p_lit = np.array([-d_lit[1], d_lit[0]])
        for k, ob in enumerate(sc.obstacles):
            obs_xy0[b, k] = [ob.x, ob.y]
            obs_dims[b, k] = [ob.hx, ob.hy, ob.hz]
            obs_mask[b, k] = 1.0
            obs_red[b, k] = 1.0 if ob.has_red_band else 0.0
        starts = [
            (cam_dir, 0.0, 0.0),
            (cam_dir, 0.17, 0.0),
            (cam_dir, 0.17, 0.17),
            (cam_dir + math.radians(52.0), 0.15, 0.0),
            (cam_dir + math.radians(86.0), 0.12, 0.0),
            (cam_dir - math.radians(86.0), 0.12, 0.0),
        ]
        for s_i, (y_s, m_fg, m_sh) in enumerate(starts):
            init_yaws[b, s_i] = float(wrap_angle_np(y_s))
            xy_s = obs_xy0[b].copy()
            if m_fg > 0 and len(sc.obstacles) >= 1:
                xy_s[0] = obs_xy0[b, 0] + m_fg * p_cam
            if m_sh > 0 and len(sc.obstacles) >= 2:
                xy_s[1] = obs_xy0[b, 1] + m_sh * p_lit
            init_xys[b, s_i] = np.clip(xy_s, -TABLE_HALF, TABLE_HALF)

    N = B * S
    t_fxy = torch.from_numpy(np.repeat(frag_xy, S, axis=0)).to(device)
    t_fy0 = torch.from_numpy(np.repeat(frag_yaw0, S, axis=0)).to(device)
    t_cam = torch.from_numpy(np.repeat(cam_eye, S, axis=0)).to(device)
    t_lit = torch.from_numpy(np.repeat(light_pos, S, axis=0)).to(device)
    t_oxy0 = torch.from_numpy(np.repeat(obs_xy0, S, axis=0)).to(device)
    t_odim = torch.from_numpy(np.repeat(obs_dims, S, axis=0)).to(device)
    t_omsk = torch.from_numpy(np.repeat(obs_mask, S, axis=0)).to(device)
    t_ored = torch.from_numpy(np.repeat(obs_red, S, axis=0)).to(device)

    yaw_p = nn.Parameter(torch.from_numpy(init_yaws.reshape(N)).to(device))
    oxy_p = nn.Parameter(torch.from_numpy(init_xys.reshape(N, MAX_OBSTACLES, 2)).to(device))
    opt = torch.optim.Adam([yaw_p, oxy_p], lr=lr)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        oxy_c = torch.clamp(oxy_p, -TABLE_HALF, TABLE_HALF)
        phi = surr.basis(t_fxy, yaw_p, oxy_c, t_odim, t_omsk, t_ored, t_cam, t_lit)
        post_risk = torch.zeros((N,), dtype=torch.float32, device=device)
        for w0, w1, S0, S1, mw in zip(w0_list, w1_list, S0_list, S1_list, mix_weights):
            z0 = phi @ w0
            z1 = phi @ w1
            if beta > 0.0:
                s0 = torch.sqrt(torch.clamp(((phi @ S0) * phi).sum(dim=-1), min=1e-6))
                s1 = torch.sqrt(torch.clamp(((phi @ S1) * phi).sum(dim=-1), min=1e-6))
                p0 = torch.sigmoid(z0 - beta * s0)
                p1 = torch.sigmoid(z1 + beta * s1)
            else:
                p0 = torch.sigmoid(z0)
                p1 = torch.sigmoid(z1)
            post_risk = post_risk + float(mw) * (C_CHECK + (1.0 - PI_JAM) * (1.0 - p0) * C_REWORK + PI_JAM * p1 * c_defect)

        mc_t = motion_cost_torch(t_fy0, yaw_p, t_oxy0, oxy_c, t_omsk, eps=1e-8)
        df = torch.sqrt(((oxy_c - t_fxy[:, None, :]) ** 2).sum(dim=-1) + 1e-8)
        pen = F.relu(0.115 - df) * t_omsk * 40.0
        total = post_risk + mc_t + pen.sum(dim=-1)
        total.sum().backward()
        opt.step()

    with torch.no_grad():
        oxy_final = torch.clamp(oxy_p, -TABLE_HALF, TABLE_HALF).cpu().numpy().reshape(B, S, MAX_OBSTACLES, 2)
        yaw_final = yaw_p.cpu().numpy().reshape(B, S)

    acts = []
    for b, sc in enumerate(scenes):
        M = len(sc.obstacles)
        dims = np.array([[o.hx, o.hy, o.hz] for o in sc.obstacles], dtype=np.float64)
        init_xy = np.array([[o.x, o.y] for o in sc.obstacles], dtype=np.float64)
        best_c = C_LOCK
        best_act = {"use_clamp": True, "frag_yaw": sc.frag_yaw, "obs_xy": init_xy, "motion_cost": 0.0, "pred_cost": C_LOCK}
        for s_i in range(S):
            xy_p = project_feasible_meta((sc.frag_x, sc.frag_y), oxy_final[b, s_i, :M], dims)
            y_v = float(wrap_angle_np(float(yaw_final[b, s_i])))
            xy_pad = np.zeros((1, MAX_OBSTACLES, 2), dtype=np.float32); xy_pad[0, :M] = xy_p
            with torch.no_grad():
                phi_b = surr.basis(
                    torch.tensor([[sc.frag_x, sc.frag_y]], dtype=torch.float32, device=device),
                    torch.tensor([y_v], dtype=torch.float32, device=device),
                    torch.from_numpy(xy_pad).to(device),
                    torch.from_numpy(obs_dims[b : b + 1]).to(device),
                    torch.from_numpy(obs_mask[b : b + 1]).to(device),
                    torch.from_numpy(obs_red[b : b + 1]).to(device),
                    torch.from_numpy(cam_eye[b : b + 1]).to(device),
                    torch.from_numpy(light_pos[b : b + 1]).to(device),
                )
                post = 0.0
                for w0, w1, S0, S1, mw in zip(w0_list, w1_list, S0_list, S1_list, mix_weights):
                    z0 = (phi_b @ w0).item(); z1 = (phi_b @ w1).item()
                    if beta > 0.0:
                        s0 = math.sqrt(max(1e-6, float(((phi_b @ S0) * phi_b).sum().item())))
                        s1 = math.sqrt(max(1e-6, float(((phi_b @ S1) * phi_b).sum().item())))
                        p0 = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z0 - beta * s0))))
                        p1 = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z1 + beta * s1))))
                    else:
                        p0 = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z0))))
                        p1 = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z1))))
                    post += mw * expected_post_cost_np(p0, p1, c_defect=c_defect)
            mc = motion_cost_np(sc.frag_yaw, y_v, init_xy, xy_p)
            if mc + post < best_c:
                best_c = mc + post
                best_act = {"use_clamp": False, "frag_yaw": y_v, "obs_xy": xy_p, "motion_cost": mc, "pred_cost": best_c}
        acts.append(best_act)
    return acts


def eval_actions_logged(
    bench: MetaMuJoCoBench,
    net: nn.Module,
    spec: FreshSpec,
    scenes: list[MetaScene],
    acts: list[dict],
    device: torch.device,
    rng: np.random.Generator,
    record_vis: bool = True,
) -> list[dict]:
    """Evaluate actions and return complete per-episode decomposed diagnostics."""
    imgs, metas, active_idx, vis_map = [], [], [], {}
    for i, (sc, act) in enumerate(zip(scenes, acts)):
        if act["use_clamp"]:
            continue
        obs_l = [
            MetaObstacle(float(act["obs_xy"][k, 0]), float(act["obs_xy"][k, 1]),
                         sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band)
            for k in range(len(sc.obstacles))
        ]
        meta = {"frag_xy": (sc.frag_x, sc.frag_y), "frag_yaw": float(act["frag_yaw"]), "cam_eye": sc.cam.eye_pos().tolist(), "light_pos": sc.light_pos}
        for st in (0, 1):
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(act["frag_yaw"]), obs_l, sc.light_pos, status=st, cast_shadows=True)
            if record_vis:
                d = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(act["frag_yaw"]), obs_l, sc.light_pos, status=st)
                vis_map[(i, st)] = d
            imgs.append(crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y)))
            metas.append(meta)
        active_idx.append(i)

    reps_map, conf_map = {}, {}
    if imgs:
        probs, reps = query_fresh_inspector(net, spec, np.stack(imgs, axis=0), metas, device)
        confs = probs.max(axis=1)
        for j, idx in enumerate(active_idx):
            reps_map[idx] = (int(reps[2 * j]), int(reps[2 * j + 1]))
            conf_map[idx] = (round(float(confs[2 * j]), 4), round(float(confs[2 * j + 1]), 4))

    rows = []
    for i, (sc, act) in enumerate(zip(scenes, acts)):
        dims = np.array([[o.hx, o.hy, o.hz] for o in sc.obstacles], dtype=np.float64)
        feas = verify_action_feasibility((sc.frag_x, sc.frag_y), np.asarray(act["obs_xy"]), dims, use_clamp=bool(act["use_clamp"]))
        if act["use_clamp"]:
            comp = score_episode_components(True, 0.0, None, None)
            r0, r1, c0, c1, vis_d = -1, -1, None, None, None
        else:
            r0, r1 = reps_map[i]
            c0, c1 = conf_map[i]
            comp = score_episode_components(False, float(act["motion_cost"]), r0, r1)
            vis_d = None
            if record_vis:
                d0, d1 = vis_map[(i, 0)], vis_map[(i, 1)]
                vis_d = {
                    "vis_pad0": round(float(d0["vis_pad"]), 4),
                    "vis_pad1": round(float(d1["vis_pad"]), 4),
                    "vis_latch1": round(float(d1["vis_latch"]), 4),
                    "in_shadow": round(float(d0["in_shadow"]), 4),
                    "bg_red": round(float(d0["bg_red_overlap"]), 4),
                    "rel_angle_deg": round(float(d0["rel_angle_deg"]), 2),
                }
        rows.append({
            "scene_id": sc.scene_id,
            "use_clamp": bool(act["use_clamp"]),
            "frag_yaw": round(float(act["frag_yaw"]), 5),
            "feasible": feas["feasible"],
            "pred_cost": round(float(act.get("pred_cost", comp["total_cost"])), 4),
            **{k: (round(float(v), 4) if isinstance(v, float) else int(v)) for k, v in comp.items()},
            "r0": r0, "r1": r1, "conf0": c0, "conf1": c1,
            "vis": vis_d,
        })
    return rows


def aggregate_rows(rows_nested: list[list[dict]]) -> dict:
    """Aggregate (n_insps x n_scenes) decomposed rows into exact separate economic & reliability metrics."""
    flat = [r for sub in rows_nested for r in sub]
    n = len(flat)
    insp_w = np.array([float(r["inspected"]) for r in flat], dtype=np.float64)
    tot_insp = float(insp_w.sum())
    feas_ok = sum(1 for r in flat if r["feasible"])
    cond_mj = float(np.sum(insp_w * np.array([float(r["cond_missed_jam"]) for r in flat])) / tot_insp) if tot_insp > 0 else 0.0
    cond_fr = float(np.sum(insp_w * np.array([float(r["false_rework"]) for r in flat])) / tot_insp) if tot_insp > 0 else 0.0
    return {
        "n_trials": n,
        "mean_total_cost": round(float(np.mean([r["total_cost"] for r in flat])), 4),
        "mean_pred_cost": round(float(np.mean([r["pred_cost"] for r in flat])), 4),
        "mean_selection_optimism": round(float(np.mean([r["total_cost"] - r["pred_cost"] for r in flat])), 4),
        "mean_motion_cost": round(float(np.mean([r["motion_cost"] for r in flat])), 4),
        "mean_check_cost": round(float(np.mean([r["check_cost"] for r in flat])), 4),
        "mean_escalation_cost": round(float(np.mean([r["escalation_cost"] for r in flat])), 4),
        "mean_rework_cost": round(float(np.mean([r["expected_rework_cost"] for r in flat])), 4),
        "mean_defect_cost": round(float(np.mean([r["expected_defect_cost"] for r in flat])), 4),
        "expected_shipped_defect_pct": round(100.0 * float(np.mean([r["expected_shipped_defect"] for r in flat])), 3),
        "cond_missed_jam_pct_given_inspected": round(100.0 * cond_mj, 3),
        "false_rework_pct_given_inspected": round(100.0 * cond_fr, 3),
        "inspection_coverage_pct": round(100.0 * tot_insp / max(1, n), 2),
        "escalation_pct": round(100.0 * (n - tot_insp) / max(1, n), 2),
        "feasible_pct": round(100.0 * feas_ok / max(1, n), 2),
    }


def reproduce_gpt_veto_decomposition() -> dict:
    """Exact reproduction of GPT's 5-policy veto decomposition (U, V, G, B, P) on archived 97k+99k caches."""
    out = {}
    for dedup in (False, True):
        per_split = []
        for split in (97, 99):
            with np.load(RUN_DIR / f"test_ood_fresh{split}k_cache.npz") as d:
                yaw = d["frag_yaw"].astype(float)
                xy = d["obs_xy"].astype(float)
                delta = yaw - yaw[:, :1]
                motion = 4.5 * np.linalg.norm(xy - xy[:, :1], axis=-1).sum(axis=-1)
                motion += 0.45 * np.abs(np.arctan2(np.sin(delta), np.cos(delta))) / np.pi

                def _cost(r):
                    val = 0.2 + motion + 3.0 * (r[..., 0] != 0) + 4.5 * (r[..., 1] == 0)
                    val[:, :, 31] = 2.6
                    return val

                sel, ev = _cost(d["reps_sel"]), _cost(d["reps_eval"])
            if dedup:
                poses = np.concatenate([yaw[:, :, None], xy.reshape(80, 32, -1)], axis=2)
                for j in range(80):
                    keep = np.unique(poses[j, :31], axis=0, return_index=True)[1]
                    sel[:, j, np.setdiff1d(np.arange(31), keep)] = np.inf
            i = np.arange(5)[:, None]
            j = np.arange(80)[None, :]
            u = sel.mean(0).argmin(1)
            v = np.where(sel[i, j, u] < 2.60, u, 31)
            capped = np.minimum(sel, 2.60)
            shared = capped[:, :, :31].mean(0).argmin(1)
            g = np.where(sel[i, j, shared] < 2.60, shared, 31)
            left, right = np.array(list(itertools.combinations(range(31), 2))).T
            pair = np.minimum(capped[:, :, left], capped[:, :, right]).mean(0).argmin(1)
            a, b = left[pair], right[pair]
            best = np.where(sel[i, j, a] <= sel[i, j, b], a, b)
            b2 = np.where(sel[i, j, best] < 2.60, best, 31)
            p = sel.argmin(2)
            per_split.append(np.array([ev[i, j, k].mean(0) for k in (u, v, g, b2, p)]))

        c = np.concatenate(per_split, axis=1)  # (5, 160)
        u_m, v_m, g_m, b_m, p_m = [float(x) for x in c.mean(1)]
        tot_gain = u_m - p_m
        def _ci(diff):
            draws = np.random.default_rng(21).choice(diff, (5000, len(diff))).mean(axis=1)
            return [round(float(diff.mean()), 4), round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]
        out[f"dedup_{str(dedup).lower()}"] = {
            "U_universal": round(u_m, 4),
            "V_frozen_U_plus_veto": round(v_m, 4),
            "G_reselect_shared_plus_veto": round(g_m, 4),
            "B_two_layout_menu_plus_veto": round(b_m, 4),
            "P_fully_personalized": round(p_m, 4),
            "veto_alone_share_pct": round(100.0 * (u_m - v_m) / tot_gain, 2),
            "shared_reselect_plus_veto_share_pct": round(100.0 * (u_m - g_m) / tot_gain, 2),
            "two_layout_menu_share_pct": round(100.0 * (u_m - b_m) / tot_gain, 2),
            "ci95_U_minus_V": _ci(c[0] - c[1]),
            "ci95_V_minus_G": _ci(c[1] - c[2]),
            "ci95_G_minus_P": _ci(c[2] - c[4]),
        }
    return out


def build_probe_pool_once(bench: MetaMuJoCoBench, device: torch.device) -> dict:
    """Re-render 32 calibration probe configs once and query each fresh inspector one-at-a-time (low VRAM!)."""
    pp_orig = np.load(RUN_DIR / "calibration_probe_pool_32.npz")
    P = len(pp_orig["frag_yaw"])
    rng = np.random.default_rng(1050001)
    raw_imgs, metas, phys_vecs, vis_pads = [], [], [], []
    for p in range(P):
        sc_fxy = (float(pp_orig["frag_xy"][p, 0]), float(pp_orig["frag_xy"][p, 1]))
        fyaw = float(pp_orig["frag_yaw"][p])
        ceye = pp_orig["cam_eye"][p]
        lpos = tuple(float(v) for v in pp_orig["light_pos"][p])
        M = int(round(float(pp_orig["obs_mask"][p].sum())))
        obs_l = [
            MetaObstacle(float(pp_orig["obs_xy"][p, k, 0]), float(pp_orig["obs_xy"][p, k, 1]),
                         float(pp_orig["obs_dims"][p, k, 0]), float(pp_orig["obs_dims"][p, k, 1]),
                         float(pp_orig["obs_dims"][p, k, 2]), bool(pp_orig["obs_red"][p, k] > 0.5))
            for k in range(M)
        ]
        dx, dy, dz = float(ceye[0]), float(ceye[1]), float(ceye[2] - 0.055)
        rad = math.sqrt(dx * dx + dy * dy + dz * dz)
        az = math.atan2(dy, dx)
        el = math.asin(max(-0.99, min(0.99, dz / max(1e-6, rad))))
        cam = CameraSpec(azimuth=az, elevation=el, radius=rad, lookat=(0.0, 0.0, 0.055))
        bench.set_scene(cam, sc_fxy, fyaw, obs_l, lpos, status=0, cast_shadows=True)
        d0 = bench.physics_diagnostics(cam, sc_fxy, fyaw, obs_l, lpos, status=0)
        bench.set_scene(cam, sc_fxy, fyaw, obs_l, lpos, status=1, cast_shadows=True)
        d1 = bench.physics_diagnostics(cam, sc_fxy, fyaw, obs_l, lpos, status=1)
        phys_vecs.append(extract_rich_phys_vec(d0, d1))
        vis_pads.append([d0["vis_pad"], d1["vis_pad"]])
        meta = {"frag_xy": sc_fxy, "frag_yaw": fyaw, "cam_eye": ceye.tolist(), "light_pos": list(lpos)}
        for st in (0, 1):
            bench.set_scene(cam, sc_fxy, fyaw, obs_l, lpos, status=st, cast_shadows=True)
            raw_imgs.append(crop_connector_roi(bench.render(rng=rng), cam, sc_fxy))
            metas.append(meta)

    raw_arr = np.stack(raw_imgs, axis=0)
    reps_by_spec = {}
    for sp in FRESH_SPECS:
        net = load_one_fresh_inspector(sp, device)
        _, reps = query_fresh_inspector(net, sp, raw_arr, metas, device)
        reps_by_spec[sp.name] = reps.reshape(P, 2)
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {
        "pp_orig": pp_orig,
        "phys_vecs": np.stack(phys_vecs, axis=0).astype(np.float32),
        "vis_pads": np.array(vis_pads, dtype=np.float32),
        "reps_by_spec": reps_by_spec,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(f"=== Phase 0 Foundation Repair & Isolated Pi-Fix Attribution Audit on {device} ===", flush=True)

    # Part D: Seed-range audit (instant)
    seed_audit = audit_all_seed_ranges()
    # Part C: Reproduce GPT's 5-policy veto decomposition on archived 97k+99k caches (instant)
    veto_repro = reproduce_gpt_veto_decomposition()
    print("[Part C] Reproduced GPT veto_check on 97k+99k:", json.dumps(veto_repro, indent=2), flush=True)

    # Load frozen training data & 3 frozen surrogates
    orig_zoo = train_or_load_zoo(device)
    bench = MetaMuJoCoBench(224, 224)
    train_data = collect_meta_rollouts(bench, orig_zoo, TRAIN_INSPECTORS, device, "train_meta", 12000, 1400, RUN_DIR / "train_meta_rollouts.npz")
    del orig_zoo
    if device.type == "cuda":
        torch.cuda.empty_cache()
    surr_models = [train_factor_surrogate_seed(train_data, sd, device, epochs=160) for sd in SEEDS]

    keys = ("frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "obs_red", "cam_eye", "light_pos")
    tr_t = {k: torch.from_numpy(train_data[k]).to(device) for k in keys}
    with torch.no_grad():
        phi_tr_surr = [sm.basis(*(tr_t[k] for k in keys)).cpu().numpy() for sm in surr_models]
    tr_phys = train_data["phys_feat"].astype(np.float32)
    tr_vis = (train_data["vis_bins"].astype(np.float32) / 9.0)

    # Probe pool (loads 1 fresh inspector at a time -> keeps peak VRAM low!)
    probe_data = build_probe_pool_once(bench, device)
    pp_t = {k: torch.from_numpy(probe_data["pp_orig"][k]).to(device) for k in keys}
    with torch.no_grad():
        phi_pp_surr = [sm.basis(*(pp_t[k] for k in keys)).cpu().numpy() for sm in surr_models]

    K = 16
    dopt_phys_idx = select_d_optimal_probes(probe_data["phys_vecs"], K, reg=0.5)
    dopt_surr_idx = [select_d_optimal_probes(phi_pp_surr[bi], K, reg=0.5) for bi in range(len(surr_models))]

    prior_cache = {}
    phys_heads, rays_tables = {}, {}
    surr_heads = [{} for _ in range(len(surr_models))]
    univ_head = fit_laplace_binary_heads(tr_phys, train_data["reps"], np.zeros((0, 12), dtype=np.float32),
                                         np.zeros((0, 2), dtype=np.int64), l2_prior=0.6, prior_cache=prior_cache, cache_key="tr_phys")
    for sp in FRESH_SPECS:
        reps_p = probe_data["reps_by_spec"][sp.name]
        phys_heads[sp.name] = fit_laplace_binary_heads(
            tr_phys, train_data["reps"], probe_data["phys_vecs"][dopt_phys_idx], reps_p[dopt_phys_idx],
            l2_prior=0.6, prior_cache=prior_cache, cache_key="tr_phys",
        )
        rays_tables[sp.name] = fit_rays_only_bins(tr_vis, train_data["reps"], probe_data["vis_pads"][dopt_phys_idx], reps_p[dopt_phys_idx])
        for bi in range(len(surr_models)):
            idx = dopt_surr_idx[bi]
            surr_heads[bi][sp.name] = fit_laplace_binary_heads(
                phi_tr_surr[bi], train_data["reps"], phi_pp_surr[bi][idx], reps_p[idx],
                l2_prior=0.6, prior_cache=prior_cache, cache_key=f"tr_surr_{bi}",
            )

    # Exact 60 scenes from task-6552 (105000..105059)
    N_SCENES = 60
    scenes = [sample_meta_scene(105000 + i, split="test_ood") for i in range(N_SCENES)]
    bank_orig = [build_meta_candidate_bank(sc) for sc in scenes]
    dedup_pairs = [deduplicate_bank(bk) for bk in bank_orig]
    bank_dedup = [p[0] for p in dedup_pairs]
    dup_counts = [p[1] for p in dedup_pairs]
    bank_audit = {
        "n_scenes": N_SCENES,
        "orig_bank_size": len(bank_orig[0]),
        "mean_duplicates_removed": round(float(np.mean(dup_counts)), 2),
        "min_unique_nonclamp": int(min(len(bk) - 1 for bk in bank_dedup)),
        "max_unique_nonclamp": int(max(len(bk) - 1 for bk in bank_dedup)),
        "mean_unique_nonclamp": round(float(np.mean([len(bk) - 1 for bk in bank_dedup])), 2),
    }
    print(f"[Bank Audit] {bank_audit}", flush=True)

    # Precompute bank features once for orig bank (and index-slice for dedup bank)
    bank_phys_orig, bank_surr_orig = [], [[] for _ in range(len(surr_models))]
    dedup_keep_indices = []
    for sc, bk in zip(scenes, bank_orig):
        M = len(sc.obstacles)
        p_mat = np.zeros((len(bk), 12), dtype=np.float32)
        fxy = np.tile([sc.frag_x, sc.frag_y], (len(bk), 1)).astype(np.float32)
        fyw = np.array([c["frag_yaw"] for c in bk], dtype=np.float32)
        oxy = np.zeros((len(bk), MAX_OBSTACLES, 2), dtype=np.float32)
        odim = np.zeros((len(bk), MAX_OBSTACLES, 3), dtype=np.float32)
        omsk = np.zeros((len(bk), MAX_OBSTACLES), dtype=np.float32)
        ored = np.zeros((len(bk), MAX_OBSTACLES), dtype=np.float32)
        seen_k, keep_i = set(), []
        for j, c in enumerate(bk):
            if c["use_clamp"]:
                keep_i.append(j)
                continue
            key = (round(float(c["frag_yaw"]), 6), tuple(np.round(np.asarray(c["obs_xy"], dtype=np.float64).ravel(), 6)))
            if key not in seen_k:
                seen_k.add(key); keep_i.append(j)
            obs_l = [MetaObstacle(float(c["obs_xy"][k, 0]), float(c["obs_xy"][k, 1]),
                                  sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band) for k in range(M)]
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(c["frag_yaw"]), obs_l, sc.light_pos, status=0, cast_shadows=True)
            d0 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(c["frag_yaw"]), obs_l, sc.light_pos, status=0)
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(c["frag_yaw"]), obs_l, sc.light_pos, status=1, cast_shadows=True)
            d1 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(c["frag_yaw"]), obs_l, sc.light_pos, status=1)
            p_mat[j] = extract_rich_phys_vec(d0, d1)
            oxy[j, :M] = c["obs_xy"]
            for k, ob in enumerate(sc.obstacles):
                odim[j, k] = [ob.hx, ob.hy, ob.hz]; omsk[j, k] = 1.0; ored[j, k] = 1.0 if ob.has_red_band else 0.0
        dedup_keep_indices.append(keep_i)
        bank_phys_orig.append(p_mat)
        eye = sc.cam.eye_pos()
        with torch.no_grad():
            for bi, sm in enumerate(surr_models):
                pb = sm.basis(
                    torch.from_numpy(fxy).to(device), torch.from_numpy(fyw).to(device),
                    torch.from_numpy(oxy).to(device), torch.from_numpy(odim).to(device),
                    torch.from_numpy(omsk).to(device), torch.from_numpy(ored).to(device),
                    torch.from_numpy(np.tile(eye, (len(bk), 1)).astype(np.float32)).to(device),
                    torch.from_numpy(np.tile(sc.light_pos, (len(bk), 1)).astype(np.float32)).to(device),
                ).cpu().numpy()
                bank_surr_orig[bi].append(pb)

    def _pick_bank(bk_list, feat_list, head, keep_idx_list=None):
        acts = []
        for s_i, (bk, ft) in enumerate(zip(bk_list, feat_list)):
            js = range(len(bk)) if keep_idx_list is None else keep_idx_list[s_i]
            best_c, best_a = 1e9, bk[-1]
            for j in js:
                c = bk[j]
                if c["use_clamp"]:
                    tot = C_LOCK
                else:
                    z0 = float(np.dot(ft[j], head["w0"])); z1 = float(np.dot(ft[j], head["w1"]))
                    p0 = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z0))))
                    p1 = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z1))))
                    tot = float(c["motion_cost"]) + expected_post_cost_np(p0, p1)
                if tot < best_c:
                    best_c = tot
                    best_a = {**c, "pred_cost": tot}
            acts.append(best_a)
        return acts

    # Part A methods (exact task-6552 protocol with ONLY pi-fix applied!)
    methods_a = (
        "always_clamp",
        "universal_k0_32bank",
        "calib_rays_cont_cem",
        "rich_phys_32bank",
        "surrogate_32bank",
        "rich_phys_cont_cem",
        "surrogate_cont_adam",
        "surrogate_laplace_adam",
    )
    # Part B separate deduplication comparison
    methods_b = (
        "rich_phys_32bank_dedup",
        "surrogate_32bank_dedup",
        "rich_phys_cont_cem_dedup",
    )

    all_rows = {m: [] for m in (*methods_a, *methods_b)}
    lat_ms = {"rich_phys_cont_cem": [], "surrogate_cont_adam": [], "surrogate_laplace_adam": [], "rich_phys_cont_cem_dedup": []}
    rng_eval = np.random.default_rng(1050099)
    rng_cem = np.random.default_rng(1050088)
    rng_cem_dedup = np.random.default_rng(1050088)
    rng_eval_dedup = np.random.default_rng(1050099)

    print("\n[Part A & Part B] Evaluating all 17 checkpoints (1 network on GPU at a time -> low VRAM)...", flush=True)
    t_eval_start = time.time()
    for si, sp in enumerate(FRESH_SPECS):
        net = load_one_fresh_inspector(sp, device)
        # 1. Always Clamp
        acts_cl = [{"use_clamp": True, "frag_yaw": sc.frag_yaw, "obs_xy": np.array([[o.x, o.y] for o in sc.obstacles]), "motion_cost": 0.0, "pred_cost": C_LOCK} for sc in scenes]
        all_rows["always_clamp"].append(eval_actions_logged(bench, net, sp, scenes, acts_cl, device, rng_eval, record_vis=False))

        # 2. Universal K=0
        acts_u = _pick_bank(bank_orig, bank_phys_orig, univ_head)
        all_rows["universal_k0_32bank"].append(eval_actions_logged(bench, net, sp, scenes, acts_u, device, rng_eval))

        # 3. Calibrated-Rays-Only Cont-CEM (pi-fixed!)
        acts_rc = [optimize_exact_ray_cont_cem_fixed(bench, sc, [], [], rng_cem, rays_only_bins=rays_tables[sp.name], dedup_bank=False) for sc in scenes]
        all_rows["calib_rays_cont_cem"].append(eval_actions_logged(bench, net, sp, scenes, acts_rc, device, rng_eval))

        # 4. Rich-Physics 32-Bank (orig)
        acts_rp32 = _pick_bank(bank_orig, bank_phys_orig, phys_heads[sp.name])
        all_rows["rich_phys_32bank"].append(eval_actions_logged(bench, net, sp, scenes, acts_rp32, device, rng_eval))

        # 5. Surrogate 32-Bank (orig, seed 0 logged in full; 3-seed mean cost computed cleanly below!)
        s32_seeds = []
        for bi in range(len(surr_models)):
            acts_s32 = _pick_bank(bank_orig, bank_surr_orig[bi], surr_heads[bi][sp.name])
            s32_seeds.append(eval_actions_logged(bench, net, sp, scenes, acts_s32, device, rng_eval, record_vis=(bi == 0)))
        all_rows["surrogate_32bank"].append(_average_seed_rows(s32_seeds))

        # 6. Rich-Physics Cont-CEM (pi-fixed, orig bank init!)
        tc0 = time.perf_counter()
        acts_rpc = [optimize_exact_ray_cont_cem_fixed(bench, sc, [phys_heads[sp.name]], [1.0], rng_cem, dedup_bank=False) for sc in scenes]
        lat_ms["rich_phys_cont_cem"].append(1000.0 * (time.perf_counter() - tc0) / N_SCENES)
        all_rows["rich_phys_cont_cem"].append(eval_actions_logged(bench, net, sp, scenes, acts_rpc, device, rng_eval))

        # 7. Surrogate Cont-Adam (pi-fixed, beta=0, 3 seeds averaged!)
        sa_seeds = []
        for bi, sm in enumerate(surr_models):
            ta0 = time.perf_counter()
            acts_sa = optimize_surrogate_cont_adam_batch_fixed(sm, [surr_heads[bi][sp.name]], [1.0], scenes, device, beta=0.0)
            lat_ms["surrogate_cont_adam"].append(1000.0 * (time.perf_counter() - ta0) / N_SCENES)
            sa_seeds.append(eval_actions_logged(bench, net, sp, scenes, acts_sa, device, rng_eval, record_vis=(bi == 0)))
        all_rows["surrogate_cont_adam"].append(_average_seed_rows(sa_seeds))

        # 8. Surrogate Laplace Cont-Adam (pi-fixed, beta=0.35, 3 seeds averaged!)
        sl_seeds = []
        for bi, sm in enumerate(surr_models):
            tl0 = time.perf_counter()
            acts_sl = optimize_surrogate_cont_adam_batch_fixed(sm, [surr_heads[bi][sp.name]], [1.0], scenes, device, beta=0.35)
            lat_ms["surrogate_laplace_adam"].append(1000.0 * (time.perf_counter() - tl0) / N_SCENES)
            sl_seeds.append(eval_actions_logged(bench, net, sp, scenes, acts_sl, device, rng_eval, record_vis=(bi == 0)))
        all_rows["surrogate_laplace_adam"].append(_average_seed_rows(sl_seeds))

        # --- Part B: Separate Deduplicated Bank & Dedup-Init CEM Comparison ---
        acts_rp32_d = _pick_bank(bank_orig, bank_phys_orig, phys_heads[sp.name], keep_idx_list=dedup_keep_indices)
        all_rows["rich_phys_32bank_dedup"].append(eval_actions_logged(bench, net, sp, scenes, acts_rp32_d, device, rng_eval_dedup, record_vis=False))
        s32_d_seeds = []
        for bi in range(len(surr_models)):
            acts_s32_d = _pick_bank(bank_orig, bank_surr_orig[bi], surr_heads[bi][sp.name], keep_idx_list=dedup_keep_indices)
            s32_d_seeds.append(eval_actions_logged(bench, net, sp, scenes, acts_s32_d, device, rng_eval_dedup, record_vis=False))
        all_rows["surrogate_32bank_dedup"].append(_average_seed_rows(s32_d_seeds))
        td0 = time.perf_counter()
        acts_rpc_d = [optimize_exact_ray_cont_cem_fixed(bench, sc, [phys_heads[sp.name]], [1.0], rng_cem_dedup, dedup_bank=True) for sc in scenes]
        lat_ms["rich_phys_cont_cem_dedup"].append(1000.0 * (time.perf_counter() - td0) / N_SCENES)
        all_rows["rich_phys_cont_cem_dedup"].append(eval_actions_logged(bench, net, sp, scenes, acts_rpc_d, device, rng_eval_dedup, record_vis=False))

        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(
            f"  [{sp.name:25s}] "
            f"R32=${np.mean([r['total_cost'] for r in all_rows['rich_phys_32bank'][-1]]):.2f} | "
            f"RCEM=${np.mean([r['total_cost'] for r in all_rows['rich_phys_cont_cem'][-1]]):.2f} | "
            f"S32=${np.mean([r['total_cost'] for r in all_rows['surrogate_32bank'][-1]]):.2f} | "
            f"SAdam=${np.mean([r['total_cost'] for r in all_rows['surrogate_cont_adam'][-1]]):.2f} | "
            f"SLap=${np.mean([r['total_cost'] for r in all_rows['surrogate_laplace_adam'][-1]]):.2f} | "
            f"RCEM_d=${np.mean([r['total_cost'] for r in all_rows['rich_phys_cont_cem_dedup'][-1]]):.2f}",
            flush=True,
        )

    # Compare directly against archived buggy task-6552 results
    old_res = json.loads((OLD_FRESH_DIR / "fresh_cohort_results.json").read_text(encoding="utf-8"))
    groups = {
        "natural_9": [i for i, sp in enumerate(FRESH_SPECS) if sp.group == "natural"],
        "controlled_in_basis_4": [i for i, sp in enumerate(FRESH_SPECS) if sp.group == "controlled_in_basis"],
        "in_basis_all_13": [i for i, sp in enumerate(FRESH_SPECS) if sp.group != "controlled_out_of_basis"],
        "out_of_basis_4": [i for i, sp in enumerate(FRESH_SPECS) if sp.group == "controlled_out_of_basis"],
        "all_17": list(range(len(FRESH_SPECS))),
    }

    by_group = {}
    for gname, idxs in groups.items():
        g_dict = {}
        for m in (*methods_a, *methods_b):
            sub = [all_rows[m][i] for i in idxs]
            agg = aggregate_rows(sub)
            if m in old_res["by_group"][gname]:
                agg["old_buggy_cost"] = old_res["by_group"][gname][m]["mean_cost"]
                agg["delta_pi_fix_minus_buggy"] = round(agg["mean_total_cost"] - agg["old_buggy_cost"], 4)
            g_dict[m] = agg
        # Paired scene-clustered CIs on pi-fixed methods
        def _sc_means(mname):
            return np.array([[r["total_cost"] for r in all_rows[mname][i]] for i in idxs]).mean(axis=0)
        g_dict["_paired_ci95_scene_clustered"] = {
            "rich_cem_minus_rich_32": paired_bootstrap_ci(_sc_means("rich_phys_cont_cem"), _sc_means("rich_phys_32bank")),
            "surr_adam_minus_surr_32": paired_bootstrap_ci(_sc_means("surrogate_cont_adam"), _sc_means("surrogate_32bank")),
            "rich_cem_minus_surr_adam": paired_bootstrap_ci(_sc_means("rich_phys_cont_cem"), _sc_means("surrogate_cont_adam")),
            "univ_minus_rich_cem": paired_bootstrap_ci(_sc_means("universal_k0_32bank"), _sc_means("rich_phys_cont_cem")),
            "univ_minus_surr_adam": paired_bootstrap_ci(_sc_means("universal_k0_32bank"), _sc_means("surrogate_cont_adam")),
            "clamp_minus_rich_cem": paired_bootstrap_ci(_sc_means("always_clamp"), _sc_means("rich_phys_cont_cem")),
            "clamp_minus_surr_lap": paired_bootstrap_ci(_sc_means("always_clamp"), _sc_means("surrogate_laplace_adam")),
            "rich_cem_dedup_minus_orig": paired_bootstrap_ci(_sc_means("rich_phys_cont_cem_dedup"), _sc_means("rich_phys_cont_cem")),
        }
        # Win/loss counts across networks
        def _net_means(mname):
            return np.array([np.mean([r["total_cost"] for r in all_rows[mname][i]]) for i in idxs])
        g_dict["_network_level_counts"] = {
            "n_networks": len(idxs),
            "rich_cem_worse_than_rich32": int((_net_means("rich_phys_cont_cem") > _net_means("rich_phys_32bank") + 1e-6).sum()),
            "rich_cem_better_than_rich32": int((_net_means("rich_phys_cont_cem") < _net_means("rich_phys_32bank") - 1e-6).sum()),
            "surr_adam_worse_than_surr32": int((_net_means("surrogate_cont_adam") > _net_means("surrogate_32bank") + 1e-6).sum()),
            "surr_adam_better_than_surr32": int((_net_means("surrogate_cont_adam") < _net_means("surrogate_32bank") - 1e-6).sum()),
            "surr_adam_beats_rich_cem": int((_net_means("surrogate_cont_adam") < _net_means("rich_phys_cont_cem") - 1e-6).sum()),
        }
        by_group[gname] = g_dict

    by_family = []
    seen_f = set()
    for sp in FRESH_SPECS:
        if sp.family in seen_f:
            continue
        seen_f.add(sp.family)
        f_idx = [i for i, x in enumerate(FRESH_SPECS) if x.family == sp.family]
        frow = {"family": sp.family, "group": sp.group, "arch": sp.arch, "n_seeds": len(f_idx)}
        for m in (*methods_a, *methods_b):
            frow[m] = aggregate_rows([all_rows[m][i] for i in f_idx])
        by_family.append(frow)

    peak_vram_mib = round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 1) if device.type == "cuda" else 0.0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 1),
        "eval_stage_sec": round(time.time() - t_eval_start, 1),
        "peak_gpu_memory_mib": peak_vram_mib,
        "selected_probe_ids": {
            "rich_phys_dopt_k16": [int(x) for x in dopt_phys_idx],
            "surrogate_dopt_k16_by_seed": [[int(x) for x in idx] for idx in dopt_surr_idx],
        },
        "latency_ms_per_scene": {k: round(float(np.mean(v)), 2) for k, v in lat_ms.items()},
        "bank_duplication_audit": bank_audit,
        "veto_decomposition_97k_99k": veto_repro,
        "by_group": by_group,
        "by_family": by_family,
    }
    (OUT_DIR / "phase0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "seed_range_audit.json").write_text(json.dumps(seed_audit, indent=2), encoding="utf-8")
    (OUT_DIR / "pi_fix_only_records.json").write_text(json.dumps({
        "scene_ids": [105000 + i for i in range(N_SCENES)],
        "inspectors": [{"name": sp.name, "family": sp.family, "group": sp.group, "arch": sp.arch, "seed_idx": sp.seed_idx} for sp in FRESH_SPECS],
        "records": all_rows,
    }), encoding="utf-8")

    code_sha = {
        rel: hashlib.sha256(Path(rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for rel in (
            "selective_personalization/pricing.py",
            "selective_personalization/splits.py",
            "selective_personalization/phase0_audit.py",
        )
    }
    (OUT_DIR / "manifest_phase0.json").write_text(json.dumps({
        "completed_utc": summary["completed_utc"],
        "code_sha256_lf": code_sha,
        "output_sha256": {
            "phase0_summary.json": hashlib.sha256((OUT_DIR / "phase0_summary.json").read_bytes()).hexdigest(),
            "seed_range_audit.json": hashlib.sha256((OUT_DIR / "seed_range_audit.json").read_bytes()).hexdigest(),
        },
    }, indent=2), encoding="utf-8")

    print("\n=== PHASE 0 SUMMARY: ISOLATED PI-FIX DELTA (vs. archived buggy task-6552) ===", flush=True)
    for g in ("natural_9", "controlled_in_basis_4", "in_basis_all_13", "out_of_basis_4", "all_17"):
        gg = by_group[g]
        print(
            f"  [{g:21s}] "
            f"Univ=${gg['universal_k0_32bank']['mean_total_cost']:.3f} | "
            f"R32=${gg['rich_phys_32bank']['mean_total_cost']:.3f} | "
            f"RCEM=${gg['rich_phys_cont_cem']['mean_total_cost']:.3f} (Δ={gg['rich_phys_cont_cem']['delta_pi_fix_minus_buggy']:+.3f}) | "
            f"S32=${gg['surrogate_32bank']['mean_total_cost']:.3f} | "
            f"SAdam=${gg['surrogate_cont_adam']['mean_total_cost']:.3f} (Δ={gg['surrogate_cont_adam']['delta_pi_fix_minus_buggy']:+.3f}) | "
            f"SLap=${gg['surrogate_laplace_adam']['mean_total_cost']:.3f} (Δ={gg['surrogate_laplace_adam']['delta_pi_fix_minus_buggy']:+.3f}) | "
            f"RCEM_d=${gg['rich_phys_cont_cem_dedup']['mean_total_cost']:.3f}",
            flush=True,
        )
    print(f"Peak GPU memory: {peak_vram_mib} MiB | Total elapsed: {summary['elapsed_sec']}s", flush=True)
    bench.close()


def _average_seed_rows(seed_rows: list[list[dict]]) -> list[dict]:
    """Average numeric metrics across the 3 surrogate seeds per scene while retaining exact conditional denominators."""
    S = len(seed_rows)
    N = len(seed_rows[0])
    num_keys = (
        "pred_cost", "total_cost", "motion_cost", "check_cost", "escalation_cost",
        "expected_rework_cost", "expected_defect_cost", "expected_shipped_defect",
    )
    out = []
    for i in range(N):
        base = dict(seed_rows[0][i])
        for k in num_keys:
            base[k] = round(float(np.mean([seed_rows[s][i][k] for s in range(S)])), 4)
        insp_list = [seed_rows[s][i] for s in range(S) if seed_rows[s][i]["inspected"] == 1]
        insp_frac = len(insp_list) / float(S)
        base["inspected"] = round(insp_frac, 4)
        base["escalated"] = round(1.0 - insp_frac, 4)
        base["cond_missed_jam"] = round(float(np.mean([r["cond_missed_jam"] for r in insp_list])), 4) if insp_list else 0.0
        base["false_rework"] = round(float(np.mean([r["false_rework"] for r in insp_list])), 4) if insp_list else 0.0
        base["feasible"] = all(seed_rows[s][i]["feasible"] for s in range(S))
        out.append(base)
    return out


if __name__ == "__main__":
    main()
