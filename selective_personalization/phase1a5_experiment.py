"""Phase 1A.5: Bounded Diagnostic Before Phase 1B.

Preserves ALL existing evidence (`docs/evidence/selective-personalization-p0/` and `selective-personalization-p1a/`)
completely untouched. Saves all new outputs to `docs/evidence/selective-personalization-p1a5/`.

Implements the 4 bounded Phase 1A.5 modules:
  1. Repaired Convergence Supplement:
       - Explicit 5 unique families (`seed_idx == 1` per family, adding `ctrl_ldr_convnext_s1` omitted in Phase 1A).
       - Strictly disjoint R=64 vs R=64 halves (`rep 0..63` <-> `rep 64..127`) + independent R=16 vs R=64.
  2. Expanded Economically Viable 36-Action Library & Competitive Multi-View:
       - 36 distinct, strictly feasible (`margin = 0.026 m`), 0% pre-error cost-dominated actions per scene
         across 4 groups: (0..8) yaw-only & micro-nudge, (9..17) compact partial clearing,
         (18..26) geometry-informed continuous proposals, (27..35) train-only model-generated candidates.
       - Economically competitive Two-View baselines (Yaw-Only ~$0.81 and Compact-Clear ~$1.15 pre-error).
       - Independent stateless noise streams `R_sel = 8` ("p1a5_sel") and `R_eval = 8` ("p1a5_eval").
       - Full ladder distinguishing Scene-Specific Privileged B2/B3, Global Fixed-Template B2/B3,
         and Deployable Train-Only Menu B2/B3.
  3. Explicit Personalization Decomposition & Prospective Trust-Gating / Hybrid Baselines:
       - Disjoint 64-scene deployment-action calibration pool (`620000..620063`) + broad D-optimal pool (`610000..610063`).
       - Prospective 1-Bit Inspector Trust Gate, Scene-Conditioned Veto over Universal-CEM, Deployable Hybrid,
         Shared Train-Only Portfolio B2/B3 + Learned Routing, Full 36-Action Personalization (Point & Laplace).
       - Exact 4-way decomposition (both escalate, univ-only inspect, pers-only inspect, both inspect) with 95% CIs.
  4. Representation & Probe-Distribution Bottleneck Diagnostic (M1..M5):
       - Strictly train-only representations learned exclusively on `train_meta_rollouts.npz` (7 train inspectors):
           M1: Linear Logistic (12-dim physics)
           M2: Nonlinear MLP Trunk (12 -> 48 -> 16 physics)
           M3: Prototype / Hierarchical Observer Adaptation (7 train-inspector prototypes + low-DOF bias)
           M4: Privileged Frozen Visual Embeddings of Actual Future Renders (`ResNet-18` & `ShuffleNetV2`,
               zero architectural overlap with EffNet/ConvNeXt/ResNet-34 dev inspectors!), standalone & +Physics
           M5: Compact Prospective Action-Conditioned Latent World Model predicting M4's visual bottleneck
               WITHOUT test-time rendering!
       - Evaluated across K in {0, 4, 8, 16, 32} x 5 independent probe draws x 2 probe distributions
         (D-Optimal broad vs. Deployment-Action), with regret against INDEPENDENTLY SELECTED privileged P.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from mujoco_afterimage.afterimage_ttt import select_d_optimal_probes
from mujoco_afterimage.env_meta_mj import (
    MAX_OBSTACLES,
    CameraSpec,
    MetaMuJoCoBench,
    MetaObstacle,
    MetaScene,
    crop_connector_roi,
    project_feasible_meta,
    sample_meta_scene,
)
from mujoco_afterimage.fresh_cohort_eval import FRESH_SPECS, FreshSpec
from mujoco_afterimage.inspector_zoo import TAU_READABLE, train_or_load_zoo
from mujoco_afterimage.laplace_and_lifelong import fit_laplace_binary_heads
from mujoco_afterimage.meta_afterimage import (
    RUN_DIR,
    TRAIN_INSPECTORS,
    collect_meta_rollouts,
    extract_rich_phys_vec,
    paired_bootstrap_ci,
)
from selective_personalization.phase1a_experiment import (
    DEV_SPECS,
    build_nested_feasible_library,
    infer_crops_reps,
    load_one_inspector,
    optimize_cem_matched,
)
from selective_personalization.pricing import (
    C_CHECK,
    C_DEFECT,
    C_LOCK,
    C_PROBE,
    C_REWORK,
    CLEARANCE_MARGIN,
    PI_JAM,
    add_stateless_sensor_noise,
    motion_cost_np,
    verify_action_feasibility,
    wrap_angle_np,
)
from selective_personalization.splits import audit_all_seed_ranges

P1A_DIR = Path("docs/evidence/selective-personalization-p1a")
OUT_DIR = Path("docs/evidence/selective-personalization-p1a5")

FAMILY_ORDER = (
    "nat_efficientnet_b0",
    "nat_convnext_tiny",
    "nat_resnet34",
    "ctrl_profile_effnet",
    "ctrl_ldr_convnext",
)


def _noisy_crops_160(clean_batch_104: np.ndarray, scene_ids_b: list[int], statuses_b: list[int], stream: str, rep_idx: int) -> np.ndarray:
    out = np.empty((len(clean_batch_104), 160, 160, 3), dtype=np.uint8)
    for idx_c in range(len(clean_batch_104)):
        noisy = add_stateless_sensor_noise(clean_batch_104[idx_c], stream, scene_ids_b[idx_c], statuses_b[idx_c], rep_idx)
        out[idx_c] = np.asarray(Image.fromarray(noisy).resize((160, 160), Image.BILINEAR), dtype=np.uint8)
    return out


def _reps_to_cost_mat(reps_arr: np.ndarray, mot: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_fr = (reps_arr[..., 0, :] != 0).mean(axis=-1)
    p_mj = (reps_arr[..., 1, :] == 0).mean(axis=-1)
    c_act = mot[None, :, :] + C_CHECK + (1.0 - PI_JAM) * p_fr * C_REWORK + PI_JAM * p_mj * C_DEFECT
    c_full = np.concatenate([c_act, np.full((*c_act.shape[:2], 1), C_LOCK)], axis=-1)
    mj_full = np.concatenate([p_mj, np.zeros((*p_mj.shape[:2], 1))], axis=-1)
    fr_full = np.concatenate([p_fr, np.zeros((*p_fr.shape[:2], 1))], axis=-1)
    return c_full, mj_full, fr_full


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float((rx @ ry) / den) if den > 1e-9 else 0.0


def _ladder_full(sel_c: np.ndarray, ev_c: np.ndarray, ev_mj: np.ndarray, train_menu_b2: np.ndarray | None = None, train_menu_b3: np.ndarray | None = None) -> dict:
    """Compute U, V, G, Scene-Specific B2/B3, Global Fixed-Template B2, Deployable Train-Only B2/B3, and P."""
    n_i, n_s, B1 = sel_c.shape
    B = B1 - 1
    ii = np.arange(n_i)[:, None]
    jj = np.arange(n_s)[None, :]

    u = sel_c.mean(0).argmin(1)
    v = np.where(sel_c[ii, jj, u] < C_LOCK, u, B)
    capped = np.minimum(sel_c[:, :, :B], C_LOCK)
    shared = capped.mean(0).argmin(1)
    g = np.where(sel_c[ii, jj, shared] < C_LOCK, shared, B)

    # Exact scene-specific B2
    left, right = np.array(list(itertools.combinations(range(B), 2))).T
    pair = np.minimum(capped[:, :, left], capped[:, :, right]).mean(0).argmin(1)
    a2, b2 = left[pair], right[pair]
    best2 = np.where(sel_c[ii, jj, a2] <= sel_c[ii, jj, b2], a2, b2)
    m2 = np.where(sel_c[ii, jj, best2] < C_LOCK, best2, B)

    # Exact scene-specific B3 (fast even for B=36: 7,140 triples processed in chunks)
    triples = np.array(list(itertools.combinations(range(B), 3)))
    best_t_idx = np.zeros((n_s, 3), dtype=np.int64)
    for j in range(n_s):
        cj = capped[:, j, :]  # (n_i, B)
        c_t = np.minimum(np.minimum(cj[:, triples[:, 0]], cj[:, triples[:, 1]]), cj[:, triples[:, 2]]).mean(0)
        best_t_idx[j] = triples[int(c_t.argmin())]
    sel3 = np.stack([sel_c[ii, jj, best_t_idx[:, 0]], sel_c[ii, jj, best_t_idx[:, 1]], sel_c[ii, jj, best_t_idx[:, 2]]], axis=-1)
    best3 = best_t_idx[jj, sel3.argmin(-1)]
    m3 = np.where(sel_c[ii, jj, best3] < C_LOCK, best3, B)

    # Global fixed-template pair (one global pair of action indices across ALL scenes, privileged routing+veto)
    opts2 = np.array(list(itertools.combinations(range(B), 2)))
    gpair_costs = np.minimum(capped[:, :, opts2[:, 0]], capped[:, :, opts2[:, 1]]).mean((0, 1))
    f2_pair = opts2[int(gpair_costs.argmin())]
    f2_ids = np.array([f2_pair[0], f2_pair[1], B])
    f2_k = f2_ids[sel_c[:, :, f2_ids].argmin(2)]

    p = sel_c.argmin(2)

    items = [
        ("U_universal", u),
        ("V_frozen_U_veto", v),
        ("G_reselect_shared_veto", g),
        ("FixedTemplate_B2_veto", f2_k),
        ("B2_scene_specific_veto", m2),
        ("B3_scene_specific_veto", m3),
        ("P_full_personalized", p),
    ]
    if train_menu_b2 is not None:
        # Privileged routing restricted to the DEPLOYABLE train-only 2-layout scene menu!
        tm2_s = np.stack([sel_c[ii, jj, train_menu_b2[:, 0]], sel_c[ii, jj, train_menu_b2[:, 1]]], axis=-1)
        tm2_b = train_menu_b2[jj, tm2_s.argmin(-1)]
        tm2_k = np.where(sel_c[ii, jj, tm2_b] < C_LOCK, tm2_b, B)
        items.append(("TrainMenu_B2_priv_route", tm2_k))
    if train_menu_b3 is not None:
        tm3_s = np.stack([sel_c[ii, jj, train_menu_b3[:, 0]], sel_c[ii, jj, train_menu_b3[:, 1]], sel_c[ii, jj, train_menu_b3[:, 2]]], axis=-1)
        tm3_b = train_menu_b3[jj, tm3_s.argmin(-1)]
        tm3_k = np.where(sel_c[ii, jj, tm3_b] < C_LOCK, tm3_b, B)
        items.append(("TrainMenu_B3_priv_route", tm3_k))

    out = {"fixed_template_pair_indices": [int(f2_pair[0]), int(f2_pair[1])]}
    for name, k_raw in items:
        k = np.broadcast_to(k_raw, (n_i, n_s))
        sel_val = float(sel_c[ii, jj, k].mean())
        ev_val = float(ev_c[ii, jj, k].mean())
        insp = (k != B)
        ship_def = float(PI_JAM * np.where(insp, ev_mj[ii, jj, k], 0.0).mean())
        cond_mj = float(ev_mj[ii, jj, k][insp].mean()) if insp.any() else 0.0
        out[name] = {
            "select_cost": round(sel_val, 4),
            "eval_cost": round(ev_val, 4),
            "selection_optimism": round(ev_val - sel_val, 4),
            "expected_shipped_defect_pct": round(100.0 * ship_def, 3),
            "cond_missed_jam_pct": round(100.0 * cond_mj, 3),
            "inspection_coverage_pct": round(100.0 * float(insp.mean()), 2),
        }
    out["_ci95_eval"] = {
        "U_minus_V": paired_bootstrap_ci(ev_c[ii, jj, np.broadcast_to(u, (n_i, n_s))].mean(0), ev_c[ii, jj, v].mean(0)),
        "V_minus_G": paired_bootstrap_ci(ev_c[ii, jj, v].mean(0), ev_c[ii, jj, g].mean(0)),
        "G_minus_B2": paired_bootstrap_ci(ev_c[ii, jj, g].mean(0), ev_c[ii, jj, m2].mean(0)),
        "G_minus_P": paired_bootstrap_ci(ev_c[ii, jj, g].mean(0), ev_c[ii, jj, p].mean(0)),
        "B2_minus_P": paired_bootstrap_ci(ev_c[ii, jj, m2].mean(0), ev_c[ii, jj, p].mean(0)),
        "FixedB2_minus_SceneB2": paired_bootstrap_ci(ev_c[ii, jj, f2_k].mean(0), ev_c[ii, jj, m2].mean(0)),
    }
    return out


# ── MODULE 1: Repaired 5-Family Disjoint Convergence Supplement ─────────────────────────────────
def run_module1_repaired_convergence(bench: MetaMuJoCoBench, scenes: list[MetaScene], device: torch.device) -> tuple[dict, np.ndarray]:
    print("\n[Module 1] Repaired 5-Family Disjoint R=64 vs R=64 Convergence Supplement...", flush=True)
    conv_specs = [
        next(i for i, sp in enumerate(DEV_SPECS) if sp.family == fam and sp.seed_idx == 1)
        for fam in FAMILY_ORDER
    ]
    assert len({DEV_SPECS[i].family for i in conv_specs}) == 5, "Must have 5 unique families!"
    assert conv_specs == [0, 3, 6, 9, 10], f"Unexpected conv_specs: {conv_specs}"

    p1a_cache = np.load(P1A_DIR / "phase1a_privileged_cache.npz")
    old_conv = p1a_cache["rep_conv_128"]  # (5, 15, 24, 2, 128) where idx 0..3 are EffNet, ConvNeXt, ResNet34, ProfileEffNet
    old_eval = p1a_cache["rep_eval_all"]  # (13, 60, 24, 2, 16)
    old_mot = p1a_cache["lib_motion"][:15, :24]

    N_CONV_SC = 15
    N_STRUCT = 24
    R_CONV = 128
    rep_conv_fixed = np.zeros((5, N_CONV_SC, N_STRUCT, 2, R_CONV), dtype=np.int8)
    rep_conv_fixed[:4] = old_conv[:4]

    # Render clean 104x104 crops for first 15 scenes x 24 Phase-1A structured actions and query ctrl_ldr_convnext_s1 (idx 10)
    sp_ldr = DEV_SPECS[10]
    assert sp_ldr.name == "ctrl_ldr_convnext_s1"
    libs15 = [build_nested_feasible_library(scenes[j], n_struct=24, n_rand=0) for j in range(N_CONV_SC)]
    clean_c = np.zeros((N_CONV_SC, N_STRUCT, 2, 104, 104, 3), dtype=np.uint8)
    for j in range(N_CONV_SC):
        sc = scenes[j]
        M = len(sc.obstacles)
        for a_i, act in enumerate(libs15[j]):
            obs_l = [MetaObstacle(float(act["obs_xy"][k, 0]), float(act["obs_xy"][k, 1]), sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band) for k in range(M)]
            for st in (0, 1):
                bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(act["frag_yaw"]), obs_l, sc.light_pos, status=st, cast_shadows=True)
                clean_c[j, a_i, st] = crop_connector_roi(bench.render(rng=None), sc.cam, (sc.frag_x, sc.frag_y), crop_px=104, out_px=104)

    flat_c = clean_c.reshape(-1, 104, 104, 3)
    sids_c = [scenes[j].scene_id for j in range(N_CONV_SC) for _ in range(N_STRUCT) for _ in range(2)]
    sts_c = [st for _ in range(N_CONV_SC) for _ in range(N_STRUCT) for st in (0, 1)]
    net_ldr = load_one_inspector(sp_ldr, device)
    t0 = time.time()
    for rep in range(R_CONV):
        c160 = _noisy_crops_160(flat_c, sids_c, sts_c, "confirm", rep)
        _, rc = infer_crops_reps(net_ldr, sp_ldr, c160, device, batch_size=128)
        rep_conv_fixed[4, :, :, :, rep] = rc.reshape(N_CONV_SC, N_STRUCT, 2)
        if (rep + 1) % 32 == 0:
            print(f"  [conv ctrl_ldr_convnext_s1] rep {rep+1}/{R_CONV} done ({time.time()-t0:.1f}s)", flush=True)
    del net_ldr
    if device.type == "cuda":
        torch.cuda.empty_cache()

    c_A, mj_A, _ = _reps_to_cost_mat(rep_conv_fixed[:, :, :, :, :64], old_mot)
    c_B, mj_B, _ = _reps_to_cost_mat(rep_conv_fixed[:, :, :, :, 64:], old_mot)
    c_16, _, _ = _reps_to_cost_mat(old_eval[conv_specs, :N_CONV_SC, :N_STRUCT], old_mot)

    mod1 = {
        "inspectors": [DEV_SPECS[i].name for i in conv_specs],
        "families": [DEV_SPECS[i].family for i in conv_specs],
        "n_unique_families": len({DEV_SPECS[i].family for i in conv_specs}),
        "n_scenes": N_CONV_SC,
        "n_actions": N_STRUCT,
        "disjoint_64A_vs_64B_per_action_mae_usd": round(float(np.abs(c_A[:, :, :N_STRUCT] - c_B[:, :, :N_STRUCT]).mean()), 4),
        "disjoint_64A_vs_64B_p95_abs_err_usd": round(float(np.percentile(np.abs(c_A[:, :, :N_STRUCT] - c_B[:, :, :N_STRUCT]), 95)), 4),
        "disjoint_64A_vs_64B_mean_diff_usd": round(float(c_A[:, :, :N_STRUCT].mean() - c_B[:, :, :N_STRUCT].mean()), 4),
        "disjoint_R16eval_vs_R64B_per_action_mae_usd": round(float(np.abs(c_16[:, :, :N_STRUCT] - c_B[:, :, :N_STRUCT]).mean()), 4),
        "disjoint_R16eval_vs_R64B_mean_diff_usd": round(float(c_16[:, :, :N_STRUCT].mean() - c_B[:, :, :N_STRUCT].mean()), 4),
        "ladder_64A_sel_to_64B_eval": _ladder_full(c_A, c_B, mj_B),
        "ladder_64B_sel_to_64A_eval": _ladder_full(c_B, c_A, mj_A),
        "ladder_R16eval_sel_to_64B_eval": _ladder_full(c_16, c_B, mj_B),
    }
    print(f"  [Module 1 Done] 5 unique families verified | Disjoint 64 vs 64 MAE=${mod1['disjoint_64A_vs_64B_per_action_mae_usd']:.4f} | R16 vs 64B MAE=${mod1['disjoint_R16eval_vs_R64B_per_action_mae_usd']:.4f}", flush=True)
    return mod1, rep_conv_fixed


# ── MODULE 2: Economically Viable 36-Action Library Builder ─────────────────────────────────────
def build_viable_36_library(
    bench: MetaMuJoCoBench,
    sc: MetaScene,
    univ_head: dict,
    train_indiv_heads: list[dict],
    rng_cem: np.random.Generator,
) -> tuple[list[dict], dict]:
    """Build EXACTLY 36 distinct, strictly feasible (margin=0.026 m), 0% pre-error cost-dominated actions
    (motion_cost + C_CHECK < C_LOCK = $2.60!) across 4 groups:
      0..8  (9): Ultra-cheap yaw-only & micro-nudge (idx 0=nominal, idx 1=yaw_0, idx 6=yaw_pos85)
      9..17 (9): Compact targeted partial clearing (idx 9=fg_11cm_0deg, idx 10=fg_11cm_pos85 -> exact yaw-only 2-view pair!)
      18..26(9): Geometry-informed compact continuous proposals
      27..35(9): Train-only model-generated candidates (idx 27=Universal-CEM non-clamp pose, 28..34=7 train-inspector CEM poses, 35=Laplace-Univ pose)
    Also returns the exact `univ_cem_policy` dict (which CAN clamp if C_LOCK <= pred_cost!).
    """
    eye = sc.cam.eye_pos()
    cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
    M = len(sc.obstacles)
    init_xy = np.array([[o.x, o.y] for o in sc.obstacles], dtype=np.float64)
    dims = np.array([[o.hx, o.hy, o.hz] for o in sc.obstacles], dtype=np.float64)

    d_cam = np.array([eye[0] - sc.frag_x, eye[1] - sc.frag_y], dtype=np.float64); d_cam /= max(1e-6, float(np.linalg.norm(d_cam)))
    p_cam = np.array([-d_cam[1], d_cam[0]], dtype=np.float64)
    d_lit = np.array([sc.light_pos[0] - sc.frag_x, sc.light_pos[1] - sc.frag_y], dtype=np.float64); d_lit /= max(1e-6, float(np.linalg.norm(d_lit)))
    p_lit = np.array([-d_lit[1], d_lit[0]], dtype=np.float64)

    rng = np.random.default_rng(int(hashlib.sha256(f"viable36|{sc.scene_id}".encode()).hexdigest()[:8], 16))
    seen: set[tuple] = set()
    actions: list[dict] = []
    MAX_MC = C_LOCK - C_CHECK - 0.05  # strictly < $2.35 motion so motion + C_CHECK < $2.55 < $2.60!

    def _try_add(yaw: float, xy: np.ndarray, tag: str, max_mc: float = MAX_MC) -> bool:
        yw = float(wrap_angle_np(yaw))
        xy_p = project_feasible_meta((sc.frag_x, sc.frag_y), xy, dims, margin=CLEARANCE_MARGIN)
        if not verify_action_feasibility((sc.frag_x, sc.frag_y), xy_p, dims, margin=CLEARANCE_MARGIN, tol=1e-4)["feasible"]:
            return False
        mc = motion_cost_np(sc.frag_yaw, yw, init_xy, xy_p)
        if mc > max_mc:
            return False
        key = (round(yw, 3), tuple(np.round(xy_p.ravel(), 3)))
        if key in seen:
            return False
        seen.add(key)
        actions.append({"use_clamp": False, "frag_yaw": yw, "obs_xy": xy_p, "motion_cost": mc, "tag": tag})
        return True

    def _nudge(fg: float = 0.0, sh: float = 0.0, bg: float = 0.0, sgn: float = 1.0) -> np.ndarray:
        xy = init_xy.copy()
        if fg != 0.0 and M >= 1:
            xy[0] = init_xy[0] + sgn * fg * p_cam
        if sh != 0.0 and M >= 2:
            xy[1] = init_xy[1] + sgn * sh * p_lit
        if bg != 0.0 and M >= 3:
            xy[2] = init_xy[2] - sgn * bg * p_cam
        return xy

    # Group 0 (idx 0..8): Nominal + 6 yaw-only + 2 tiny 7cm fg nudges
    _try_add(sc.frag_yaw, init_xy, "nominal")
    for deg, tg in ((0.0, "yaw_0"), (30.0, "yaw_pos30"), (-30.0, "yaw_neg30"), (60.0, "yaw_pos60"), (-60.0, "yaw_neg60"), (85.0, "yaw_pos85")):
        if not _try_add(cam_dir + math.radians(deg), init_xy, tg):
            _try_add(cam_dir + math.radians(deg + 3.0), init_xy, tg)
    for sgn, tg in ((1.0, "micro_fg_pos"), (-1.0, "micro_fg_neg")):
        if not _try_add(cam_dir, _nudge(fg=0.075, sgn=sgn), tg):
            _try_add(cam_dir + math.radians(10.0 * sgn), _nudge(fg=0.06, sgn=-sgn), tg)
    while len(actions) < 9:
        _try_add(float(rng.uniform(-math.pi, math.pi)), init_xy, f"yaw_pad_{len(actions)}")

    # Group 1 (idx 9..17): Compact partial clearing — GUARANTEE idx 9 & idx 10 share exact same fg-cleared XY!
    fg_clear_xy = None
    for sgn in (1.0, -1.0):
        cand_xy = project_feasible_meta((sc.frag_x, sc.frag_y), _nudge(fg=0.115, sgn=sgn), dims, margin=CLEARANCE_MARGIN)
        if verify_action_feasibility((sc.frag_x, sc.frag_y), cand_xy, dims, margin=CLEARANCE_MARGIN, tol=1e-4)["feasible"]:
            if motion_cost_np(sc.frag_yaw, cam_dir, init_xy, cand_xy) <= 1.60:
                fg_clear_xy = cand_xy
                break
    if fg_clear_xy is None:
        fg_clear_xy = init_xy.copy()
    _try_add(cam_dir, fg_clear_xy, "compact_fg_0")
    _try_add(cam_dir + math.radians(85.0), fg_clear_xy, "compact_fg_pos85")
    compact_specs = [
        (cam_dir - math.radians(85.0), fg_clear_xy, "compact_fg_neg85"),
        (cam_dir, _nudge(sh=0.11, sgn=1.0), "compact_sh_0"),
        (cam_dir, _nudge(bg=0.11, sgn=1.0), "compact_bg_0"),
        (cam_dir, _nudge(fg=0.11, sh=0.11, sgn=1.0), "compact_fg_sh_0"),
        (cam_dir + math.radians(45.0), _nudge(fg=0.11, sh=0.10, sgn=-1.0), "compact_fg_sh_45"),
        (cam_dir, _nudge(fg=0.11, bg=0.11, sgn=1.0), "compact_fg_bg_0"),
        (cam_dir - math.radians(45.0), _nudge(fg=0.11, bg=0.10, sgn=-1.0), "compact_fg_bg_m45"),
        (cam_dir, _nudge(fg=0.13, sh=0.10, bg=0.10, sgn=1.0), "compact_all3_0"),
        (cam_dir + math.radians(85.0), _nudge(fg=0.13, sh=0.10, sgn=-1.0), "compact_fg_sh_pos85"),
    ]
    for yv, xyv, tg in compact_specs:
        if len(actions) >= 18:
            break
        _try_add(yv, xyv, tg)
    tries = 0
    while len(actions) < 18 and tries < 300:
        tries += 1
        _try_add(cam_dir + math.radians(float(rng.choice([0, 20, -20, 45, -45, 75, -75, 90, -90]))), init_xy + rng.uniform(-0.11, 0.11, size=(M, 2)), f"compact_pad_{tries}")

    # Group 2 (idx 18..26): Geometry-informed compact continuous proposals
    geo_specs = [
        (cam_dir + math.radians(15.0), _nudge(fg=0.14, sgn=1.0), "geo_15_fg"),
        (cam_dir - math.radians(15.0), _nudge(fg=0.14, sgn=-1.0), "geo_m15_fg"),
        (cam_dir + math.radians(40.0), _nudge(fg=0.10, sgn=1.0), "geo_40_fg"),
        (cam_dir - math.radians(40.0), _nudge(fg=0.10, sgn=-1.0), "geo_m40_fg"),
        (cam_dir + math.radians(72.0), _nudge(fg=0.12, sgn=1.0), "geo_72_fg"),
        (cam_dir - math.radians(72.0), _nudge(fg=0.12, sgn=-1.0), "geo_m72_fg"),
        (cam_dir + math.radians(100.0), _nudge(fg=0.09, sgn=1.0), "geo_100_fg"),
        (cam_dir, _nudge(fg=0.15, sh=0.13, sgn=-1.0), "geo_0_fgsh_wide"),
        (cam_dir, _nudge(fg=0.15, bg=0.13, sgn=-1.0), "geo_0_fgbg_wide"),
        (cam_dir + math.radians(22.0), _nudge(fg=0.09, sh=0.09, bg=0.09, sgn=1.0), "geo_22_all"),
    ]
    for yv, xyv, tg in geo_specs:
        if len(actions) >= 27:
            break
        _try_add(yv, xyv, tg)
    tries = 0
    while len(actions) < 27 and tries < 500:
        tries += 1
        _try_add(float(rng.uniform(-math.pi, math.pi)), init_xy + rng.normal(0.0, 0.065, size=(M, 2)), f"geo_pad_{tries}")

    # Group 3 (idx 27..35): Train-only model-generated continuous CEM candidates (ZERO test-inspector leakage!)
    seed_bank = list(actions[:18])
    # Exact Universal-CEM policy (allowed to clamp if predicted cost >= C_LOCK)
    univ_cem_policy = optimize_cem_matched(bench, None, sc, seed_bank, univ_head, rng_cem, beta=0.0, n_init_rand=36, n_iters=2, n_pop=40, n_elite=10)
    if not univ_cem_policy["use_clamp"]:
        _try_add(univ_cem_policy["frag_yaw"], univ_cem_policy["obs_xy"], "train_univ_cem", max_mc=C_LOCK - C_CHECK - 1e-4)

    # Individual training inspectors' continuous CEM proposals (strictly train zoo!)
    for ti, thd in enumerate(train_indiv_heads):
        if len(actions) >= 35:
            break
        a_tr = optimize_cem_matched(bench, None, sc, seed_bank, thd, rng_cem, beta=0.0, n_init_rand=24, n_iters=2, n_pop=32, n_elite=8)
        if not a_tr["use_clamp"]:
            _try_add(a_tr["frag_yaw"], a_tr["obs_xy"], f"train_insp{ti}_cem")

    # Laplace Universal-CEM candidate
    a_lap_u = optimize_cem_matched(bench, None, sc, seed_bank, univ_head, rng_cem, beta=0.35, n_init_rand=24, n_iters=2, n_pop=32, n_elite=8)
    if (len(actions) < 36) and (not a_lap_u["use_clamp"]):
        _try_add(a_lap_u["frag_yaw"], a_lap_u["obs_xy"], "train_univ_lap_cem")

    tries = 0
    while len(actions) < 36 and tries < 600:
        tries += 1
        base = seed_bank[int(rng.integers(0, len(seed_bank)))]
        _try_add(float(base["frag_yaw"]) + float(rng.normal(0.0, 0.25)), np.asarray(base["obs_xy"]) + rng.normal(0.0, 0.045, size=(M, 2)), f"train_pad_{tries}")

    assert len(actions) == 36, f"Scene {sc.scene_id}: expected 36 viable actions, got {len(actions)}"
    # Record index of Universal-CEM inside the 36-action library if it inspected (for exact lookup!)
    if univ_cem_policy["use_clamp"]:
        univ_cem_policy["lib_idx"] = 36
    else:
        match_i = next((k for k, a in enumerate(actions) if a["tag"] == "train_univ_cem"), None)
        if match_i is None:
            # Find exact duplicate pose if Universal-CEM matched an earlier Group 0..2 action
            ukey = (round(float(wrap_angle_np(univ_cem_policy["frag_yaw"])), 3), tuple(np.round(np.asarray(univ_cem_policy["obs_xy"]).ravel(), 3)))
            match_i = next((k for k, a in enumerate(actions) if (round(a["frag_yaw"], 3), tuple(np.round(a["obs_xy"].ravel(), 3))) == ukey), -1)
        univ_cem_policy["lib_idx"] = match_i
    return actions, univ_cem_policy


# ── MODULE 4: Train-Only Representation Models (M1..M5) ─────────────────────────────────────────
class NonlinearTrunk(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int = 48, out_dim: int = 16, n_train_insp: int = 7, dropout: float = 0.15):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.heads = nn.Linear(out_dim, n_train_insp * 2)  # 2 binary logits per train inspector!

    def feat(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.heads(self.trunk(x))


def train_multitask_trunk(X_tr: np.ndarray, reps_tr: np.ndarray, device: torch.device, hid_dim: int = 48, out_dim: int = 16, epochs: int = 260, seed: int = 1729, dropout: float = 0.20, wd: float = 1e-2) -> tuple[NonlinearTrunk, np.ndarray, np.ndarray]:
    """Train shared nonlinear representation STRICTLY on the 7 training inspectors' reports (train_meta_rollouts)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(1e-4, X_tr.std(axis=0, keepdims=True)).astype(np.float32)
    Xn = ((X_tr - mu) / sd).astype(np.float32)

    # Targets: (N, 7*2) -> y0 = (rep_seated == 0), y1 = (rep_jammed == 0)
    y0 = (reps_tr[:, :, 0] == 0).astype(np.float32).T  # (N, 7)
    y1 = (reps_tr[:, :, 1] == 0).astype(np.float32).T  # (N, 7)
    Y = np.concatenate([y0, y1], axis=1)  # (N, 14)

    net = NonlinearTrunk(X_tr.shape[1], hid_dim=hid_dim, out_dim=out_dim, n_train_insp=reps_tr.shape[0], dropout=dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=wd)
    xt = torch.from_numpy(Xn).to(device)
    yt = torch.from_numpy(Y).to(device)
    net.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(net(xt), yt)
        loss.backward()
        opt.step()
    net.eval()
    return net, mu, sd


@torch.no_grad()
def transform_trunk(net: NonlinearTrunk, X: np.ndarray, mu: np.ndarray, sd: np.ndarray, device: torch.device) -> np.ndarray:
    Xn = ((X.reshape(-1, X.shape[-1]) - mu) / sd).astype(np.float32)
    z = net.feat(torch.from_numpy(Xn).to(device)).cpu().numpy()
    # Append bias column 1.0 for clean logistic adaptation!
    z = np.concatenate([z, np.ones((len(z), 1), dtype=np.float32)], axis=1)
    return z.reshape(*X.shape[:-1], z.shape[-1])


@torch.no_grad()
def extract_frozen_visual_backbone_feats(crops_u8: np.ndarray, arch: str, device: torch.device, batch_size: int = 128) -> np.ndarray:
    """Extract frozen ImageNet pooled visual embeddings using a NON-OVERLAPPING backbone (`resnet18` or `shufflenet_v2_x1_0`)."""
    if arch == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        net.fc = nn.Identity()
    elif arch == "shufflenet_v2_x1_0":
        net = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT)
        net.fc = nn.Identity()
    else:
        raise ValueError(f"Unsupported non-overlapping visual backbone: {arch}")
    net = net.to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    feats = []
    for i in range(0, len(crops_u8), batch_size):
        xu = torch.from_numpy(crops_u8[i : i + batch_size]).to(device, non_blocking=True)
        xb = xu.permute(0, 3, 1, 2).float().div_(255.0).sub_(mean).div_(std)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            f = net(xb).float()
        feats.append(f.cpu().numpy())
    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(feats, axis=0)


def fit_prototype_hierarchical(
    proto_logits_probe: np.ndarray,   # (7, K, 2) training-prototype predicted logits on the K probes
    probe_reps: np.ndarray,           # (K, 2) unfamiliar inspector's observed reports on the K probes
    proto_logits_eval: np.ndarray,    # (7, N_eval, 2)
    l2_bias: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """M3: Exact Bayesian posterior mixture over the 7 training-inspector prototypes + low-DOF (2-scalar) per-inspector bias."""
    K = len(probe_reps)
    if K == 0:
        w = np.ones(7, dtype=np.float64) / 7.0
        z0 = (w[:, None] * proto_logits_eval[:, :, 0]).sum(0)
        z1 = (w[:, None] * proto_logits_eval[:, :, 1]).sum(0)
        return 1.0 / (1.0 + np.exp(-np.clip(z0, -25, 25))), 1.0 / (1.0 + np.exp(-np.clip(z1, -25, 25)))

    y0 = (probe_reps[:, 0] == 0).astype(np.float64)
    y1 = (probe_reps[:, 1] == 0).astype(np.float64)
    # Log-likelihood of each prototype on K probes
    ll = np.zeros(7, dtype=np.float64)
    for m in range(7):
        p0m = 1.0 / (1.0 + np.exp(-np.clip(proto_logits_probe[m, :, 0], -20, 20)))
        p1m = 1.0 / (1.0 + np.exp(-np.clip(proto_logits_probe[m, :, 1], -20, 20)))
        ll[m] = (y0 * np.log(np.clip(p0m, 1e-6, 1 - 1e-6)) + (1 - y0) * np.log(np.clip(1 - p0m, 1e-6, 1 - 1e-6))).sum()
        ll[m] += (y1 * np.log(np.clip(p1m, 1e-6, 1 - 1e-6)) + (1 - y1) * np.log(np.clip(1 - p1m, 1e-6, 1 - 1e-6))).sum()
    ll -= ll.max()
    pi = np.exp(ll)
    pi /= pi.sum()

    # Mixture base logits on probes & eval
    z0_p = (pi[:, None] * proto_logits_probe[:, :, 0]).sum(0)
    z1_p = (pi[:, None] * proto_logits_probe[:, :, 1]).sum(0)
    z0_e = (pi[:, None] * proto_logits_eval[:, :, 0]).sum(0)
    z1_e = (pi[:, None] * proto_logits_eval[:, :, 1]).sum(0)

    # Fit 1D scalar reliability bias b0, b1 via 12 Newton steps with Gaussian prior N(0, 1/l2_bias)
    def _fit_1d_bias(z_base: np.ndarray, y: np.ndarray) -> float:
        b = 0.0
        for _ in range(12):
            p = 1.0 / (1.0 + np.exp(-np.clip(z_base + b, -20, 20)))
            g = float((p - y).sum() + l2_bias * b)
            h = float((p * (1.0 - p)).sum() + l2_bias)
            b -= g / max(h, 1e-6)
        return b

    b0 = _fit_1d_bias(z0_p, y0)
    b1 = _fit_1d_bias(z1_p, y1)
    p0_hat = 1.0 / (1.0 + np.exp(-np.clip(z0_e + b0, -25, 25)))
    p1_hat = 1.0 / (1.0 + np.exp(-np.clip(z1_e + b1, -25, 25)))
    return p0_hat, p1_hat


def train_latent_world_model_m5(
    pose_tr: np.ndarray,   # (1400, D_pose) scene+action features (NO future render!)
    z_vis_tr: np.ndarray,  # (1400, 16) target M4 visual bottleneck from actual renders!
    device: torch.device,
    epochs: int = 320,
    seed: int = 1729,
) -> tuple[nn.Module, np.ndarray, np.ndarray]:
    """M5: Compact prospective action-conditioned latent predictor `(scene, action) -> z_hat_vis` (ZERO test rendering!)."""
    torch.manual_seed(seed)
    mu = pose_tr.mean(0, keepdims=True).astype(np.float32)
    sd = np.maximum(1e-4, pose_tr.std(0, keepdims=True)).astype(np.float32)
    Xn = ((pose_tr - mu) / sd).astype(np.float32)
    model = nn.Sequential(
        nn.Linear(pose_tr.shape[1], 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Linear(128, 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Linear(128, z_vis_tr.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    xt = torch.from_numpy(Xn).to(device)
    yt = torch.from_numpy(z_vis_tr.astype(np.float32)).to(device)
    model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(xt), yt)
        loss.backward()
        opt.step()
    model.eval()
    return model, mu, sd


def build_pose_feature_matrix(frag_xy: np.ndarray, frag_yaw: np.ndarray, obs_xy: np.ndarray, obs_dims: np.ndarray, obs_mask: np.ndarray, obs_red: np.ndarray, cam_eye: np.ndarray, light_pos: np.ndarray) -> np.ndarray:
    """Compact SE(3)-relative geometry input vector for M5 (pure scene+action, ZERO rendering!)."""
    N = len(frag_yaw)
    cam_rel = cam_eye - np.concatenate([frag_xy, np.full((N, 1), 0.044)], axis=1)
    cam_dir = np.arctan2(cam_rel[:, 1], cam_rel[:, 0])
    cam_dist = np.linalg.norm(cam_rel, axis=1, keepdims=True)
    rel_ang = np.arctan2(np.sin(frag_yaw - cam_dir), np.cos(frag_yaw - cam_dir))
    lit_rel = light_pos - np.concatenate([frag_xy, np.full((N, 1), 0.044)], axis=1)
    lit_dir = np.arctan2(lit_rel[:, 1], lit_rel[:, 0])
    lit_cam_ang = np.arctan2(np.sin(lit_dir - cam_dir), np.cos(lit_dir - cam_dir))

    # Rotate obstacle relative XY into camera-aligned frame (u_cam, p_cam)
    ux = np.cos(cam_dir)[:, None]; uy = np.sin(cam_dir)[:, None]
    obs_feats = []
    for k in range(MAX_OBSTACLES):
        dx = obs_xy[:, k, 0:1] - frag_xy[:, 0:1]
        dy = obs_xy[:, k, 1:2] - frag_xy[:, 1:2]
        along = dx * ux + dy * uy
        perp = -dx * uy + dy * ux
        obs_feats.append(np.concatenate([along, perp, obs_dims[:, k, :], obs_mask[:, k : k + 1], obs_red[:, k : k + 1]], axis=1))
    return np.concatenate([
        np.cos(rel_ang)[:, None], np.sin(rel_ang)[:, None], np.abs(rel_ang)[:, None],
        cam_dist, cam_eye[:, 2:3], np.cos(lit_cam_ang)[:, None], np.sin(lit_cam_ang)[:, None],
        *obs_feats,
    ], axis=1).astype(np.float32)


def _score_4way_decomposition(u_cost: np.ndarray, u_insp: np.ndarray, p_cost: np.ndarray, p_insp: np.ndarray) -> dict:
    """Exact 4-way decomposition of (u_cost - p_cost) on (n_i, n_s) arrays."""
    out = {}
    for code, lab in ((0, "both_escalate"), (1, "only_pers_inspects"), (2, "only_univ_inspects"), (3, "both_inspect")):
        mask = (u_insp.astype(int) * 2 + p_insp.astype(int)) == code
        contrib = (u_cost - p_cost) * mask
        ci = paired_bootstrap_ci(contrib.mean(0), np.zeros(u_cost.shape[1]))
        out[lab] = {
            "n_episodes": int(mask.sum()),
            "contrib_usd": ci["mean_diff"],
            "ci95_lo": ci["ci95_lo"],
            "ci95_hi": ci["ci95_hi"],
        }
    tot = paired_bootstrap_ci(u_cost.mean(0), p_cost.mean(0))
    out["total_univ_minus_pers"] = tot
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(f"=== Phase 1A.5 Bounded Diagnostic on {device} ===", flush=True)

    seed_audit = audit_all_seed_ranges()
    assert seed_audit["zero_collisions"], "Seed range collision!"

    bench = MetaMuJoCoBench(224, 224)
    orig_zoo = train_or_load_zoo(device)
    train_data = collect_meta_rollouts(bench, orig_zoo, TRAIN_INSPECTORS, device, "train_meta", 12000, 1400, RUN_DIR / "train_meta_rollouts.npz")
    del orig_zoo
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tr_phys = train_data["phys_feat"].astype(np.float32)
    tr_reps = train_data["reps"]  # (7, 1400, 2)
    prior_cache = {}
    univ_phys_head = fit_laplace_binary_heads(tr_phys, tr_reps, np.zeros((0, 12), dtype=np.float32), np.zeros((0, 2), dtype=np.int64), l2_prior=0.6, prior_cache=prior_cache, cache_key="p1a5_tr_phys")
    # Individual training inspector heads (strictly train zoo!) for train-only library generation & M3 prototypes
    train_indiv_heads = [
        fit_laplace_binary_heads(tr_phys, tr_reps[m : m + 1], np.zeros((0, 12), dtype=np.float32), np.zeros((0, 2), dtype=np.int64), l2_prior=0.6)
        for m in range(len(TRAIN_INSPECTORS))
    ]

    N_SCENES = 60
    scenes = [sample_meta_scene(600000 + i, split="test_ood") for i in range(N_SCENES)]

    # ── MODULE 1: Repaired 5-Family Disjoint Convergence Supplement ─────────────────────────────
    mod1_summary, rep_conv_fixed = run_module1_repaired_convergence(bench, scenes, device)

    # ── MODULE 2: Economically Viable 36-Action Library + Competitive Two-View ──────────────────
    print("\n[Module 2] Building 36-action economically viable library (60 scenes, 0% pre-error dominated)...", flush=True)
    B_VIABLE = 36
    rng_cem = np.random.default_rng(6200001)
    libs36: list[list[dict]] = []
    univ_cem_policies: list[dict] = []
    for j, sc in enumerate(scenes):
        lib_j, u_pol = build_viable_36_library(bench, sc, univ_phys_head, train_indiv_heads, rng_cem)
        libs36.append(lib_j)
        univ_cem_policies.append(u_pol)

    lib36_motion = np.array([[a["motion_cost"] for a in lib] for lib in libs36], dtype=np.float64)
    n_pre_dom = int((lib36_motion + C_CHECK >= C_LOCK).sum())
    assert n_pre_dom == 0, f"Found {n_pre_dom} pre-error cost-dominated actions!"
    print(f"  Verified 60x36 = {lib36_motion.size} viable actions: 0 pre-error dominated! Motion median=${np.median(lib36_motion):.3f}, p90=${np.percentile(lib36_motion, 90):.3f}, max=${lib36_motion.max():.3f}", flush=True)

    # Render clean 104x104 crops + physics + pose vectors for all 60x36 viable actions
    clean36_104 = np.zeros((N_SCENES, B_VIABLE, 2, 104, 104, 3), dtype=np.uint8)
    lib36_phys = np.zeros((N_SCENES, B_VIABLE, 12), dtype=np.float32)
    # Also store pose arrays for M5
    arr_fxy = np.zeros((N_SCENES, B_VIABLE, 2), dtype=np.float32)
    arr_fyw = np.zeros((N_SCENES, B_VIABLE), dtype=np.float32)
    arr_oxy = np.zeros((N_SCENES, B_VIABLE, MAX_OBSTACLES, 2), dtype=np.float32)
    arr_odim = np.zeros((N_SCENES, B_VIABLE, MAX_OBSTACLES, 3), dtype=np.float32)
    arr_omsk = np.zeros((N_SCENES, B_VIABLE, MAX_OBSTACLES), dtype=np.float32)
    arr_ored = np.zeros((N_SCENES, B_VIABLE, MAX_OBSTACLES), dtype=np.float32)
    arr_ceye = np.zeros((N_SCENES, B_VIABLE, 3), dtype=np.float32)
    arr_lpos = np.zeros((N_SCENES, B_VIABLE, 3), dtype=np.float32)

    for j, (sc, lib) in enumerate(zip(scenes, libs36)):
        M = len(sc.obstacles)
        eye = sc.cam.eye_pos()
        for a_i, act in enumerate(lib):
            arr_fxy[j, a_i] = [sc.frag_x, sc.frag_y]
            arr_fyw[j, a_i] = act["frag_yaw"]
            arr_oxy[j, a_i, :M] = act["obs_xy"]
            arr_ceye[j, a_i] = eye
            arr_lpos[j, a_i] = sc.light_pos
            for k, ob in enumerate(sc.obstacles):
                arr_odim[j, a_i, k] = [ob.hx, ob.hy, ob.hz]; arr_omsk[j, a_i, k] = 1.0; arr_ored[j, a_i, k] = 1.0 if ob.has_red_band else 0.0
            obs_l = [MetaObstacle(float(act["obs_xy"][k, 0]), float(act["obs_xy"][k, 1]), sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band) for k in range(M)]
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(act["frag_yaw"]), obs_l, sc.light_pos, status=0, cast_shadows=True)
            d0 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(act["frag_yaw"]), obs_l, sc.light_pos, status=0)
            clean36_104[j, a_i, 0] = crop_connector_roi(bench.render(rng=None), sc.cam, (sc.frag_x, sc.frag_y), crop_px=104, out_px=104)
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(act["frag_yaw"]), obs_l, sc.light_pos, status=1, cast_shadows=True)
            d1 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(act["frag_yaw"]), obs_l, sc.light_pos, status=1)
            clean36_104[j, a_i, 1] = crop_connector_roi(bench.render(rng=None), sc.cam, (sc.frag_x, sc.frag_y), crop_px=104, out_px=104)
            lib36_phys[j, a_i] = extract_rich_phys_vec(d0, d1)

    lib36_pose = build_pose_feature_matrix(
        arr_fxy.reshape(-1, 2), arr_fyw.reshape(-1), arr_oxy.reshape(-1, MAX_OBSTACLES, 2),
        arr_odim.reshape(-1, MAX_OBSTACLES, 3), arr_omsk.reshape(-1, MAX_OBSTACLES),
        arr_ored.reshape(-1, MAX_OBSTACLES), arr_ceye.reshape(-1, 3), arr_lpos.reshape(-1, 3),
    ).reshape(N_SCENES, B_VIABLE, -1)

    # Competitive Two-View Motion Costs:
    #   (A) Yaw-Only Two-View: idx 1 (yaw_0) -> idx 6 (yaw_pos85), ZERO obstacle motion!
    #   (B) Compact-Clear Two-View: idx 9 (compact_fg_0) -> idx 10 (compact_fg_pos85), pure yaw transition!
    tv_yaw_motion = np.array([
        lib36_motion[j, 1] + motion_cost_np(libs36[j][1]["frag_yaw"], libs36[j][6]["frag_yaw"], libs36[j][1]["obs_xy"], libs36[j][6]["obs_xy"])
        for j in range(N_SCENES)
    ], dtype=np.float64)
    tv_clear_motion = np.array([
        lib36_motion[j, 9] + motion_cost_np(libs36[j][9]["frag_yaw"], libs36[j][10]["frag_yaw"], libs36[j][9]["obs_xy"], libs36[j][10]["obs_xy"])
        for j in range(N_SCENES)
    ], dtype=np.float64)
    print(f"  Competitive Two-View pre-error cost (+2*C_CHECK): Yaw-Only mean=${(tv_yaw_motion + 2*C_CHECK).mean():.3f} (max=${(tv_yaw_motion + 2*C_CHECK).max():.3f}) | Compact-Clear mean=${(tv_clear_motion + 2*C_CHECK).mean():.3f}", flush=True)

    # Query all 13 dev inspectors over the 60x36 library on independent stateless streams (R_sel=8, R_eval=8)
    R_SEL = 8
    R_EVAL = 8
    rep36_sel = np.zeros((len(DEV_SPECS), N_SCENES, B_VIABLE, 2, R_SEL), dtype=np.int8)
    rep36_eval = np.zeros((len(DEV_SPECS), N_SCENES, B_VIABLE, 2, R_EVAL), dtype=np.int8)
    flat36 = clean36_104.reshape(-1, 104, 104, 3)
    sids36 = [scenes[j].scene_id for j in range(N_SCENES) for _ in range(B_VIABLE) for _ in range(2)]
    sts36 = [st for _ in range(N_SCENES) for _ in range(B_VIABLE) for st in (0, 1)]

    cpu_nets = [load_one_inspector(sp, torch.device("cpu")) for sp in DEV_SPECS]
    t_q = time.time()
    for rep in range(R_SEL):
        c160 = _noisy_crops_160(flat36, sids36, sts36, "p1a5_sel", rep)
        for si, sp in enumerate(DEV_SPECS):
            net = cpu_nets[si].to(device)
            _, r = infer_crops_reps(net, sp, c160, device, batch_size=128)
            rep36_sel[si, :, :, :, rep] = r.reshape(N_SCENES, B_VIABLE, 2)
            net.to("cpu")
        if (rep + 1) % 2 == 0:
            print(f"  [p1a5_sel]  rep {rep+1}/{R_SEL} done ({time.time()-t_q:.1f}s)", flush=True)

    for rep in range(R_EVAL):
        c160 = _noisy_crops_160(flat36, sids36, sts36, "p1a5_eval", rep)
        for si, sp in enumerate(DEV_SPECS):
            net = cpu_nets[si].to(device)
            _, r = infer_crops_reps(net, sp, c160, device, batch_size=128)
            rep36_eval[si, :, :, :, rep] = r.reshape(N_SCENES, B_VIABLE, 2)
            net.to("cpu")
        if (rep + 1) % 2 == 0:
            print(f"  [p1a5_eval] rep {rep+1}/{R_EVAL} done ({time.time()-t_q:.1f}s)", flush=True)

    # Build Train-Only Deployable Menus B2 & B3 (using ONLY the 7 training inspectors' predicted costs!)
    tr_pred_c = np.zeros((len(TRAIN_INSPECTORS), N_SCENES, B_VIABLE), dtype=np.float64)
    for m, thd in enumerate(train_indiv_heads):
        p0 = 1.0 / (1.0 + np.exp(-np.clip(lib36_phys.astype(np.float64) @ thd["w0"], -25, 25)))
        p1 = 1.0 / (1.0 + np.exp(-np.clip(lib36_phys.astype(np.float64) @ thd["w1"], -25, 25)))
        tr_pred_c[m] = lib36_motion + C_CHECK + (1.0 - PI_JAM) * (1.0 - p0) * C_REWORK + PI_JAM * p1 * C_DEFECT
    tr_cap = np.minimum(tr_pred_c, C_LOCK)
    opts2 = np.array(list(itertools.combinations(range(B_VIABLE), 2)))
    opts3 = np.array(list(itertools.combinations(range(B_VIABLE), 3)))
    train_menu_b2 = np.zeros((N_SCENES, 2), dtype=np.int64)
    train_menu_b3 = np.zeros((N_SCENES, 3), dtype=np.int64)
    for j in range(N_SCENES):
        cj = tr_cap[:, j, :]
        train_menu_b2[j] = opts2[int(np.minimum(cj[:, opts2[:, 0]], cj[:, opts2[:, 1]]).mean(0).argmin())]
        train_menu_b3[j] = opts3[int(np.minimum(np.minimum(cj[:, opts3[:, 0]], cj[:, opts3[:, 1]]), cj[:, opts3[:, 2]]).mean(0).argmin())]

    # Immediately save Stage-2 cache safely to disk!
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / "phase1a5_cache.npz",
        rep_conv_fixed=rep_conv_fixed,
        rep36_sel=rep36_sel,
        rep36_eval=rep36_eval,
        lib36_motion=lib36_motion,
        lib36_phys=lib36_phys,
        tv_yaw_motion=tv_yaw_motion,
        tv_clear_motion=tv_clear_motion,
        train_menu_b2=train_menu_b2,
        train_menu_b3=train_menu_b3,
        univ_cem_lib_idx=np.array([p["lib_idx"] for p in univ_cem_policies], dtype=np.int64),
    )
    print(f"  [Checkpoint] Saved {OUT_DIR / 'phase1a5_cache.npz'} safely after Module 2!", flush=True)

    sel_c36, sel_mj36, _ = _reps_to_cost_mat(rep36_sel, lib36_motion)
    ev_c36, ev_mj36, ev_fr36 = _reps_to_cost_mat(rep36_eval, lib36_motion)

    cohorts = {
        "natural_9": list(range(9)),
        "natural_excl_resnet34_6": [0, 1, 2, 3, 4, 5],
        "controlled_cross_modality_4": [9, 10, 11, 12],
        "pooled_13": list(range(13)),
    }

    def _eval_twoview_36(idxs: list[int], i1: int, i2: int, tv_mot: np.ndarray, strict_both: bool = False) -> dict:
        r1 = rep36_eval[idxs, :, i1]; r2 = rep36_eval[idxs, :, i2]
        if strict_both:
            s0 = (r1[:, :, 0] == 0) & (r2[:, :, 0] == 0)
            s1 = (r1[:, :, 1] == 0) & (r2[:, :, 1] == 0)
        else:
            s0 = ((r1[:, :, 0] != 1) & (r2[:, :, 0] != 1)) & ((r1[:, :, 0] == 0) | (r2[:, :, 0] == 0))
            s1 = ((r1[:, :, 1] != 1) & (r2[:, :, 1] != 1)) & ((r1[:, :, 1] == 0) | (r2[:, :, 1] == 0))
        p_fr = (~s0).mean(-1); p_mj = s1.mean(-1)
        c_tv = tv_mot[None, :] + 2.0 * C_CHECK + (1.0 - PI_JAM) * p_fr * C_REWORK + PI_JAM * p_mj * C_DEFECT
        return {
            "mean_total_cost": round(float(c_tv.mean()), 4),
            "mean_pre_error_cost": round(float((tv_mot + 2.0 * C_CHECK).mean()), 4),
            "expected_shipped_defect_pct": round(100.0 * PI_JAM * float(p_mj.mean()), 3),
            "cond_missed_jam_pct": round(100.0 * float(p_mj.mean()), 3),
            "false_rework_pct": round(100.0 * float(p_fr.mean()), 3),
        }

    mod2_summary = {
        "n_scenes": N_SCENES,
        "n_actions": B_VIABLE,
        "n_pre_error_dominated": n_pre_dom,
        "motion_quantiles_usd": {
            "median": round(float(np.median(lib36_motion)), 4),
            "p90": round(float(np.percentile(lib36_motion, 90)), 4),
            "max": round(float(lib36_motion.max()), 4),
        },
        "cohorts": {},
    }
    for cname, idxs in cohorts.items():
        mod2_summary["cohorts"][cname] = {
            "ladder": _ladder_full(sel_c36[idxs], ev_c36[idxs], ev_mj36[idxs], train_menu_b2=train_menu_b2, train_menu_b3=train_menu_b3),
            "two_view_yaw_only_or": _eval_twoview_36(idxs, 1, 6, tv_yaw_motion, strict_both=False),
            "two_view_yaw_only_strict": _eval_twoview_36(idxs, 1, 6, tv_yaw_motion, strict_both=True),
            "two_view_compact_clear_or": _eval_twoview_36(idxs, 9, 10, tv_clear_motion, strict_both=False),
            "two_view_compact_clear_strict": _eval_twoview_36(idxs, 9, 10, tv_clear_motion, strict_both=True),
        }
        ld = mod2_summary["cohorts"][cname]["ladder"]
        print(
            f"  [Mod2 {cname:27s}] U=${ld['U_universal']['eval_cost']:.3f} V=${ld['V_frozen_U_veto']['eval_cost']:.3f} "
            f"G=${ld['G_reselect_shared_veto']['eval_cost']:.3f} FixB2=${ld['FixedTemplate_B2_veto']['eval_cost']:.3f} "
            f"TrB2=${ld['TrainMenu_B2_priv_route']['eval_cost']:.3f} ScB2=${ld['B2_scene_specific_veto']['eval_cost']:.3f} "
            f"P=${ld['P_full_personalized']['eval_cost']:.3f} | TV-Yaw=${mod2_summary['cohorts'][cname]['two_view_yaw_only_or']['mean_total_cost']:.3f}",
            flush=True,
        )

    # ── BUILD TWO DISJOINT CALIBRATION POOLS FOR MODULES 3 & 4 ──────────────────────────────────
    print("\n[Pools] Building Broad Pool (610000..610063) & Deployment-Action Pool (620000..620063)...", flush=True)
    P_POOL = 64

    def _build_probe_pool(pool_name: str, base_id: int, mode: str) -> dict:
        rng_p = np.random.default_rng(base_id * 17 + 3)
        angles_deg = [0, 15, 25, 35, 45, 60, 75, 85, 95, -85, -45, 180, 0, 85, 0, 85]
        c_modes = ["clear_all", "fg_block", "shadow_only", "red_bg_only"]
        clean_p = np.zeros((P_POOL, 2, 104, 104, 3), dtype=np.uint8)
        noisy_p160 = np.zeros((P_POOL, 2, 160, 160, 3), dtype=np.uint8)
        phys_p = np.zeros((P_POOL, 12), dtype=np.float32)
        mot_p = np.zeros((P_POOL,), dtype=np.float64)
        fxy_p = np.zeros((P_POOL, 2), dtype=np.float32)
        fyw_p = np.zeros((P_POOL,), dtype=np.float32)
        oxy_p = np.zeros((P_POOL, MAX_OBSTACLES, 2), dtype=np.float32)
        odim_p = np.zeros((P_POOL, MAX_OBSTACLES, 3), dtype=np.float32)
        omsk_p = np.zeros((P_POOL, MAX_OBSTACLES), dtype=np.float32)
        ored_p = np.zeros((P_POOL, MAX_OBSTACLES), dtype=np.float32)
        ceye_p = np.zeros((P_POOL, 3), dtype=np.float32)
        lpos_p = np.zeros((P_POOL, 3), dtype=np.float32)

        for p in range(P_POOL):
            sc = sample_meta_scene(base_id + p, split=("test_ood" if mode != "broad" else "dev"))
            M = len(sc.obstacles)
            eye = sc.cam.eye_pos()
            cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
            init_xy = np.array([[o.x, o.y] for o in sc.obstacles], dtype=np.float64)
            dims = np.array([[o.hx, o.hy, o.hz] for o in sc.obstacles], dtype=np.float64)
            d_cam = np.array([eye[0] - sc.frag_x, eye[1] - sc.frag_y]); d_cam /= np.linalg.norm(d_cam)
            p_cam = np.array([-d_cam[1], d_cam[0]])
            d_lit = np.array([sc.light_pos[0] - sc.frag_x, sc.light_pos[1] - sc.frag_y]); d_lit /= np.linalg.norm(d_lit)
            p_lit = np.array([-d_lit[1], d_lit[0]])

            if mode == "broad":
                ang = angles_deg[p % len(angles_deg)]
                cm = c_modes[(p // len(angles_deg)) % len(c_modes)]
                fyaw = float(wrap_angle_np(cam_dir + math.radians(ang)))
                xy = init_xy.copy()
                if cm == "clear_all":
                    if M >= 1: xy[0] = init_xy[0] + 0.21 * p_cam
                    if M >= 2: xy[1] = init_xy[1] + 0.21 * p_lit
                    if M >= 3: xy[2] = init_xy[2] - 0.21 * p_cam
                elif cm == "shadow_only":
                    if M >= 1: xy[0] = init_xy[0] + 0.21 * p_cam
                    if M >= 3: xy[2] = init_xy[2] - 0.21 * p_cam
                elif cm == "red_bg_only":
                    if M >= 1: xy[0] = init_xy[0] + 0.21 * p_cam
                    if M >= 2: xy[1] = init_xy[1] + 0.21 * p_lit
                xy = project_feasible_meta((sc.frag_x, sc.frag_y), xy, dims, margin=CLEARANCE_MARGIN)
            elif mode == "deploy_univ":
                # Evaluate exact Universal-CEM (forced non-clamp if needed, using compact seed bank)
                seed_b = [{"use_clamp": False, "frag_yaw": float(wrap_angle_np(cam_dir + math.radians(dg))), "obs_xy": init_xy.copy(), "motion_cost": motion_cost_np(sc.frag_yaw, cam_dir + math.radians(dg), init_xy, init_xy)} for dg in (0, 30, -30, 85)]
                a_u = optimize_cem_matched(bench, None, sc, seed_b, univ_phys_head, rng_p, beta=0.0, n_init_rand=28, n_iters=2, n_pop=32, n_elite=8)
                if a_u["use_clamp"]:
                    fyaw = float(wrap_angle_np(cam_dir))
                    xy = project_feasible_meta((sc.frag_x, sc.frag_y), init_xy + np.vstack([0.115 * p_cam, np.zeros((max(0, M - 1), 2))])[:M], dims, margin=CLEARANCE_MARGIN)
                else:
                    fyaw = float(a_u["frag_yaw"]); xy = np.asarray(a_u["obs_xy"], dtype=np.float64)
            else:  # deploy_mixed: economically viable deployment candidates (Universal-CEM, yaw-0, yaw+85, compact fg-clear)
                slot = p % 4
                if slot == 0:
                    seed_b = [{"use_clamp": False, "frag_yaw": float(wrap_angle_np(cam_dir + math.radians(dg))), "obs_xy": init_xy.copy(), "motion_cost": motion_cost_np(sc.frag_yaw, cam_dir + math.radians(dg), init_xy, init_xy)} for dg in (0, 30, -30, 85)]
                    a_u = optimize_cem_matched(bench, None, sc, seed_b, univ_phys_head, rng_p, beta=0.0, n_init_rand=24, n_iters=2, n_pop=28, n_elite=8)
                    fyaw = float(a_u["frag_yaw"]) if not a_u["use_clamp"] else float(wrap_angle_np(cam_dir))
                    xy = np.asarray(a_u["obs_xy"], dtype=np.float64) if not a_u["use_clamp"] else init_xy.copy()
                elif slot == 1:
                    fyaw = float(wrap_angle_np(cam_dir)); xy = init_xy.copy()
                elif slot == 2:
                    fyaw = float(wrap_angle_np(cam_dir + math.radians(85.0))); xy = init_xy.copy()
                else:
                    fyaw = float(wrap_angle_np(cam_dir))
                    xy = init_xy.copy()
                    if M >= 1: xy[0] = init_xy[0] + 0.115 * p_cam
                    xy = project_feasible_meta((sc.frag_x, sc.frag_y), xy, dims, margin=CLEARANCE_MARGIN)

            mot_p[p] = motion_cost_np(sc.frag_yaw, fyaw, init_xy, xy)
            fxy_p[p] = [sc.frag_x, sc.frag_y]; fyw_p[p] = fyaw; oxy_p[p, :M] = xy; ceye_p[p] = eye; lpos_p[p] = sc.light_pos
            for k, ob in enumerate(sc.obstacles):
                odim_p[p, k] = [ob.hx, ob.hy, ob.hz]; omsk_p[p, k] = 1.0; ored_p[p, k] = 1.0 if ob.has_red_band else 0.0
            obs_l = [MetaObstacle(float(xy[k, 0]), float(xy[k, 1]), sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band) for k in range(M)]
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), fyaw, obs_l, sc.light_pos, status=0, cast_shadows=True)
            d0 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), fyaw, obs_l, sc.light_pos, status=0)
            clean_p[p, 0] = crop_connector_roi(bench.render(rng=None), sc.cam, (sc.frag_x, sc.frag_y), crop_px=104, out_px=104)
            noisy_p160[p, 0] = np.asarray(Image.fromarray(add_stateless_sensor_noise(clean_p[p, 0], pool_name, base_id + p, 0, 0)).resize((160, 160), Image.BILINEAR), dtype=np.uint8)
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), fyaw, obs_l, sc.light_pos, status=1, cast_shadows=True)
            d1 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), fyaw, obs_l, sc.light_pos, status=1)
            clean_p[p, 1] = crop_connector_roi(bench.render(rng=None), sc.cam, (sc.frag_x, sc.frag_y), crop_px=104, out_px=104)
            noisy_p160[p, 1] = np.asarray(Image.fromarray(add_stateless_sensor_noise(clean_p[p, 1], pool_name, base_id + p, 1, 0)).resize((160, 160), Image.BILINEAR), dtype=np.uint8)
            phys_p[p] = extract_rich_phys_vec(d0, d1)

        reps_by_si = np.zeros((len(DEV_SPECS), P_POOL, 2), dtype=np.int8)
        flat_n = noisy_p160.reshape(-1, 160, 160, 3)
        for si, sp in enumerate(DEV_SPECS):
            net = cpu_nets[si].to(device)
            _, r = infer_crops_reps(net, sp, flat_n, device, batch_size=128)
            reps_by_si[si] = r.reshape(P_POOL, 2)
            net.to("cpu")

        pose_p = build_pose_feature_matrix(fxy_p, fyw_p, oxy_p, odim_p, omsk_p, ored_p, ceye_p, lpos_p)
        return {"clean_104": clean_p, "phys": phys_p, "pose": pose_p, "motion": mot_p, "reps": reps_by_si}

    pool_broad = _build_probe_pool("probe", 610000, "broad")
    pool_deploy_univ = _build_probe_pool("p1a5_dep_u", 620000, "deploy_univ")
    pool_deploy_mixed = _build_probe_pool("p1a5_dep_m", 620000, "deploy_mixed")
    del cpu_nets
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ── MODULE 3: Explicit Personalization Decomposition & Matched Baselines ────────────────────
    print("\n[Module 3] Prospective Personalization Decomposition (Trust Gate, Scene Veto, Hybrid, Train-Portfolio, Full-36)...", flush=True)
    # Build Universal-CEM index array per scene (shape (60,)): lib_idx in 0..35 or 36 (clamp)
    univ_idx = np.array([p["lib_idx"] for p in univ_cem_policies], dtype=np.int64)
    assert (univ_idx >= 0).all(), "Every non-clamping Universal-CEM action must map cleanly into 36-action library!"
    ii_all = np.arange(len(DEV_SPECS))[:, None]
    jj_all = np.arange(N_SCENES)[None, :]
    u_cost_all = ev_c36[ii_all, jj_all, univ_idx[None, :]]  # (13, 60)
    u_mj_all = ev_mj36[ii_all, jj_all, univ_idx[None, :]]
    u_fr_all = ev_fr36[ii_all, jj_all, univ_idx[None, :]]
    u_insp_all = np.broadcast_to((univ_idx != B_VIABLE)[None, :], (len(DEV_SPECS), N_SCENES))

    # 5 independent calibration draws per K in {4, 8, 16} (strictly disjoint folds where possible!)
    rng_splits = np.random.default_rng(6200999)
    cal_draws = {}
    for K_c in (4, 8, 16, 32):
        draws = []
        if K_c <= 12:
            # 5 completely disjoint blocks!
            perm = rng_splits.permutation(P_POOL)
            for r in range(5):
                draws.append(perm[r * K_c : (r + 1) * K_c])
        elif K_c == 16:
            # 4 completely disjoint folds + 1 independent seeded draw
            perm = rng_splits.permutation(P_POOL)
            for r in range(4):
                draws.append(perm[r * 16 : (r + 1) * 16])
            draws.append(rng_splits.choice(P_POOL, size=16, replace=False))
        else:
            for _ in range(5):
                draws.append(rng_splits.choice(P_POOL, size=K_c, replace=False))
        cal_draws[K_c] = draws

    def _summarize_policy_matrix(cost_mat: np.ndarray, mj_mat: np.ndarray, fr_mat: np.ndarray, insp_mat: np.ndarray, idxs: list[int], k_probes: int) -> dict:
        c = cost_mat[idxs]; mj = mj_mat[idxs]; fr = fr_mat[idxs]; ins = insp_mat[idxs].astype(bool)
        mean_c = float(c.mean())
        probe_usd = k_probes * C_PROBE
        return {
            "raw_cost": round(mean_c, 4),
            "amortized_N10": round(mean_c + probe_usd / 10.0, 4),
            "amortized_N25": round(mean_c + probe_usd / 25.0, 4),
            "amortized_N100": round(mean_c + probe_usd / 100.0, 4),
            "amortized_N1000": round(mean_c + probe_usd / 1000.0, 4),
            "expected_shipped_defect_pct": round(100.0 * float((PI_JAM * np.where(ins, mj, 0.0)).mean()), 3),
            "cond_missed_jam_pct": round(100.0 * float(mj[ins].mean()), 3) if ins.any() else 0.0,
            "false_rework_pct": round(100.0 * float(fr[ins].mean()), 3) if ins.any() else 0.0,
            "inspection_coverage_pct": round(100.0 * float(ins.mean()), 2),
        }

    def _run_module3_for_k(K_val: int, pool_obj: dict, pool_tag: str, use_dopt_rep0: bool = False) -> dict:
        # Average across 5 independent probe draws; also keep draw-averaged per-episode cost for paired CIs!
        draws = list(cal_draws[K_val])
        if use_dopt_rep0:
            draws[0] = select_d_optimal_probes(pool_obj["phys"], K_val, reg=0.5)

        method_names = (
            "always_escalate", "universal_cem", "trust_gate_1bit_deploy", "scene_veto_over_univ",
            "hybrid_pers_dec_univ_pose", "train_portfolio_b2_routed", "train_portfolio_b3_routed",
            "full_pers_36lib_point", "full_pers_36lib_laplace",
        )
        acc = {m: {"cost": [], "mj": [], "fr": [], "insp": []} for m in method_names}

        for dr_i, pidx in enumerate(draws):
            # 1-bit Inspector Trust Gate calibrated on pool_deploy_univ (same K probes!)
            tg_pidx = cal_draws[K_val][dr_i]
            tg_cost = np.full((len(DEV_SPECS), N_SCENES), C_LOCK, dtype=np.float64)
            tg_mj = np.zeros_like(tg_cost); tg_fr = np.zeros_like(tg_cost); tg_ins = np.zeros_like(tg_cost, dtype=bool)
            for si in range(len(DEV_SPECS)):
                rp_u = pool_deploy_univ["reps"][si, tg_pidx]
                fr_u = (rp_u[:, 0] != 0).astype(np.float64)
                mj_u = (rp_u[:, 1] == 0).astype(np.float64)
                est_c = float((pool_deploy_univ["motion"][tg_pidx] + C_CHECK + (1.0 - PI_JAM) * fr_u * C_REWORK + PI_JAM * mj_u * C_DEFECT).mean())
                if est_c < C_LOCK:
                    tg_cost[si] = u_cost_all[si]; tg_mj[si] = u_mj_all[si]; tg_fr[si] = u_fr_all[si]; tg_ins[si] = u_insp_all[si]

            sv_c = np.zeros_like(tg_cost); sv_mj = np.zeros_like(tg_cost); sv_fr = np.zeros_like(tg_cost); sv_ins = np.zeros_like(tg_ins)
            hy_c = np.zeros_like(tg_cost); hy_mj = np.zeros_like(tg_cost); hy_fr = np.zeros_like(tg_cost); hy_ins = np.zeros_like(tg_ins)
            b2_c = np.zeros_like(tg_cost); b2_mj = np.zeros_like(tg_cost); b2_fr = np.zeros_like(tg_cost); b2_ins = np.zeros_like(tg_ins)
            b3_c = np.zeros_like(tg_cost); b3_mj = np.zeros_like(tg_cost); b3_fr = np.zeros_like(tg_cost); b3_ins = np.zeros_like(tg_ins)
            fp_c = np.zeros_like(tg_cost); fp_mj = np.zeros_like(tg_cost); fp_fr = np.zeros_like(tg_cost); fp_ins = np.zeros_like(tg_ins)
            fl_c = np.zeros_like(tg_cost); fl_mj = np.zeros_like(tg_cost); fl_fr = np.zeros_like(tg_cost); fl_ins = np.zeros_like(tg_ins)

            for si in range(len(DEV_SPECS)):
                hd = fit_laplace_binary_heads(tr_phys, tr_reps, pool_obj["phys"][pidx], pool_obj["reps"][si, pidx], l2_prior=0.6, prior_cache=prior_cache, cache_key="p1a5_tr_phys")
                phi = lib36_phys.astype(np.float64)  # (60, 36, 12)
                z0 = phi @ hd["w0"]; z1 = phi @ hd["w1"]
                p0 = 1.0 / (1.0 + np.exp(-np.clip(z0, -25, 25)))
                p1 = 1.0 / (1.0 + np.exp(-np.clip(z1, -25, 25)))
                pred_pt = lib36_motion + C_CHECK + (1.0 - PI_JAM) * (1.0 - p0) * C_REWORK + PI_JAM * p1 * C_DEFECT

                s0 = np.sqrt(np.clip(((phi @ hd["S0"]) * phi).sum(-1), 1e-8, None))
                s1 = np.sqrt(np.clip(((phi @ hd["S1"]) * phi).sum(-1), 1e-8, None))
                p0_l = 1.0 / (1.0 + np.exp(-np.clip(z0 - 0.35 * s0, -25, 25)))
                p1_l = 1.0 / (1.0 + np.exp(-np.clip(z1 + 0.35 * s1, -25, 25)))
                pred_lp = lib36_motion + C_CHECK + (1.0 - PI_JAM) * (1.0 - p0_l) * C_REWORK + PI_JAM * p1_l * C_DEFECT

                # Scene-Conditioned Veto over Universal-CEM: score Universal-CEM's exact action under calibrated head
                for j in range(N_SCENES):
                    u_a = int(univ_idx[j])
                    if u_a < B_VIABLE and pred_pt[j, u_a] < C_LOCK:
                        sv_c[si, j] = ev_c36[si, j, u_a]; sv_mj[si, j] = ev_mj36[si, j, u_a]; sv_fr[si, j] = ev_fr36[si, j, u_a]; sv_ins[si, j] = True
                    else:
                        sv_c[si, j] = C_LOCK

                    # Train-Only Portfolio B2 & B3 routed by calibrated head
                    m2_ids = train_menu_b2[j]
                    k2 = int(m2_ids[int(np.argmin(pred_pt[j, m2_ids]))])
                    if pred_pt[j, k2] < C_LOCK:
                        b2_c[si, j] = ev_c36[si, j, k2]; b2_mj[si, j] = ev_mj36[si, j, k2]; b2_fr[si, j] = ev_fr36[si, j, k2]; b2_ins[si, j] = True
                    else:
                        b2_c[si, j] = C_LOCK

                    m3_ids = train_menu_b3[j]
                    k3 = int(m3_ids[int(np.argmin(pred_pt[j, m3_ids]))])
                    if pred_pt[j, k3] < C_LOCK:
                        b3_c[si, j] = ev_c36[si, j, k3]; b3_mj[si, j] = ev_mj36[si, j, k3]; b3_fr[si, j] = ev_fr36[si, j, k3]; b3_ins[si, j] = True
                    else:
                        b3_c[si, j] = C_LOCK

                    # Full 36-action Personalized (Point & Laplace)
                    kp = int(np.argmin(pred_pt[j]))
                    if pred_pt[j, kp] < C_LOCK:
                        fp_c[si, j] = ev_c36[si, j, kp]; fp_mj[si, j] = ev_mj36[si, j, kp]; fp_fr[si, j] = ev_fr36[si, j, kp]; fp_ins[si, j] = True
                    else:
                        fp_c[si, j] = C_LOCK

                    kl = int(np.argmin(pred_lp[j]))
                    if pred_lp[j, kl] < C_LOCK:
                        fl_c[si, j] = ev_c36[si, j, kl]; fl_mj[si, j] = ev_mj36[si, j, kl]; fl_fr[si, j] = ev_fr36[si, j, kl]; fl_ins[si, j] = True
                    else:
                        fl_c[si, j] = C_LOCK

                    # Hybrid: keep Full-36 inspection decision, use Universal-CEM's pose whenever BOTH inspect!
                    if fp_ins[si, j] and (u_a < B_VIABLE):
                        hy_c[si, j] = u_cost_all[si, j]; hy_mj[si, j] = u_mj_all[si, j]; hy_fr[si, j] = u_fr_all[si, j]; hy_ins[si, j] = True
                    else:
                        hy_c[si, j] = fp_c[si, j]; hy_mj[si, j] = fp_mj[si, j]; hy_fr[si, j] = fp_fr[si, j]; hy_ins[si, j] = fp_ins[si, j]

            acc["always_escalate"]["cost"].append(np.full_like(tg_cost, C_LOCK))
            acc["always_escalate"]["mj"].append(np.zeros_like(tg_cost))
            acc["always_escalate"]["fr"].append(np.zeros_like(tg_cost))
            acc["always_escalate"]["insp"].append(np.zeros_like(tg_ins))

            for m_k, (cm, mm, fm, im) in (
                ("universal_cem", (u_cost_all, u_mj_all, u_fr_all, u_insp_all)),
                ("trust_gate_1bit_deploy", (tg_cost, tg_mj, tg_fr, tg_ins)),
                ("scene_veto_over_univ", (sv_c, sv_mj, sv_fr, sv_ins)),
                ("hybrid_pers_dec_univ_pose", (hy_c, hy_mj, hy_fr, hy_ins)),
                ("train_portfolio_b2_routed", (b2_c, b2_mj, b2_fr, b2_ins)),
                ("train_portfolio_b3_routed", (b3_c, b3_mj, b3_fr, b3_ins)),
                ("full_pers_36lib_point", (fp_c, fp_mj, fp_fr, fp_ins)),
                ("full_pers_36lib_laplace", (fl_c, fl_mj, fl_fr, fl_ins)),
            ):
                acc[m_k]["cost"].append(cm); acc[m_k]["mj"].append(mm); acc[m_k]["fr"].append(fm); acc[m_k]["insp"].append(im)

        res_c = {}
        k_lookup = {"always_escalate": 0, "universal_cem": 0}
        for cname, idxs in cohorts.items():
            mc = {}
            for m in method_names:
                kp = k_lookup.get(m, K_val)
                # Average metrics across the 5 independent probe draws
                draw_sums = [_summarize_policy_matrix(acc[m]["cost"][r], acc[m]["mj"][r], acc[m]["fr"][r], acc[m]["insp"][r], idxs, kp) for r in range(len(draws))]
                mc[m] = {k: round(float(np.mean([d[k] for d in draw_sums])), 4) for k in draw_sums[0]}
            # Paired scene CIs on draw-averaged costs + 4-way decomposition on draw 0 & averaged across 5 draws
            def _dm(m):
                return np.mean([acc[m]["cost"][r][idxs] for r in range(len(draws))], axis=0)
            mc["_paired_ci95_raw"] = {
                "univ_minus_trustgate": paired_bootstrap_ci(_dm("universal_cem").mean(0), _dm("trust_gate_1bit_deploy").mean(0)),
                "univ_minus_sceneveto": paired_bootstrap_ci(_dm("universal_cem").mean(0), _dm("scene_veto_over_univ").mean(0)),
                "univ_minus_full36": paired_bootstrap_ci(_dm("universal_cem").mean(0), _dm("full_pers_36lib_point").mean(0)),
                "trustgate_minus_full36": paired_bootstrap_ci(_dm("trust_gate_1bit_deploy").mean(0), _dm("full_pers_36lib_point").mean(0)),
                "sceneveto_minus_full36": paired_bootstrap_ci(_dm("scene_veto_over_univ").mean(0), _dm("full_pers_36lib_point").mean(0)),
                "hybrid_minus_full36": paired_bootstrap_ci(_dm("hybrid_pers_dec_univ_pose").mean(0), _dm("full_pers_36lib_point").mean(0)),
                "b2_minus_full36": paired_bootstrap_ci(_dm("train_portfolio_b2_routed").mean(0), _dm("full_pers_36lib_point").mean(0)),
            }
            # 4-way decomposition averaged across 5 probe draws (sum of episodes across 5 draws / 5)
            d4_draws = [_score_4way_decomposition(acc["universal_cem"]["cost"][r][idxs], acc["universal_cem"]["insp"][r][idxs], acc["full_pers_36lib_point"]["cost"][r][idxs], acc["full_pers_36lib_point"]["insp"][r][idxs]) for r in range(len(draws))]
            mc["_decomp_4way_univ_vs_full36_5draw_mean"] = {
                k: {sk: round(float(np.mean([dd[k][sk] for dd in d4_draws])), 4) for sk in d4_draws[0][k]}
                for k in d4_draws[0]
            }
            res_c[cname] = mc
        return {"pool": pool_tag, "K": K_val, "n_probe_draws": len(draws), "cohorts": res_c}

    mod3_summary = {
        "K=4_deploy_mixed": _run_module3_for_k(4, pool_deploy_mixed, "deploy_mixed"),
        "K=8_deploy_mixed": _run_module3_for_k(8, pool_deploy_mixed, "deploy_mixed"),
        "K=16_deploy_mixed": _run_module3_for_k(16, pool_deploy_mixed, "deploy_mixed"),
        "K=16_broad_dopt_rep0": _run_module3_for_k(16, pool_broad, "broad_pool", use_dopt_rep0=True),
    }
    for key_m3 in ("K=16_deploy_mixed", "K=16_broad_dopt_rep0"):
        for cn in ("natural_9", "controlled_cross_modality_4"):
            c_m3 = mod3_summary[key_m3]["cohorts"][cn]
            print(
                f"  [Mod3 {key_m3:20s} | {cn:27s}] "
                f"Univ=${c_m3['universal_cem']['amortized_N100']:.3f} | TrustGate=${c_m3['trust_gate_1bit_deploy']['amortized_N100']:.3f} | "
                f"ScVeto=${c_m3['scene_veto_over_univ']['amortized_N100']:.3f} | Hybrid=${c_m3['hybrid_pers_dec_univ_pose']['amortized_N100']:.3f} | "
                f"TrB2=${c_m3['train_portfolio_b2_routed']['amortized_N100']:.3f} | Full36=${c_m3['full_pers_36lib_point']['amortized_N100']:.3f}",
                flush=True,
            )

    # ── MODULE 4: Representation & Probe-Distribution Bottleneck Diagnostic (M1..M5) ────────────
    print("\n[Module 4] Training train-only representations (M1..M5) & running K in {0,4,8,16,32} x 2 probe pools x 5 draws...", flush=True)
    # 4A. Re-render the 1,400 train_meta_rollouts layouts (takes ~7s!) so M4 visual bottleneck trains STRICTLY on train data!
    N_TR = len(tr_phys)
    tr_clean_104 = np.zeros((N_TR, 2, 104, 104, 3), dtype=np.uint8)
    for i in range(N_TR):
        ce = train_data["cam_eye"][i]
        rad = float(np.linalg.norm(ce))
        az = math.atan2(float(ce[1]), float(ce[0]))
        el = math.asin(max(-0.99, min(0.99, float(ce[2]) / max(1e-6, rad))))
        cam = CameraSpec(azimuth=az, elevation=el, radius=rad)
        fxy = (float(train_data["frag_xy"][i, 0]), float(train_data["frag_xy"][i, 1]))
        fyaw = float(train_data["frag_yaw"][i])
        lpos = tuple(float(x) for x in train_data["light_pos"][i])
        obs_l = []
        for k in range(MAX_OBSTACLES):
            if train_data["obs_mask"][i, k] > 0.5:
                obs_l.append(MetaObstacle(
                    float(train_data["obs_xy"][i, k, 0]), float(train_data["obs_xy"][i, k, 1]),
                    float(train_data["obs_dims"][i, k, 0]), float(train_data["obs_dims"][i, k, 1]), float(train_data["obs_dims"][i, k, 2]),
                    bool(train_data["obs_red"][i, k] > 0.5),
                ))
        for st in (0, 1):
            bench.set_scene(cam, fxy, fyaw, obs_l, lpos, status=st, cast_shadows=True)
            tr_clean_104[i, st] = crop_connector_roi(bench.render(rng=None), cam, fxy, crop_px=104, out_px=104)

    tr_pose = build_pose_feature_matrix(
        train_data["frag_xy"], train_data["frag_yaw"], train_data["obs_xy"],
        train_data["obs_dims"], train_data["obs_mask"], train_data["obs_red"],
        train_data["cam_eye"], train_data["light_pos"],
    )

    # Extract frozen NON-OVERLAPPING visual features (`resnet18` & `shufflenet_v2_x1_0`) on train, broad pool, deploy pool, and 60x36 eval!
    def _resize_104_to_160_clean(arr_104: np.ndarray) -> np.ndarray:
        flat = arr_104.reshape(-1, 104, 104, 3)
        out = np.empty((len(flat), 160, 160, 3), dtype=np.uint8)
        for idx_c in range(len(flat)):
            out[idx_c] = np.asarray(Image.fromarray(flat[idx_c]).resize((160, 160), Image.BILINEAR), dtype=np.uint8)
        return out

    def _pair_vis_vec(emb_flat: np.ndarray, shape_prefix: tuple[int, ...]) -> np.ndarray:
        e = emb_flat.reshape(*shape_prefix, 2, -1)
        return np.concatenate([e[..., 0, :], e[..., 1, :], np.abs(e[..., 1, :] - e[..., 0, :])], axis=-1).astype(np.float32)

    tr_160 = _resize_104_to_160_clean(tr_clean_104)
    br_160 = _resize_104_to_160_clean(pool_broad["clean_104"])
    dp_160 = _resize_104_to_160_clean(pool_deploy_mixed["clean_104"])
    ev_160 = _resize_104_to_160_clean(clean36_104)

    vis_feats = {}
    for arch_v in ("resnet18", "shufflenet_v2_x1_0"):
        vis_feats[arch_v] = {
            "tr": _pair_vis_vec(extract_frozen_visual_backbone_feats(tr_160, arch_v, device), (N_TR,)),
            "broad": _pair_vis_vec(extract_frozen_visual_backbone_feats(br_160, arch_v, device), (P_POOL,)),
            "deploy": _pair_vis_vec(extract_frozen_visual_backbone_feats(dp_160, arch_v, device), (P_POOL,)),
            "eval": _pair_vis_vec(extract_frozen_visual_backbone_feats(ev_160, arch_v, device), (N_SCENES, B_VIABLE)),
        }
        print(f"  Extracted frozen non-overlapping {arch_v} visual embeddings: dim={vis_feats[arch_v]['tr'].shape[-1]}", flush=True)

    # Fit train-only representation trunks (STRICTLY on 1,400 train rollouts x 7 train inspectors!)
    # M2: Nonlinear MLP on 12 physics features
    m2_net, m2_mu, m2_sd = train_multitask_trunk(tr_phys, tr_reps, device, hid_dim=48, out_dim=16, epochs=280, seed=1729, dropout=0.15, wd=1e-2)
    z_m2 = {
        "tr": transform_trunk(m2_net, tr_phys, m2_mu, m2_sd, device),
        "broad": transform_trunk(m2_net, pool_broad["phys"], m2_mu, m2_sd, device),
        "deploy": transform_trunk(m2_net, pool_deploy_mixed["phys"], m2_mu, m2_sd, device),
        "eval": transform_trunk(m2_net, lib36_phys, m2_mu, m2_sd, device),
    }

    # M4 (ResNet-18 & ShuffleNetV2): Train-only supervised visual bottleneck (16-dim) from frozen counterfactual embeddings
    m4_r18_net, m4_r18_mu, m4_r18_sd = train_multitask_trunk(vis_feats["resnet18"]["tr"], tr_reps, device, hid_dim=96, out_dim=16, epochs=220, seed=1729, dropout=0.30, wd=3e-2)
    z_m4_r18 = {k: transform_trunk(m4_r18_net, vis_feats["resnet18"][k], m4_r18_mu, m4_r18_sd, device) for k in ("tr", "broad", "deploy", "eval")}
    z_m4_r18_plus = {k: np.concatenate([z_m4_r18[k][..., :-1], (tr_phys if k == "tr" else (pool_broad["phys"] if k == "broad" else (pool_deploy_mixed["phys"] if k == "deploy" else lib36_phys)))], axis=-1) for k in ("tr", "broad", "deploy", "eval")}

    m4_shuf_net, m4_shuf_mu, m4_shuf_sd = train_multitask_trunk(vis_feats["shufflenet_v2_x1_0"]["tr"], tr_reps, device, hid_dim=96, out_dim=16, epochs=220, seed=1730, dropout=0.30, wd=3e-2)
    z_m4_shuf = {k: transform_trunk(m4_shuf_net, vis_feats["shufflenet_v2_x1_0"][k], m4_shuf_mu, m4_shuf_sd, device) for k in ("tr", "broad", "deploy", "eval")}
    z_m4_shuf_plus = {k: np.concatenate([z_m4_shuf[k][..., :-1], (tr_phys if k == "tr" else (pool_broad["phys"] if k == "broad" else (pool_deploy_mixed["phys"] if k == "deploy" else lib36_phys)))], axis=-1) for k in ("tr", "broad", "deploy", "eval")}

    # M4-PCA sanity check: pure unsupervised PCA-16 of ResNet-18 embeddings (zero label supervision in bottleneck!)
    v_mu = vis_feats["resnet18"]["tr"].mean(0, keepdims=True).astype(np.float32)
    v_tr_c = vis_feats["resnet18"]["tr"] - v_mu
    _, _, vt = np.linalg.svd(v_tr_c, full_matrices=False)
    pca_W = vt[:16].T.astype(np.float32)
    z_m4_pca_std = np.maximum(1e-4, (v_tr_c @ pca_W).std(0, keepdims=True)).astype(np.float32)
    z_m4_pca = {}
    for k in ("tr", "broad", "deploy", "eval"):
        vp = ((vis_feats["resnet18"][k] - v_mu) @ pca_W) / z_m4_pca_std
        phys_k = tr_phys if k == "tr" else (pool_broad["phys"] if k == "broad" else (pool_deploy_mixed["phys"] if k == "deploy" else lib36_phys))
        z_m4_pca[k] = np.concatenate([vp, phys_k], axis=-1).astype(np.float32)

    # M5: Compact Prospective Action-Conditioned Latent World Model (predicting M4-ResNet18 16-dim bottleneck WITHOUT test rendering!)
    # Input = (SE(3)-relative pose features + 12 physics features) -> z_hat_vis (16-dim)
    m5_in_tr = np.concatenate([tr_pose, tr_phys], axis=-1)
    m5_in_br = np.concatenate([pool_broad["pose"], pool_broad["phys"]], axis=-1)
    m5_in_dp = np.concatenate([pool_deploy_mixed["pose"], pool_deploy_mixed["phys"]], axis=-1)
    m5_in_ev = np.concatenate([lib36_pose, lib36_phys], axis=-1)
    m5_net, m5_mu, m5_sd = train_latent_world_model_m5(m5_in_tr, z_m4_r18["tr"][:, :-1], device, epochs=320, seed=1729)

    @torch.no_grad()
    def _pred_m5(X_in: np.ndarray, phys_in: np.ndarray) -> np.ndarray:
        Xn = ((X_in.reshape(-1, X_in.shape[-1]) - m5_mu) / m5_sd).astype(np.float32)
        zh = m5_net(torch.from_numpy(Xn).to(device)).cpu().numpy().reshape(*X_in.shape[:-1], -1)
        return np.concatenate([zh, phys_in], axis=-1).astype(np.float32)

    z_m5_plus = {
        "tr": _pred_m5(m5_in_tr, tr_phys),
        "broad": _pred_m5(m5_in_br, pool_broad["phys"]),
        "deploy": _pred_m5(m5_in_dp, pool_deploy_mixed["phys"]),
        "eval": _pred_m5(m5_in_ev, lib36_phys),
    }
    # Measure M5's latent prediction R^2 on the 60x36 eval renders!
    z_true_ev = z_m4_r18["eval"][..., :-1].reshape(-1, 16)
    z_hat_ev = z_m5_plus["eval"][..., :16].reshape(-1, 16)
    m5_r2 = float(1.0 - ((z_true_ev - z_hat_ev) ** 2).sum() / max(1e-8, ((z_true_ev - z_true_ev.mean(0, keepdims=True)) ** 2).sum()))
    print(f"  [M5 Latent World Model] Prospective R^2 predicting M4-ResNet18 future visual bottleneck on 60x36 unseen eval layouts: R^2 = {m5_r2:.4f}", flush=True)

    # Precompute M3 prototype logits (both Linear-12 prototypes and Nonlinear-M2 prototypes!)
    m3_lin_proto = {"broad": np.zeros((7, P_POOL, 2)), "deploy": np.zeros((7, P_POOL, 2)), "eval": np.zeros((7, N_SCENES * B_VIABLE, 2))}
    for m, thd in enumerate(train_indiv_heads):
        for pk, pmat in (("broad", pool_broad["phys"]), ("deploy", pool_deploy_mixed["phys"]), ("eval", lib36_phys.reshape(-1, 12))):
            m3_lin_proto[pk][m, :, 0] = pmat.astype(np.float64) @ thd["w0"]
            m3_lin_proto[pk][m, :, 1] = pmat.astype(np.float64) @ thd["w1"]

    @torch.no_grad()
    def _m2_proto_logits(X: np.ndarray) -> np.ndarray:
        Xn = ((X.reshape(-1, X.shape[-1]) - m2_mu) / m2_sd).astype(np.float32)
        lg = m2_net(torch.from_numpy(Xn).to(device)).cpu().numpy()  # (N, 14) -> (7, N, 2)
        return np.stack([lg[:, :7].T, lg[:, 7:].T], axis=-1)

    m3_nl_proto = {
        "broad": _m2_proto_logits(pool_broad["phys"]),
        "deploy": _m2_proto_logits(pool_deploy_mixed["phys"]),
        "eval": _m2_proto_logits(lib36_phys),
    }

    # Independent privileged P reference per inspector & scene (selected on `sel_c36`, scored on `ev_c36` — NO same-draw optimism!)
    p_ref_idx = sel_c36.argmin(2)  # (13, 60)
    p_ref_eval = ev_c36[ii_all, jj_all, p_ref_idx]  # (13, 60)

    feat_models = {
        "M1_linear_phys12": {"tr": tr_phys, "broad": pool_broad["phys"], "deploy": pool_deploy_mixed["phys"], "eval": lib36_phys},
        "M2_nonlinear_mlp_phys12": z_m2,
        "M4_vis_resnet18_only": z_m4_r18,
        "M4_vis_resnet18_plus_phys": z_m4_r18_plus,
        "M4_vis_shufflenet_plus_phys": z_m4_shuf_plus,
        "M4_vis_pca16_plus_phys": z_m4_pca,
        "M5_prospective_latent_wm_plus_phys": z_m5_plus,
    }

    def _eval_rep_predictions(p0_all: np.ndarray, p1_all: np.ndarray, k_val: int) -> dict:
        """Evaluate (13, 60, 36) predicted probabilities on all metrics & cohorts."""
        pred_c = lib36_motion[None, :, :] + C_CHECK + (1.0 - PI_JAM) * (1.0 - p0_all) * C_REWORK + PI_JAM * p1_all * C_DEFECT
        p0_true = 1.0 - ev_fr36[:, :, :B_VIABLE]
        p1_true = ev_mj36[:, :, :B_VIABLE]
        brier_mat = 0.5 * ((p0_all - p0_true) ** 2 + (p1_all - p1_true) ** 2)  # (13, 60, 36)
        eps = 1e-6
        nll_mat = -0.5 * (
            p0_true * np.log(np.clip(p0_all, eps, 1 - eps)) + (1 - p0_true) * np.log(np.clip(1 - p0_all, eps, 1 - eps))
            + p1_true * np.log(np.clip(p1_all, eps, 1 - eps)) + (1 - p1_true) * np.log(np.clip(1 - p1_all, eps, 1 - eps))
        )
        best_a = pred_c.argmin(2)  # (13, 60)
        best_pred = pred_c[ii_all, jj_all, best_a]
        esc_mask = best_pred >= C_LOCK
        chosen_k = np.where(esc_mask, B_VIABLE, best_a)
        real_c = ev_c36[ii_all, jj_all, chosen_k]
        real_mj = ev_mj36[ii_all, jj_all, chosen_k]
        real_fr = ev_fr36[ii_all, jj_all, chosen_k]
        insp_m = (chosen_k != B_VIABLE)

        # True best non-clamp action on independent eval
        true_best_a = sel_c36[:, :, :B_VIABLE].argmin(2)
        true_best_ev = ev_c36[ii_all, jj_all, true_best_a]
        chosen_noesc_ev = ev_c36[ii_all, jj_all, best_a]

        out = {}
        for cname, idxs in cohorts.items():
            ranks = [_spearman(pred_c[si, j], ev_c36[si, j, :B_VIABLE]) for si in idxs for j in range(N_SCENES)]
            top1 = float((best_a[idxs] == true_best_a[idxs]).mean())
            w10 = float((chosen_noesc_ev[idxs] <= true_best_ev[idxs] + 0.10).mean())
            reg_indep_p = float((real_c[idxs] - p_ref_eval[idxs]).mean())
            s_pol = _summarize_policy_matrix(real_c, real_mj, real_fr, insp_m, idxs, k_val)
            d4 = _score_4way_decomposition(u_cost_all[idxs], u_insp_all[idxs], real_c[idxs], insp_m[idxs])
            out[cname] = {
                **s_pol,
                "channel_brier": round(float(brier_mat[idxs].mean()), 5),
                "channel_nll": round(float(nll_mat[idxs].mean()), 5),
                "spearman_rank": round(float(np.mean(ranks)), 4),
                "top1_vs_indep_best_pct": round(100.0 * top1, 2),
                "within_10c_vs_indep_best_pct": round(100.0 * w10, 2),
                "regret_vs_indep_P_usd": round(reg_indep_p, 4),
                "both_inspect_contrib_vs_univ": d4["both_inspect"]["contrib_usd"],
                "univ_only_contrib_vs_univ": d4["only_univ_inspects"]["contrib_usd"],
            }
        return out

    K_MOD4 = (0, 4, 8, 16, 32)
    mod4_summary = {"m5_latent_r2_eval": round(m5_r2, 4), "by_pool": {}}

    for pool_key, pool_obj in (("broad_dopt", pool_broad), ("deploy_mixed", pool_deploy_mixed)):
        pool_res = {}
        for mname in (*feat_models.keys(), "M3_proto_linear", "M3_proto_nonlinear"):
            m_res = {}
            for K_val in K_MOD4:
                if K_val == 0:
                    draws = [np.zeros((0,), dtype=int)]
                elif pool_key == "broad_dopt":
                    # Rep 0 = D-optimal on broad pool; reps 1..4 = independent subsets!
                    draws = [select_d_optimal_probes(pool_obj["phys"], K_val, reg=0.5)] + list(cal_draws[K_val][1:])
                else:
                    draws = list(cal_draws[K_val])

                draw_outs = []
                for pidx in draws:
                    p0_all = np.zeros((len(DEV_SPECS), N_SCENES, B_VIABLE), dtype=np.float64)
                    p1_all = np.zeros((len(DEV_SPECS), N_SCENES, B_VIABLE), dtype=np.float64)
                    if mname in feat_models:
                        fm = feat_models[mname]
                        pk_f = "broad" if pool_key == "broad_dopt" else "deploy"
                        ck = f"p1a5_m4_{mname}"
                        for si in range(len(DEV_SPECS)):
                            hd = fit_laplace_binary_heads(fm["tr"], tr_reps, fm[pk_f][pidx], pool_obj["reps"][si, pidx], l2_prior=0.6, prior_cache=prior_cache, cache_key=ck)
                            ev_f = fm["eval"].astype(np.float64)
                            p0_all[si] = 1.0 / (1.0 + np.exp(-np.clip(ev_f @ hd["w0"], -25, 25)))
                            p1_all[si] = 1.0 / (1.0 + np.exp(-np.clip(ev_f @ hd["w1"], -25, 25)))
                    else:
                        proto = m3_lin_proto if mname == "M3_proto_linear" else m3_nl_proto
                        pk_f = "broad" if pool_key == "broad_dopt" else "deploy"
                        for si in range(len(DEV_SPECS)):
                            p0_e, p1_e = fit_prototype_hierarchical(proto[pk_f][:, pidx, :], pool_obj["reps"][si, pidx], proto["eval"], l2_bias=0.5)
                            p0_all[si] = p0_e.reshape(N_SCENES, B_VIABLE)
                            p1_all[si] = p1_e.reshape(N_SCENES, B_VIABLE)
                    draw_outs.append(_eval_rep_predictions(p0_all, p1_all, K_val))

                # Average across probe draws
                m_res[f"K={K_val}"] = {
                    cn: {mk: round(float(np.mean([do[cn][mk] for do in draw_outs])), 5 if "brier" in mk or "nll" in mk else 4) for mk in draw_outs[0][cn]}
                    for cn in cohorts
                }
            pool_res[mname] = m_res
        mod4_summary["by_pool"][pool_key] = pool_res

    # Print crisp K=16 Module 4 summary across all models!
    for pk in ("broad_dopt", "deploy_mixed"):
        print(f"\n  [Mod4 K=16 | {pk}]", flush=True)
        for mname, mres in mod4_summary["by_pool"][pk].items():
            n9 = mres["K=16"]["natural_9"]
            c4 = mres["K=16"]["controlled_cross_modality_4"]
            print(
                f"    {mname:34s} | Nat9: raw=${n9['raw_cost']:.3f} N100=${n9['amortized_N100']:.3f} brier={n9['channel_brier']:.4f} rho={n9['spearman_rank']:.3f} regP=${n9['regret_vs_indep_P_usd']:.3f} bothI={n9['both_inspect_contrib_vs_univ']:+.3f} "
                f"| Ctrl4: raw=${c4['raw_cost']:.3f} N100=${c4['amortized_N100']:.3f} brier={c4['channel_brier']:.4f} rho={c4['spearman_rank']:.3f} regP=${c4['regret_vs_indep_P_usd']:.3f}",
                flush=True,
            )

    peak_vram_mib = round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 1) if device.type == "cuda" else 0.0
    summary = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_pytorch_cuda_mib": peak_vram_mib,
        "scene_range": "600000..600059",
        "broad_probe_range": "610000..610063",
        "deploy_probe_range": "620000..620063",
        "R_sel": R_SEL,
        "R_eval": R_EVAL,
        "module1_repaired_convergence": mod1_summary,
        "module2_expanded_viable_36": mod2_summary,
        "module3_personalization_decomposition": mod3_summary,
        "module4_representation_bottleneck": mod4_summary,
    }
    (OUT_DIR / "phase1a5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save lightweight probe & action metadata for zero-PyTorch independent verification!
    meta_pkg = {
        "inspectors": [{"name": sp.name, "family": sp.family, "group": sp.group, "arch": sp.arch, "seed_idx": sp.seed_idx} for sp in DEV_SPECS],
        "scene_ids": [600000 + i for i in range(N_SCENES)],
        "action_tags_scene0": [a["tag"] for a in libs36[0]],
        "pool_broad_reps": pool_broad["reps"].tolist(),
        "pool_deploy_univ_reps": pool_deploy_univ["reps"].tolist(),
        "pool_deploy_univ_motion": np.round(pool_deploy_univ["motion"], 6).tolist(),
        "pool_deploy_mixed_reps": pool_deploy_mixed["reps"].tolist(),
    }
    (OUT_DIR / "phase1a5_meta.json").write_text(json.dumps(meta_pkg), encoding="utf-8")

    code_files = (
        "selective_personalization/pricing.py",
        "selective_personalization/splits.py",
        "selective_personalization/phase1a5_experiment.py",
    )
    out_files = ("phase1a5_summary.json", "phase1a5_meta.json", "phase1a5_cache.npz")
    manifest = {
        "completed_utc": summary["completed_utc"],
        "code_sha256_lf": {f: hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in code_files},
        "output_sha256": {f: hashlib.sha256((OUT_DIR / f).read_bytes()).hexdigest() for f in out_files},
    }
    (OUT_DIR / "manifest_phase1a5.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE in {summary['elapsed_sec']}s | peak PyTorch CUDA={peak_vram_mib} MiB] Saved {OUT_DIR}", flush=True)
    bench.close()


if __name__ == "__main__":
    main()
