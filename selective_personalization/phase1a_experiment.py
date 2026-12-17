"""Phase 1A: Opportunity Ceiling vs. Deployable Matched Evaluation & Sample Complexity Analysis.

Strictly implements Phase 1A ONLY (NO Phase 1B premature architecture, NO U-Net, NO JEPA, NO 3DGS):
  - All 5 Foundation Repairs enforced:
      1. Stateless keyed RNG (`add_stateless_sensor_noise(stream, scene_id, status, rep_idx)`) —
         common noise across competing methods, independent streams for ('select', 'eval', 'confirm').
      2. Disjoint fresh development ranges (`600000..600059` eval scenes, `610000..610063` 64-probe pool).
      3. Exact axis-aligned feasibility (`margin=0.026 m` matching `env_meta_mj._non_overlap`), rejecting
         any infeasible candidate.
      4. Complete per-seed action records preserved (including full `obs_xy`, predictions, realized costs,
         confidences, visibilities); raw files SHA-256 hashed in `manifest_phase1a.json`.
      5. Centralized pi-normalized motion pricing (`selective_personalization/pricing.py`), zero double-counting.

  - Three cleanly separated parts:
      Part 1 (Privileged Opportunity-Ceiling Diagnostics):
        * Nested strictly feasible library: 24 distinct structured + 24 distinct random continuous actions/scene.
        * 5-policy ladder (U, V, G, B_2, B_3, P) + Always-Escalate + Clean-Front Heuristic + Priced Two-View.
        * Sampling-noise curve R_sel in {1, 2, 4, 8, 16} (disjoint reps) scored on independent R_eval = 16.
        * High-precision R = 64 and R = 128 convergence check on 15 scenes (600000..600014) across all 5 families.
        * Exact 9x9 Natural Inspector error-correlation matrix & effective sample size N_eff.
      Part 2 (Deployable Matched Learning Evaluation — K=0 and K=16, ZERO privileged test-inspector access):
        * Matched comparisons: Always-Escalate, Clean-Front, Priced Two-View, Universal-24Bank, Universal-CEM,
          Rich-24Bank, Rich-CEM, Rich-Laplace-CEM, Surrogate-CEM, Surrogate-Laplace-CEM, Surrogate-Adam,
          Surrogate-Laplace-Adam (individual surrogate seeds preserved!).
        * Nested candidate-budget & proposal-type isolation (B in {4, 8, 16, 24} structured, {32, 48} random,
          287 adaptive CEM) separating proposal expansion from adaptive CEM refinement.
        * Family-removal sensitivity & Natural-9 vs. Cross-Modality-4 separation + raw & amortized (N=10,25,100,1000).
      Part 3 (Sample Complexity & Transferable Representation Curves across K in {0, 2, 4, 8, 16, 32, 64}):
        * Report-channel Brier error, Spearman cost ranking, Top-1 / within-$0.10 preferred intervention ID,
          and downstream decision regret (with and without escalation).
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
    apply_fresh_sensor_optics,
    build_fresh_backbone,
)
from mujoco_afterimage.inspector_zoo import TAU_READABLE, preprocess_u8, train_or_load_zoo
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
from selective_personalization.phase0_audit import optimize_surrogate_cont_adam_batch_fixed
from selective_personalization.pricing import (
    C_CHECK,
    C_DEFECT,
    C_LOCK,
    C_MOVE,
    C_PROBE,
    C_REWORK,
    C_ROT,
    CLEARANCE_MARGIN,
    PI_JAM,
    add_stateless_sensor_noise,
    expected_post_cost_np,
    motion_cost_np,
    score_episode_components,
    verify_action_feasibility,
    wrap_angle_np,
)
from selective_personalization.splits import audit_all_seed_ranges

from PIL import Image

OUT_DIR = Path("docs/evidence/selective-personalization-p1a")
DEV_SPECS: list[FreshSpec] = [sp for sp in FRESH_SPECS if sp.group in ("natural", "controlled_in_basis")]  # 9 nat + 4 ctrl = 13!


def load_one_inspector(sp: FreshSpec, device: torch.device) -> nn.Module:
    net = build_fresh_backbone(sp.arch, pretrained=False).to(device)
    sd = torch.load(FRESH_INSP_DIR / f"{sp.name}.pt", map_location=device, weights_only=True)
    net.load_state_dict(sd["state_dict"])
    net.eval()
    return net


def resize_104_to_160_batch(noisy_104: np.ndarray) -> np.ndarray:
    """Resize (N, 104, 104, 3) uint8 crops to (N, 160, 160, 3) uint8 using exact PIL BILINEAR."""
    out = np.empty((len(noisy_104), 160, 160, 3), dtype=np.uint8)
    for idx_c in range(len(noisy_104)):
        out[idx_c] = np.asarray(Image.fromarray(noisy_104[idx_c]).resize((160, 160), Image.BILINEAR), dtype=np.uint8)
    return out


_IMAGENET_MEAN_CACHE: dict[torch.device, torch.Tensor] = {}
_IMAGENET_STD_CACHE: dict[torch.device, torch.Tensor] = {}
_GRAY_W_CACHE: dict[torch.device, torch.Tensor] = {}
_LDR_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_gpu_preproc_consts(device: torch.device):
    if device not in _IMAGENET_MEAN_CACHE:
        _IMAGENET_MEAN_CACHE[device] = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        _IMAGENET_STD_CACHE[device] = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        _GRAY_W_CACHE[device] = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32, device=device).view(1, 1, 1, 3)
        lut_np = np.clip(np.power(np.clip((np.arange(256, dtype=np.float32) - 56.0) / (255.0 - 56.0), 0.0, 1.0), 1.45) * 255.0, 0, 255).astype(np.uint8)
        _LDR_LUT_CACHE[device] = torch.from_numpy(lut_np).to(device)
    return _IMAGENET_MEAN_CACHE[device], _IMAGENET_STD_CACHE[device], _GRAY_W_CACHE[device], _LDR_LUT_CACHE[device]


@torch.no_grad()
def infer_crops_reps(
    net: nn.Module,
    spec: FreshSpec,
    crops_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Run frozen inspector on (N, 160, 160, 3) uint8 crops with exact GPU chunked optics & ImageNet normalization."""
    net.eval()
    mean, std, w_g, lut = _get_gpu_preproc_consts(device)
    mode = spec.sensor_mode
    probs_all = []
    for i in range(0, len(crops_u8), batch_size):
        xu = torch.from_numpy(crops_u8[i : i + batch_size]).to(device, non_blocking=True)
        if mode == "grayscale":
            g = (xu.float() * w_g).sum(dim=-1, keepdim=True).clamp(0, 255).to(torch.uint8)
            xu = g.expand(-1, -1, -1, 3)
        elif mode == "ldr_clip":
            xu = lut[xu.long()]
        elif mode != "rgb":
            raise ValueError(f"Unsupported dev sensor_mode: {mode}")
        xb = xu.permute(0, 3, 1, 2).float().div_(255.0).sub_(mean).div_(std)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            p = torch.softmax(net(xb).float(), dim=-1)
        probs_all.append(p.cpu().numpy())
    probs = np.concatenate(probs_all, axis=0)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    reps = np.where(conf >= TAU_READABLE, pred, 2).astype(np.int64)
    return probs, reps


def build_nested_feasible_library(sc: MetaScene, n_struct: int = 24, n_rand: int = 24) -> list[dict]:
    """Build EXACTLY (n_struct + n_rand = 48) DISTINCT, STRICTLY FEASIBLE (margin=0.026 m) physical actions.

    Prefix semantics (guaranteed valid & strictly unique on EVERY scene):
      idx 0: Nominal placement
      idx 1: Clean-Front Heuristic (0 deg facing camera, foreground + shadow + red-band cleared)
      idx 2: Side-Profile +85 deg (foreground cleared)
      idx 3: Oblique 45 deg (all cleared)
      idx 0..23: Structured geometry-informed library (nested B = 4, 8, 16, 24)
      idx 24..47: Random feasible continuous perturbations (nested B = 32, 48)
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

    rng = np.random.default_rng(int(hashlib.sha256(f"lib|{sc.scene_id}".encode()).hexdigest()[:8], 16))
    seen: set[tuple] = set()
    actions: list[dict] = []

    def _try_add(yaw: float, xy: np.ndarray, tag: str) -> bool:
        yw = float(wrap_angle_np(yaw))
        xy_p = project_feasible_meta((sc.frag_x, sc.frag_y), xy, dims, margin=CLEARANCE_MARGIN)
        # Strict verification matching env_meta_mj._non_overlap!
        if not verify_action_feasibility((sc.frag_x, sc.frag_y), xy_p, dims, margin=CLEARANCE_MARGIN, tol=1e-4)["feasible"]:
            return False
        key = (round(yw, 3), tuple(np.round(xy_p.ravel(), 3)))
        if key in seen:
            return False
        seen.add(key)
        mc = motion_cost_np(sc.frag_yaw, yw, init_xy, xy_p)
        actions.append({
            "use_clamp": False, "frag_yaw": yw, "obs_xy": xy_p, "motion_cost": mc, "tag": tag,
        })
        return True

    def _clear_xy(clear_fg: bool, clear_sh: bool, clear_bg: bool, side_sign: float = 1.0, mag: float = 0.19) -> np.ndarray:
        xy = init_xy.copy()
        if clear_fg and M >= 1:
            xy[0] = init_xy[0] + side_sign * mag * p_cam
        if clear_sh and M >= 2:
            xy[1] = init_xy[1] + side_sign * mag * p_lit
        if clear_bg and M >= 3:
            xy[2] = init_xy[2] - side_sign * mag * p_cam
        return xy

    # Priority 0..3: canonical fixed anchor actions
    _try_add(sc.frag_yaw, init_xy, "nominal")
    if len(actions) < 1:  # fallback if nominal failed margin
        _try_add(sc.frag_yaw, project_feasible_meta((sc.frag_x, sc.frag_y), init_xy, dims), "nominal_proj")
    for sgn in (1.0, -1.0):
        if _try_add(cam_dir, _clear_xy(True, True, True, sgn, 0.20), "clean_front"):
            break
    for sgn in (1.0, -1.0):
        if _try_add(cam_dir + math.radians(85.0), _clear_xy(True, False, False, sgn, 0.18), "profile_pos85"):
            break
    for sgn in (1.0, -1.0):
        if _try_add(cam_dir + math.radians(45.0), _clear_xy(True, True, True, sgn, 0.19), "oblique_45_all"):
            break

    # Fill remaining structured geometry-informed actions up to n_struct = 24
    struct_grid = [
        (cam_dir - math.radians(85.0), True, False, False, 1.0, 0.18, "profile_neg85"),
        (cam_dir, True, False, False, 1.0, 0.18, "front_fg"),
        (cam_dir, True, True, False, 1.0, 0.19, "front_fg_sh"),
        (cam_dir + math.radians(60.0), True, True, True, 1.0, 0.19, "oblique_60_all"),
        (cam_dir, True, False, True, 1.0, 0.19, "front_fg_bg"),
        (cam_dir + math.radians(25.0), True, True, True, -1.0, 0.20, "front25_all"),
        (cam_dir - math.radians(25.0), True, True, True, 1.0, 0.20, "frontm25_all"),
        (cam_dir + math.radians(85.0), True, True, True, -1.0, 0.19, "profile_pos85_all"),
        (cam_dir - math.radians(85.0), True, True, True, -1.0, 0.19, "profile_neg85_all"),
        (cam_dir + math.radians(45.0), True, False, False, -1.0, 0.17, "oblique_45_fg"),
        (cam_dir - math.radians(45.0), True, True, True, 1.0, 0.19, "oblique_m45_all"),
        (cam_dir + math.radians(60.0), True, False, False, -1.0, 0.17, "oblique_60_fg"),
        (cam_dir - math.radians(60.0), True, True, True, -1.0, 0.19, "oblique_m60_all"),
        (cam_dir + math.radians(15.0), True, True, False, -1.0, 0.18, "front15_fg_sh"),
        (cam_dir - math.radians(15.0), True, False, True, -1.0, 0.18, "frontm15_fg_bg"),
        (cam_dir + math.radians(75.0), True, False, False, 1.0, 0.17, "profile_75_fg"),
        (cam_dir - math.radians(75.0), True, False, False, -1.0, 0.17, "profile_m75_fg"),
        (cam_dir + math.radians(95.0), True, True, False, 1.0, 0.18, "profile_95_fg_sh"),
        (cam_dir - math.radians(95.0), True, True, False, -1.0, 0.18, "profile_m95_fg_sh"),
        (cam_dir + math.radians(30.0), True, False, False, 1.0, 0.15, "front30_fg"),
        (cam_dir - math.radians(30.0), True, False, False, -1.0, 0.15, "frontm30_fg"),
        (cam_dir, True, True, True, -1.0, 0.24, "front_wide_clear"),
        (cam_dir + math.radians(105.0), True, False, False, 1.0, 0.17, "profile_105_fg"),
        (cam_dir - math.radians(105.0), True, False, False, -1.0, 0.17, "profile_m105_fg"),
    ]
    for y_v, cf, cs, cb, sgn, mg, tg in struct_grid:
        if len(actions) >= n_struct:
            break
        _try_add(y_v, _clear_xy(cf, cs, cb, sgn, mg), tg)

    # Guarantee exact n_struct = 24 even on tight scenes
    tries = 0
    while len(actions) < n_struct and tries < 400:
        tries += 1
        y_v = cam_dir + math.radians(float(rng.choice([0, 15, -15, 30, -30, 45, -45, 60, -60, 85, -85])))
        xy_v = init_xy + rng.uniform(-0.20, 0.20, size=(M, 2))
        _try_add(y_v, xy_v, f"struct_pad_{tries}")
    assert len(actions) == n_struct, f"Scene {sc.scene_id} only produced {len(actions)}/{n_struct} distinct structured actions!"

    # Fill indices 24..47 with distinct random feasible continuous perturbations
    tries = 0
    while len(actions) < (n_struct + n_rand) and tries < 1000:
        tries += 1
        y_v = float(rng.uniform(-math.pi, math.pi))
        xy_v = init_xy + rng.normal(0.0, 0.11, size=(M, 2))
        _try_add(y_v, xy_v, f"rand_{len(actions)}")
    assert len(actions) == (n_struct + n_rand), f"Scene {sc.scene_id} only produced {len(actions)}/{n_struct+n_rand} distinct actions!"
    return actions


def build_fresh_probe_pool_64(bench: MetaMuJoCoBench, device: torch.device) -> dict:
    """Build 64 fresh calibration probe configurations from reserved range 610000..610063 (stateless eval!)."""
    P = 64
    rng = np.random.default_rng(6100001)
    angles_deg = [0, 15, 25, 35, 45, 60, 75, 85, 95, -85, -45, 180, 0, 85, 0, 85]
    modes = ["clear_all", "fg_block", "shadow_only", "red_bg_only"]
    raw_imgs, phys_vecs, vis_pads = [], [], []
    arr_fxy, arr_fyw, arr_oxy, arr_odim, arr_omsk, arr_ored, arr_ceye, arr_lpos = [], [], [], [], [], [], [], []

    for p in range(P):
        sc = sample_meta_scene(610000 + p, split="dev")
        eye = sc.cam.eye_pos()
        cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
        ang = angles_deg[p % len(angles_deg)]
        mode = modes[(p // len(angles_deg)) % len(modes)]
        fyaw = float(wrap_angle_np(cam_dir + math.radians(ang)))
        M = len(sc.obstacles)
        init_xy = np.array([[o.x, o.y] for o in sc.obstacles], dtype=np.float64)
        dims = np.array([[o.hx, o.hy, o.hz] for o in sc.obstacles], dtype=np.float64)
        d_cam = np.array([eye[0] - sc.frag_x, eye[1] - sc.frag_y]); d_cam /= np.linalg.norm(d_cam)
        p_cam = np.array([-d_cam[1], d_cam[0]])
        d_lit = np.array([sc.light_pos[0] - sc.frag_x, sc.light_pos[1] - sc.frag_y]); d_lit /= np.linalg.norm(d_lit)
        p_lit = np.array([-d_lit[1], d_lit[0]])

        xy = init_xy.copy()
        if mode == "clear_all":
            if M >= 1: xy[0] = init_xy[0] + 0.21 * p_cam
            if M >= 2: xy[1] = init_xy[1] + 0.21 * p_lit
            if M >= 3: xy[2] = init_xy[2] - 0.21 * p_cam
        elif mode == "shadow_only":
            if M >= 1: xy[0] = init_xy[0] + 0.21 * p_cam
            if M >= 3: xy[2] = init_xy[2] - 0.21 * p_cam
        elif mode == "red_bg_only":
            if M >= 1: xy[0] = init_xy[0] + 0.21 * p_cam
            if M >= 2: xy[1] = init_xy[1] + 0.21 * p_lit
        xy = project_feasible_meta((sc.frag_x, sc.frag_y), xy, dims, margin=CLEARANCE_MARGIN)
        obs_l = [MetaObstacle(float(xy[k, 0]), float(xy[k, 1]), sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band) for k in range(M)]

        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), fyaw, obs_l, sc.light_pos, status=0, cast_shadows=True)
        d0 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), fyaw, obs_l, sc.light_pos, status=0)
        c0_104 = crop_connector_roi(bench.render(rng=None), sc.cam, (sc.frag_x, sc.frag_y), crop_px=104, out_px=104)
        c0 = np.asarray(Image.fromarray(add_stateless_sensor_noise(c0_104, "probe", 610000 + p, 0, 0)).resize((160, 160), Image.BILINEAR), dtype=np.uint8)
        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), fyaw, obs_l, sc.light_pos, status=1, cast_shadows=True)
        d1 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), fyaw, obs_l, sc.light_pos, status=1)
        c1_104 = crop_connector_roi(bench.render(rng=None), sc.cam, (sc.frag_x, sc.frag_y), crop_px=104, out_px=104)
        c1 = np.asarray(Image.fromarray(add_stateless_sensor_noise(c1_104, "probe", 610000 + p, 1, 0)).resize((160, 160), Image.BILINEAR), dtype=np.uint8)

        raw_imgs.extend([c0, c1])
        phys_vecs.append(extract_rich_phys_vec(d0, d1))
        vis_pads.append([d0["vis_pad"], d1["vis_pad"]])

        oxy_pad = np.zeros((MAX_OBSTACLES, 2), dtype=np.float32); oxy_pad[:M] = xy
        odim_pad = np.zeros((MAX_OBSTACLES, 3), dtype=np.float32)
        omsk_pad = np.zeros((MAX_OBSTACLES,), dtype=np.float32)
        ored_pad = np.zeros((MAX_OBSTACLES,), dtype=np.float32)
        for k, ob in enumerate(sc.obstacles):
            odim_pad[k] = [ob.hx, ob.hy, ob.hz]; omsk_pad[k] = 1.0; ored_pad[k] = 1.0 if ob.has_red_band else 0.0
        arr_fxy.append([sc.frag_x, sc.frag_y]); arr_fyw.append(fyaw)
        arr_oxy.append(oxy_pad); arr_odim.append(odim_pad); arr_omsk.append(omsk_pad); arr_ored.append(ored_pad)
        arr_ceye.append(eye); arr_lpos.append(sc.light_pos)

    raw_arr = np.stack(raw_imgs, axis=0)
    reps_by_spec = {}
    for sp in DEV_SPECS:
        net = load_one_inspector(sp, device)
        _, reps = infer_crops_reps(net, sp, raw_arr, device)
        reps_by_spec[sp.name] = reps.reshape(P, 2)
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "phys_vecs": np.stack(phys_vecs, axis=0).astype(np.float32),
        "vis_pads": np.array(vis_pads, dtype=np.float32),
        "reps_by_spec": reps_by_spec,
        "arrays": {
            "frag_xy": np.array(arr_fxy, dtype=np.float32),
            "frag_yaw": np.array(arr_fyw, dtype=np.float32),
            "obs_xy": np.stack(arr_oxy, axis=0),
            "obs_dims": np.stack(arr_odim, axis=0),
            "obs_mask": np.stack(arr_omsk, axis=0),
            "obs_red": np.stack(arr_ored, axis=0),
            "cam_eye": np.array(arr_ceye, dtype=np.float32),
            "light_pos": np.array(arr_lpos, dtype=np.float32),
        },
    }


def optimize_cem_matched(
    bench: MetaMuJoCoBench | None,
    surr: SE3FactorSurrogate | None,
    sc: MetaScene,
    init_bank: list[dict],
    head: dict,
    rng: np.random.Generator,
    beta: float = 0.0,
    device: torch.device | None = None,
    n_init_rand: int = 72,
    n_iters: int = 3,
    n_pop: int = 64,
    n_elite: int = 12,
) -> dict:
    """Matched continuous CEM (24 + 72 + 3*64 = 288 evals/scene) supporting BOTH Exact-Ray AND Surrogate,
    AND BOTH point (beta=0) AND Laplace pessimistic (beta>0) heads, with strict margin=0.026 feasibility!
    """
    M = len(sc.obstacles)
    dims = np.array([[o.hx, o.hy, o.hz] for o in sc.obstacles], dtype=np.float64)
    init_xy = np.array([[o.x, o.y] for o in sc.obstacles], dtype=np.float64)
    w0 = np.asarray(head["w0"], dtype=np.float64)
    w1 = np.asarray(head["w1"], dtype=np.float64)
    S0 = np.asarray(head["S0"], dtype=np.float64)
    S1 = np.asarray(head["S1"], dtype=np.float64)

    def _score_batch(yaws: np.ndarray, xys: np.ndarray) -> np.ndarray:
        N = len(yaws)
        if surr is not None:
            assert device is not None
            oxy_p = np.zeros((N, MAX_OBSTACLES, 2), dtype=np.float32); oxy_p[:, :M] = xys
            odim_p = np.zeros((N, MAX_OBSTACLES, 3), dtype=np.float32)
            omsk_p = np.zeros((N, MAX_OBSTACLES), dtype=np.float32)
            ored_p = np.zeros((N, MAX_OBSTACLES), dtype=np.float32)
            for k, ob in enumerate(sc.obstacles):
                odim_p[:, k] = [ob.hx, ob.hy, ob.hz]; omsk_p[:, k] = 1.0; ored_p[:, k] = 1.0 if ob.has_red_band else 0.0
            with torch.no_grad():
                phi = surr.basis(
                    torch.tensor(np.tile([sc.frag_x, sc.frag_y], (N, 1)), dtype=torch.float32, device=device),
                    torch.tensor(yaws, dtype=torch.float32, device=device),
                    torch.from_numpy(oxy_p).to(device),
                    torch.from_numpy(odim_p).to(device),
                    torch.from_numpy(omsk_p).to(device),
                    torch.from_numpy(ored_p).to(device),
                    torch.tensor(np.tile(sc.cam.eye_pos(), (N, 1)), dtype=torch.float32, device=device),
                    torch.tensor(np.tile(sc.light_pos, (N, 1)), dtype=torch.float32, device=device),
                ).cpu().numpy().astype(np.float64)
        else:
            assert bench is not None
            phi = np.zeros((N, 12), dtype=np.float64)
            for i in range(N):
                obs_l = [MetaObstacle(float(xys[i, k, 0]), float(xys[i, k, 1]), sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band) for k in range(M)]
                bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(yaws[i]), obs_l, sc.light_pos, status=0, cast_shadows=True)
                d0 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(yaws[i]), obs_l, sc.light_pos, status=0)
                bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(yaws[i]), obs_l, sc.light_pos, status=1, cast_shadows=True)
                d1 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(yaws[i]), obs_l, sc.light_pos, status=1)
                phi[i] = extract_rich_phys_vec(d0, d1)

        z0 = phi @ w0
        z1 = phi @ w1
        if beta > 0.0:
            s0 = np.sqrt(np.clip(((phi @ S0) * phi).sum(axis=-1), 1e-8, None))
            s1 = np.sqrt(np.clip(((phi @ S1) * phi).sum(axis=-1), 1e-8, None))
            p0 = 1.0 / (1.0 + np.exp(-np.clip(z0 - beta * s0, -25.0, 25.0)))
            p1 = 1.0 / (1.0 + np.exp(-np.clip(z1 + beta * s1, -25.0, 25.0)))
        else:
            p0 = 1.0 / (1.0 + np.exp(-np.clip(z0, -25.0, 25.0)))
            p1 = 1.0 / (1.0 + np.exp(-np.clip(z1, -25.0, 25.0)))
        post = C_CHECK + (1.0 - PI_JAM) * (1.0 - p0) * C_REWORK + PI_JAM * p1 * C_DEFECT
        mcs = np.array([motion_cost_np(sc.frag_yaw, float(yaws[i]), init_xy, xys[i]) for i in range(N)], dtype=np.float64)
        # Strict rejection of any candidate failing exact axis-aligned clearance!
        feas_pen = np.array([
            0.0 if verify_action_feasibility((sc.frag_x, sc.frag_y), xys[i], dims, margin=CLEARANCE_MARGIN, tol=1e-4)["feasible"] else 1e6
            for i in range(N)
        ], dtype=np.float64)
        return mcs + post + feas_pen

    yaws_l = [float(c["frag_yaw"]) for c in init_bank]
    xys_l = [np.asarray(c["obs_xy"], dtype=np.float64) for c in init_bank]
    for _ in range(n_init_rand):
        base = init_bank[int(rng.integers(0, len(init_bank)))]
        y_n = float(wrap_angle_np(float(base["frag_yaw"]) + float(rng.normal(0.0, 0.35))))
        xy_n = project_feasible_meta((sc.frag_x, sc.frag_y), np.asarray(base["obs_xy"], dtype=np.float64) + rng.normal(0.0, 0.06, size=(M, 2)), dims, margin=CLEARANCE_MARGIN)
        yaws_l.append(y_n); xys_l.append(xy_n)

    yaws = np.array(yaws_l, dtype=np.float64)
    xys = np.stack(xys_l, axis=0)
    risks = _score_batch(yaws, xys)
    bi = int(np.argmin(risks))
    best_c, best_y, best_xy = float(risks[bi]), float(yaws[bi]), xys[bi].copy()

    for _ in range(n_iters):
        el_idx = np.argsort(risks)[:n_elite]
        el_y, el_xy = yaws[el_idx], xys[el_idx]
        my = math.atan2(float(np.mean(np.sin(el_y))), float(np.mean(np.cos(el_y))))
        sy = max(0.05, float(np.std([float(wrap_angle_np(float(y) - my)) for y in el_y])))
        mxy = el_xy.mean(axis=0)
        sxy = np.maximum(0.012, el_xy.std(axis=0))

        ny = np.array([float(wrap_angle_np(my + float(rng.normal(0.0, sy)))) for _ in range(n_pop)], dtype=np.float64)
        nxy = np.stack([project_feasible_meta((sc.frag_x, sc.frag_y), mxy + rng.normal(0.0, sxy), dims, margin=CLEARANCE_MARGIN) for _ in range(n_pop)], axis=0)
        nr = _score_batch(ny, nxy)
        yaws = np.concatenate([el_y, ny], axis=0)
        xys = np.concatenate([el_xy, nxy], axis=0)
        risks = np.concatenate([risks[el_idx], nr], axis=0)
        bi = int(np.argmin(risks))
        if float(risks[bi]) < best_c:
            best_c, best_y, best_xy = float(risks[bi]), float(yaws[bi]), xys[bi].copy()

    if C_LOCK <= best_c:
        return {"use_clamp": True, "frag_yaw": sc.frag_yaw, "obs_xy": init_xy, "motion_cost": 0.0, "pred_cost": C_LOCK}
    mc = motion_cost_np(sc.frag_yaw, best_y, init_xy, best_xy)
    return {"use_clamp": False, "frag_yaw": best_y, "obs_xy": best_xy, "motion_cost": mc, "pred_cost": best_c}


def eval_actions_stateless_multi_r(
    bench: MetaMuJoCoBench,
    net: nn.Module,
    spec: FreshSpec,
    scenes: list[MetaScene],
    acts: list[dict],
    device: torch.device,
    R_eval: int = 16,
    stream: str = "eval",
) -> list[dict]:
    """Evaluate chosen actions on R_eval independent stateless sensor noise draws (common noise across methods!)."""
    crops_all, map_idx = [], []
    for i, (sc, act) in enumerate(zip(scenes, acts)):
        if act["use_clamp"]:
            continue
        obs_l = [MetaObstacle(float(act["obs_xy"][k, 0]), float(act["obs_xy"][k, 1]), sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band) for k in range(len(sc.obstacles))]
        for st in (0, 1):
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(act["frag_yaw"]), obs_l, sc.light_pos, status=st, cast_shadows=True)
            clean_104 = crop_connector_roi(bench.render(rng=None), sc.cam, (sc.frag_x, sc.frag_y), crop_px=104, out_px=104)
            for rep in range(R_eval):
                noisy = add_stateless_sensor_noise(clean_104, stream, sc.scene_id, st, rep)
                crops_all.append(np.asarray(Image.fromarray(noisy).resize((160, 160), Image.BILINEAR), dtype=np.uint8))
        map_idx.append(i)

    reps_by_i = {}
    if crops_all:
        _, reps = infer_crops_reps(net, spec, np.stack(crops_all, axis=0), device, batch_size=128)
        reps = reps.reshape(len(map_idx), 2, R_eval)
        for j, idx in enumerate(map_idx):
            reps_by_i[idx] = reps[j]

    out = []
    for i, (sc, act) in enumerate(zip(scenes, acts)):
        dims = np.array([[o.hx, o.hy, o.hz] for o in sc.obstacles], dtype=np.float64)
        feas = verify_action_feasibility((sc.frag_x, sc.frag_y), np.asarray(act["obs_xy"]), dims, use_clamp=bool(act["use_clamp"]), margin=CLEARANCE_MARGIN, tol=1e-4)
        if act["use_clamp"]:
            p_def_r, p_mj_r, p_fr_r = 0.0, 0.0, 0.0
            tot_c = C_LOCK; mot_c = 0.0; chk_c = 0.0; esc_c = C_LOCK; rew_c = 0.0; def_c = 0.0
        else:
            r0s = reps_by_i[i][0]
            r1s = reps_by_i[i][1]
            p_mj_r = float((r1s == 0).mean())
            p_fr_r = float((r0s != 0).mean())
            p_def_r = PI_JAM * p_mj_r
            mot_c = float(act["motion_cost"])
            chk_c = C_CHECK
            esc_c = 0.0
            rew_c = (1.0 - PI_JAM) * p_fr_r * C_REWORK
            def_c = p_def_r * C_DEFECT
            tot_c = mot_c + chk_c + rew_c + def_c
        out.append({
            "scene_id": sc.scene_id,
            "use_clamp": bool(act["use_clamp"]),
            "frag_yaw": round(float(act["frag_yaw"]), 5),
            "obs_xy": np.round(np.asarray(act["obs_xy"], dtype=np.float64), 5).tolist(),
            "feasible": bool(feas["feasible"]),
            "pred_cost": round(float(act.get("pred_cost", tot_c)), 4),
            "total_cost": round(tot_c, 4),
            "motion_cost": round(mot_c, 4),
            "check_cost": round(chk_c, 4),
            "escalation_cost": round(esc_c, 4),
            "expected_rework_cost": round(rew_c, 4),
            "expected_defect_cost": round(def_c, 4),
            "expected_shipped_defect": round(p_def_r, 5),
            "cond_missed_jam": round(p_mj_r, 5),
            "false_rework": round(p_fr_r, 5),
            "escalated": 1 if act["use_clamp"] else 0,
            "inspected": 0 if act["use_clamp"] else 1,
        })
    return out


def aggregate_records(nested_rows: list[list[dict]], k_probes: int = 0) -> dict:
    flat = [r for sub in nested_rows for r in sub]
    n = len(flat)
    insp = [r for r in flat if r["inspected"] == 1]
    n_insp = len(insp)
    mean_tot = float(np.mean([r["total_cost"] for r in flat]))
    mean_pred = float(np.mean([r["pred_cost"] for r in flat]))
    probe_usd = k_probes * C_PROBE
    return {
        "n_trials": n,
        "mean_total_cost": round(mean_tot, 4),
        "mean_pred_cost": round(mean_pred, 4),
        "selection_optimism": round(mean_tot - mean_pred, 4),
        "amortized_N10": round(mean_tot + probe_usd / 10.0, 4),
        "amortized_N25": round(mean_tot + probe_usd / 25.0, 4),
        "amortized_N100": round(mean_tot + probe_usd / 100.0, 4),
        "amortized_N1000": round(mean_tot + probe_usd / 1000.0, 4),
        "mean_motion_cost": round(float(np.mean([r["motion_cost"] for r in flat])), 4),
        "mean_escalation_cost": round(float(np.mean([r["escalation_cost"] for r in flat])), 4),
        "mean_rework_cost": round(float(np.mean([r["expected_rework_cost"] for r in flat])), 4),
        "mean_defect_cost": round(float(np.mean([r["expected_defect_cost"] for r in flat])), 4),
        "expected_shipped_defect_pct": round(100.0 * float(np.mean([r["expected_shipped_defect"] for r in flat])), 3),
        "cond_missed_jam_pct": round(100.0 * float(np.mean([r["cond_missed_jam"] for r in insp])), 3) if n_insp else 0.0,
        "false_rework_pct": round(100.0 * float(np.mean([r["false_rework"] for r in insp])), 3) if n_insp else 0.0,
        "inspection_coverage_pct": round(100.0 * n_insp / max(1, n), 2),
        "escalation_pct": round(100.0 * (n - n_insp) / max(1, n), 2),
        "feasible_pct": round(100.0 * sum(1 for r in flat if r["feasible"]) / max(1, n), 2),
    }


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean(); ry -= ry.mean()
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float((rx @ ry) / den) if den > 1e-9 else 0.0


def run_privileged_5policy_ladder(sel_c: np.ndarray, ev_c: np.ndarray, ev_mj: np.ndarray) -> dict:
    """Compute U, V, G, B_2, B_3, P on (N_insp, N_scenes, B+1) cost matrices (last idx = Always-Escalate)."""
    n_i, n_s, B1 = sel_c.shape
    B = B1 - 1
    ii = np.arange(n_i)[:, None]
    jj = np.arange(n_s)[None, :]

    u = sel_c.mean(0).argmin(1)
    v = np.where(sel_c[ii, jj, u] < C_LOCK, u, B)
    capped = np.minimum(sel_c[:, :, :B], C_LOCK)
    shared = capped.mean(0).argmin(1)
    g = np.where(sel_c[ii, jj, shared] < C_LOCK, shared, B)

    # B_2: exact optimal 2-layout menu
    left, right = np.array(list(itertools.combinations(range(B), 2))).T
    pair = np.minimum(capped[:, :, left], capped[:, :, right]).mean(0).argmin(1)
    a2, b2 = left[pair], right[pair]
    best2 = np.where(sel_c[ii, jj, a2] <= sel_c[ii, jj, b2], a2, b2)
    m2 = np.where(sel_c[ii, jj, best2] < C_LOCK, best2, B)

    # B_3: greedy + local-swap 3-layout menu (exact over B <= 24 is 2024 triples -> super fast!)
    triples = np.array(list(itertools.combinations(range(B), 3)))
    c_t = np.minimum(np.minimum(capped[:, :, triples[:, 0]], capped[:, :, triples[:, 1]]), capped[:, :, triples[:, 2]]).mean(0)
    t_best = c_t.argmin(1)
    t_idx = triples[t_best]  # (n_s, 3)
    # Pick best among the 3 per inspector
    sel3 = np.stack([sel_c[ii, jj, t_idx[:, 0]], sel_c[ii, jj, t_idx[:, 1]], sel_c[ii, jj, t_idx[:, 2]]], axis=-1)
    w3 = sel3.argmin(-1)
    best3 = t_idx[jj, w3]
    m3 = np.where(sel_c[ii, jj, best3] < C_LOCK, best3, B)

    p = sel_c.argmin(2)

    out = {}
    for name, k_raw in (("U_universal", u), ("V_frozen_U_veto", v), ("G_reselect_shared_veto", g), ("B2_two_menu_veto", m2), ("B3_three_menu_veto", m3), ("P_full_personalized", p)):
        k = np.broadcast_to(k_raw, (n_i, n_s))
        sel_val = float(sel_c[ii, jj, k].mean())
        ev_val = float(ev_c[ii, jj, k].mean())
        insp_mask = (k != B)
        ship_def = float(PI_JAM * np.where(insp_mask, ev_mj[ii, jj, k], 0.0).mean())
        cond_mj = float(ev_mj[ii, jj, k][insp_mask].mean()) if insp_mask.any() else 0.0
        out[name] = {
            "select_cost": round(sel_val, 4),
            "eval_cost": round(ev_val, 4),
            "selection_optimism": round(ev_val - sel_val, 4),
            "expected_shipped_defect_pct": round(100.0 * ship_def, 3),
            "cond_missed_jam_pct": round(100.0 * cond_mj, 3),
            "inspection_coverage_pct": round(100.0 * float(insp_mask.mean()), 2),
        }
    # Paired scene CIs on eval_cost
    out["_ci95_eval"] = {
        "U_minus_V": paired_bootstrap_ci(ev_c[ii, jj, u].mean(0), ev_c[ii, jj, v].mean(0)),
        "V_minus_G": paired_bootstrap_ci(ev_c[ii, jj, v].mean(0), ev_c[ii, jj, g].mean(0)),
        "G_minus_B2": paired_bootstrap_ci(ev_c[ii, jj, g].mean(0), ev_c[ii, jj, m2].mean(0)),
        "G_minus_P": paired_bootstrap_ci(ev_c[ii, jj, g].mean(0), ev_c[ii, jj, p].mean(0)),
        "B2_minus_P": paired_bootstrap_ci(ev_c[ii, jj, m2].mean(0), ev_c[ii, jj, p].mean(0)),
    }
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(f"=== Phase 1A: Opportunity Diagnostics, Deployable Matched Eval & Sample Complexity on {device} ===", flush=True)

    seed_audit = audit_all_seed_ranges()
    assert seed_audit["zero_collisions"], "Seed range collision detected!"

    # Load frozen train rollouts & 3 frozen surrogates (strictly from original 7 training inspectors!)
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

    # Fresh 64-probe pool (610000..610063)
    print("\n[Stage 0] Building fresh 64-probe calibration pool (610000..610063)...", flush=True)
    probe64 = build_fresh_probe_pool_64(bench, device)
    pp64_t = {k: torch.from_numpy(probe64["arrays"][k]).to(device) for k in keys}
    with torch.no_grad():
        phi_pp64_surr = [sm.basis(*(pp64_t[k] for k in keys)).cpu().numpy() for sm in surr_models]

    # Fresh 60 opposite-hemisphere dev scenes (600000..600059) + 48 strictly feasible distinct actions/scene
    N_SCENES = 60
    N_STRUCT, N_RAND = 24, 24
    B_TOT = N_STRUCT + N_RAND
    scenes = [sample_meta_scene(600000 + i, split="test_ood") for i in range(N_SCENES)]
    libs = [build_nested_feasible_library(sc, n_struct=N_STRUCT, n_rand=N_RAND) for sc in scenes]
    print(f"[Stage 1] Rendering clean base frames + exact ray physics for {N_SCENES} scenes x {B_TOT} strictly feasible actions...", flush=True)

    # Store exact clean 104x104 native ROI crops for the 24 structured actions via crop_connector_roi(..., out_px=104)
    # so stateless sensor noise N(0, 2.0) is applied at native sensor resolution BEFORE bilinear resize to 160x160,
    # matching eval_actions_stateless_multi_r pixel-for-pixel! (Random actions 24..47 are scored lazily on demand
    # when selected by B=32/48 nested search, guaranteeing bit-for-bit exactness without redundant GPU renders!)
    clean_104 = np.zeros((N_SCENES, N_STRUCT, 2, 104, 104, 3), dtype=np.uint8)
    lib_phys = np.zeros((N_SCENES, B_TOT, 12), dtype=np.float32)
    lib_motion = np.zeros((N_SCENES, B_TOT), dtype=np.float64)
    lib_surr = [np.zeros((N_SCENES, B_TOT, 12), dtype=np.float32) for _ in range(len(surr_models))]

    for j, (sc, lib) in enumerate(zip(scenes, libs)):
        M = len(sc.obstacles)
        fxy_arr = np.tile([sc.frag_x, sc.frag_y], (B_TOT, 1)).astype(np.float32)
        fyw_arr = np.array([a["frag_yaw"] for a in lib], dtype=np.float32)
        oxy_arr = np.zeros((B_TOT, MAX_OBSTACLES, 2), dtype=np.float32)
        odim_arr = np.zeros((B_TOT, MAX_OBSTACLES, 3), dtype=np.float32)
        omsk_arr = np.zeros((B_TOT, MAX_OBSTACLES), dtype=np.float32)
        ored_arr = np.zeros((B_TOT, MAX_OBSTACLES), dtype=np.float32)
        for k, ob in enumerate(sc.obstacles):
            odim_arr[:, k] = [ob.hx, ob.hy, ob.hz]; omsk_arr[:, k] = 1.0; ored_arr[:, k] = 1.0 if ob.has_red_band else 0.0

        for a_i, act in enumerate(lib):
            lib_motion[j, a_i] = float(act["motion_cost"])
            oxy_arr[a_i, :M] = act["obs_xy"]
            obs_l = [MetaObstacle(float(act["obs_xy"][k, 0]), float(act["obs_xy"][k, 1]), sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band) for k in range(M)]
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(act["frag_yaw"]), obs_l, sc.light_pos, status=0, cast_shadows=True)
            d0 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(act["frag_yaw"]), obs_l, sc.light_pos, status=0)
            if a_i < N_STRUCT:
                clean_104[j, a_i, 0] = crop_connector_roi(bench.render(rng=None), sc.cam, (sc.frag_x, sc.frag_y), crop_px=104, out_px=104)
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), float(act["frag_yaw"]), obs_l, sc.light_pos, status=1, cast_shadows=True)
            d1 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(act["frag_yaw"]), obs_l, sc.light_pos, status=1)
            if a_i < N_STRUCT:
                clean_104[j, a_i, 1] = crop_connector_roi(bench.render(rng=None), sc.cam, (sc.frag_x, sc.frag_y), crop_px=104, out_px=104)
            lib_phys[j, a_i] = extract_rich_phys_vec(d0, d1)

        with torch.no_grad():
            for bi, sm in enumerate(surr_models):
                lib_surr[bi][j] = sm.basis(
                    torch.from_numpy(fxy_arr).to(device), torch.from_numpy(fyw_arr).to(device),
                    torch.from_numpy(oxy_arr).to(device), torch.from_numpy(odim_arr).to(device),
                    torch.from_numpy(omsk_arr).to(device), torch.from_numpy(ored_arr).to(device),
                    torch.tensor(np.tile(sc.cam.eye_pos(), (B_TOT, 1)), dtype=torch.float32, device=device),
                    torch.tensor(np.tile(sc.light_pos, (B_TOT, 1)), dtype=torch.float32, device=device),
                ).cpu().numpy()

    def _noisy_crops_160(clean_batch_104: np.ndarray, scene_ids_b: list[int], statuses_b: list[int], stream: str, rep_idx: int) -> np.ndarray:
        out = np.empty((len(clean_batch_104), 160, 160, 3), dtype=np.uint8)
        for idx_c in range(len(clean_batch_104)):
            noisy = add_stateless_sensor_noise(clean_batch_104[idx_c], stream, scene_ids_b[idx_c], statuses_b[idx_c], rep_idx)
            out[idx_c] = np.asarray(Image.fromarray(noisy).resize((160, 160), Image.BILINEAR), dtype=np.uint8)
        return out

    # Query all 13 dev inspectors over the structured 24-action library (1 network on GPU at a time,
    # outer loop over rep so each noisy 160x160 stack is constructed ONCE instead of 13x!):
    #   - On structured 24 actions: R_sel = 16 independent "select" draws + R_eval = 16 independent "eval" draws
    #   - On convergence subset (first 15 scenes x 24 structured x 5 representative family-s1 inspectors): R_confirm = 128!
    R_SEL_MAX = 16
    R_EVAL = 16
    N_CONV_SC = 15
    R_CONV_MAX = 128
    rep_sel_struct = np.zeros((len(DEV_SPECS), N_SCENES, N_STRUCT, 2, R_SEL_MAX), dtype=np.int8)
    rep_eval_all = np.zeros((len(DEV_SPECS), N_SCENES, N_STRUCT, 2, R_EVAL), dtype=np.int8)
    conv_specs = [0, 3, 6, 9, 11]  # s1 of each of the 5 families
    rep_conv_128 = np.zeros((len(conv_specs), N_CONV_SC, N_STRUCT, 2, R_CONV_MAX), dtype=np.int8)

    print(f"[Stage 2] Querying 13 dev inspectors across stateless noise streams (R_sel=16, R_eval=16, R_conv=128)...", flush=True)
    flat_struct = clean_104.reshape(-1, 104, 104, 3)
    sids_24 = [scenes[j].scene_id for j in range(N_SCENES) for _ in range(N_STRUCT) for _ in range(2)]
    sts_24 = [st for _ in range(N_SCENES) for _ in range(N_STRUCT) for st in (0, 1)]

    # Keep all 13 checkpoints in CPU RAM (~400 MB) and stage strictly 1 network at a time on GPU!
    cpu_nets = [load_one_inspector(sp, torch.device("cpu")) for sp in DEV_SPECS]
    t_q0 = time.time()

    for rep in range(R_SEL_MAX):
        c160 = _noisy_crops_160(flat_struct, sids_24, sts_24, "select", rep)
        for si, sp in enumerate(DEV_SPECS):
            net = cpu_nets[si].to(device)
            _, r = infer_crops_reps(net, sp, c160, device, batch_size=128)
            rep_sel_struct[si, :, :, :, rep] = r.reshape(N_SCENES, N_STRUCT, 2)
            net.to("cpu")
        if (rep + 1) % 4 == 0:
            print(f"  [select] rep {rep+1}/{R_SEL_MAX} done (elapsed={time.time()-t_q0:.1f}s)", flush=True)

    for rep in range(R_EVAL):
        c160_s = _noisy_crops_160(flat_struct, sids_24, sts_24, "eval", rep)
        for si, sp in enumerate(DEV_SPECS):
            net = cpu_nets[si].to(device)
            _, r_s = infer_crops_reps(net, sp, c160_s, device, batch_size=128)
            rep_eval_all[si, :, :, :, rep] = r_s.reshape(N_SCENES, N_STRUCT, 2)
            net.to("cpu")
        if (rep + 1) % 4 == 0:
            print(f"  [eval]   rep {rep+1}/{R_EVAL} done (elapsed={time.time()-t_q0:.1f}s)", flush=True)

    flat_c = clean_104[:N_CONV_SC].reshape(-1, 104, 104, 3)
    sids_c = [scenes[j].scene_id for j in range(N_CONV_SC) for _ in range(N_STRUCT) for _ in range(2)]
    sts_c = [st for _ in range(N_CONV_SC) for _ in range(N_STRUCT) for st in (0, 1)]
    for rep in range(R_CONV_MAX):
        c160_c = _noisy_crops_160(flat_c, sids_c, sts_c, "confirm", rep)
        for ci, si in enumerate(conv_specs):
            sp = DEV_SPECS[si]
            net = cpu_nets[si].to(device)
            _, rc = infer_crops_reps(net, sp, c160_c, device, batch_size=128)
            rep_conv_128[ci, :, :, :, rep] = rc.reshape(N_CONV_SC, N_STRUCT, 2)
            net.to("cpu")
        if (rep + 1) % 32 == 0:
            print(f"  [conv]   rep {rep+1}/{R_CONV_MAX} done (elapsed={time.time()-t_q0:.1f}s)", flush=True)
    del cpu_nets
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Persist Stage 2 cache immediately so 30 min of stateless GPU queries are safely on disk before Parts 1-3!
    twoview_motion = np.array([
        lib_motion[j, 1] + motion_cost_np(libs[j][1]["frag_yaw"], libs[j][2]["frag_yaw"], libs[j][1]["obs_xy"], libs[j][2]["obs_xy"])
        for j in range(N_SCENES)
    ], dtype=np.float64)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / "phase1a_privileged_cache.npz",
        rep_sel_struct=rep_sel_struct,
        rep_eval_all=rep_eval_all,
        rep_conv_128=rep_conv_128,
        lib_motion=lib_motion,
        lib_phys=lib_phys,
        twoview_motion=twoview_motion,
    )
    print(f"  [Checkpoint] Saved {OUT_DIR / 'phase1a_privileged_cache.npz'} immediately after Stage 2!", flush=True)

    # Helper: convert (..., 2, R) reports + motion (N_scenes, B) -> expected cost (..., B+1) & missed_jam (..., B+1)
    def _reps_to_cost_mat(reps_arr: np.ndarray, mot: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_fr = (reps_arr[..., 0, :] != 0).mean(axis=-1)
        p_mj = (reps_arr[..., 1, :] == 0).mean(axis=-1)
        c_act = mot[None, :, :] + C_CHECK + (1.0 - PI_JAM) * p_fr * C_REWORK + PI_JAM * p_mj * C_DEFECT
        c_full = np.concatenate([c_act, np.full((*c_act.shape[:2], 1), C_LOCK)], axis=-1)
        mj_full = np.concatenate([p_mj, np.zeros((*p_mj.shape[:2], 1))], axis=-1)
        fr_full = np.concatenate([p_fr, np.zeros((*p_fr.shape[:2], 1))], axis=-1)
        return c_full, mj_full, fr_full

    ev_c_24, ev_mj_24, ev_fr_24 = _reps_to_cost_mat(rep_eval_all, lib_motion[:, :N_STRUCT])

    # ── PART 1A: R_sel in {1, 2, 4, 8, 16} Privileged 5-Policy Ladder + Clean-Front + Priced Two-View ──
    print("\n[Part 1] Computing Privileged 5-Policy Ladder, R-Convergence (16/64/128), and Error Correlations...", flush=True)
    cohorts = {
        "natural_9": list(range(9)),
        "natural_excl_resnet34_6": [0, 1, 2, 3, 4, 5],
        "natural_excl_effnet_6": [3, 4, 5, 6, 7, 8],
        "natural_excl_convnext_6": [0, 1, 2, 6, 7, 8],
        "controlled_cross_modality_4": [9, 10, 11, 12],
        "pooled_13": list(range(13)),
    }

    # Priced Two-View Baseline (View 1 = idx 1 Clean-Front, View 2 = idx 2 Profile +85)
    # Rule A (standard): ship iff NEITHER view reports JAMMED and AT LEAST ONE reports SEATED
    # Rule B (strict):   ship iff BOTH views report SEATED
    # (twoview_motion already computed and saved in Stage 2 checkpoint above)

    def _eval_twoview(idxs: list[int], strict_both: bool = False) -> dict:
        r_v1 = rep_eval_all[idxs, :, 1]  # (n_i, N_s, 2, R)
        r_v2 = rep_eval_all[idxs, :, 2]
        if strict_both:
            ship0 = (r_v1[:, :, 0] == 0) & (r_v2[:, :, 0] == 0)
            ship1 = (r_v1[:, :, 1] == 0) & (r_v2[:, :, 1] == 0)
        else:
            ship0 = ((r_v1[:, :, 0] != 1) & (r_v2[:, :, 0] != 1)) & ((r_v1[:, :, 0] == 0) | (r_v2[:, :, 0] == 0))
            ship1 = ((r_v1[:, :, 1] != 1) & (r_v2[:, :, 1] != 1)) & ((r_v1[:, :, 1] == 0) | (r_v2[:, :, 1] == 0))
        p_fr = (~ship0).mean(axis=-1)
        p_mj = ship1.mean(axis=-1)
        c_tv = twoview_motion[None, :] + 2.0 * C_CHECK + (1.0 - PI_JAM) * p_fr * C_REWORK + PI_JAM * p_mj * C_DEFECT
        return {
            "mean_total_cost": round(float(c_tv.mean()), 4),
            "mean_motion_cost": round(float(twoview_motion.mean()), 4),
            "expected_shipped_defect_pct": round(100.0 * PI_JAM * float(p_mj.mean()), 3),
            "cond_missed_jam_pct": round(100.0 * float(p_mj.mean()), 3),
            "false_rework_pct": round(100.0 * float(p_fr.mean()), 3),
            "inspection_coverage_pct": 100.0,
        }

    privileged_diag = {}
    for cname, idxs in cohorts.items():
        r_sweep = {}
        for R_s in (1, 2, 4, 8, 16):
            n_reps_r = R_SEL_MAX // R_s  # disjoint selection repetitions (16, 8, 4, 2, 1)!
            rep_outs = []
            for rp in range(n_reps_r):
                sl = slice(rp * R_s, (rp + 1) * R_s)
                sc_mat, _, _ = _reps_to_cost_mat(rep_sel_struct[idxs, :, :, :, sl], lib_motion[:, :N_STRUCT])
                rep_outs.append(run_privileged_5policy_ladder(sc_mat, ev_c_24[idxs], ev_mj_24[idxs]))
            # Average across disjoint selection reps
            agg_r = {"n_disjoint_select_reps": n_reps_r}
            for pk in ("U_universal", "V_frozen_U_veto", "G_reselect_shared_veto", "B2_two_menu_veto", "B3_three_menu_veto", "P_full_personalized"):
                agg_r[pk] = {
                    mk: round(float(np.mean([ro[pk][mk] for ro in rep_outs])), 4)
                    for mk in rep_outs[0][pk]
                }
            if n_reps_r == 1:
                agg_r["_ci95_eval"] = rep_outs[0]["_ci95_eval"]
            r_sweep[f"R_sel_{R_s}"] = agg_r
        # Clean-Front Heuristic (idx 1) + Two-View Baselines
        cf_c = ev_c_24[idxs, :, 1]
        cf_mj = ev_mj_24[idxs, :, 1]
        cf_fr = ev_fr_24[idxs, :, 1]
        privileged_diag[cname] = {
            "clean_front_heuristic": {
                "mean_total_cost": round(float(cf_c.mean()), 4),
                "expected_shipped_defect_pct": round(100.0 * PI_JAM * float(cf_mj.mean()), 3),
                "cond_missed_jam_pct": round(100.0 * float(cf_mj.mean()), 3),
                "false_rework_pct": round(100.0 * float(cf_fr.mean()), 3),
            },
            "two_view_or_readable": _eval_twoview(idxs, strict_both=False),
            "two_view_strict_both": _eval_twoview(idxs, strict_both=True),
            "r_sel_sweep": r_sweep,
        }

    # High-Precision Convergence Audit (R = 16 vs R = 64 vs R = 128 on 15 scenes x 24 actions x 5 families)
    c16_sub, _, _ = _reps_to_cost_mat(rep_eval_all[conv_specs, :N_CONV_SC, :N_STRUCT], lib_motion[:N_CONV_SC, :N_STRUCT])
    c64_sub, _, _ = _reps_to_cost_mat(rep_conv_128[:, :, :, :, :64], lib_motion[:N_CONV_SC, :N_STRUCT])
    c128_sub, _, _ = _reps_to_cost_mat(rep_conv_128, lib_motion[:N_CONV_SC, :N_STRUCT])
    convergence_audit = {
        "n_scenes": N_CONV_SC,
        "n_actions": N_STRUCT,
        "inspectors": [DEV_SPECS[i].name for i in conv_specs],
        "mae_R16_vs_R128_per_action_usd": round(float(np.abs(c16_sub[:, :, :N_STRUCT] - c128_sub[:, :, :N_STRUCT]).mean()), 4),
        "p95_abs_err_R16_vs_R128_usd": round(float(np.percentile(np.abs(c16_sub[:, :, :N_STRUCT] - c128_sub[:, :, :N_STRUCT]), 95)), 4),
        "mae_R64_vs_R128_per_action_usd": round(float(np.abs(c64_sub[:, :, :N_STRUCT] - c128_sub[:, :, :N_STRUCT]).mean()), 4),
        "mean_cohort_cost_diff_R16_vs_R128_usd": round(float(c16_sub[:, :, :N_STRUCT].mean() - c128_sub[:, :, :N_STRUCT].mean()), 4),
        "ladder_on_15sc_R16_eval": run_privileged_5policy_ladder(c16_sub, c128_sub, _reps_to_cost_mat(rep_conv_128, lib_motion[:N_CONV_SC, :N_STRUCT])[1]),
        "ladder_on_15sc_R64_sel_R128_eval": run_privileged_5policy_ladder(c64_sub, c128_sub, _reps_to_cost_mat(rep_conv_128, lib_motion[:N_CONV_SC, :N_STRUCT])[1]),
    }

    # Pairwise 9x9 Natural Inspector Error Correlation Matrix (false rework & missed jam across 60x24 = 1,440 layouts!)
    nat_fr_vecs = ev_fr_24[:9, :, :N_STRUCT].reshape(9, -1)
    nat_mj_vecs = ev_mj_24[:9, :, :N_STRUCT].reshape(9, -1)
    corr_fr = np.corrcoef(nat_fr_vecs)
    corr_mj = np.nan_to_num(np.corrcoef(nat_mj_vecs), nan=0.0)
    off_mask = ~np.eye(9, dtype=bool)
    intra_mask = np.zeros((9, 9), dtype=bool)
    for g_i in range(3):
        intra_mask[g_i * 3 : (g_i + 1) * 3, g_i * 3 : (g_i + 1) * 3] = True
    intra_off = intra_mask & off_mask
    cross_off = (~intra_mask) & off_mask
    mean_corr_fr = float(corr_fr[off_mask].mean())
    n_eff_fr = float(9.0 / (1.0 + 8.0 * max(0.0, mean_corr_fr)))
    error_correlation = {
        "natural_inspectors": [DEV_SPECS[i].name for i in range(9)],
        "false_rework_corr_matrix": np.round(corr_fr, 4).tolist(),
        "missed_jam_corr_matrix": np.round(corr_mj, 4).tolist(),
        "mean_offdiag_corr_false_rework": round(mean_corr_fr, 4),
        "intra_arch_corr_false_rework": round(float(corr_fr[intra_off].mean()), 4),
        "cross_arch_corr_false_rework": round(float(corr_fr[cross_off].mean()), 4),
        "mean_offdiag_corr_missed_jam": round(float(corr_mj[off_mask].mean()), 4),
        "effective_n_independent_from_9_false_rework": round(n_eff_fr, 2),
    }
    print(f"  [Error Corr] Natural-9 false-rework corr: overall={mean_corr_fr:.3f} (intra={error_correlation['intra_arch_corr_false_rework']:.3f}, cross={error_correlation['cross_arch_corr_false_rework']:.3f}) => N_eff={n_eff_fr:.2f} (NOT 9.0!)", flush=True)

    # ── PART 2: Deployable Matched Comparison (ZERO privileged test-inspector access!) ──
    print("\n[Part 2] Running Deployable Matched Comparisons (Universal-CEM, Rich-CEM, Rich-Laplace-CEM, Surr-CEM, Surr-Lap-CEM, Adam)...", flush=True)
    K_DEPLOY = 16
    dopt_phys_16 = select_d_optimal_probes(probe64["phys_vecs"], K_DEPLOY, reg=0.5)
    dopt_surr_16 = [select_d_optimal_probes(phi_pp64_surr[bi], K_DEPLOY, reg=0.5) for bi in range(len(surr_models))]

    prior_cache = {}
    univ_phys_head = fit_laplace_binary_heads(tr_phys, train_data["reps"], np.zeros((0, 12), dtype=np.float32), np.zeros((0, 2), dtype=np.int64), l2_prior=0.6, prior_cache=prior_cache, cache_key="p1a_tr_phys")
    phys_heads_16 = {}
    surr_heads_16 = [{} for _ in range(len(surr_models))]
    for sp in DEV_SPECS:
        rp = probe64["reps_by_spec"][sp.name]
        phys_heads_16[sp.name] = fit_laplace_binary_heads(tr_phys, train_data["reps"], probe64["phys_vecs"][dopt_phys_16], rp[dopt_phys_16], l2_prior=0.6, prior_cache=prior_cache, cache_key="p1a_tr_phys")
        for bi in range(len(surr_models)):
            idx = dopt_surr_16[bi]
            surr_heads_16[bi][sp.name] = fit_laplace_binary_heads(phi_tr_surr[bi], train_data["reps"], phi_pp64_surr[bi][idx], rp[idx], l2_prior=0.6, prior_cache=prior_cache, cache_key=f"p1a_tr_surr_{bi}")

    def _pick_bank_n(feat_mat_3d: np.ndarray, head: dict, B_lim: int, beta: float = 0.0) -> list[dict]:
        w0, w1, S0, S1 = head["w0"], head["w1"], head["S0"], head["S1"]
        acts = []
        for j, (sc, lib) in enumerate(zip(scenes, libs)):
            phi = feat_mat_3d[j, :B_lim].astype(np.float64)
            z0 = phi @ w0; z1 = phi @ w1
            if beta > 0.0:
                s0 = np.sqrt(np.clip(((phi @ S0) * phi).sum(axis=-1), 1e-8, None))
                s1 = np.sqrt(np.clip(((phi @ S1) * phi).sum(axis=-1), 1e-8, None))
                p0 = 1.0 / (1.0 + np.exp(-np.clip(z0 - beta * s0, -25.0, 25.0)))
                p1 = 1.0 / (1.0 + np.exp(-np.clip(z1 + beta * s1, -25.0, 25.0)))
            else:
                p0 = 1.0 / (1.0 + np.exp(-np.clip(z0, -25.0, 25.0)))
                p1 = 1.0 / (1.0 + np.exp(-np.clip(z1, -25.0, 25.0)))
            tot = lib_motion[j, :B_lim] + C_CHECK + (1.0 - PI_JAM) * (1.0 - p0) * C_REWORK + PI_JAM * p1 * C_DEFECT
            bi = int(np.argmin(tot))
            if C_LOCK <= float(tot[bi]):
                acts.append({"use_clamp": True, "frag_yaw": sc.frag_yaw, "obs_xy": np.array([[o.x, o.y] for o in sc.obstacles]), "motion_cost": 0.0, "pred_cost": C_LOCK})
            else:
                acts.append({**lib[bi], "pred_cost": float(tot[bi])})
        return acts

    # Compute Universal-24Bank and Universal-CEM ONCE (same actions for all 13 inspectors, K=0!)
    rng_cem = np.random.default_rng(6000099)
    acts_univ_24 = _pick_bank_n(lib_phys, univ_phys_head, N_STRUCT, beta=0.0)
    t_uc0 = time.perf_counter()
    acts_univ_cem = [optimize_cem_matched(bench, None, sc, libs[j][:N_STRUCT], univ_phys_head, rng_cem, beta=0.0) for j, sc in enumerate(scenes)]
    lat_univ_cem = 1000.0 * (time.perf_counter() - t_uc0) / N_SCENES

    deploy_methods = (
        "always_escalate", "clean_front_heuristic", "universal_24bank", "universal_cem",
        "rich_24bank", "rich_laplace_24bank", "rich_cem", "rich_laplace_cem",
        "surrogate_cem_s0", "surrogate_cem_s1", "surrogate_cem_s2",
        "surrogate_laplace_cem_s0", "surrogate_laplace_cem_s1", "surrogate_laplace_cem_s2",
        "surrogate_adam_s0", "surrogate_laplace_adam_s0",
    )
    deploy_rows = {m: [] for m in deploy_methods}
    lat_ms = {"universal_cem": [lat_univ_cem], "rich_cem": [], "rich_laplace_cem": [], "surrogate_cem": [], "surrogate_laplace_cem": [], "surrogate_adam": []}

    # Nested search-budget isolation on frozen K=16 Rich-Physics (point & Laplace): B in {4, 8, 16, 24} struct + {32, 48} rand!
    nested_budgets = {b: {"point_pred": [], "point_eval": [], "lap_pred": [], "lap_eval": []} for b in (4, 8, 16, 24, 32, 48)}

    for si, sp in enumerate(DEV_SPECS):
        net = load_one_inspector(sp, device)
        hd_p = phys_heads_16[sp.name]

        # Score cached bank/nested methods instantly from exact R_eval=16 cache (or exact stateless render for idx >= 24)!
        def _score_cached_acts(acts_l: list[dict], B_lim: int) -> list[dict]:
            out: list[dict | None] = [None] * len(scenes)
            uncached_j, uncached_sc, uncached_acts = [], [], []
            for j, (sc, act) in enumerate(zip(scenes, acts_l)):
                if act["use_clamp"]:
                    out[j] = {
                        "scene_id": sc.scene_id, "use_clamp": True, "frag_yaw": round(float(sc.frag_yaw), 5),
                        "obs_xy": np.round([[o.x, o.y] for o in sc.obstacles], 5).tolist(), "feasible": True,
                        "pred_cost": C_LOCK, "total_cost": C_LOCK, "motion_cost": 0.0, "check_cost": 0.0,
                        "escalation_cost": C_LOCK, "expected_rework_cost": 0.0, "expected_defect_cost": 0.0,
                        "expected_shipped_defect": 0.0, "cond_missed_jam": 0.0, "false_rework": 0.0, "escalated": 1, "inspected": 0,
                    }
                else:
                    idx_m = next(k for k in range(B_lim) if libs[j][k]["tag"] == act["tag"])
                    if idx_m < N_STRUCT:
                        mj = float(ev_mj_24[si, j, idx_m]); fr = float(ev_fr_24[si, j, idx_m])
                        tot = float(ev_c_24[si, j, idx_m]); mc = float(lib_motion[j, idx_m])
                        out[j] = {
                            "scene_id": sc.scene_id, "use_clamp": False, "frag_yaw": round(float(act["frag_yaw"]), 5),
                            "obs_xy": np.round(np.asarray(act["obs_xy"], dtype=np.float64), 5).tolist(), "feasible": True,
                            "pred_cost": round(float(act["pred_cost"]), 4), "total_cost": round(tot, 4),
                            "motion_cost": round(mc, 4), "check_cost": C_CHECK, "escalation_cost": 0.0,
                            "expected_rework_cost": round((1.0 - PI_JAM) * fr * C_REWORK, 4),
                            "expected_defect_cost": round(PI_JAM * mj * C_DEFECT, 4),
                            "expected_shipped_defect": round(PI_JAM * mj, 5),
                            "cond_missed_jam": round(mj, 5), "false_rework": round(fr, 5), "escalated": 0, "inspected": 1,
                        }
                    else:
                        uncached_j.append(j); uncached_sc.append(sc); uncached_acts.append(act)
            if uncached_j:
                u_rows = eval_actions_stateless_multi_r(bench, net, sp, uncached_sc, uncached_acts, device, R_eval=R_EVAL)
                for j_u, r_u in zip(uncached_j, u_rows):
                    out[j_u] = r_u
            return [r for r in out if r is not None]

        # Nested budgets B in {4, 8, 16, 24, 32, 48} on frozen K=16 Rich-Physics (point & Laplace)
        for b_sz in (4, 8, 16, 24, 32, 48):
            a_pt = _pick_bank_n(lib_phys, hd_p, b_sz, beta=0.0)
            r_pt = _score_cached_acts(a_pt, b_sz)
            a_lp = _pick_bank_n(lib_phys, hd_p, b_sz, beta=0.35)
            r_lp = _score_cached_acts(a_lp, b_sz)
            nested_budgets[b_sz]["point_pred"].append([r["pred_cost"] for r in r_pt])
            nested_budgets[b_sz]["point_eval"].append([r["total_cost"] for r in r_pt])
            nested_budgets[b_sz]["lap_pred"].append([r["pred_cost"] for r in r_lp])
            nested_budgets[b_sz]["lap_eval"].append([r["total_cost"] for r in r_lp])
            if b_sz == 24:
                deploy_rows["rich_24bank"].append(r_pt)
                deploy_rows["rich_laplace_24bank"].append(r_lp)

        deploy_rows["always_escalate"].append(_score_cached_acts([{"use_clamp": True, "pred_cost": C_LOCK} for _ in scenes], 1))
        deploy_rows["clean_front_heuristic"].append(_score_cached_acts([{**libs[j][1], "pred_cost": float(ev_c_24[si, j, 1])} for j in range(N_SCENES)], 2))
        deploy_rows["universal_24bank"].append(_score_cached_acts(acts_univ_24, N_STRUCT))
        deploy_rows["universal_cem"].append(eval_actions_stateless_multi_r(bench, net, sp, scenes, acts_univ_cem, device, R_eval=R_EVAL))

        # Matched Continuous CEM: Rich-CEM & Rich-Laplace-CEM
        t1 = time.perf_counter()
        acts_rcem = [optimize_cem_matched(bench, None, sc, libs[j][:N_STRUCT], hd_p, rng_cem, beta=0.0) for j, sc in enumerate(scenes)]
        lat_ms["rich_cem"].append(1000.0 * (time.perf_counter() - t1) / N_SCENES)
        deploy_rows["rich_cem"].append(eval_actions_stateless_multi_r(bench, net, sp, scenes, acts_rcem, device, R_eval=R_EVAL))

        t2 = time.perf_counter()
        acts_rlcem = [optimize_cem_matched(bench, None, sc, libs[j][:N_STRUCT], hd_p, rng_cem, beta=0.35) for j, sc in enumerate(scenes)]
        lat_ms["rich_laplace_cem"].append(1000.0 * (time.perf_counter() - t2) / N_SCENES)
        deploy_rows["rich_laplace_cem"].append(eval_actions_stateless_multi_r(bench, net, sp, scenes, acts_rlcem, device, R_eval=R_EVAL))

        # Matched Surrogate-CEM & Surrogate-Laplace-CEM (preserving ALL 3 seeds individually!)
        for bi, sm in enumerate(surr_models):
            t3 = time.perf_counter()
            acts_sc = [optimize_cem_matched(None, sm, sc, libs[j][:N_STRUCT], surr_heads_16[bi][sp.name], rng_cem, beta=0.0, device=device) for j, sc in enumerate(scenes)]
            lat_ms["surrogate_cem"].append(1000.0 * (time.perf_counter() - t3) / N_SCENES)
            deploy_rows[f"surrogate_cem_s{bi}"].append(eval_actions_stateless_multi_r(bench, net, sp, scenes, acts_sc, device, R_eval=R_EVAL))

            t4 = time.perf_counter()
            acts_slc = [optimize_cem_matched(None, sm, sc, libs[j][:N_STRUCT], surr_heads_16[bi][sp.name], rng_cem, beta=0.35, device=device) for j, sc in enumerate(scenes)]
            lat_ms["surrogate_laplace_cem"].append(1000.0 * (time.perf_counter() - t4) / N_SCENES)
            deploy_rows[f"surrogate_laplace_cem_s{bi}"].append(eval_actions_stateless_multi_r(bench, net, sp, scenes, acts_slc, device, R_eval=R_EVAL))

        # Fast differentiable Adam comparator (seed 0) — enforce strict axis-aligned clearance!
        def _guard_strict_feas(acts_in: list[dict]) -> list[dict]:
            guarded = []
            for sc_g, a_g in zip(scenes, acts_in):
                dims_g = np.array([[o.hx, o.hy, o.hz] for o in sc_g.obstacles], dtype=np.float64)
                if (not a_g["use_clamp"]) and (not verify_action_feasibility((sc_g.frag_x, sc_g.frag_y), np.asarray(a_g["obs_xy"]), dims_g, margin=CLEARANCE_MARGIN, tol=1e-4)["feasible"]):
                    guarded.append({"use_clamp": True, "frag_yaw": sc_g.frag_yaw, "obs_xy": np.array([[o.x, o.y] for o in sc_g.obstacles]), "motion_cost": 0.0, "pred_cost": C_LOCK})
                else:
                    guarded.append(a_g)
            return guarded

        t5 = time.perf_counter()
        acts_sa = _guard_strict_feas(optimize_surrogate_cont_adam_batch_fixed(surr_models[0], [surr_heads_16[0][sp.name]], [1.0], scenes, device, beta=0.0))
        lat_ms["surrogate_adam"].append(1000.0 * (time.perf_counter() - t5) / N_SCENES)
        deploy_rows["surrogate_adam_s0"].append(eval_actions_stateless_multi_r(bench, net, sp, scenes, acts_sa, device, R_eval=R_EVAL))

        acts_sla = _guard_strict_feas(optimize_surrogate_cont_adam_batch_fixed(surr_models[0], [surr_heads_16[0][sp.name]], [1.0], scenes, device, beta=0.35))
        deploy_rows["surrogate_laplace_adam_s0"].append(eval_actions_stateless_multi_r(bench, net, sp, scenes, acts_sla, device, R_eval=R_EVAL))

        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"  [Deploy {sp.name:25s}] "
            f"UnivCEM=${np.mean([r['total_cost'] for r in deploy_rows['universal_cem'][-1]]):.2f} | "
            f"RichCEM=${np.mean([r['total_cost'] for r in deploy_rows['rich_cem'][-1]]):.2f} | "
            f"RichLapCEM=${np.mean([r['total_cost'] for r in deploy_rows['rich_laplace_cem'][-1]]):.2f} | "
            f"SurrCEM0=${np.mean([r['total_cost'] for r in deploy_rows['surrogate_cem_s0'][-1]]):.2f} | "
            f"SurrLapCEM0=${np.mean([r['total_cost'] for r in deploy_rows['surrogate_laplace_cem_s0'][-1]]):.2f}",
            flush=True,
        )

    # ── PART 3: Sample Complexity & Transferable Representation Curves (K in {0, 2, 4, 8, 16, 32, 64}) ──
    print("\n[Part 3] Computing Sample Complexity Curves across K in {0, 2, 4, 8, 16, 32, 64} (D-Optimal + Random + Surrogate)...", flush=True)
    K_GRID = (0, 2, 4, 8, 16, 32, 64)
    rng_rand_p = np.random.default_rng(6100999)
    rand_subsets = {K_val: [rng_rand_p.choice(64, size=K_val, replace=False) for _ in range(5)] for K_val in K_GRID if 0 < K_val < 64}

    def _eval_probe_subset_metrics(idxs: list[int], probe_indices: np.ndarray, tr_feat: np.ndarray, pp_feat: np.ndarray, eval_feat: np.ndarray, ckey: str) -> dict:
        briers, ranks, top1s, w10s, reg_noesc, reg_esc = [], [], [], [], [], []
        for si in idxs:
            sp = DEV_SPECS[si]
            rp = probe64["reps_by_spec"][sp.name]
            hd = fit_laplace_binary_heads(tr_feat, train_data["reps"], pp_feat[probe_indices], rp[probe_indices], l2_prior=0.6, prior_cache=prior_cache, cache_key=ckey)
            w0, w1 = hd["w0"], hd["w1"]
            phi = eval_feat[:, :N_STRUCT].astype(np.float64)
            p0_hat = 1.0 / (1.0 + np.exp(-np.clip(phi @ w0, -25.0, 25.0)))
            p1_hat = 1.0 / (1.0 + np.exp(-np.clip(phi @ w1, -25.0, 25.0)))
            p0_true = 1.0 - ev_fr_24[si, :, :N_STRUCT]
            p1_true = ev_mj_24[si, :, :N_STRUCT]
            briers.append(float(0.5 * ((p0_hat - p0_true) ** 2 + (p1_hat - p1_true) ** 2).mean()))

            pred_c = lib_motion[:, :N_STRUCT] + C_CHECK + (1.0 - PI_JAM) * (1.0 - p0_hat) * C_REWORK + PI_JAM * p1_hat * C_DEFECT
            true_c = ev_c_24[si, :, :N_STRUCT]
            for j in range(N_SCENES):
                ranks.append(_spearman(pred_c[j], true_c[j]))
                bi_hat = int(np.argmin(pred_c[j]))
                bi_true = int(np.argmin(true_c[j]))
                top1s.append(1.0 if bi_hat == bi_true else 0.0)
                w10s.append(1.0 if (true_c[j, bi_hat] <= true_c[j, bi_true] + 0.10) else 0.0)
                reg_noesc.append(float(true_c[j, bi_hat] - true_c[j, bi_true]))
                sel_esc_cost = C_LOCK if C_LOCK <= pred_c[j, bi_hat] else float(true_c[j, bi_hat])
                best_esc_cost = min(C_LOCK, float(true_c[j, bi_true]))
                reg_esc.append(sel_esc_cost - best_esc_cost)
        return {
            "channel_brier": round(float(np.mean(briers)), 5),
            "spearman_rank": round(float(np.mean(ranks)), 4),
            "top1_intervention_acc_pct": round(100.0 * float(np.mean(top1s)), 2),
            "within_10c_intervention_pct": round(100.0 * float(np.mean(w10s)), 2),
            "regret_no_escalation_usd": round(float(np.mean(reg_noesc)), 4),
            "regret_with_escalation_usd": round(float(np.mean(reg_esc)), 4),
        }

    sample_complexity = {}
    for cname, idxs in (("natural_9", list(range(9))), ("controlled_cross_modality_4", [9, 10, 11, 12]), ("pooled_13", list(range(13)))):
        sc_k = {}
        for K_val in K_GRID:
            dopt_p = select_d_optimal_probes(probe64["phys_vecs"], K_val, reg=0.5) if K_val > 0 else np.zeros((0,), dtype=int)
            dopt_s = select_d_optimal_probes(phi_pp64_surr[0], K_val, reg=0.5) if K_val > 0 else np.zeros((0,), dtype=int)
            m_dopt_p = _eval_probe_subset_metrics(idxs, dopt_p, tr_phys, probe64["phys_vecs"], lib_phys, "p1a_tr_phys")
            m_dopt_s = _eval_probe_subset_metrics(idxs, dopt_s, phi_tr_surr[0], phi_pp64_surr[0], lib_surr[0], "p1a_tr_surr_0")
            if K_val in rand_subsets:
                r_runs = [_eval_probe_subset_metrics(idxs, ridx, tr_phys, probe64["phys_vecs"], lib_phys, "p1a_tr_phys") for ridx in rand_subsets[K_val]]
                m_rand_p = {k: round(float(np.mean([rr[k] for rr in r_runs])), 5 if k == "channel_brier" else 4) for k in r_runs[0]}
            else:
                m_rand_p = dict(m_dopt_p)
            sc_k[f"K={K_val}"] = {
                "rich_phys_dopt": m_dopt_p,
                "rich_phys_random5": m_rand_p,
                "surrogate_s0_dopt": m_dopt_s,
            }
        sample_complexity[cname] = sc_k

    # Aggregate deployable results by cohort + combined 3-seed surrogate averages + per-family table
    k_map = {
        "always_escalate": 0, "clean_front_heuristic": 0, "universal_24bank": 0, "universal_cem": 0,
        "rich_24bank": 16, "rich_laplace_24bank": 16, "rich_cem": 16, "rich_laplace_cem": 16,
        "surrogate_cem_s0": 16, "surrogate_cem_s1": 16, "surrogate_cem_s2": 16,
        "surrogate_laplace_cem_s0": 16, "surrogate_laplace_cem_s1": 16, "surrogate_laplace_cem_s2": 16,
        "surrogate_adam_s0": 16, "surrogate_laplace_adam_s0": 16,
    }
    deploy_summary = {}
    nested_summary = {}
    for cname, idxs in cohorts.items():
        d_c = {}
        for m in deploy_methods:
            d_c[m] = aggregate_records([deploy_rows[m][i] for i in idxs], k_probes=k_map[m])
        # Pooled 3-seed Surrogate-CEM & Surrogate-Laplace-CEM (preserving all 3 individual seeds above!)
        d_c["surrogate_cem_3seed_pooled"] = aggregate_records([deploy_rows[f"surrogate_cem_s{bi}"][i] for bi in range(3) for i in idxs], k_probes=16)
        d_c["surrogate_laplace_cem_3seed_pooled"] = aggregate_records([deploy_rows[f"surrogate_laplace_cem_s{bi}"][i] for bi in range(3) for i in idxs], k_probes=16)
        d_c["two_view_or_readable"] = privileged_diag[cname]["two_view_or_readable"]
        d_c["two_view_strict_both"] = privileged_diag[cname]["two_view_strict_both"]

        def _sc_m(mname):
            return np.array([[r["total_cost"] for r in deploy_rows[mname][i]] for i in idxs]).mean(axis=0)
        d_c["_paired_ci95_scene_clustered"] = {
            "univ_cem_minus_rich_cem": paired_bootstrap_ci(_sc_m("universal_cem"), _sc_m("rich_cem")),
            "univ_cem_minus_rich_lap_cem": paired_bootstrap_ci(_sc_m("universal_cem"), _sc_m("rich_laplace_cem")),
            "univ_24_minus_univ_cem": paired_bootstrap_ci(_sc_m("universal_24bank"), _sc_m("universal_cem")),
            "rich_24_minus_rich_cem": paired_bootstrap_ci(_sc_m("rich_24bank"), _sc_m("rich_cem")),
            "rich_cem_minus_rich_lap_cem": paired_bootstrap_ci(_sc_m("rich_cem"), _sc_m("rich_laplace_cem")),
            "surr_cem0_minus_rich_cem": paired_bootstrap_ci(_sc_m("surrogate_cem_s0"), _sc_m("rich_cem")),
            "surr_lap_cem0_minus_rich_lap_cem": paired_bootstrap_ci(_sc_m("surrogate_laplace_cem_s0"), _sc_m("rich_laplace_cem")),
            "clamp_minus_rich_lap_cem": paired_bootstrap_ci(_sc_m("always_escalate"), _sc_m("rich_laplace_cem")),
            "clean_front_minus_rich_cem": paired_bootstrap_ci(_sc_m("clean_front_heuristic"), _sc_m("rich_cem")),
        }
        deploy_summary[cname] = d_c

        # Nested budget summary for this cohort
        nb_c = {}
        for b_sz in (4, 8, 16, 24, 32, 48):
            pp = np.array([nested_budgets[b_sz]["point_pred"][i] for i in idxs])
            pe = np.array([nested_budgets[b_sz]["point_eval"][i] for i in idxs])
            lp = np.array([nested_budgets[b_sz]["lap_pred"][i] for i in idxs])
            le = np.array([nested_budgets[b_sz]["lap_eval"][i] for i in idxs])
            nb_c[f"B={b_sz}"] = {
                "proposal_type": "structured" if b_sz <= 24 else "structured_plus_random",
                "point_pred": round(float(pp.mean()), 4), "point_eval": round(float(pe.mean()), 4), "point_optimism": round(float((pe - pp).mean()), 4),
                "lap_pred": round(float(lp.mean()), 4), "lap_eval": round(float(le.mean()), 4), "lap_optimism": round(float((le - lp).mean()), 4),
            }
        # Append Adaptive CEM (B=288) on the exact same cohort!
        nb_c["B=288_CEM"] = {
            "proposal_type": "adaptive_cem",
            "point_pred": d_c["rich_cem"]["mean_pred_cost"], "point_eval": d_c["rich_cem"]["mean_total_cost"], "point_optimism": d_c["rich_cem"]["selection_optimism"],
            "lap_pred": d_c["rich_laplace_cem"]["mean_pred_cost"], "lap_eval": d_c["rich_laplace_cem"]["mean_total_cost"], "lap_optimism": d_c["rich_laplace_cem"]["selection_optimism"],
        }
        nested_summary[cname] = nb_c

    by_family = []
    seen_f = set()
    for sp in DEV_SPECS:
        if sp.family in seen_f:
            continue
        seen_f.add(sp.family)
        fi = [i for i, x in enumerate(DEV_SPECS) if x.family == sp.family]
        frow = {"family": sp.family, "group": sp.group, "arch": sp.arch, "n_seeds": len(fi)}
        for m in ("clean_front_heuristic", "universal_24bank", "universal_cem", "rich_24bank", "rich_cem", "rich_laplace_cem", "surrogate_cem_s0", "surrogate_laplace_cem_s0", "surrogate_adam_s0"):
            frow[m] = aggregate_records([deploy_rows[m][i] for i in fi], k_probes=k_map[m])
        by_family.append(frow)

    peak_vram_mib = round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 1) if device.type == "cuda" else 0.0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_pytorch_cuda_mib": peak_vram_mib,
        "n_scenes": N_SCENES,
        "scene_range": "600000..600059",
        "probe_pool_range": "610000..610063",
        "R_eval": R_EVAL,
        "latency_ms_per_scene": {k: round(float(np.mean(v)), 2) for k, v in lat_ms.items()},
        "selected_probe_ids_k16": {"rich_phys": [int(x) for x in dopt_phys_16], "surrogate_by_seed": [[int(x) for x in idx] for idx in dopt_surr_16]},
        "privileged_opportunity_diagnostics": privileged_diag,
        "convergence_audit_R16_R64_R128": convergence_audit,
        "natural_9_error_correlation": error_correlation,
        "deployable_matched_summary": deploy_summary,
        "nested_search_budget_isolation": nested_summary,
        "sample_complexity_curves": sample_complexity,
        "by_family": by_family,
    }
    (OUT_DIR / "phase1a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    raw_pkg = {
        "scene_ids": [600000 + i for i in range(N_SCENES)],
        "inspectors": [{"name": sp.name, "family": sp.family, "group": sp.group, "arch": sp.arch, "seed_idx": sp.seed_idx} for sp in DEV_SPECS],
        "deploy_records": deploy_rows,
    }
    (OUT_DIR / "phase1a_deploy_rows.json").write_text(json.dumps(raw_pkg), encoding="utf-8")
    # phase1a_privileged_cache.npz was already saved right after Stage 2 (identical deterministic arrays).

    code_files = (
        "selective_personalization/pricing.py",
        "selective_personalization/splits.py",
        "selective_personalization/phase1a_experiment.py",
    )
    out_files = ("phase1a_summary.json", "phase1a_deploy_rows.json", "phase1a_privileged_cache.npz")
    manifest = {
        "completed_utc": summary["completed_utc"],
        "code_sha256_lf": {f: hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in code_files},
        "output_sha256": {f: hashlib.sha256((OUT_DIR / f).read_bytes()).hexdigest() for f in out_files},
    }
    (OUT_DIR / "manifest_phase1a.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE in {summary['elapsed_sec']}s | peak PyTorch CUDA={peak_vram_mib} MiB] Saved {OUT_DIR}", flush=True)
    bench.close()


if __name__ == "__main__":
    main()
