"""Fresh Multi-Architecture, Multi-Seed Unseen-Inspector Cohort & Matched Continuous-Optimizer Evaluation.

Designed specifically to resolve every confound identified in independent audit:
  1. Pre-training freeze: this file is committed and SHA-256 locked BEFORE training any of the
     17 brand-new held-out neural inspectors (3 new architectures x multiple seeds, zero overlap
     with the original 12-inspector development zoo).
  2. Matched continuous search: gives Exact-Ray Rich-Physics a full 416-eval continuous CEM
     optimizer (`rich_phys_cont_cem`) over the exact same continuous workspace as our distilled
     visibility surrogate (`surrogate_cont_adam`), plus the 32-candidate bank variants for a
     clean 2x2 decomposition (Exact Rays vs. Distilled Surrogate x 32-Bank vs. Continuous Search)
     and exact runtime latency (ms/scene).
  3. Three cleanly separated inspector groups (reported separately and never conflated):
       - Group A (Natural, 9 networks): EfficientNet-B0, ConvNeXt-Tiny, ResNet-34 x 3 seeds each
         (zero hand-written sensor transforms).
       - Group B (Controlled In-Basis, 4 networks): EfficientNet-B0 grayscale profile &
         ConvNeXt-Tiny LDR shadow x 2 seeds each.
       - Group C (Controlled Out-of-Basis, 4 networks): ResNet-34 specular glare &
         EfficientNet-B0 shallow-DOF distance defocus x 2 seeds each (failure modes outside
         the 5 ray-traced factors, measuring honest degradation).
  4. Same-split 50/50 multi-recipient handoff comparing Surrogate Mix-MPC (beta=0 and beta=0.35),
     Exact-Ray Rich-Physics 50/50 Mix (Cont-CEM), Front-Only, Profile-Only, and Always-Clamp.
  5. Zero-shot price sensitivity across C_defect in {$8, $18, $40} without re-probing.
  6. Deterministic SHA-256 seeding (zero process-salted Python hash()).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models

from mujoco_afterimage.afterimage_ttt import fit_map_linear_head, select_d_optimal_probes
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
from mujoco_afterimage.factor_ttt import SE3FactorSurrogate, train_factor_surrogate_seed
from mujoco_afterimage.inspector_zoo import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    TAU_READABLE,
    apply_sensor_optics,
    preprocess_u8,
    train_or_load_zoo,
)
from mujoco_afterimage.laplace_and_lifelong import fit_laplace_binary_heads
from mujoco_afterimage.meta_afterimage import (
    C_PROBE,
    RUN_DIR,
    SEEDS,
    TRAIN_INSPECTORS,
    build_meta_candidate_bank,
    collect_meta_rollouts,
    expected_cost_from_channel_np,
    extract_rich_phys_vec,
    fit_calibrated_rich_physics,
    paired_bootstrap_ci,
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
    wrap_angle,
)

FRESH_INSP_DIR = Path("runs/meta-afterimage/fresh_cohort_17")
EV_OUT_DIR = Path("docs/evidence/fresh-cohort-v1")


def det_seed(tag: str, base: int = 0) -> int:
    h = int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)
    return int((base + h) % (2**31 - 1))


@dataclass(frozen=True)
class FreshSpec:
    name: str
    family: str
    group: str          # "natural", "controlled_in_basis", "controlled_out_of_basis"
    arch: str           # "efficientnet_b0", "convnext_tiny", "resnet34"
    seed_idx: int
    sensor_mode: str    # "rgb", "grayscale", "ldr_clip", "specular_glare", "dof_defocus"
    train_angle_range: tuple[float, float]
    train_with_shadows: bool = False
    train_with_red_bg: bool = False


def build_fresh_cohort_specs() -> list[FreshSpec]:
    specs: list[FreshSpec] = []
    # Group A: Natural unseen architectures (3 architectures x 3 independent seeds = 9 networks)
    for fam, arch in (
        ("nat_efficientnet_b0", "efficientnet_b0"),
        ("nat_convnext_tiny", "convnext_tiny"),
        ("nat_resnet34", "resnet34"),
    ):
        for s in (1, 2, 3):
            specs.append(FreshSpec(
                name=f"{fam}_s{s}", family=fam, group="natural", arch=arch, seed_idx=s,
                sensor_mode="rgb", train_angle_range=(0.0, 35.0),
                train_with_shadows=False, train_with_red_bg=False,
            ))
    # Group B: Controlled in-basis unseen architectures (2 modalities x 2 seeds = 4 networks)
    for s in (1, 2):
        specs.append(FreshSpec(
            name=f"ctrl_profile_effnet_s{s}", family="ctrl_profile_effnet", group="controlled_in_basis",
            arch="efficientnet_b0", seed_idx=s, sensor_mode="grayscale",
            train_angle_range=(70.0, 110.0), train_with_shadows=True, train_with_red_bg=True,
        ))
        specs.append(FreshSpec(
            name=f"ctrl_ldr_convnext_s{s}", family="ctrl_ldr_convnext", group="controlled_in_basis",
            arch="convnext_tiny", seed_idx=s, sensor_mode="ldr_clip",
            train_angle_range=(0.0, 38.0), train_with_shadows=False, train_with_red_bg=True,
        ))
    # Group C: Controlled OUT-OF-BASIS unseen failure modes (2 modes x 2 seeds = 4 networks)
    for s in (1, 2):
        specs.append(FreshSpec(
            name=f"oob_glare_resnet34_s{s}", family="oob_glare_resnet34", group="controlled_out_of_basis",
            arch="resnet34", seed_idx=s, sensor_mode="specular_glare",
            train_angle_range=(0.0, 35.0), train_with_shadows=True, train_with_red_bg=True,
        ))
        specs.append(FreshSpec(
            name=f"oob_defocus_effnet_s{s}", family="oob_defocus_effnet", group="controlled_out_of_basis",
            arch="efficientnet_b0", seed_idx=s, sensor_mode="dof_defocus",
            train_angle_range=(0.0, 35.0), train_with_shadows=True, train_with_red_bg=True,
        ))
    return specs


FRESH_SPECS: list[FreshSpec] = build_fresh_cohort_specs()


def build_fresh_backbone(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.efficientnet_b0(weights=w)
        for name, p in net.named_parameters():
            if not (name.startswith("features.7.") or name.startswith("features.8.") or name.startswith("classifier.")):
                p.requires_grad = False
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 2)
        return net
    if arch == "convnext_tiny":
        w = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.convnext_tiny(weights=w)
        for name, p in net.named_parameters():
            if not (name.startswith("features.7.") or name.startswith("classifier.")):
                p.requires_grad = False
        net.classifier[2] = nn.Linear(net.classifier[2].in_features, 2)
        return net
    if arch == "resnet34":
        w = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet34(weights=w)
        for name, p in net.named_parameters():
            if not (name.startswith("layer4.") or name.startswith("fc.")):
                p.requires_grad = False
        net.fc = nn.Linear(net.fc.in_features, 2)
        return net
    raise ValueError(f"Unknown arch: {arch}")


def _gaussian_blur_u8(img_u8: np.ndarray, radius: int = 4) -> np.ndarray:
    """Separable 2D Gaussian blur on (H, W, 3) uint8 image (pure NumPy, deterministic)."""
    xs = np.arange(-radius * 2, radius * 2 + 1, dtype=np.float32)
    k = np.exp(-0.5 * (xs / max(0.5, float(radius))) ** 2)
    k /= k.sum()
    x = img_u8.astype(np.float32)
    pad = len(k) // 2
    out = np.empty_like(x)
    for c in range(3):
        tmp = np.pad(x[:, :, c], ((0, 0), (pad, pad)), mode="edge")
        h_blur = np.apply_along_axis(lambda r: np.convolve(r, k, mode="valid"), 1, tmp)
        tmp2 = np.pad(h_blur, ((pad, pad), (0, 0)), mode="edge")
        out[:, :, c] = np.apply_along_axis(lambda r: np.convolve(r, k, mode="valid"), 0, tmp2)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_fresh_sensor_optics(
    raw_imgs_u8: np.ndarray,
    sensor_mode: str,
    meta_list: list[dict] | None = None,
) -> np.ndarray:
    """Apply sensor modality transform, including physically grounded out-of-basis glare & defocus."""
    if sensor_mode in ("rgb", "grayscale", "ldr_clip", "lowres_rgb"):
        return apply_sensor_optics(raw_imgs_u8, sensor_mode)
    out = raw_imgs_u8.copy()
    assert meta_list is not None and len(meta_list) == len(out)
    if sensor_mode == "specular_glare":
        for i, m in enumerate(meta_list):
            fx, fy = m["frag_xy"]
            yaw = m["frag_yaw"]
            eye = np.asarray(m["cam_eye"], dtype=np.float64)
            lpos = np.asarray(m["light_pos"], dtype=np.float64)
            p = np.array([fx, fy, 0.04], dtype=np.float64)
            n = np.array([math.cos(yaw), math.sin(yaw), 0.25], dtype=np.float64)
            n /= np.linalg.norm(n)
            v = eye - p; v /= np.linalg.norm(v)
            l = lpos - p; l /= np.linalg.norm(l)
            h = v + l; h /= np.linalg.norm(h)
            spec = max(0.0, float(np.dot(n, h))) ** 6
            # Strong specular glare washout when aligned with reflection lobe (vis_pad=1.0, in_shadow=0.0!)
            if spec > 0.42:
                alpha = min(0.84, (spec - 0.42) / 0.36)
                veil = np.array([248.0, 248.0, 244.0], dtype=np.float32)
                out[i] = np.clip((1.0 - alpha) * out[i].astype(np.float32) + alpha * veil, 0, 255).astype(np.uint8)
        return out
    if sensor_mode == "dof_defocus":
        for i, m in enumerate(meta_list):
            fx, fy = m["frag_xy"]
            eye = np.asarray(m["cam_eye"], dtype=np.float64)
            dist = float(np.linalg.norm(eye - np.array([fx, fy, 0.04])))
            # Shallow-DOF optical defocus blur when camera distance exceeds focal zone (> 0.81 m)
            if dist > 0.81:
                rad = 5 if dist > 0.86 else 3
                out[i] = _gaussian_blur_u8(out[i], radius=rad)
        return out
    raise ValueError(f"Unknown sensor_mode: {sensor_mode}")


@torch.no_grad()
def query_fresh_inspector(
    net: nn.Module,
    spec: FreshSpec,
    raw_imgs_u8: np.ndarray,
    meta_list: list[dict],
    device: torch.device,
    tau: float = TAU_READABLE,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    opt_imgs = apply_fresh_sensor_optics(raw_imgs_u8, spec.sensor_mode, meta_list)
    net.eval()
    probs_all = []
    for i in range(0, len(opt_imgs), batch_size):
        xb = preprocess_u8(opt_imgs[i : i + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            p = torch.softmax(net(xb).float(), dim=-1)
        probs_all.append(p.cpu().numpy())
    probs = np.concatenate(probs_all, axis=0)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    reps = np.where(conf >= tau, pred, 2).astype(np.int64)
    return probs, reps


def render_fresh_train_pool(bench: MetaMuJoCoBench, spec: FreshSpec, n_scenes: int = 340) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic training pool per fresh inspector (no process-salted hash())."""
    s0 = det_seed(spec.name, base=300000)
    rng = np.random.default_rng(s0)
    imgs, ys, metas = [], [], []
    lo_deg, hi_deg = spec.train_angle_range
    sid = 300000 + (s0 % 50000)
    collected = 0
    while collected < n_scenes:
        sc = sample_meta_scene(sid, split="train_insp")
        sid += 1
        eye = sc.cam.eye_pos()
        # For dof_defocus inspector, train strictly on in-focus scenes (dist <= 0.80 m)
        if spec.sensor_mode == "dof_defocus" and float(np.linalg.norm(eye - np.array([sc.frag_x, sc.frag_y, 0.04]))) > 0.80:
            continue
        cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        yaw = float(cam_dir + sign * math.radians(float(rng.uniform(lo_deg, hi_deg))))

        obs_list = []
        d_cam = np.array([eye[0] - sc.frag_x, eye[1] - sc.frag_y]); d_cam /= np.linalg.norm(d_cam)
        p_cam = np.array([-d_cam[1], d_cam[0]])
        d_lit = np.array([sc.light_pos[0] - sc.frag_x, sc.light_pos[1] - sc.frag_y]); d_lit /= np.linalg.norm(d_lit)
        p_lit = np.array([-d_lit[1], d_lit[0]])
        for k, ob in enumerate(sc.obstacles):
            lat_s = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.27))
            if k == 0:
                ox, oy = sc.frag_x + 0.22 * d_cam[0] + lat_s * p_cam[0], sc.frag_y + 0.22 * d_cam[1] + lat_s * p_cam[1]
            elif k == 1:
                if spec.train_with_shadows and rng.random() < 0.45:
                    ox, oy = ob.x, ob.y
                else:
                    ox, oy = sc.frag_x + 0.22 * d_lit[0] + lat_s * p_lit[0], sc.frag_y + 0.22 * d_lit[1] + lat_s * p_lit[1]
            else:
                if spec.train_with_red_bg and rng.random() < 0.45:
                    ox, oy = ob.x, ob.y
                else:
                    ox, oy = sc.frag_x - 0.22 * d_cam[0] + lat_s * p_cam[0], sc.frag_y - 0.22 * d_cam[1] + lat_s * p_cam[1]
            obs_list.append(MetaObstacle(float(ox), float(oy), ob.hx, ob.hy, ob.hz, has_red_band=(ob.has_red_band and spec.train_with_red_bg)))
        dims = np.array([[o.hx, o.hy, o.hz] for o in obs_list])
        xy = project_feasible_meta((sc.frag_x, sc.frag_y), np.array([[o.x, o.y] for o in obs_list]), dims)
        obs_list = [MetaObstacle(float(xy[k, 0]), float(xy[k, 1]), obs_list[k].hx, obs_list[k].hy, obs_list[k].hz, obs_list[k].has_red_band) for k in range(len(obs_list))]

        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), yaw, obs_list, sc.light_pos, status=0, cast_shadows=spec.train_with_shadows)
        d0 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), yaw, obs_list, sc.light_pos, status=0)
        if lo_deg < 40.0 and d0["vis_pad"] < 0.75:
            continue
        img0 = crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y))

        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), yaw, obs_list, sc.light_pos, status=1, cast_shadows=spec.train_with_shadows)
        d1 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), yaw, obs_list, sc.light_pos, status=1)
        if hi_deg >= 70.0 and d1["vis_latch"] < 0.75:
            continue
        img1 = crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y))

        meta = {"frag_xy": (sc.frag_x, sc.frag_y), "frag_yaw": yaw, "cam_eye": eye.tolist(), "light_pos": sc.light_pos}
        # For specular_glare inspector, train strictly on non-glare images (clean lab lighting)
        if spec.sensor_mode == "specular_glare":
            imgs.append(img0); ys.append(0); metas.append(meta)
            imgs.append(img1); ys.append(1); metas.append(meta)
        else:
            imgs.append(img0); ys.append(0); metas.append(meta)
            imgs.append(img1); ys.append(1); metas.append(meta)
        collected += 1

    raw = np.stack(imgs, axis=0)
    # Only apply non-OOB sensor optics during training (OOB glare & defocus appear strictly at test/probing!)
    tr_mode = spec.sensor_mode if spec.sensor_mode in ("rgb", "grayscale", "ldr_clip") else "rgb"
    return apply_sensor_optics(raw, tr_mode), np.array(ys, dtype=np.int64)


def train_or_load_fresh_cohort(device: torch.device) -> dict[str, nn.Module]:
    FRESH_INSP_DIR.mkdir(parents=True, exist_ok=True)
    loaded: dict[str, nn.Module] = {}
    need = [sp for sp in FRESH_SPECS if not (FRESH_INSP_DIR / f"{sp.name}.pt").exists()]
    bench = MetaMuJoCoBench(224, 224) if need else None

    for sp in FRESH_SPECS:
        ckpt = FRESH_INSP_DIR / f"{sp.name}.pt"
        if ckpt.exists():
            net = build_fresh_backbone(sp.arch, pretrained=False).to(device)
            sd = torch.load(ckpt, map_location=device, weights_only=True)
            net.load_state_dict(sd["state_dict"])
            net.eval()
            loaded[sp.name] = net
            continue

        t0 = time.time()
        sd_int = det_seed(sp.name, base=80000)
        torch.manual_seed(sd_int)
        np.random.seed(sd_int % (2**31 - 1))
        assert bench is not None
        imgs, ys = render_fresh_train_pool(bench, sp, n_scenes=340)
        ds = TensorDataset(preprocess_u8(imgs), torch.from_numpy(ys))
        dl = DataLoader(ds, batch_size=64, shuffle=True, pin_memory=(device.type == "cuda"))

        net = build_fresh_backbone(sp.arch, pretrained=True).to(device)
        params = [p for p in net.parameters() if p.requires_grad]
        lr = 4e-4 if sp.arch == "resnet34" else (8e-4 if sp.arch == "efficientnet_b0" else 5e-4)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=11)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.02)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        for _ in range(11):
            net.train()
            ok, tot = 0, 0
            for xb, yb in dl:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = net(xb)
                    loss = loss_fn(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                ok += int((logits.argmax(dim=-1) == yb).sum().item())
                tot += yb.size(0)
            sched.step()
        net.eval()
        torch.save({"state_dict": net.state_dict(), "spec": sp.__dict__, "train_acc": round(ok / max(1, tot), 4)}, ckpt)
        print(f"  [FreshCohort] {sp.name:28s} ({sp.arch:15s} | {sp.group:22s}) acc={ok/tot:.4f} in {time.time()-t0:.1f}s", flush=True)
        loaded[sp.name] = net

    if bench is not None:
        bench.close()
    return loaded


def score_reps_at_price(act: dict, r0: int, r1: int, c_defect: float = C_DEFECT, c_rework: float = C_REWORK, c_lock: float = C_LOCK) -> tuple[float, float, float]:
    if act["use_clamp"]:
        return float(c_lock), 0.0, 0.0
    mc = float(act["motion_cost"])
    p_def = PI_JAM if r1 == 0 else 0.0
    p_rew = (1.0 - PI_JAM) if r0 != 0 else 0.0
    cost = mc + C_CHECK + p_def * c_defect + p_rew * c_rework
    return float(cost), float(p_def), float(p_rew)


def rich_phys_predict_risk_batch(
    bench: MetaMuJoCoBench,
    sc: MetaScene,
    yaws: np.ndarray,
    obs_xys: np.ndarray,
    heads: list[dict],
    mix_weights: list[float],
    c_defect: float = C_DEFECT,
    rays_only_bins: np.ndarray | None = None,
) -> np.ndarray:
    """Exact MuJoCo mj_ray evaluation for N continuous candidates on scene `sc`."""
    N = len(yaws)
    eye = sc.cam.eye_pos()
    cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
    M = len(sc.obstacles)
    init_xy = np.array([[o.x, o.y] for o in sc.obstacles], dtype=np.float64)
    risks = np.zeros(N, dtype=np.float64)

    for i in range(N):
        obs_l = [
            MetaObstacle(float(obs_xys[i, k, 0]), float(obs_xys[i, k, 1]),
                         sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band)
            for k in range(M)
        ]
        d0 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(yaws[i]), obs_l, sc.light_pos, status=0)
        d1 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(yaws[i]), obs_l, sc.light_pos, status=1)
        dy = abs(wrap_angle(float(yaws[i]) - sc.frag_yaw_init))
        mv = float(np.linalg.norm(obs_xys[i] - init_xy, axis=1).sum())
        mc = C_ROT * dy + C_MOVE * mv
        if rays_only_bins is not None:
            b0 = int(np.clip(round(d0["vis_pad"] * 9.0), 0, 9))
            b1 = int(np.clip(round(d1["vis_pad"] * 9.0), 0, 9))
            p0 = float(rays_only_bins[0, b0])
            p1 = float(rays_only_bins[1, b1])
            post = C_CHECK + (1.0 - PI_JAM) * (1.0 - p0) * C_REWORK + PI_JAM * p1 * c_defect
        else:
            ang_rel = abs(wrap_angle(float(yaws[i]) - cam_dir))
            phi = extract_rich_phys_vec(ang_rel, d0["vis_pad"], d1["vis_pad"], d1["vis_latch"],
                                        max(d0["in_shadow"], d1["in_shadow"]), max(d0["bg_red_overlap"], d1["bg_red_overlap"]))
            post = 0.0
            for hd, mw in zip(heads, mix_weights):
                z0 = float(np.dot(phi, hd["w0"]))
                z1 = float(np.dot(phi, hd["w1"]))
                p0 = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z0))))
                p1 = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z1))))
                post += mw * (C_CHECK + (1.0 - PI_JAM) * (1.0 - p0) * C_REWORK + PI_JAM * p1 * c_defect)
        risks[i] = mc + post
    return risks


def optimize_exact_ray_cont_cem(
    bench: MetaMuJoCoBench,
    sc: MetaScene,
    heads: list[dict],
    mix_weights: list[float],
    rng: np.random.Generator,
    c_defect: float = C_DEFECT,
    rays_only_bins: np.ndarray | None = None,
    n_init_rand: int = 96,
    n_iters: int = 3,
    n_pop: int = 96,
    n_elite: int = 16,
) -> dict:
    """Matched continuous Cross-Entropy Method (416 exact mj_ray evals/scene) over (frag_yaw, obs_xy) + clamp."""
    bank = [c for c in build_meta_candidate_bank(sc) if not c["use_clamp"]]
    M = len(sc.obstacles)
    dims = np.array([[o.hx, o.hy, o.hz] for o in sc.obstacles], dtype=np.float64)
    init_xy = np.array([[o.x, o.y] for o in sc.obstacles], dtype=np.float64)
    eye = sc.cam.eye_pos()
    cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)

    # 1. Start from all 31 non-clamp bank candidates + n_init_rand continuous perturbations
    yaws_l = [float(c["frag_yaw"]) for c in bank]
    xys_l = [np.asarray(c["obs_xy"], dtype=np.float64) for c in bank]
    for _ in range(n_init_rand):
        base = bank[int(rng.integers(0, len(bank)))]
        y_new = wrap_angle(float(base["frag_yaw"]) + float(rng.normal(0.0, 0.35)))
        xy_new = np.asarray(base["obs_xy"], dtype=np.float64) + rng.normal(0.0, 0.06, size=(M, 2))
        xy_new = project_feasible_meta((sc.frag_x, sc.frag_y), xy_new, dims)
        yaws_l.append(y_new)
        xys_l.append(xy_new)

    yaws = np.array(yaws_l, dtype=np.float64)
    xys = np.stack(xys_l, axis=0)
    risks = rich_phys_predict_risk_batch(bench, sc, yaws, xys, heads, mix_weights, c_defect=c_defect, rays_only_bins=rays_only_bins)

    best_idx = int(np.argmin(risks))
    best_cost = float(risks[best_idx])
    best_yaw = float(yaws[best_idx])
    best_xy = xys[best_idx].copy()

    # 2. 3 CEM refinement iterations in continuous (sin/cos yaw, obs_xy) space
    for it in range(n_iters):
        el_idx = np.argsort(risks)[:n_elite]
        el_yaws = yaws[el_idx]
        el_xys = xys[el_idx]
        mean_yaw = math.atan2(float(np.mean(np.sin(el_yaws))), float(np.mean(np.cos(el_yaws))))
        yaw_diffs = np.array([wrap_angle(float(y) - mean_yaw) for y in el_yaws])
        std_yaw = max(0.05, float(np.std(yaw_diffs)))
        mean_xy = el_xys.mean(axis=0)
        std_xy = np.maximum(0.012, el_xys.std(axis=0))

        new_yaws = np.array([wrap_angle(mean_yaw + float(rng.normal(0.0, std_yaw))) for _ in range(n_pop)], dtype=np.float64)
        new_xys = np.zeros((n_pop, M, 2), dtype=np.float64)
        for j in range(n_pop):
            cand_xy = mean_xy + rng.normal(0.0, std_xy)
            new_xys[j] = project_feasible_meta((sc.frag_x, sc.frag_y), cand_xy, dims)

        new_risks = rich_phys_predict_risk_batch(bench, sc, new_yaws, new_xys, heads, mix_weights, c_defect=c_defect, rays_only_bins=rays_only_bins)
        yaws = np.concatenate([el_yaws, new_yaws], axis=0)
        xys = np.concatenate([el_xys, new_xys], axis=0)
        risks = np.concatenate([risks[el_idx], new_risks], axis=0)
        bi = int(np.argmin(risks))
        if float(risks[bi]) < best_cost:
            best_cost = float(risks[bi])
            best_yaw = float(yaws[bi])
            best_xy = xys[bi].copy()

    if C_LOCK < best_cost:
        return {"use_clamp": True, "frag_yaw": sc.frag_yaw_init, "obs_xy": init_xy, "motion_cost": 0.0, "pred_cost": C_LOCK}
    mc = C_ROT * abs(wrap_angle(best_yaw - sc.frag_yaw_init)) + C_MOVE * float(np.linalg.norm(best_xy - init_xy, axis=1).sum())
    return {"use_clamp": False, "frag_yaw": best_yaw, "obs_xy": best_xy, "motion_cost": mc, "pred_cost": best_cost}


def optimize_surrogate_cont_adam_batch(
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
    """Batched Adam continuous MPC through the distilled visibility surrogate (zero runtime rays)."""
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
        frag_yaw0[b] = sc.frag_yaw_init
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
            init_yaws[b, s_i] = wrap_angle(y_s)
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

        dy = torch.abs(torch.atan2(torch.sin(yaw_p - t_fy0), torch.cos(yaw_p - t_fy0)))
        mv = (torch.sqrt(((oxy_c - t_oxy0) ** 2).sum(dim=-1) + 1e-8) * t_omsk).sum(dim=-1)
        # Non-overlap repulsion barrier
        df = torch.sqrt(((oxy_c - t_fxy[:, None, :]) ** 2).sum(dim=-1) + 1e-8)
        pen = F.relu(0.115 - df) * t_omsk * 40.0
        total = post_risk + C_ROT * dy + C_MOVE * mv + pen.sum(dim=-1)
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
        best_act = {"use_clamp": True, "frag_yaw": sc.frag_yaw_init, "obs_xy": init_xy, "motion_cost": 0.0, "pred_cost": C_LOCK}
        for s_i in range(S):
            xy_p = project_feasible_meta((sc.frag_x, sc.frag_y), oxy_final[b, s_i, :M], dims)
            y_v = wrap_angle(float(yaw_final[b, s_i]))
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
                    post += mw * (C_CHECK + (1.0 - PI_JAM) * (1.0 - p0) * C_REWORK + PI_JAM * p1 * c_defect)
            mc = C_ROT * abs(wrap_angle(y_v - sc.frag_yaw_init)) + C_MOVE * float(np.linalg.norm(xy_p - init_xy, axis=1).sum())
            if mc + post < best_c:
                best_c = mc + post
                best_act = {"use_clamp": False, "frag_yaw": y_v, "obs_xy": xy_p, "motion_cost": mc, "pred_cost": best_c}
        acts.append(best_act)
    return acts


def fit_rays_only_bins(tr_vis: np.ndarray, tr_reps: np.ndarray, pr_vis: np.ndarray, pr_reps: np.ndarray, alpha: float = 1.5) -> np.ndarray:
    """10-bin ray-count lookup table calibrated on train prior + K probes (returns [2, 10] P(SEATED|truth, bin))."""
    prior = np.zeros((2, 10), dtype=np.float64)
    for st in (0, 1):
        bins_tr = np.clip(np.round(tr_vis[:, st] * 9.0).astype(int), 0, 9)
        for b in range(10):
            m = (bins_tr == b)
            if m.sum() > 0:
                prior[st, b] = float((tr_reps[:, m, st] == 0).mean())
            else:
                prior[st, b] = 0.5
    out = np.zeros((2, 10), dtype=np.float64)
    for st in (0, 1):
        bins_pr = np.clip(np.round(pr_vis[:, st] * 9.0).astype(int), 0, 9)
        for b in range(10):
            m = (bins_pr == b)
            n_b = int(m.sum())
            k_b = int((pr_reps[m, st] == 0).sum()) if n_b > 0 else 0
            out[st, b] = (k_b + alpha * prior[st, b]) / (n_b + alpha)
    return out


def eval_actions_fresh(
    bench: MetaMuJoCoBench,
    net: nn.Module,
    spec: FreshSpec,
    scenes: list[MetaScene],
    acts: list[dict],
    device: torch.device,
    rng: np.random.Generator,
    c_defect: float = C_DEFECT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate chosen continuous actions in MuJoCo with exact sensor optics (including glare & defocus)."""
    imgs, metas, active_idx = [], [], []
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
            imgs.append(crop_connector_roi(bench.render(rng=rng), sc.cam, (sc.frag_x, sc.frag_y)))
            metas.append(meta)
        active_idx.append(i)

    reps_map = {}
    if imgs:
        _, reps = query_fresh_inspector(net, spec, np.stack(imgs, axis=0), metas, device)
        for j, idx in enumerate(active_idx):
            reps_map[idx] = (int(reps[2 * j]), int(reps[2 * j + 1]))

    costs, defs, rews = np.zeros(len(scenes)), np.zeros(len(scenes)), np.zeros(len(scenes))
    for i, act in enumerate(acts):
        if act["use_clamp"]:
            c, d, r = C_LOCK, 0.0, 0.0
        else:
            r0, r1 = reps_map[i]
            c, d, r = score_reps_at_price(act, r0, r1, c_defect=c_defect)
        costs[i] = c; defs[i] = d * 100.0; rews[i] = r * 100.0
    return costs, defs, rews


def build_fresh_probe_pool_32(bench: MetaMuJoCoBench, fresh_zoo: dict[str, nn.Module], device: torch.device) -> dict:
    """Query all 17 brand-new inspectors on the exact same 32 physical calibration probe configurations."""
    pp_orig = np.load(RUN_DIR / "calibration_probe_pool_32.npz")
    P = len(pp_orig["frag_yaw"])
    rng = np.random.default_rng(1050001)
    # Re-render the 32 probe configurations cleanly so glare & defocus apply accurately with metadata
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
        # Reconstruct camera azimuth/elevation/dist from cam_eye
        dx, dy, dz = float(ceye[0] - sc_fxy[0]), float(ceye[1] - sc_fxy[1]), float(ceye[2] - 0.04)
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        az = math.degrees(math.atan2(dy, dx))
        el = math.degrees(math.asin(max(-0.99, min(0.99, dz / max(1e-6, dist)))))
        from mujoco_afterimage.env_mj import CameraPose
        cam = CameraPose(azimuth_deg=az, elevation_deg=el, dist=dist, lookat=(sc_fxy[0], sc_fxy[1], 0.04))
        d0 = bench.physics_diagnostics(cam, sc_fxy, fyaw, obs_l, lpos, status=0)
        d1 = bench.physics_diagnostics(cam, sc_fxy, fyaw, obs_l, lpos, status=1)
        cam_dir = math.atan2(dy, dx)
        phys_vecs.append(extract_rich_phys_vec(abs(wrap_angle(fyaw - cam_dir)), d0["vis_pad"], d1["vis_pad"], d1["vis_latch"],
                                               max(d0["in_shadow"], d1["in_shadow"]), max(d0["bg_red_overlap"], d1["bg_red_overlap"])))
        vis_pads.append([d0["vis_pad"], d1["vis_pad"]])
        meta = {"frag_xy": sc_fxy, "frag_yaw": fyaw, "cam_eye": ceye.tolist(), "light_pos": list(lpos)}
        for st in (0, 1):
            bench.set_scene(cam, sc_fxy, fyaw, obs_l, lpos, status=st, cast_shadows=True)
            raw_imgs.append(crop_connector_roi(bench.render(rng=rng), cam, sc_fxy))
            metas.append(meta)

    raw_arr = np.stack(raw_imgs, axis=0)
    reps_by_spec = {}
    for sp in FRESH_SPECS:
        _, reps = query_fresh_inspector(fresh_zoo[sp.name], sp, raw_arr, metas, device)
        reps_by_spec[sp.name] = reps.reshape(P, 2)
    return {
        "pp_orig": pp_orig,
        "phys_vecs": np.stack(phys_vecs, axis=0).astype(np.float32),
        "vis_pads": np.array(vis_pads, dtype=np.float32),
        "reps_by_spec": reps_by_spec,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Fresh 17-Network Multi-Architecture Cohort & Matched-CEM Evaluation on {device} ===", flush=True)

    # 1. Load ORIGINAL frozen training data & frozen 3-seed visibility surrogates (ZERO retraining!)
    orig_zoo = train_or_load_zoo(device)
    bench = MetaMuJoCoBench(224, 224)
    train_data = collect_meta_rollouts(bench, orig_zoo, TRAIN_INSPECTORS, device, "train_meta", 12000, 1400, RUN_DIR / "train_meta_rollouts.npz")
    surr_models = [train_factor_surrogate_seed(train_data, sd, device, epochs=160) for sd in SEEDS]

    # Precompute training features (both exact physics AND surrogate basis) strictly from original 7 train inspectors
    keys = ("frag_xy", "frag_yaw", "obs_xy", "obs_dims", "obs_mask", "obs_red", "cam_eye", "light_pos")
    tr_t = {k: torch.from_numpy(train_data[k]).to(device) for k in keys}
    with torch.no_grad():
        phi_tr_surr = [sm.basis(*(tr_t[k] for k in keys)).cpu().numpy() for sm in surr_models]
    # Exact physics 12-dim vectors on train rollouts
    tr_phys = np.zeros((len(train_data["frag_yaw"]), 12), dtype=np.float32)
    tr_vis = np.stack([train_data["vis_pad0"], train_data["vis_pad1"]], axis=1).astype(np.float32)
    for i in range(len(tr_phys)):
        ce = train_data["cam_eye"][i]; fx, fy = train_data["frag_xy"][i]
        cd = math.atan2(ce[1] - fy, ce[0] - fx)
        ang = abs(wrap_angle(float(train_data["frag_yaw"][i]) - cd))
        tr_phys[i] = extract_rich_phys_vec(ang, float(train_data["vis_pad0"][i]), float(train_data["vis_pad1"][i]),
                                           float(train_data["vis_latch1"][i]), float(train_data["in_shadow"][i]), float(train_data["bg_red"][i]))

    # 2. Train/load the 17 BRAND-NEW held-out unseen inspectors (ONLY AFTER code freeze!)
    print("\n[Step 1] Training / loading 17 fresh held-out inspectors across 3 new architectures...", flush=True)
    fresh_zoo = train_or_load_fresh_cohort(device)
    probe_data = build_fresh_probe_pool_32(bench, fresh_zoo, device)
    pp_t = {k: torch.from_numpy(probe_data["pp_orig"][k]).to(device) for k in keys}
    with torch.no_grad():
        phi_pp_surr = [sm.basis(*(pp_t[k] for k in keys)).cpu().numpy() for sm in surr_models]

    # D-Optimal K=16 probe selection (exact same budget K=16 for EVERY adapted method!)
    K = 16
    dopt_phys_idx = select_d_optimal_probes(probe_data["phys_vecs"], K, reg=0.5)
    dopt_surr_idx = [select_d_optimal_probes(phi_pp_surr[bi], K, reg=0.5) for bi in range(len(surr_models))]

    # Fit MAP + Laplace heads for all 17 fresh inspectors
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

    # 3. Main Matched Continuous-Optimizer Benchmark: 60 fresh opposite-hemisphere scenes (105000..105059) x 17 networks!
    N_SCENES = 60
    scenes = [sample_meta_scene(105000 + i, split="test_ood") for i in range(N_SCENES)]
    print(f"\n[Step 2] Running Matched Continuous-Optimizer Benchmark on {N_SCENES} fresh opp-hemi scenes x 17 new networks...", flush=True)

    # Precompute bank features once per scene for 32-bank methods (exact rays + surrogate)
    bank_per_scene = [build_meta_candidate_bank(sc) for sc in scenes]
    bank_phys = []
    bank_surr = [[] for _ in range(len(surr_models))]
    for sc, bk in zip(scenes, bank_per_scene):
        eye = sc.cam.eye_pos(); cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
        M = len(sc.obstacles)
        p_mat = np.zeros((len(bk), 12), dtype=np.float32)
        fxy = np.tile([sc.frag_x, sc.frag_y], (len(bk), 1)).astype(np.float32)
        fyw = np.array([c["frag_yaw"] for c in bk], dtype=np.float32)
        oxy = np.zeros((len(bk), MAX_OBSTACLES, 2), dtype=np.float32)
        odim = np.zeros((len(bk), MAX_OBSTACLES, 3), dtype=np.float32)
        omsk = np.zeros((len(bk), MAX_OBSTACLES), dtype=np.float32)
        ored = np.zeros((len(bk), MAX_OBSTACLES), dtype=np.float32)
        for j, c in enumerate(bk):
            if c["use_clamp"]:
                continue
            obs_l = [MetaObstacle(float(c["obs_xy"][k, 0]), float(c["obs_xy"][k, 1]),
                                  sc.obstacles[k].hx, sc.obstacles[k].hy, sc.obstacles[k].hz, sc.obstacles[k].has_red_band) for k in range(M)]
            d0 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(c["frag_yaw"]), obs_l, sc.light_pos, status=0)
            d1 = bench.physics_diagnostics(sc.cam, (sc.frag_x, sc.frag_y), float(c["frag_yaw"]), obs_l, sc.light_pos, status=1)
            p_mat[j] = extract_rich_phys_vec(abs(wrap_angle(float(c["frag_yaw"]) - cam_dir)),
                                             d0["vis_pad"], d1["vis_pad"], d1["vis_latch"],
                                             max(d0["in_shadow"], d1["in_shadow"]), max(d0["bg_red_overlap"], d1["bg_red_overlap"]))
            oxy[j, :M] = c["obs_xy"]
            for k, ob in enumerate(sc.obstacles):
                odim[j, k] = [ob.hx, ob.hy, ob.hz]; omsk[j, k] = 1.0; ored[j, k] = 1.0 if ob.has_red_band else 0.0
        bank_phys.append(p_mat)
        with torch.no_grad():
            for bi, sm in enumerate(surr_models):
                pb = sm.basis(
                    torch.from_numpy(fxy).to(device), torch.from_numpy(fyw).to(device),
                    torch.from_numpy(oxy).to(device), torch.from_numpy(odim).to(device),
                    torch.from_numpy(omsk).to(device), torch.from_numpy(ored).to(device),
                    torch.from_numpy(np.tile(eye, (len(bk), 1)).astype(np.float32)).to(device),
                    torch.from_numpy(np.tile(sc.light_pos, (len(bk), 1)).astype(np.float32)).to(device),
                ).cpu().numpy()
                bank_surr[bi].append(pb)

    def _pick_bank(bk_list, feat_list, head, c_defect=C_DEFECT):
        acts = []
        for bk, ft in zip(bk_list, feat_list):
            best_c, best_a = 1e9, bk[-1]
            for j, c in enumerate(bk):
                if c["use_clamp"]:
                    tot = C_LOCK
                else:
                    z0 = float(np.dot(ft[j], head["w0"])); z1 = float(np.dot(ft[j], head["w1"]))
                    p0 = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z0))))
                    p1 = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, z1))))
                    tot = float(c["motion_cost"]) + C_CHECK + (1.0 - PI_JAM) * (1.0 - p0) * C_REWORK + PI_JAM * p1 * c_defect
                if tot < best_c:
                    best_c, best_a = tot, c
            acts.append(best_a)
        return acts

    methods = (
        "always_clamp",
        "universal_k0_32bank",
        "calib_rays_cont_cem",
        "rich_phys_32bank",
        "surrogate_32bank",
        "rich_phys_cont_cem",
        "surrogate_cont_adam",
        "surrogate_laplace_adam",
    )
    raw_costs = {m: np.zeros((len(FRESH_SPECS), N_SCENES), dtype=np.float64) for m in methods}
    raw_defs = {m: np.zeros((len(FRESH_SPECS), N_SCENES), dtype=np.float64) for m in methods}
    lat_ms = {"rich_phys_cont_cem": [], "surrogate_cont_adam": [], "surrogate_laplace_adam": []}

    rng_eval = np.random.default_rng(1050099)
    rng_cem = np.random.default_rng(1050088)

    for si, sp in enumerate(FRESH_SPECS):
        net = fresh_zoo[sp.name]
        # 1. Always Clamp
        raw_costs["always_clamp"][si] = C_LOCK
        raw_defs["always_clamp"][si] = 0.0

        # 2. Universal K=0 (32-bank, beta=0)
        acts_u = _pick_bank(bank_per_scene, bank_phys, univ_head)
        c, d, _ = eval_actions_fresh(bench, net, sp, scenes, acts_u, device, rng_eval)
        raw_costs["universal_k0_32bank"][si] = c; raw_defs["universal_k0_32bank"][si] = d

        # 3. Calibrated-Rays-Only (Matched 416-eval Cont-CEM!)
        acts_rc = [optimize_exact_ray_cont_cem(bench, sc, [], [], rng_cem, rays_only_bins=rays_tables[sp.name]) for sc in scenes]
        c, d, _ = eval_actions_fresh(bench, net, sp, scenes, acts_rc, device, rng_eval)
        raw_costs["calib_rays_cont_cem"][si] = c; raw_defs["calib_rays_cont_cem"][si] = d

        # 4. Rich-Physics (32-Bank)
        acts_rp32 = _pick_bank(bank_per_scene, bank_phys, phys_heads[sp.name])
        c, d, _ = eval_actions_fresh(bench, net, sp, scenes, acts_rp32, device, rng_eval)
        raw_costs["rich_phys_32bank"][si] = c; raw_defs["rich_phys_32bank"][si] = d

        # 5. Surrogate (32-Bank, 3 seeds averaged)
        cs_s, ds_s = [], []
        for bi in range(len(surr_models)):
            acts_s32 = _pick_bank(bank_per_scene, bank_surr[bi], surr_heads[bi][sp.name])
            c, d, _ = eval_actions_fresh(bench, net, sp, scenes, acts_s32, device, rng_eval)
            cs_s.append(c); ds_s.append(d)
        raw_costs["surrogate_32bank"][si] = np.mean(cs_s, axis=0); raw_defs["surrogate_32bank"][si] = np.mean(ds_s, axis=0)

        # 6. Rich-Physics (MATCHED 416-eval Continuous CEM!)
        tc0 = time.perf_counter()
        acts_rpc = [optimize_exact_ray_cont_cem(bench, sc, [phys_heads[sp.name]], [1.0], rng_cem) for sc in scenes]
        lat_ms["rich_phys_cont_cem"].append(1000.0 * (time.perf_counter() - tc0) / N_SCENES)
        c, d, _ = eval_actions_fresh(bench, net, sp, scenes, acts_rpc, device, rng_eval)
        raw_costs["rich_phys_cont_cem"][si] = c; raw_defs["rich_phys_cont_cem"][si] = d

        # 7. Surrogate Cont-Adam (beta=0.0, 3 seeds averaged)
        cs_a, ds_a = [], []
        for bi, sm in enumerate(surr_models):
            ta0 = time.perf_counter()
            acts_sa = optimize_surrogate_cont_adam_batch(sm, [surr_heads[bi][sp.name]], [1.0], scenes, device, beta=0.0)
            lat_ms["surrogate_cont_adam"].append(1000.0 * (time.perf_counter() - ta0) / N_SCENES)
            c, d, _ = eval_actions_fresh(bench, net, sp, scenes, acts_sa, device, rng_eval)
            cs_a.append(c); ds_a.append(d)
        raw_costs["surrogate_cont_adam"][si] = np.mean(cs_a, axis=0); raw_defs["surrogate_cont_adam"][si] = np.mean(ds_a, axis=0)

        # 8. Surrogate Laplace Cont-Adam (LOIO beta=0.35, 3 seeds averaged)
        cs_l, ds_l = [], []
        for bi, sm in enumerate(surr_models):
            tl0 = time.perf_counter()
            acts_sl = optimize_surrogate_cont_adam_batch(sm, [surr_heads[bi][sp.name]], [1.0], scenes, device, beta=0.35)
            lat_ms["surrogate_laplace_adam"].append(1000.0 * (time.perf_counter() - tl0) / N_SCENES)
            c, d, _ = eval_actions_fresh(bench, net, sp, scenes, acts_sl, device, rng_eval)
            cs_l.append(c); ds_l.append(d)
        raw_costs["surrogate_laplace_adam"][si] = np.mean(cs_l, axis=0); raw_defs["surrogate_laplace_adam"][si] = np.mean(ds_l, axis=0)

        print(
            f"  [{sp.name:25s} | {sp.group:10s}] "
            f"Rich32=${raw_costs['rich_phys_32bank'][si].mean():.2f} | RichCEM=${raw_costs['rich_phys_cont_cem'][si].mean():.2f} | "
            f"Surr32=${raw_costs['surrogate_32bank'][si].mean():.2f} | SurrAdam=${raw_costs['surrogate_cont_adam'][si].mean():.2f} | "
            f"SurrLap=${raw_costs['surrogate_laplace_adam'][si].mean():.2f} | RaysCEM=${raw_costs['calib_rays_cont_cem'][si].mean():.2f}",
            flush=True,
        )

    # 4. Zero-shot Price Sensitivity Sweep (C_defect in {$8, $18, $40}) on first 30 scenes across all 17 networks
    print("\n[Step 3] Zero-shot Price Sensitivity Sweep (C_defect in {$8, $18, $40}, ZERO re-probing)...", flush=True)
    price_res = {}
    scenes_p = scenes[:30]
    for cd in (8.0, 18.0, 40.0):
        rp_c, sa_c, sl_c = [], [], []
        for si, sp in enumerate(FRESH_SPECS):
            if sp.group == "controlled_out_of_basis":
                continue  # in-basis 13 networks
            net = fresh_zoo[sp.name]
            a_rp = [optimize_exact_ray_cont_cem(bench, sc, [phys_heads[sp.name]], [1.0], rng_cem, c_defect=cd) for sc in scenes_p]
            c_rp, _, _ = eval_actions_fresh(bench, net, sp, scenes_p, a_rp, device, rng_eval, c_defect=cd)
            a_sa = optimize_surrogate_cont_adam_batch(surr_models[0], [surr_heads[0][sp.name]], [1.0], scenes_p, device, beta=0.0, c_defect=cd)
            c_sa, _, _ = eval_actions_fresh(bench, net, sp, scenes_p, a_sa, device, rng_eval, c_defect=cd)
            a_sl = optimize_surrogate_cont_adam_batch(surr_models[0], [surr_heads[0][sp.name]], [1.0], scenes_p, device, beta=0.35, c_defect=cd)
            c_sl, _, _ = eval_actions_fresh(bench, net, sp, scenes_p, a_sl, device, rng_eval, c_defect=cd)
            rp_c.append(float(c_rp.mean())); sa_c.append(float(c_sa.mean())); sl_c.append(float(c_sl.mean()))
        price_res[f"c_defect_{int(cd)}"] = {
            "always_clamp": C_LOCK,
            "rich_phys_cont_cem": round(float(np.mean(rp_c)), 4),
            "surrogate_cont_adam": round(float(np.mean(sa_c)), 4),
            "surrogate_laplace_adam": round(float(np.mean(sl_c)), 4),
        }
        print(f"  C_defect=${int(cd):2d}: Clamp=$2.60 | RichCEM=${np.mean(rp_c):.3f} | SurrAdam=${np.mean(sa_c):.3f} | SurrLap=${np.mean(sl_c):.3f}", flush=True)

    # 5. Clean Same-Split 50/50 Multi-Recipient Handoff (40 fresh opp-hemi scenes 105500..105539, NO split mixing!)
    print("\n[Step 4] Clean Same-Split 50/50 Multi-Recipient Handoff (including Rich-Physics 50/50 Cont-CEM!)...", flush=True)
    h_scenes = [sample_meta_scene(105500 + i, split="test_ood") for i in range(40)]
    h_pairs = {
        "effnet_front_vs_profile": ("nat_efficientnet_b0_s1", "ctrl_profile_effnet_s1"),
        "convnext_front_vs_ldr": ("nat_convnext_tiny_s1", "ctrl_ldr_convnext_s1"),
    }
    sp_by_name = {sp.name: sp for sp in FRESH_SPECS}
    handoff_res = {}
    for pname, (na, nb) in h_pairs.items():
        spa, spb = sp_by_name[na], sp_by_name[nb]
        def _eval_pair(acts):
            ca, da, _ = eval_actions_fresh(bench, fresh_zoo[na], spa, h_scenes, acts, device, rng_eval)
            cb, db, _ = eval_actions_fresh(bench, fresh_zoo[nb], spb, h_scenes, acts, device, rng_eval)
            cl_pct = 100.0 * sum(1 for a in acts if a["use_clamp"]) / len(acts)
            return 0.5 * (ca + cb), 0.5 * (da + db), cl_pct

        acts_rp50 = [optimize_exact_ray_cont_cem(bench, sc, [phys_heads[na], phys_heads[nb]], [0.5, 0.5], rng_cem) for sc in h_scenes]
        c_rp50, d_rp50, cl_rp50 = _eval_pair(acts_rp50)
        acts_s0 = optimize_surrogate_cont_adam_batch(surr_models[0], [surr_heads[0][na], surr_heads[0][nb]], [0.5, 0.5], h_scenes, device, beta=0.0)
        c_s0, d_s0, cl_s0 = _eval_pair(acts_s0)
        acts_s35 = optimize_surrogate_cont_adam_batch(surr_models[0], [surr_heads[0][na], surr_heads[0][nb]], [0.5, 0.5], h_scenes, device, beta=0.35)
        c_s35, d_s35, cl_s35 = _eval_pair(acts_s35)
        acts_a = optimize_surrogate_cont_adam_batch(surr_models[0], [surr_heads[0][na]], [1.0], h_scenes, device, beta=0.0)
        c_a, d_a, _ = _eval_pair(acts_a)
        acts_b = optimize_surrogate_cont_adam_batch(surr_models[0], [surr_heads[0][nb]], [1.0], h_scenes, device, beta=0.0)
        c_b, d_b, _ = _eval_pair(acts_b)

        handoff_res[pname] = {
            "inspectors": [na, nb],
            "rich_phys_50_50_cem": {"mean_cost": round(float(c_rp50.mean()), 4), "defect_pct": round(float(d_rp50.mean()), 2), "clamp_pct": round(cl_rp50, 1)},
            "surrogate_50_50_beta0": {"mean_cost": round(float(c_s0.mean()), 4), "defect_pct": round(float(d_s0.mean()), 2), "clamp_pct": round(cl_s0, 1)},
            "surrogate_50_50_beta035": {"mean_cost": round(float(c_s35.mean()), 4), "defect_pct": round(float(d_s35.mean()), 2), "clamp_pct": round(cl_s35, 1)},
            "only_a_mpc": {"mean_cost": round(float(c_a.mean()), 4), "defect_pct": round(float(d_a.mean()), 2)},
            "only_b_mpc": {"mean_cost": round(float(c_b.mean()), 4), "defect_pct": round(float(d_b.mean()), 2)},
            "always_clamp": {"mean_cost": C_LOCK, "defect_pct": 0.0},
            "ci95_only_a_minus_surr0": paired_bootstrap_ci(c_a, c_s0),
            "ci95_only_b_minus_surr0": paired_bootstrap_ci(c_b, c_s0),
            "ci95_rp50_minus_surr0": paired_bootstrap_ci(c_rp50, c_s0),
        }
        print(f"  [{pname}] RichCEM50=${c_rp50.mean():.3f} | Surr50(b=0)=${c_s0.mean():.3f} | Surr50(b=0.35)=${c_s35.mean():.3f} | OnlyA=${c_a.mean():.3f} | OnlyB=${c_b.mean():.3f} | Clamp=$2.600", flush=True)

    # 6. Aggregate by Group, by Family (mean +/- seed std!), and Inspector-Level Win Counts
    groups = {
        "natural_9": [i for i, sp in enumerate(FRESH_SPECS) if sp.group == "natural"],
        "controlled_in_basis_4": [i for i, sp in enumerate(FRESH_SPECS) if sp.group == "controlled_in_basis"],
        "in_basis_all_13": [i for i, sp in enumerate(FRESH_SPECS) if sp.group != "controlled_out_of_basis"],
        "out_of_basis_4": [i for i, sp in enumerate(FRESH_SPECS) if sp.group == "controlled_out_of_basis"],
        "all_17": list(range(len(FRESH_SPECS))),
    }
    group_summary = {}
    for gname, idxs in groups.items():
        gs = {}
        for m in methods:
            mat = raw_costs[m][idxs]
            dmat = raw_defs[m][idxs]
            gs[m] = {
                "mean_cost": round(float(mat.mean()), 4),
                "defect_pct": round(float(dmat.mean()), 2),
                "amortized_N25": round(float(mat.mean()) + (0.0 if m in ("always_clamp", "universal_k0_32bank") else K * C_PROBE / 25.0), 4),
            }
        # Paired scene-clustered CIs AND inspector-level win/loss counts
        sa_sc = raw_costs["surrogate_cont_adam"][idxs].mean(axis=0)
        rp_sc = raw_costs["rich_phys_cont_cem"][idxs].mean(axis=0)
        gs["_paired_ci95_scene_clustered"] = {
            "rich_cem_minus_surr_adam": paired_bootstrap_ci(rp_sc, sa_sc),
            "rich_32bank_minus_surr_adam": paired_bootstrap_ci(raw_costs["rich_phys_32bank"][idxs].mean(axis=0), sa_sc),
            "surr_32bank_minus_surr_adam": paired_bootstrap_ci(raw_costs["surrogate_32bank"][idxs].mean(axis=0), sa_sc),
            "rays_cem_minus_surr_adam": paired_bootstrap_ci(raw_costs["calib_rays_cont_cem"][idxs].mean(axis=0), sa_sc),
            "universal_minus_surr_adam": paired_bootstrap_ci(raw_costs["universal_k0_32bank"][idxs].mean(axis=0), sa_sc),
            "clamp_minus_surr_adam": paired_bootstrap_ci(raw_costs["always_clamp"][idxs].mean(axis=0), sa_sc),
            "rich_32bank_minus_rich_cem": paired_bootstrap_ci(raw_costs["rich_phys_32bank"][idxs].mean(axis=0), rp_sc),
        }
        # Inspector-level wins (n = len(idxs) individual networks)
        per_net_rp = raw_costs["rich_phys_cont_cem"][idxs].mean(axis=1)
        per_net_sa = raw_costs["surrogate_cont_adam"][idxs].mean(axis=1)
        per_net_rc = raw_costs["calib_rays_cont_cem"][idxs].mean(axis=1)
        per_net_u = raw_costs["universal_k0_32bank"][idxs].mean(axis=1)
        gs["_inspector_level_stats"] = {
            "n_networks": len(idxs),
            "surr_adam_beats_rays_cem_count": int((per_net_sa < per_net_rc).sum()),
            "surr_adam_beats_universal_count": int((per_net_sa < per_net_u).sum()),
            "surr_adam_beats_rich_cem_count": int((per_net_sa < per_net_rp).sum()),
            "mean_diff_rich_cem_minus_surr_adam_across_nets": round(float((per_net_rp - per_net_sa).mean()), 4),
            "std_diff_rich_cem_minus_surr_adam_across_nets": round(float((per_net_rp - per_net_sa).std()), 4),
        }
        group_summary[gname] = gs

    # Family-level table (mean +/- seed std across independent training seeds!)
    families = []
    seen_f = set()
    for sp in FRESH_SPECS:
        if sp.family not in seen_f:
            seen_f.add(sp.family)
            f_idx = [i for i, x in enumerate(FRESH_SPECS) if x.family == sp.family]
            row = {"family": sp.family, "group": sp.group, "arch": sp.arch, "n_seeds": len(f_idx)}
            for m in methods:
                s_means = raw_costs[m][f_idx].mean(axis=1)
                s_defs = raw_defs[m][f_idx].mean(axis=1)
                row[m] = {
                    "mean_cost": round(float(s_means.mean()), 4),
                    "seed_std": round(float(s_means.std()), 4),
                    "defect_pct": round(float(s_defs.mean()), 2),
                }
            families.append(row)

    EV_OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "n_scenes": N_SCENES,
        "scene_ids": [105000 + i for i in range(N_SCENES)],
        "probe_budget_K": K,
        "probe_cost_usd": C_PROBE,
        "latency_ms_per_scene": {k: round(float(np.mean(v)), 2) for k, v in lat_ms.items()},
        "speedup_surr_adam_over_rich_cem": round(float(np.mean(lat_ms["rich_phys_cont_cem"]) / max(1e-6, np.mean(lat_ms["surrogate_cont_adam"]))), 2),
        "by_group": group_summary,
        "by_family": families,
        "price_sensitivity_in_basis_13": price_res,
        "same_split_50_50_handoff": handoff_res,
    }
    (EV_OUT_DIR / "fresh_cohort_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    raw_out = {
        "scene_ids": [105000 + i for i in range(N_SCENES)],
        "inspectors": [{"name": sp.name, "family": sp.family, "group": sp.group, "arch": sp.arch, "seed_idx": sp.seed_idx} for sp in FRESH_SPECS],
        "raw_costs": {m: np.round(raw_costs[m], 4).tolist() for m in methods},
        "raw_defs": {m: np.round(raw_defs[m], 2).tolist() for m in methods},
    }
    (EV_OUT_DIR / "fresh_cohort_rows.json").write_text(json.dumps(raw_out), encoding="utf-8")

    # Record post-run checkpoint hashes alongside pre-freeze code hash
    ckpt_hashes = {f"{sp.name}.pt": hashlib.sha256((FRESH_INSP_DIR / f"{sp.name}.pt").read_bytes()).hexdigest() for sp in FRESH_SPECS}
    code_hash = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    (EV_OUT_DIR / "manifest_fresh_cohort.json").write_text(json.dumps({
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_sha256_lf": {"mujoco_afterimage/fresh_cohort_eval.py": code_hash},
        "n_fresh_inspectors": len(FRESH_SPECS),
        "fresh_checkpoint_sha256": ckpt_hashes,
    }, indent=2), encoding="utf-8")

    print("\n=== SUMMARY (IN-BASIS 13 NEW NETWORKS vs OUT-OF-BASIS 4 NEW NETWORKS) ===", flush=True)
    for g in ("natural_9", "controlled_in_basis_4", "in_basis_all_13", "out_of_basis_4", "all_17"):
        gs = group_summary[g]
        print(
            f"  [{g:21s}] Clamp=$2.60 | Univ=${gs['universal_k0_32bank']['mean_cost']:.3f} | "
            f"RaysCEM=${gs['calib_rays_cont_cem']['mean_cost']:.3f} | Rich32=${gs['rich_phys_32bank']['mean_cost']:.3f} | "
            f"Surr32=${gs['surrogate_32bank']['mean_cost']:.3f} | RichCEM=${gs['rich_phys_cont_cem']['mean_cost']:.3f} | "
            f"SurrAdam=${gs['surrogate_cont_adam']['mean_cost']:.3f} | SurrLap=${gs['surrogate_laplace_adam']['mean_cost']:.3f}",
            flush=True,
        )
    print(f"  Latency: Rich-CEM={summary['latency_ms_per_scene']['rich_phys_cont_cem']} ms/sc vs Surr-Adam={summary['latency_ms_per_scene']['surrogate_cont_adam']} ms/sc ({summary['speedup_surr_adam_over_rich_cem']}x speedup!)", flush=True)
    print(f"[DONE in {summary['elapsed_sec']}s] Saved {EV_OUT_DIR / 'fresh_cohort_results.json'}", flush=True)
    bench.close()


if __name__ == "__main__":
    main()
