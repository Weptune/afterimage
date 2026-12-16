"""Real Pretrained Multi-Architecture Inspector Zoo for Meta-Afterimage.

Uses THREE genuinely distinct ImageNet-1K pretrained torchvision backbones cached locally:
  - ResNet-18       (residual CNN)
  - MobileNetV3-S   (inverted-residual depthwise-separable + Squeeze-Excite)
  - ShuffleNetV2-1x (channel-shuffle lightweight CNN)

Explicitly distinguishes:
  1. Independently trained natural-deployment inspectors (trained ONLY on ordinary clean well-lit
     benches with neutral slate towers; NOT engineered around shadow or background failures!).
  2. Explicitly documented modality-constrained stations (monochrome grayscale camera, LDR exposure-
     clipped camera, wide low-res color camera, all-condition robust inspector).
  3. Whole-inspector train/test holdout (7 TRAIN inspectors vs 5 completely HELD-OUT TEST inspectors,
     including unseen architectures per modality and different-architecture same-cue controls).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models

from mujoco_afterimage.env_meta_mj import MetaMuJoCoBench, MetaObstacle, crop_connector_roi, project_feasible_meta, sample_meta_scene

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
TAU_READABLE = 0.80
INSP_DIR = Path("runs/meta-afterimage/inspectors_roi")


@dataclass(frozen=True)
class InspectorSpec:
    name: str
    split: str               # "train" or "test" (WHOLE inspector holdout!)
    arch: str                # "resnet18", "mobilenet_v3_small", "shufflenet_v2_x1_0"
    category: str            # "independent_natural" or "controlled_modality"
    sensor_mode: str         # "rgb", "grayscale", "ldr_clip", "lowres_rgb"
    train_angle_range: tuple[float, float]  # |Δθ| degrees during inspector training
    train_with_shadows: bool = False
    train_with_red_bg: bool = False
    description: str = ""


INSPECTOR_ZOO: tuple[InspectorSpec, ...] = (
    # --- TRAIN INSPECTORS (7) ---
    InspectorSpec(
        name="indep_resnet18_front", split="train", arch="resnet18",
        category="independent_natural", sensor_mode="rgb",
        train_angle_range=(0.0, 35.0), train_with_shadows=False, train_with_red_bg=False,
        description="Independently trained RGB ResNet-18 on clean straight-on views (no shadows/red bg in train).",
    ),
    InspectorSpec(
        name="indep_resnet18_allangle", split="train", arch="resnet18",
        category="independent_natural", sensor_mode="rgb",
        train_angle_range=(0.0, 105.0), train_with_shadows=False, train_with_red_bg=False,
        description="Independently trained RGB ResNet-18 across 0..105 deg (reads both color pad & side latch).",
    ),
    InspectorSpec(
        name="robust_resnet18_all", split="train", arch="resnet18",
        category="controlled_modality", sensor_mode="rgb",
        train_angle_range=(0.0, 105.0), train_with_shadows=True, train_with_red_bg=True,
        description="Robust RGB ResNet-18 trained across all angles, shadows, and red-banded towers.",
    ),
    InspectorSpec(
        name="mono_profile_resnet18", split="train", arch="resnet18",
        category="controlled_modality", sensor_mode="grayscale",
        train_angle_range=(70.0, 110.0), train_with_shadows=True, train_with_red_bg=True,
        description="Controlled monochrome/grayscale ResNet-18 station reading side-profile latch silhouette.",
    ),
    InspectorSpec(
        name="mono_profile_shufflenet", split="train", arch="shufflenet_v2_x1_0",
        category="controlled_modality", sensor_mode="grayscale",
        train_angle_range=(70.0, 110.0), train_with_shadows=True, train_with_red_bg=True,
        description="Controlled monochrome ShuffleNetV2 station reading side-profile latch silhouette.",
    ),
    InspectorSpec(
        name="lowdr_shadow_resnet18", split="train", arch="resnet18",
        category="controlled_modality", sensor_mode="ldr_clip",
        train_angle_range=(0.0, 38.0), train_with_shadows=False, train_with_red_bg=True,
        description="Controlled low-dynamic-range (shadow-clipping) RGB ResNet-18 front-pad station.",
    ),
    InspectorSpec(
        name="lowres_color_mobilenet", split="train", arch="mobilenet_v3_small",
        category="controlled_modality", sensor_mode="lowres_rgb",
        train_angle_range=(0.0, 48.0), train_with_shadows=True, train_with_red_bg=False,
        description="Controlled low-res color MobileNetV3 (reads color pad well; cannot resolve thin dark latch).",
    ),
    # --- HELD-OUT TEST INSPECTORS (5 — NEVER SEEN DURING META-PLANNER TRAINING!) ---
    InspectorSpec(
        name="indep_mobilenet_front", split="test", arch="mobilenet_v3_small",
        category="independent_natural", sensor_mode="rgb",
        train_angle_range=(0.0, 35.0), train_with_shadows=False, train_with_red_bg=False,
        description="HELD-OUT different-architecture same-cue control: independently trained RGB MobileNetV3.",
    ),
    InspectorSpec(
        name="indep_shufflenet_front", split="test", arch="shufflenet_v2_x1_0",
        category="independent_natural", sensor_mode="rgb",
        train_angle_range=(0.0, 35.0), train_with_shadows=False, train_with_red_bg=False,
        description="HELD-OUT 3rd architecture: independently trained RGB ShuffleNetV2 on clean straight-on views.",
    ),
    InspectorSpec(
        name="mono_profile_mobilenet", split="test", arch="mobilenet_v3_small",
        category="controlled_modality", sensor_mode="grayscale",
        train_angle_range=(70.0, 110.0), train_with_shadows=True, train_with_red_bg=True,
        description="HELD-OUT unseen-architecture monochrome MobileNetV3 reading side-profile latch silhouette.",
    ),
    InspectorSpec(
        name="lowdr_shadow_mobilenet", split="test", arch="mobilenet_v3_small",
        category="controlled_modality", sensor_mode="ldr_clip",
        train_angle_range=(0.0, 38.0), train_with_shadows=False, train_with_red_bg=True,
        description="HELD-OUT unseen-architecture LDR shadow-clipping MobileNetV3 front station.",
    ),
    InspectorSpec(
        name="rgb_profile_shufflenet", split="test", arch="shufflenet_v2_x1_0",
        category="controlled_modality", sensor_mode="rgb",
        train_angle_range=(70.0, 110.0), train_with_shadows=True, train_with_red_bg=True,
        description="HELD-OUT RGB ShuffleNetV2 trained on side-profile views (reads silhouette in full RGB).",
    ),
)

ZOO_BY_NAME: dict[str, InspectorSpec] = {sp.name: sp for sp in INSPECTOR_ZOO}


def apply_sensor_optics(imgs_u8: np.ndarray, sensor_mode: str) -> np.ndarray:
    """Apply physical camera optics (monochrome sensor, LDR exposure black-crush, or 56x56 low-res optics)."""
    if sensor_mode == "rgb":
        return imgs_u8
    if sensor_mode == "grayscale":
        g = np.dot(imgs_u8.astype(np.float32), np.array([0.299, 0.587, 0.114], dtype=np.float32))
        g8 = np.clip(g, 0, 255).astype(np.uint8)
        return np.stack([g8, g8, g8], axis=-1)
    if sensor_mode == "ldr_clip":
        # Realistic low-dynamic-range industrial camera: black-level crush below 58 + gamma 1.85
        # Bright direct-lit emerald/crimson pad (>110) stays crisp; shadowed interior (<58) crushes to black!
        x = imgs_u8.astype(np.float32)
        x = np.clip((x - 56.0) / (255.0 - 56.0), 0.0, 1.0)
        x = np.power(x, 1.45) * 255.0
        return np.clip(x, 0, 255).astype(np.uint8)
    if sensor_mode == "lowres_rgb":
        # 4x downsampled sensor optics (56x56 -> nearest/box upsampled back to 224x224)
        N, H, W, C = imgs_u8.shape
        small = imgs_u8.reshape(N, H // 4, 4, W // 4, 4, C).mean(axis=(2, 4))
        up = np.repeat(np.repeat(small, 4, axis=1), 4, axis=2)
        return np.clip(up, 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown sensor_mode: {sensor_mode}")


def build_backbone(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        for name, p in net.named_parameters():
            if not (name.startswith("layer4.") or name.startswith("fc.")):
                p.requires_grad = False
        net.fc = nn.Linear(net.fc.in_features, 2)
        return net
    if arch == "mobilenet_v3_small":
        net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        for name, p in net.named_parameters():
            # Freeze early features 0..7, adapt high-level blocks 8..12 + classifier
            if name.startswith("features.") and int(name.split(".")[1]) < 8:
                p.requires_grad = False
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 2)
        return net
    if arch == "shufflenet_v2_x1_0":
        net = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None)
        for name, p in net.named_parameters():
            if not (name.startswith("stage4.") or name.startswith("conv5.") or name.startswith("fc.")):
                p.requires_grad = False
        net.fc = nn.Linear(net.fc.in_features, 2)
        return net
    raise ValueError(f"Unknown arch: {arch}")


def preprocess_u8(imgs_u8: np.ndarray) -> torch.Tensor:
    x = imgs_u8.astype(np.float32) / 255.0
    x = np.transpose(x, (0, 3, 1, 2))
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x)


@torch.no_grad()
def query_inspector(
    net: nn.Module,
    spec: InspectorSpec,
    raw_imgs_u8: np.ndarray,
    device: torch.device,
    tau: float = TAU_READABLE,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Query frozen black-box inspector on raw 224x224 MuJoCo RGB frames."""
    opt_imgs = apply_sensor_optics(raw_imgs_u8, spec.sensor_mode)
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


def render_inspector_train_pool(bench: MetaMuJoCoBench, spec: InspectorSpec, n_scenes: int = 380, seed_base: int = 10000) -> tuple[np.ndarray, np.ndarray]:
    """Render training frames strictly matching the inspector's documented training distribution."""
    rng = np.random.default_rng(seed_base + abs(hash(spec.name)) % 100000)
    imgs, ys = [], []
    lo_deg, hi_deg = spec.train_angle_range
    sid = seed_base
    collected = 0
    while collected < n_scenes:
        sc = sample_meta_scene(sid, split="train_insp")
        sid += 1
        eye = sc.cam.eye_pos()
        cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        yaw = float(cam_dir + sign * math.radians(float(rng.uniform(lo_deg, hi_deg))))

        # Place obstacles cleanly out of foreground camera ray; respect shadow & red-band training flags!
        obs_list = []
        d_cam = np.array([eye[0] - sc.frag_x, eye[1] - sc.frag_y]); d_cam /= np.linalg.norm(d_cam)
        p_cam = np.array([-d_cam[1], d_cam[0]])
        d_lit = np.array([sc.light_pos[0] - sc.frag_x, sc.light_pos[1] - sc.frag_y]); d_lit /= np.linalg.norm(d_lit)
        p_lit = np.array([-d_lit[1], d_lit[0]])
        for k, ob in enumerate(sc.obstacles):
            # Move foreground obstacle off camera ray so training images are unobstructed!
            lat_s = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.27))
            if k == 0:
                ox, oy = sc.frag_x + 0.22 * d_cam[0] + lat_s * p_cam[0], sc.frag_y + 0.22 * d_cam[1] + lat_s * p_cam[1]
            elif k == 1:
                if spec.train_with_shadows and rng.random() < 0.45:
                    ox, oy = ob.x, ob.y  # include cast shadows if in training spec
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

        # Check cue is physically unobstructed for this inspector's target view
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

        imgs.append(img0); ys.append(0)
        imgs.append(img1); ys.append(1)
        collected += 1
    return apply_sensor_optics(np.stack(imgs, axis=0), spec.sensor_mode), np.array(ys, dtype=np.int64)


def train_or_load_zoo(device: torch.device, n_scenes_per_insp: int = 380) -> dict[str, nn.Module]:
    INSP_DIR.mkdir(parents=True, exist_ok=True)
    loaded: dict[str, nn.Module] = {}
    need_train = [sp for sp in INSPECTOR_ZOO if not (INSP_DIR / f"{sp.name}.pt").exists()]

    bench = MetaMuJoCoBench(224, 224) if need_train else None
    for idx, sp in enumerate(INSPECTOR_ZOO):
        ckpt_path = INSP_DIR / f"{sp.name}.pt"
        if ckpt_path.exists():
            net = build_backbone(sp.arch, pretrained=False).to(device)
            sd = torch.load(ckpt_path, map_location=device, weights_only=True)
            net.load_state_dict(sd["state_dict"])
            net.eval()
            loaded[sp.name] = net
            continue

        t0 = time.time()
        torch.manual_seed(6000 + idx * 17)
        np.random.seed(6000 + idx * 17)
        assert bench is not None
        imgs, ys = render_inspector_train_pool(bench, sp, n_scenes=n_scenes_per_insp, seed_base=10000 + idx * 1000)
        ds = TensorDataset(preprocess_u8(imgs), torch.from_numpy(ys))
        dl = DataLoader(ds, batch_size=64, shuffle=True, pin_memory=(device.type == "cuda"))

        net = build_backbone(sp.arch, pretrained=True).to(device)
        params = [p for p in net.parameters() if p.requires_grad]
        lr = 4e-4 if sp.arch == "resnet18" else 1.2e-3
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.02)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        for ep in range(1, 13):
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
        torch.save({
            "state_dict": net.state_dict(),
            "spec": sp.__dict__,
            "train_acc": round(ok / max(1, tot), 4),
        }, ckpt_path)
        print(f"  [Zoo] Trained {sp.name:26s} ({sp.arch:18s} | {sp.split:5s}) train_acc={ok/tot:.4f} in {time.time()-t0:.1f}s", flush=True)
        loaded[sp.name] = net

    if bench is not None:
        bench.close()
    return loaded


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Training / Loading 12-Inspector Real Pretrained Zoo on {dev} ===")
    train_or_load_zoo(dev)
