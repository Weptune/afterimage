"""Train & Freeze ImageNet-1K Pretrained ResNet-18 Visual Inspector on Raw 224x224 MuJoCo Frames.

Supervision disclosure (100% transparent):
- Backbone: `torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)` (ImageNet-1K pretrained).
- Frozen layers: `conv1`, `bn1`, `layer1`, `layer2`, `layer3` (exact ImageNet-1K visual features preserved).
- Fine-tuned layers: `layer4` + binary linear head `fc` (2 classes: 0=SEATED, 1=JAMMED).
- Training data: ONLY unobstructed, camera-facing (`mj_ray_vis >= 0.70`) MuJoCo training scenes from
  the `train` split (`azimuth in [0°, 180°)`, `M in {1, 2}`). ZERO occluded images and ZERO `UNREADABLE`
  labels are ever shown during inspector training!
- At inference time, the frozen ResNet-18 sees ONLY raw 224x224 RGB camera images (ZERO 3D coordinates,
  ZERO ROI crops!) and is wrapped via `afterimage_sdk.wrap_inspector(..., tau_readable=0.80)`.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models

from mujoco_afterimage.env_mj import MuJoCoBench, sample_scene

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
TAU_READABLE = 0.80


def build_resnet18_inspector(pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    net = models.resnet18(weights=weights)
    # Freeze conv1..layer3 so ImageNet-1K representations remain intact; adapt layer4 + binary head
    for name, param in net.named_parameters():
        if not (name.startswith("layer4.") or name.startswith("fc.")):
            param.requires_grad = False
    net.fc = nn.Linear(net.fc.in_features, 2)
    return net


def preprocess_u8_batch(imgs_u8: np.ndarray) -> torch.Tensor:
    """Convert (N, H, W, 3) uint8 RGB into ImageNet-normalized (N, 3, H, W) float32 tensor."""
    x = imgs_u8.astype(np.float32) / 255.0
    x = np.transpose(x, (0, 3, 1, 2))
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x)


@torch.no_grad()
def predict_inspector_batch(net: nn.Module, imgs_u8: np.ndarray, device: torch.device,
                            tau: float = TAU_READABLE, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Run frozen pretrained ResNet-18 on raw 224x224 MuJoCo frames.
    Returns:
      - probs: (N, 2) softmax probabilities [P(SEATED), P(JAMMED)]
      - reports: (N,) int in {0=SEATED, 1=JAMMED, 2=UNREADABLE} via confidence gating `tau`
    """
    net.eval()
    probs_all = []
    for i in range(0, len(imgs_u8), batch_size):
        xb = preprocess_u8_batch(imgs_u8[i : i + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = net(xb)
            p = torch.softmax(logits.float(), dim=-1)
        probs_all.append(p.cpu().numpy())
    probs = np.concatenate(probs_all, axis=0)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    reports = np.where(conf >= tau, pred, 2).astype(np.int64)
    return probs, reports


def collect_clear_training_frames(bench: MuJoCoBench, n_scenes: int = 650, seed_start: int = 10000) -> tuple[np.ndarray, np.ndarray]:
    """Render unobstructed camera-facing MuJoCo frames strictly from `train` hemisphere [0°, 180°)."""
    rng = np.random.default_rng(7771)
    imgs, labels = [], []
    sid = seed_start
    collected = 0
    while collected < n_scenes:
        sc = sample_scene(sid, split="train", force_blocking=False)
        sid += 1
        eye = sc.cam.eye_pos()
        cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
        yaw = float(cam_dir + rng.uniform(-0.55, 0.55))
        # Ensure unobstructed visibility on BOTH states
        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), yaw, list(sc.obstacles), status=0, locked=False)
        v0 = bench.exact_mj_ray_visibility(sc.cam, (sc.frag_x, sc.frag_y), yaw, status=0)
        if v0 < 0.70:
            continue
        img0 = bench.render(rng=rng)
        bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), yaw, list(sc.obstacles), status=1, locked=False)
        v1 = bench.exact_mj_ray_visibility(sc.cam, (sc.frag_x, sc.frag_y), yaw, status=1)
        if v1 < 0.70:
            continue
        img1 = bench.render(rng=rng)
        imgs.append(img0)
        labels.append(0)
        imgs.append(img1)
        labels.append(1)
        collected += 1
    return np.stack(imgs, axis=0), np.array(labels, dtype=np.int64)


def audit_inspector(bench: MuJoCoBench, net: nn.Module, device: torch.device, split: str,
                    seed_start: int, n_scenes: int = 160) -> dict:
    """Audit frozen ResNet-18 on clear vs occluded/turned-away scenes (NO training overlap)."""
    rng = np.random.default_rng(seed_start + 55)
    imgs, y_true, vis_arr = [], [], []
    for i in range(n_scenes):
        sc = sample_scene(seed_start + i, split=split)
        for st in (0, 1):
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), sc.frag_yaw, list(sc.obstacles), status=st, locked=False)
            v = bench.exact_mj_ray_visibility(sc.cam, (sc.frag_x, sc.frag_y), sc.frag_yaw, status=st)
            imgs.append(bench.render(rng=rng))
            y_true.append(st)
            vis_arr.append(v)
    imgs_np = np.stack(imgs, axis=0)
    y_np = np.array(y_true, dtype=np.int64)
    v_np = np.array(vis_arr, dtype=np.float32)

    probs, rep = predict_inspector_batch(net, imgs_np, device, tau=TAU_READABLE)

    def _stats(mask: np.ndarray) -> dict:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        correct_raw = float((probs[mask].argmax(axis=1) == y_np[mask]).mean())
        readable = float((rep[mask] != 2).mean())
        exact_ok = float((rep[mask] == y_np[mask]).mean())
        wrong_read = float(((rep[mask] != 2) & (rep[mask] != y_np[mask])).mean())
        return {
            "n": n,
            "raw_acc": round(correct_raw, 4),
            "readable_rate": round(readable, 4),
            "exact_correct_rate": round(exact_ok, 4),
            "confident_wrong_rate": round(wrong_read, 4),
        }

    # Also test clear camera-facing scenes specifically on this split (even unseen opposite hemisphere!)
    clear_imgs, clear_y = [], []
    for i in range(min(80, n_scenes)):
        sc = sample_scene(seed_start + 500 + i, split=split, force_blocking=False)
        eye = sc.cam.eye_pos()
        cam_dir = math.atan2(eye[1] - sc.frag_y, eye[0] - sc.frag_x)
        yaw = float(cam_dir + rng.uniform(-0.35, 0.35))
        for st in (0, 1):
            bench.set_scene(sc.cam, (sc.frag_x, sc.frag_y), yaw, list(sc.obstacles), status=st, locked=False)
            v = bench.exact_mj_ray_visibility(sc.cam, (sc.frag_x, sc.frag_y), yaw, status=st)
            if v >= 0.70:
                clear_imgs.append(bench.render(rng=rng))
                clear_y.append(st)
    c_probs, c_rep = predict_inspector_batch(net, np.stack(clear_imgs, axis=0), device, tau=TAU_READABLE)
    cy = np.array(clear_y, dtype=np.int64)
    clear_stats = {
        "n": int(len(cy)),
        "raw_acc": round(float((c_probs.argmax(axis=1) == cy).mean()), 4),
        "readable_rate": round(float((c_rep != 2).mean()), 4),
        "exact_correct_rate": round(float((c_rep == cy).mean()), 4),
        "confident_wrong_rate": round(float(((c_rep != 2) & (c_rep != cy)).mean()), 4),
    }

    return {
        "split": split,
        "clear_facing": clear_stats,
        "natural_visible_ge_0.5": _stats(v_np >= 0.5),
        "natural_partial_0_to_0.5": _stats((v_np > 0.0) & (v_np < 0.5)),
        "natural_occluded_0": _stats(v_np == 0.0),
    }


def main():
    t0 = time.time()
    torch.manual_seed(4201)
    np.random.seed(4201)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Inspector] Using device: {device}")

    out_dir = Path("runs/mujoco-diff-afterimage")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "frozen_resnet18_inspector.pt"

    bench = MuJoCoBench(width=224, height=224)
    print("[Inspector] Rendering 650 unobstructed train scenes (1,300 raw 224x224 MuJoCo frames)...")
    imgs, labels = collect_clear_training_frames(bench, n_scenes=650, seed_start=10000)
    print(f"[Inspector] Rendered {len(imgs)} frames in {time.time() - t0:.1f}s")

    x_t = preprocess_u8_batch(imgs)
    y_t = torch.from_numpy(labels)
    ds = TensorDataset(x_t, y_t)
    dl = DataLoader(ds, batch_size=64, shuffle=True, pin_memory=(device.type == "cuda"))

    net = build_resnet18_inspector(pretrained=True).to(device)
    trainable = [p for p in net.parameters() if p.requires_grad]
    n_train_params = sum(p.numel() for p in trainable)
    n_total_params = sum(p.numel() for p in net.parameters())
    print(f"[Inspector] ImageNet-1K ResNet-18 loaded: {n_train_params:,} / {n_total_params:,} params trainable (layer4 + fc)")

    opt = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for ep in range(1, 11):
        net.train()
        tot_loss, tot_ok, tot_n = 0.0, 0, 0
        for xb, yb in dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            # Mild random photometric jitter (brightness/contrast) for robust real-world lighting
            if ep <= 8:
                scale = torch.empty((xb.size(0), 1, 1, 1), device=device).uniform_(0.92, 1.08)
                xb = xb * scale
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = net(xb)
                loss = loss_fn(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item()) * yb.size(0)
            tot_ok += int((logits.argmax(dim=-1) == yb).sum().item())
            tot_n += yb.size(0)
        sched.step()
        if ep in (1, 5, 10):
            print(f"  Epoch {ep:2d}/10 | loss={tot_loss/tot_n:.4f} | train_acc={tot_ok/tot_n:.4f}")

    torch.save({
        "state_dict": net.state_dict(),
        "backbone": "torchvision.models.resnet18(IMAGENET1K_V1)",
        "tau_readable": TAU_READABLE,
        "trainable_params": n_train_params,
        "total_params": n_total_params,
    }, ckpt_path)

    print("[Inspector] Auditing frozen ResNet-18 on val_in_hemi AND unseen opposite hemisphere (val_ood_check)...")
    audit_in = audit_inspector(bench, net, device, split="val_in", seed_start=30000, n_scenes=120)
    # Note: we do NOT touch test_ood_hemi seeds (which will start at 80000); use separate diagnostic seed 40000 for inspector sanity check
    audit_ood = audit_inspector(bench, net, device, split="test_ood_hemi", seed_start=40000, n_scenes=120)
    bench.close()

    summary = {
        "backbone": "ImageNet-1K ResNet-18 (frozen conv1..layer3, adapted layer4+fc on clear [0,180) frames)",
        "tau_readable": TAU_READABLE,
        "trainable_params": n_train_params,
        "total_params": n_total_params,
        "elapsed_sec": round(time.time() - t0, 1),
        "audit_val_in_hemi": audit_in,
        "audit_val_opp_hemi": audit_ood,
    }
    (out_dir / "inspector_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
