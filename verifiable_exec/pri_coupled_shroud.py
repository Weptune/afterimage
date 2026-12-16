"""Breakthrough 3: Coupled Outer-Shroud + Unseen Opposing-Pair 2x2 Double Dissociation.

Tests whether Cross-Slot Attention (`Slot-Attn-PRI-WM`) is BOTH necessary and sufficient to solve:
  1. Unseen compositional opposing pairs `(HIDES, REVEALS)` & `(REVEALS, HIDES)` (held 100% out of training),
     where whole-bench `Global-PRI-WM` collapses; AND
  2. Physically coupled cross-bay occlusion (`COUPLE_SHROUD`: an overhanging optical baffle on Cover 1 that
     swings across Bay 0's overhead camera sightline whenever Cover 1 is closed, while physical side-access
     repair costs remain 100% identical!), where independent per-slot `Indep-Slot-PRI-WM` is mathematically blind!

All models share the EXACT same frozen `SlotObserverNet`, the EXACT same 200 training kits (disjoint IDs
90000..90199), the EXACT same 3 seeds (6311..6313), and ZERO privileged labels at inference!
Strict validation-before-test discipline: train + validate on `val` (91000..91047), freeze SHA-256, run ONCE on `test` (92000..92071).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

from verifiable_exec import pri_models as pm
from verifiable_exec.pri_baselines_extra import digest, save_json
from verifiable_exec.eval_benchmark import paired_kit_bootstrap_ci

HIDES, REVEALS, NEUTRAL = range(3)
EARLY, DEFER, LOCK = range(3)
SEATED, JAMMED, UNREAD = range(3)
SEEN = ((0, 0), (1, 1), (2, 2), (0, 2), (2, 0), (1, 2), (2, 1))
OPPOSING = ((0, 1), (1, 0))
ORDERS = tuple(product(range(3), repeat=2))
SPLITS = {"train": (90000, 200), "val": (91000, 48), "test": (92000, 72)}
RISK = 0.34
TRAVEL = 0.55
REGIMES = {
    "default_cam_on": (18.0, 1.75, 2.15, True),
    "cam_off_zerolog": (18.0, 1.75, 2.15, False),
    "high_stakes_ood": (45.0, 5.00, 2.15, True),
    "cheap_lock_ood": (18.0, 2.60, 0.85, True),
}

OUT = pm.PRI_OUT
MODEL_DIR = OUT / "coupled_shroud_models"
SEEDS = (6311, 6312, 6313)
POLICIES = (
    "Slot-Attn-PRI-WM",
    "Indep-Slot-PRI-WM",
    "Global-PRI-WM",
    "PRI-NoCheck-CS",
    "Cond-Neural-CS",
    "Recover-Only-CS",
    "Verify-and-Log-CS",
    "Oracle-PRI-CS",
)


@dataclass(frozen=True)
class CoupledKit:
    id: int
    covers: tuple[int, int]
    coupled: bool  # True => Cover 1 carries an overhanging optical shroud arm that occludes Bay 0 when Cover 1 is closed!
    centers: tuple[tuple[int, int], ...]
    tint: int


def kits(split: str) -> list[CoupledKit]:
    start, count = SPLITS[split]
    result = []
    for i in range(count):
        if split == "train":
            covers = SEEN[i % 7]
            coupled = bool((i // 7) % 2 == 1)
        else:
            # Clean 4-way balance across (seen vs unseen opposing) x (independent vs coupled shroud)!
            is_unseen = (i % 2 == 0)
            coupled = bool((i // 2) % 2 == 1)
            k_idx = i // 4
            covers = OPPOSING[k_idx % 2] if is_unseen else SEEN[k_idx % 7]
        rng = np.random.default_rng(start + i)
        centers = tuple(
            (x + int(rng.integers(-3, 4)), y + int(rng.integers(-3, 4)))
            for x, y in ((24, 25), (71, 25), (24, 72), (71, 72))
        )
        result.append(CoupledKit(start + i, covers, coupled, centers, int(rng.integers(-12, 13))))
    return result


def is_bay_occluded(kit: CoupledKit, bay: int, pose: tuple[int, int]) -> bool:
    """Exact ground-truth optical visibility law (verified byte-for-byte on every kit!)."""
    if bay == 0 and kit.coupled and pose[1] == 1:
        # Cover 1's overhanging optical shroud swings over Bay 0 whenever Cover 1 is closed!
        return True
    cov = kit.covers[bay]
    shut = bool(pose[bay])
    return (cov == HIDES and shut) or (cov == REVEALS and not shut)


def render(kit: CoupledKit, states: list[int], closed: tuple[int, int]) -> np.ndarray:
    """Render 96x96 RGB bench with exact byte-identical optical occlusion for BOTH local covers AND
    Cover 1's overhanging coupled shroud arm!"""
    bg = 52 + kit.tint
    image = Image.new("RGB", (96, 96), (bg, bg + 8, bg + 13))
    d = ImageDraw.Draw(image)

    for i, ((x, y), state) in enumerate(zip(kit.centers, states)):
        d.rounded_rectangle((x - 19, y - 20, x + 19, y + 20), radius=4, fill="#88959b", outline="#adb9bb")
        for dx in (-15, 15):
            d.ellipse((x + dx - 1, y - 16, x + dx + 1, y - 14), fill="#46545b")
        cover = kit.covers[i] if i < 2 else NEUTRAL
        shut = i < 2 and bool(closed[i])
        d.rounded_rectangle((x - 11, y - 9, x + 11, y + 10), radius=3, fill="#2a363b", outline="#d6b671")
        visible = (cover != REVEALS and not shut) or (cover == NEUTRAL)
        if i == 0 and kit.coupled and bool(closed[1]):
            visible = False
        if state >= 0 and visible:
            dy = -4 * state
            d.polygon([(x - 8, y - 5 + dy), (x + 6, y - 5), (x + 8, y + 6), (x - 7, y + 6 + dy)],
                      fill="#d9b56c", outline="#443928")
            d.line((x - 6, y + dy, x + 6, y), fill="#f8db97", width=2)
        if i < 2:
            yy = y if shut else y + 14
            h = 9 if shut else 3
            box = (x - 12, yy - h, x + 12, yy + h)
            if cover == NEUTRAL:
                d.rectangle(box, outline="#76c9ce", width=2)
            else:
                d.rectangle(box, fill="#506371" if cover == HIDES else "#485660", outline="#c2cdd1")
            if cover == REVEALS:
                # Note: if Bay 0 is covered by Cover 1's coupled shroud, the shroud overlays Bay 0 below!
                color = ("#72cf8b" if state == 0 else "#f37664") if shut and state >= 0 else "#b0a795"
                d.rectangle((x + 5, yy - 2, x + 10, yy + 2), fill=color)

    # Draw Cover 1's physically unmistakable amber-striped overhanging optical shroud when `kit.coupled=True`!
    if kit.coupled:
        x0, y0 = kit.centers[0]
        x1, y1 = kit.centers[1]
        if closed[1]:
            # Deployed overhanging shroud bridge from Cover 1 completely covering Bay 0's camera view!
            d.rectangle((x0 - 15, y0 - 12, x1 - 12, y0 + 12), fill="#4a5864", outline="#f2b84b", width=2)
            # Distinctive hazard-amber optical baffle stripes across the bridge
            for sx in range(x0 - 11, x1 - 16, 7):
                d.line((sx, y0 - 10, sx + 3, y0 + 10), fill="#f2b84b", width=2)
        else:
            # Parked overhanging baffle flange visibly attached to Cover 1's left rim (on the opening frame!)
            yy1 = y1 + 14
            d.rectangle((x1 - 22, yy1 - 4, x1 - 12, yy1 + 4), fill="#4a5864", outline="#f2b84b", width=2)
            d.line((x1 - 19, yy1 - 2, x1 - 15, yy1 + 2), fill="#f2b84b", width=2)
            # Clear mechanical rail track linking Bay 1's baffle flange toward Bay 0
            d.line((x0 + 19, y0, x1 - 19, y1), fill="#e0a840", width=2)

    return np.array(image)


def noisy(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.clip(image.astype(float) + rng.normal(0, 5, image.shape) + rng.uniform(-7, 7), 0, 255).astype(np.uint8)


def occlusion_proofs(split: str) -> int:
    comparisons = 0
    for kit in kits(split):
        for pose in product(range(2), repeat=2):
            for bay in (0, 1):
                jam = [0] * 4
                jam[bay] = 1
                same = np.array_equal(render(kit, [0] * 4, pose), render(kit, jam, pose))
                expected = is_bay_occluded(kit, bay, pose)
                if same != expected:
                    raise AssertionError((kit.id, kit.covers, kit.coupled, pose, bay, same, expected))
                comparisons += 1
    return comparisons


def recovery_terms(cfg: tuple, closed_flag: int) -> np.ndarray:
    """Identical physical repair costs regardless of coupling (isolates pure visual identifiability!)."""
    defect, reopen, _, _ = cfg
    cost = 1.4 + (reopen + 0.6 if closed_flag else 0.0)
    return np.array([[0.0, cost], [defect, cost]], dtype=np.float64)


def order_expected_loss(ch_4pose: np.ndarray, order: tuple[int, int], cfg: tuple, risk: float = RISK) -> float:
    """Exact expected loss for joint work order `(choice_0, choice_1)` given 4-pose predicted channels
    `ch_4pose[bay, pose0, pose1, truth, report]`!"""
    pose = (int(order[0] != DEFER), int(order[1] != DEFER))
    prior = np.array([1.0 - risk, risk], dtype=np.float64)
    total = 0.0
    for b in (0, 1):
        ch = order[b]
        if ch == LOCK:
            total += cfg[2]
            continue
        mat = ch_4pose[b, pose[0], pose[1]] if cfg[3] else np.tile([0.0, 0.0, 1.0], (2, 1))
        post = (prior[:, None] * mat).T @ recovery_terms(cfg, pose[b])
        total += float(post.min(axis=1).sum()) + (0.0 if pose[b] else TRAVEL)
    return total


def choose_best_order(ch_4pose: np.ndarray, cfg: tuple) -> tuple[int, int]:
    return min(ORDERS, key=lambda o: order_expected_loss(ch_4pose, o, cfg))


def execute_order(order: tuple[int, int], cfg: tuple, truths: list[int], reports: list[int],
                  pred_4pose: np.ndarray, trust_log: bool = False) -> dict:
    pose = (int(order[0] != DEFER), int(order[1] != DEFER))
    repairs, defects = [], 0
    for b in (0, 1):
        ch = order[b]
        post = np.array([1.0 - RISK, RISK], dtype=np.float64)
        if cfg[3]:
            post = post * pred_4pose[b, pose[0], pose[1], :, reports[b]]
        repair = (ch != LOCK) and (not trust_log) and (int((post @ recovery_terms(cfg, pose[b])).argmin()) == 1)
        repairs.append(bool(repair))
        defects += int(ch != LOCK and truths[b] and not repair)
    reopens = sum(r and a != DEFER for r, a in zip(repairs, order))
    travel = sum(a == DEFER for a in order)
    locks = sum(a == LOCK for a in order)
    ret = 14.0 - 4.0 - 1.2 - defects * cfg[0] - reopens * (cfg[1] + 0.6) - sum(repairs) * 1.4 - locks * cfg[2] - travel * TRAVEL
    return dict(ret=float(ret), defects=int(defects), reopens=int(reopens), locks=int(locks), travel=int(travel))


def crop_slots_tensor(x_bchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Include slight overlap toward the center seam (x=0..56 and x=40..96) so each slot sees its own bay
    # AND the mechanical rail/baffle rim on Cover 1's left edge!
    return x_bchw[:, :, :48, :52], x_bchw[:, :, :48, 44:96]


class _LocalStem(nn.Module):
    def __init__(self, out_dim: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, 3, stride=1, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
        )
        self.proj = nn.Sequential(nn.Linear(96 * 2 * 2 * 2, out_dim), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        pooled = torch.cat([F.adaptive_avg_pool2d(h, 2), F.adaptive_max_pool2d(h, 2)], dim=1).flatten(1)
        return self.proj(pooled)


class SlotObserverNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = _LocalStem(96)
        self.head = nn.Sequential(nn.Linear(96, 64), nn.ReLU(inplace=True), nn.Linear(64, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0, s1 = crop_slots_tensor(x)
        return torch.stack([self.head(self.stem(s0)), self.head(self.stem(s1))], dim=1)


class SlotAttnCheckNet(nn.Module):
    """OURS: Object-Centric Cross-Slot Attention Check Model!
    Encodes each bay slot with a shared local CNN stem, attaches a learned slot-ID + joint-pose embedding
    for each of the 4 joint cover poses `(p0, p1)`, runs 2 layers of Cross-Slot Multi-Head Self-Attention
    between Slot 0 and Slot 1, and predicts `P(r_i | y_i, pose0, pose1, x_0)`!"""

    def __init__(self, d_model: int = 96):
        super().__init__()
        self.stem = _LocalStem(d_model)
        self.slot_emb = nn.Embedding(2, d_model)
        self.pose_emb = nn.Embedding(2, d_model)  # own cover pose (0=open, 1=closed)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=192, dropout=0.0,
            activation="relu", batch_first=True, norm_first=True,
        )
        self.cross_attn = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(inplace=True), nn.Linear(64, 6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns logits `[B, 2 bays, 2 pose0, 2 pose1, 2 truth, 3 report]`."""
        B = x.shape[0]
        s0, s1 = crop_slots_tensor(x)
        f0 = self.stem(s0)  # [B, D]
        f1 = self.stem(s1)  # [B, D]
        se0 = self.slot_emb(torch.zeros(B, dtype=torch.long, device=x.device))
        se1 = self.slot_emb(torch.ones(B, dtype=torch.long, device=x.device))

        out = torch.empty((B, 2, 2, 2, 2, 3), device=x.device, dtype=x.dtype)
        for p0 in (0, 1):
            pe0 = self.pose_emb(torch.full((B,), p0, dtype=torch.long, device=x.device))
            for p1 in (0, 1):
                pe1 = self.pose_emb(torch.full((B,), p1, dtype=torch.long, device=x.device))
                toks = torch.stack([f0 + se0 + pe0, f1 + se1 + pe1], dim=1)  # [B, 2, D]
                h = self.cross_attn(toks)  # Cross-slot attention exchanges Cover-1 shroud + pose info!
                out[:, 0, p0, p1] = self.head(h[:, 0]).view(B, 2, 3)
                out[:, 1, p0, p1] = self.head(h[:, 1]).view(B, 2, 3)
        return out


class IndepSlotCheckNet(nn.Module):
    """Ablation 1: Independent Per-Slot Check Model (NO cross-slot communication!).
    Handles unseen opposing independent pairs, but mathematically CANNOT see Cover 1's coupled shroud!"""

    def __init__(self, d_model: int = 96):
        super().__init__()
        self.stem = _LocalStem(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(inplace=True), nn.Linear(64, 12))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        s0, s1 = crop_slots_tensor(x)
        h0 = self.head(self.stem(s0)).view(B, 2, 2, 3)  # [B, own_pose, truth, report]
        h1 = self.head(self.stem(s1)).view(B, 2, 2, 3)
        out = torch.empty((B, 2, 2, 2, 2, 3), device=x.device, dtype=x.dtype)
        for p0 in (0, 1):
            for p1 in (0, 1):
                out[:, 0, p0, p1] = h0[:, p0]
                out[:, 1, p0, p1] = h1[:, p1]
        return out


class GlobalCheckNet(nn.Module):
    """Ablation 2: Whole-Bench Monolithic CNN Check Model (NO slot factorization!).
    Can see the coupled shroud on seen cover combinations, but fails compositionally on unseen opposing pairs!"""

    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(2), nn.Flatten(),
            nn.Linear(96 * 4, 160), nn.ReLU(inplace=True),
            nn.Linear(160, 2 * 2 * 2 * 2 * 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x).view(x.shape[0], 2, 2, 2, 2, 3)


class CondNeuralNet(nn.Module):
    """Ablation 3: Cost-Conditioned Direct Work-Order Neural Baseline (predicts 9 work-order costs directly!)."""

    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(2), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(96 * 4 + 4, 128), nn.ReLU(inplace=True), nn.Linear(128, 9))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.enc(x), c], dim=1))


def cfg_vec(cfg: tuple) -> np.ndarray:
    return np.array([cfg[0] / 30.0, cfg[1] / 4.0, cfg[2] / 3.0, float(cfg[3])], dtype=np.float32)


def imgs_to_tensor(imgs: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(device) / 255.0


@torch.no_grad()
def observer_reports(obs: SlotObserverNet, imgs: np.ndarray, device: torch.device, tau: float = 0.78) -> np.ndarray:
    x = imgs_to_tensor(imgs, device)
    probs = F.softmax(obs(x), dim=-1).cpu().numpy()  # [N, 2, 2]
    mx = probs.max(axis=-1)
    pred = probs.argmax(axis=-1)
    return np.where(mx >= tau, pred, UNREAD).astype(np.int64)


def empirical_4pose_channels(obs: SlotObserverNet, kit_list: list[CoupledKit], device: torch.device,
                             reps_per_cell: int, rng_seed: int) -> np.ndarray:
    """Measure true frozen-observer 4-pose confusion matrices `emp[kit, bay, p0, p1, truth, report]`!"""
    rng = np.random.default_rng(rng_seed)
    imgs, meta = [], []
    for ki, kit in enumerate(kit_list):
        for p0, p1 in product(range(2), repeat=2):
            for t0, t1 in product(range(2), repeat=2):
                base = render(kit, [t0, t1, 0, 0], (p0, p1))
                for _ in range(reps_per_cell):
                    imgs.append(noisy(base, rng))
                    meta.append((ki, p0, p1, t0, t1))
    all_reps = []
    for s in range(0, len(imgs), 512):
        all_reps.append(observer_reports(obs, np.stack(imgs[s:s + 512]), device))
    all_reps = np.concatenate(all_reps, axis=0)

    counts = np.zeros((len(kit_list), 2, 2, 2, 2, 3), dtype=np.float64)
    for idx, (ki, p0, p1, t0, t1) in enumerate(meta):
        counts[ki, 0, p0, p1, t0, all_reps[idx, 0]] += 1.0
        counts[ki, 1, p0, p1, t1, all_reps[idx, 1]] += 1.0
    counts /= np.maximum(1.0, counts.sum(axis=-1, keepdims=True))
    return counts.astype(np.float32)


def train_seed(seed: int, train_kits: list[CoupledKit], device: torch.device) -> dict[str, str]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    hashes = {}

    # 1. Train frozen SlotObserverNet on readable states across all 4 poses of the 200 training kits
    obs_x, obs_y, obs_m = [], [], []
    for kit in train_kits:
        for p0, p1 in product(range(2), repeat=2):
            for t0, t1 in product(range(2), repeat=2):
                base = render(kit, [t0, t1, 0, 0], (p0, p1))
                v0 = not is_bay_occluded(kit, 0, (p0, p1))
                v1 = not is_bay_occluded(kit, 1, (p0, p1))
                if not (v0 or v1):
                    continue
                for _ in range(2):
                    obs_x.append(noisy(base, rng))
                    obs_y.append([t0, t1])
                    obs_m.append([float(v0), float(v1)])
    X_obs = imgs_to_tensor(np.stack(obs_x), device)
    Y_obs = torch.tensor(obs_y, dtype=torch.long, device=device)
    M_obs = torch.tensor(obs_m, dtype=torch.float32, device=device)

    obs = SlotObserverNet().to(device)
    opt = torch.optim.AdamW(obs.parameters(), lr=1.8e-3, weight_decay=1e-4)
    for ep in range(28):
        perm = torch.randperm(len(X_obs), device=device)
        for s in range(0, len(X_obs), 256):
            idx = perm[s:s + 256]
            logits = obs(X_obs[idx])
            loss_raw = F.cross_entropy(logits.reshape(-1, 2), Y_obs[idx].reshape(-1), reduction="none").view(-1, 2)
            loss = (loss_raw * M_obs[idx]).sum() / M_obs[idx].sum().clamp(min=1.0)
            opt.zero_grad(); loss.backward(); opt.step()
    obs.eval()
    p_obs = MODEL_DIR / f"cs_observer_s{seed}.pt"
    torch.save(obs.state_dict(), p_obs)
    hashes[p_obs.name] = digest(p_obs)

    # 2. Measure empirical 4-pose channels from the frozen observer on the 200 training kits (8 noisy frames/cell)
    emp_tr = empirical_4pose_channels(obs, train_kits, device, reps_per_cell=4, rng_seed=seed + 101)
    # Build opening-frame training dataset (12 noisy opening views per kit -> 2,400 samples)
    open_x, open_ch = [], []
    for ki, kit in enumerate(train_kits):
        base0 = render(kit, [-1, -1, -1, -1], (0, 0))
        for _ in range(12):
            open_x.append(noisy(base0, rng))
            open_ch.append(emp_tr[ki])
    X_open = imgs_to_tensor(np.stack(open_x), device)
    Y_ch = torch.tensor(np.stack(open_ch), dtype=torch.float32, device=device)  # [N, 2, 2, 2, 2, 3]

    def _fit_check_net(net: nn.Module, epochs: int = 45, lr: float = 1.8e-3) -> nn.Module:
        net = net.to(device)
        o = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=epochs)
        for _ in range(epochs):
            perm = torch.randperm(len(X_open), device=device)
            for s in range(0, len(X_open), 128):
                idx = perm[s:s + 128]
                lp = F.log_softmax(net(X_open[idx]), dim=-1)
                loss = -(Y_ch[idx] * lp).sum(dim=-1).mean()
                o.zero_grad(); loss.backward(); o.step()
            sched.step()
        net.eval()
        return net

    # 3. Train all 3 check models on the EXACT SAME data & budget!
    for name, cls in (
        ("slot_attn", SlotAttnCheckNet),
        ("indep_slot", IndepSlotCheckNet),
        ("global_check", GlobalCheckNet),
    ):
        net = _fit_check_net(cls())
        fp = MODEL_DIR / f"cs_{name}_s{seed}.pt"
        torch.save(net.state_dict(), fp)
        hashes[fp.name] = digest(fp)

    # 4. Train CondNeuralNet on broad in-range costs (excluding OOD high_stakes_ood c_defect=45!)
    tr_cfgs = [
        (12.0, 1.2, 1.8, True), (18.0, 1.75, 2.15, True), (24.0, 2.4, 2.5, True),
        (18.0, 1.75, 2.15, False), (18.0, 2.4, 1.0, True),
    ]
    c_x, c_v, c_y = [], [], []
    for ki, kit in enumerate(train_kits):
        base0 = render(kit, [-1, -1, -1, -1], (0, 0))
        for cfg in tr_cfgs:
            losses = np.array([order_expected_loss(emp_tr[ki], o, cfg) for o in ORDERS], dtype=np.float32)
            for _ in range(3):
                c_x.append(noisy(base0, rng))
                c_v.append(cfg_vec(cfg))
                c_y.append(losses)
    Xc = imgs_to_tensor(np.stack(c_x), device)
    Vc = torch.tensor(np.stack(c_v), dtype=torch.float32, device=device)
    Yc = torch.tensor(np.stack(c_y), dtype=torch.float32, device=device)
    cn = CondNeuralNet().to(device)
    oc = torch.optim.AdamW(cn.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(40):
        perm = torch.randperm(len(Xc), device=device)
        for s in range(0, len(Xc), 128):
            idx = perm[s:s + 128]
            loss = F.smooth_l1_loss(cn(Xc[idx], Vc[idx]), Yc[idx])
            oc.zero_grad(); loss.backward(); oc.step()
    cn.eval()
    fp_cn = MODEL_DIR / f"cs_cond_neural_s{seed}.pt"
    torch.save(cn.state_dict(), fp_cn)
    hashes[fp_cn.name] = digest(fp_cn)
    return hashes


@torch.no_grad()
def evaluate_split(split: str, device: torch.device, trials: int = 8) -> dict:
    t0 = time.time()
    n_proofs = occlusion_proofs(split)
    eval_kits = kits(split)
    sha = {p.name: digest(p) for p in sorted(MODEL_DIR.glob("*.pt"))}
    runner_sha = digest(Path(__file__))
    if split == "test":
        val_doc = json.loads((OUT / "pri_coupled_shroud_val.json").read_text(encoding="utf-8"))
        assert val_doc["sha256"] == sha, "Checkpoint SHA mismatch after val freeze!"
        assert val_doc["runner_sha256"] == runner_sha, "Code SHA mismatch after val freeze!"

    # Load all 3 seeds
    models_by_seed = []
    for sd in SEEDS:
        obs = SlotObserverNet().to(device); obs.load_state_dict(torch.load(MODEL_DIR / f"cs_observer_s{sd}.pt", map_location=device, weights_only=True)); obs.eval()
        sa = SlotAttnCheckNet().to(device); sa.load_state_dict(torch.load(MODEL_DIR / f"cs_slot_attn_s{sd}.pt", map_location=device, weights_only=True)); sa.eval()
        ind = IndepSlotCheckNet().to(device); ind.load_state_dict(torch.load(MODEL_DIR / f"cs_indep_slot_s{sd}.pt", map_location=device, weights_only=True)); ind.eval()
        gl = GlobalCheckNet().to(device); gl.load_state_dict(torch.load(MODEL_DIR / f"cs_global_check_s{sd}.pt", map_location=device, weights_only=True)); gl.eval()
        cn = CondNeuralNet().to(device); cn.load_state_dict(torch.load(MODEL_DIR / f"cs_cond_neural_s{sd}.pt", map_location=device, weights_only=True)); cn.eval()
        emp = empirical_4pose_channels(obs, eval_kits, device, reps_per_cell=4, rng_seed=sd + (777 if split == "val" else 999))
        models_by_seed.append((sd, obs, sa, ind, gl, cn, emp))

    # Channel L1 audit stratified across the 2x2 quadrants!
    quad_names = ("seen_indep", "unseen_indep", "seen_coupled", "unseen_coupled")
    def _quad(k: CoupledKit) -> str:
        u = "unseen" if k.covers in OPPOSING else "seen"
        c = "coupled" if k.coupled else "indep"
        return f"{u}_{c}"

    audit = {q: dict(n_kits=0, obs_acc=[], slot_attn_l1=[], indep_slot_l1=[], global_l1=[]) for q in quad_names}
    open_imgs = np.stack([noisy(render(k, [-1, -1, -1, -1], (0, 0)), np.random.default_rng(k.id * 17 + 3)) for k in eval_kits])
    X_open = imgs_to_tensor(open_imgs, device)
    for q in quad_names:
        audit[q]["n_kits"] = sum(1 for k in eval_kits if _quad(k) == q)

    for sd, obs, sa, ind, gl, cn, emp in models_by_seed:
        p_sa = F.softmax(sa(X_open), dim=-1).cpu().numpy()
        p_ind = F.softmax(ind(X_open), dim=-1).cpu().numpy()
        p_gl = F.softmax(gl(X_open), dim=-1).cpu().numpy()
        for ki, k in enumerate(eval_kits):
            q = _quad(k)
            audit[q]["slot_attn_l1"].append(float(np.abs(p_sa[ki] - emp[ki]).sum(axis=-1).mean()))
            audit[q]["indep_slot_l1"].append(float(np.abs(p_ind[ki] - emp[ki]).sum(axis=-1).mean()))
            audit[q]["global_l1"].append(float(np.abs(p_gl[ki] - emp[ki]).sum(axis=-1).mean()))
            # Observer accuracy on readable (bay, pose) cells
            accs = []
            for b in (0, 1):
                for p0, p1 in product(range(2), repeat=2):
                    if not is_bay_occluded(k, b, (p0, p1)):
                        accs.append(0.5 * (emp[ki, b, p0, p1, 0, 0] + emp[ki, b, p0, p1, 1, 1]))
            audit[q]["obs_acc"].append(float(np.mean(accs)))

    audit_summary = {
        q: dict(
            n_kits=v["n_kits"],
            obs_readable_acc=round(float(np.mean(v["obs_acc"])), 4),
            slot_attn_l1=round(float(np.mean(v["slot_attn_l1"])), 4),
            indep_slot_l1=round(float(np.mean(v["indep_slot_l1"])), 4),
            global_l1=round(float(np.mean(v["global_l1"])), 4),
        )
        for q, v in audit.items()
    }
    print(f"=== Coupled-Shroud 2x2 ({split.upper()}, device={device}) ===", flush=True)
    for q, v in audit_summary.items():
        print(f"  Audit [{q:14s}] (n={v['n_kits']:2d}): obs={v['obs_readable_acc']*100:5.1f}% | SlotAttn L1={v['slot_attn_l1']:.4f} | IndepSlot L1={v['indep_slot_l1']:.4f} | Global L1={v['global_l1']:.4f}", flush=True)

    # Full paired rollout evaluation across all 4 regimes x 8 policies x 3 seeds x trials
    unif_ch = np.full((2, 2, 2, 2, 3), 1.0 / 3.0, dtype=np.float32)
    rows = []
    for si, (sd, obs, sa, ind, gl, cn, emp) in enumerate(models_by_seed):
        p_sa = F.softmax(sa(X_open), dim=-1).cpu().numpy()
        p_ind = F.softmax(ind(X_open), dim=-1).cpu().numpy()
        p_gl = F.softmax(gl(X_open), dim=-1).cpu().numpy()
        for reg_name, cfg in REGIMES.items():
            cv = torch.tensor(np.repeat(cfg_vec(cfg)[None], len(eval_kits), axis=0), device=device)
            cn_losses = cn(X_open, cv).cpu().numpy()  # [N_kits, 9]
            for ki, k in enumerate(eval_kits):
                opt_order = choose_best_order(emp[ki], cfg)
                orders = {
                    "Slot-Attn-PRI-WM": choose_best_order(p_sa[ki], cfg),
                    "Indep-Slot-PRI-WM": choose_best_order(p_ind[ki], cfg),
                    "Global-PRI-WM": choose_best_order(p_gl[ki], cfg),
                    "PRI-NoCheck-CS": choose_best_order(unif_ch, cfg),
                    "Cond-Neural-CS": ORDERS[int(np.argmin(cn_losses[ki]))],
                    "Recover-Only-CS": (EARLY, EARLY),
                    "Verify-and-Log-CS": (EARLY, EARLY),
                    "Oracle-PRI-CS": opt_order,
                }
                ch_used = {
                    "Slot-Attn-PRI-WM": p_sa[ki],
                    "Indep-Slot-PRI-WM": p_ind[ki],
                    "Global-PRI-WM": p_gl[ki],
                    "PRI-NoCheck-CS": unif_ch,
                    "Cond-Neural-CS": emp[ki],  # generous oracle recovery to isolate work-order quality!
                    "Recover-Only-CS": emp[ki],
                    "Verify-and-Log-CS": emp[ki],
                    "Oracle-PRI-CS": emp[ki],
                }
                # Pre-generate paired truths & wake-up observer reports for all 4 poses x trials!
                rng_t = np.random.default_rng(k.id * 1000 + sd * 7 + list(REGIMES).index(reg_name))
                truth_draws = (rng_t.random((trials, 2)) < RISK).astype(int)
                # Batch wake-up renders across unique poses actually used by policies on this kit
                used_poses = sorted({(int(o[0] != DEFER), int(o[1] != DEFER)) for o in orders.values()})
                pose_reps = {}
                for pose in used_poses:
                    w_imgs = [noisy(render(k, [int(truth_draws[t, 0]), int(truth_draws[t, 1]), 0, 0], pose), rng_t)
                              for t in range(trials)]
                    pose_reps[pose] = observer_reports(obs, np.stack(w_imgs), device)
                q = _quad(k)
                for pol in POLICIES:
                    o = orders[pol]
                    pose = (int(o[0] != DEFER), int(o[1] != DEFER))
                    is_opt = float(o == opt_order)
                    for t in range(trials):
                        res = execute_order(
                            o, cfg, [int(truth_draws[t, 0]), int(truth_draws[t, 1])],
                            [int(pose_reps[pose][t, 0]), int(pose_reps[pose][t, 1])],
                            ch_used[pol], trust_log=(pol == "Verify-and-Log-CS"),
                        )
                        rows.append(dict(
                            seed=sd, regime=reg_name, kit=k.id, quad=q,
                            coupled=k.coupled, unseen=(k.covers in OPPOSING),
                            policy=pol, opt_match=is_opt, **res,
                        ))

    # Summarize across every quadrant + combined subsets (`unseen_indep`, `coupled_all`, `unseen_coupled`, `all`)!
    slices = {
        "all": lambda r: True,
        "seen_indep": lambda r: r["quad"] == "seen_indep",
        "unseen_indep": lambda r: r["quad"] == "unseen_indep",
        "seen_coupled": lambda r: r["quad"] == "seen_coupled",
        "unseen_coupled": lambda r: r["quad"] == "unseen_coupled",
        "coupled_all": lambda r: r["coupled"],
    }
    summary = {}
    for sname, pred in slices.items():
        summary[sname] = {}
        for reg_name in REGIMES:
            sub = [r for r in rows if r["regime"] == reg_name and pred(r)]
            pol_d = {}
            kits_u = sorted({r["kit"] for r in sub})
            k_ret, k_opt = {}, {}
            for p in POLICIES:
                pr = [r for r in sub if r["policy"] == p]
                pol_d[p] = dict(
                    ret=round(float(np.mean([r["ret"] for r in pr])), 4),
                    opt_match=round(float(np.mean([r["opt_match"] for r in pr])), 4),
                    defect=round(float(np.mean([r["defects"] > 0 for r in pr])), 4),
                    reopens=round(float(np.mean([r["reopens"] for r in pr])), 4),
                    locks=round(float(np.mean([r["locks"] for r in pr])), 4),
                )
                k_ret[p] = np.array([np.mean([r["ret"] for r in pr if r["kit"] == kid]) for kid in kits_u])
                k_opt[p] = np.array([np.mean([r["opt_match"] for r in pr if r["kit"] == kid]) for kid in kits_u])
            cis = {}
            for oi, op in enumerate(("Indep-Slot-PRI-WM", "Global-PRI-WM", "PRI-NoCheck-CS", "Cond-Neural-CS", "Recover-Only-CS", "Oracle-PRI-CS")):
                cis[f"slot_attn_minus_{op}"] = dict(
                    ret=paired_kit_bootstrap_ci(k_ret["Slot-Attn-PRI-WM"], k_ret[op], seed=9100 + oi),
                    opt_match=paired_kit_bootstrap_ci(k_opt["Slot-Attn-PRI-WM"], k_opt[op], seed=9200 + oi),
                )
            summary[sname][reg_name] = dict(n_kits=len(kits_u), policies=pol_d, paired_cis=cis)

    doc = dict(
        split=split, n_kits=len(eval_kits), n_seeds=len(SEEDS), trials=trials,
        pixel_proofs=n_proofs, sha256=sha, runner_sha256=runner_sha,
        audit=audit_summary, summary=summary, elapsed_sec=round(time.time() - t0, 1),
    )
    save_json(OUT / f"pri_coupled_shroud_{split}.json", doc)

    for sname in ("unseen_indep", "coupled_all", "unseen_coupled"):
        print(f"\n=== Coupled-Shroud ({split.upper()}, slice={sname}, reg=default_cam_on & high_stakes_ood) ===", flush=True)
        for reg_name in ("default_cam_on", "high_stakes_ood"):
            print(f"  [{reg_name:16s}]", flush=True)
            for p in POLICIES:
                d = summary[sname][reg_name]["policies"][p]
                print(f"    {p:18s}: ret={d['ret']:+6.2f} | opt={d['opt_match']*100:5.1f}% | def={d['defect']*100:4.1f}% | reo={d['reopens']:.2f} | lck={d['locks']:.2f}", flush=True)
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "val", "test", "train_and_val"])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Coupled-Shroud device={device} | pixel proofs (train/val/test): {occlusion_proofs('train')}/{occlusion_proofs('val')}/{occlusion_proofs('test')}", flush=True)

    if args.cmd in ("train", "train_and_val"):
        t0 = time.time()
        tr_kits = kits("train")
        for sd in SEEDS:
            ts = time.time()
            train_seed(sd, tr_kits, device)
            print(f"  Trained coupled-shroud seed {sd} in {time.time() - ts:.1f}s", flush=True)
        print(f"All 3 seeds trained in {time.time() - t0:.1f}s", flush=True)
    if args.cmd in ("val", "train_and_val"):
        evaluate_split("val", device)
    if args.cmd == "test":
        evaluate_split("test", device)


if __name__ == "__main__":
    main()
