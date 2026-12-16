"""Afterimage-3D Benchmark: 3D Perspective Line-of-Sight Assembly, 360-Degree Viewpoint Reversal,
Zero-Shot Economic/Blackout Shifts, and Zero-Label ActiveCal Online Self-Calibration.

Uses the exact drop-in `afterimage_sdk` (`AfterimagePlanner`, `ActiveCalMonitor`, `wrap_inspector`).
Strict validation-before-test discipline: train + validate on `val` (96000..96047), freeze SHA-256,
run ONCE on held-out `test` (97000..97071).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from afterimage_3d import env3d as e
from afterimage_sdk import (
    AfterimagePlanner, ActiveCalMonitor, RuntimeEconomics,
    ACT_EARLY, ACT_DEFER, ACT_LOCK, REP_SEATED, REP_JAMMED, REP_UNREAD,
)
from verifiable_exec.eval_benchmark import paired_kit_bootstrap_ci

OUT_DIR = Path("docs/evidence/afterimage-3d")
MODEL_DIR = OUT_DIR / "models"
SEEDS = (7101, 7102, 7103)

# 16 discrete 3D physical work orders:
#   (tall_0_defer in {0,1}, tall_1_defer in {0,1}, pcb_0_lock in {0,1}, pcb_1_lock in {0,1})
#   where tall_k_defer=0 means install tall PSU k EARLY (fast, risks 3D occlusion!), 1 means DEFER!
WORK_ORDERS_3D = tuple(product((0, 1), repeat=4))
POLICIES_3D = (
    "Afterimage-3D",
    "Indep-Slot-3D",
    "Cond-Neural-3D",
    "Static-BackToFront",
    "Shortest-Path-3D",
    "Oracle-3D",
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save_json(p: Path, obj: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def imgs_to_t(imgs: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(device) / 255.0


def cfg_vec_3d(cfg: tuple) -> np.ndarray:
    return np.array([cfg[0] / 30.0, cfg[1] / 4.0, cfg[3] / 3.0, float(cfg[5])], dtype=np.float32)


class _ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.skip = nn.Identity() if (c_in == c_out and stride == 1) else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv(x) + self.skip(x), inplace=True)


class _BenchEncoder3D(nn.Module):
    """Lightweight ResNet-style encoder preserving 2D spatial layout + CoordConv coordinates
    so 3D camera perspective cues (amber index rail, shadows, foreshortening) are retained cleanly."""

    def __init__(self, c_out: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(5, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            _ResBlock(32, 64, stride=2),
            _ResBlock(64, 96, stride=2),
            _ResBlock(96, c_out, stride=2),
        )  # 96x96 -> 6x6 feature map

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        yy = torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        xx = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        return self.stem(torch.cat([x, xx, yy], dim=1))  # [B, C, 6, 6]


class Inspector3D(nn.Module):
    """Frozen visual observer reading uncropped 3D perspective workbench frames (`96x96 RGB`).
    Predicts `(SEATED, JAMMED)` logits for each physical chassis slot `0..3` using learned
    slot-query cross-attention over the 3D spatial feature map! Zero occlusion/UNREAD labels."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.enc = _BenchEncoder3D(d)
        self.slot_q = nn.Parameter(torch.randn(1, 4, d) * 0.04)
        self.cross = nn.MultiheadAttention(d, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, 64), nn.ReLU(inplace=True), nn.Linear(64, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.enc(x)  # [B, D, 6, 6]
        kv = fmap.flatten(2).transpose(1, 2)  # [B, 36, D]
        q = self.slot_q.expand(x.shape[0], -1, -1)
        h, _ = self.cross(q, kv, kv)
        h = self.norm(q + h)
        return self.head(h)  # [B, 4 slots, 2 classes]


class SlotAttnCheck3D(nn.Module):
    """OURS: Object-Centric Cross-Slot Attention 3D Check-Visibility World Model!
    Reads ONLY the opening 3D camera image `x_0` (`96x96 RGB` — ZERO camera angle vector,
    ZERO CAD geometry, ZERO prices!). Extracts 4 structured slot tokens via spatial cross-attention,
    injects binary tall-install pose embeddings for all 4 slots, runs 2 layers of Cross-Slot
    Multi-Head Self-Attention so Tall PSUs attend onto occluded rear PCBs in 3D perspective,
    and predicts `P(r_s | y_s, pose, x_0)` for every slot `s in 0..3`!"""

    def __init__(self, d: int = 128):
        super().__init__()
        self.enc = _BenchEncoder3D(d)
        self.slot_q = nn.Parameter(torch.randn(1, 4, d) * 0.04)
        self.spatial_attn = nn.MultiheadAttention(d, num_heads=4, batch_first=True)
        self.norm_s = nn.LayerNorm(d)
        self.pose_emb = nn.Embedding(2, d)  # 0 = slot left open/low, 1 = tall block installed early in slot
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=256, dropout=0.0,
            activation="relu", batch_first=True, norm_first=True,
        )
        self.cross_slot = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(nn.Linear(d, 64), nn.ReLU(inplace=True), nn.Linear(64, 6))

    def forward(self, x: torch.Tensor, slot_tall_pose: torch.Tensor) -> torch.Tensor:
        """`slot_tall_pose`: LongTensor `[B, 4]` with 1 where a Tall PSU is installed early, 0 otherwise.
        Returns logits `[B, 4 slots, 2 truth, 3 report]`."""
        fmap = self.enc(x)
        kv = fmap.flatten(2).transpose(1, 2)
        q = self.slot_q.expand(x.shape[0], -1, -1)
        s_tok, _ = self.spatial_attn(q, kv, kv)
        s_tok = self.norm_s(q + s_tok)
        h = self.cross_slot(s_tok + self.pose_emb(slot_tall_pose))
        return self.head(h).view(x.shape[0], 4, 2, 3)


class IndepSlotCheck3D(nn.Module):
    """Ablation: Same 3D spatial slot tokens, ZERO cross-slot self-attention!
    Mathematically blind to a Tall PSU in Slot A blocking the 3D camera ray to Fragile PCB in Slot B."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.enc = _BenchEncoder3D(d)
        self.slot_q = nn.Parameter(torch.randn(1, 4, d) * 0.04)
        self.spatial_attn = nn.MultiheadAttention(d, num_heads=4, batch_first=True)
        self.norm_s = nn.LayerNorm(d)
        self.pose_emb = nn.Embedding(2, d)
        self.mlp = nn.Sequential(nn.Linear(d, 128), nn.ReLU(inplace=True), nn.Linear(128, 6))

    def forward(self, x: torch.Tensor, slot_tall_pose: torch.Tensor) -> torch.Tensor:
        fmap = self.enc(x)
        kv = fmap.flatten(2).transpose(1, 2)
        q = self.slot_q.expand(x.shape[0], -1, -1)
        s_tok, _ = self.spatial_attn(q, kv, kv)
        s_tok = self.norm_s(q + s_tok)
        return self.mlp(s_tok + self.pose_emb(slot_tall_pose)).view(x.shape[0], 4, 2, 3)


class CondNeural3D(nn.Module):
    """Cost-conditioned neural policy predicting expected loss for all 16 3D work orders directly."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.enc = _BenchEncoder3D(d)
        self.head = nn.Sequential(
            nn.Linear(d * 4 + 4, 192), nn.ReLU(inplace=True),
            nn.Linear(192, 96), nn.ReLU(inplace=True),
            nn.Linear(96, len(WORK_ORDERS_3D)),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = F.adaptive_avg_pool2d(self.enc(x), 2).flatten(1)
        return self.head(torch.cat([h, c], dim=1))


@torch.no_grad()
def observer_reports_3d(obs: Inspector3D, imgs: np.ndarray, device: torch.device, tau: float = 0.78) -> np.ndarray:
    probs = F.softmax(obs(imgs_to_t(imgs, device)), dim=-1).cpu().numpy()  # [N, 4, 2]
    mx = probs.max(axis=-1)
    pred = probs.argmax(axis=-1)
    return np.where(mx >= tau, pred, REP_UNREAD).astype(np.int64)


def _pose_to_slot_vec(tray: e.Tray3D, p0: int, p1: int) -> list[int]:
    ts = e.tall_slots(tray)
    v = [0, 0, 0, 0]
    v[ts[0]] = int(p0)
    v[ts[1]] = int(p1)
    return v


def pre_render_trays(trays: list[e.Tray3D], res: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Pre-render clean opening frames `[N, H, W, 3]` and all 16 `(p0, p1, y0, y1)` wake-up frames
    `[N, 2, 2, 2, 2, H, W, 3]` once in pure NumPy so training/eval across all 3 seeds is blazing fast!"""
    N = len(trays)
    open_arr = np.empty((N, res, res, 3), dtype=np.uint8)
    wake_arr = np.empty((N, 2, 2, 2, 2, res, res, 3), dtype=np.uint8)
    for i, tr in enumerate(trays):
        ts = e.tall_slots(tr)
        fs = e.fragile_slots(tr)
        open_arr[i] = e.render_tray_3d(tr, {ts[0]: False, ts[1]: False}, {fs[0]: -1, fs[1]: -1}, res=res)
        for p0, p1 in product((0, 1), repeat=2):
            t_inst = {ts[0]: bool(p0), ts[1]: bool(p1)}
            for y0, y1 in product((0, 1), repeat=2):
                wake_arr[i, p0, p1, y0, y1] = e.render_tray_3d(tr, t_inst, {fs[0]: y0, fs[1]: y1}, res=res)
    return open_arr, wake_arr


def empirical_channels_3d(obs: Inspector3D, trays: list[e.Tray3D], wake_clean: np.ndarray,
                          device: torch.device, reps: int, rng_seed: int) -> np.ndarray:
    """Measure true frozen-observer 4-pose check channels `emp[tray, p0, p1, slot, truth, report]`."""
    rng = np.random.default_rng(rng_seed)
    N = len(trays)
    imgs, meta = [], []
    for i, tr in enumerate(trays):
        fs = e.fragile_slots(tr)
        for p0, p1 in product((0, 1), repeat=2):
            for y0, y1 in product((0, 1), repeat=2):
                base = wake_clean[i, p0, p1, y0, y1]
                for _ in range(reps):
                    imgs.append(e.corrupt_3d_rgb(base, rng))
                    meta.append((i, p0, p1, fs[0], fs[1], y0, y1))
    all_reps = []
    for s in range(0, len(imgs), 512):
        all_reps.append(observer_reports_3d(obs, np.stack(imgs[s:s + 512]), device))
    all_reps = np.concatenate(all_reps, axis=0)

    counts = np.zeros((N, 2, 2, 4, 2, 3), dtype=np.float64)
    for idx, (i, p0, p1, f0, f1, y0, y1) in enumerate(meta):
        counts[i, p0, p1, f0, y0, all_reps[idx, f0]] += 1.0
        counts[i, p0, p1, f1, y1, all_reps[idx, f1]] += 1.0
    # Default uniform on non-fragile slots (never queried by planner, masked out in loss)
    denom = counts.sum(axis=-1, keepdims=True)
    probs = np.where(denom > 0, counts / np.maximum(1.0, denom), 1.0 / 3.0)
    return probs.astype(np.float32)


def expected_order_loss_3d(tray: e.Tray3D, ch_4pose: np.ndarray, order: tuple[int, int, int, int],
                           cfg: tuple) -> float:
    """Exact Bayes-optimal expected loss of a 3D work order `(d0, d1, l0, l1)` using `afterimage_sdk.AfterimagePlanner`!"""
    d0, d1, l0, l1 = order
    p0, p1 = 1 - d0, 1 - d1  # 1 = installed early, 0 = deferred
    fs = e.fragile_slots(tray)
    econ = RuntimeEconomics(
        defect_cost=cfg[0], rework_access_cost=cfg[1], repair_cost=cfg[2],
        lock_cost=cfg[3], defer_travel_cost=cfg[4], camera_online=cfg[5],
    )
    planner = AfterimagePlanner(econ)
    loss = (d0 + d1) * econ.defer_travel_cost + (l0 + l1) * econ.lock_cost
    # If a fragile PCB sits behind an early-installed Tall PSU (buried in 3D!), reaching it requires unstacking!
    ts = e.tall_slots(tray)
    t_inst = {ts[0]: bool(p0), ts[1]: bool(p1)}
    for fi, lk in zip(fs, (l0, l1)):
        if lk:
            continue
        buried = e.is_slot_occluded_3d(tray, fi, t_inst)
        loss += planner.expected_post_reset_loss(e.RISK_3D, ch_4pose[p0, p1, fi], buried=buried)
    return float(loss)


def choose_best_order_3d(tray: e.Tray3D, ch_4pose: np.ndarray, cfg: tuple) -> tuple[int, int, int, int]:
    return min(WORK_ORDERS_3D, key=lambda o: expected_order_loss_3d(tray, ch_4pose, o, cfg))


def execute_order_3d(tray: e.Tray3D, order: tuple[int, int, int, int], cfg: tuple,
                     truths: tuple[int, int], reports: tuple[int, int],
                     pred_ch_4pose: np.ndarray) -> dict:
    d0, d1, l0, l1 = order
    p0, p1 = 1 - d0, 1 - d1
    ts = e.tall_slots(tray)
    fs = e.fragile_slots(tray)
    t_inst = {ts[0]: bool(p0), ts[1]: bool(p1)}
    econ = RuntimeEconomics(
        defect_cost=cfg[0], rework_access_cost=cfg[1], repair_cost=cfg[2],
        lock_cost=cfg[3], defer_travel_cost=cfg[4], camera_online=cfg[5],
    )
    planner = AfterimagePlanner(econ)
    defects, unstacks, repairs = 0, 0, 0
    for idx_f, (fi, lk, y_true, rep) in enumerate(zip(fs, (l0, l1), truths, reports)):
        if lk:
            continue
        buried = e.is_slot_occluded_3d(tray, fi, t_inst)
        do_rep = planner.decide_post_reset_repair(e.RISK_3D, pred_ch_4pose[p0, p1, fi], rep, buried=buried)
        if do_rep:
            repairs += 1
            if buried:
                unstacks += 1
        elif y_true == 1:
            defects += 1
    locks = l0 + l1
    defers = d0 + d1
    ret = 14.0 - 4.0 - defects * econ.defect_cost - unstacks * econ.rework_access_cost - repairs * econ.repair_cost - locks * econ.lock_cost - defers * econ.defer_travel_cost
    return dict(ret=float(ret), defects=int(defects), unstacks=int(unstacks), repairs=int(repairs), locks=int(locks), defers=int(defers))


@torch.no_grad()
def predict_4pose_channels(net: nn.Module, trays: list[e.Tray3D], open_imgs: np.ndarray, device: torch.device) -> np.ndarray:
    """Returns `[N, 2 p0, 2 p1, 4 slots, 2 truth, 3 report]` probabilities."""
    N = len(trays)
    X = imgs_to_t(open_imgs, device)
    out = np.empty((N, 2, 2, 4, 2, 3), dtype=np.float32)
    for p0, p1 in product((0, 1), repeat=2):
        pv = torch.tensor([_pose_to_slot_vec(tr, p0, p1) for tr in trays], dtype=torch.long, device=device)
        out[:, p0, p1] = F.softmax(net(X, pv), dim=-1).cpu().numpy()
    return out


def train_seed_3d(seed: int, trays: list[e.Tray3D], open_clean: np.ndarray, wake_clean: np.ndarray, device: torch.device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Train frozen Inspector3D strictly on unoccluded 3D PCBs (ZERO UNREAD labels!)
    ox, oy, om = [], [], []
    for i, tr in enumerate(trays):
        ts = e.tall_slots(tr)
        fs = e.fragile_slots(tr)
        for p0, p1 in product((0, 1), repeat=2):
            t_inst = {ts[0]: bool(p0), ts[1]: bool(p1)}
            v0 = not e.is_slot_occluded_3d(tr, fs[0], t_inst)
            v1 = not e.is_slot_occluded_3d(tr, fs[1], t_inst)
            if not (v0 or v1):
                continue
            for y0, y1 in product((0, 1), repeat=2):
                y_arr = [0, 0, 0, 0]; y_arr[fs[0]] = y0; y_arr[fs[1]] = y1
                m_arr = [0.0, 0.0, 0.0, 0.0]; m_arr[fs[0]] = float(v0); m_arr[fs[1]] = float(v1)
                ox.append(e.corrupt_3d_rgb(wake_clean[i, p0, p1, y0, y1], rng))
                oy.append(y_arr)
                om.append(m_arr)
    X_o = imgs_to_t(np.stack(ox), device)
    Y_o = torch.tensor(oy, dtype=torch.long, device=device)
    M_o = torch.tensor(om, dtype=torch.float32, device=device)

    obs = Inspector3D().to(device)
    opt = torch.optim.AdamW(obs.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=32)
    for _ in range(32):
        perm = torch.randperm(len(X_o), device=device)
        for s in range(0, len(X_o), 128):
            idx = perm[s:s + 128]
            logits = obs(X_o[idx])
            raw = F.cross_entropy(logits.reshape(-1, 2), Y_o[idx].reshape(-1), reduction="none").view(-1, 4)
            loss = (raw * M_o[idx]).sum() / M_o[idx].sum().clamp(min=1.0)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    obs.eval()
    torch.save(obs.state_dict(), MODEL_DIR / f"ins3d_s{seed}.pt")

    # 2. Empirical 4-pose check channels from the frozen Inspector3D (ZERO prices, ZERO occlusion labels!)
    emp = empirical_channels_3d(obs, trays, wake_clean, device, reps=3, rng_seed=seed + 303)
    cx, cp, cy, cm = [], [], [], []
    for i, tr in enumerate(trays):
        fs = e.fragile_slots(tr)
        fmask = [0.0, 0.0, 0.0, 0.0]; fmask[fs[0]] = 1.0; fmask[fs[1]] = 1.0
        for p0, p1 in product((0, 1), repeat=2):
            pv = _pose_to_slot_vec(tr, p0, p1)
            for _ in range(4):
                cx.append(e.corrupt_3d_rgb(open_clean[i], rng))
                cp.append(pv)
                cy.append(emp[i, p0, p1])
                cm.append(fmask)
    Xc = imgs_to_t(np.stack(cx), device)
    Pc = torch.tensor(cp, dtype=torch.long, device=device)
    Yc = torch.tensor(np.stack(cy), dtype=torch.float32, device=device)
    Mc = torch.tensor(cm, dtype=torch.float32, device=device)  # [N, 4]

    def _fit_chk(net: nn.Module, epochs: int = 42) -> nn.Module:
        net = net.to(device)
        o = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=epochs)
        for _ in range(epochs):
            perm = torch.randperm(len(Xc), device=device)
            for s in range(0, len(Xc), 128):
                idx = perm[s:s + 128]
                lp = F.log_softmax(net(Xc[idx], Pc[idx]), dim=-1)  # [B, 4, 2, 3]
                ce = -(Yc[idx] * lp).sum(dim=-1).mean(dim=-1)       # [B, 4]
                loss = (ce * Mc[idx]).sum() / Mc[idx].sum().clamp(min=1.0)
                o.zero_grad(); loss.backward(); o.step()
            sc.step()
        net.eval()
        return net

    sa = _fit_chk(SlotAttnCheck3D())
    torch.save(sa.state_dict(), MODEL_DIR / f"slot_attn3d_s{seed}.pt")
    ind = _fit_chk(IndepSlotCheck3D())
    torch.save(ind.state_dict(), MODEL_DIR / f"indep_slot3d_s{seed}.pt")

    # 3. Train CondNeural3D baseline across in-range economics (excluding OOD high_stakes_ood c_def=45!)
    tr_cfgs = [
        (12.0, 1.5, 1.6, 1.8, 0.85, True),
        (18.0, 2.35, 1.6, 2.15, 0.85, True),
        (24.0, 3.0, 1.6, 2.4, 0.85, True),
        (18.0, 2.35, 1.6, 2.15, 0.85, False),
        (18.0, 2.4, 1.6, 1.0, 0.85, True),
    ]
    nx, nv, ny = [], [], []
    for i, tr in enumerate(trays):
        for cfg in tr_cfgs:
            losses = np.array([expected_order_loss_3d(tr, emp[i], o, cfg) for o in WORK_ORDERS_3D], dtype=np.float32)
            for _ in range(2):
                nx.append(e.corrupt_3d_rgb(open_clean[i], rng))
                nv.append(cfg_vec_3d(cfg))
                ny.append(losses)
    Xn = imgs_to_t(np.stack(nx), device)
    Vn = torch.tensor(np.stack(nv), dtype=torch.float32, device=device)
    Yn = torch.tensor(np.stack(ny), dtype=torch.float32, device=device)
    cn = CondNeural3D().to(device)
    on = torch.optim.AdamW(cn.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scn = torch.optim.lr_scheduler.CosineAnnealingLR(on, T_max=40)
    for _ in range(40):
        perm = torch.randperm(len(Xn), device=device)
        for s in range(0, len(Xn), 128):
            idx = perm[s:s + 128]
            loss = F.smooth_l1_loss(cn(Xn[idx], Vn[idx]), Yn[idx])
            on.zero_grad(); loss.backward(); on.step()
        scn.step()
    cn.eval()
    torch.save(cn.state_dict(), MODEL_DIR / f"cond_neural3d_s{seed}.pt")


def _static_back_to_front_order(tray: e.Tray3D) -> tuple[int, int, int, int]:
    """Fixed geometric heuristic: assumes camera is always at FRONT, so defers Tall PSUs in Front slots (0, 1)
    and installs Rear Tall PSUs (2, 3) early! Succeeds from Front camera, FAILS on Rear/Left/Right cameras."""
    ts = e.tall_slots(tray)
    return (1 if ts[0] in (0, 1) else 0, 1 if ts[1] in (0, 1) else 0, 0, 0)


@torch.no_grad()
def run_online_activecal_3d(split: str, trays: list[e.Tray3D], models_list: list, device: torch.device) -> dict:
    """Zero-human-label online lens-smudge & unfamiliar purple-PCB test using `afterimage_sdk.ActiveCalMonitor`!"""
    shifts = ("clean", "lens_smudge_3d", "unfamiliar_purple_pcb")
    pols = ("ActiveCal-3D", "Static-Afterimage-3D", "Shortest-Path-3D", "Cond-Neural-3D")
    cfg = e.REGIMES_3D["default_cam_on"]
    n_streams = 2 if split == "val" else 3
    stream_len = 20
    rows = []

    for si, (sd, obs, sa, _, cn) in enumerate(models_list):
        for st_i in range(n_streams):
            for sh in shifts:
                cal = ActiveCalMonitor(n_slots=1, hazard=0.12, cluster_thresh=0.22)
                for ep in range(-4, stream_len):
                    base_tr = trays[(st_i * 24 + ep + 4) % len(trays)]
                    active_sh = "clean" if ep < 0 else sh
                    tr = e.Tray3D(
                        tray_id=base_tr.tray_id, comp_types=base_tr.comp_types, cam_side=base_tr.cam_side,
                        cam_eye=base_tr.cam_eye, cam_target=base_tr.cam_target, bench_tint=base_tr.bench_tint,
                        unfamiliar_pcb=(active_sh == "unfamiliar_purple_pcb"),
                    )
                    ts = e.tall_slots(tr)
                    fs = e.fragile_slots(tr)
                    rng_ep = np.random.default_rng(tr.tray_id * 1000 + sd * 13 + ep + 99)
                    im0 = e.corrupt_3d_rgb(e.render_tray_3d(tr, {ts[0]: False, ts[1]: False}, {fs[0]: -1, fs[1]: -1}, res=96), rng_ep)
                    base_ch = predict_4pose_channels(sa, [tr], im0[None], device)[0]  # [2, 2, 4, 2, 3]
                    cv = torch.tensor(cfg_vec_3d(cfg)[None], device=device)
                    cn_o = WORK_ORDERS_3D[int(torch.argmin(cn(imgs_to_t(im0[None], device), cv)[0]).item())]

                    # Unsupervised visual cluster from PCB live frame hue (green vs OOD purple) — ZERO labels!
                    y_true = (int(rng_ep.random() < e.RISK_3D), int(rng_ep.random() < e.RISK_3D))
                    # Live torque jam right after seating fragile PCBs (95% TPR, 2% FPR)
                    tq = [bool(rng_ep.random() < (0.95 if yt else 0.02)) for yt in y_true]

                    # Live camera-level cross-modal check right after seating (zero human labels!)
                    live_im_open = e.corrupt_3d_rgb(
                        e.render_tray_3d(tr, {ts[0]: False, ts[1]: False}, {fs[0]: y_true[0], fs[1]: y_true[1]},
                                         res=96, smudge=(active_sh == "lens_smudge_3d")),
                        rng_ep,
                    )
                    mid = live_im_open[24:76, 20:76].astype(np.float32) / 255.0
                    pcb_sig = np.concatenate([
                        np.percentile(mid[:, :, 1] - mid[:, :, 0], [50, 90, 98]),
                        np.percentile(mid[:, :, 2] - mid[:, :, 1], [50, 90, 98]),
                    ])
                    cid = cal.get_cluster(pcb_sig)
                    live_reps = observer_reports_3d(obs, live_im_open[None], device)[0]
                    for fi, is_tq in zip(fs, tq):
                        if is_tq and cal.should_audit(cid, float(base_ch[0, 0, fi, 1, 1])):
                            cal.record_physical_audit(cid, int(live_reps[fi]))

                    cal_ch = base_ch.copy()
                    for p0, p1 in product((0, 1), repeat=2):
                        for fi in fs:
                            cal_ch[p0, p1, fi] = cal.calibrate_channel(base_ch[p0, p1, fi], slot=0, cid=cid)

                    orders = {
                        "ActiveCal-3D": choose_best_order_3d(tr, cal_ch, cfg),
                        "Static-Afterimage-3D": choose_best_order_3d(tr, base_ch, cfg),
                        "Shortest-Path-3D": (0, 0, 0, 0),
                        "Cond-Neural-3D": cn_o,
                    }
                    # Execute paired wake-up frame (with lens smudge if active!)
                    for pol in pols:
                        o = orders[pol]
                        p0, p1 = 1 - o[0], 1 - o[1]
                        im_w = e.corrupt_3d_rgb(
                            e.render_tray_3d(
                                tr, {ts[0]: bool(p0), ts[1]: bool(p1)},
                                {fs[0]: y_true[0], fs[1]: y_true[1]},
                                {fs[0]: bool(o[2]), fs[1]: bool(o[3])},
                                res=96, smudge=(active_sh == "lens_smudge_3d"),
                            ), rng_ep,
                        )
                        reps_w = observer_reports_3d(obs, im_w[None], device)[0]
                        ch_use = cal_ch if pol == "ActiveCal-3D" else base_ch
                        res = execute_order_3d(tr, o, cfg, y_true, (int(reps_w[fs[0]]), int(reps_w[fs[1]])), ch_use)
                        if pol == "ActiveCal-3D":
                            for fi, lk in zip(fs, (o[2], o[3])):
                                if not lk:
                                    exp_u = float((1.0 - e.RISK_3D) * base_ch[p0, p1, fi, 0, 2] + e.RISK_3D * base_ch[p0, p1, fi, 1, 2])
                                    cal.observe_wakeup(0, int(reps_w[fi]), exp_u, cid=cid)
                        rows.append(dict(seed=sd, stream=st_i, ep=ep, shift=sh, tray=tr.tray_id, policy=pol, **res))

    summary, curves = {}, {}
    for sh in shifts:
        post = {p: [r for r in rows if r["shift"] == sh and r["policy"] == p and r["ep"] >= 0] for p in pols}
        sh_pol = {}
        for p in pols:
            rl = post[p]
            e04 = [r for r in rl if r["ep"] < 5]
            sh_pol[p] = dict(
                ret=round(float(np.mean([r["ret"] for r in rl])), 4),
                ret_ep0_4=round(float(np.mean([r["ret"] for r in e04])), 4),
                defect=round(float(np.mean([r["defects"] > 0 for r in rl])), 4),
                locks=round(float(np.mean([r["locks"] for r in rl])), 4),
                locks_ep0_4=round(float(np.mean([r["locks"] for r in e04])), 4),
                unstacks=round(float(np.mean([r["unstacks"] for r in rl])), 4),
            )
        trays_u = sorted({r["tray"] for r in post["ActiveCal-3D"]})
        kvec = {p: np.array([np.mean([r["ret"] for r in post[p] if r["tray"] == tid]) for tid in trays_u]) for p in pols}
        cis = {
            f"active_minus_{op}": paired_kit_bootstrap_ci(kvec["ActiveCal-3D"], kvec[op], seed=9500 + oi)
            for oi, op in enumerate(("Static-Afterimage-3D", "Shortest-Path-3D", "Cond-Neural-3D"))
        }
        summary[sh] = dict(policies=sh_pol, paired_cis=cis)
        curves[sh] = {
            p: [
                dict(
                    ep=ep,
                    ret=round(float(np.mean([r["ret"] for r in rows if r["shift"] == sh and r["policy"] == p and r["ep"] == ep])), 4),
                    locks=round(float(np.mean([r["locks"] for r in rows if r["shift"] == sh and r["policy"] == p and r["ep"] == ep])), 4),
                    defect=round(float(np.mean([r["defects"] > 0 for r in rows if r["shift"] == sh and r["policy"] == p and r["ep"] == ep])), 4),
                )
                for ep in range(-4, stream_len)
            ]
            for p in pols
        }
    return dict(summary=summary, curves=curves)


def _img_to_b64(u8: np.ndarray) -> str:
    buf = BytesIO()
    Image.fromarray(u8).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@torch.no_grad()
def export_interactive_showcase(trays: list[e.Tray3D], obs: Inspector3D, sa: SlotAttnCheck3D, cn: CondNeural3D, device: torch.device):
    """Export real held-out 160x160 3D raytraced showcase scenarios with exact model predictions
    for `website/afterimage_showcase.html` (zero PyTorch needed in the browser!)."""
    # Pick held-out test tray 97000 (Tall Front 0,1 + Fragile Rear 2,3) and render ALL 4 camera viewpoints!
    base_id = trays[0].tray_id
    scenarios = []
    for c_side in (e.CAM_FRONT, e.CAM_REAR, e.CAM_LEFT, e.CAM_RIGHT):
        tr = e.generate_tray_3d(base_id, cam_side=c_side, pattern_idx=0)
        ts = e.tall_slots(tr)
        fs = e.fragile_slots(tr)
        im0_96 = e.render_tray_3d(tr, {ts[0]: False, ts[1]: False}, {fs[0]: -1, fs[1]: -1}, res=96)
        ch = predict_4pose_channels(sa, [tr], im0_96[None], device)[0]
        # True jammed state on Slot 2 (Rear-Left), seated on Slot 3 (Rear-Right)
        im_open_hi = e.render_tray_3d(tr, {ts[0]: False, ts[1]: False}, {fs[0]: -1, fs[1]: -1}, res=160)
        im_std_hi = e.render_tray_3d(tr, {ts[0]: True, ts[1]: True}, {fs[0]: 1, fs[1]: 0}, res=160)
        im_def_hi = e.render_tray_3d(tr, {ts[0]: False, ts[1]: False}, {fs[0]: 1, fs[1]: 0}, res=160)
        im_lck_hi = e.render_tray_3d(tr, {ts[0]: True, ts[1]: True}, {fs[0]: 0, fs[1]: 0}, {fs[0]: True, fs[1]: True}, res=160)
        im_smg_hi = e.render_tray_3d(tr, {ts[0]: False, ts[1]: False}, {fs[0]: 1, fs[1]: 0}, res=160, smudge=True)

        reg_out = {}
        for rname, cfg in e.REGIMES_3D.items():
            o_ai = choose_best_order_3d(tr, ch, cfg)
            o_st = _static_back_to_front_order(tr)
            cv = torch.tensor(cfg_vec_3d(cfg)[None], device=device)
            o_cn = WORK_ORDERS_3D[int(torch.argmin(cn(imgs_to_t(im0_96[None], device), cv)[0]).item())]
            reg_out[rname] = dict(
                afterimage_order=list(o_ai),
                static_b2f_order=list(o_st),
                cond_neural_order=list(o_cn),
                shortest_path_order=[0, 0, 0, 0],
            )
        scenarios.append(dict(
            tray_id=tr.tray_id,
            cam_side=e.CAM_NAMES[c_side],
            vis_tall_early=[round(e.raycast_slot_visible_3d(tr, f, {ts[0]: True, ts[1]: True}), 2) for f in fs],
            vis_tall_defer=[round(e.raycast_slot_visible_3d(tr, f, {ts[0]: False, ts[1]: False}), 2) for f in fs],
            pred_jam_recall_early=[round(float(ch[1, 1, f, 1, 1]), 3) for f in fs],
            pred_jam_recall_defer=[round(float(ch[0, 0, f, 1, 1]), 3) for f in fs],
            regimes=reg_out,
            frames=dict(
                opening=_img_to_b64(im_open_hi),
                tall_early=_img_to_b64(im_std_hi),
                tall_defer=_img_to_b64(im_def_hi),
                clamped=_img_to_b64(im_lck_hi),
                smudged=_img_to_b64(im_smg_hi),
            ),
        ))
    save_json(OUT_DIR / "showcase_3d.json", dict(tray_id=base_id, scenarios=scenarios))


@torch.no_grad()
def evaluate_split_3d(split: str, device: torch.device, trials: int = 6) -> dict:
    t0 = time.time()
    trays = e.get_trays_3d(split)
    phys_audit = e.verify_3d_occlusion_physics(split)
    assert phys_audit["max_occl_pixel_l1"] == 0.0, f"Occlusion leak detected: {phys_audit}"

    sha = {p.name: sha256_file(p) for p in sorted(MODEL_DIR.glob("*.pt"))}
    runner_sha = sha256_file(Path(__file__))
    env_sha = sha256_file(Path(e.__file__))
    if split == "test":
        vdoc = json.loads((OUT_DIR / "afterimage_3d_val.json").read_text(encoding="utf-8"))
        assert vdoc["sha256"] == sha, "Checkpoint SHA mismatch after val freeze!"
        assert vdoc["runner_sha256"] == runner_sha, "Runner SHA mismatch after val freeze!"
        assert vdoc["env_sha256"] == env_sha, "Env SHA mismatch after val freeze!"

    open_clean, wake_clean = pre_render_trays(trays, res=96)
    models_list = []
    for sd in SEEDS:
        obs = Inspector3D().to(device); obs.load_state_dict(torch.load(MODEL_DIR / f"ins3d_s{sd}.pt", map_location=device, weights_only=True)); obs.eval()
        sa = SlotAttnCheck3D().to(device); sa.load_state_dict(torch.load(MODEL_DIR / f"slot_attn3d_s{sd}.pt", map_location=device, weights_only=True)); sa.eval()
        ind = IndepSlotCheck3D().to(device); ind.load_state_dict(torch.load(MODEL_DIR / f"indep_slot3d_s{sd}.pt", map_location=device, weights_only=True)); ind.eval()
        cn = CondNeural3D().to(device); cn.load_state_dict(torch.load(MODEL_DIR / f"cond_neural3d_s{sd}.pt", map_location=device, weights_only=True)); cn.eval()
        models_list.append((sd, obs, sa, ind, cn))

    # 1. Channel L1 & Frozen Observer Accuracy Audit
    rng_a = np.random.default_rng(7700 if split == "val" else 9900)
    open_noisy = np.stack([e.corrupt_3d_rgb(im, rng_a) for im in open_clean])
    obs_accs, sa_l1s, ind_l1s = [], [], []
    emp_by_seed = []
    for sd, obs, sa, ind, cn in models_list:
        emp = empirical_channels_3d(obs, trays, wake_clean, device, reps=3, rng_seed=sd + (500 if split == "val" else 900))
        emp_by_seed.append(emp)
        p_sa = predict_4pose_channels(sa, trays, open_noisy, device)
        p_ind = predict_4pose_channels(ind, trays, open_noisy, device)
        for i, tr in enumerate(trays):
            ts = e.tall_slots(tr)
            fs = e.fragile_slots(tr)
            for p0, p1 in product((0, 1), repeat=2):
                t_inst = {ts[0]: bool(p0), ts[1]: bool(p1)}
                for fi in fs:
                    sa_l1s.append(float(np.abs(p_sa[i, p0, p1, fi] - emp[i, p0, p1, fi]).sum(axis=-1).mean()))
                    ind_l1s.append(float(np.abs(p_ind[i, p0, p1, fi] - emp[i, p0, p1, fi]).sum(axis=-1).mean()))
                    if not e.is_slot_occluded_3d(tr, fi, t_inst):
                        obs_accs.append(0.5 * (emp[i, p0, p1, fi, 0, 0] + emp[i, p0, p1, fi, 1, 1]))
    audit = dict(
        n_trays=len(trays),
        obs_readable_acc=round(float(np.mean(obs_accs)), 4),
        slot_attn_l1=round(float(np.mean(sa_l1s)), 4),
        indep_slot_l1=round(float(np.mean(ind_l1s)), 4),
        physics_proof=phys_audit,
    )
    print(f"=== Afterimage-3D ({split.upper()}, device={device}) ===", flush=True)
    print(f"  Audit: obs_acc={audit['obs_readable_acc']*100:.2f}% | SlotAttn L1={audit['slot_attn_l1']:.4f} vs IndepSlot L1={audit['indep_slot_l1']:.4f} | max_occl_px_L1={phys_audit['max_occl_pixel_l1']}", flush=True)

    # 2. Full 4-Regime Evaluation across all 72 unseen 3D trays (balanced across Front/Rear/Left/Right!)
    rows = []
    for si, (sd, obs, sa, ind, cn) in enumerate(models_list):
        emp = emp_by_seed[si]
        p_sa = predict_4pose_channels(sa, trays, open_noisy, device)
        p_ind = predict_4pose_channels(ind, trays, open_noisy, device)
        for rname, cfg in e.REGIMES_3D.items():
            cv = torch.tensor(np.repeat(cfg_vec_3d(cfg)[None], len(trays), axis=0), device=device)
            cn_losses = cn(imgs_to_t(open_noisy, device), cv).cpu().numpy()
            for i, tr in enumerate(trays):
                fs = e.fragile_slots(tr)
                opt_o = choose_best_order_3d(tr, emp[i], cfg)
                orders = {
                    "Afterimage-3D": choose_best_order_3d(tr, p_sa[i], cfg),
                    "Indep-Slot-3D": choose_best_order_3d(tr, p_ind[i], cfg),
                    "Cond-Neural-3D": WORK_ORDERS_3D[int(np.argmin(cn_losses[i]))],
                    "Static-BackToFront": _static_back_to_front_order(tr),
                    "Shortest-Path-3D": (0, 0, 0, 0),
                    "Oracle-3D": opt_o,
                }
                ch_map = {
                    "Afterimage-3D": p_sa[i],
                    "Indep-Slot-3D": p_ind[i],
                    "Cond-Neural-3D": emp[i],  # generous oracle recovery to isolate work-order quality
                    "Static-BackToFront": emp[i],
                    "Shortest-Path-3D": emp[i],
                    "Oracle-3D": emp[i],
                }
                rng_t = np.random.default_rng(tr.tray_id * 1000 + sd * 11 + list(e.REGIMES_3D).index(rname))
                truths = (rng_t.random((trials, 2)) < e.RISK_3D).astype(int)
                used_poses = sorted({(1 - o[0], 1 - o[1]) for o in orders.values()})
                pose_reps = {}
                for p0, p1 in used_poses:
                    w_imgs = [e.corrupt_3d_rgb(wake_clean[i, p0, p1, int(truths[t, 0]), int(truths[t, 1])], rng_t) for t in range(trials)]
                    pose_reps[(p0, p1)] = observer_reports_3d(obs, np.stack(w_imgs), device)
                for pol in POLICIES_3D:
                    o = orders[pol]
                    p0, p1 = 1 - o[0], 1 - o[1]
                    is_opt = float(o == opt_o)
                    for t in range(trials):
                        res = execute_order_3d(
                            tr, o, cfg, (int(truths[t, 0]), int(truths[t, 1])),
                            (int(pose_reps[(p0, p1)][t, fs[0]]), int(pose_reps[(p0, p1)][t, fs[1]])),
                            ch_map[pol],
                        )
                        rows.append(dict(seed=sd, regime=rname, tray=tr.tray_id, cam=e.CAM_NAMES[tr.cam_side],
                                         policy=pol, opt_match=is_opt, **res))

    # 3. Paired 360-Degree Opposite-Camera Viewpoint Reversal Test (EXACT SAME physical trays at Front vs Rear / Left vs Right!)
    rev_hits = {p: [] for p in POLICIES_3D}
    cfg_def = e.REGIMES_3D["default_cam_on"]
    for sd, obs, sa, ind, cn in models_list:
        for i, tr_a in enumerate(trays):
            opp_side = {e.CAM_FRONT: e.CAM_REAR, e.CAM_REAR: e.CAM_FRONT, e.CAM_LEFT: e.CAM_RIGHT, e.CAM_RIGHT: e.CAM_LEFT}[tr_a.cam_side]
            tr_b = e.generate_tray_3d(tr_a.tray_id, cam_side=opp_side, pattern_idx=e.LAYOUT_PATTERNS.index(tr_a.comp_types))
            ts = e.tall_slots(tr_a)
            fs = e.fragile_slots(tr_a)
            im_a = e.corrupt_3d_rgb(e.render_tray_3d(tr_a, {ts[0]: False, ts[1]: False}, {fs[0]: -1, fs[1]: -1}, res=96), rng_a)
            im_b = e.corrupt_3d_rgb(e.render_tray_3d(tr_b, {ts[0]: False, ts[1]: False}, {fs[0]: -1, fs[1]: -1}, res=96), rng_a)
            # Check exact oracle work order on both viewpoints
            def _ideal_ch(tr_x):
                c = np.zeros((2, 2, 4, 2, 3), dtype=np.float32)
                for p0, p1 in product((0, 1), repeat=2):
                    ti = {ts[0]: bool(p0), ts[1]: bool(p1)}
                    for fi in fs:
                        if e.is_slot_occluded_3d(tr_x, fi, ti):
                            c[p0, p1, fi] = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
                        else:
                            c[p0, p1, fi] = [[0.99, 0.01, 0.0], [0.01, 0.99, 0.0]]
                return c
            opt_a = choose_best_order_3d(tr_a, _ideal_ch(tr_a), cfg_def)
            opt_b = choose_best_order_3d(tr_b, _ideal_ch(tr_b), cfg_def)
            if opt_a == opt_b:
                continue  # Only score paired trays where opposite camera genuinely reverses optimal 3D order!
            ch_sa = predict_4pose_channels(sa, [tr_a, tr_b], np.stack([im_a, im_b]), device)
            ch_in = predict_4pose_channels(ind, [tr_a, tr_b], np.stack([im_a, im_b]), device)
            cv2 = torch.tensor(np.repeat(cfg_vec_3d(cfg_def)[None], 2, axis=0), device=device)
            cn_l = cn(imgs_to_t(np.stack([im_a, im_b]), device), cv2).cpu().numpy()
            pair_orders = {
                "Afterimage-3D": (choose_best_order_3d(tr_a, ch_sa[0], cfg_def), choose_best_order_3d(tr_b, ch_sa[1], cfg_def)),
                "Indep-Slot-3D": (choose_best_order_3d(tr_a, ch_in[0], cfg_def), choose_best_order_3d(tr_b, ch_in[1], cfg_def)),
                "Cond-Neural-3D": (WORK_ORDERS_3D[int(np.argmin(cn_l[0]))], WORK_ORDERS_3D[int(np.argmin(cn_l[1]))]),
                "Static-BackToFront": (_static_back_to_front_order(tr_a), _static_back_to_front_order(tr_b)),
                "Shortest-Path-3D": ((0, 0, 0, 0), (0, 0, 0, 0)),
                "Oracle-3D": (opt_a, opt_b),
            }
            for p, (oa, ob) in pair_orders.items():
                rev_hits[p].append(float(oa == opt_a and ob == opt_b))
    viewpoint_reversal = {p: round(float(np.mean(v)), 4) for p, v in rev_hits.items()}
    print(f"  Paired Opposite-Camera Viewpoint Reversal (both views exact optimal, n={len(rev_hits['Afterimage-3D'])//3} pairs): {viewpoint_reversal}", flush=True)

    # Summarize 4 regimes with paired kit-clustered 95% CIs
    reg_summary = {}
    for rname in e.REGIMES_3D:
        sub = [r for r in rows if r["regime"] == rname]
        trays_u = sorted({r["tray"] for r in sub})
        p_d, k_ret, k_opt = {}, {}, {}
        for p in POLICIES_3D:
            pr = [r for r in sub if r["policy"] == p]
            p_d[p] = dict(
                ret=round(float(np.mean([r["ret"] for r in pr])), 4),
                opt_match=round(float(np.mean([r["opt_match"] for r in pr])), 4),
                defect=round(float(np.mean([r["defects"] > 0 for r in pr])), 4),
                unstacks=round(float(np.mean([r["unstacks"] for r in pr])), 4),
                locks=round(float(np.mean([r["locks"] for r in pr])), 4),
                defers=round(float(np.mean([r["defers"] for r in pr])), 4),
            )
            k_ret[p] = np.array([np.mean([r["ret"] for r in pr if r["tray"] == tid]) for tid in trays_u])
            k_opt[p] = np.array([np.mean([r["opt_match"] for r in pr if r["tray"] == tid]) for tid in trays_u])
        cis = {
            f"afterimage_minus_{op}": dict(
                ret=paired_kit_bootstrap_ci(k_ret["Afterimage-3D"], k_ret[op], seed=9600 + oi),
                opt_match=paired_kit_bootstrap_ci(k_opt["Afterimage-3D"], k_opt[op], seed=9700 + oi),
            )
            for oi, op in enumerate(("Indep-Slot-3D", "Cond-Neural-3D", "Static-BackToFront", "Shortest-Path-3D", "Oracle-3D"))
        }
        reg_summary[rname] = dict(policies=p_d, paired_cis=cis)

    # 4. Online ActiveCal-3D evaluation (smudge + unfamiliar purple PCB)
    online_res = run_online_activecal_3d(split, trays, models_list, device)
    if split == "test":
        export_interactive_showcase(trays, models_list[0][1], models_list[0][2], models_list[0][4], device)

    doc = dict(
        split=split, n_trays=len(trays), n_seeds=len(SEEDS), trials=trials,
        sha256=sha, runner_sha256=runner_sha, env_sha256=env_sha,
        audit=audit, viewpoint_reversal=viewpoint_reversal,
        regimes=reg_summary, online=online_res, elapsed_sec=round(time.time() - t0, 1),
    )
    save_json(OUT_DIR / f"afterimage_3d_{split}.json", doc)

    print(f"\n=== Afterimage-3D Regimes Summary ({split.upper()}, 4 camera viewpoints) ===", flush=True)
    for rname in e.REGIMES_3D:
        print(f"  [{rname:17s}]", flush=True)
        for p in POLICIES_3D:
            d = reg_summary[rname]["policies"][p]
            print(f"    {p:18s}: ret={d['ret']:+6.2f} | opt={d['opt_match']*100:5.1f}% | def={d['defect']*100:4.1f}% | unst={d['unstacks']:.2f} | lck={d['locks']:.2f}", flush=True)
    print(f"\n=== Afterimage-3D Online ActiveCal ({split.upper()}, ZERO human labels) ===", flush=True)
    for sh, sd_out in online_res["summary"].items():
        print(f"  [{sh:21s}]", flush=True)
        for p, d in sd_out["policies"].items():
            print(f"    {p:21s}: ret={d['ret']:+6.2f} (ep0-4:{d['ret_ep0_4']:+5.2f}) | def={d['defect']*100:4.1f}% | lck={d['locks']:.2f} (ep0-4:{d['locks_ep0_4']:.2f})", flush=True)
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "val", "test", "train_and_val"])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Afterimage-3D device={device}", flush=True)
    if args.cmd in ("train", "train_and_val"):
        t0 = time.time()
        tr_trays = e.get_trays_3d("train")
        open_tr, wake_tr = pre_render_trays(tr_trays, res=96)
        print(f"  Pre-rendered {len(tr_trays)} 3D train trays ({len(tr_trays)*17} raytraced frames) in {time.time()-t0:.1f}s", flush=True)
        for sd in SEEDS:
            ts = time.time()
            train_seed_3d(sd, tr_trays, open_tr, wake_tr, device)
            print(f"  Trained Afterimage-3D seed {sd} in {time.time()-ts:.1f}s", flush=True)
    if args.cmd in ("val", "train_and_val"):
        evaluate_split_3d("val", device)
    if args.cmd == "test":
        evaluate_split_3d("test", device)


if __name__ == "__main__":
    main()
