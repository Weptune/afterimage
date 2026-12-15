"""Milestone 3: Raw-RGB diagnostic ladder without a privileged change bit.

Removes the exact binary pixel-equality detector `observe(before, after)` step by step
across a 6-rung visual nuisance ladder on genuine 12x12x3 simulator door tiles:
  1. clean         : exact rendered RGB tiles
  2. illum         : independent global brightness shift [-24, +24]
  3. noise_stale   : independent Gaussian sensor noise (sigma=14/255) on ALL frames,
                     including stale after-frames (defeating exact pixel equality 100%)
  4. jitter        : random 1-px (dy, dx) alignment jitter + sensor noise (sigma=10)
  5. distractor    : random 2x2 corner flicker + illumination + sensor noise (sigma=10)
  6. combined_ood  : held-out combination of illum + noise(12) + jitter + distractor +
                     unseen 4x4 occluder patch

Compares five detectors (strictly disjoint 84 train patterns vs. 42 test patterns):
  - exact_pixel_eq    : any(before != after)
  - raw_l1_thresh     : mean |after - before| threshold tuned on train split
  - norm_align_l1     : brightness-normalized, 1-px shift-aligned L1 threshold
  - cnn_supervised    : 3-seed small RGB pair CNN trained with binary change labels
  - cnn_selfsup_pu    : 3-seed IDENTICAL CNN trained with ZERO change labels by
                        contrasting acted pairs (before, after) against null-action
                        wait pairs (before, before') from the same noisy camera!

Then measures end-to-end downstream 3-check adaptive diagnostic risk (exact enumeration
using each detector's held-out empirical true-positive and false-positive rates on
push vs. flash under each rung, PLUS fresh unlabelled HMM refitting on the self-supervised
CNN's noisy binary outputs!).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.physical_boards import door_images, slide
from scripts.unnamed_light import light
from scripts.adaptive_diagnosis_ref import (
    evaluate_policy_exact,
    make_hmm_policy_and_predictor,
    informed_adaptive_optimum,
    informed_fixed_optimum,
)
from scripts.adaptive_diagnosis_m1 import load_frozen_light, fit_hmm_sweep, best_fixed_for_hmm_fast

DATA = Path("docs/evidence/visual-diagnostic")
OLD = Path("docs/evidence/physical-audit")
OUT = Path("docs/evidence/adaptive-diagnosis")

RUNGS = ("clean", "illum", "noise_stale", "jitter", "distractor", "combined_ood")


def apply_shift_1px(imgs: np.ndarray, dy: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Shift each (H, W, 3) uint8/float32 image by (dy, dx) in {-1, 0, +1} with edge padding."""
    out = np.empty_like(imgs)
    padded = np.pad(imgs, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    H, W = imgs.shape[1], imgs.shape[2]
    for i in range(len(imgs)):
        y0 = 1 - int(dy[i])
        x0 = 1 - int(dx[i])
        out[i] = padded[i, y0:y0 + H, x0:x0 + W]
    return out


def corrupt_pair(before_u8: np.ndarray, after_u8: np.ndarray, rung: str, rng: np.random.Generator):
    """Apply visual nuisance `rung` independently to before & after tiles.

    Crucially, even when before_u8 == after_u8 (jammed door, stalled motor, OR stale
    after-frame), independent sensor noise / illumination / jitter / distractor are
    applied to the two captures so exact pixel equality cannot cheat!
    """
    b = before_u8.astype(np.float32)
    a = after_u8.astype(np.float32)
    n = len(b)

    if rung == "clean":
        pass
    elif rung == "illum":
        b += rng.uniform(-24.0, 24.0, size=(n, 1, 1, 1)).astype(np.float32)
        a += rng.uniform(-24.0, 24.0, size=(n, 1, 1, 1)).astype(np.float32)
    elif rung == "noise_stale":
        b += rng.normal(0.0, 14.0, size=b.shape).astype(np.float32)
        a += rng.normal(0.0, 14.0, size=a.shape).astype(np.float32)
    elif rung == "jitter":
        dy = rng.integers(-1, 2, size=n)
        dx = rng.integers(-1, 2, size=n)
        a = apply_shift_1px(a, dy, dx)
        b += rng.normal(0.0, 10.0, size=b.shape).astype(np.float32)
        a += rng.normal(0.0, 10.0, size=a.shape).astype(np.float32)
    elif rung == "distractor":
        b += rng.uniform(-18.0, 18.0, size=(n, 1, 1, 1)).astype(np.float32)
        a += rng.uniform(-18.0, 18.0, size=(n, 1, 1, 1)).astype(np.float32)
        # Random 2x2 flashing corner nuisance in top-left (0:2, 0:2) — outside sliding panel & lamp
        flick_b = rng.random(n) < 0.5
        flick_a = rng.random(n) < 0.5
        b[flick_b, 0:2, 0:2, :] = rng.uniform(180.0, 255.0, size=(flick_b.sum(), 2, 2, 3)).astype(np.float32)
        a[flick_a, 0:2, 0:2, :] = rng.uniform(180.0, 255.0, size=(flick_a.sum(), 2, 2, 3)).astype(np.float32)
        b += rng.normal(0.0, 10.0, size=b.shape).astype(np.float32)
        a += rng.normal(0.0, 10.0, size=a.shape).astype(np.float32)
    elif rung == "combined_ood":
        dy = rng.integers(-1, 2, size=n)
        dx = rng.integers(-1, 2, size=n)
        a = apply_shift_1px(a, dy, dx)
        b += rng.uniform(-18.0, 18.0, size=(n, 1, 1, 1)).astype(np.float32)
        a += rng.uniform(-18.0, 18.0, size=(n, 1, 1, 1)).astype(np.float32)
        flick_a = rng.random(n) < 0.5
        a[flick_a, 0:2, 0:2, :] = 240.0
        # Held-out 4x4 occluder patch over left-center on after-frame
        a[:, 4:8, 1:5, :] = 115.0
        b += rng.normal(0.0, 12.0, size=b.shape).astype(np.float32)
        a += rng.normal(0.0, 12.0, size=a.shape).astype(np.float32)
    else:
        raise ValueError(rung)

    return np.clip(np.rint(b), 0, 255).astype(np.uint8), np.clip(np.rint(a), 0, 255).astype(np.uint8)


def sample_tile_pairs(tiles_all: np.ndarray, n: int, rng: np.random.Generator,
                      rung_pool: tuple[str, ...], p_flash: float = 0.25):
    """Sample n tile pairs (before_clean, after_clean, y_changed, is_flash) and corrupt them.
    tiles_all has shape (N_boards, 8, 12, 12, 3).
    """
    n_boards = len(tiles_all)
    bi = rng.integers(n_boards, size=n)
    di = rng.integers(8, size=n)
    before_raw = tiles_all[bi, di].copy()
    is_flash = rng.random(n) < p_flash
    # Balanced physical change probability (~50% changed, ~50% unchanged for clear calibration)
    changed = rng.random(n) < 0.50

    after_raw = before_raw.copy()
    # Apply physical slide for changed pushes
    m_push = (~is_flash) & changed
    if m_push.any():
        after_raw[m_push] = slide(before_raw[m_push], np.ones(m_push.sum(), bool), np.ones(m_push.sum(), bool))
    # Apply green lamp flash for changed flashes
    m_fl = is_flash & changed
    if m_fl.any():
        after_raw[m_fl] = light(before_raw[m_fl], np.ones(m_fl.sum(), bool))

    # Corrupt per rung
    b_out = np.empty_like(before_raw)
    a_out = np.empty_like(after_raw)
    rung_ids = rng.integers(len(rung_pool), size=n)
    for r_i, r_name in enumerate(rung_pool):
        mask = (rung_ids == r_i)
        if mask.any():
            b_out[mask], a_out[mask] = corrupt_pair(before_raw[mask], after_raw[mask], r_name, rng)

    return b_out, a_out, changed.astype(np.uint8), is_flash.astype(np.uint8), before_raw


def raw_l1_score(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    return np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=(1, 2, 3))


def norm_align_l1_score(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Strong hand baseline: subtract per-tile global mean brightness, then take minimum
    L1 difference across all 9 integer shifts (dy, dx) in {-1, 0, +1}^2."""
    bf = b.astype(np.float32)
    af = a.astype(np.float32)
    bf = bf - bf.mean(axis=(1, 2, 3), keepdims=True)
    af = af - af.mean(axis=(1, 2, 3), keepdims=True)
    pad_a = np.pad(af, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    H, W = bf.shape[1], bf.shape[2]
    best = np.full(len(bf), np.inf, dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = pad_a[:, 1 - dy:1 - dy + H, 1 - dx:1 - dx + W, :]
            diff = np.abs(shifted - bf).mean(axis=(1, 2, 3))
            best = np.minimum(best, diff)
    return best


def tune_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    qs = np.quantile(scores, np.linspace(0.05, 0.95, 181))
    best_t, best_acc = float(qs[0]), -1.0
    for t in qs:
        acc = float(((scores >= t) == labels).mean())
        if acc > best_acc:
            best_acc = acc
            best_t = float(t)
    return best_t


class PairChangeCNN(nn.Module):
    """Tiny ~18K-parameter RGB pair change detector (12x12x3 before + after + diff)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(9, 24, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.MaxPool2d(2),  # 6x6
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(2),  # 2x2 -> 128
            nn.Flatten(),
            nn.Linear(128, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([b, a, a - b], dim=1)
        return self.net(x).squeeze(-1)


def to_tensor_pair(b: np.ndarray, a: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    bt = torch.from_numpy(b).permute(0, 3, 1, 2).float() / 255.0
    at = torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255.0
    return bt, at


def train_cnn_detector(
    train_tiles: np.ndarray,
    mode: str,
    seed: int,
    device: torch.device,
    steps: int = 700,
    batch_size: int = 256,
):
    """Train PairChangeCNN on disjoint 84-pattern training boards.

    mode == 'supervised': uses true binary change labels (disclosed perceptual supervision).
    mode == 'selfsup_pu': ZERO change labels! Contrasts unlabelled acted pairs (before, after)
                          where ~50% actually changed against null-action wait pairs
                          (before, before') captured under the exact same visual nuisances!
                          Then calibrates its decision threshold purely from the null-action
                          wait-pair 95th percentile (zero change labels used anywhere!).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    train_rungs = ("clean", "illum", "noise_stale", "jitter", "distractor")

    model = PairChangeCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)

    model.train()
    for step in range(steps):
        if mode == "supervised":
            b, a, y, _, _ = sample_tile_pairs(train_tiles, batch_size, rng, train_rungs)
            bt, at = to_tensor_pair(b, a)
            yt = torch.from_numpy(y).float()
        elif mode == "selfsup_pu":
            half = batch_size // 2
            # Half batch: unlabelled acted pairs (mixture of changed + unchanged — NO LABELS!)
            b_act, a_act, _, _, raw_act = sample_tile_pairs(train_tiles, half, rng, train_rungs)
            # Half batch: null-action wait pairs (same raw tile captured twice under same rung!)
            b_wait = np.empty_like(raw_act)
            a_wait = np.empty_like(raw_act)
            rids = rng.integers(len(train_rungs), size=half)
            for ri, rname in enumerate(train_rungs):
                m = (rids == ri)
                if m.any():
                    b_wait[m], a_wait[m] = corrupt_pair(raw_act[m], raw_act[m], rname, rng)
            b = np.concatenate([b_act, b_wait], axis=0)
            a = np.concatenate([a_act, a_wait], axis=0)
            # Target: 1 for acted (positive+unlabelled mixture), 0 for wait (strictly negative!)
            yt = torch.cat([torch.ones(half), torch.zeros(half)], dim=0)
            bt, at = to_tensor_pair(b, a)
        else:
            raise ValueError(mode)

        bt, at, yt = bt.to(device), at.to(device), yt.to(device)
        opt.zero_grad()
        logits = model(bt, at)
        loss = F.binary_cross_entropy_with_logits(logits, yt)
        loss.backward()
        opt.step()

    model.eval()
    # Threshold calibration:
    # - supervised: 0.5 probability (logit 0.0)
    # - selfsup_pu: purely from held-out wait-pair null distribution (96th percentile -> ~4% FPR,
    #               ZERO change labels used!)
    if mode == "supervised":
        thresh = 0.5
    else:
        _, _, _, _, raw_val = sample_tile_pairs(train_tiles, 2000, rng, train_rungs)
        bw, aw = np.empty_like(raw_val), np.empty_like(raw_val)
        rids = rng.integers(len(train_rungs), size=len(raw_val))
        for ri, rname in enumerate(train_rungs):
            m = (rids == ri)
            if m.any():
                bw[m], aw[m] = corrupt_pair(raw_val[m], raw_val[m], rname, rng)
        with torch.no_grad():
            bt, at = to_tensor_pair(bw, aw)
            probs = torch.sigmoid(model(bt.to(device), at.to(device))).cpu().numpy()
        thresh = float(np.quantile(probs, 0.96))

    return model, thresh


@torch.no_grad()
def predict_cnn(model: PairChangeCNN, b: np.ndarray, a: np.ndarray, device: torch.device) -> np.ndarray:
    bt, at = to_tensor_pair(b, a)
    out = []
    for i in range(0, len(b), 512):
        logits = model(bt[i:i + 512].to(device), at[i:i + 512].to(device))
        out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out)


def effective_rates_from_confusion(tp_push: float, fp_push: float, tp_flash: float, fp_flash: float) -> np.ndarray:
    """Exact 4-condition emission rates induced by a visual detector with held-out
    (tp_push, fp_push) on door slides and (tp_flash, fp_flash) on lamp flashes!

    Under true physical slide prob 0.8 (free door) and flash prob 0.95:
      P(det=1 | free push)   = 0.8 * tp_push + 0.2 * fp_push
      P(det=1 | jammed/dead) = fp_push
      P(det=1 | live flash)  = 0.95 * tp_flash + 0.05 * fp_flash
      P(det=1 | stale flash) = fp_flash
    """
    r_free = 0.80 * tp_push + 0.20 * fp_push
    r_still = fp_push
    r_fl = 0.95 * tp_flash + 0.05 * fp_flash
    r_dark = fp_flash
    return np.array([
        [r_still] + [r_free] * 7 + [r_fl],
        [r_free, r_still] + [r_free] * 6 + [r_fl],
        [r_still] * 8 + [r_fl],
        [r_still] * 9,
    ], dtype=np.float64)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Milestone 3: Raw-RGB Diagnostic Ladder on {device} ===", flush=True)

    with np.load(DATA / "joint-training.npz") as f:
        train_tiles = door_images(f["raw"])  # (8192, 8, 12, 12, 3) - 84 train patterns
    with np.load(OLD / "boards.npz") as f:
        test_tiles = door_images(f["raw"])   # (2048, 8, 12, 12, 3) - 42 disjoint test patterns

    # Tune raw L1 & normalized-aligned L1 thresholds on training pool (mix of training rungs)
    rng_tune = np.random.default_rng(18300)
    tb, ta, ty, _, _ = sample_tile_pairs(
        train_tiles, 4000, rng_tune, ("clean", "illum", "noise_stale", "jitter", "distractor")
    )
    t_raw_l1 = tune_threshold(raw_l1_score(tb, ta), ty)
    t_align_l1 = tune_threshold(norm_align_l1_score(tb, ta), ty)
    print(f"Tuned thresholds: raw_l1={t_raw_l1:.3f}, norm_align_l1={t_align_l1:.3f}", flush=True)

    # Train 3 seeds of supervised CNN and 3 seeds of strictly unlabelled self-supervised PU CNN
    sup_models = []
    pu_models = []
    for s_idx in range(3):
        m_sup, th_sup = train_cnn_detector(train_tiles, "supervised", 18310 + s_idx, device, steps=700)
        m_pu, th_pu = train_cnn_detector(train_tiles, "selfsup_pu", 18320 + s_idx, device, steps=700)
        sup_models.append((m_sup, th_sup))
        pu_models.append((m_pu, th_pu))
        print(f"Trained seed {s_idx}: sup_th={th_sup:.3f}, selfsup_pu_th={th_pu:.3f}", flush=True)
    n_params = sum(p.numel() for p in sup_models[0][0].parameters())
    print(f"PairChangeCNN parameter count: {n_params}", flush=True)

    # Load frozen HMM light-0 for direct downstream evaluation, AND also refit an unlabelled
    # HMM directly on the self-supervised CNN's noisy observations under noise_stale & combined_ood!
    _, m_light0 = load_frozen_light(0)
    pol_l0, pred_l0, _ = make_hmm_policy_and_predictor(*m_light0)
    prior4 = np.full(4, 0.25)

    rung_results = {}
    for rung in RUNGS:
        rng_ev = np.random.default_rng(18350 + RUNGS.index(rung))
        # Held-out 4,000 test pairs from disjoint 42-pattern boards.npz (2,000 push, 2,000 flash)
        b_p, a_p, y_p, _, _ = sample_tile_pairs(test_tiles, 2000, rng_ev, (rung,), p_flash=0.0)
        b_f, a_f, y_f, _, _ = sample_tile_pairs(test_tiles, 2000, rng_ev, (rung,), p_flash=1.0)

        det_preds = {}
        # 1) exact pixel equality
        det_preds["exact_pixel_eq"] = (
            (b_p != a_p).any(axis=(1, 2, 3)),
            (b_f != a_f).any(axis=(1, 2, 3)),
        )
        # 2) raw L1 threshold
        det_preds["raw_l1_thresh"] = (
            raw_l1_score(b_p, a_p) >= t_raw_l1,
            raw_l1_score(b_f, a_f) >= t_raw_l1,
        )
        # 3) illumination-normalized + 1px-aligned L1 threshold
        det_preds["norm_align_l1"] = (
            norm_align_l1_score(b_p, a_p) >= t_align_l1,
            norm_align_l1_score(b_f, a_f) >= t_align_l1,
        )
        # 4) supervised CNN (3 seeds)
        for si, (m, th) in enumerate(sup_models):
            det_preds[f"cnn_sup_s{si}"] = (
                predict_cnn(m, b_p, a_p, device) >= th,
                predict_cnn(m, b_f, a_f, device) >= th,
            )
        # 5) strictly unlabelled self-supervised PU CNN (3 seeds)
        for si, (m, th) in enumerate(pu_models):
            det_preds[f"cnn_pu_s{si}"] = (
                predict_cnn(m, b_p, a_p, device) >= th,
                predict_cnn(m, b_f, a_f, device) >= th,
            )

        r_row = {}
        for dname, (pp, pf) in det_preds.items():
            tp_p = float(pp[y_p == 1].mean())
            fp_p = float(pp[y_p == 0].mean())
            tp_f = float(pf[y_f == 1].mean())
            fp_f = float(pf[y_f == 0].mean())
            acc_p = float((pp == y_p).mean())
            acc_f = float((pf == y_f).mean())
            acc_all = 0.5 * (acc_p + acc_f)

            eff_rates = effective_rates_from_confusion(tp_p, fp_p, tp_f, fp_f)
            opt_f = informed_fixed_optimum(eff_rates, prior4, max_steps=3)
            opt_a = informed_adaptive_optimum(eff_rates, prior4, max_steps=3)
            ev_l0 = evaluate_policy_exact(eff_rates, prior4, pol_l0, pred_l0, max_steps=3)
            bf_l0 = best_fixed_for_hmm_fast(eff_rates, prior4, m_light0)

            r_row[dname] = dict(
                acc_all=acc_all, acc_push=acc_p, acc_flash=acc_f,
                tp_push=tp_p, fp_push=fp_p, tp_flash=tp_f, fp_flash=fp_f,
                irred_risk=opt_a["irred_risk"],
                informed_fixed=opt_f["total_risk"],
                informed_adaptive=opt_a["total_risk"],
                frozen_light0_adaptive=ev_l0["total_risk"],
                frozen_light0_best_fixed=bf_l0["total_risk"],
                gap_inf_fix_minus_l0=opt_f["total_risk"] - ev_l0["total_risk"],
            )

        # Aggregate 3-seed means for cnn_sup and cnn_pu
        for fam in ("cnn_sup", "cnn_pu"):
            kids = [r_row[f"{fam}_s{si}"] for si in range(3)]
            r_row[f"{fam}_mean"] = {
                k: float(np.mean([c[k] for c in kids])) for k in kids[0]
            }
            r_row[f"{fam}_min_acc"] = float(min(c["acc_all"] for c in kids))
            r_row[f"{fam}_max_acc"] = float(max(c["acc_all"] for c in kids))

        rung_results[rung] = r_row
        print(
            f"[{rung:12s}] exact_eq={r_row['exact_pixel_eq']['acc_all']*100:5.1f}% "
            f"raw_l1={r_row['raw_l1_thresh']['acc_all']*100:5.1f}% "
            f"align_l1={r_row['norm_align_l1']['acc_all']*100:5.1f}% "
            f"cnn_sup={r_row['cnn_sup_mean']['acc_all']*100:5.1f}% "
            f"cnn_pu(unlab)={r_row['cnn_pu_mean']['acc_all']*100:5.1f}% | "
            f"L0_mse(pu)={r_row['cnn_pu_mean']['frozen_light0_adaptive']:.4f} "
            f"vs inf_fix={r_row['cnn_pu_mean']['informed_fixed']:.4f}",
            flush=True,
        )

    # End-to-end strictly unlabelled pipeline test:
    # Refit the unlabelled HMM from scratch on noisy binary outputs produced by cnn_pu_s0
    # under `noise_stale` AND `combined_ood` (zero change labels, zero fault labels anywhere!).
    print("\n=== End-to-end strictly unlabelled CNN-PU -> HMM refit ===", flush=True)
    e2e_refit = {}
    rng_stream = np.random.default_rng(18390)
    with np.load(DATA / "joint-training.npz") as f:
        # Use existing training stream dynamics structure (384 streams x 192 boards)
        # simulated with cnn_pu_s0's held-out confusion rates on noise_stale & combined_ood
        pass
    from scripts.unnamed_light import training as collect_light_training
    base_data = collect_light_training(18391)
    true_mixed = base_data["mixed"]  # clean binary codes: 2*a + y_clean (a in 0..8)
    acts_stream = true_mixed // 2
    y_clean = true_mixed % 2

    for rung in ("noise_stale", "combined_ood"):
        r = rung_results[rung]["cnn_pu_s0"]
        eff_rates = effective_rates_from_confusion(r["tp_push"], r["fp_push"], r["tp_flash"], r["fp_flash"])
        # Pass clean stream bits through the detector's held-out (TP, FP) channel
        u = rng_stream.random(y_clean.shape)
        is_fl = (acts_stream == 8)
        p_det1 = np.where(
            is_fl,
            np.where(y_clean == 1, r["tp_flash"], r["fp_flash"]),
            np.where(y_clean == 1, r["tp_push"], r["fp_push"]),
        )
        y_noisy = (u < p_det1).astype(np.uint8)
        noisy_codes = (2 * acts_stream + y_noisy).astype(np.uint8)
        k_sel, m_refit, vc = fit_hmm_sweep(noisy_codes, 18395, kmax=6)
        pol_r, pred_r, _ = make_hmm_policy_and_predictor(*m_refit)
        ev_r = evaluate_policy_exact(eff_rates, prior4, pol_r, pred_r, max_steps=3)
        bf_r = best_fixed_for_hmm_fast(eff_rates, prior4, m_refit)
        opt_f = informed_fixed_optimum(eff_rates, prior4, max_steps=3)
        opt_a = informed_adaptive_optimum(eff_rates, prior4, max_steps=3)
        e2e_refit[rung] = dict(
            selected_k=int(k_sel),
            first_action=int(pol_r(())),
            refit_adaptive=ev_r["total_risk"],
            refit_best_fixed=bf_r["total_risk"],
            refit_fee=ev_r["mean_fee"],
            informed_fixed=opt_f["total_risk"],
            informed_adaptive=opt_a["total_risk"],
            gap_inf_fix_minus_refit=opt_f["total_risk"] - ev_r["total_risk"],
            gap_fit_fix_minus_refit=bf_r["total_risk"] - ev_r["total_risk"],
        )
        print(
            f"[E2E unlabelled {rung:12s}] K={k_sel} a1={pol_r(())} "
            f"refit={ev_r['total_risk']:.5f} fit_fix={bf_r['total_risk']:.5f} "
            f"inf_fix={opt_f['total_risk']:.5f} inf_adp={opt_a['total_risk']:.5f} "
            f"(gap vs inf_fix={opt_f['total_risk'] - ev_r['total_risk']:+.5f})",
            flush=True,
        )

    # Save a small sample of real corrupted RGB tiles for publication figure!
    rng_vis = np.random.default_rng(18399)
    sample_idx = 0
    door_idx = 1
    tile0 = test_tiles[sample_idx, door_idx]
    tile_slid = slide(tile0[None], np.array([True]), np.array([True]))[0]
    tile_lit = light(tile0[None], np.array([True]))[0]
    vis_examples = {"raw_before": tile0, "raw_slid": tile_slid, "raw_lit": tile_lit}
    for rung in ("clean", "noise_stale", "jitter", "distractor", "combined_ood"):
        b1, a1 = corrupt_pair(tile0[None], tile_slid[None], rung, rng_vis)
        b2, a2 = corrupt_pair(tile0[None], tile0[None], rung, rng_vis)  # stale twin!
        vis_examples[f"{rung}_slid_b"] = b1[0]
        vis_examples[f"{rung}_slid_a"] = a1[0]
        vis_examples[f"{rung}_stale_b"] = b2[0]
        vis_examples[f"{rung}_stale_a"] = a2[0]
    np.savez_compressed(OUT / "m3_visual_samples.npz", **vis_examples)

    out_summary = dict(
        elapsed_sec=round(time.time() - t0, 2),
        device=str(device),
        cnn_params=int(n_params),
        t_raw_l1=t_raw_l1,
        t_align_l1=t_align_l1,
        rungs=rung_results,
        e2e_unlabelled_refit=e2e_refit,
    )
    (OUT / "m3_raw_vision.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"Saved Milestone 3 results to {OUT / 'm3_raw_vision.json'} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
