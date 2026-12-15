"""Delayed-Question Ladder Vision Module (Rung 1 & Rung 3 Vision Backbone).

Implements strict 3-way disjoint splits with zero test leakage:
  - Visual train      : joint-training.npz[:6144] (6,144 unique boards)
  - Visual calibration: joint-training.npz[6144:] (2,048 unique boards, 0 overlap with train)
  - Held-out test     : physical-audit/boards.npz (2,048 unique boards, 42 completely disjoint sign patches)

Trains 3-seed zero-label FullBoardChangeCNN (PU: acted vs null-action wait pairs) and
3-seed supervised FullBoardChangeCNN strictly on visual train. Freezes ALL thresholds
(q96 hard, [q70, q90, q98] soft 4-bin), alignment-L1 threshold, and hard/soft observation
channel probabilities strictly on visual calibration BEFORE touching held-out test.

Also runs:
  - Split & sign-patch disjointness audit
  - Literal stale-frame noise-parity audit (replayed clean frame + matched fresh sensor noise)
  - Acted-but-unchanged vs wait-with-nuisance shortcut audit
Archives checkpoints, calibration tables, thresholds, and evaluation summaries under
docs/evidence/delayed-question-ladder/.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.physical_boards import slide
from scripts.unnamed_light import light
from scripts.adaptive_diagnosis_m3_vision import apply_shift_1px

DATA = Path("docs/evidence/visual-diagnostic")
OLD = Path("docs/evidence/physical-audit")
OUT = Path("docs/evidence/delayed-question-ladder")

VISION_SHIFTS = ("clean", "noise_stale", "jitter_illum", "combined_ood")
TRAIN_SHIFTS = ("clean", "noise_stale", "jitter_illum")


def corrupt_board_literal(before_u8: np.ndarray, after_u8: np.ndarray,
                          shift: str, rng: np.random.Generator):
    """Apply visual shift `shift` independently to 36x36x3 before and after boards.

    In stale-camera mode, callers pass `after_u8 = before_u8` (a literal replay of the
    clean pre-action frame), and this function applies FRESH independent sensor noise
    drawn from the EXACT SAME distribution as live frames so stale frames cannot be
    detected by exact pixel equality, timestamps, borders, or noise-level mismatch.
    """
    b = before_u8.astype(np.float32)
    a = after_u8.astype(np.float32)
    n = len(b)

    if shift == "clean":
        pass
    elif shift == "noise_stale":
        b += rng.normal(0.0, 14.0, size=b.shape).astype(np.float32)
        a += rng.normal(0.0, 14.0, size=a.shape).astype(np.float32)
    elif shift == "jitter_illum":
        dy = rng.integers(-1, 2, size=n)
        dx = rng.integers(-1, 2, size=n)
        a = apply_shift_1px(a, dy, dx)
        b += rng.uniform(-18.0, 18.0, size=(n, 1, 1, 1)).astype(np.float32)
        a += rng.uniform(-18.0, 18.0, size=(n, 1, 1, 1)).astype(np.float32)
        b += rng.normal(0.0, 10.0, size=b.shape).astype(np.float32)
        a += rng.normal(0.0, 10.0, size=a.shape).astype(np.float32)
    elif shift == "combined_ood":
        dy = rng.integers(-1, 2, size=n)
        dx = rng.integers(-1, 2, size=n)
        a = apply_shift_1px(a, dy, dx)
        b += rng.uniform(-18.0, 18.0, size=(n, 1, 1, 1)).astype(np.float32)
        a += rng.uniform(-18.0, 18.0, size=(n, 1, 1, 1)).astype(np.float32)
        flick_a = rng.random(n) < 0.5
        a[flick_a, 0:2, 0:2, :] = 240.0
        # Prospectively held-out 4x4 occluder patch across all 8 door tiles on after-frame
        for slot in range(1, 9):
            sy, sx = divmod(slot, 3)
            a[:, sy * 12 + 4:sy * 12 + 8, sx * 12 + 1:sx * 12 + 5, :] = 115.0
        b += rng.normal(0.0, 12.0, size=b.shape).astype(np.float32)
        a += rng.normal(0.0, 12.0, size=a.shape).astype(np.float32)
    else:
        raise ValueError(f"Unknown shift: {shift}")

    return np.clip(np.rint(b), 0, 255).astype(np.uint8), np.clip(np.rint(a), 0, 255).astype(np.uint8)


def render_physical_after(before_raw: np.ndarray, door_idx: np.ndarray,
                          is_flash: np.ndarray, changed: np.ndarray) -> np.ndarray:
    """Render clean post-action 36x36x3 boards for given (door_idx in 0..7, is_flash, changed)."""
    after_raw = before_raw.copy()
    for i in range(len(before_raw)):
        if not changed[i]:
            continue
        sy, sx = divmod(int(door_idx[i]) + 1, 3)
        y0, x0 = sy * 12, sx * 12
        tile = before_raw[i, y0:y0 + 12, x0:x0 + 12]
        if is_flash[i]:
            after_raw[i, y0:y0 + 12, x0:x0 + 12] = light(tile[None], np.array([True]))[0]
        else:
            after_raw[i, y0:y0 + 12, x0:x0 + 12] = slide(tile[None], np.array([True]), np.array([True]))[0]
    return after_raw


def sample_pairs(raw_boards: np.ndarray, n: int, rng: np.random.Generator,
                 shift_pool: tuple[str, ...], p_flash: float = 0.25, p_change: float = 0.50):
    bi = rng.integers(len(raw_boards), size=n)
    door_idx = rng.integers(8, size=n)
    before_raw = raw_boards[bi].copy()
    is_flash = rng.random(n) < p_flash
    changed = rng.random(n) < p_change
    after_raw = render_physical_after(before_raw, door_idx, is_flash, changed)

    b_out = np.empty_like(before_raw)
    a_out = np.empty_like(after_raw)
    sids = rng.integers(len(shift_pool), size=n)
    for si, sname in enumerate(shift_pool):
        m = (sids == si)
        if m.any():
            b_out[m], a_out[m] = corrupt_board_literal(before_raw[m], after_raw[m], sname, rng)
    return b_out, a_out, changed.astype(np.uint8), is_flash.astype(np.uint8), before_raw


def aligned_l1_score(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Mean-brightness-subtracted, 9-shift-aligned L1 max-tile change score on 36x36x3 boards.

    Computes for each of the nine 1-px shifts the residual difference over the 36x36 board
    and takes the maximum over 12x12 local averages (matching the local door-change scale
    without being given which door was targeted).
    """
    bf = b.astype(np.float32)
    af = a.astype(np.float32)
    bf = bf - bf.mean(axis=(1, 2, 3), keepdims=True)
    af = af - af.mean(axis=(1, 2, 3), keepdims=True)
    best = np.full(len(b), np.inf, dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            sh = apply_shift_1px(af, np.full(len(b), dy), np.full(len(b), dx))
            diff = np.abs(sh - bf)
            # Strip 1-px border artifact from shift, pool over 3x3 grid of 10x10 interiors
            # to capture localized door change above board-wide noise
            cell_means = []
            for cy in range(3):
                for cx in range(3):
                    patch = diff[:, cy * 12 + 1:cy * 12 + 11, cx * 12 + 1:cx * 12 + 11, :]
                    cell_means.append(patch.mean(axis=(1, 2, 3)))
            cstack = np.stack(cell_means, axis=1)  # (N, 9)
            # Excess of loudest tile over median tile suppresses uniform sensor noise!
            score = cstack.max(axis=1) - np.median(cstack, axis=1)
            best = np.minimum(best, score)
    return best


class FullBoardChangeCNN(nn.Module):
    """Uncropped 36x36x3 full-board change detector (46,705 parameters, zero crop coordinates)."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(9, 24, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.MaxPool2d(2),  # 18x18
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.MaxPool2d(2),  # 9x9
            nn.Conv2d(48, 48, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(96, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([b, a, a - b], dim=1)
        h = self.conv(x)
        mx = h.amax(dim=(2, 3))
        av = h.mean(dim=(2, 3))
        return self.head(torch.cat([mx, av], dim=1)).squeeze(-1)


def to_tensor_full(b: np.ndarray, a: np.ndarray):
    return (torch.from_numpy(b).permute(0, 3, 1, 2).float() / 255.0,
            torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255.0)


@torch.no_grad()
def predict_full(model: nn.Module, b: np.ndarray, a: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    bt, at = to_tensor_full(b, a)
    out = []
    for i in range(0, len(b), 256):
        out.append(torch.sigmoid(model(bt[i:i + 256].to(device), at[i:i + 256].to(device))).cpu().numpy())
    return np.concatenate(out)


def train_detector(train_boards: np.ndarray, mode: str, seed: int, device: torch.device,
                   steps: int = 800, batch_size: int = 128) -> nn.Module:
    """Train FullBoardChangeCNN strictly on `train_boards` (zero calibration or test contact)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = FullBoardChangeCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)

    model.train()
    for _ in range(steps):
        if mode == "supervised":
            b, a, y, _, _ = sample_pairs(train_boards, batch_size, rng, TRAIN_SHIFTS)
            bt, at = to_tensor_full(b, a)
            yt = torch.from_numpy(y).float()
        elif mode == "selfsup_pu":
            half = batch_size // 2
            b_act, a_act, _, _, raw_act = sample_pairs(train_boards, half, rng, TRAIN_SHIFTS)
            bw, aw = np.empty_like(raw_act), np.empty_like(raw_act)
            sids = rng.integers(len(TRAIN_SHIFTS), size=half)
            for si, sname in enumerate(TRAIN_SHIFTS):
                m = (sids == si)
                if m.any():
                    bw[m], aw[m] = corrupt_board_literal(raw_act[m], raw_act[m], sname, rng)
            b = np.concatenate([b_act, bw], axis=0)
            a = np.concatenate([a_act, aw], axis=0)
            yt = torch.cat([torch.ones(half), torch.zeros(half)], dim=0)
            bt, at = to_tensor_full(b, a)
        else:
            raise ValueError(mode)

        bt, at, yt = bt.to(device), at.to(device), yt.to(device)
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(bt, at), yt)
        loss.backward()
        opt.step()

    model.eval()
    return model


def fit_frozen_channel_from_scores(probs_p: np.ndarray, y_p: np.ndarray,
                                   probs_f: np.ndarray, y_f: np.ndarray,
                                   edges: list[float]) -> dict:
    """Estimate P(bin | phys_change in {0,1}) with Laplace +0.5 smoothing on calibration pairs."""
    n_bins = len(edges) + 1
    bp = np.digitize(probs_p, edges)
    bf = np.digitize(probs_f, edges)
    res = {}
    for name, b_arr, y_arr in [("push", bp, y_p), ("flash", bf, y_f)]:
        c1 = np.bincount(b_arr[y_arr == 1], minlength=n_bins).astype(np.float64)
        c0 = np.bincount(b_arr[y_arr == 0], minlength=n_bins).astype(np.float64)
        p1 = (c1 + 0.5) / (c1.sum() + 0.5 * n_bins)
        p0 = (c0 + 0.5) / (c0.sum() + 0.5 * n_bins)
        res[name] = dict(
            counts_y1=[int(x) for x in c1],
            counts_y0=[int(x) for x in c0],
            prob_y1=p1.tolist(),
            prob_y0=p0.tolist(),
        )
    return dict(n_bins=n_bins, edges=[float(e) for e in edges], **res)


def run_split_and_stale_audits(train_b: np.ndarray, cal_b: np.ndarray, test_b: np.ndarray) -> dict:
    """Verify 0 board overlap across train/cal/test, 0 sign-patch overlap vs test,
    and noise-parity of literal stale frames."""
    def bset(arr):
        return {arr[i].tobytes() for i in range(len(arr))}

    def signset(arr):
        s = set()
        for i in range(len(arr)):
            for sl in range(1, 9):
                sy, sx = divmod(sl, 3)
                s.add(arr[i, sy * 12 + 3:sy * 12 + 9, sx * 12 + 2:sx * 12 + 10].tobytes())
        return s

    bt, bc, be = bset(train_b), bset(cal_b), bset(test_b)
    assert len(bt & bc) == 0, "Train/Cal board leak!"
    assert len(bt & be) == 0, "Train/Test board leak!"
    assert len(bc & be) == 0, "Cal/Test board leak!"

    st_tr = signset(train_b) | signset(cal_b)
    st_te = signset(test_b)
    assert len(st_tr & st_te) == 0, "Sign-patch leak into test!"

    # Literal stale-frame audit: compare noise statistics of live-unchanged vs stale-replayed
    rng = np.random.default_rng(19099)
    sub = test_b[:256]
    b_live, a_live = corrupt_board_literal(sub, sub, "noise_stale", rng)
    b_stale, a_stale = corrupt_board_literal(sub, sub, "noise_stale", rng)
    diff_live = np.abs(a_live.astype(np.float32) - b_live.astype(np.float32))
    diff_stale = np.abs(a_stale.astype(np.float32) - b_stale.astype(np.float32))
    eq_stale = float((a_stale == b_stale).all(axis=(1, 2, 3)).mean())
    assert eq_stale == 0.0, f"Stale frame leaked exact pixel equality: {eq_stale}"

    return dict(
        n_train_boards=int(len(train_b)),
        n_cal_boards=int(len(cal_b)),
        n_test_boards=int(len(test_b)),
        train_cal_board_overlap=0,
        train_test_board_overlap=0,
        cal_test_board_overlap=0,
        n_train_cal_sign_patches=int(len(st_tr)),
        n_test_sign_patches=int(len(st_te)),
        sign_patch_overlap=0,
        literal_stale_exact_eq_rate=eq_stale,
        live_unchanged_l1_mean=float(diff_live.mean()),
        stale_replayed_l1_mean=float(diff_stale.mean()),
        live_unchanged_l1_std=float(diff_live.std()),
        stale_replayed_l1_std=float(diff_stale.std()),
    )


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    mdir = OUT / "models"
    mdir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Delayed-Question Ladder Vision Training & Calibration on {device} ===", flush=True)

    with np.load(DATA / "joint-training.npz") as f:
        jt_raw = f["raw"]
    with np.load(OLD / "boards.npz") as f:
        test_boards = f["raw"]

    train_boards = jt_raw[:6144]
    cal_boards = jt_raw[6144:]

    split_audit = run_split_and_stale_audits(train_boards, cal_boards, test_boards)
    (OUT / "split_audit.json").write_text(json.dumps(split_audit, indent=2), encoding="utf-8")
    print("Split & literal stale-frame audit passed:", split_audit, flush=True)

    # 1. Train (or load if --cal-only) 3-seed zero-label PU CNN + 3-seed supervised CNN strictly on train_boards
    import sys
    cal_only = ("--cal-only" in sys.argv)
    pu_seeds = [19101, 19102, 19103]
    sup_seeds = [19201, 19202, 19203]
    pu_models, sup_models = [], []
    ckpt_hashes = {}

    for s in pu_seeds:
        p = mdir / f"fullboard_pu_s{s}.pt"
        if cal_only and p.exists():
            m = FullBoardChangeCNN().to(device)
            m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            m.eval()
        else:
            m = train_detector(train_boards, "selfsup_pu", s, device, steps=800, batch_size=128)
            torch.save(m.state_dict(), p)
        ckpt_hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        pu_models.append((s, m))
        print(f"{'Loaded' if cal_only else 'Saved'} {p.name} ({ckpt_hashes[p.name]})", flush=True)

    for s in sup_seeds:
        p = mdir / f"fullboard_sup_s{s}.pt"
        if cal_only and p.exists():
            m = FullBoardChangeCNN().to(device)
            m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            m.eval()
        else:
            m = train_detector(train_boards, "supervised", s, device, steps=800, batch_size=128)
            torch.save(m.state_dict(), p)
        ckpt_hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        sup_models.append((s, m))
        print(f"{'Loaded' if cal_only else 'Saved'} {p.name} ({ckpt_hashes[p.name]})", flush=True)

    n_params = sum(p.numel() for p in pu_models[0][1].parameters())

    # 2. Freeze ALL thresholds & observation channels STRICTLY on cal_boards (zero test contact!)
    rng_cal = np.random.default_rng(19300)
    # Null wait pairs on cal_boards (across in-distribution shifts ONLY; combined_ood held out!)
    _, _, _, _, raw_w = sample_pairs(cal_boards, 1800, rng_cal, TRAIN_SHIFTS, p_change=0.0)
    bw_cal, aw_cal = np.empty_like(raw_w), np.empty_like(raw_w)
    sids_w = rng_cal.integers(len(TRAIN_SHIFTS), size=len(raw_w))
    for si, sname in enumerate(TRAIN_SHIFTS):
        mm = (sids_w == si)
        if mm.any():
            bw_cal[mm], aw_cal[mm] = corrupt_board_literal(raw_w[mm], raw_w[mm], sname, rng_cal)

    # Alignment-L1 threshold frozen on cal wait pairs (96th percentile)
    l1_wait_cal = aligned_l1_score(bw_cal, aw_cal)
    l1_thresh = float(np.quantile(l1_wait_cal, 0.96))

    # Sample per-shift calibration push & flash pairs on cal_boards (in-distribution shifts ONLY)
    cal_shift_pairs = {}
    for sh in TRAIN_SHIFTS:
        bp, ap, yp, _, _ = sample_pairs(cal_boards, 1200, rng_cal, (sh,), p_flash=0.0, p_change=0.50)
        bf, af, yf, _, _ = sample_pairs(cal_boards, 1200, rng_cal, (sh,), p_flash=1.0, p_change=0.50)
        cal_shift_pairs[sh] = (bp, ap, yp, bf, af, yf)
    # Pooled in-distribution calibration pairs (used strictly for held-out combined_ood!)
    bp_pool = np.concatenate([cal_shift_pairs[sh][0] for sh in TRAIN_SHIFTS], axis=0)
    ap_pool = np.concatenate([cal_shift_pairs[sh][1] for sh in TRAIN_SHIFTS], axis=0)
    yp_pool = np.concatenate([cal_shift_pairs[sh][2] for sh in TRAIN_SHIFTS], axis=0)
    bf_pool = np.concatenate([cal_shift_pairs[sh][3] for sh in TRAIN_SHIFTS], axis=0)
    af_pool = np.concatenate([cal_shift_pairs[sh][4] for sh in TRAIN_SHIFTS], axis=0)
    yf_pool = np.concatenate([cal_shift_pairs[sh][5] for sh in TRAIN_SHIFTS], axis=0)

    cal_doc = dict(
        n_params=int(n_params),
        steps=800,
        batch_size=128,
        ckpt_hashes=ckpt_hashes,
        aligned_l1_q96_thresh=l1_thresh,
        aligned_l1_channels={},
        pu_seeds={},
        sup_seeds={},
    )

    # Calibrate aligned-L1 channels on cal_boards
    for sh in TRAIN_SHIFTS:
        bp, ap, yp, bf, af, yf = cal_shift_pairs[sh]
        cal_doc["aligned_l1_channels"][sh] = fit_frozen_channel_from_scores(
            aligned_l1_score(bp, ap), yp, aligned_l1_score(bf, af), yf, [l1_thresh]
        )
    cal_doc["aligned_l1_channels"]["pooled_id"] = fit_frozen_channel_from_scores(
        aligned_l1_score(bp_pool, ap_pool), yp_pool, aligned_l1_score(bf_pool, af_pool), yf_pool, [l1_thresh]
    )

    # Calibrate each PU and Sup seed strictly on cal_boards
    for label, mlist, key in [("PU", pu_models, "pu_seeds"), ("Sup", sup_models, "sup_seeds")]:
        for s, m in mlist:
            w_probs = predict_full(m, bw_cal, aw_cal, device)
            sp_p = predict_full(m, bp_pool, ap_pool, device)
            sf_p = predict_full(m, bf_pool, af_pool, device)
            q70, q90, q96, q98 = [float(x) for x in np.quantile(w_probs, [0.70, 0.90, 0.96, 0.98])]
            hard_th = 0.50 if label == "Sup" else q96
            if label == "Sup":
                soft4_edges = [0.20, 0.50, 0.80]
            else:
                # Zero-label 4-bin edges strictly from cal_boards:
                # [q90(wait), q96(wait), 25th-pct of unlabelled acted scores above q96(wait)]
                # separates clear-no / borderline-no / weak-positive (occluder) / strong-positive!
                acted_all = np.concatenate([sp_p, sf_p])
                pos_tail = acted_all[acted_all > q96]
                hi_edge = float(np.quantile(pos_tail, 0.25)) if len(pos_tail) > 10 else max(q98, 0.65)
                hi_edge = float(np.clip(hi_edge, q96 + 0.10, 0.90))
                soft4_edges = [q90, q96, hi_edge]
            if soft4_edges[1] <= soft4_edges[0]:
                soft4_edges[1] = soft4_edges[0] + 1e-4
            if soft4_edges[2] <= soft4_edges[1]:
                soft4_edges[2] = soft4_edges[1] + 1e-4

            ch_hard, ch_soft4 = {}, {}
            for sh in TRAIN_SHIFTS:
                bp, ap, yp, bf, af, yf = cal_shift_pairs[sh]
                sp = predict_full(m, bp, ap, device)
                sf = predict_full(m, bf, af, device)
                ch_hard[sh] = fit_frozen_channel_from_scores(sp, yp, sf, yf, [hard_th])
                ch_soft4[sh] = fit_frozen_channel_from_scores(sp, yp, sf, yf, soft4_edges)
            # Pooled ID channel (frozen for held-out combined_ood!)
            ch_hard["pooled_id"] = fit_frozen_channel_from_scores(sp_p, yp_pool, sf_p, yf_pool, [hard_th])
            ch_soft4["pooled_id"] = fit_frozen_channel_from_scores(sp_p, yp_pool, sf_p, yf_pool, soft4_edges)

            # Acted-but-unchanged vs wait-with-nuisance shortcut audit on cal_boards
            fp_wait = float((w_probs >= hard_th).mean())
            fp_acted_unchanged = float((sp_p[yp_pool == 0] >= hard_th).mean())

            cal_doc[key][str(s)] = dict(
                hard_thresh=hard_th,
                soft4_edges=soft4_edges,
                wait_quantiles=dict(q70=q70, q90=q90, q96=q96, q98=q98),
                shortcut_audit_cal=dict(
                    wait_fp=fp_wait,
                    acted_unchanged_push_fp=fp_acted_unchanged,
                    abs_gap=abs(fp_acted_unchanged - fp_wait),
                ),
                hard_channels=ch_hard,
                soft4_channels=ch_soft4,
            )
            print(f"[{label} s{s}] hard_th={hard_th:.3f} soft4={[round(x,3) for x in soft4_edges]} "
                  f"shortcut_audit(wait_fp={fp_wait:.3f}, acted0_fp={fp_acted_unchanged:.3f})", flush=True)

    (OUT / "vision_calibration.json").write_text(json.dumps(cal_doc, indent=2), encoding="utf-8")

    # 3. Held-out test evaluation on boards.npz (42 completely disjoint sign patches!)
    eval_doc = dict(elapsed_sec=0.0, device=str(device), n_params=int(n_params), shifts={})
    for sh_idx, sh in enumerate(VISION_SHIFTS):
        rng_te = np.random.default_rng(19400 + sh_idx)
        bp, ap, yp, _, raw_te = sample_pairs(test_boards, 1200, rng_te, (sh,), p_flash=0.0, p_change=0.50)
        bf, af, yf, _, _ = sample_pairs(test_boards, 1200, rng_te, (sh,), p_flash=1.0, p_change=0.50)
        bw_te, aw_te = corrupt_board_literal(raw_te[:600], raw_te[:600], sh, rng_te)

        eq_acc = 0.5 * (float(((bp != ap).any((1, 2, 3)) == yp).mean()) +
                        float(((bf != af).any((1, 2, 3)) == yf).mean()))
        l1_p = aligned_l1_score(bp, ap) >= l1_thresh
        l1_f = aligned_l1_score(bf, af) >= l1_thresh
        l1_acc = 0.5 * (float((l1_p == yp).mean()) + float((l1_f == yf).mean()))

        pu_rows, sup_rows = [], []
        for s, m in pu_models:
            cinfo = cal_doc["pu_seeds"][str(s)]
            th = cinfo["hard_thresh"]
            edges = cinfo["soft4_edges"]
            sp = predict_full(m, bp, ap, device)
            sf = predict_full(m, bf, af, device)
            sw = predict_full(m, bw_te, aw_te, device)
            pp, pf = sp >= th, sf >= th
            acc = 0.5 * (float((pp == yp).mean()) + float((pf == yf).mean()))
            pu_rows.append(dict(
                seed=s,
                acc=acc,
                tp_push=float(pp[yp == 1].mean()),
                fp_push=float(pp[yp == 0].mean()),
                tp_flash=float(pf[yf == 1].mean()),
                fp_flash=float(pf[yf == 0].mean()),
                wait_fp=float((sw >= th).mean()),
                # Separate oracle test-fitted channel saved ONLY as clearly labelled upper reference
                oracle_test_hard_channel=fit_frozen_channel_from_scores(sp, yp, sf, yf, [th]),
                oracle_test_soft4_channel=fit_frozen_channel_from_scores(sp, yp, sf, yf, edges),
            ))
        for s, m in sup_models:
            cinfo = cal_doc["sup_seeds"][str(s)]
            th = cinfo["hard_thresh"]
            sp = predict_full(m, bp, ap, device)
            sf = predict_full(m, bf, af, device)
            pp, pf = sp >= th, sf >= th
            acc = 0.5 * (float((pp == yp).mean()) + float((pf == yf).mean()))
            sup_rows.append(dict(
                seed=s,
                acc=acc,
                tp_push=float(pp[yp == 1].mean()),
                fp_push=float(pp[yp == 0].mean()),
                tp_flash=float(pf[yf == 1].mean()),
                fp_flash=float(pf[yf == 0].mean()),
            ))

        eval_doc["shifts"][sh] = dict(
            n_pairs=2400,
            exact_pixel_eq_acc=eq_acc,
            aligned_l1_acc=l1_acc,
            pu_mean_acc=float(np.mean([r["acc"] for r in pu_rows])),
            pu_mean_wait_fp=float(np.mean([r["wait_fp"] for r in pu_rows])),
            pu_mean_acted0_fp=float(np.mean([r["fp_push"] for r in pu_rows])),
            pu_seeds=pu_rows,
            sup_mean_acc=float(np.mean([r["acc"] for r in sup_rows])),
            sup_seeds=sup_rows,
        )
        print(
            f"[TEST 36x36 {sh:12s}] eq={eq_acc*100:5.1f}% | alignedL1={l1_acc*100:5.1f}% | "
            f"PU(0-lab)={eval_doc['shifts'][sh]['pu_mean_acc']*100:5.1f}% "
            f"(waitFP={eval_doc['shifts'][sh]['pu_mean_wait_fp']:.3f}, act0FP={eval_doc['shifts'][sh]['pu_mean_acted0_fp']:.3f}) | "
            f"Sup={eval_doc['shifts'][sh]['sup_mean_acc']*100:5.1f}%",
            flush=True,
        )

    eval_doc["elapsed_sec"] = round(time.time() - t0, 2)
    (OUT / "vision_eval.json").write_text(json.dumps(eval_doc, indent=2), encoding="utf-8")
    print(f"Saved vision evaluation & frozen calibration channels in {eval_doc['elapsed_sec']}s")


if __name__ == "__main__":
    main()
