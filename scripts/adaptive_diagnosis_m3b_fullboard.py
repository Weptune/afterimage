"""Milestone 3B: Uncropped full-board (36x36) zero-label vision & 4-bin soft emissions.

Removes the supplied 12x12 door-tile crop from Milestone 3:
  1. Feeds the ENTIRE uncropped 36x36x3 simulator board (before, after, after-before)
     to a small 46,705-parameter FullBoardChangeCNN trained for 800 steps with ZERO tile
     coordinates and ZERO change labels (contrasting unlabelled acted 36x36 pairs against
     null-action wait 36x36 pairs under identical nuisances on the 84 training sign patterns;
     evaluated on 2,400 pairs/rung from the 42 disjoint test sign patterns across all 6 rungs).
  2. Separately evaluates an informed planner on detector seed 0 comparing hard (q90) vs
     4-bin ([q70, q90, max(q98, 0.50)]) observation channels estimated from labelled
     evaluation pairs under true physical rates (exact 4^3 = 64-branch enumeration).
"""
from __future__ import annotations

from itertools import combinations_with_replacement
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.physical_boards import slide
from scripts.unnamed_light import light
from scripts.adaptive_diagnosis_m3_vision import apply_shift_1px, RUNGS

DATA = Path("docs/evidence/visual-diagnostic")
OLD = Path("docs/evidence/physical-audit")
OUT = Path("docs/evidence/adaptive-diagnosis")


def corrupt_full_board(before_u8: np.ndarray, after_u8: np.ndarray, rung: str, rng: np.random.Generator):
    """Apply visual nuisance `rung` independently to full 36x36x3 before & after boards."""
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
        # Random 2x2 flicker in the top-left corner of EVERY 12x12 tile cell across the board!
        flick_b = rng.random(n) < 0.5
        flick_a = rng.random(n) < 0.5
        for cy in (0, 12, 24):
            for cx in (0, 12, 24):
                b[flick_b, cy:cy + 2, cx:cx + 2, :] = 235.0
                a[flick_a, cy:cy + 2, cx:cx + 2, :] = 235.0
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
        # Held-out 4x4 occluder patch applied to the center-left of every door cell on after-frame!
        for slot in range(1, 9):
            sy, sx = divmod(slot, 3)
            a[:, sy * 12 + 4:sy * 12 + 8, sx * 12 + 1:sx * 12 + 5, :] = 115.0
        b += rng.normal(0.0, 12.0, size=b.shape).astype(np.float32)
        a += rng.normal(0.0, 12.0, size=a.shape).astype(np.float32)
    else:
        raise ValueError(rung)

    return np.clip(np.rint(b), 0, 255).astype(np.uint8), np.clip(np.rint(a), 0, 255).astype(np.uint8)


def sample_full_board_pairs(raw_boards: np.ndarray, n: int, rng: np.random.Generator,
                            rung_pool: tuple[str, ...], p_flash: float = 0.25):
    """Sample n full 36x36x3 board pairs where ONE random door (slot 1..8) either slides,
    flashes its lamp, or stays physically unchanged, then apply visual nuisances to the ENTIRE board."""
    bi = rng.integers(len(raw_boards), size=n)
    door_idx = rng.integers(8, size=n)  # 0..7 -> grid slot 1..8
    before_raw = raw_boards[bi].copy()
    after_raw = before_raw.copy()

    is_flash = rng.random(n) < p_flash
    changed = rng.random(n) < 0.50

    for i in range(n):
        if not changed[i]:
            continue
        sy, sx = divmod(int(door_idx[i]) + 1, 3)
        y0, x0 = sy * 12, sx * 12
        tile = before_raw[i, y0:y0 + 12, x0:x0 + 12]
        if is_flash[i]:
            after_raw[i, y0:y0 + 12, x0:x0 + 12] = light(tile[None], np.array([True]))[0]
        else:
            after_raw[i, y0:y0 + 12, x0:x0 + 12] = slide(tile[None], np.array([True]), np.array([True]))[0]

    b_out = np.empty_like(before_raw)
    a_out = np.empty_like(after_raw)
    rids = rng.integers(len(rung_pool), size=n)
    for ri, rname in enumerate(rung_pool):
        m = (rids == ri)
        if m.any():
            b_out[m], a_out[m] = corrupt_full_board(before_raw[m], after_raw[m], rname, rng)

    return b_out, a_out, changed.astype(np.uint8), is_flash.astype(np.uint8), before_raw


class FullBoardChangeCNN(nn.Module):
    """Uncropped 36x36x3 full-board change detector (zero tile coordinates supplied!).
    Uses global max-pooling over spatial locations so a single moved door or flashed lamp
    anywhere on the 36x36 board triggers a strong response while ignoring board-wide noise.
    """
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
        # Concatenate spatial max-pool (finds local door change anywhere!) + spatial avg-pool (global context)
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


def train_fullboard_cnn(train_boards: np.ndarray, mode: str, seed: int, device: torch.device,
                        steps: int = 800, batch_size: int = 128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    train_rungs = ("clean", "illum", "noise_stale", "jitter", "distractor")

    model = FullBoardChangeCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)

    model.train()
    for _ in range(steps):
        if mode == "supervised":
            b, a, y, _, _ = sample_full_board_pairs(train_boards, batch_size, rng, train_rungs)
            bt, at = to_tensor_full(b, a)
            yt = torch.from_numpy(y).float()
        elif mode == "selfsup_pu":
            half = batch_size // 2
            b_act, a_act, _, _, raw_act = sample_full_board_pairs(train_boards, half, rng, train_rungs)
            bw, aw = np.empty_like(raw_act), np.empty_like(raw_act)
            rids = rng.integers(len(train_rungs), size=half)
            for ri, rname in enumerate(train_rungs):
                m = (rids == ri)
                if m.any():
                    bw[m], aw[m] = corrupt_full_board(raw_act[m], raw_act[m], rname, rng)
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
    # Calibrate wait-pair null quantiles purely on training boards (ZERO change labels!)
    _, _, _, _, raw_val = sample_full_board_pairs(train_boards, 1200, rng, train_rungs)
    bw, aw = np.empty_like(raw_val), np.empty_like(raw_val)
    rids = rng.integers(len(train_rungs), size=len(raw_val))
    for ri, rname in enumerate(train_rungs):
        m = (rids == ri)
        if m.any():
            bw[m], aw[m] = corrupt_full_board(raw_val[m], raw_val[m], rname, rng)
    wait_probs = predict_full(model, bw, aw, device)
    thresh = 0.5 if mode == "supervised" else float(np.quantile(wait_probs, 0.96))
    # 4-bin edges strictly from wait-pair null quantiles + midpoint (zero test/change labels!)
    q70, q90, q98 = np.quantile(wait_probs, [0.70, 0.90, 0.98])
    bin_edges = [float(q70), float(q90), float(max(q98, 0.50))]
    return model, thresh, bin_edges


@torch.no_grad()
def predict_full(model: nn.Module, b: np.ndarray, a: np.ndarray, device: torch.device) -> np.ndarray:
    bt, at = to_tensor_full(b, a)
    out = []
    for i in range(0, len(b), 256):
        out.append(torch.sigmoid(model(bt[i:i + 256].to(device), at[i:i + 256].to(device))).cpu().numpy())
    return np.concatenate(out)


def eval_4bin_soft_channel(probs_p: np.ndarray, y_p: np.ndarray,
                           probs_f: np.ndarray, y_f: np.ndarray,
                           bin_edges: list[float]):
    """Compare hard-binary vs 4-bin soft confidence emission channel on exact 3-step diagnostics.

    Target scored: predicting true physical change on a uniformly chosen 4th command
    (exact 4-condition physical rates STANDARD_RATES[:4]!). This puts hard-binary and
    4-bin soft channels on the EXACT SAME physical target MSE scale so they are 100% comparable!
    """
    from scripts.adaptive_diagnosis_ref import STANDARD_RATES
    phys_rates = STANDARD_RATES[:4]  # (4, 9) true physical change rates!
    prior4 = np.full(4, 0.25)

    def build_channel(n_bins: int, edges: list[float]):
        bp = np.digitize(probs_p, edges)  # in 0..n_bins-1
        bf = np.digitize(probs_f, edges)
        # Empirical P(bin=k | phys_change=0/1) for push and flash
        dist_p1 = np.bincount(bp[y_p == 1], minlength=n_bins).astype(np.float64)
        dist_p1 = (dist_p1 + 0.5) / (dist_p1.sum() + 0.5 * n_bins)
        dist_p0 = np.bincount(bp[y_p == 0], minlength=n_bins).astype(np.float64)
        dist_p0 = (dist_p0 + 0.5) / (dist_p0.sum() + 0.5 * n_bins)

        dist_f1 = np.bincount(bf[y_f == 1], minlength=n_bins).astype(np.float64)
        dist_f1 = (dist_f1 + 0.5) / (dist_f1.sum() + 0.5 * n_bins)
        dist_f0 = np.bincount(bf[y_f == 0], minlength=n_bins).astype(np.float64)
        dist_f0 = (dist_f0 + 0.5) / (dist_f0.sum() + 0.5 * n_bins)

        # Channel tensor C[mode, action, bin] = P(bin | mode, action)
        C = np.empty((4, 9, n_bins), dtype=np.float64)
        for m in range(4):
            for a in range(9):
                r = phys_rates[m, a]
                d1, d0 = (dist_f1, dist_f0) if a == 8 else (dist_p1, dist_p0)
                C[m, a, :] = r * d1 + (1.0 - r) * d0
        return C

    def solve_channel_optima(C: np.ndarray):
        n_bins = C.shape[2]
        canon = (0, 1, 2, 8)
        memo = {}

        def term_risk(mass: np.ndarray) -> float:
            s = float(mass.sum())
            if s <= 0.0:
                return 0.0
            q = (mass @ phys_rates) / s
            return s * float(np.mean(q * (1.0 - q)))

        # Exact informed adaptive Bellman DP over n_bins^3 branches
        def solve_dp(mass: np.ndarray, left: int) -> float:
            s = float(mass.sum())
            if s <= 0.0:
                return 0.0
            if left == 0:
                return term_risk(mass)
            key = (tuple(np.round(mass, 12)), left)
            if key in memo:
                return memo[key]
            best = np.inf
            for a in canon:
                v = sum(solve_dp(mass * C[:, a, b], left - 1) for b in range(n_bins))
                if v < best:
                    best = v
            memo[key] = best
            return best

        opt_adp = solve_dp(prior4, 3)

        # Exact informed fixed optimum over multisets of canon actions
        best_fix = np.inf
        best_seq = None
        for seq in combinations_with_replacement(canon, 3):
            def eval_seq(mass, idx):
                if idx == 3:
                    return term_risk(mass)
                a = seq[idx]
                return sum(eval_seq(mass * C[:, a, b], idx + 1) for b in range(n_bins))
            v = eval_seq(prior4, 0)
            if v < best_fix:
                best_fix = v
                best_seq = list(seq)

        return dict(
            informed_fixed_phys_mse=float(best_fix),
            informed_fixed_seq=best_seq,
            informed_adaptive_phys_mse=float(opt_adp),
            adaptive_gain_over_fixed=float(best_fix - opt_adp),
        )

    c_hard = build_channel(2, [bin_edges[1]])  # single threshold at 90th/96th percentile
    c_soft4 = build_channel(4, bin_edges)
    return dict(
        hard_binary=solve_channel_optima(c_hard),
        soft_4bin=solve_channel_optima(c_soft4),
    )


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Milestone 3B: Uncropped Full-Board 36x36 Zero-Label Vision on {device} ===", flush=True)

    with np.load(DATA / "joint-training.npz") as f:
        train_boards = f["raw"]  # (8192, 36, 36, 3) - 84 training sign patterns
    with np.load(OLD / "boards.npz") as f:
        test_boards = f["raw"]   # (2048, 36, 36, 3) - 42 disjoint test sign patterns

    sup_models, pu_models = [], []
    for s_idx in range(3):
        m_sup, th_sup, be_sup = train_fullboard_cnn(train_boards, "supervised", 18810 + s_idx, device, steps=800)
        m_pu, th_pu, be_pu = train_fullboard_cnn(train_boards, "selfsup_pu", 18820 + s_idx, device, steps=800)
        sup_models.append((m_sup, th_sup, be_sup))
        pu_models.append((m_pu, th_pu, be_pu))
        print(f"Trained full-board seed {s_idx}: pu_th={th_pu:.3f}, pu_bins={[round(x,3) for x in be_pu]}", flush=True)
    n_params = sum(p.numel() for p in pu_models[0][0].parameters())
    print(f"FullBoardChangeCNN parameters: {n_params}", flush=True)

    rung_res = {}
    soft_ood = {}
    for rung in RUNGS:
        rng_ev = np.random.default_rng(18850 + RUNGS.index(rung))
        b_p, a_p, y_p, _, _ = sample_full_board_pairs(test_boards, 1200, rng_ev, (rung,), p_flash=0.0)
        b_f, a_f, y_f, _, _ = sample_full_board_pairs(test_boards, 1200, rng_ev, (rung,), p_flash=1.0)

        # Full-board exact equality & raw L1 baselines
        eq_acc = 0.5 * (float(((b_p != a_p).any((1, 2, 3)) == y_p).mean()) +
                        float(((b_f != a_f).any((1, 2, 3)) == y_f).mean()))
        sup_accs, pu_accs = [], []
        pu_tp_p, pu_fp_p, pu_tp_f, pu_fp_f = [], [], [], []
        for si, (m, th, _) in enumerate(sup_models):
            pp = predict_full(m, b_p, a_p, device) >= th
            pf = predict_full(m, b_f, a_f, device) >= th
            sup_accs.append(0.5 * (float((pp == y_p).mean()) + float((pf == y_f).mean())))
        for si, (m, th, be) in enumerate(pu_models):
            pr_p = predict_full(m, b_p, a_p, device)
            pr_f = predict_full(m, b_f, a_f, device)
            pp = pr_p >= th
            pf = pr_f >= th
            pu_accs.append(0.5 * (float((pp == y_p).mean()) + float((pf == y_f).mean())))
            pu_tp_p.append(float(pp[y_p == 1].mean()))
            pu_fp_p.append(float(pp[y_p == 0].mean()))
            pu_tp_f.append(float(pf[y_f == 1].mean()))
            pu_fp_f.append(float(pf[y_f == 0].mean()))
            if rung in ("noise_stale", "combined_ood") and si == 0:
                soft_ood[rung] = eval_4bin_soft_channel(pr_p, y_p, pr_f, y_f, be)

        rung_res[rung] = dict(
            exact_pixel_eq_acc=eq_acc,
            fullboard_cnn_sup_mean=float(np.mean(sup_accs)),
            fullboard_cnn_sup_seeds=sup_accs,
            fullboard_cnn_pu_mean=float(np.mean(pu_accs)),
            fullboard_cnn_pu_seeds=pu_accs,
            pu_tp_push=float(np.mean(pu_tp_p)),
            pu_fp_push=float(np.mean(pu_fp_p)),
            pu_tp_flash=float(np.mean(pu_tp_f)),
            pu_fp_flash=float(np.mean(pu_fp_f)),
        )
        print(
            f"[36x36 {rung:12s}] exact_eq={eq_acc*100:5.1f}% | "
            f"full_sup={np.mean(sup_accs)*100:5.1f}% | full_pu(0-lab)={np.mean(pu_accs)*100:5.1f}% "
            f"(TPp={np.mean(pu_tp_p):.2f} FPp={np.mean(pu_fp_p):.2f} TPf={np.mean(pu_tp_f):.2f} FPf={np.mean(pu_fp_f):.2f})",
            flush=True,
        )

    print("\n=== Soft 4-bin vs Hard-binary physical MSE on uncropped 36x36 CNN-PU ===", flush=True)
    for rk, blk in soft_ood.items():
        hb, s4 = blk["hard_binary"], blk["soft_4bin"]
        print(f"  {rk:12s} | hard_bin: fix={hb['informed_fixed_phys_mse']:.5f} adp={hb['informed_adaptive_phys_mse']:.5f} (gain={hb['adaptive_gain_over_fixed']:+.5f})")
        print(f"  {rk:12s} | soft_4bn: fix={s4['informed_fixed_phys_mse']:.5f} adp={s4['informed_adaptive_phys_mse']:.5f} (gain={s4['adaptive_gain_over_fixed']:+.5f})")

    out_doc = dict(
        elapsed_sec=round(time.time() - t0, 2),
        device=str(device),
        cnn_params=int(n_params),
        rungs=rung_res,
        soft_4bin_comparison=soft_ood,
    )
    (OUT / "m3b_fullboard.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print(f"Saved Milestone 3B results to {OUT / 'm3b_fullboard.json'} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
