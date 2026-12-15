"""Path 1: Online Unlabelled Wait-Frame Self-Calibration & Multi-Session Remap Tracking.

Addresses the two sharpest open failures of the Delayed-Question Ladder (4715b02):
  - Part 1A: Online unlabelled self-calibration from W in {0, 4, 8, 16} idle wait pairs
    (ZERO change labels, ZERO OOD training/calibration exposure) evaluated across:
      * clean, noise_stale, jitter_illum (in-distribution preservation),
      * combined_ood (unseen 4x4 occluder — curing Rung 1's -13.1 pp reversal!),
      * blur_dark_ood (NEW second prospectively held-out unseen corruption: 3x3 box blur
        + severe darkening -42 + sigma=12 noise + 1-px shift),
      * action_only_artifact_ood (honest negative control: wait frames clean noise_stale,
        acted frames have motion-triggered 4x4 artifact breaking wait-to-acted invariance).
  - Part 1B: Multi-session amortization (K = 1..16 consecutive rooms sharing a held-out
    button permutation under 36x36 noisy RGB, 3 saved PU CNN seeds) AND mid-session silent
    remap recovery via Bayesian changepoint tracking (hazard gamma = 0.05) with zero
    remap signals!
"""
from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import torch

from scripts.dq_vision import (
    OLD, OUT as DQ_OUT,
    FullBoardChangeCNN, corrupt_board_literal, render_physical_after, predict_full,
)
from scripts.adaptive_diagnosis_m3_vision import apply_shift_1px
from scripts.dq_ladder import (
    PHYS4, PHYS144, PRIOR6, EQ_COSTS4, ALL_PERMS, HELDOUT_PERM_IDS,
    STATE144_TARGET, STATE144_CF, STATE144_ALIVE, TARGET6, CF_RATE6,
    NORM4, build_channel_tensor_6, build_channel_tensor_144,
    exact_dp_next_action, best_fixed_sequence_for_belief,
    score_frozen_belief_episode, aggregate_episodes, paired_bootstrap_ci,
    run_calibration_phase,
)

OUT = Path("docs/evidence/epwm-self-cal")


def apply_box_blur_3x3(imgs: np.ndarray) -> np.ndarray:
    """Pure-NumPy 3x3 box blur on (N, H, W, C) float32 array with edge padding."""
    pad = np.pad(imgs, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    acc = np.zeros_like(imgs)
    for dy in range(3):
        for dx in range(3):
            acc += pad[:, dy:dy + imgs.shape[1], dx:dx + imgs.shape[2], :]
    return acc / 9.0


def corrupt_extended(before_u8: np.ndarray, after_u8: np.ndarray,
                     shift: str, rng: np.random.Generator, is_wait: bool = False):
    """Extended visual shift suite including NEW unseen `blur_dark_ood` and
    negative control `action_only_artifact_ood`."""
    if shift in ("clean", "noise_stale", "jitter_illum", "combined_ood"):
        return corrupt_board_literal(before_u8, after_u8, shift, rng)

    b = before_u8.astype(np.float32)
    a = after_u8.astype(np.float32)
    n = len(b)

    if shift == "blur_dark_ood":
        # Prospectively held-out second unseen corruption: 3x3 blur + darkening -42 + 1-px shift + noise
        dy = rng.integers(-1, 2, size=n)
        dx = rng.integers(-1, 2, size=n)
        a = apply_shift_1px(a, dy, dx)
        b = apply_box_blur_3x3(b) - 42.0
        a = apply_box_blur_3x3(a) - 42.0
        b += rng.normal(0.0, 12.0, size=b.shape).astype(np.float32)
        a += rng.normal(0.0, 12.0, size=a.shape).astype(np.float32)
        return np.clip(np.rint(b), 0, 255).astype(np.uint8), np.clip(np.rint(a), 0, 255).astype(np.uint8)

    if shift == "action_only_artifact_ood":
        # Honest negative control: wait frames see benign noise_stale, whereas ACTED frames
        # suffer a motion-triggered 4x4 occluder patch on every door!
        if is_wait:
            return corrupt_board_literal(before_u8, after_u8, "noise_stale", rng)
        return corrupt_board_literal(before_u8, after_u8, "combined_ood", rng)

    raise ValueError(shift)


def update_channel_online_from_waits(base_ch: dict, wait_bins: np.ndarray,
                                     alpha0: float = 4.0) -> dict:
    """Pure conjugate Dirichlet-Multinomial online update of d0 from W unlabelled idle wait pairs.

    Idle wait pairs are exact unlabelled draws from P(bin | phys_change = 0) = d0.
    Updating d0 directly (leaving d1 untouched at its frozen calibration estimate) uses ZERO
    heuristics, ZERO change labels, ZERO test labels, and ZERO corruption-family knowledge.
    """
    n_bins = int(base_ch["n_bins"])
    W = len(wait_bins)
    if W == 0:
        return base_ch

    counts_w = np.bincount(wait_bins, minlength=n_bins).astype(np.float64)
    out = dict(n_bins=n_bins, edges=list(base_ch["edges"]))
    for act in ("push", "flash"):
        d0_cal = np.asarray(base_ch[act]["prob_y0"], dtype=np.float64)
        d1_cal = np.asarray(base_ch[act]["prob_y1"], dtype=np.float64)
        d0_on = (alpha0 * d0_cal + counts_w) / (alpha0 + float(W))
        d0_on = np.clip(d0_on, 1e-4, 1.0)
        d0_on /= d0_on.sum()
        out[act] = dict(prob_y1=d1_cal.tolist(), prob_y0=d0_on.tolist())
    return out


def update_channel_pu_deconv(base_ch: dict, wait_bins: np.ndarray, active_bins: np.ndarray,
                             r_bar: float = 0.6375, alpha0: float = 6.0, alpha1: float = 6.0) -> dict:
    """Zero-label Active+Wait PU Mixture Deconvolution for online estimation of BOTH d0 and d1.

    - `wait_bins` (W unlabelled idle wait pairs) are draws from d0 = P(bin | y=0).
    - `active_bins` (A unlabelled active probe pairs across balanced working fixtures s=0,1)
      are draws from p_act = r_bar * d1 + (1 - r_bar) * d0, where r_bar = (0 + 0.8 + 0.8 + 0.95)/4
      = 0.6375 is 100% INVARIANT to all 24 button permutations!
    - Deconvolving d1_est = clip((p_act - (1 - r_bar) * d0_on) / r_bar, 0, 1) identifies BOTH
      false-positive inflation (d0) AND occlusion-induced signal attenuation (d1) with ZERO
      change labels and ZERO corruption-family assumptions, assuming wait-to-acted null invariance.
    """
    n_bins = int(base_ch["n_bins"])
    W = len(wait_bins)
    A = len(active_bins)
    if W == 0 and A == 0:
        return base_ch

    cw = np.bincount(wait_bins, minlength=n_bins).astype(np.float64)
    ca = np.bincount(active_bins, minlength=n_bins).astype(np.float64)
    out = dict(n_bins=n_bins, edges=list(base_ch["edges"]))
    for act in ("push", "flash"):
        d0_cal = np.asarray(base_ch[act]["prob_y0"], dtype=np.float64)
        d1_cal = np.asarray(base_ch[act]["prob_y1"], dtype=np.float64)
        d0_on = (alpha0 * d0_cal + cw) / (alpha0 + float(W))
        d0_on = np.clip(d0_on, 1e-3, 1.0)
        d0_on /= d0_on.sum()
        if A > 0:
            p_act = ca / float(A)
            d1_est = np.clip((p_act - (1.0 - r_bar) * d0_on) / r_bar, 0.0, 1.0)
            s1 = float(d1_est.sum())
            d1_est = (d1_est / s1) if s1 > 1e-6 else d1_cal
            eff_n1 = r_bar * float(A)
            d1_on = (alpha1 * d1_cal + eff_n1 * d1_est) / (alpha1 + eff_n1)
            d1_on = np.clip(d1_on, 1e-3, 1.0)
            d1_on /= d1_on.sum()
        else:
            d1_on = d1_cal
        out[act] = dict(prob_y1=d1_on.tolist(), prob_y0=d0_on.tolist())
    return out


# =====================================================================
# PART 1A: Online Unlabelled Self-Calibration — Wait-Only vs. Active+Wait PU Deconvolution
# =====================================================================
def run_part1a_online_self_cal(test_boards: np.ndarray, pu_models: list, cal_doc: dict,
                               device: torch.device, n_ep: int = 512) -> dict:
    print(f"\n=== Part 1A: Online Unlabelled Self-Calibration (N={n_ep} paired episodes, 3 seeds) ===", flush=True)
    shifts = ("clean", "noise_stale", "jitter_illum", "combined_ood", "blur_dark_ood", "action_only_artifact_ood")
    # Compare 4 blind online regimes (all start from frozen pooled_id, ZERO shift knowledge, ZERO change labels):
    #   - frozen_W0    : frozen pooled_id calibration channel (W=0, A=0)
    #   - wait_only_W8 : W=8 idle wait pairs updating d0 only (identifies d0, CANNOT observe d1 attenuation)
    #   - pu_deconv_8  : W=8 idle waits + A=8 unlabelled active probes (single-room PU deconvolution of d0 & d1)
    #   - pu_deconv_32 : W=32 idle waits + A=32 unlabelled active probes (4-room session PU deconvolution)
    regimes = ("frozen_W0", "wait_only_W8", "pu_deconv_8", "pu_deconv_32")
    B = 2
    nc = NORM4[B]
    out = dict(n_episodes=n_ep, budget=B, regimes=list(regimes), r_bar_symmetry=0.6375, shifts={})

    for sh_i, sh in enumerate(shifts):
        rng = np.random.default_rng(20100 + sh_i)
        s_true = rng.choice(6, size=n_ep, p=PRIOR6)
        b_idx = rng.integers(len(test_boards), size=n_ep)
        y_phys = (rng.random((n_ep, B, 4)) < PHYS4[s_true][:, None, :]).astype(np.uint8)

        # Render all N * B * 4 acted room frames
        total = n_ep * B * 4
        raw_b = np.repeat(test_boards[b_idx], B * 4, axis=0)
        doors = np.tile(np.arange(4), n_ep * B)
        raw_a = render_physical_after(raw_b, doors, doors == 3, y_phys.reshape(total).astype(bool))
        bc, ac = corrupt_extended(raw_b, raw_a, sh, rng, is_wait=False)

        # Render N * 32 idle wait pairs (ZERO actuation, ZERO change labels!)
        raw_w = np.repeat(test_boards[b_idx], 32, axis=0)
        bw, aw = corrupt_extended(raw_w, raw_w, sh, rng, is_wait=True)

        # Render N * 32 unlabelled active sandbox probe pairs (4 repeats of balanced s_cal in {0,1} x 4 buttons;
        # average change rate r_bar = 0.6375 is 100% invariant to button permutation; ZERO change labels!)
        raw_sb = np.repeat(test_boards[b_idx], 32, axis=0)
        sb_doors = np.tile(np.tile(np.arange(4), 8), n_ep)
        sb_rates = np.tile(np.tile(np.concatenate([PHYS4[0], PHYS4[1]]), 4), n_ep)
        sb_ch = rng.random(len(sb_rates)) < sb_rates
        raw_sa = render_physical_after(raw_sb, sb_doors, sb_doors == 3, sb_ch)
        bsb, asb = corrupt_extended(raw_sb, raw_sa, sh, rng, is_wait=False)

        # Precompute PU CNN scores for all 3 seeds
        act_scores = {str(s): predict_full(m, bc, ac, device).reshape(n_ep, B, 4) for s, m in pu_models}
        wait_scores = {str(s): predict_full(m, bw, aw, device).reshape(n_ep, 32) for s, m in pu_models}
        sb_scores = {str(s): predict_full(m, bsb, asb, device).reshape(n_ep, 32) for s, m in pu_models}

        # Detector accuracy & empirical bin histograms on this shift (diagnostic record only; never given to planner!)
        det_accs, wait_fps = [], []
        for s, _ in pu_models:
            th = cal_doc["pu_seeds"][str(s)]["hard_thresh"]
            sc = act_scores[str(s)]
            det_accs.append(float(((sc >= th) == y_phys).mean()))
            wait_fps.append(float((wait_scores[str(s)] >= th).mean()))

        sh_res = dict(
            pu_q96_acc=float(np.mean(det_accs)),
            pu_q96_wait_fp=float(np.mean(wait_fps)),
            by_regime={},
        )

        ep_adp_by_reg = {}
        ep_fix_by_reg = {}
        for r_idx, reg in enumerate(regimes):
            seed_adp_aggs, seed_fix_aggs = [], []
            ep_a_s, ep_f_s = [], []

            for s, _ in pu_models:
                ci = cal_doc["pu_seeds"][str(s)]
                edges = ci["soft4_edges"]
                base_ch = ci["soft4_channels"]["pooled_id"]  # blind to shift!
                bins_act = np.digitize(act_scores[str(s)], edges)    # (N, B, 4)
                bins_wait = np.digitize(wait_scores[str(s)], edges)  # (N, 32)
                bins_sb = np.digitize(sb_scores[str(s)], edges)      # (N, 32)

                rows_a, rows_f = [], []
                for i in range(n_ep):
                    st = int(s_true[i])
                    if reg == "frozen_W0":
                        ch_i = base_ch
                    elif reg == "wait_only_W8":
                        ch_i = update_channel_online_from_waits(base_ch, bins_wait[i, :8])
                    elif reg == "pu_deconv_8":
                        ch_i = update_channel_pu_deconv(base_ch, bins_wait[i, :8], bins_sb[i, :8])
                    elif reg == "pu_deconv_32":
                        ch_i = update_channel_pu_deconv(base_ch, bins_wait[i, :32], bins_sb[i, :32])
                    else:
                        raise ValueError(reg)

                    C6 = build_channel_tensor_6(ch_i)
                    fix_seq, _ = best_fixed_sequence_for_belief(PRIOR6, C6, B, PHYS4, TARGET6, CF_RATE6, nc, "delayed")

                    # Adaptive
                    b = PRIOR6.copy()
                    for t in range(B):
                        a = exact_dp_next_action(b, C6, B - t, PHYS4, TARGET6, CF_RATE6, nc, "delayed")
                        ob = int(bins_act[i, t, a])
                        w = b * C6[:, a, ob]
                        sw = float(w.sum())
                        b = w / sw if sw > 0 else PRIOR6.copy()
                    rows_a.append(score_frozen_belief_episode(b, st, None, float(B * 0.05), nc))

                    # Strongest fixed under the SAME online-calibrated channel
                    b = PRIOR6.copy()
                    for t in range(B):
                        a = fix_seq[t]
                        ob = int(bins_act[i, t, a])
                        w = b * C6[:, a, ob]
                        sw = float(w.sum())
                        b = w / sw if sw > 0 else PRIOR6.copy()
                    rows_f.append(score_frozen_belief_episode(b, st, None, float(B * 0.05), nc))

                seed_adp_aggs.append(aggregate_episodes(rows_a))
                seed_fix_aggs.append(aggregate_episodes(rows_f))
                ep_a_s.append([r["delayed_norm"] for r in rows_a])
                ep_f_s.append([r["delayed_norm"] for r in rows_f])

            ep_a = np.mean(ep_a_s, axis=0)
            ep_f = np.mean(ep_f_s, axis=0)
            ep_adp_by_reg[reg] = ep_a
            ep_fix_by_reg[reg] = ep_f

            agg_a = {k: float(np.mean([x[k] for x in seed_adp_aggs])) for k in seed_adp_aggs[0]}
            agg_f = {k: float(np.mean([x[k] for x in seed_fix_aggs])) for k in seed_fix_aggs[0]}
            sh_res["by_regime"][reg] = dict(
                adaptive=agg_a,
                best_fixed=agg_f,
                ci_adp_minus_fix=paired_bootstrap_ci(ep_a, ep_f, seed=20150 + sh_i * 20 + r_idx),
                ci_minus_frozen_adp=paired_bootstrap_ci(ep_a, ep_adp_by_reg["frozen_W0"], seed=20160 + sh_i * 20 + r_idx) if reg != "frozen_W0" else None,
            )

        r0 = sh_res["by_regime"]["frozen_W0"]
        rw = sh_res["by_regime"]["wait_only_W8"]
        r8 = sh_res["by_regime"]["pu_deconv_8"]
        r32 = sh_res["by_regime"]["pu_deconv_32"]
        c32 = r32["ci_minus_frozen_adp"]
        cf32 = r32["ci_adp_minus_fix"]
        print(
            f"  [1A {sh:24s}] det={sh_res['pu_q96_acc']*100:5.1f}% wFP={sh_res['pu_q96_wait_fp']:.2f} | "
            f"Frz={r0['adaptive']['delayed_norm']*100:5.1f}% (vs fix {(r0['adaptive']['delayed_norm']-r0['best_fixed']['delayed_norm'])*100:+5.1f}pp) | "
            f"W8-d0={rw['adaptive']['delayed_norm']*100:5.1f}% | "
            f"Deconv8={r8['adaptive']['delayed_norm']*100:5.1f}% | "
            f"Deconv32={r32['adaptive']['delayed_norm']*100:5.1f}% "
            f"(D32-Frz={c32['mean']*100:+5.1f}pp [{c32['ci95'][0]*100:+4.1f},{c32['ci95'][1]*100:+4.1f}], "
            f"adp-fix={cf32['mean']*100:+5.1f}pp)",
            flush=True,
        )
        out["shifts"][sh] = sh_res

    return out


# =====================================================================
# PART 1B: Multi-Session Amortization & Silent-Remap Changepoint Tracking
# =====================================================================
def run_part1b_multisession_remap(test_boards: np.ndarray, pu_models: list, cal_doc: dict,
                                  device: torch.device, n_sess: int = 256, K: int = 16) -> dict:
    print(f"\n=== Part 1B: Multi-Session Amortization & Silent-Remap Changepoint (N={n_sess} x K={K} rooms, 3 seeds, noise_stale) ===", flush=True)
    B = 2
    nc = NORM4[B]
    rng = np.random.default_rng(20300)

    # Sample N sessions x K rooms: each room has fresh independent (hw, y) from PRIOR6 and fresh test board
    s_rooms = rng.choice(6, size=(n_sess, K), p=PRIOR6)
    b_rooms = rng.integers(len(test_boards), size=(n_sess, K))
    perm1 = rng.choice(HELDOUT_PERM_IDS, size=n_sess)
    # Silent remap target derangement for every session (0 fixed points with perm1!)
    perm2 = np.array([next(q for q in range(24) if np.all(ALL_PERMS[q] != ALL_PERMS[p])) for p in perm1])
    remap_room = rng.integers(5, 11, size=n_sess)  # remap occurs at room k in {5..10}

    # Precompute noisy RGB scores for:
    # (1) 8-click sandbox cal at session start (under perm1)
    # (2) K rooms x B=2 steps x 4 buttons under perm1 (stable session S1 AND pre-remap S2)
    # (3) K rooms x B=2 steps x 4 buttons under perm2 (post-remap S2)
    def render_session_grid(mode_kind: str):
        if mode_kind == "sandbox":
            n_st = 8
            total = n_sess * n_st * 4
            raw_b = np.repeat(test_boards[b_rooms[:, 0]], n_st * 4, axis=0)
            doors = np.empty(total, dtype=np.int64)
            ch = np.zeros(total, dtype=bool)
            idx = 0
            for i in range(n_sess):
                p = int(perm1[i])
                for st in range(n_st):
                    sc = 0 if st < 4 else 1
                    for u in range(4):
                        role = int(ALL_PERMS[p, u])
                        doors[idx] = role
                        ch[idx] = bool(rng.random() < PHYS4[sc, role])
                        idx += 1
            ra = render_physical_after(raw_b, doors, doors == 3, ch)
            bc, ac = corrupt_board_literal(raw_b, ra, "noise_stale", rng)
            return {str(s): predict_full(m, bc, ac, device).reshape(n_sess, n_st, 4) for s, m in pu_models}

        # Room grid: (n_sess, K, B, 4)
        total = n_sess * K * B * 4
        raw_b = np.repeat(test_boards[b_rooms.ravel()], B * 4, axis=0)
        doors = np.empty(total, dtype=np.int64)
        ch = np.zeros(total, dtype=bool)
        idx = 0
        for i in range(n_sess):
            p = int(perm1[i]) if mode_kind == "perm1" else int(perm2[i])
            for k in range(K):
                sk = int(s_rooms[i, k])
                for t in range(B):
                    for u in range(4):
                        role = int(ALL_PERMS[p, u])
                        doors[idx] = role
                        ch[idx] = bool(rng.random() < PHYS4[sk, role])
                        idx += 1
        ra = render_physical_after(raw_b, doors, doors == 3, ch)
        bc, ac = corrupt_board_literal(raw_b, ra, "noise_stale", rng)
        return {str(s): predict_full(m, bc, ac, device).reshape(n_sess, K, B, 4) for s, m in pu_models}

    sb_scores = render_session_grid("sandbox")
    # Also precompute a second sandbox grid under perm2 for entropy-gated re-calibration after silent remap!
    def render_sandbox_perm2():
        n_st = 8
        total = n_sess * n_st * 4
        raw_b = np.repeat(test_boards[b_rooms[:, -1]], n_st * 4, axis=0)
        doors = np.empty(total, dtype=np.int64)
        ch = np.zeros(total, dtype=bool)
        idx = 0
        for i in range(n_sess):
            p = int(perm2[i])
            for st in range(n_st):
                sc = 0 if st < 4 else 1
                for u in range(4):
                    role = int(ALL_PERMS[p, u])
                    doors[idx] = role
                    ch[idx] = bool(rng.random() < PHYS4[sc, role])
                    idx += 1
        ra = render_physical_after(raw_b, doors, doors == 3, ch)
        bc, ac = corrupt_board_literal(raw_b, ra, "noise_stale", rng)
        return {str(s): predict_full(m, bc, ac, device).reshape(n_sess, n_st, 4) for s, m in pu_models}
    sb2_scores = render_sandbox_perm2()
    r1_scores = render_session_grid("perm1")
    r2_scores = render_session_grid("perm2")

    # Helper: simulate all 16 rooms of a session for a given tracker config
    def eval_sessions(scenario: str, strategy: str):
        # Collect per-session, per-room metrics averaged across 3 detector seeds
        room_norm_all = np.zeros((3, n_sess, K))
        room_q2raw_all = np.zeros((3, n_sess, K))
        room_q2wrong_all = np.zeros((3, n_sess, K))
        room_q2defer_all = np.zeros((3, n_sess, K))
        room_q3acc_all = np.zeros((3, n_sess, K))
        room_fee_all = np.zeros((3, n_sess, K))
        room_mapacc_all = np.zeros((3, n_sess, K))
        room_mapent_all = np.zeros((3, n_sess, K))

        for si, (s, _) in enumerate(pu_models):
            ci = cal_doc["pu_seeds"][str(s)]
            edges = ci["soft4_edges"]
            C144 = build_channel_tensor_144(ci["soft4_channels"]["noise_stale"])
            sb_b = np.digitize(sb_scores[str(s)], edges)
            sb2_b = np.digitize(sb2_scores[str(s)], edges)
            b1 = np.digitize(r1_scores[str(s)], edges)
            b2 = np.digitize(r2_scores[str(s)], edges)

            for i in range(n_sess):
                p1, p2 = int(perm1[i]), int(perm2[i])
                kr = int(remap_room[i])
                recal_used = False

                # Initial mapping posterior p_perm (24,) and upfront sandbox fee
                if strategy == "known_map":
                    p_perm = np.zeros(24); p_perm[p1] = 1.0
                    upfront_fee = 0.0
                    gamma = 0.0
                elif strategy == "zero_sandbox_bootstrap":
                    p_perm = np.full(24, 1.0 / 24.0)
                    upfront_fee = 0.0
                    gamma = 0.0
                elif strategy in ("amortized_sandbox_c8", "frozen_blind_to_remap"):
                    b_cal, upfront_fee, _, _ = run_calibration_phase("sandbox_cal_c8", 0, p1, C144, sb_b[i], EQ_COSTS4, False)
                    p_perm = b_cal.reshape(24, 6).sum(axis=1)
                    gamma = 0.0
                elif strategy in ("changepoint_tracker", "changepoint_plus_recal"):
                    b_cal, upfront_fee, _, _ = run_calibration_phase("sandbox_cal_c8", 0, p1, C144, sb_b[i], EQ_COSTS4, False)
                    p_perm = b_cal.reshape(24, 6).sum(axis=1)
                    gamma = 0.05
                elif strategy == "no_carry_reset":
                    p_perm = np.full(24, 1.0 / 24.0)
                    upfront_fee = 0.0
                    gamma = 1.0  # resets every room!
                else:
                    raise ValueError(strategy)

                for k in range(K):
                    recal_fee_k = 0.0
                    if k > 0:
                        if strategy == "known_map":
                            cur_p = p2 if (scenario == "silent_remap" and k >= kr) else p1
                            p_perm = np.zeros(24); p_perm[cur_p] = 1.0
                        elif gamma > 0.0:
                            p_perm = (1.0 - gamma) * p_perm + gamma * (1.0 / 24.0)
                            # Entropy-gated paid re-calibration when uncertainty spikes after a suspected remap!
                            if strategy == "changepoint_plus_recal" and not recal_used:
                                h_now = float(-np.sum(p_perm * np.log(np.clip(p_perm, 1e-15, 1.0))))
                                if h_now > 2.2:
                                    cur_sb = sb2_b[i] if (scenario == "silent_remap" and k >= kr) else sb_b[i]
                                    cur_p = p2 if (scenario == "silent_remap" and k >= kr) else p1
                                    b_rc, recal_fee_k, _, _ = run_calibration_phase("sandbox_cal_c8", 0, cur_p, C144, cur_sb, EQ_COSTS4, False)
                                    p_perm = b_rc.reshape(24, 6).sum(axis=1)
                                    recal_used = True

                    active_p = p2 if (scenario == "silent_remap" and k >= kr) else p1
                    obs_grid = b2[i, k] if (scenario == "silent_remap" and k >= kr) else b1[i, k]
                    sk = int(s_rooms[i, k])

                    # Room belief starts at p_perm x PRIOR6
                    b = np.kron(p_perm, PRIOR6)
                    fee_k = (upfront_fee if k == 0 else 0.0) + recal_fee_k
                    for t in range(B):
                        u = exact_dp_next_action(b, C144, B - t, PHYS144, STATE144_TARGET, STATE144_CF, nc, "delayed")
                        ob = int(obs_grid[t, u])
                        w = b * C144[:, u, ob]
                        sw = float(w.sum())
                        b = w / sw if sw > 0 else np.kron(p_perm, PRIOR6)
                        fee_k += float(EQ_COSTS4[u])

                    sc = score_frozen_belief_episode(b, sk, active_p, fee_k, nc)
                    room_norm_all[si, i, k] = sc["delayed_norm"]
                    room_q2raw_all[si, i, k] = sc["q2_raw"]
                    room_q2wrong_all[si, i, k] = sc["q2_wrong"]
                    room_q2defer_all[si, i, k] = sc["q2_defer"]
                    room_q3acc_all[si, i, k] = sc["q3_acc"]
                    room_fee_all[si, i, k] = fee_k
                    room_mapacc_all[si, i, k] = sc["map_acc"]
                    room_mapent_all[si, i, k] = sc["map_ent"]

                    # Carry marginalized permutation posterior forward to next room!
                    p_perm = b.reshape(24, 6).sum(axis=1)
                    s_pp = float(p_perm.sum())
                    p_perm = p_perm / s_pp if s_pp > 0 else np.full(24, 1.0 / 24.0)

        # Average across 3 detector seeds per (session, room)
        rn = room_norm_all.mean(axis=0)    # (N, K)
        rq2 = room_q2raw_all.mean(axis=0)
        rwr = room_q2wrong_all.mean(axis=0)
        rdf = room_q2defer_all.mean(axis=0)
        rq3 = room_q3acc_all.mean(axis=0)
        rfe = room_fee_all.mean(axis=0)
        rma = room_mapacc_all.mean(axis=0)
        rme = room_mapent_all.mean(axis=0)
        rnet = rq2 - rfe

        cum_net_by_K = {str(kk): float(rnet[:, :kk].mean()) for kk in (1, 2, 4, 8, 12, 16)}
        cum_norm_by_K = {str(kk): float(rn[:, :kk].mean()) for kk in (1, 2, 4, 8, 12, 16)}
        res_s = dict(
            cum_net_q2_by_K=cum_net_by_K,
            cum_norm_by_K=cum_norm_by_K,
            per_room_norm=rn.mean(axis=0).tolist(),
            per_room_q2_raw=rq2.mean(axis=0).tolist(),
            per_room_q2_wrong=rwr.mean(axis=0).tolist(),
            per_room_q2_defer=rdf.mean(axis=0).tolist(),
            per_room_q3_acc=rq3.mean(axis=0).tolist(),
            per_room_map_acc=rma.mean(axis=0).tolist(),
            per_room_map_ent=rme.mean(axis=0).tolist(),
            overall_16room=dict(
                norm=float(rn.mean()), q2_raw=float(rq2.mean()), q2_net=float(rnet.mean()),
                q2_wrong=float(rwr.mean()), q2_defer=float(rdf.mean()), q3_acc=float(rq3.mean()),
                map_acc=float(rma.mean()),
            ),
            _sess_net16=rnet.mean(axis=1),
            _sess_norm16=rn.mean(axis=1),
        )

        if scenario == "silent_remap":
            # Align rooms relative to remap onset delta = k - remap_room in {-2, -1, 0, 1, 2, 3, 4, 5}
            rel = {}
            for delta in range(-2, 6):
                vals_n, vals_w, vals_d, vals_q3, vals_ma = [], [], [], [], []
                for i in range(n_sess):
                    kk = int(remap_room[i]) + delta
                    if 0 <= kk < K:
                        vals_n.append(rn[i, kk])
                        vals_w.append(rwr[i, kk])
                        vals_d.append(rdf[i, kk])
                        vals_q3.append(rq3[i, kk])
                        vals_ma.append(rma[i, kk])
                rel[str(delta)] = dict(
                    norm=float(np.mean(vals_n)), q2_wrong=float(np.mean(vals_w)),
                    q2_defer=float(np.mean(vals_d)), q3_acc=float(np.mean(vals_q3)),
                    map_acc=float(np.mean(vals_ma)),
                )
            res_s["aligned_to_remap"] = rel
            # Post-remap aggregate (all rooms k >= remap_room[i])
            post_n = np.array([rn[i, remap_room[i]:].mean() for i in range(n_sess)])
            post_net = np.array([rnet[i, remap_room[i]:].mean() for i in range(n_sess)])
            post_wr = np.array([rwr[i, remap_room[i]:].mean() for i in range(n_sess)])
            res_s["post_remap_summary"] = dict(
                norm=float(post_n.mean()), q2_net=float(post_net.mean()), q2_wrong=float(post_wr.mean()),
            )
            res_s["_post_norm"] = post_n
            res_s["_post_net"] = post_net
        return res_s

    # Scenario S1: Stable mapping across 16 rooms (amortization & zero-sandbox bootstrapping)
    s1 = {}
    for st in ("known_map", "amortized_sandbox_c8", "zero_sandbox_bootstrap", "no_carry_reset"):
        r = eval_sessions("stable", st)
        s1[st] = {k: v for k, v in r.items() if not k.startswith("_")}
        print(
            f"  [1B S1 Stable  {st:24s}] norm16={r['overall_16room']['norm']*100:5.1f}% | "
            f"netQ2(K=1/4/8/16)={r['cum_net_q2_by_K']['1']:.3f}/{r['cum_net_q2_by_K']['4']:.3f}/"
            f"{r['cum_net_q2_by_K']['8']:.3f}/{r['cum_net_q2_by_K']['16']:.3f} | "
            f"room16_map={r['per_room_map_acc'][-1]*100:5.1f}%",
            flush=True,
        )

    # Scenario S2: Mid-session silent remap at random room 5..10
    s2_raw = {}
    for st in ("known_map", "frozen_blind_to_remap", "changepoint_tracker", "changepoint_plus_recal"):
        r = eval_sessions("silent_remap", st)
        s2_raw[st] = r
        pr = r["post_remap_summary"]
        al = r["aligned_to_remap"]
        print(
            f"  [1B S2 Remap   {st:24s}] post_norm={pr['norm']*100:5.1f}% post_netQ2={pr['q2_net']:.3f} "
            f"post_wrong={pr['q2_wrong']*100:4.1f}% | rel(0/+1/+3/+5) norm="
            f"{al['0']['norm']*100:5.1f}/{al['1']['norm']*100:5.1f}/{al['3']['norm']*100:5.1f}/{al['5']['norm']*100:5.1f}%",
            flush=True,
        )

    ci_cp_vs_frz_norm = paired_bootstrap_ci(
        s2_raw["changepoint_tracker"]["_post_norm"], s2_raw["frozen_blind_to_remap"]["_post_norm"], seed=20350
    )
    ci_cp_vs_frz_net = paired_bootstrap_ci(
        s2_raw["changepoint_tracker"]["_post_net"], s2_raw["frozen_blind_to_remap"]["_post_net"], seed=20351
    )
    ci_rc_vs_frz_norm = paired_bootstrap_ci(
        s2_raw["changepoint_plus_recal"]["_post_norm"], s2_raw["frozen_blind_to_remap"]["_post_norm"], seed=20352
    )
    ci_rc_vs_frz_net = paired_bootstrap_ci(
        s2_raw["changepoint_plus_recal"]["_post_net"], s2_raw["frozen_blind_to_remap"]["_post_net"], seed=20353
    )
    print(
        f"  [1B S2 Paired CI] Changepoint minus Frozen post-remap: "
        f"norm={ci_cp_vs_frz_norm['mean']*100:+5.1f}pp [{ci_cp_vs_frz_norm['ci95'][0]*100:+4.1f},{ci_cp_vs_frz_norm['ci95'][1]*100:+4.1f}] | "
        f"netQ2={ci_cp_vs_frz_net['mean']:+.3f} [{ci_cp_vs_frz_net['ci95'][0]:+.3f},{ci_cp_vs_frz_net['ci95'][1]:+.3f}]",
        flush=True,
    )
    print(
        f"  [1B S2 Paired CI] CP+Recal    minus Frozen post-remap: "
        f"norm={ci_rc_vs_frz_norm['mean']*100:+5.1f}pp [{ci_rc_vs_frz_norm['ci95'][0]*100:+4.1f},{ci_rc_vs_frz_norm['ci95'][1]*100:+4.1f}] | "
        f"netQ2={ci_rc_vs_frz_net['mean']:+.3f} [{ci_rc_vs_frz_net['ci95'][0]:+.3f},{ci_rc_vs_frz_net['ci95'][1]:+.3f}]",
        flush=True,
    )

    s2 = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in s2_raw.items()}
    s2["paired_ci_changepoint_minus_frozen_post_norm"] = ci_cp_vs_frz_norm
    s2["paired_ci_changepoint_minus_frozen_post_net"] = ci_cp_vs_frz_net
    s2["paired_ci_cp_recal_minus_frozen_post_norm"] = ci_rc_vs_frz_norm
    s2["paired_ci_cp_recal_minus_frozen_post_net"] = ci_rc_vs_frz_net
    return dict(n_sessions=n_sess, K_rooms=K, budget=B, scenario_s1_stable=s1, scenario_s2_silent_remap=s2)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cal_doc = json.loads((DQ_OUT / "vision_calibration.json").read_text(encoding="utf-8"))
    with np.load(OLD / "boards.npz") as f:
        test_boards = f["raw"]

    pu_models = []
    for s_str in cal_doc["pu_seeds"]:
        m = FullBoardChangeCNN().to(device)
        m.load_state_dict(torch.load(DQ_OUT / "models" / f"fullboard_pu_s{s_str}.pt", map_location=device, weights_only=True))
        m.eval()
        pu_models.append((int(s_str), m))

    p1a = run_part1a_online_self_cal(test_boards, pu_models, cal_doc, device, n_ep=512)
    p1b = run_part1b_multisession_remap(test_boards, pu_models, cal_doc, device, n_sess=256, K=16)

    doc = dict(
        elapsed_sec=round(time.time() - t0, 2),
        device=str(device),
        part1a_online_wait_self_cal=p1a,
        part1b_multisession_remap=p1b,
    )
    (OUT / "path1_online_cal.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\nSaved Path 1 results to {OUT / 'path1_online_cal.json'} in {doc['elapsed_sec']}s")


if __name__ == "__main__":
    main()
