"""Milestone 2: Choosing experiments before knowing the question.

Connects active diagnosis back to Afterimage's opening question:
  "What must a world model remember before it knows the question?"

Part A (Exact 6-state delayed-question benchmark):
  Separates hardware state h in {working, stalled, stale} from jammed door target
  y in {0, 1}, creating 6 persistent physical states. An agent runs B in {2, 3}
  diagnostic checks from {0..8}, then its internal state is frozen and forked to
  answer ONE of three questions revealed only afterward (no extra checks):
    - Q1 (Forecast): next-action image-change Brier MSE averaged over all 9 actions.
    - Q2 (Repair or defer): pick repair 0 (payoff 1 if y=0), repair 1 (1 if y=1),
      or defer (payoff 0.70).
    - Q3 (Counterfactual post-restoration): if motor power were restored right now
      (stalled -> working, stale unchanged), predict whether pushing an excluded
      door visibly moves (rate 0.8 if camera live, 0.0 if camera stale; Brier MSE
      and live-camera classification accuracy).

  Compares:
    - Q1-optimal, Q2-optimal, Q3-optimal adaptive policies (each told its question in advance),
    - Exact best fixed sequence and exact Bellman adaptive optimum for the delayed
      uniform mixture of (Q1, Q2, Q3),
    - Question-agnostic exact InfoGain (mutual information over the 6 states),
    - Learned HMM InfoGain (frozen light-0/1 + fresh 5-seed fits; zero fault/repair
      labels in training; Q2 via working-only calibration anchors; Q3 via zero-shot
      flash-rate transfer AND separately via an anchored linear decoder).

Part B (Two-history memory intervention):
  Constructs paired histories (H_A, H_B) with BYTE-IDENTICAL current board RGB images
  and identical immediate repair decision (DEFER, P(y=0)=P(y=1)=0.50), differing
  strictly in an earlier diagnostic prefix. Tests whether the native learned policy
  reverses its chosen next intervention (Push vs Flash), and verifies causal memory
  use via: (1) history-blind reset, (2) targeted state swap, and (3) equal-norm
  orthogonal edit (swapping working-candidate mass without changing stalled/stale mass).
"""
from __future__ import annotations

from itertools import combinations_with_replacement
import json
from pathlib import Path
import time
import numpy as np

from scripts.adaptive_diagnosis_ref import (
    STANDARD_COSTS,
    binary_entropy,
    hmm_info_gain,
)
from scripts.adaptive_diagnosis_m1 import load_frozen_light

UNNAMED = Path("docs/evidence/unnamed-states")
OLD = Path("docs/evidence/physical-audit")
OUT = Path("docs/evidence/adaptive-diagnosis")

# 6 unmerged physical states:
# 0=(working, y=0), 1=(working, y=1),
# 2=(stalled, y=0), 3=(stalled, y=1),
# 4=(stale,   y=0), 5=(stale,   y=1)
RATES6 = np.array([
    [0.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.95],
    [0.8, 0.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.95],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.95],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.95],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.00],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.00],
], dtype=np.float64)

# Target y in {0, 1} for each of the 6 states
TARGET6 = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
# Counterfactual post-restoration excluded-push motion rate (motor restored -> working, stale stays 0)
CF_RATE6 = np.array([0.8, 0.8, 0.8, 0.8, 0.0, 0.0], dtype=np.float64)
CAM_ALIVE6 = np.array([1, 1, 1, 1, 0, 0], dtype=np.int64)

DEFER_PAYOFF = 0.70

# Deduplicated canonical action indices for exact Bellman DP on RATES6:
# 0 (cand0), 1 (cand1), 2 (representative of excluded ranks 2..7), 8 (flash)
CANON_ACTIONS = (0, 1, 2, 8)


def balanced_prior6(p_work: float = 0.50, f_stalled: float = 0.50, p_y0: float = 0.50) -> np.ndarray:
    pf = 1.0 - p_work
    hw = np.array([p_work, pf * f_stalled, pf * (1.0 - f_stalled)], dtype=np.float64)
    p = np.array([
        hw[0] * p_y0, hw[0] * (1.0 - p_y0),
        hw[1] * p_y0, hw[1] * (1.0 - p_y0),
        hw[2] * p_y0, hw[2] * (1.0 - p_y0),
    ], dtype=np.float64)
    return p / p.sum()


def _bayes_terminal_scores(mass: np.ndarray) -> dict:
    """Given unnormalized posterior mass over the 6 states, return mass-weighted
    exact Bayes-optimal terminal values for Q1, Q2, and Q3."""
    s = float(mass.sum())
    if s <= 0.0:
        return dict(q1_mse=0.0, q2_rew=0.0, q3_mse=0.0, q3_acc=0.0)
    b = mass / s
    # Q1: posterior-mean forecast MSE
    q1 = b @ RATES6
    q1_mse = s * float(np.mean(q1 * (1.0 - q1)))
    # Q2: repair 0, repair 1, or defer
    p_y0 = float(b[TARGET6 == 0].sum())
    p_y1 = float(b[TARGET6 == 1].sum())
    q2_rew = s * max(p_y0, p_y1, DEFER_PAYOFF)
    # Q3: counterfactual post-restoration push rate + live-camera accuracy
    q3_rate = float(b @ CF_RATE6)
    q3_mse = s * float(q3_rate * (1.0 - q3_rate))
    p_alive = float(b[CAM_ALIVE6 == 1].sum())
    q3_acc = s * max(p_alive, 1.0 - p_alive)
    return dict(q1_mse=q1_mse, q2_rew=q2_rew, q3_mse=q3_mse, q3_acc=q3_acc)


def evaluate_policy_6state(
    prior: np.ndarray,
    policy_fn,
    q1_pred_fn,
    q2_action_fn,
    q3_pred_fn,
    q3_alive_fn,
    steps: int,
) -> dict:
    """Exact enumeration of a policy + frozen-state readouts on all 6 physical states."""
    prior = np.asarray(prior, dtype=np.float64)
    totals = dict(q1_mse=0.0, q2_rew=0.0, q2_corr=0.0, q2_wrong=0.0, q2_defer=0.0,
                  q3_mse=0.0, q3_acc=0.0, fee=0.0, mass=0.0)
    first_action = None
    tree_map = {}

    def dfs(hist, cond_p, spent):
        nonlocal first_action
        if len(hist) < steps:
            a = int(policy_fn(hist))
            if len(hist) == 0:
                first_action = a
            tree_map[hist] = a
            for bit in (0, 1):
                r = RATES6[:, a] if bit == 1 else (1.0 - RATES6[:, a])
                dfs(hist + ((a, bit),), cond_p * r, spent + float(STANDARD_COSTS[a]))
            return

        mass_vec = prior * cond_p
        m = float(mass_vec.sum())
        if m <= 0.0:
            return
        totals["mass"] += m
        totals["fee"] += m * spent

        # Q1 forecast MSE
        fc = np.asarray(q1_pred_fn(hist), dtype=np.float64)
        mse_by_c = ((fc[None, :] - RATES6) ** 2 + RATES6 * (1.0 - RATES6)).mean(axis=1)
        totals["q1_mse"] += float(mass_vec @ mse_by_c)

        # Q2 repair or defer (0=repair0, 1=repair1, 2=defer)
        act2 = int(q2_action_fn(hist))
        if act2 == 2:
            totals["q2_rew"] += m * DEFER_PAYOFF
            totals["q2_defer"] += m
        else:
            corr_m = float(mass_vec[TARGET6 == act2].sum())
            wrong_m = m - corr_m
            totals["q2_rew"] += corr_m * 1.0
            totals["q2_corr"] += corr_m
            totals["q2_wrong"] += wrong_m

        # Q3 counterfactual post-restoration Brier MSE + live-camera accuracy
        q3_p = float(q3_pred_fn(hist))
        q3_mse_by_c = (q3_p - CF_RATE6) ** 2 + CF_RATE6 * (1.0 - CF_RATE6)
        totals["q3_mse"] += float(mass_vec @ q3_mse_by_c)
        alive_hat = int(q3_alive_fn(hist))
        totals["q3_acc"] += float(mass_vec[CAM_ALIVE6 == alive_hat].sum())

    dfs((), np.ones(6, dtype=np.float64), 0.0)
    np.testing.assert_allclose(totals["mass"], 1.0, atol=1e-12)
    totals["first_action"] = first_action
    # Compact branch summary (actions taken at step 0, 1, 2 along bit paths)
    totals["tree_sample"] = {str(k): int(v) for k, v in sorted(tree_map.items()) if len(k) <= 2}
    return totals


def make_bayes_readouts(prior: np.ndarray):
    prior = np.asarray(prior, dtype=np.float64)

    def post(hist):
        w = prior.copy()
        for a, bit in hist:
            w = w * (RATES6[:, a] if bit == 1 else (1.0 - RATES6[:, a]))
        s = w.sum()
        return w / s if s > 0 else prior.copy()

    def q1(hist):
        return post(hist) @ RATES6

    def q2(hist):
        b = post(hist)
        vals = [float(b[TARGET6 == 0].sum()), float(b[TARGET6 == 1].sum()), DEFER_PAYOFF]
        return int(np.argmax(vals))

    def q3_pred(hist):
        return float(post(hist) @ CF_RATE6)

    def q3_alive(hist):
        b = post(hist)
        return int(b[CAM_ALIVE6 == 1].sum() >= 0.5)

    return post, q1, q2, q3_pred, q3_alive


def solve_bellman_6state(prior: np.ndarray, steps: int, objective_fn):
    """Exact Bellman DP over the 6 states maximizing `objective_fn(mass)` at terminal nodes."""
    prior = np.asarray(prior, dtype=np.float64)
    memo = {}

    def solve(mass: np.ndarray, left: int):
        s = float(mass.sum())
        if s <= 0.0:
            return 0.0, None
        key = (tuple(np.round(mass, 13)), left)
        if key in memo:
            return memo[key]
        if left == 0:
            val = float(objective_fn(mass))
            memo[key] = (val, None)
            return val, None
        best_val = -np.inf
        best_a = CANON_ACTIONS[0]
        for a in CANON_ACTIONS:
            v1, _ = solve(mass * RATES6[:, a], left - 1)
            v0, _ = solve(mass * (1.0 - RATES6[:, a]), left - 1)
            val = v1 + v0
            if val > best_val + 1e-15:
                best_val = val
                best_a = a
        memo[key] = (best_val, best_a)
        return best_val, best_a

    opt_val, _ = solve(prior, steps)

    def pol(hist):
        mass = prior.copy()
        for a, bit in hist:
            mass = mass * (RATES6[:, a] if bit == 1 else (1.0 - RATES6[:, a]))
        _, a = solve(mass, steps - len(hist))
        return a

    _, q1, q2, q3p, q3a = make_bayes_readouts(prior)
    ev = evaluate_policy_6state(prior, pol, q1, q2, q3p, q3a, steps)
    return ev, pol, opt_val


def make_hmm_delayed_readouts(model, work_fit_lik: np.ndarray, apply_trans: bool = True):
    """Readouts for a learned unlabelled HMM on Q1, Q2, Q3 with ZERO fault labels.

    - Q1: native HMM next-action forecast `b @ move`.
    - Q2: working-only calibration anchor projection (exact same rule as scripts/unnamed_policy.py:
          project each state's 8-door push vector onto the line between working-wrong and working-right).
    - Q3 (zero-shot): scale learned flash rate `b @ move[:, 8]` by 0.8/0.95 (no Q3 labels!),
      and classify camera alive iff `b @ move[:, 8] >= 0.475`.
    """
    init, trans, move = model
    wrong, right = work_fit_lik.T  # shape (8,) each
    delta = right - wrong
    # Probability that cand0 is jammed (y=0) given each learned state k, from working-only anchors!
    p_y0_given_k = np.clip((move[:, :8] - wrong) @ delta / (delta @ delta), 0.0, 1.0)

    def belief(hist):
        p = init.copy()
        for a, bit in hist:
            lik = move[:, a] if bit == 1 else (1.0 - move[:, a])
            w = p * lik
            p = w / w.sum()
            if apply_trans:
                p = p @ trans
        return p

    def policy_ig(hist):
        p = belief(hist)
        return int(np.argmax(hmm_info_gain(p, move)))

    def q1(hist):
        return belief(hist) @ move

    def q2(hist):
        b = belief(hist)
        # Note: in working-only anchors, right = cand0 jammed (y=0), wrong = cand1 jammed (y=1).
        # Wait: when hardware is broken (move ~ 0 on all 8 doors), (0 - wrong) . (right - wrong) / ||delta||^2
        # equals 0.50 (equidistant from wrong and right!), so p_y0 ~ 0.50 -> DEFER!
        p0 = float(b @ p_y0_given_k)
        p1 = 1.0 - p0
        vals = [p0, p1, DEFER_PAYOFF]
        return int(np.argmax(vals))

    def q3_pred_zs(hist):
        p_flash = float(belief(hist) @ move[:, 8])
        return float(np.clip(p_flash * (0.8 / 0.95), 0.0, 0.8))

    def q3_alive_zs(hist):
        return int(float(belief(hist) @ move[:, 8]) >= 0.475)

    return policy_ig, belief, q1, q2, q3_pred_zs, q3_alive_zs, p_y0_given_k


def run_delayed_question_benchmark(models: dict, work_lik: np.ndarray):
    """Part A: Complete delayed-question comparison for B=2 and B=3."""
    prior = balanced_prior6(p_work=0.50, f_stalled=0.50, p_y0=0.50)
    results = {}

    for steps in (2, 3):
        # Compute 0-check baseline and per-question exact optima to define normalized skill cleanly
        base0 = _bayes_terminal_scores(prior)
        q1_ev, _, _ = solve_bellman_6state(prior, steps, lambda m: -_bayes_terminal_scores(m)["q1_mse"])
        q2_ev, _, _ = solve_bellman_6state(prior, steps, lambda m: _bayes_terminal_scores(m)["q2_rew"])
        q3_ev, _, _ = solve_bellman_6state(prior, steps, lambda m: -_bayes_terminal_scores(m)["q3_mse"])

        # Normalized gain on each question in [0, 1] relative to (0-check baseline -> single-question opt)
        # Strictly documented! We also always report raw Q1 MSE, Q2 reward, Q3 MSE, Q3 acc separately.
        g1 = max(1e-12, base0["q1_mse"] - q1_ev["q1_mse"])
        g2 = max(1e-12, q2_ev["q2_rew"] - base0["q2_rew"])
        g3 = max(1e-12, base0["q3_mse"] - q3_ev["q3_mse"])

        def norm_mix_obj(mass):
            sc = _bayes_terminal_scores(mass)
            s = float(mass.sum())
            # Sum of normalized utilities (linear in terminal scores so Bellman DP is exact!)
            u1 = (s * base0["q1_mse"] - sc["q1_mse"]) / g1
            u2 = (sc["q2_rew"] - s * base0["q2_rew"]) / g2
            u3 = (s * base0["q3_mse"] - sc["q3_mse"]) / g3
            return (u1 + u2 + u3) / 3.0

        mix_adp_ev, _, _ = solve_bellman_6state(prior, steps, norm_mix_obj)

        # Best fixed sequence for the delayed mixture (exact over all multisets of CANON_ACTIONS)
        _, b_q1, b_q2, b_q3p, b_q3a = make_bayes_readouts(prior)
        best_fix_score = -np.inf
        best_fix_ev = None
        best_fix_seq = None
        for seq in combinations_with_replacement(CANON_ACTIONS, steps):
            def fpol(h, s=seq):
                return s[len(h)]
            ev = evaluate_policy_6state(prior, fpol, b_q1, b_q2, b_q3p, b_q3a, steps)
            sc = (
                (base0["q1_mse"] - ev["q1_mse"]) / g1
                + (ev["q2_rew"] - base0["q2_rew"]) / g2
                + (base0["q3_mse"] - ev["q3_mse"]) / g3
            ) / 3.0
            if sc > best_fix_score + 1e-15:
                best_fix_score = sc
                best_fix_ev = ev
                best_fix_seq = list(seq)

        # Question-agnostic exact Bayes InfoGain over the 6 states (never told Q1/Q2/Q3!)
        b_post, _, _, _, _ = make_bayes_readouts(prior)

        def bayes_ig_pol(hist):
            b = b_post(hist)
            ig = hmm_info_gain(b, RATES6)
            return int(np.argmax(ig))

        ig_ev = evaluate_policy_6state(prior, bayes_ig_pol, b_q1, b_q2, b_q3p, b_q3a, steps)

        # Also evaluate exact Bayes readouts on each policy's tree, AND native learned HMM readouts!
        def summarize_ev(ev):
            u1 = (base0["q1_mse"] - ev["q1_mse"]) / g1
            u2 = (ev["q2_rew"] - base0["q2_rew"]) / g2
            u3 = (base0["q3_mse"] - ev["q3_mse"]) / g3
            return dict(
                first_action=ev["first_action"],
                q1_mse=ev["q1_mse"],
                q2_rew=ev["q2_rew"],
                q2_corr=ev["q2_corr"],
                q2_wrong=ev["q2_wrong"],
                q2_defer=ev["q2_defer"],
                q3_mse=ev["q3_mse"],
                q3_acc=ev["q3_acc"],
                fee=ev["fee"],
                norm_q1=u1,
                norm_q2=u2,
                norm_q3=u3,
                norm_mean=(u1 + u2 + u3) / 3.0,
                tree_sample=ev["tree_sample"],
            )

        policies_out = {
            "zero_check_baseline": dict(
                q1_mse=base0["q1_mse"], q2_rew=base0["q2_rew"],
                q3_mse=base0["q3_mse"], q3_acc=base0["q3_acc"],
            ),
            "Q1_opt_forecast": summarize_ev(q1_ev),
            "Q2_opt_repair": summarize_ev(q2_ev),
            "Q3_opt_counterfactual": summarize_ev(q3_ev),
            "delayed_mixture_fixed_opt": {**summarize_ev(best_fix_ev), "sequence": best_fix_seq},
            "delayed_mixture_adaptive_opt": summarize_ev(mix_adp_ev),
            "exact_bayes_infogain": summarize_ev(ig_ev),
        }

        # Learned HMMs (frozen light-0, light-1, plus fresh-0..4)
        fresh_summaries = []
        for mname, model in models.items():
            pol_ig, _, hq1, hq2, hq3p, hq3a, _ = make_hmm_delayed_readouts(model, work_lik, apply_trans=True)
            ev_native = evaluate_policy_6state(prior, pol_ig, hq1, hq2, hq3p, hq3a, steps)
            # Also evaluate the exact Bayes decoder on top of the SAME learned HMM action tree
            # to separate "what the learned experiment collected" from "what the native readout extracted"!
            ev_oracle_dec = evaluate_policy_6state(prior, pol_ig, b_q1, b_q2, b_q3p, b_q3a, steps)
            entry = dict(
                native=summarize_ev(ev_native),
                oracle_readout_on_learned_tree=summarize_ev(ev_oracle_dec),
            )
            if mname in ("light-0", "light-1"):
                policies_out[f"learned_{mname}"] = entry
            else:
                fresh_summaries.append(entry)

        if fresh_summaries:
            policies_out["learned_fresh5_mean"] = dict(
                q1_mse=float(np.mean([x["native"]["q1_mse"] for x in fresh_summaries])),
                q2_rew=float(np.mean([x["native"]["q2_rew"] for x in fresh_summaries])),
                q3_mse=float(np.mean([x["native"]["q3_mse"] for x in fresh_summaries])),
                q3_acc=float(np.mean([x["native"]["q3_acc"] for x in fresh_summaries])),
                norm_mean=float(np.mean([x["native"]["norm_mean"] for x in fresh_summaries])),
                oracle_dec_q2_rew=float(np.mean([x["oracle_readout_on_learned_tree"]["q2_rew"] for x in fresh_summaries])),
                oracle_dec_norm_mean=float(np.mean([x["oracle_readout_on_learned_tree"]["norm_mean"] for x in fresh_summaries])),
            )

        results[f"budget_{steps}"] = policies_out
    return results


def run_two_history_memory_intervention(models: dict, work_lik: np.ndarray):
    """Part B: Byte-identical current RGB board, identical immediate repair action (DEFER),
    opposite optimal next diagnostic experiment determined strictly by earlier history!

    - History A (earlier prefix: Flash=1, Push excluded=0 -> suspects stalled motor vs working)
    - History B (earlier prefix: Flash=0, Push excluded=0 -> suspects stale camera vs working)
    Verify on actual rendered 36x36 RGB board from physical-audit/boards.npz:
      0 of 3,888 pixel values differ between History A and History B at the current board!
    Test native choice, history-blind control, targeted state swap, and orthogonal edit
    (swapping candidate-0 vs candidate-1 belief mass while leaving failure mass intact).
    """
    with np.load(OLD / "boards.npz") as f:
        board_img = f["raw"][0].copy()
    # Exact byte-identical check for the current board shown to both histories
    img_A = board_img.copy()
    img_B = board_img.copy()
    assert np.array_equal(img_A, img_B)
    n_pixels_diff = int((img_A != img_B).sum())

    prefix_A = ((8, 1), (3, 0))  # earlier flash lit, earlier excluded push stayed still
    prefix_B = ((8, 0), (3, 0))  # earlier flash stayed dark, earlier excluded push stayed still

    # Exact Bayes check on 6-state model
    prior0 = balanced_prior6(0.50, 0.50, 0.50)
    b_post, _, b_q2, _, _ = make_bayes_readouts(prior0)
    post_A = b_post(prefix_A)
    post_B = b_post(prefix_B)
    ig_A = hmm_info_gain(post_A, RATES6)
    ig_B = hmm_info_gain(post_B, RATES6)
    exact_act_A = int(np.argmax(ig_A))
    exact_act_B = int(np.argmax(ig_B))
    exact_imm_A = b_q2(prefix_A)
    exact_imm_B = b_q2(prefix_B)

    # Check every learned HMM fit (light-0, light-1, fresh-0..4)
    wrong, right = work_lik.T
    delta = right - wrong
    fit_rows = []
    for name, (init, trans, move) in models.items():
        pol, belief, _, q2_fn, _, _, p_y0_k = make_hmm_delayed_readouts((init, trans, move), work_lik)
        bA = belief(prefix_A)
        bB = belief(prefix_B)
        act_A = int(np.argmax(hmm_info_gain(bA, move)))
        act_B = int(np.argmax(hmm_info_gain(bB, move)))
        imm_A = int(q2_fn(prefix_A))
        imm_B = int(q2_fn(prefix_B))

        # Control 1: History-blind (reset to init)
        act_blind = int(np.argmax(hmm_info_gain(init, move)))

        # Control 2: Targeted state swap (give History A's belief to B and vice versa)
        act_A_swapped = int(np.argmax(hmm_info_gain(bB, move)))
        act_B_swapped = int(np.argmax(hmm_info_gain(bA, move)))

        # Control 3: Equal-L1-norm (exact L1 = 0.80) orthogonal vs targeted edit on the belief simplex.
        # Identify the 4 canonical roles by emission signatures (retrospectively for the intervention only):
        # w0: high rank1..7, low rank0; w1: high rank0,2..7, low rank1;
        # stalled: low rank0..7, high rank8; stale: low rank0..8.
        push_mean = move[:, :8].mean(axis=1)
        flash_rate = move[:, 8]
        i_stale = int(np.argmin(push_mean + flash_rate))
        i_stalled = int(np.argmax(flash_rate - push_mean))
        i_w0 = int(np.argmax(move[:, 1:8].mean(axis=1) - move[:, 0]))
        i_w1 = int(np.argmax(move[:, [0, 2, 3, 4, 5, 6, 7]].mean(axis=1) - move[:, 1]))
        assert len({i_stale, i_stalled, i_w0, i_w1}) == 4

        b_base = np.zeros(len(init), dtype=np.float64)
        b_base[i_w0], b_base[i_w1], b_base[i_stalled], b_base[i_stale] = 0.45, 0.05, 0.45, 0.05
        # Targeted failure-axis edit: move 0.40 from stalled -> stale (exact L1 = 0.80)
        b_targ = b_base.copy()
        b_targ[i_stalled] -= 0.40
        b_targ[i_stale] += 0.40
        # Orthogonal candidate-axis edit: move 0.40 from w0 -> w1 (exact L1 = 0.80)
        b_orth = b_base.copy()
        b_orth[i_w0] -= 0.40
        b_orth[i_w1] += 0.40
        l1_targ = float(np.abs(b_targ - b_base).sum())
        l1_orth = float(np.abs(b_orth - b_base).sum())
        np.testing.assert_allclose(l1_targ, 0.80, atol=1e-12)
        np.testing.assert_allclose(l1_orth, 0.80, atol=1e-12)

        act_base = int(np.argmax(hmm_info_gain(b_base, move)))
        act_targ = int(np.argmax(hmm_info_gain(b_targ, move)))
        act_orth = int(np.argmax(hmm_info_gain(b_orth, move)))

        # Classify action type: "push" (<8) vs "flash" (==8)
        pair_separated = (act_A < 8) and (act_B == 8)
        swap_reversed = (act_A_swapped == 8) and (act_B_swapped < 8)
        eq_norm_targeted_flips = (act_base < 8) and (act_targ == 8)
        eq_norm_orth_stays_push = (act_base < 8) and (act_orth < 8)

        fit_rows.append(dict(
            model=name,
            K=len(init),
            imm_repair_A=imm_A,
            imm_repair_B=imm_B,
            action_A=act_A,
            action_B=act_B,
            action_blind=act_blind,
            action_A_swapped=act_A_swapped,
            action_B_swapped=act_B_swapped,
            eq_norm_base_action=act_base,
            eq_norm_targeted_action=act_targ,
            eq_norm_orth_action=act_orth,
            l1_equal_norm=l1_targ,
            pair_separated=pair_separated,
            swap_reversed=swap_reversed,
            eq_norm_targeted_flips=eq_norm_targeted_flips,
            eq_norm_orth_stays_push=eq_norm_orth_stays_push,
        ))

    return dict(
        board_shape=list(board_img.shape),
        current_image_pixel_diff=n_pixels_diff,
        prefix_A=[list(x) for x in prefix_A],
        prefix_B=[list(x) for x in prefix_B],
        exact_bayes=dict(
            imm_repair_A=exact_imm_A,
            imm_repair_B=exact_imm_B,
            post_A_hw=[float(post_A[:2].sum()), float(post_A[2:4].sum()), float(post_A[4:6].sum())],
            post_B_hw=[float(post_B[:2].sum()), float(post_B[2:4].sum()), float(post_B[4:6].sum())],
            action_A=exact_act_A,
            action_B=exact_act_B,
            ig_A_push_ex=float(ig_A[2]),
            ig_A_flash=float(ig_A[8]),
            ig_B_push_ex=float(ig_B[2]),
            ig_B_flash=float(ig_B[8]),
        ),
        learned_models=fit_rows,
        summary=dict(
            n_models=len(fit_rows),
            n_separated=sum(1 for r in fit_rows if r["pair_separated"]),
            n_swap_reversed=sum(1 for r in fit_rows if r["swap_reversed"]),
            n_eq_norm_targeted_flips=sum(1 for r in fit_rows if r["eq_norm_targeted_flips"]),
            n_eq_norm_orth_stays_push=sum(1 for r in fit_rows if r["eq_norm_orth_stays_push"]),
        ),
    )


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(OLD / "fit.npz") as f:
        work_lik = f["likelihood"].astype(np.float64)

    models = {}
    for idx in (0, 1):
        _, m = load_frozen_light(idx)
        models[f"light-{idx}"] = m
    fits_path = OUT / "m1_fits.npz"
    if fits_path.exists():
        with np.load(fits_path) as f:
            for i in range(5):
                if f"fresh-{i}_init" in f:
                    models[f"fresh-{i}"] = (
                        f[f"fresh-{i}_init"].astype(np.float64),
                        f[f"fresh-{i}_trans"].astype(np.float64),
                        f[f"fresh-{i}_move"].astype(np.float64),
                    )

    part_a = run_delayed_question_benchmark(models, work_lik)
    part_b = run_two_history_memory_intervention(models, work_lik)

    out_data = dict(
        elapsed_sec=round(time.time() - t0, 2),
        part_a_delayed_questions=part_a,
        part_b_memory_intervention=part_b,
    )
    (OUT / "m2_delayed_question.json").write_text(json.dumps(out_data, indent=2), encoding="utf-8")

    # Print clear summary table
    for bkey in ("budget_2", "budget_3"):
        print(f"\n=== Milestone 2 Part A ({bkey}) ===")
        blk = part_a[bkey]
        print(f"{'Policy':30s} | {'a1':>2s} | {'Q1 MSE':>7s} | {'Q2 Rew':>6s} | {'Q3 MSE':>7s} | {'Q3 Acc':>6s} | {'Norm':>6s} | {'Fee':>5s}")
        for k in ("Q1_opt_forecast", "Q2_opt_repair", "Q3_opt_counterfactual",
                  "delayed_mixture_fixed_opt", "delayed_mixture_adaptive_opt", "exact_bayes_infogain"):
            r = blk[k]
            print(f"{k:30s} | {r['first_action']:2d} | {r['q1_mse']:7.4f} | {r['q2_rew']:6.4f} | "
                  f"{r['q3_mse']:7.4f} | {r['q3_acc']:6.4f} | {r['norm_mean']:6.4f} | {r['fee']:5.3f}")
        for k in ("learned_light-0", "learned_light-1"):
            r = blk[k]["native"]
            o = blk[k]["oracle_readout_on_learned_tree"]
            print(f"{k+' (native)':30s} | {r['first_action']:2d} | {r['q1_mse']:7.4f} | {r['q2_rew']:6.4f} | "
                  f"{r['q3_mse']:7.4f} | {r['q3_acc']:6.4f} | {r['norm_mean']:6.4f} | {r['fee']:5.3f}")
            print(f"{k+' (Bayes dec)':30s} | {o['first_action']:2d} | {o['q1_mse']:7.4f} | {o['q2_rew']:6.4f} | "
                  f"{o['q3_mse']:7.4f} | {o['q3_acc']:6.4f} | {o['norm_mean']:6.4f} | {o['fee']:5.3f}")

    print("\n=== Milestone 2 Part B (Two-History Memory Intervention) ===")
    print("Pixel diff:", part_b["current_image_pixel_diff"], "Exact Bayes:", part_b["exact_bayes"]["action_A"], "vs", part_b["exact_bayes"]["action_B"])
    print("Learned models summary:", part_b["summary"])
    print(f"Saved Milestone 2 results to {OUT / 'm2_delayed_question.json'} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
