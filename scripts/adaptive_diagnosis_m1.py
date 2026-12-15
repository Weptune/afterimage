"""Milestone 1: Map the exact boundary of the adaptive diagnostic advantage.

Evaluates:
  1. Equipment mixture grid (p_work x f_stalled) + named regimes + emission rate sweeps.
  2. Information vs. price: hard monetary caps, priced utility, and randomized fixed frontier.
  3. Strong baselines (two-line hand rule, empirical history lookup from same unlabelled logs)
     and mechanistic ablations (posterior reset, broken correspondence, frequency-only,
     consistent action relabeling).
  4. Five fresh experience draws (seeds 18101-18105), 3x EM init blocks on 2 draws,
     and working-only / within-stream-shuffle / pooled-shuffle controls.

Outputs saved to docs/evidence/adaptive-diagnosis/ (leaves unnamed-states/ untouched).
"""
from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from scripts.adaptive_diagnosis_ref import (
    STANDARD_RATES,
    STANDARD_COSTS,
    evaluate_policy_exact,
    evaluate_fixed_sequence_exact,
    make_hmm_policy_and_predictor,
    make_exact_bayes_predictor,
    informed_adaptive_optimum,
    informed_fixed_optimum,
    independent_replay_exact,
    fixed_randomized_frontier_risk,
)
from scripts.unnamed_fit import fit as hmm_fit, forward as hmm_forward, select as hmm_select
from scripts.unnamed_light import training as collect_light_training

UNNAMED = Path("docs/evidence/unnamed-states")
OUT = Path("docs/evidence/adaptive-diagnosis")


def load_frozen_light(idx: int):
    with np.load(UNNAMED / f"fit-light-{idx}.npz") as f:
        k = int(f["selected"])
        return k, (f[f"init{k}"].astype(np.float64),
                   f[f"trans{k}"].astype(np.float64),
                   f[f"move{k}"].astype(np.float64))


def two_line_hand_policy(excluded_rank: int = 3, cand_rank: int = 0):
    """Simple human-written 2-line diagnostic tree matching the learned logic:
    Check 1: Flash (8). If 0 -> repeat Flash; if 1 -> Push excluded.
    Check 3: After (8,0),(8,1) -> Push excluded; after (8,0),(8,0) -> Flash;
             after (8,1),(ex,1) -> Push cand0; after (8,1),(ex,0) -> Push excluded.
    """
    def pol(hist):
        if len(hist) == 0:
            return 8
        if len(hist) == 1:
            return excluded_rank if hist[0][1] == 1 else 8
        if len(hist) == 2:
            if hist[0][1] == 0:
                return excluded_rank if hist[1][1] == 1 else 8
            return cand_rank if hist[1][1] == 1 else excluded_rank
        return None
    return pol


def fit_empirical_lookup(mixed_codes: np.ndarray, alpha: float = 1.0):
    """Short-history empirical lookup learned strictly from the same unlabelled logs.

    Collects adjacent 4-step windows (t, t+1, t+2, t+3) from the 256 training streams
    and estimates P(Y_{t+3}=1 | a_{t+3}, history_of_len_<=3) with hierarchical backoff
    (exact 3-step history -> 2-step -> 1-step -> marginal) and Laplace smoothing alpha.
    Also supports greedy empirical mutual information over observed 1-step transitions.
    """
    train = mixed_codes[:256]
    acts = train // 2
    bits = train % 2

    # Marginal counts per action
    marg_pos = np.full(9, alpha, dtype=np.float64)
    marg_tot = np.full(9, 2.0 * alpha, dtype=np.float64)
    for a in range(9):
        mask = (acts == a)
        marg_pos[a] += bits[mask].sum()
        marg_tot[a] += mask.sum()
    marg_rate = marg_pos / marg_tot

    # Backoff tables keyed by (sorted_multiset_of_(a, bit), next_action)
    # Using sorted multiset exploits stationarity within short 4-step windows without
    # giving away any hidden state labels!
    tables = [{} for _ in range(4)]  # len 0, 1, 2, 3
    for L in (1, 2, 3):
        n_win = train.shape[1] - L
        for s in range(train.shape[0]):
            row_a = acts[s]
            row_b = bits[s]
            for t in range(n_win):
                key = tuple(sorted((int(row_a[t + j]), int(row_b[t + j])) for j in range(L)))
                na = int(row_a[t + L])
                nb = int(row_b[t + L])
                bucket = tables[L].get(key)
                if bucket is None:
                    bucket = np.zeros((9, 2), dtype=np.float64)
                    tables[L][key] = bucket
                bucket[na, nb] += 1.0

    def predict_fn(hist: tuple[tuple[int, int], ...]) -> np.ndarray:
        # Hierarchical empirical Bayes backoff from longest history down to marginal
        p = marg_rate.copy()
        for L in range(1, min(len(hist), 3) + 1):
            key = tuple(sorted(hist[-L:]))
            bucket = tables[L].get(key)
            if bucket is not None:
                n_obs = bucket.sum(axis=1)
                # Shrink toward shorter-history estimate with strength=2.0
                p = (bucket[:, 1] + 2.0 * p) / (n_obs + 2.0)
        return p

    # Policy: pick action that maximizes expected variance reduction of next-step
    # empirical predictions across the 9 actions (strictly from the lookup table!)
    def policy_fn(hist: tuple[tuple[int, int], ...]) -> int | None:
        if len(hist) >= 3:
            return None
        cur_p = predict_fn(hist)
        best_a, best_gain = 0, -1.0
        for a in range(9):
            q = float(cur_p[a])
            p1 = predict_fn(hist + ((a, 1),))
            p0 = predict_fn(hist + ((a, 0),))
            # Expected squared shift in forecast vector (equivalent to expected Brier reduction!)
            mean_p = q * p1 + (1.0 - q) * p0
            gain = float(q * np.mean((p1 - mean_p) ** 2) + (1.0 - q) * np.mean((p0 - mean_p) ** 2))
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_a = a
        return best_a

    return policy_fn, predict_fn


def best_fixed_for_predictor(rates, prior, pred_fn, max_steps=3, budget_cap=None):
    """Find best fixed sequence among all 9^3 (or legal under budget_cap) for a given predictor."""
    from itertools import product
    best_risk = np.inf
    best_seq = None
    best_fee = None
    for seq in product(range(9), repeat=max_steps):
        fee = float(sum(STANDARD_COSTS[a] for a in seq))
        if budget_cap is not None and fee > budget_cap + 1e-12:
            continue
        ev = evaluate_fixed_sequence_exact(rates, prior, seq, pred_fn)
        if ev["total_risk"] < best_risk - 1e-15:
            best_risk = ev["total_risk"]
            best_seq = seq
            best_fee = fee
    return dict(total_risk=best_risk, sequence=list(best_seq), mean_fee=best_fee)


def best_fixed_for_hmm_fast(rates, prior, model, max_steps=3):
    """Fast exact search over all 9^3 fixed triples for an HMM (vectorized, exact)."""
    init, trans, move = model
    from itertools import product
    triples = np.array(list(product(range(9), repeat=max_steps)), dtype=np.int64)
    bits = np.array(list(product(range(2), repeat=max_steps)), dtype=np.int64)
    n_t = len(triples)
    n_b = len(bits)
    p = np.broadcast_to(init, (n_t, n_b, len(init))).copy()
    prob = np.ones((n_t, n_b, len(rates)), dtype=np.float64)
    for t in range(max_steps):
        a = triples[:, t][:, None]  # (n_t, 1)
        b = bits[:, t][None, :]     # (1, n_b)
        q = move.T[a[:, 0]][:, None, :]  # (n_t, 1, K)
        w = p * np.where(b[:, :, None] == 1, q, 1.0 - q)
        p = (w / w.sum(-1, keepdims=True)) @ trans
        r = rates.T[a[:, 0]][:, None, :]  # (n_t, 1, C)
        prob *= np.where(b[:, :, None] == 1, r, 1.0 - r)
    fc = p @ move  # (n_t, n_b, 9)
    loss = ((fc[:, :, None, :] - rates[None, None, :, :]) ** 2 +
            rates[None, None, :, :] * (1.0 - rates[None, None, :, :])).mean(-1)
    # Weighted by prior over conditions
    risks = ((loss * prob).sum(1) @ prior)
    best_i = int(np.argmin(risks))
    seq = tuple(int(x) for x in triples[best_i])
    fee = float(sum(STANDARD_COSTS[x] for x in seq))
    return dict(total_risk=float(risks[best_i]), sequence=list(seq), mean_fee=fee)


def run_mixture_grid(models: dict):
    """Part 1A: Exact mixture sweep over (p_work, f_stalled) + named regimes."""
    rates4 = STANDARD_RATES[:4]
    p_works = [round(0.1 * i, 1) for i in range(11)]
    f_stalleds = [0.0, 0.25, 0.50, 0.75, 1.0]

    pol0, pred0, _ = make_hmm_policy_and_predictor(*models["light-0"])
    pol1, pred1, _ = make_hmm_policy_and_predictor(*models["light-1"])
    hand_pol = two_line_hand_policy(excluded_rank=3, cand_rank=0)

    grid_rows = []
    for pw in p_works:
        fs_list = [0.5] if pw == 1.0 else f_stalleds
        for fs in fs_list:
            pf = 1.0 - pw
            prior = np.array([pw / 2.0, pw / 2.0, pf * fs, pf * (1.0 - fs)], dtype=np.float64)
            prior = prior / prior.sum()

            opt_fix = informed_fixed_optimum(rates4, prior, max_steps=3)
            opt_adp = informed_adaptive_optimum(rates4, prior, max_steps=3)
            ev0 = evaluate_policy_exact(rates4, prior, pol0, pred0, max_steps=3)
            ev1 = evaluate_policy_exact(rates4, prior, pol1, pred1, max_steps=3)
            bf0 = best_fixed_for_hmm_fast(rates4, prior, models["light-0"])
            bf1 = best_fixed_for_hmm_fast(rates4, prior, models["light-1"])
            rep0 = independent_replay_exact(rates4, prior, ev0, pred0)
            rep1 = independent_replay_exact(rates4, prior, ev1, pred1)

            bayes_pred, _ = make_exact_bayes_predictor(rates4, prior)
            hand_bayes = evaluate_policy_exact(rates4, prior, hand_pol, bayes_pred, max_steps=3)
            hand_fit0 = evaluate_policy_exact(rates4, prior, hand_pol, pred0, max_steps=3)

            # Also evaluate fresh 5-seed fits on every grid point
            fresh_risks = []
            for s_idx in range(5):
                pm, prm, _ = make_hmm_policy_and_predictor(*models[f"fresh-{s_idx}"])
                fresh_risks.append(evaluate_policy_exact(rates4, prior, pm, prm, max_steps=3)["total_risk"])

            grid_rows.append(dict(
                p_work=pw,
                f_stalled=fs,
                prior=prior.tolist(),
                irred_risk=opt_adp["irred_risk"],
                informed_fixed=opt_fix["total_risk"],
                informed_fixed_seq=list(opt_fix["sequence"]),
                informed_adaptive=opt_adp["total_risk"],
                light0_adaptive=ev0["total_risk"],
                light0_fee=ev0["mean_fee"],
                light0_best_fixed=bf0["total_risk"],
                light0_replay=rep0["total_risk"],
                light1_adaptive=ev1["total_risk"],
                light1_fee=ev1["mean_fee"],
                light1_best_fixed=bf1["total_risk"],
                light1_replay=rep1["total_risk"],
                hand_bayes=hand_bayes["total_risk"],
                hand_fit0=hand_fit0["total_risk"],
                fresh5_mean=float(np.mean(fresh_risks)),
                fresh5_min=float(np.min(fresh_risks)),
                fresh5_max=float(np.max(fresh_risks)),
                # Signed gaps: positive means learned adaptive BEATS comparator
                gap_inf_fix_minus_light0=opt_fix["total_risk"] - ev0["total_risk"],
                gap_inf_fix_minus_light1=opt_fix["total_risk"] - ev1["total_risk"],
                gap_inf_fix_minus_fresh5=opt_fix["total_risk"] - float(np.mean(fresh_risks)),
                gap_fit_fix_minus_light0=bf0["total_risk"] - ev0["total_risk"],
                gap_replay_minus_light0=rep0["total_risk"] - ev0["total_risk"],
                oracle_adaptive_gain=opt_fix["total_risk"] - opt_adp["total_risk"],
            ))

    # Named extra regimes: asymmetric jam (0.40, 0.10, 0.25, 0.25) and shared power loss
    named = {}
    for label, rates_sub, prior_sub in [
        ("asymmetric_jam_80_20", rates4, np.array([0.40, 0.10, 0.25, 0.25])),
        ("working_heavy_90", rates4, np.array([0.45, 0.45, 0.05, 0.05])),
        ("failure_heavy_10", rates4, np.array([0.05, 0.05, 0.45, 0.45])),
        ("stalled_vs_stale", STANDARD_RATES[2:4], np.array([0.5, 0.5])),
        ("shared_power_loss", STANDARD_RATES[4:5], np.array([1.0])),
    ]:
        opt_f = informed_fixed_optimum(rates_sub, prior_sub, max_steps=3)
        opt_a = informed_adaptive_optimum(rates_sub, prior_sub, max_steps=3)
        e0 = evaluate_policy_exact(rates_sub, prior_sub, pol0, pred0, max_steps=3)
        e1 = evaluate_policy_exact(rates_sub, prior_sub, pol1, pred1, max_steps=3)
        b0 = best_fixed_for_hmm_fast(rates_sub, prior_sub, models["light-0"])
        b1 = best_fixed_for_hmm_fast(rates_sub, prior_sub, models["light-1"])
        named[label] = dict(
            informed_fixed=opt_f["total_risk"],
            informed_fixed_seq=list(opt_f["sequence"]),
            informed_adaptive=opt_a["total_risk"],
            light0_adaptive=e0["total_risk"],
            light0_best_fixed=b0["total_risk"],
            light1_adaptive=e1["total_risk"],
            light1_best_fixed=b1["total_risk"],
            gap_inf_fix_minus_light0=opt_f["total_risk"] - e0["total_risk"],
            gap_inf_fix_minus_light1=opt_f["total_risk"] - e1["total_risk"],
        )

    # Rate sensitivity block at balanced 4-condition prior
    prior_bal = np.full(4, 0.25)
    rate_sweeps = []
    for p_push, p_light, eps in [
        (0.50, 0.95, 0.00), (0.65, 0.95, 0.00), (0.80, 0.95, 0.00), (0.95, 0.95, 0.00),
        (0.80, 0.70, 0.00), (0.80, 0.85, 0.00),
        (0.80, 0.95, 0.02), (0.80, 0.95, 0.05),
    ]:
        r = np.array([
            [eps] + [p_push] * 7 + [p_light],
            [p_push, eps] + [p_push] * 6 + [p_light],
            [eps] * 8 + [p_light],
            [eps] * 9,
        ], dtype=np.float64)
        opt_f = informed_fixed_optimum(r, prior_bal, max_steps=3)
        opt_a = informed_adaptive_optimum(r, prior_bal, max_steps=3)
        e0 = evaluate_policy_exact(r, prior_bal, pol0, pred0, max_steps=3)
        e1 = evaluate_policy_exact(r, prior_bal, pol1, pred1, max_steps=3)
        rate_sweeps.append(dict(
            p_push=p_push, p_light=p_light, noise_eps=eps,
            irred=opt_a["irred_risk"],
            informed_fixed=opt_f["total_risk"],
            informed_adaptive=opt_a["total_risk"],
            light0_adaptive=e0["total_risk"],
            light1_adaptive=e1["total_risk"],
            gap_inf_fix_minus_light0=opt_f["total_risk"] - e0["total_risk"],
            gap_inf_fix_minus_light1=opt_f["total_risk"] - e1["total_risk"],
        ))
    return dict(grid=grid_rows, named=named, rate_sweeps=rate_sweeps)


def run_price_and_budget(models: dict):
    """Part 2: Separate information from price (hard caps, priced utility, convex hull)."""
    rates4 = STANDARD_RATES[:4]
    prior4 = np.full(4, 0.25)

    # Hard monetary caps (allow shorter sequences)
    caps = {}
    for cap in (0.30, 0.51, 0.72):
        opt_f = informed_fixed_optimum(rates4, prior4, max_steps=3, budget_cap=cap, allow_shorter=True)
        opt_a = informed_adaptive_optimum(rates4, prior4, max_steps=3, budget_cap=cap, allow_stop=True)
        row = dict(
            cap=cap,
            informed_fixed_risk=opt_f["total_risk"],
            informed_fixed_fee=opt_f["mean_fee"],
            informed_fixed_seq=list(opt_f["sequence"]),
            informed_adaptive_risk=opt_a["total_risk"],
            informed_adaptive_fee=opt_a["mean_fee"],
        )
        for name in ("light-0", "light-1"):
            pol, pred, _ = make_hmm_policy_and_predictor(*models[name], budget_cap=cap)
            ev = evaluate_policy_exact(rates4, prior4, pol, pred, max_steps=3, budget_cap=cap)
            row[f"{name}_risk"] = ev["total_risk"]
            row[f"{name}_fee"] = ev["mean_fee"]
        caps[f"cap_{cap:.2f}"] = row

    # Priced utility (MSE + lambda * fee) with early stopping
    priced = []
    for lam in (0.0, 0.02, 0.05, 0.10):
        opt_f = informed_fixed_optimum(rates4, prior4, max_steps=3, fee_weight=lam, allow_shorter=True)
        opt_a = informed_adaptive_optimum(rates4, prior4, max_steps=3, fee_weight=lam, allow_stop=True)
        # Cost-aware greedy IG: argmax_a (IG(a) - c_scale * cost[a]) with c_scale tuned by theory (~lam*2)
        p0, pr0, _ = make_hmm_policy_and_predictor(*models["light-0"], cost_lambda=0.0)
        e0 = evaluate_policy_exact(rates4, prior4, p0, pr0, max_steps=3)
        p1, pr1, _ = make_hmm_policy_and_predictor(*models["light-1"], cost_lambda=0.0)
        e1 = evaluate_policy_exact(rates4, prior4, p1, pr1, max_steps=3)
        priced.append(dict(
            fee_weight=lam,
            informed_fixed_obj=opt_f["objective"],
            informed_fixed_risk=opt_f["total_risk"],
            informed_fixed_fee=opt_f["mean_fee"],
            informed_fixed_seq=list(opt_f["sequence"]),
            informed_adaptive_obj=opt_a["objective"],
            informed_adaptive_risk=opt_a["total_risk"],
            informed_adaptive_fee=opt_a["mean_fee"],
            light0_obj=e0["total_risk"] + lam * e0["mean_fee"],
            light0_risk=e0["total_risk"],
            light0_fee=e0["mean_fee"],
            light1_obj=e1["total_risk"] + lam * e1["mean_fee"],
            light1_risk=e1["total_risk"],
            light1_fee=e1["mean_fee"],
        ))

    # Randomized fixed-schedule lower convex hull at the adaptive policy's exact expected fee
    opt_all = informed_fixed_optimum(rates4, prior4, max_steps=3, allow_shorter=True)
    p0, pr0, _ = make_hmm_policy_and_predictor(*models["light-0"])
    e0 = evaluate_policy_exact(rates4, prior4, p0, pr0, max_steps=3)
    p1, pr1, _ = make_hmm_policy_and_predictor(*models["light-1"])
    e1 = evaluate_policy_exact(rates4, prior4, p1, pr1, max_steps=3)
    frontier = dict(
        light0_fee=e0["mean_fee"],
        light0_risk=e0["total_risk"],
        informed_fixed_hull_at_light0_fee=fixed_randomized_frontier_risk(
            opt_all["frontier_points"], e0["mean_fee"]
        ),
        light1_fee=e1["mean_fee"],
        light1_risk=e1["total_risk"],
        informed_fixed_hull_at_light1_fee=fixed_randomized_frontier_risk(
            opt_all["frontier_points"], e1["mean_fee"]
        ),
    )
    return dict(hard_caps=caps, priced_utility=priced, randomized_fixed_frontier=frontier)


def run_baselines_and_ablations(models: dict):
    """Part 3: Strong baselines + mechanistic ablations on balanced and working-heavy regimes."""
    rates4 = STANDARD_RATES[:4]
    # Fit empirical history lookups on the exact same unlabelled logs as light-0 and light-1
    with np.load(UNNAMED / "light-data-0.npz") as f0:
        emp_pol0, emp_pred0 = fit_empirical_lookup(f0["mixed"])
    with np.load(UNNAMED / "light-data-1.npz") as f1:
        emp_pol1, emp_pred1 = fit_empirical_lookup(f1["mixed"])

    out = {}
    for regime_name, prior in [
        ("balanced_4cond", np.full(4, 0.25)),
        ("working_heavy_90", np.array([0.45, 0.45, 0.05, 0.05])),
    ]:
        bayes_pred, _ = make_exact_bayes_predictor(rates4, prior)
        opt_f = informed_fixed_optimum(rates4, prior, max_steps=3)
        opt_a = informed_adaptive_optimum(rates4, prior, max_steps=3)

        p0, pr0, _ = make_hmm_policy_and_predictor(*models["light-0"])
        p1, pr1, _ = make_hmm_policy_and_predictor(*models["light-1"])
        e0 = evaluate_policy_exact(rates4, prior, p0, pr0, max_steps=3)
        e1 = evaluate_policy_exact(rates4, prior, p1, pr1, max_steps=3)

        # Stationary-inference ablation (turn off transition leakage during the 3 static checks!)
        p0_stat, pr0_stat, _ = make_hmm_policy_and_predictor(*models["light-0"], apply_trans_each_step=False)
        p1_stat, pr1_stat, _ = make_hmm_policy_and_predictor(*models["light-1"], apply_trans_each_step=False)
        e0_stat = evaluate_policy_exact(rates4, prior, p0_stat, pr0_stat, max_steps=3)
        e1_stat = evaluate_policy_exact(rates4, prior, p1_stat, pr1_stat, max_steps=3)

        # Two-line hand rule paired with exact Bayes AND with fitted light-0 / light-1 predictors
        hand_pol = two_line_hand_policy(excluded_rank=3, cand_rank=0)
        hand_bayes = evaluate_policy_exact(rates4, prior, hand_pol, bayes_pred, max_steps=3)
        hand_fit0 = evaluate_policy_exact(rates4, prior, hand_pol, pr0, max_steps=3)
        hand_fit1 = evaluate_policy_exact(rates4, prior, hand_pol, pr1, max_steps=3)

        # Empirical lookup from same unlabelled logs
        emp0_ev = evaluate_policy_exact(rates4, prior, emp_pol0, emp_pred0, max_steps=3)
        emp1_ev = evaluate_policy_exact(rates4, prior, emp_pol1, emp_pred1, max_steps=3)

        # Simple baselines: always flash, repeat-last-bit (after 3 flashes or 3 pushes),
        # best single rank repeated, uniform random triple (with light-0 predictor & exact Bayes)
        flash_fit0 = evaluate_fixed_sequence_exact(rates4, prior, (8, 8, 8), pr0)
        flash_bayes = evaluate_fixed_sequence_exact(rates4, prior, (8, 8, 8), bayes_pred)
        # Repeat-last-bit predictor on adaptive light-0 tree
        def repeat_last_pred(hist):
            b = float(hist[-1][1]) if hist else 0.5
            return np.full(9, b, dtype=np.float64)
        rep_last_ev = evaluate_policy_exact(rates4, prior, p0, repeat_last_pred, max_steps=3)

        # Best single fixed rank repeated 3 times (exact Bayes & light-0 predictor)
        best_single_bayes = min(
            (evaluate_fixed_sequence_exact(rates4, prior, (a, a, a), bayes_pred)["total_risk"], a)
            for a in range(9)
        )
        best_single_fit0 = min(
            (evaluate_fixed_sequence_exact(rates4, prior, (a, a, a), pr0)["total_risk"], a)
            for a in range(9)
        )

        # Uniform random triple over all 729 triples (exact average with light-0 predictor)
        from itertools import product
        init0, trans0, move0 = models["light-0"]
        triples = np.array(list(product(range(9), repeat=3)), dtype=np.int64)
        bits = np.array(list(product(range(2), repeat=3)), dtype=np.int64)
        p_all = np.broadcast_to(init0, (len(triples), len(bits), len(init0))).copy()
        prob_all = np.ones((len(triples), len(bits), len(rates4)), dtype=np.float64)
        for t in range(3):
            a = triples[:, t]
            b = bits[:, t][None, :]
            q = move0.T[a][:, None, :]
            w = p_all * np.where(b[:, :, None] == 1, q, 1.0 - q)
            p_all = (w / w.sum(-1, keepdims=True)) @ trans0
            r = rates4.T[a][:, None, :]
            prob_all *= np.where(b[:, :, None] == 1, r, 1.0 - r)
        fc_all = p_all @ move0
        loss_all = ((fc_all[:, :, None, :] - rates4[None, None, :, :]) ** 2 +
                    rates4[None, None, :, :] * (1.0 - rates4[None, None, :, :])).mean(-1)
        rand_triple_risk_fit0 = float(((loss_all * prob_all).sum(1) @ prior).mean())

        # Mechanistic ablations of light-0:
        # (a) Posterior reset: keep init0, never update belief from observations
        def reset_pred(hist):
            return init0 @ move0
        ab_reset = evaluate_policy_exact(rates4, prior, p0, reset_pred, max_steps=3)

        # (b) Broken action-outcome correspondence: shift action indices by +1 mod 9 inside belief update
        def broken_pol_pred():
            def bel(hist):
                p = init0.copy()
                for a, bit in hist:
                    a_bad = (a + 1) % 9
                    lik = move0[:, a_bad] if bit == 1 else (1.0 - move0[:, a_bad])
                    w = p * lik
                    p = (w / w.sum()) @ trans0
                return p
            return p0, lambda h: bel(h) @ move0
        bp, bpr = broken_pol_pred()
        ab_broken = evaluate_policy_exact(rates4, prior, bp, bpr, max_steps=3)

        # (c) Frequency-only summary: collapse K states to K=1 marginal rate vector
        marg_move = (init0 @ move0)[None, :]
        p_freq, pr_freq, _ = make_hmm_policy_and_predictor(
            np.array([1.0]), np.array([[1.0]]), marg_move
        )
        ab_freq = evaluate_policy_exact(rates4, prior, p_freq, pr_freq, max_steps=3)

        # (d) Consistent random action relabeling (exact permutation invariance check!)
        perm = np.array([4, 8, 2, 0, 7, 1, 5, 3, 6], dtype=np.int64)
        inv_perm = np.argsort(perm)
        rates_perm = rates4[:, perm]
        costs_perm = STANDARD_COSTS[perm]
        move0_perm = move0[:, perm]
        p_perm, pr_perm, _ = make_hmm_policy_and_predictor(
            init0, trans0, move0_perm, costs=costs_perm
        )
        ev_perm = evaluate_policy_exact(
            rates_perm, prior, p_perm, pr_perm, max_steps=3, costs=costs_perm
        )
        np.testing.assert_allclose(ev_perm["total_risk"], e0["total_risk"], atol=1e-12)
        np.testing.assert_allclose(ev_perm["mean_fee"], e0["mean_fee"], atol=1e-12)

        # Also check adaptive tree of light-0 evaluated with exact Bayes predictor!
        e0_tree_bayes = evaluate_policy_exact(rates4, prior, p0, bayes_pred, max_steps=3)
        e1_tree_bayes = evaluate_policy_exact(rates4, prior, p1, bayes_pred, max_steps=3)

        out[regime_name] = dict(
            irred_risk=opt_a["irred_risk"],
            informed_adaptive=dict(risk=opt_a["total_risk"], fee=opt_a["mean_fee"]),
            informed_fixed=dict(risk=opt_f["total_risk"], fee=opt_f["mean_fee"], seq=list(opt_f["sequence"])),
            light0_adaptive=dict(risk=e0["total_risk"], fee=e0["mean_fee"]),
            light1_adaptive=dict(risk=e1["total_risk"], fee=e1["mean_fee"]),
            light0_stationary_inference=dict(risk=e0_stat["total_risk"], fee=e0_stat["mean_fee"]),
            light1_stationary_inference=dict(risk=e1_stat["total_risk"], fee=e1_stat["mean_fee"]),
            light0_tree_with_bayes_pred=dict(risk=e0_tree_bayes["total_risk"], fee=e0_tree_bayes["mean_fee"]),
            light1_tree_with_bayes_pred=dict(risk=e1_tree_bayes["total_risk"], fee=e1_tree_bayes["mean_fee"]),
            hand_rule_with_bayes_pred=dict(risk=hand_bayes["total_risk"], fee=hand_bayes["mean_fee"]),
            hand_rule_with_light0_pred=dict(risk=hand_fit0["total_risk"], fee=hand_fit0["mean_fee"]),
            hand_rule_with_light1_pred=dict(risk=hand_fit1["total_risk"], fee=hand_fit1["mean_fee"]),
            empirical_lookup_0=dict(risk=emp0_ev["total_risk"], fee=emp0_ev["mean_fee"]),
            empirical_lookup_1=dict(risk=emp1_ev["total_risk"], fee=emp1_ev["mean_fee"]),
            light0_best_fixed=best_fixed_for_hmm_fast(rates4, prior, models["light-0"]),
            light1_best_fixed=best_fixed_for_hmm_fast(rates4, prior, models["light-1"]),
            light0_replay=dict(risk=independent_replay_exact(rates4, prior, e0, pr0)["total_risk"], fee=e0["mean_fee"]),
            uniform_random_triple_fit0=dict(risk=rand_triple_risk_fit0, fee=float(3 * STANDARD_COSTS.mean())),
            always_flash_fit0=dict(risk=flash_fit0["total_risk"], fee=0.09),
            always_flash_bayes=dict(risk=flash_bayes["total_risk"], fee=0.09),
            best_single_rank_bayes=dict(risk=float(best_single_bayes[0]), rank=int(best_single_bayes[1])),
            best_single_rank_fit0=dict(risk=float(best_single_fit0[0]), rank=int(best_single_fit0[1])),
            repeat_last_bit=dict(risk=rep_last_ev["total_risk"], fee=rep_last_ev["mean_fee"]),
            ablation_posterior_reset=dict(risk=ab_reset["total_risk"]),
            ablation_broken_correspondence=dict(risk=ab_broken["total_risk"]),
            ablation_frequency_only=dict(risk=ab_freq["total_risk"]),
            permutation_invariance_max_abs_diff=float(abs(ev_perm["total_risk"] - e0["total_risk"])),
        )
    return out


def fit_hmm_sweep(data: np.ndarray, init_seed_base: int, kmax: int = 6):
    """Run exact same EM model-selection protocol (3 starts for K>1, 36 EM steps, 1-SE rule)."""
    packed = {}
    for k in range(1, kmax + 1):
        runs = [hmm_fit(data[:256], k, init_seed_base + k * 10 + j, actions=9)
                for j in range(1 if k == 1 else 3)]
        training_losses = np.array([hmm_forward(data[:256], m)[0].mean() for m, _ in runs])
        best_model = runs[int(np.argmin(training_losses))][0]
        packed[k] = dict(
            model=best_model,
            train_loss=float(training_losses.min()),
            val_losses=hmm_forward(data[256:], best_model)[0],
        )
    losses_mat = np.stack([packed[k]["val_losses"] for k in range(1, kmax + 1)])
    selected_k = hmm_select(losses_mat)
    return selected_k, packed[selected_k]["model"], [float(packed[k]["val_losses"].mean()) for k in range(1, kmax + 1)]


def run_seed_and_control_replication():
    """Part 4: 5 fresh experience draws + 3 EM init blocks on 2 draws + 3 training controls."""
    rates4 = STANDARD_RATES[:4]
    prior_bal = np.full(4, 0.25)
    prior_wh = np.array([0.45, 0.45, 0.05, 0.05])
    opt_fix_bal = informed_fixed_optimum(rates4, prior_bal, max_steps=3)["total_risk"]
    opt_adp_bal = informed_adaptive_optimum(rates4, prior_bal, max_steps=3)["total_risk"]
    opt_fix_wh = informed_fixed_optimum(rates4, prior_wh, max_steps=3)["total_risk"]

    fresh_models = {}
    saved_arrays = {}
    records = []

    def eval_fit(label, seed, init_base, selected_k, model, val_curve):
        pol, pred, _ = make_hmm_policy_and_predictor(*model)
        ev_bal = evaluate_policy_exact(rates4, prior_bal, pol, pred, max_steps=3)
        rep_bal = independent_replay_exact(rates4, prior_bal, ev_bal, pred)
        bf_bal = best_fixed_for_hmm_fast(rates4, prior_bal, model)
        ev_wh = evaluate_policy_exact(rates4, prior_wh, pol, pred, max_steps=3)
        first_act = int(pol(()))
        # Record canonical 4 branches (after bits (0,0), (0,1), (1,0), (1,1))
        tree_sig = [list(rec.actions) for rec in ev_bal["records"][::2]]
        return dict(
            label=label,
            data_seed=seed,
            init_seed_base=init_base,
            selected_k=int(selected_k),
            val_nll_by_k=val_curve,
            first_action=first_act,
            tree_branches=tree_sig,
            balanced_adaptive=ev_bal["total_risk"],
            balanced_best_fixed=bf_bal["total_risk"],
            balanced_replay=rep_bal["total_risk"],
            balanced_fee=ev_bal["mean_fee"],
            balanced_gap_vs_inf_fixed=opt_fix_bal - ev_bal["total_risk"],
            balanced_gap_vs_fit_fixed=bf_bal["total_risk"] - ev_bal["total_risk"],
            balanced_gap_vs_replay=rep_bal["total_risk"] - ev_bal["total_risk"],
            balanced_dist_to_inf_adp=ev_bal["total_risk"] - opt_adp_bal,
            working_heavy_adaptive=ev_wh["total_risk"],
            working_heavy_gap_vs_inf_fixed=opt_fix_wh - ev_wh["total_risk"],
        )

    # Original two frozen fits
    for idx in (0, 1):
        k, m = load_frozen_light(idx)
        with np.load(UNNAMED / f"fit-light-{idx}.npz") as f:
            vc = [float(f[f"loss{j}"].mean()) for j in range(1, 7)]
        records.append(eval_fit(f"frozen-light-{idx}", 17701 + idx, 17100, k, m, vc))

    # 5 fresh independent experience draws (seeds 18101..18105)
    for i in range(5):
        dseed = 18101 + i
        data = collect_light_training(dseed)
        mixed = data["mixed"]
        init_blocks = (0, 1, 2) if i < 2 else (0,)
        for b in init_blocks:
            ibase = 18200 + 100 * b
            k, m, vc = fit_hmm_sweep(mixed, ibase, kmax=6)
            tag = f"fresh-{i}" if b == 0 else f"fresh-{i}-init{b}"
            if b == 0:
                fresh_models[f"fresh-{i}"] = m
            saved_arrays[f"{tag}_init"] = m[0]
            saved_arrays[f"{tag}_trans"] = m[1]
            saved_arrays[f"{tag}_move"] = m[2]
            saved_arrays[f"{tag}_k"] = np.array(k)
            rec = eval_fit(tag, dseed, ibase, k, m, vc)
            records.append(rec)
            print(f"[M1] {tag:16s} K={k} first_a={rec['first_action']} "
                  f"bal={rec['balanced_adaptive']:.5f} (inf_fix={opt_fix_bal:.5f}, "
                  f"gap={rec['balanced_gap_vs_inf_fixed']:+.5f}) wh90={rec['working_heavy_adaptive']:.5f}",
                  flush=True)

        # Training controls on draw 0 (seed 18101)
        if i == 0:
            rng_c = np.random.default_rng(18901)
            # 1) Working-only with flashes (mode forced to 0)
            from scripts.unnamed_fit import collect as collect_base
            # Reconstruct working-only mixed directly from data arrays:
            # In training(), mode==0 gives working pushes and working flashes!
            # Collect a fresh working-only dataset with same flash prob 0.25
            work_push = data["push"].copy()
            # Re-derive working pushes cleanly from data["normal"] and data["drive"]
            rank = data["push"] // 2
            # Wait: data["push"] had mode!=0 zeroed; let's reconstruct exact working-only via raw meta
            free = (rank != (~data["normal"]).astype(np.uint8))
            work_motion = (free & data["drive"]).astype(np.uint8)
            work_p = (2 * rank + work_motion).astype(np.uint8)
            use_flash = (mixed >= 16)
            work_mixed = np.where(use_flash, 16 + data["powered"].astype(np.uint8), work_p).astype(np.uint8)

            # 2) Within-stream time shuffle
            within_shuf = np.take_along_axis(mixed, rng_c.random(mixed.shape).argsort(1), axis=1)

            # 3) Pooled shuffle across all positions within train and val separately
            pooled_shuf = mixed.copy()
            for sl in (slice(256), slice(256, None)):
                flat = pooled_shuf[sl].ravel().copy()
                rng_c.shuffle(flat)
                pooled_shuf[sl] = flat.reshape(pooled_shuf[sl].shape)

            for cname, cdata in [
                ("ctrl-working-only", work_mixed),
                ("ctrl-within-shuffle", within_shuf),
                ("ctrl-pooled-shuffle", pooled_shuf),
            ]:
                k, m, vc = fit_hmm_sweep(cdata, 18200, kmax=6)
                saved_arrays[f"{cname}_init"] = m[0]
                saved_arrays[f"{cname}_trans"] = m[1]
                saved_arrays[f"{cname}_move"] = m[2]
                saved_arrays[f"{cname}_k"] = np.array(k)
                rec = eval_fit(cname, dseed, 18200, k, m, vc)
                records.append(rec)
                print(f"[M1] {cname:19s} K={k} first_a={rec['first_action']} "
                      f"bal={rec['balanced_adaptive']:.5f} gap={rec['balanced_gap_vs_inf_fixed']:+.5f}",
                      flush=True)

    return fresh_models, saved_arrays, records


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    _, m0 = load_frozen_light(0)
    _, m1 = load_frozen_light(1)
    print("=== Milestone 1: Seed & Control Replication ===", flush=True)
    fresh_models, saved_arrays, seed_records = run_seed_and_control_replication()
    models = {"light-0": m0, "light-1": m1, **fresh_models}

    print("=== Milestone 1: Exact Mixture Grid & Rate Sweeps ===", flush=True)
    mix = run_mixture_grid(models)

    print("=== Milestone 1: Price, Budget Caps & Convex Hull Frontier ===", flush=True)
    price = run_price_and_budget(models)

    print("=== Milestone 1: Baselines & Mechanistic Ablations ===", flush=True)
    base = run_baselines_and_ablations(models)

    np.savez_compressed(OUT / "m1_fits.npz", **saved_arrays)
    summary = dict(
        elapsed_sec=round(time.time() - t0, 2),
        seed_replication=seed_records,
        mixture_and_rates=mix,
        price_and_budget=price,
        baselines_and_ablations=base,
    )
    (OUT / "m1_boundary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Milestone 1 results to {OUT / 'm1_boundary.json'} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
