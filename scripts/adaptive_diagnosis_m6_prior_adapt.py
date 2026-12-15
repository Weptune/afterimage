"""Milestone 1B / 2B: Strictly unlabelled online prior adaptation.

Directly tests whether adapting ONLY the frozen HMM's initial prior vector `pi_hat`
from a short unlabelled prefix of M single-board (action, bit) observations (ZERO
fault labels, holding the learned emission matrix `move` completely fixed!) repairs
the two sharpest failures uncovered in Milestones 1 and 2:
  1. M1 working-heavy reversal: frozen uniform-trained HMM lost to informed fixed
     once p_work >= 0.6 (-0.0134 at p_work = 0.90) because it always started with Flash.
  2. M2 B=2 Q2 deferral failure: frozen 1/3-prior HMM scored 0.700 (100% defer) on Q2
     at B=2 because after Flash=1 it put 50% mass on stalled and pushed an excluded
     door instead of Candidate 1.

Also includes the honest negative control: adapting to a MISMATCHED building prefix
(e.g., prefix from p_work=0.90 evaluated on p_work=0.20, and vice versa)!
"""
from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from scripts.adaptive_diagnosis_ref import (
    STANDARD_RATES,
    evaluate_policy_exact,
    make_hmm_policy_and_predictor,
    informed_adaptive_optimum,
    informed_fixed_optimum,
)
from scripts.adaptive_diagnosis_m1 import load_frozen_light
from scripts.adaptive_diagnosis_m2 import (
    RATES6,
    balanced_prior6,
    evaluate_policy_6state,
    make_hmm_delayed_readouts,
    make_bayes_readouts,
    _bayes_terminal_scores,
    solve_bellman_6state,
)

OLD = Path("docs/evidence/physical-audit")
OUT = Path("docs/evidence/adaptive-diagnosis")


def estimate_prior_em_unlabelled(acts: np.ndarray, bits: np.ndarray, move: np.ndarray,
                                 n_iter: int = 25, dirichlet_alpha: float = 0.25) -> np.ndarray:
    """Estimate ONLY the stationary state prior pi_hat in Delta^{K-1} from unlabelled
    (action, bit) observations, holding the frozen emission matrix `move` fixed!
    Zero fault labels, zero true mixture knowledge.
    """
    K = move.shape[0]
    pi = np.full(K, 1.0 / K, dtype=np.float64)
    # Likelihood matrix L[t, k] = P(bit_t | state=k, act_t)
    r = move[:, acts].T  # (M, K)
    L = np.where(bits[:, None] == 1, r, 1.0 - r)
    L = np.clip(L, 1e-12, 1.0)
    for _ in range(n_iter):
        post = L * pi[None, :]
        post /= post.sum(axis=1, keepdims=True)
        pi = (post.sum(axis=0) + dirichlet_alpha) / (len(acts) + K * dirichlet_alpha)
    return pi


def sample_unlabelled_prefix(rates4: np.ndarray, true_prior4: np.ndarray, M: int,
                             rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample M independent single-board unlabelled (action, bit) observations from true_prior4."""
    conds = rng.choice(len(true_prior4), size=M, p=true_prior4)
    acts = rng.integers(rates4.shape[1], size=M)
    probs = rates4[conds, acts]
    bits = (rng.random(M) < probs).astype(np.int64)
    return acts, bits


def make_brier_gain_policy(pi: np.ndarray, trans: np.ndarray, move: np.ndarray):
    """One-step expected Brier-variance reduction across all 9 actions (Q1-aligned objective)."""
    def bel(hist):
        p = pi.copy()
        for a, bit in hist:
            r = move[:, a] if bit == 1 else (1.0 - move[:, a])
            w = p * r
            p = (w / w.sum()) @ trans
        return p

    def pol(hist):
        p = bel(hist)
        q_now = p @ move
        best_a, best_g = 0, -1.0
        for a in range(move.shape[1]):
            pa1 = float(q_now[a])
            p1 = (p * move[:, a])
            p1 = (p1 / p1.sum()) @ trans
            p0 = (p * (1.0 - move[:, a]))
            p0 = (p0 / p0.sum()) @ trans
            q1, q0 = p1 @ move, p0 @ move
            gain = float(pa1 * np.mean((q1 - q_now) ** 2) + (1.0 - pa1) * np.mean((q0 - q_now) ** 2))
            if gain > best_g + 1e-12:
                best_g, best_a = gain, a
        return best_a

    return pol, lambda h: bel(h) @ move


def run_m1b_mixture_rescue(model):
    """Evaluate unlabelled prior adaptation across p_work in [0.0..1.0] (f_stalled=0.50)
    for prefix lengths M in (8, 16, 32, 64), 40 independent prefix draws per point."""
    init0, trans0, move0 = model
    rates4 = STANDARD_RATES[:4]
    p_works = [round(0.1 * i, 1) for i in range(11)]
    M_list = (8, 16, 32, 64)
    n_draws = 40

    pol_froz, pred_froz, _ = make_hmm_policy_and_predictor(init0, trans0, move0)

    slice_rows = []
    for pw in p_works:
        pf = 1.0 - pw
        prior4 = np.array([pw / 2.0, pw / 2.0, pf / 2.0, pf / 2.0], dtype=np.float64)
        prior4 /= prior4.sum()

        opt_f = informed_fixed_optimum(rates4, prior4, max_steps=3)
        opt_a = informed_adaptive_optimum(rates4, prior4, max_steps=3)
        ev_froz = evaluate_policy_exact(rates4, prior4, pol_froz, pred_froz, max_steps=3)

        by_M = {}
        for M in M_list:
            rng = np.random.default_rng(18700 + int(round(pw * 100)) * 10 + M)
            risks, br_risks, fees, first_flash = [], [], [], []
            for _ in range(n_draws):
                acts, bits = sample_unlabelled_prefix(rates4, prior4, M, rng)
                pi_hat = estimate_prior_em_unlabelled(acts, bits, move0)
                pol_ad, pred_ad, _ = make_hmm_policy_and_predictor(pi_hat, trans0, move0)
                ev = evaluate_policy_exact(rates4, prior4, pol_ad, pred_ad, max_steps=3)
                pol_br, pred_br = make_brier_gain_policy(pi_hat, trans0, move0)
                ev_br = evaluate_policy_exact(rates4, prior4, pol_br, pred_br, max_steps=3)
                risks.append(ev["total_risk"])
                br_risks.append(ev_br["total_risk"])
                fees.append(ev["mean_fee"])
                first_flash.append(1.0 if pol_ad(()) == 8 else 0.0)
            by_M[str(M)] = dict(
                mean_risk=float(np.mean(risks)),
                p10_risk=float(np.percentile(risks, 10)),
                p90_risk=float(np.percentile(risks, 90)),
                brier_gain_mean_risk=float(np.mean(br_risks)),
                brier_gain_gap_vs_inf_fixed=float(opt_f["total_risk"] - np.mean(br_risks)),
                mean_fee=float(np.mean(fees)),
                flash_first_frac=float(np.mean(first_flash)),
                gap_inf_fix_minus_adapted=float(opt_f["total_risk"] - np.mean(risks)),
                gain_over_frozen=float(ev_froz["total_risk"] - np.mean(risks)),
            )

        slice_rows.append(dict(
            p_work=pw,
            informed_fixed=opt_f["total_risk"],
            informed_adaptive=opt_a["total_risk"],
            frozen_risk=ev_froz["total_risk"],
            frozen_gap_vs_inf_fixed=opt_f["total_risk"] - ev_froz["total_risk"],
            by_M=by_M,
        ))
        m32 = by_M["32"]
        m64 = by_M["64"]
        print(
            f"[M1B pw={pw:.1f}] inf_fix={opt_f['total_risk']:.5f} inf_adp={opt_a['total_risk']:.5f} | "
            f"frozen={ev_froz['total_risk']:.5f} (gap={opt_f['total_risk']-ev_froz['total_risk']:+.5f}) | "
            f"M=32:{m32['mean_risk']:.5f} (gap={m32['gap_inf_fix_minus_adapted']:+.5f}, fl1={m32['flash_first_frac']:.2f}) | "
            f"M=64:{m64['mean_risk']:.5f} (gap={m64['gap_inf_fix_minus_adapted']:+.5f}, fl1={m64['flash_first_frac']:.2f})",
            flush=True,
        )

    # Honest negative control: mismatched prefix (prefix from pw=0.90 tested on pw=0.20 and vice versa!)
    mismatch = {}
    for label, pw_pref, pw_test in [
        ("prefix_0.90_on_test_0.20", 0.90, 0.20),
        ("prefix_0.20_on_test_0.90", 0.20, 0.90),
    ]:
        p_pref = np.array([pw_pref / 2, pw_pref / 2, (1 - pw_pref) / 2, (1 - pw_pref) / 2])
        p_test = np.array([pw_test / 2, pw_test / 2, (1 - pw_test) / 2, (1 - pw_test) / 2])
        ev_froz = evaluate_policy_exact(rates4, p_test, pol_froz, pred_froz, max_steps=3)
        opt_f = informed_fixed_optimum(rates4, p_test, max_steps=3)
        rng = np.random.default_rng(18790 + int(pw_pref * 10))
        risks = []
        for _ in range(n_draws):
            acts, bits = sample_unlabelled_prefix(rates4, p_pref, 64, rng)
            pi_hat = estimate_prior_em_unlabelled(acts, bits, move0)
            pol_ad, pred_ad, _ = make_hmm_policy_and_predictor(pi_hat, trans0, move0)
            risks.append(evaluate_policy_exact(rates4, p_test, pol_ad, pred_ad, max_steps=3)["total_risk"])
        mismatch[label] = dict(
            informed_fixed=opt_f["total_risk"],
            frozen_risk=ev_froz["total_risk"],
            mismatched_adapted_M64=float(np.mean(risks)),
            harm_vs_frozen=float(np.mean(risks) - ev_froz["total_risk"]),
        )
        print(f"[M1B MISMATCH {label}] frozen={ev_froz['total_risk']:.5f} -> mismatched_M64={np.mean(risks):.5f} (harm={np.mean(risks)-ev_froz['total_risk']:+.5f})")

    return dict(slice_rows=slice_rows, mismatch_controls=mismatch)


def run_m2b_delayed_rescue(model, work_lik: np.ndarray):
    """Test whether unlabelled prior adaptation (M=32, M=64 on balanced 4-condition prefix)
    rescues the M2 B=2 Q2=0.700 deferral failure and improves B=3 Q2!"""
    init0, trans0, move0 = model
    prior6 = balanced_prior6(0.50, 0.50, 0.50)
    prior4 = np.full(4, 0.25)
    rates4 = STANDARD_RATES[:4]

    out = {}
    for steps in (2, 3):
        base0 = _bayes_terminal_scores(prior6)
        q1_opt, _, _ = solve_bellman_6state(prior6, steps, lambda m: -_bayes_terminal_scores(m)["q1_mse"])
        q2_opt, _, _ = solve_bellman_6state(prior6, steps, lambda m: _bayes_terminal_scores(m)["q2_rew"])
        q3_opt, _, _ = solve_bellman_6state(prior6, steps, lambda m: -_bayes_terminal_scores(m)["q3_mse"])
        g1 = base0["q1_mse"] - q1_opt["q1_mse"]
        g2 = q2_opt["q2_rew"] - base0["q2_rew"]
        g3 = base0["q3_mse"] - q3_opt["q3_mse"]

        # Frozen baseline
        pol_f, _, hq1_f, hq2_f, hq3p_f, hq3a_f, _ = make_hmm_delayed_readouts(model, work_lik)
        ev_f = evaluate_policy_6state(prior6, pol_f, hq1_f, hq2_f, hq3p_f, hq3a_f, steps)
        norm_f = ((base0["q1_mse"] - ev_f["q1_mse"]) / g1 +
                  (ev_f["q2_rew"] - base0["q2_rew"]) / g2 +
                  (base0["q3_mse"] - ev_f["q3_mse"]) / g3) / 3.0

        by_M = {}
        for M in (16, 32, 64):
            rng = np.random.default_rng(18750 + steps * 100 + M)
            q1s, q2s, q3as, norms = [], [], [], []
            for _ in range(40):
                acts, bits = sample_unlabelled_prefix(rates4, prior4, M, rng)
                pi_hat = estimate_prior_em_unlabelled(acts, bits, move0)
                pol_a, _, hq1, hq2, hq3p, hq3a, _ = make_hmm_delayed_readouts((pi_hat, trans0, move0), work_lik)
                ev = evaluate_policy_6state(prior6, pol_a, hq1, hq2, hq3p, hq3a, steps)
                q1s.append(ev["q1_mse"])
                q2s.append(ev["q2_rew"])
                q3as.append(ev["q3_acc"])
                norms.append(((base0["q1_mse"] - ev["q1_mse"]) / g1 +
                              (ev["q2_rew"] - base0["q2_rew"]) / g2 +
                              (base0["q3_mse"] - ev["q3_mse"]) / g3) / 3.0)
            by_M[str(M)] = dict(
                q1_mse=float(np.mean(q1s)),
                q2_rew=float(np.mean(q2s)),
                q2_rew_p90=float(np.percentile(q2s, 90)),
                q3_acc=float(np.mean(q3as)),
                norm_mean=float(np.mean(norms)),
                q2_gain_over_frozen=float(np.mean(q2s) - ev_f["q2_rew"]),
            )
            print(
                f"[M2B B={steps} M={M:2d}] frozen(Q1={ev_f['q1_mse']:.4f}, Q2={ev_f['q2_rew']:.4f}, Norm={norm_f:.4f}) -> "
                f"adapted(Q1={np.mean(q1s):.4f}, Q2={np.mean(q2s):.4f}, Q3acc={np.mean(q3as)*100:.1f}%, Norm={np.mean(norms):.4f})",
                flush=True,
            )
        out[f"budget_{steps}"] = dict(
            frozen=dict(q1_mse=ev_f["q1_mse"], q2_rew=ev_f["q2_rew"], q3_acc=ev_f["q3_acc"], norm_mean=norm_f),
            by_M=by_M,
        )
    return out


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(OLD / "fit.npz") as f:
        work_lik = f["likelihood"].astype(np.float64)
    # Use clean K=4 frozen model light-1 (and also check light-0)
    _, m1 = load_frozen_light(1)
    _, m0 = load_frozen_light(0)

    print("=== Milestone 1B: Unlabelled Online Prior Adaptation (light-1, K=4) ===", flush=True)
    m1b_l1 = run_m1b_mixture_rescue(m1)
    print("\n=== Milestone 2B: Delayed-Question Q2 Rescue (light-1, K=4) ===", flush=True)
    m2b_l1 = run_m2b_delayed_rescue(m1, work_lik)

    print("\n=== Replication check on light-0 (K=6) at pw=0.90 & M2 B=2 ===", flush=True)
    # Quick summary on light-0 at key points
    m1b_l0_wh = []
    rates4 = STANDARD_RATES[:4]
    p90 = np.array([0.45, 0.45, 0.05, 0.05])
    rng = np.random.default_rng(18799)
    for _ in range(40):
        acts, bits = sample_unlabelled_prefix(rates4, p90, 64, rng)
        pi_hat = estimate_prior_em_unlabelled(acts, bits, m0[2])
        pol, pred, _ = make_hmm_policy_and_predictor(pi_hat, m0[1], m0[2])
        m1b_l0_wh.append(evaluate_policy_exact(rates4, p90, pol, pred, max_steps=3)["total_risk"])
    print(f"[light-0 pw=0.90 M=64] mean_risk={np.mean(m1b_l0_wh):.5f} (vs frozen 0.15461, inf_fix 0.13882)")

    out_doc = dict(
        elapsed_sec=round(time.time() - t0, 2),
        light1_m1b=m1b_l1,
        light1_m2b=m2b_l1,
        light0_pw90_M64_mean=float(np.mean(m1b_l0_wh)),
    )
    (OUT / "m6_prior_adapt.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print(f"Saved Milestone 1B/2B results to {OUT / 'm6_prior_adapt.json'} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
