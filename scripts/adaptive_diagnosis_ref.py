"""Independent reference enumerator for finite adaptive diagnostic experiments.

Implemented separately from scripts/unnamed_sequence.py and scripts/check_unnamed.py
to validate the published four-condition numbers and support Milestones 1-2:
  - arbitrary condition priors, emission matrices, and step/monetary budgets,
  - irreducible vs. excess Brier risk decomposition,
  - exact informed fixed optimum and recursive Bellman informed adaptive optimum,
  - independent replay risk & cost matching,
  - delayed-question utilities (forecast MSE, repair-or-defer, counterfactual test),
  - independent Monte Carlo cross-checks.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Sequence
import numpy as np


# Standard 9-action stationary rates from the 4-condition problem + shared power loss:
# rows: 0=working(cand0 jammed), 1=working(cand1 jammed), 2=stalled motor,
#       3=stale camera, 4=shared power loss
STANDARD_RATES = np.array([
    [0.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.95],
    [0.8, 0.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.95],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.95],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.00],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.00],
], dtype=np.float64)

STANDARD_COSTS = np.array([0.24] * 8 + [0.03], dtype=np.float64)


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Natural-log binary entropy H(p), safely handling boundary probabilities."""
    p = np.asarray(p, dtype=np.float64)
    p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
    out = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log1p(-p_clip))
    return np.where((p <= 0.0) | (p >= 1.0), 0.0, out)


def hmm_info_gain(belief: np.ndarray, emit: np.ndarray) -> np.ndarray:
    """One-step mutual information I(S; Y | a) in nats for each action a."""
    q = belief @ emit
    return binary_entropy(q) - belief @ binary_entropy(emit)


@dataclass(frozen=True)
class BranchRecord:
    """Exact outcome of one observation path through a diagnostic tree."""
    actions: tuple[int, ...]
    bits: tuple[int, ...]
    cond_probs: np.ndarray      # P(bits | cond, actions), shape (C,)
    path_mass: float            # sum_c pi[c] * cond_probs[c]
    forecast: np.ndarray        # predicted P(Y=1 | a_next), shape (A,)
    total_mse_by_cond: np.ndarray
    excess_mse_by_cond: np.ndarray
    irred_mse_by_cond: np.ndarray
    fee: float


def _brier_components(forecast: np.ndarray, rates: np.ndarray,
                      action_weights: np.ndarray | None = None):
    """Return (total, excess, irreducible) expected squared error per condition."""
    diff2 = (forecast[None, :] - rates) ** 2
    var = rates * (1.0 - rates)
    if action_weights is None:
        excess = diff2.mean(axis=1)
        irred = var.mean(axis=1)
    else:
        w = np.asarray(action_weights, dtype=np.float64)
        w = w / w.sum()
        excess = diff2 @ w
        irred = var @ w
    return excess + irred, excess, irred


def evaluate_policy_exact(
    rates: np.ndarray,
    prior: np.ndarray,
    policy_fn: Callable[[tuple[tuple[int, int], ...]], int | None],
    predict_fn: Callable[[tuple[tuple[int, int], ...]], np.ndarray],
    max_steps: int = 3,
    costs: np.ndarray | None = None,
    budget_cap: float | None = None,
    action_weights: np.ndarray | None = None,
) -> dict:
    """Enumerate every legal branch of an arbitrary (possibly variable-length) policy.

    policy_fn(history) returns the next action int in [0, A-1], or None to stop early.
    history is a tuple of (action, bit) pairs observed so far.
    predict_fn(history) returns the 1D forecast array of length A at termination.
    """
    rates = np.asarray(rates, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    assert np.isclose(prior.sum(), 1.0, atol=1e-12), "Prior must sum to 1"
    n_cond, n_act = rates.shape
    costs = STANDARD_COSTS[:n_act] if costs is None else np.asarray(costs, dtype=np.float64)

    records: list[BranchRecord] = []

    def dfs(history: tuple[tuple[int, int], ...], cond_p: np.ndarray, spent: float):
        a = None if len(history) >= max_steps else policy_fn(history)
        if a is not None:
            a = int(a)
            if budget_cap is not None and spent + costs[a] > budget_cap + 1e-12:
                raise ValueError(
                    f"Policy exceeded budget_cap={budget_cap:.4f}: "
                    f"spent={spent:.4f} + cost[{a}]={costs[a]:.4f}"
                )
            for bit in (0, 1):
                r = rates[:, a] if bit == 1 else (1.0 - rates[:, a])
                dfs(history + ((a, bit),), cond_p * r, spent + float(costs[a]))
            return

        fc = np.asarray(predict_fn(history), dtype=np.float64)
        tot, exc, irr = _brier_components(fc, rates, action_weights)
        records.append(BranchRecord(
            actions=tuple(h[0] for h in history),
            bits=tuple(h[1] for h in history),
            cond_probs=cond_p,
            path_mass=float(prior @ cond_p),
            forecast=fc,
            total_mse_by_cond=tot,
            excess_mse_by_cond=exc,
            irred_mse_by_cond=irr,
            fee=spent,
        ))

    dfs((), np.ones(n_cond, dtype=np.float64), 0.0)

    # Verify probability conservation for every true condition
    cond_sums = sum(r.cond_probs for r in records)
    np.testing.assert_allclose(cond_sums, np.ones(n_cond), atol=1e-12)
    mass_sum = sum(r.path_mass for r in records)
    np.testing.assert_allclose(mass_sum, 1.0, atol=1e-12)

    total_risk = float(sum(prior @ (r.cond_probs * r.total_mse_by_cond) for r in records))
    excess_risk = float(sum(prior @ (r.cond_probs * r.excess_mse_by_cond) for r in records))
    irred_risk = float(sum(prior @ (r.cond_probs * r.irred_mse_by_cond) for r in records))
    mean_fee = float(sum(r.path_mass * r.fee for r in records))
    risk_by_cond = sum(r.cond_probs * r.total_mse_by_cond for r in records)
    return dict(
        total_risk=total_risk,
        excess_risk=excess_risk,
        irred_risk=irred_risk,
        mean_fee=mean_fee,
        risk_by_cond=risk_by_cond,
        records=records,
    )


def evaluate_fixed_sequence_exact(
    rates: np.ndarray,
    prior: np.ndarray,
    seq: Sequence[int],
    predict_fn: Callable[[tuple[tuple[int, int], ...]], np.ndarray],
    costs: np.ndarray | None = None,
    action_weights: np.ndarray | None = None,
) -> dict:
    """Evaluate a precommitted fixed sequence `seq` with arbitrary predictor."""
    seq = tuple(int(a) for a in seq)

    def pol(hist):
        return seq[len(hist)] if len(hist) < len(seq) else None

    return evaluate_policy_exact(
        rates, prior, pol, predict_fn,
        max_steps=len(seq), costs=costs, action_weights=action_weights,
    )


def make_hmm_policy_and_predictor(
    init: np.ndarray,
    trans: np.ndarray,
    move: np.ndarray,
    apply_trans_each_step: bool = True,
    cost_lambda: float = 0.0,
    costs: np.ndarray | None = None,
    budget_cap: float | None = None,
):
    """Build (policy_fn, predict_fn) from an HMM (init, trans, move)."""
    init = np.asarray(init, dtype=np.float64)
    trans = np.asarray(trans, dtype=np.float64)
    move = np.asarray(move, dtype=np.float64)
    n_act = move.shape[1]
    costs_arr = STANDARD_COSTS[:n_act] if costs is None else np.asarray(costs, dtype=np.float64)

    def belief_after(hist: tuple[tuple[int, int], ...]) -> np.ndarray:
        p = init.copy()
        for a, bit in hist:
            lik = move[:, a] if bit == 1 else (1.0 - move[:, a])
            w = p * lik
            s = w.sum()
            p = w / s if s > 0 else np.full_like(p, 1.0 / len(p))
            if apply_trans_each_step:
                p = p @ trans
        return p

    def policy_fn(hist: tuple[tuple[int, int], ...]) -> int | None:
        spent = sum(float(costs_arr[a]) for a, _ in hist)
        legal = [a for a in range(n_act)
                 if budget_cap is None or spent + costs_arr[a] <= budget_cap + 1e-12]
        if not legal:
            return None
        p = belief_after(hist)
        ig = hmm_info_gain(p, move)
        scores = ig - cost_lambda * costs_arr
        best_a = max(legal, key=lambda a: (scores[a], -a))
        if cost_lambda > 0 and scores[best_a] <= 0.0:
            return None
        return int(best_a)

    def predict_fn(hist: tuple[tuple[int, int], ...]) -> np.ndarray:
        return belief_after(hist) @ move

    return policy_fn, predict_fn, belief_after


def make_exact_bayes_predictor(rates: np.ndarray, prior: np.ndarray):
    """Exact posterior-mean forecast predictor given true static rates and prior."""
    rates = np.asarray(rates, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)

    def posterior(hist: tuple[tuple[int, int], ...]) -> np.ndarray:
        w = prior.copy()
        for a, bit in hist:
            r = rates[:, a] if bit == 1 else (1.0 - rates[:, a])
            w = w * r
        s = w.sum()
        return w / s if s > 0 else prior.copy()

    def predict_fn(hist: tuple[tuple[int, int], ...]) -> np.ndarray:
        return posterior(hist) @ rates

    return predict_fn, posterior


def informed_adaptive_optimum(
    rates: np.ndarray,
    prior: np.ndarray,
    max_steps: int = 3,
    costs: np.ndarray | None = None,
    budget_cap: float | None = None,
    fee_weight: float = 0.0,
    allow_stop: bool = False,
    action_weights: np.ndarray | None = None,
) -> dict:
    """Exact recursive Bellman optimum for an informed adaptive agent.

    Objective minimized: expected Brier MSE + fee_weight * expected_fee.
    Returns optimal objective, risk, fee, excess, irreducible, and action tree function.
    """
    rates = np.asarray(rates, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    n_cond, n_act = rates.shape
    costs_arr = STANDARD_COSTS[:n_act] if costs is None else np.asarray(costs, dtype=np.float64)
    if action_weights is None:
        w_act = np.full(n_act, 1.0 / n_act, dtype=np.float64)
    else:
        w_act = np.asarray(action_weights, dtype=np.float64)
        w_act = w_act / w_act.sum()

    irred_const = float(prior @ ((rates * (1.0 - rates)) @ w_act))

    # Deduplicate identical action columns to accelerate exact recursion
    unique_cols: list[int] = []
    seen_keys: dict[tuple, int] = {}
    for a in range(n_act):
        key = (tuple(np.round(rates[:, a], 12)), round(float(costs_arr[a]), 12))
        if key not in seen_keys:
            seen_keys[key] = a
            unique_cols.append(a)

    memo: dict[tuple, tuple[float, int | None]] = {}

    def terminal_risk(mass: np.ndarray) -> float:
        s = float(mass.sum())
        if s <= 0.0:
            return 0.0
        q = (mass @ rates) / s
        return s * float((q * (1.0 - q)) @ w_act)

    def solve(mass: np.ndarray, left: int, rem_budget: float | None) -> tuple[float, int | None]:
        s = float(mass.sum())
        if s <= 0.0:
            return 0.0, None
        key = (tuple(np.round(mass, 13)), left,
               None if rem_budget is None else round(rem_budget, 6))
        if key in memo:
            return memo[key]

        best_val = np.inf
        best_a: int | None = None
        if left == 0 or allow_stop:
            best_val = terminal_risk(mass)
            best_a = None

        if left > 0:
            for a in unique_cols:
                c = float(costs_arr[a])
                if rem_budget is not None and c > rem_budget + 1e-12:
                    continue
                next_b = None if rem_budget is None else (rem_budget - c)
                v1, _ = solve(mass * rates[:, a], left - 1, next_b)
                v0, _ = solve(mass * (1.0 - rates[:, a]), left - 1, next_b)
                val = v1 + v0 + s * fee_weight * c
                if val < best_val - 1e-15:
                    best_val = val
                    best_a = a

        memo[key] = (best_val, best_a)
        return best_val, best_a

    opt_obj, _ = solve(prior, max_steps, budget_cap)

    def opt_policy(hist: tuple[tuple[int, int], ...]) -> int | None:
        mass = prior.copy()
        spent = 0.0
        for a, bit in hist:
            mass = mass * (rates[:, a] if bit == 1 else (1.0 - rates[:, a]))
            spent += float(costs_arr[a])
        rem_b = None if budget_cap is None else (budget_cap - spent)
        _, a = solve(mass, max_steps - len(hist), rem_b)
        return a

    pred_fn, _ = make_exact_bayes_predictor(rates, prior)
    ev = evaluate_policy_exact(
        rates, prior, opt_policy, pred_fn,
        max_steps=max_steps, costs=costs_arr, budget_cap=budget_cap,
        action_weights=action_weights,
    )
    np.testing.assert_allclose(ev["total_risk"] + fee_weight * ev["mean_fee"], opt_obj, atol=1e-12)
    np.testing.assert_allclose(ev["irred_risk"], irred_const, atol=1e-12)
    return dict(
        objective=opt_obj,
        total_risk=ev["total_risk"],
        excess_risk=ev["excess_risk"],
        irred_risk=ev["irred_risk"],
        mean_fee=ev["mean_fee"],
        policy_fn=opt_policy,
        records=ev["records"],
    )


def informed_fixed_optimum(
    rates: np.ndarray,
    prior: np.ndarray,
    max_steps: int = 3,
    costs: np.ndarray | None = None,
    budget_cap: float | None = None,
    fee_weight: float = 0.0,
    allow_shorter: bool = False,
    action_weights: np.ndarray | None = None,
) -> dict:
    """Exact informed fixed-sequence optimum over all legal precommitted lists.

    Deduplicates action columns with identical (rate vector, cost) to keep enumeration fast
    while guaranteeing exactness over the full A^k space.
    """
    rates = np.asarray(rates, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    n_cond, n_act = rates.shape
    costs_arr = STANDARD_COSTS[:n_act] if costs is None else np.asarray(costs, dtype=np.float64)
    pred_fn, _ = make_exact_bayes_predictor(rates, prior)

    unique_cols: list[int] = []
    seen_keys: dict[tuple, int] = {}
    for a in range(n_act):
        key = (tuple(np.round(rates[:, a], 12)), round(float(costs_arr[a]), 12))
        if key not in seen_keys:
            seen_keys[key] = a
            unique_cols.append(a)

    # Order of a fixed sequence does not change the posterior under static i.i.d. emissions,
    # so we only need multisets of actions (combinations_with_replacement) for exactness!
    from itertools import combinations_with_replacement
    lengths = range(0, max_steps + 1) if allow_shorter else (max_steps,)

    best_obj = np.inf
    best_res = None
    best_seq: tuple[int, ...] = ()
    all_points: list[tuple[float, float, tuple[int, ...]]] = []

    for L in lengths:
        for seq in combinations_with_replacement(unique_cols, L):
            fee = float(sum(costs_arr[a] for a in seq))
            if budget_cap is not None and fee > budget_cap + 1e-12:
                continue
            ev = evaluate_fixed_sequence_exact(
                rates, prior, seq, pred_fn, costs=costs_arr, action_weights=action_weights
            )
            obj = ev["total_risk"] + fee_weight * fee
            all_points.append((fee, ev["total_risk"], seq))
            if obj < best_obj - 1e-15:
                best_obj = obj
                best_res = ev
                best_seq = seq

    assert best_res is not None
    return dict(
        objective=best_obj,
        total_risk=best_res["total_risk"],
        excess_risk=best_res["excess_risk"],
        irred_risk=best_res["irred_risk"],
        mean_fee=best_res["mean_fee"],
        sequence=best_seq,
        frontier_points=all_points,
    )


def independent_replay_exact(
    rates: np.ndarray,
    prior: np.ndarray,
    adaptive_eval: dict,
    predict_fn: Callable[[tuple[tuple[int, int], ...]], np.ndarray],
    costs: np.ndarray | None = None,
    action_weights: np.ndarray | None = None,
) -> dict:
    """Replay the adaptive policy's marginal action-sequence distribution on independent trials.

    Matches expected spending exactly while breaking dependence between observations and actions.
    """
    seq_masses: dict[tuple[int, ...], float] = {}
    for rec in adaptive_eval["records"]:
        seq_masses[rec.actions] = seq_masses.get(rec.actions, 0.0) + rec.path_mass
    np.testing.assert_allclose(sum(seq_masses.values()), 1.0, atol=1e-12)

    total_risk = 0.0
    excess_risk = 0.0
    irred_risk = 0.0
    mean_fee = 0.0
    for seq, weight in seq_masses.items():
        ev = evaluate_fixed_sequence_exact(
            rates, prior, seq, predict_fn, costs=costs, action_weights=action_weights
        )
        total_risk += weight * ev["total_risk"]
        excess_risk += weight * ev["excess_risk"]
        irred_risk += weight * ev["irred_risk"]
        mean_fee += weight * ev["mean_fee"]

    np.testing.assert_allclose(mean_fee, adaptive_eval["mean_fee"], atol=1e-12)
    return dict(
        total_risk=total_risk,
        excess_risk=excess_risk,
        irred_risk=irred_risk,
        mean_fee=mean_fee,
        seq_masses=seq_masses,
    )


def fixed_randomized_frontier_risk(frontier_points: list[tuple[float, float, tuple[int, ...]]],
                                   target_fee: float) -> float:
    """Minimum expected risk achievable by a randomized mixture of fixed sequences
    with expected fee <= target_fee (lower convex hull of (fee, risk) points)."""
    # Group by fee -> min risk at each fee
    by_fee: dict[float, float] = {}
    for fee, risk, _ in frontier_points:
        k = round(fee, 9)
        if k not in by_fee or risk < by_fee[k]:
            by_fee[k] = risk
    pts = sorted(by_fee.items())
    # Lower convex hull
    hull: list[tuple[float, float]] = []
    for x, y in pts:
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            # Remove middle point if it lies above or on the segment (x1,y1)-(x,y)
            if (y2 - y1) * (x - x2) >= (y - y2) * (x2 - x1) - 1e-15:
                hull.pop()
            else:
                break
        hull.append((x, y))
    # Also enforce non-increasing in fee (free disposal of unused budget)
    mono: list[tuple[float, float]] = []
    for x, y in hull:
        if not mono or y < mono[-1][1] - 1e-15:
            mono.append((x, y))

    if target_fee < mono[0][0] - 1e-12:
        raise ValueError(f"target_fee={target_fee} below minimum legal fee {mono[0][0]}")
    if target_fee >= mono[-1][0] - 1e-12:
        return mono[-1][1]
    for (x1, y1), (x2, y2) in zip(mono[:-1], mono[1:]):
        if x1 - 1e-12 <= target_fee <= x2 + 1e-12:
            t = (target_fee - x1) / (x2 - x1)
            return float(y1 + t * (y2 - y1))
    return mono[-1][1]


def monte_carlo_check(
    rates: np.ndarray,
    prior: np.ndarray,
    policy_fn: Callable[[tuple[tuple[int, int], ...]], int | None],
    predict_fn: Callable[[tuple[tuple[int, int], ...]], np.ndarray],
    n_trials: int = 100_000,
    max_steps: int = 3,
    costs: np.ndarray | None = None,
    seed: int = 20261215,
) -> dict:
    """Independent Monte Carlo simulator to cross-check exact branch enumeration."""
    rng = np.random.default_rng(seed)
    rates = np.asarray(rates, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    n_cond, n_act = rates.shape
    costs_arr = STANDARD_COSTS[:n_act] if costs is None else np.asarray(costs, dtype=np.float64)

    conds = rng.choice(n_cond, size=n_trials, p=prior)
    # Cache policy & forecast outputs by history tuple for speed
    act_cache: dict[tuple, int | None] = {}
    pred_cache: dict[tuple, np.ndarray] = {}

    sq_errs = np.empty(n_trials, dtype=np.float64)
    fees = np.empty(n_trials, dtype=np.float64)
    fourth_a = rng.integers(n_act, size=n_trials)
    fourth_u = rng.random(n_trials)
    step_u = rng.random((n_trials, max_steps))

    for i in range(n_trials):
        c = int(conds[i])
        hist: tuple[tuple[int, int], ...] = ()
        spent = 0.0
        for t in range(max_steps):
            if hist not in act_cache:
                act_cache[hist] = policy_fn(hist)
            a = act_cache[hist]
            if a is None:
                break
            bit = int(step_u[i, t] < rates[c, a])
            hist = hist + ((a, bit),)
            spent += float(costs_arr[a])
        if hist not in pred_cache:
            pred_cache[hist] = np.asarray(predict_fn(hist), dtype=np.float64)
        a4 = int(fourth_a[i])
        y4 = float(fourth_u[i] < rates[c, a4])
        q4 = float(pred_cache[hist][a4])
        sq_errs[i] = (q4 - y4) ** 2
        fees[i] = spent

    return dict(
        mean_mse=float(sq_errs.mean()),
        se_mse=float(sq_errs.std(ddof=1) / np.sqrt(n_trials)),
        mean_fee=float(fees.mean()),
        se_fee=float(fees.std(ddof=1) / np.sqrt(n_trials)),
    )
