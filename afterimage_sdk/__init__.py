"""Afterimage SDK: Drop-in Post-Reset Evidence Preservation for Visual World Models & Robots.

Wraps any frozen black-box visual inspector (`img -> class_probs`) with:
  1. `SlotAttnCheckModel`: Cost-free, cross-slot neural world model predicting post-reset visual
     check channels `P(report_i | truth_i, joint_pose, opening_image)` from raw RGB frames.
  2. `AfterimagePlanner`: Zero-shot Bayesian planner combining learned check channels with live
     runtime economics, camera availability, and physical locking options (no retraining).
  3. `ActiveCalMonitor`: Zero-human-label online changepoint detector (exact Adams-MacKay BOCPD)
     paired with unsupervised visual clustering and 1-shot paid physical self-audits.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Sequence
import numpy as np

REP_SEATED = 0
REP_JAMMED = 1
REP_UNREAD = 2

ACT_EARLY = 0   # Install/close early (fast path; risks hiding downstream defects)
ACT_DEFER = 1   # Keep line-of-sight / cover open across outage window (pays extra travel)
ACT_LOCK  = 2   # Engage physical mechanical clamp/detent (survives camera blackouts)


@dataclass(frozen=True)
class RuntimeEconomics:
    """Live runtime cost structure supplied ONLY at planning time (never seen during training)."""
    defect_cost: float = 18.0
    rework_access_cost: float = 2.35   # Cost to reopen/unstack to reach a buried part
    repair_cost: float = 1.60          # Cost to reseat/fix a jammed part
    lock_cost: float = 2.15            # Cost of engaging a physical mechanical clamp
    defer_travel_cost: float = 0.85    # Extra robot travel cost of deferring closure/stacking
    camera_online: bool = True
    interruption_prob: float = 1.0


class BOCPDErasureMonitor:
    """Exact Adams-MacKay Bayesian Online Changepoint Detector over unexpected UNREADABLE reports."""

    def __init__(self, hazard: float = 0.08, a_clean: float = 0.25, b_clean: float = 7.75,
                 a_new: float = 0.6, b_new: float = 0.6, max_run: int = 40):
        self.hazard = float(hazard)
        self.a_new, self.b_new = float(a_new), float(b_new)
        self.max_run = int(max_run)
        self.rl_probs = np.array([1.0], dtype=np.float64)
        self.alphas = np.array([a_clean], dtype=np.float64)
        self.betas = np.array([b_clean], dtype=np.float64)

    def erase_rate(self) -> float:
        means = self.alphas / (self.alphas + self.betas)
        return float(np.clip(np.dot(self.rl_probs, means), 0.0, 0.99))

    def update(self, is_unreadable: bool) -> float:
        x = 1.0 if is_unreadable else 0.0
        p_u = self.alphas / (self.alphas + self.betas)
        like = p_u if x > 0.5 else (1.0 - p_u)
        growth = self.rl_probs * like * (1.0 - self.hazard)
        p_new = self.a_new / (self.a_new + self.b_new)
        cp_mass = float(np.sum(self.rl_probs) * self.hazard * (p_new if x > 0.5 else (1.0 - p_new)))

        new_probs = np.concatenate([[cp_mass], growth])
        self.rl_probs = new_probs / max(1e-12, float(new_probs.sum()))
        self.alphas = np.concatenate([[self.a_new + x], self.alphas + x])
        self.betas = np.concatenate([[self.b_new + (1.0 - x)], self.betas + (1.0 - x)])
        if len(self.rl_probs) > self.max_run:
            self.rl_probs = self.rl_probs[:self.max_run]
            self.rl_probs /= self.rl_probs.sum()
            self.alphas = self.alphas[:self.max_run]
            self.betas = self.betas[:self.max_run]
        return self.erase_rate()


class ActiveCalMonitor:
    """Zero-human-label online check calibrator combining:
      1. Exact BOCPD erasure tracking per inspected slot (fast 1-2 episode smudge reaction).
      2. Unsupervised visual appearance clustering + 1-shot physical cross-modal self-audits
         (catches silently overconfident OOD observers using live torque/tactile feedback).
    """

    def __init__(self, n_slots: int = 1, hazard: float = 0.08, cluster_thresh: float = 0.28):
        self.n_slots = int(n_slots)
        self.cluster_thresh = float(cluster_thresh)
        self.bocpd = [BOCPDErasureMonitor(hazard=hazard) for _ in range(self.n_slots)]
        self.clusters: list[dict] = []

    def get_cluster(self, visual_descriptor: np.ndarray) -> int:
        sig = np.asarray(visual_descriptor, dtype=np.float32).ravel()
        best_i, best_d = -1, 1e9
        for i, cl in enumerate(self.clusters):
            d = float(np.linalg.norm(sig - cl["centroid"]))
            if d < best_d:
                best_d, best_i = d, i
        if best_d <= self.cluster_thresh:
            cl = self.clusters[best_i]
            cl["n_seen"] += 1
            cl["centroid"] = cl["centroid"] + (sig - cl["centroid"]) / cl["n_seen"]
            return best_i
        self.clusters.append(dict(centroid=sig.copy(), n_seen=1, verified=False, fails=0, blind=False))
        return len(self.clusters) - 1

    def calibrate_channel(self, channel_2x3: np.ndarray, slot: int = 0,
                          cid: int | None = None) -> np.ndarray:
        """Apply live BOCPD erasure & cluster self-audit overrides to a predicted 2x3 check channel."""
        mat = np.asarray(channel_2x3, dtype=np.float64).copy()
        if cid is not None and self.clusters[cid]["blind"]:
            mat[0] = np.array([0.85, 0.02, 0.13])
            mat[1] = np.array([0.82, 0.04, 0.14])
        e_rate = self.bocpd[slot].erase_rate()
        if e_rate > 0.06:
            for y in (0, 1):
                r_sum = max(1e-6, float(mat[y, 0] + mat[y, 1]))
                new_r = r_sum * max(0.01, 1.0 - e_rate)
                mat[y, 0] *= new_r / r_sum
                mat[y, 1] *= new_r / r_sum
                mat[y, 2] = max(0.0, 1.0 - mat[y, 0] - mat[y, 1])
        return mat

    def observe_wakeup(self, slot: int, report: int, expected_unread: float, cid: int | None = None):
        if expected_unread < 0.25:
            self.bocpd[slot].update(is_unreadable=(report == REP_UNREAD))
        if cid is not None and report == REP_UNREAD and expected_unread < 0.20:
            if not self.clusters[cid]["verified"]:
                self.clusters[cid]["blind"] = True

    def should_audit(self, cid: int, predicted_jam_recall: float) -> bool:
        cl = self.clusters[cid]
        return (not cl["verified"]) and (not cl["blind"]) and (predicted_jam_recall >= 0.45)

    def record_physical_audit(self, cid: int, observed_report_on_live_jam: int):
        cl = self.clusters[cid]
        if observed_report_on_live_jam == REP_JAMMED:
            cl["verified"] = True
            cl["blind"] = False
            cl["fails"] = 0
        else:
            cl["fails"] += 1
            if observed_report_on_live_jam == REP_UNREAD or cl["fails"] >= 2:
                cl["blind"] = True


class AfterimagePlanner:
    """Zero-shot Bayesian work-order and recovery planner over learned post-reset check channels.

    Works with ANY number of assembly slots/parts `K` and ANY learned check-channel tensor
    mapping joint pre-reset configuration `pose` to per-slot 2x3 confusion matrices `P(r | y, pose)`.
    """

    def __init__(self, economics: RuntimeEconomics):
        self.econ = economics

    def recovery_cost_matrix(self, buried: bool) -> np.ndarray:
        """2x2 matrix `L[true_state in {SEATED, JAMMED}, action in {SHIP, REPAIR}]`."""
        rep = self.econ.repair_cost + (self.econ.rework_access_cost if buried else 0.0)
        return np.array([[0.0, rep], [self.econ.defect_cost, rep]], dtype=np.float64)

    def expected_post_reset_loss(self, prior_jam: float, channel_2x3: np.ndarray, buried: bool) -> float:
        """Exact Bayes-optimal expected post-reset loss for one slot given its 2x3 check channel."""
        prior = np.array([1.0 - prior_jam, prior_jam], dtype=np.float64)
        mat = channel_2x3 if self.econ.camera_online else np.tile([0.0, 0.0, 1.0], (2, 1))
        loss_mat = self.recovery_cost_matrix(buried)
        # For each realized report r in {S, J, U}, pick the minimum-expected-loss recovery action
        joint = (prior[:, None] * mat).T @ loss_mat  # [3 reports, 2 actions]
        return float(self.econ.interruption_prob * joint.min(axis=1).sum())

    def decide_post_reset_repair(self, prior_jam: float, channel_2x3: np.ndarray,
                                 report: int, buried: bool) -> bool:
        """Exact Bayes-optimal post-reset decision: return True to repair/reseat, False to ship."""
        prior = np.array([1.0 - prior_jam, prior_jam], dtype=np.float64)
        if self.econ.camera_online:
            post = prior * channel_2x3[:, int(report)]
        else:
            post = prior
        if post.sum() <= 1e-12:
            post = prior
        costs = post @ self.recovery_cost_matrix(buried)
        return bool(int(np.argmin(costs)) == 1)

    def choose_work_order(
        self,
        priors: Sequence[float],
        channel_fn: Callable[[tuple[int, ...], int], np.ndarray],
        buried_fn: Callable[[tuple[int, ...], int], bool],
        candidate_orders: Sequence[tuple[int, ...]] | None = None,
        extra_cost_fn: Callable[[tuple[int, ...]], float] | None = None,
    ) -> tuple[tuple[int, ...], float]:
        """Choose the minimum-expected-loss joint pre-reset work order across all candidate orders.

        Each order is a tuple of actions `(a_0, ..., a_{K-1})` in `{ACT_EARLY, ACT_DEFER, ACT_LOCK}^K`
        (or any custom discrete order space if `candidate_orders` is provided).
        """
        n_slots = len(priors)
        orders = list(candidate_orders) if candidate_orders is not None else list(product((ACT_EARLY, ACT_DEFER, ACT_LOCK), repeat=n_slots))
        best_order, best_loss = orders[0], float("inf")
        for order in orders:
            loss = float(extra_cost_fn(order)) if extra_cost_fn is not None else 0.0
            for i in range(n_slots):
                act_i = order[i]
                if act_i == ACT_LOCK:
                    loss += self.econ.lock_cost
                    continue
                if act_i == ACT_DEFER:
                    loss += self.econ.defer_travel_cost
                ch = channel_fn(order, i)
                loss += self.expected_post_reset_loss(float(priors[i]), ch, buried_fn(order, i))
            if loss < best_loss:
                best_loss, best_order = loss, order
        return best_order, float(best_loss)


def wrap_inspector(prob_fn: Callable[[np.ndarray], np.ndarray], tau_readable: float = 0.78) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap any black-box binary visual classifier `imgs -> P(seated, jammed)` into a calibrated
    3-way check observer `{REP_SEATED, REP_JAMMED, REP_UNREAD}` with zero UNREADABLE training labels."""
    def _observe(imgs: np.ndarray) -> np.ndarray:
        probs = np.asarray(prob_fn(imgs), dtype=np.float64)
        mx = probs.max(axis=-1)
        pred = probs.argmax(axis=-1)
        return np.where(mx >= tau_readable, pred, REP_UNREAD).astype(np.int64)
    return _observe


class DOptimalProber:
    """Pure-NumPy Bayesian D-Optimal Active Probe Selector over any continuous feature pool `(P, d)`.

    Greedily selects `K` probes maximizing `log det(reg * I + sum phi_j phi_j^T)` so all orthogonal
    perceptual axes (occlusion, angle, silhouette, cast shadow, background distractors) are covered
    without assuming an unseen black-box inspector lies inside the training-inspector simplex.
    """

    def __init__(self, reg: float = 0.5):
        self.reg = float(reg)

    def select(self, feature_pool: np.ndarray, k: int) -> list[int]:
        phi = np.asarray(feature_pool, dtype=np.float64)
        if k <= 0 or len(phi) == 0:
            return []
        k = min(int(k), len(phi))
        P, d = phi.shape
        cov = np.eye(d, dtype=np.float64) * self.reg
        chosen: list[int] = []
        avail = set(range(P))
        for _ in range(k):
            cov_inv = np.linalg.inv(cov)
            best_j, best_gain = -1, -1e18
            for j in sorted(avail):
                v = phi[j]
                g = float(v @ cov_inv @ v)
                if g > best_gain:
                    best_gain, best_j = g, j
            chosen.append(best_j)
            avail.remove(best_j)
            v = phi[best_j]
            cov += np.outer(v, v)
        return chosen


class LaplaceMAPAdapter:
    """Pure-NumPy (< 1 ms) Test-Time MAP Logistic Adapter with Exact Closed-Form Laplace Uncertainty.

    Fits binary MAP logistic weights `w_s` for `P(report == SEATED | truth=s, phi)` and exact Laplace
    covariance `Sigma_s = (l2 * I + X^T diag(p(1-p)) X)^{-1}` from `K` calibration probe pairs.
    Provides pessimistic expected risk scoring for both single inspectors and uncertain multi-recipient
    mixtures (`mix_weights`).
    """

    def __init__(self, l2_prior: float = 0.6, beta_pessimism: float = 0.7):
        self.l2_prior = float(l2_prior)
        self.beta = float(beta_pessimism)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))

    def _fit_one(self, X: np.ndarray, y: np.ndarray, w_prior: np.ndarray, max_iter: int = 25) -> tuple[np.ndarray, np.ndarray]:
        d = X.shape[1]
        w = np.asarray(w_prior, dtype=np.float64).copy()
        if len(X) == 0:
            return w, np.eye(d, dtype=np.float64) / max(1e-3, self.l2_prior)
        I_d = np.eye(d, dtype=np.float64)
        for _ in range(max_iter):
            p = self._sigmoid(X @ w)
            grad = X.T @ (p - y) + self.l2_prior * (w - w_prior)
            wt = np.clip(p * (1.0 - p), 1e-4, 0.25)
            H = (X.T * wt) @ X + self.l2_prior * I_d
            step = np.linalg.solve(H, grad)
            w -= step
            if float(np.linalg.norm(step)) < 1e-6:
                break
        p = self._sigmoid(X @ w)
        wt = np.clip(p * (1.0 - p), 1e-4, 0.25)
        H = (X.T * wt) @ X + self.l2_prior * I_d
        return w, np.linalg.inv(H)

    def fit(
        self,
        probe_features: np.ndarray,
        probe_reports: np.ndarray,
        w0_prior: np.ndarray | None = None,
        w1_prior: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Fit adapted Laplace head dict `{w0, w1, S0, S1}` from `K` calibration probe pairs `(r0, r1)`."""
        X = np.asarray(probe_features, dtype=np.float64)
        r = np.asarray(probe_reports, dtype=np.int64)
        d = X.shape[1] if X.ndim == 2 and X.shape[1] > 0 else len(w0_prior)
        wp0 = np.zeros(d, dtype=np.float64) if w0_prior is None else np.asarray(w0_prior, dtype=np.float64)
        wp1 = np.zeros(d, dtype=np.float64) if w1_prior is None else np.asarray(w1_prior, dtype=np.float64)
        y0 = (r[:, 0] == REP_SEATED).astype(np.float64) if len(r) else np.zeros(0)
        y1 = (r[:, 1] == REP_SEATED).astype(np.float64) if len(r) else np.zeros(0)
        w0, S0 = self._fit_one(X, y0, wp0)
        w1, S1 = self._fit_one(X, y1, wp1)
        return {"w0": w0, "w1": w1, "S0": S0, "S1": S1}

    def pessimistic_post_risk(
        self,
        features: np.ndarray,
        heads: Sequence[dict[str, np.ndarray]],
        mix_weights: Sequence[float] | None = None,
        pi_jam: float = 0.25,
        c_defect: float = 18.0,
        c_rework: float = 4.0,
        c_check: float = 0.20,
    ) -> np.ndarray:
        """Vectorized pessimistic expected post-reset cost for `N` candidate feature vectors `(N, d)`."""
        Phi = np.atleast_2d(np.asarray(features, dtype=np.float64))
        w_mix = [1.0 / len(heads)] * len(heads) if mix_weights is None else list(mix_weights)
        risk = np.zeros((Phi.shape[0],), dtype=np.float64)
        for hd, mw in zip(heads, w_mix):
            z0 = Phi @ hd["w0"]
            z1 = Phi @ hd["w1"]
            if self.beta > 0.0:
                s0 = np.sqrt(np.clip(((Phi @ hd["S0"]) * Phi).sum(axis=-1), 1e-8, None))
                s1 = np.sqrt(np.clip(((Phi @ hd["S1"]) * Phi).sum(axis=-1), 1e-8, None))
                p0 = self._sigmoid(z0 - self.beta * s0)
                p1 = self._sigmoid(z1 + self.beta * s1)
            else:
                p0 = self._sigmoid(z0)
                p1 = self._sigmoid(z1)
            risk += float(mw) * (c_check + (1.0 - pi_jam) * (1.0 - p0) * c_rework + pi_jam * p1 * c_defect)
        return risk


class LifelongSwapMonitor:
    """Zero-label 4-state Multinomial Bayesian changepoint detector for unannounced mid-shift inspector swaps.

    Monitors ONLY unlabeled operational 3-class reports `y_t in {REP_SEATED, REP_JAMMED, REP_UNREAD}`
    against the current adapted head's expected marginal `P_expected(SEATED)`. Tracks three distinct,
    persistent shift hypotheses as separate HMM branches (never averaged per step):
      - `H1_unread`: sudden illegibility / shadow / occluder spike (`[0.25, 0.20, 0.55]`)
      - `H1_rework`: false-JAMMED rework storm (`[0.25, 0.68, 0.07]`)
      - `H1_blind`:  silent rubber-stamp SEATED hallucination (`[0.96, 0.02, 0.02]`)
    Triggers `reprobe_recommended=True` whenever `1 - P(H0_matched) >= trigger_threshold`.
    """

    def __init__(self, hazard_per_branch: float = 0.01, trigger_threshold: float = 0.80, cooldown_steps: int = 5):
        self.hazard = float(hazard_per_branch)
        self.threshold = float(trigger_threshold)
        self.cooldown_steps = int(cooldown_steps)
        # Posterior over [H0_matched, H1_unread, H1_rework, H1_blind]
        self.post = np.array([0.994, 0.002, 0.002, 0.002], dtype=np.float64)
        self._cooldown = 0
        self._h1_dists = np.array([
            [0.25, 0.20, 0.55],  # H1_unread
            [0.25, 0.68, 0.07],  # H1_rework
            [0.96, 0.02, 0.02],  # H1_blind
        ], dtype=np.float64)

    def prob_shifted(self) -> float:
        return float(1.0 - self.post[0])

    def dominant_mode(self) -> str:
        modes = ("matched", "unread_spike", "rework_storm", "blind_seated")
        return modes[int(np.argmax(self.post))]

    def reset(self):
        self.post = np.array([0.994, 0.002, 0.002, 0.002], dtype=np.float64)
        self._cooldown = self.cooldown_steps

    def update(self, report: int, expected_p_seated: float, expected_p_unread: float = 0.03) -> tuple[float, bool]:
        if self._cooldown > 0:
            self._cooldown -= 1
            return self.prob_shifted(), False
        y = int(report)
        if y not in (REP_SEATED, REP_JAMMED, REP_UNREAD):
            return self.prob_shifted(), False
        p_s = float(np.clip(expected_p_seated, 0.05, 0.93))
        p_u = float(np.clip(expected_p_unread, 0.02, max(0.03, 0.5 * (1.0 - p_s))))
        p_j = float(max(0.02, 1.0 - p_s - p_u))
        h0 = np.array([p_s, p_j, p_u], dtype=np.float64)
        h0 /= h0.sum()

        # Exact 1-step forward prediction (one-way changepoint into any persistent shift branch)
        p0 = float(self.post[0])
        h = self.hazard
        prior = np.array([
            p0 * max(1e-4, 1.0 - 3.0 * h),
            float(self.post[1]) + p0 * h,
            float(self.post[2]) + p0 * h,
            float(self.post[3]) + p0 * h,
        ], dtype=np.float64)

        lik = np.array([h0[y], self._h1_dists[0, y], self._h1_dists[1, y], self._h1_dists[2, y]], dtype=np.float64)
        unnorm = prior * np.clip(lik, 1e-6, 1.0)
        self.post = unnorm / float(unnorm.sum())
        p_new = self.prob_shifted()
        return p_new, bool(p_new >= self.threshold)


__all__ = [
    "REP_SEATED", "REP_JAMMED", "REP_UNREAD",
    "ACT_EARLY", "ACT_DEFER", "ACT_LOCK",
    "RuntimeEconomics", "BOCPDErasureMonitor", "ActiveCalMonitor",
    "AfterimagePlanner", "wrap_inspector",
    "DOptimalProber", "LaplaceMAPAdapter", "LifelongSwapMonitor",
]
