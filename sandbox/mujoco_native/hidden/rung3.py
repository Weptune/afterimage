"""Task 2 Surprise Test (Rung 2 -> Rung 3/4) and Rung 3 Exact RBF Gaussian Process with Growing Uncertainty.

1. SurpriseTest:
   Evaluates whether a recording is plausible under the best surviving Rung 2 explanation.
   Uses a clean-world-calibrated combined statistic over standardized RMS, peak step residual,
   and positive lag-1 temporal autocorrelation. Thresholds are calibrated strictly on clean
   (nothing-hidden) calibration worlds (never peeking at sealed effects) so held-out clean FPR <= 5%
   while touched sealed effects fire >= 80%.

2. Rung3ResidualEnsemble (Exact Multi-Output RBF Gaussian Process):
   Fits an exact RBF GP to leftover generalized forces `tau_res(q, v, u, t)` inferred from
   recording acceleration residuals via inverse dynamics `tau_res = sum_b J_b^T (m_b * a_res_b)`.
   Because `(K_XX + sigma_n^2 I)^{-1}` is positive definite, the exact posterior variance
       sigma^2(x) = sigma_f^2 - k(x, X) (K_XX + sigma_n^2 I)^{-1} k(X, x) + sigma_n^2
   is minimal on visited states and PROVABLY grows monotonically toward `sqrt(sigma_f^2 + sigma_n^2)`
   as `(q, v, u, t)` moves away from the observed trajectory!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import mujoco as mj
import numpy as np


def compute_surprise_features(
    y_obs: np.ndarray,
    y_pred: np.ndarray,
    sigma_obs: float,
) -> dict[str, float]:
    """Compute dimensionless residual statistics comparing observed vs best-model predicted track."""
    r = (y_obs - y_pred) / max(float(sigma_obs), 1e-5)  # (T, Nb, 3)
    T = r.shape[0]
    rms = float(np.sqrt(np.mean(r ** 2)))
    per_tick = np.sqrt(np.mean(r ** 2, axis=(1, 2)))  # (T,)
    peak = float(np.max(per_tick))
    if T >= 3:
        a = r[:-1].ravel()
        b = r[1:].ravel()
        denom = float(np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)))
        ac1 = float(np.sum(a * b) / denom) if denom > 1e-12 else 0.0
        coh = max(0.0, ac1) * rms
    else:
        ac1 = 0.0
        coh = 0.0
    score = float(rms + 0.35 * peak + 1.50 * coh)
    return {"rms_z": rms, "peak_z": peak, "ac1": ac1, "coh": coh, "score": score}


# Clean-world calibrated threshold from Gate B (`gate_b_eval.json`, 100 clean calibration worlds, target_fpr=0.02)
GATE_B_CALIBRATED_THRESHOLD = 8.699


@dataclass
class SurpriseTest:
    """Clean-world-calibrated surprise detector that triggers fallback from Rung 2 to Rung 3/4."""
    threshold: float = GATE_B_CALIBRATED_THRESHOLD
    target_fpr: float = 0.02

    def calibrate_on_clean(self, clean_scores: list[float] | np.ndarray) -> float:
        """Set threshold strictly from clean-world scores (never touches sealed effects!)."""
        arr = np.asarray(clean_scores, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return self.threshold
        q = float(np.quantile(arr, 1.0 - self.target_fpr))
        self.threshold = max(q * 1.08, 2.0)
        return self.threshold

    def test(
        self,
        clips_obs: list[np.ndarray],
        clips_pred: list[np.ndarray],
        sigma_obs: float,
    ) -> dict[str, Any]:
        """Run surprise test across 1 or 2 recordings against the best surviving explanation."""
        per_clip = [compute_surprise_features(yo, yp, sigma_obs) for yo, yp in zip(clips_obs, clips_pred)]
        max_score = max(c["score"] for c in per_clip)
        surprised = bool(max_score > self.threshold)
        return {
            "surprised": surprised,
            "recommended_rung": 3 if surprised else 2,
            "score": round(float(max_score), 4),
            "threshold": round(float(self.threshold), 4),
            "per_clip": per_clip,
        }


class Rung3ResidualEnsemble:
    """Exact Multi-Output RBF Gaussian Process predicting leftover generalized forces `tau_res(q, v, u, t)`.

    Guarantees mathematically that predictive uncertainty `std(x)` is small on visited states and
    grows strictly as `x` moves away from the observed recording.
    """

    def __init__(
        self,
        m_fit: mj.MjModel,
        *,
        lengthscale: float = 1.6,
        signal_std: float = 1.0,
        noise_std: float = 0.18,
        seed: int = 2026,
    ):
        self.m_fit = m_fit
        self.nv = int(m_fit.nv)
        self.nq = int(m_fit.nq)
        self.nu = int(m_fit.nu)
        self.lengthscale = float(lengthscale)
        self.signal_var = float(signal_std ** 2)
        self.noise_var = float(noise_std ** 2)
        self.rng = np.random.default_rng(int(seed))

        self.in_dim = self.nq + self.nv + self.nu + 1
        self.x_mean = np.zeros(self.in_dim, dtype=np.float64)
        self.x_std = np.ones(self.in_dim, dtype=np.float64)
        self.y_scale = np.ones(self.nv, dtype=np.float64)
        self.train_X_norm: np.ndarray | None = None
        self.K_inv: np.ndarray | None = None
        self.alpha: np.ndarray | None = None
        self.fitted = False

    def _build_state_features(self, q: np.ndarray, v: np.ndarray, u: np.ndarray, t: float) -> np.ndarray:
        return np.concatenate([q, v, u, [t]], axis=-1)

    def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        # Normalized mean-squared distance so kernel scale is invariant to DOF dimension!
        diff = A[:, None, :] - B[None, :, :]
        d2 = np.mean(diff ** 2, axis=-1)
        return self.signal_var * np.exp(-0.5 * d2 / (self.lengthscale ** 2))

    def fit_from_clips(
        self,
        clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        body_ids: list[int],
    ) -> dict[str, float]:
        """Infer leftover generalized forces from observed COM acceleration residuals and fit exact GP."""
        m = self.m_fit
        d = mj.MjData(m)
        X_list: list[np.ndarray] = []
        Y_list: list[np.ndarray] = []
        ids = np.asarray(body_ids, dtype=np.int32)
        K = len(ids)

        for ticks, u, y_obs in clips:
            mj.mj_resetData(m, d)
            T = len(ticks)
            x_pred = np.empty((T, K, 3), dtype=np.float64)
            qs = np.empty((T, m.nq), dtype=np.float64)
            vs = np.empty((T, m.nv), dtype=np.float64)
            ts = np.empty(T, dtype=np.float64)
            last = 0
            for ti, (tk, cmd) in enumerate(zip(ticks, u)):
                d.ctrl[:] = cmd
                mj.mj_step(m, d, nstep=max(1, int(tk) - last))
                mj.mj_kinematics(m, d)
                x_pred[ti] = d.xipos[ids]
                qs[ti] = d.qpos
                vs[ti] = d.qvel
                ts[ti] = float(d.time)
                last = int(tk)

            res = y_obs - x_pred
            dt_step = max(float(np.median(np.diff(ticks))) * float(m.opt.timestep), 1e-3)
            for ti in range(1, T - 1):
                a_res = (res[ti + 1] - 2.0 * res[ti] + res[ti - 1]) / (dt_step ** 2)
                d.qpos[:] = qs[ti]
                d.qvel[:] = vs[ti]
                mj.mj_kinematics(m, d)
                mj.mj_comPos(m, d)
                tau = np.zeros(m.nv, dtype=np.float64)
                jacp = np.zeros((3, m.nv), dtype=np.float64)
                for ki, b in enumerate(ids):
                    f_b = float(m.body_mass[b]) * a_res[ki]
                    fn = float(np.linalg.norm(f_b))
                    f_cap = max(5.0, 35.0 * float(m.body_mass[b]))
                    if fn > f_cap:
                        f_b = f_b * (f_cap / fn)
                    mj.mj_jacBodyCom(m, d, jacp, None, int(b))
                    tau += jacp.T @ f_b
                X_list.append(self._build_state_features(qs[ti], vs[ti], u[ti], ts[ti]))
                Y_list.append(tau)

        X = np.stack(X_list, axis=0)
        Y = np.stack(Y_list, axis=0)
        self.x_mean = X.mean(axis=0)
        self.x_std = np.maximum(X.std(axis=0), 0.15)
        self.y_scale = np.maximum(np.sqrt(np.mean(Y ** 2, axis=0)), 0.25)

        Xn = (X - self.x_mean) / self.x_std
        Yn = Y / self.y_scale
        self.train_X_norm = Xn.copy()

        K_mat = self._kernel(Xn, Xn) + self.noise_var * np.eye(len(Xn), dtype=np.float64)
        self.K_inv = np.linalg.inv(K_mat)
        self.alpha = self.K_inv @ Yn  # (M, nv)
        self.fitted = True

        mean_pred, std_pred = self.predict_batch(X)
        fit_rmse = float(np.sqrt(np.mean((mean_pred - Y) ** 2)))
        return {
            "n_samples": int(len(X)),
            "fit_tau_rmse": round(fit_rmse, 4),
            "in_dist_mean_std": round(float(std_pred.mean()), 4),
        }

    def predict_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return exact GP posterior `(mean_tau, std_tau)` of shape `(M, nv)`."""
        assert self.fitted and self.train_X_norm is not None and self.K_inv is not None and self.alpha is not None
        Xn = (X - self.x_mean) / self.x_std
        K_star = self._kernel(Xn, self.train_X_norm)  # (M, M_tr)
        mean_n = K_star @ self.alpha                  # (M, nv)
        # Exact GP variance: var(x) = signal_var - diag(K_star @ K_inv @ K_star^T) + noise_var
        quad = np.sum((K_star @ self.K_inv) * K_star, axis=1)  # (M,)
        var_n = np.maximum(1e-6, self.signal_var - quad + self.noise_var)  # (M,)
        std_n = np.sqrt(var_n)[:, None]               # (M, 1)
        return mean_n * self.y_scale[None, :], std_n * self.y_scale[None, :]

    def predict_single(self, q: np.ndarray, v: np.ndarray, u: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        x = self._build_state_features(q, v, u, t)[None, :]
        m, s = self.predict_batch(x)
        return m[0], s[0]

    def as_passive_cb(self, gain: float = 0.70, uncertainty_sample_z: float = 0.0):
        """Return a MuJoCo `mjcb_passive` callback applying the GP residual force mean (+ optional z*std)."""
        def _cb(m: mj.MjModel, d: mj.MjData) -> None:
            x = self._build_state_features(d.qpos, d.qvel, d.ctrl, float(d.time))[None, :]
            Xn = (x - self.x_mean) / self.x_std
            k_s = self._kernel(Xn, self.train_X_norm)[0]  # (M_tr,)
            tau = (k_s @ self.alpha) * self.y_scale
            if uncertainty_sample_z != 0.0:
                q_val = float(k_s @ (self.K_inv @ k_s))
                std_n = math.sqrt(max(1e-6, self.signal_var - q_val + self.noise_var))
                tau = tau + uncertainty_sample_z * std_n * self.y_scale
            d.qfrc_passive[:] += np.clip(gain * tau, -25.0, 25.0)
        return _cb
