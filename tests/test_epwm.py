"""Pure-NumPy unit tests for Path 1 & Path 2 Self-Calibrating EPWM (no PyTorch required)."""
from __future__ import annotations

import unittest
import numpy as np

from scripts.check_epwm import ALL_PERMS, PHYS4, verify_path1, verify_path2


def _pu_deconv_numpy(d0_cal, d1_cal, wait_bins, act_bins, r_bar=0.6375, alpha0=6.0, alpha1=6.0):
    n_bins = len(d0_cal)
    cw = np.bincount(wait_bins, minlength=n_bins).astype(np.float64)
    ca = np.bincount(act_bins, minlength=n_bins).astype(np.float64)
    d0_on = (alpha0 * d0_cal + cw) / (alpha0 + len(wait_bins))
    d0_on = np.clip(d0_on, 1e-3, 1.0)
    d0_on /= d0_on.sum()
    p_act = ca / len(act_bins)
    d1_est = np.clip((p_act - (1.0 - r_bar) * d0_on) / r_bar, 0.0, 1.0)
    d1_est /= d1_est.sum()
    eff_n1 = r_bar * len(act_bins)
    d1_on = (alpha1 * d1_cal + eff_n1 * d1_est) / (alpha1 + eff_n1)
    d1_on = np.clip(d1_on, 1e-3, 1.0)
    d1_on /= d1_on.sum()
    return d0_on, d1_on


def _ctx_numpy(w, cal0, cal1):
    a = np.concatenate([cal0, cal1], axis=-1)
    return np.stack([
        w.mean(-1), w.std(-1), np.median(w, -1), np.quantile(w, 0.75, -1), w.max(-1), (w > 0.36).mean(-1),
        a.mean(-1), a.std(-1), np.quantile(a, 0.75, -1), (a > 0.82).mean(-1),
    ], axis=-1)


class TestEPWM(unittest.TestCase):
    def test_r_bar_permutation_invariance(self):
        vals = [float(np.mean(PHYS4[:2, ALL_PERMS[p]])) for p in range(24)]
        for v in vals:
            self.assertAlmostEqual(v, 0.6375, places=12)

    def test_pu_deconvolution_identifiability_recovery(self):
        rng = np.random.default_rng(12345)
        d0_cal = np.array([0.90, 0.05, 0.049, 0.001])
        d1_cal = np.array([0.001, 0.001, 0.001, 0.997])
        # Simulated OOD shift: BOTH d0 and d1 shift heavily into bin 2!
        d0_true = np.array([0.23, 0.22, 0.54, 0.01])
        d1_true = np.array([0.02, 0.02, 0.48, 0.48])
        r_bar = 0.6375
        p_act_true = r_bar * d1_true + (1.0 - r_bar) * d0_true

        wb = rng.choice(4, size=4000, p=d0_true)
        ab = rng.choice(4, size=4000, p=p_act_true)
        d0_hat, d1_hat = _pu_deconv_numpy(d0_cal, d1_cal, wb, ab, r_bar=r_bar)
        self.assertLess(float(np.abs(d0_hat - d0_true).sum()), 0.06)
        self.assertLess(float(np.abs(d1_hat - d1_true).sum()), 0.08)

    def test_channel_ctx_exact_permutation_invariance(self):
        rng = np.random.default_rng(54321)
        w = rng.uniform(0.0, 1.0, size=(16, 8))
        cal0 = rng.uniform(0.0, 1.0, size=(16, 4))
        cal1 = rng.uniform(0.0, 1.0, size=(16, 4))
        base = _ctx_numpy(w, cal0, cal1)
        for p in ALL_PERMS:
            perm_ctx = _ctx_numpy(w, cal0[:, p], cal1[:, p])
            np.testing.assert_allclose(perm_ctx, base, atol=1e-12)

    def test_archived_path1_verified(self):
        p1 = verify_path1()
        self.assertEqual(p1["part1a_online_wait_self_cal"]["n_episodes"], 512)
        self.assertEqual(p1["part1b_multisession_remap"]["K_rooms"], 16)

    def test_archived_path2_verified(self):
        p2 = verify_path2()
        self.assertEqual(len(p2["ckpt_hashes"]), 12)
        self.assertEqual(p2["n_episodes"], 256)


if __name__ == "__main__":
    unittest.main()
