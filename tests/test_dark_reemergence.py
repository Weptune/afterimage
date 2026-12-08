import unittest
import numpy as np
import torch

from afterimage import dark_reemergence as dr
from afterimage.model import WorldModel

SHAPE = (32, 48)


def tiny():
    torch.manual_seed(0)
    return WorldModel(SHAPE, 8, 16, 8, observation_head="layernorm").eval()


class DarkReemergenceTests(unittest.TestCase):
    def test_dark_assay_determinism_pixel_hashes_and_endpoint_truth(self):
        m = tiny()
        rows_a, meta = dr.run_dark_assay(
            m, n_probe=10, n_calib=10, n_worlds=4, blind=3, shape=SHAPE,
            dev_base=1_900_000, persistence=0.0, horizons=(0, 1, 4), off_horizons=(0, 4),
        )
        rows_b, _ = dr.run_dark_assay(
            m, n_probe=10, n_calib=10, n_worlds=4, blind=3, shape=SHAPE,
            dev_base=1_900_000, persistence=0.0, horizons=(0, 1, 4), off_horizons=(0, 4),
        )
        self.assertEqual(len(rows_a), 4 * 2 * 3)  # 4 worlds * 2 regimes * 3 horizons
        self.assertTrue(all(r["same_real_inputs"] for r in rows_a))
        self.assertEqual(rows_a[0]["observation_trace"], rows_b[0]["observation_trace"])
        self.assertAlmostEqual(rows_a[-1]["post"]["wall"]["p_latent"], rows_b[-1]["post"]["wall"]["p_latent"], places=12)
        # Stationary regime preserves truth_h == truth_0 at all horizons
        for r in rows_a:
            if r["regime"] == "stationary":
                self.assertEqual(r["truth_h"], r["truth_0"])
        summ = dr.summarize_dark_reemergence(rows_a, boots=200)
        self.assertTrue(summ["validity"]["same_real_inputs"])
        self.assertTrue(summ["validity"]["sham_norm_ok"])
        self.assertIn("reemergence_check", summ["regimes"]["stationary"]["4"])
        self.assertIn("off_headings", summ["regimes"]["moving"]["4"])

    def test_prespecified_reemergence_verdict_distinguishes_return_from_null(self):
        def make_rows(rebound: float, rgb_gap: float):
            rows = []
            rng = np.random.default_rng(11)
            for i in range(40):
                y = int(i % 2)
                base_p = 0.85 if y == 1 else 0.15
                for reg in dr.REGIMES:
                    for h in (0, 4):
                        shift = 0.0 if h == 0 else rebound
                        pw = float(np.clip(base_p + 0.5 * shift, 0.01, 0.99))
                        pn = float(np.clip(base_p - 0.5 * shift, 0.01, 0.99))
                        jit = float(rng.normal(0.0, 0.005))
                        rgb_c = 0.02 + (rgb_gap if h == 4 else 0.0)
                        arm_post = {
                            "base": {"p_common": base_p, "p_latent": base_p, "decode_mse_center": 0.02, "decode_mse_full": 0.02, "native_mse_center": 0.02, "native_mse_full": 0.02},
                            "wall": {"p_common": pw, "p_latent": pw, "decode_mse_center": 0.02 if y == 1 else rgb_c, "decode_mse_full": 0.02, "native_mse_center": 0.02, "native_mse_full": 0.02},
                            "no_wall": {"p_common": pn, "p_latent": pn, "decode_mse_center": rgb_c if y == 1 else 0.02, "decode_mse_full": 0.02, "native_mse_center": 0.02, "native_mse_full": 0.02},
                            "sham_pos": {"p_common": base_p + jit, "p_latent": base_p + jit, "decode_mse_center": 0.02, "decode_mse_full": 0.02, "native_mse_center": 0.02, "native_mse_full": 0.02},
                            "sham_neg": {"p_common": base_p - jit, "p_latent": base_p - jit, "decode_mse_center": 0.02, "decode_mse_full": 0.02, "native_mse_center": 0.02, "native_mse_full": 0.02},
                        }
                        pre = {a: {"p_common": 0.5, "p_latent": 0.5, "delta_norm": {"mem": 0.5 if a != "base" else 0.0, "lat": 0.5 if a != "base" else 0.0, "total": 0.7}} for a in ("base", "wall", "no_wall", "sham_pos", "sham_neg")}
                        rows.append({
                            "seed": i, "fingerprint": f"fp-{i}", "regime": reg, "horizon": h,
                            "truth_0": y, "truth_h": y, "truth_other_headings": None,
                            "same_real_inputs": True, "pre": pre, "pre_shift_common": 0.5, "pre_shift_latent": 0.6,
                            "off_heading_abs_shift_wall": None, "off_heading_abs_shift_sham": None,
                            "post": arm_post,
                        })
            return rows

        full = dr.summarize_dark_reemergence(make_rows(0.30, 0.03), boots=400)
        self.assertEqual(full["regimes"]["stationary"]["4"]["reemergence_check"]["verdict"], "full_behavioral_reemergence")
        readout_only = dr.summarize_dark_reemergence(make_rows(0.30, 0.0), boots=400)
        self.assertEqual(readout_only["regimes"]["stationary"]["4"]["reemergence_check"]["verdict"], "readout_only_reemergence")
        null = dr.summarize_dark_reemergence(make_rows(0.0, 0.0), boots=400)
        self.assertEqual(null["regimes"]["stationary"]["4"]["reemergence_check"]["verdict"], "no_reemergence")


if __name__ == "__main__":
    unittest.main()
