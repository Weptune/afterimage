import unittest
import numpy as np
import torch

from afterimage import matched_history as mh
from afterimage.model import WorldModel

SHAPE = (32, 48)


def tiny():
    torch.manual_seed(0)
    return WorldModel(SHAPE, 8, 16, 8, observation_head="layernorm").eval()


class MatchedHistoryTests(unittest.TestCase):
    def test_sham_is_orthogonal_per_world_and_norm_matched(self):
        m = tiny()
        direction = mh.fit_wall_direction(m, range(900_000, 900_012), blind=3, shape=SHAPE)
        um_a, uz_a = mh.sample_world_sham(direction, 1_800_000)
        um_b, uz_b = mh.sample_world_sham(direction, 1_800_001)
        self.assertAlmostEqual(float(np.dot(direction["u_wall_m"], um_a)), 0.0, places=10)
        self.assertAlmostEqual(float(np.dot(direction["u_wall_z"], uz_a)), 0.0, places=10)
        self.assertFalse(np.allclose(um_a, um_b))

        ag, *_ = mh._run_prefix(m, 1_800_000, 1_800_000, blind=3, shape=SHAPE)
        states, norms = mh.build_arm_states(ag.state, direction, world_seed=1_800_000, edit_scale=1.5)
        self.assertAlmostEqual(norms["sham_pos"]["mem"], norms["wall"]["mem"], places=5)
        self.assertAlmostEqual(norms["sham_pos"]["lat"], norms["wall"]["lat"], places=5)
        self.assertAlmostEqual(norms["sham_neg"]["mem"], norms["no_wall"]["mem"], places=5)
        self.assertAlmostEqual(norms["sham_neg"]["lat"], norms["no_wall"]["lat"], places=5)
        for st in states.values():
            self.assertLessEqual(float(st.memory.abs().max()), 1.0)
            self.assertLessEqual(float(st.latent.abs().max()), 1.0)

    def test_matched_assay_preserves_pixel_hashes_and_replays_deterministically(self):
        m = tiny()
        rows_a, _ = mh.run_matched_assay(
            m, n_probe=12, n_calib=12, n_worlds=6, blind=3, shape=SHAPE, dev_base=1_800_000, persistence=0.0
        )
        rows_b, _ = mh.run_matched_assay(
            m, n_probe=12, n_calib=12, n_worlds=6, blind=3, shape=SHAPE, dev_base=1_800_000, persistence=0.0
        )
        self.assertEqual(len(rows_a), 18)
        self.assertTrue(all(r["same_real_inputs"] for r in rows_a))
        self.assertEqual(rows_a[0]["observation_trace"], rows_b[0]["observation_trace"])
        self.assertAlmostEqual(rows_a[0]["post"]["wall"]["p_common"], rows_b[0]["post"]["wall"]["p_common"], places=12)

        summ = mh.summarize_matched_history(rows_a, min_pre_shift=0.0, boots=200)
        self.assertTrue(summ["all_same_real_inputs"])
        self.assertLess(summ["manipulation"]["max_sham_norm_mismatch"], 1e-5)
        self.assertEqual(summ["manipulation"]["n_worlds"], 6)
        self.assertIn("precontact", summ["calibration"])
        self.assertIn("direct", summ["calibration"]["postcontact"])
        self.assertIn("native_mse_center", summ["conditions"]["direct"]["all"]["native_forecast"])

    def test_summary_detects_signed_carryover_and_not_sham(self):
        rng = np.random.default_rng(7)
        rows = []
        for i in range(40):
            y = int(i % 2)
            base_p = 0.85 if y == 1 else 0.15
            p_wall = min(0.99, base_p + 0.30)
            p_no = max(0.01, base_p - 0.30)
            jit = float(rng.normal(0.0, 0.01))
            arm_post = {
                "base": {"p_common": base_p, "p_latent": base_p, "native_mse_center": 0.02, "native_mse_full": 0.02, "decode_mse_center": 0.02},
                "wall": {"p_common": p_wall, "p_latent": p_wall, "native_mse_center": 0.01 if y == 1 else 0.05, "native_mse_full": 0.02, "decode_mse_center": 0.02},
                "no_wall": {"p_common": p_no, "p_latent": p_no, "native_mse_center": 0.05 if y == 1 else 0.01, "native_mse_full": 0.02, "decode_mse_center": 0.02},
                "sham_pos": {"p_common": base_p + jit, "p_latent": base_p + jit, "native_mse_center": 0.02, "native_mse_full": 0.02, "decode_mse_center": 0.02},
                "sham_neg": {"p_common": base_p - jit, "p_latent": base_p - jit, "native_mse_center": 0.02, "native_mse_full": 0.02, "decode_mse_center": 0.02},
            }
            arm_pre = {
                a: {"p_common": 0.8 if a == "wall" else (0.2 if a == "no_wall" else 0.5),
                    "p_latent": 0.8 if a == "wall" else (0.2 if a == "no_wall" else 0.5),
                    "other_headings": {"-6": 0.5, "-2": 0.5, "2": 0.5, "6": 0.5},
                    "delta_norm": {"mem": 0.5 if a != "base" else 0.0, "lat": 0.5 if a != "base" else 0.0, "total": 0.7}}
                for a in mh.ARMS
            }
            rows.append({
                "seed": i, "fingerprint": f"fp-{i}", "recontact": "direct",
                "truth": y, "truth_precontact": y, "same_real_inputs": True,
                "pre": arm_pre, "pre_shift_common": 0.6, "pre_shift_latent": 0.6,
                "pre_sham_shift_common": 0.0, "pre_sham_shift_latent": 0.0,
                "off_heading_abs_shift_wall": 0.0, "off_heading_abs_shift_sham": 0.0,
                "post": arm_post,
            })
        s = mh.summarize_matched_history(rows, boots=500)
        d = s["conditions"]["direct"]["all"]["latent"]
        self.assertGreater(d["signed_prob_shift_wall"]["ci95"][0], 0.3)
        self.assertLess(abs(d["signed_prob_shift_sham"]["mean"]), 0.02)
        self.assertGreater(d["abs_prob_wall_minus_sham"]["ci95"][0], 0.3)
        self.assertGreater(d["brier_conflict_minus_agree"]["ci95"][0], 0.05)
        self.assertGreater(s["conditions"]["direct"]["all"]["native_forecast"]["native_mse_center"]["conflict_minus_agree"]["ci95"][0], 0.03)


if __name__ == "__main__":
    unittest.main()
