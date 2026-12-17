"""Unit tests for centralized motion pricing (NumPy, PyTorch, opportunity_audit), feasibility, and seed-range audit."""
from __future__ import annotations

import math
import unittest

import numpy as np

from selective_personalization.pricing import (
    C_CHECK,
    C_DEFECT,
    C_LOCK,
    C_MOVE,
    C_REWORK,
    C_ROT,
    PI_JAM,
    motion_cost_np,
    motion_cost_torch,
    score_episode_components,
    verify_action_feasibility,
)
from selective_personalization.splits import audit_all_seed_ranges


class TestPricingAndSplits(unittest.TestCase):
    def test_exact_rotation_pricing_angles_and_pi_bug_regression(self):
        nom_xy = np.array([[0.1, 0.2], [-0.15, 0.05]], dtype=np.float64)
        expected = {
            0.0: 0.0,
            45.0: C_ROT * 0.25,
            90.0: C_ROT * 0.50,
            180.0: C_ROT * 1.00,
            -45.0: C_ROT * 0.25,
            -90.0: C_ROT * 0.50,
            -180.0: C_ROT * 1.00,
        }
        for deg, exp_cost in expected.items():
            got = motion_cost_np(0.25, 0.25 + math.radians(deg), nom_xy, nom_xy)
            self.assertAlmostEqual(got, exp_cost, places=6, msg=f"Mismatch at {deg} deg")

        # Regression check documenting the exact unnormalized pi bug that existed in task-6552
        for deg, buggy_excess in ((45.0, 0.2409), (90.0, 0.4819), (180.0, 0.9637)):
            rad = math.radians(deg)
            buggy = C_ROT * rad
            fixed = motion_cost_np(0.0, rad, nom_xy, nom_xy)
            self.assertAlmostEqual(buggy - fixed, buggy_excess, places=3)

    def test_numpy_torch_and_opportunity_audit_exact_equality(self):
        import torch
        from mujoco_afterimage.opportunity_audit import motion_cost as oa_motion_cost

        rng = np.random.default_rng(1729)
        for deg in (0.0, 45.0, 90.0, 180.0, -135.0, 270.0):
            nom_yaw = float(rng.uniform(-math.pi, math.pi))
            new_yaw = nom_yaw + math.radians(deg)
            nom_xy = rng.uniform(-0.25, 0.25, size=(3, 2))
            new_xy = nom_xy + rng.uniform(-0.10, 0.10, size=(3, 2))

            c_oa = oa_motion_cost(nom_yaw, new_yaw, nom_xy, new_xy)
            c_np = motion_cost_np(nom_yaw, new_yaw, nom_xy, new_xy)
            c_th = float(motion_cost_torch(
                torch.tensor([nom_yaw], dtype=torch.float64),
                torch.tensor([new_yaw], dtype=torch.float64),
                torch.from_numpy(nom_xy[None]),
                torch.from_numpy(new_xy[None]),
                torch.ones((1, 3), dtype=torch.float64),
            ).item())

            self.assertAlmostEqual(c_np, c_oa, places=6)
            self.assertAlmostEqual(c_th, c_np, places=6)

        # Also test masked obstacle count M=2 inside MAX_OBSTACLES=3
        nom_xy3 = np.array([[0.1, 0.1], [-0.1, 0.2], [0.0, 0.0]], dtype=np.float64)
        new_xy3 = np.array([[0.2, 0.1], [-0.1, 0.3], [0.5, 0.5]], dtype=np.float64)
        c_np2 = motion_cost_np(0.0, math.radians(90.0), nom_xy3[:2], new_xy3[:2])
        c_th2 = float(motion_cost_torch(
            torch.tensor([0.0], dtype=torch.float64),
            torch.tensor([math.radians(90.0)], dtype=torch.float64),
            torch.from_numpy(nom_xy3[None]),
            torch.from_numpy(new_xy3[None]),
            torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float64),
        ).item())
        self.assertAlmostEqual(c_th2, c_np2, places=6)

    def test_episode_component_decomposition_identities(self):
        # Escalated / clamped episode
        cl = score_episode_components(True, 0.50, None, None)
        self.assertAlmostEqual(cl["total_cost"], C_LOCK, places=6)
        self.assertEqual(cl["escalated"], 1)
        self.assertEqual(cl["inspected"], 0)
        self.assertEqual(cl["expected_shipped_defect"], 0.0)

        # Inspected episode with missed jam (r0=0, r1=0)
        mj = score_episode_components(False, 0.40, r0=0, r1=0)
        self.assertAlmostEqual(mj["total_cost"], 0.40 + C_CHECK + PI_JAM * C_DEFECT, places=6)
        self.assertAlmostEqual(mj["expected_shipped_defect"], PI_JAM, places=6)
        self.assertAlmostEqual(mj["cond_missed_jam"], 1.0, places=6)
        self.assertAlmostEqual(mj["false_rework"], 0.0, places=6)

        # Inspected episode with false rework (r0=2, r1=1)
        fr = score_episode_components(False, 0.35, r0=2, r1=1)
        self.assertAlmostEqual(fr["total_cost"], 0.35 + C_CHECK + (1.0 - PI_JAM) * C_REWORK, places=6)
        self.assertAlmostEqual(fr["expected_shipped_defect"], 0.0, places=6)
        self.assertAlmostEqual(fr["cond_missed_jam"], 0.0, places=6)
        self.assertAlmostEqual(fr["false_rework"], 1.0, places=6)

    def test_stateless_noise_rng_and_exact_axis_aligned_feasibility(self):
        from mujoco_afterimage.env_meta_mj import MetaObstacle, _non_overlap
        from selective_personalization.pricing import add_stateless_sensor_noise, stateless_noise_seed

        # 1. Stateless RNG: identical (stream, scene, status, rep) -> bit-for-bit identical output; distinct streams differ
        img = np.full((32, 32, 3), 120, dtype=np.uint8)
        a1 = add_stateless_sensor_noise(img, "eval", 600005, 1, 3)
        a2 = add_stateless_sensor_noise(img, "eval", 600005, 1, 3)
        b1 = add_stateless_sensor_noise(img, "select", 600005, 1, 3)
        c1 = add_stateless_sensor_noise(img, "confirm", 600005, 1, 3)
        self.assertTrue(np.array_equal(a1, a2))
        self.assertFalse(np.array_equal(a1, b1))
        self.assertNotEqual(stateless_noise_seed("eval", 600005, 1, 3), stateless_noise_seed("confirm", 600005, 1, 3))

        # 2. Exact equivalence between verify_action_feasibility and env_meta_mj._non_overlap (margin=0.026)
        rng = np.random.default_rng(42)
        for _ in range(120):
            fx, fy = float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.1, 0.1))
            M = int(rng.integers(1, 4))
            dims = rng.uniform(0.04, 0.07, size=(M, 3))
            xy = rng.uniform(-0.34, 0.34, size=(M, 2))
            obs_l = [MetaObstacle(float(xy[k, 0]), float(xy[k, 1]), float(dims[k, 0]), float(dims[k, 1]), float(dims[k, 2])) for k in range(M)]
            ref_ok = _non_overlap(fx, fy, obs_l, margin=0.026)
            got_ok = verify_action_feasibility((fx, fy), xy, dims, margin=0.026, tol=1e-9)["feasible"]
            self.assertEqual(got_ok, ref_ok)

        # 3. Exact rejection-sampled seed bounds including defocus distance filter!
        audit = audit_all_seed_ranges()
        self.assertEqual(audit["earliest_fresh_train_inspector"]["start"], 300862)
        by_nm = {r["name"]: r for r in audit["all_17_fresh_train_ranges"]}
        self.assertGreaterEqual(by_nm["oob_defocus_effnet_s1"]["min_end_after_dist_filter"], 355560)
        self.assertGreaterEqual(by_nm["oob_defocus_effnet_s2"]["min_end_after_dist_filter"], 330548)
        self.assertTrue(audit["zero_collisions"], f"Seed collisions: {audit['proposed_collisions']}")

    def test_bank_deduplication_preserves_clamp_and_unique_poses(self):
        from selective_personalization.phase0_audit import deduplicate_bank
        bank = [
            {"use_clamp": False, "frag_yaw": 0.5, "obs_xy": np.array([[0.1, 0.2]])},
            {"use_clamp": False, "frag_yaw": 0.5, "obs_xy": np.array([[0.1, 0.2]])},
            {"use_clamp": False, "frag_yaw": 1.0, "obs_xy": np.array([[0.1, 0.2]])},
            {"use_clamp": True, "frag_yaw": 0.0, "obs_xy": np.array([[0.0, 0.0]])},
        ]
        dedup, n_dups = deduplicate_bank(bank)
        self.assertEqual(n_dups, 1)
        self.assertEqual(len(dedup), 3)
        self.assertTrue(dedup[-1]["use_clamp"])


if __name__ == "__main__":
    unittest.main()
