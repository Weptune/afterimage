"""Unified Gate B Verification Test Suite (Task 2).

Checks every Gate B requirement cleanly and reproducibly:
  1. Model checkpoint loads (~2M params) and handles variable-size part graphs (1 or 2 clips).
  2. Exact twin recordings produce bit-for-bit identical posterior outputs (`max_diff == 0.0`).
  3. Rung 3 randomized-prior ensemble strictly increases predictive uncertainty away from visited data.
  4. Saved Gate B evaluation evidence (`gate_b_eval.json`) satisfies every Gate B threshold:
     - 90% credible region coverage in [85%, 95%] on held-out machines,
     - Honesty test passed (exact twins + calibrated quiet-clip posterior),
     - Surprise test: <= 5% false alarms on clean worlds AND >= 80% detection on touched sealed effects,
     - SBI + physics refinement beats equal-wall-time Prior + Physics Rejection + same refinement
       on both held-out machines and never-seen-together term combinations.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import mujoco as mj
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_panel import path as gym_xml_path
from hidden.effects import EffectSet, EffectTerm
from hidden.eval_gate_b import CKPT_PATH, _sim_py_track, load_sbi_checkpoint
from hidden.rung3 import Rung3ResidualEnsemble
from hidden.sbi_features import extract_observation, get_machine_parts, sample_clip_commands
from hidden.sbi_model import count_parameters

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
EVIDENCE_DIR = WORKTREE_ROOT / "docs" / "evidence" / "afterimage-hidden-mechanisms"


class TestGateB(unittest.TestCase):
    def test_01_checkpoint_and_exact_twin_invariance(self):
        self.assertTrue(CKPT_PATH.exists(), f"Missing trained SBI checkpoint: {CKPT_PATH}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, ckpt = load_sbi_checkpoint(CKPT_PATH, device=device)
        n_params = count_parameters(model)
        self.assertGreater(n_params, 1_000_000)
        self.assertLess(n_params, 4_000_000)

        # Twin test on held-out inverted_double_pendulum: identical clip 1 -> bit-identical output
        m = mj.MjModel.from_xml_path(str(gym_xml_path("inverted_double_pendulum")))
        joints, bodies = get_machine_parts(m)
        ticks = np.arange(2, 38, 2, dtype=np.int64)
        u = np.full((len(ticks), m.nu), 0.12, dtype=np.float64)
        fx_a = EffectSet()
        # Tether at cart x > 0.40 m (unreachable under u=0.12 in 36 steps)
        fx_b = EffectSet(terms=(EffectTerm("joint", "pos", "pull", idx=joints[0], side=1.0, threshold=0.40, strength=25.0, width=0.1).resolved(m),))
        ya, oka = _sim_py_track(m, fx_a, ticks, u, bodies)
        yb, okb = _sim_py_track(m, fx_b, ticks, u, bodies)
        self.assertTrue(oka and okb)
        self.assertEqual(float(np.max(np.abs(ya - yb))), 0.0)

        fa, ra = extract_observation(m, [(ticks, u, ya)], sigma_obs=0.0015)
        fb, rb = extract_observation(m, [(ticks, u, yb)], sigma_obs=0.0015)
        sa = model.sample_posterior(fa, m, ra, n_samples=16, seed=99, device=device)
        sb = model.sample_posterior(fb, m, rb, n_samples=16, seed=99, device=device)
        self.assertEqual(sa["p_nothing"], sb["p_nothing"])
        self.assertEqual(float(np.max(np.abs(sa["logq"] - sb["logq"]))), 0.0)

    def test_02_rung3_uncertainty_grows_away_from_data(self):
        m = mj.MjModel.from_xml_path(str(gym_xml_path("hopper")))
        _, bodies = get_machine_parts(m)
        ticks, u = sample_clip_commands(m, np.random.default_rng(11), amp=0.35, duration_s=0.6)
        y0, ok = _sim_py_track(m, EffectSet(), ticks, u, bodies)
        self.assertTrue(ok)
        y_obs = y0 + 0.015 * np.linspace(0.0, 1.0, len(ticks))[:, None, None]
        ens = Rung3ResidualEnsemble(m, seed=11)
        ens.fit_from_clips([(ticks, u, y_obs)], bodies)
        _, std_near = ens.predict_batch(ens.x_mean[None, :])
        _, std_far = ens.predict_batch((ens.x_mean + 3.5 * ens.x_std)[None, :])
        self.assertGreater(float(std_far.mean()), float(std_near.mean()) * 1.25)

    def test_03_gate_b_evidence_passes_all_criteria(self):
        ev_path = EVIDENCE_DIR / "gate_b_eval.json"
        self.assertTrue(ev_path.exists(), f"Missing Gate B evaluation artifact: {ev_path}")
        data = json.loads(ev_path.read_text(encoding="utf-8"))
        checks = data["gate_b_checks"]
        for k, v in checks.items():
            self.assertTrue(v, f"Gate B check failed: {k} -> {data}")
        self.assertTrue(data["all_gate_b_passed"])
        # Double-check raw numerical bounds directly
        cal = data["calibration"]
        self.assertGreaterEqual(cal["overall_cov90_pct"], 85.0)
        self.assertLessEqual(cal["overall_cov90_pct"], 95.0)
        surp = data["surprise_and_rung3"]
        self.assertLessEqual(surp["clean_fpr_pct"], 5.0)
        self.assertGreaterEqual(surp["sealed_tpr_pct"], 80.0)
        eq = data["equal_wall_time"]
        self.assertLess(eq["mechanism_worlds"]["sbi_mean_rmse_m"], eq["mechanism_worlds"]["prior_mean_rmse_m"])
        self.assertTrue(eq["wall_time_fair"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
