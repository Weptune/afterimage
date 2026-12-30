"""Permanent dry-run verification test for Track B v5 train/evaluate entry point (0 optimizer steps)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from track_b_v5.train_v5 import run_dry_run_verification


class TrackBV5TrainDryRunTests(unittest.TestCase):
    def test_untrained_dry_run_zero_steps_and_budget_fit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rep = run_dry_run_verification(Path(td))
            self.assertEqual(rep["status"], "DRY_RUN_PASSED_ZERO_OPTIMIZER_STEPS")
            self.assertTrue(rep["v5_manifest_verified_unscored"])
            for name in ("model_5m", "cheap_dense"):
                st = rep["models_dry_run"][name]
                self.assertEqual(st["optimizer_steps_run"], 0)
                self.assertFalse(st["is_trained"])
                self.assertTrue(st["weights_bit_identical_after_dryrun"])
                self.assertTrue(st["checkpoint_roundtrip_exact"])
            self.assertTrue(rep["pilot_budget_estimate_minutes"]["fits_2hour_laptop_budget"])
            self.assertEqual(len(rep["v3_scorer_dry_run"]), 2)


if __name__ == "__main__":
    unittest.main()
