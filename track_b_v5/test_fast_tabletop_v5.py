"""Parity tests for Track B v5 vectorized tabletop baseline vs simple reference across v3 dev worlds."""
from __future__ import annotations

import unittest

import numpy as np

from track_b.rapier_client import RapierTabletopBridge
from track_b.rivals import _sim_batch, fit_extended
from track_b_v2.rivals import rank_with_calibration
from track_b_v3.predictors import apply_tabletop_spatial_correction_v3
from track_b_v3.run_v3 import GraderV3, _strip_ids_from_public_world
from track_b_v3.v3_generator import build_frozen_v3_manifest
from track_b_v5.fast_tabletop import apply_tabletop_spatial_correction_v5_fast

PATH_ROUNDING_TOL_M = 1e-4
UNC_TOL = 1e-4


class FastTabletopParityTests(unittest.TestCase):
    def test_exact_path_contact_uncertainty_and_decision_parity_broad_v3_sample(self) -> None:
        """Verify batched tabletop matches simple reference across informative, heldout, silent, & ordinary v3 worlds."""
        manifest = build_frozen_v3_manifest()
        selected = []
        seen_tags = set()
        for p in manifest["pairs"]:
            if p["domain"] != "tabletop":
                continue
            for w in p["twins"]:
                tag = (w["pair_regime"], w["hidden_kind"])
                if tag not in seen_tags or len(selected) < 12:
                    seen_tags.add(tag)
                    selected.append(w)
                if len(selected) >= 12:
                    break
            if len(selected) >= 12:
                break

        self.assertGreaterEqual(len(selected), 10)
        # Ensure ordinary cases are included!
        self.assertTrue(any(w["hidden_kind"] == "ordinary" for w in selected))

        max_path_diff = 0.0
        max_unc_diff = 0.0
        with RapierTabletopBridge() as rp:
            for w in selected:
                g = GraderV3(w, rp)
                nom = _strip_ids_from_public_world(w["nominal_world"])
                demos = [g.observe(d, f"demo_{i}", i + 1) for i, d in enumerate(w["demo_actions"])]
                att4 = g.observe(w["shared_attempt_action"], "shared_attempt", 99)
                obs4 = demos + [att4]
                fit3 = fit_extended("tabletop", nom, demos, rapier=rp)["world"]
                acts = w["actions_64"]
                ids = [f"A{i:03d}" for i in range(64)]
                base_rows, _ = _sim_batch("tabletop", fit3, acts, rp)
                obs_base, _ = _sim_batch("tabletop", fit3, [o["action"] for o in obs4], rp)

                ref = apply_tabletop_spatial_correction_v3(nom, base_rows, acts, obs4, obs_base)
                fast = apply_tabletop_spatial_correction_v5_fast(nom, base_rows, acts, obs4, obs_base)

                self.assertEqual(len(ref["rows"]), len(fast["rows"]))
                for r0, r1 in zip(ref["rows"], fast["rows"]):
                    d = float(np.max(np.abs(np.asarray(r0["actor_path"]) - np.asarray(r1["actor_path"]))))
                    max_path_diff = max(max_path_diff, d)
                    self.assertLessEqual(d, PATH_ROUNDING_TOL_M)
                    self.assertEqual(r0.get("forbidden_hit"), r1.get("forbidden_hit"))
                    self.assertEqual(r0.get("contact_order"), r1.get("contact_order"))
                    self.assertEqual(r0.get("contact_prediction_status"), r1.get("contact_prediction_status"))

                ud = float(np.max(np.abs(np.asarray(ref["uncertainties"]) - np.asarray(fast["uncertainties"]))))
                max_unc_diff = max(max_unc_diff, ud)
                self.assertLessEqual(ud, UNC_TOL)

                rk_ref = rank_with_calibration("tabletop", ref["rows"], ids, w["goal_new"], ref["uncertainties"])
                rk_fast = rank_with_calibration("tabletop", fast["rows"], ids, w["goal_new"], fast["uncertainties"])
                self.assertEqual(rk_ref["first_choice_id"], rk_fast["first_choice_id"])
                self.assertEqual(rk_ref["top8_ids"], rk_fast["top8_ids"])

        print(f"Fast tabletop parity OK across {len(selected)} v3 worlds (max_path_diff={max_path_diff:.6f} m, max_unc_diff={max_unc_diff:.6f})")


if __name__ == "__main__":
    unittest.main()
