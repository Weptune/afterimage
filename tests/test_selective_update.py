"""Unit tests validating the Two-Fact Selective-Update Assay invariants and controls."""

from __future__ import annotations

import unittest

import numpy as np

from afterimage import selective_update as su
from scripts.freeze_final import COHORTS, DEV_RANGES, N as FINAL_N, fps


class SelectiveUpdateAssayTests(unittest.TestCase):
    def test_dev29_and_dev30_disjoint_from_all_prior_splits_and_cohorts_abcd(self):
        d29 = set(fps(*DEV_RANGES["dev29_selective_update"]).values())
        d30 = set(fps(*DEV_RANGES["dev30_selective_eval"]).values())
        self.assertEqual(len(d29), 200)
        self.assertEqual(len(d30), 400)
        self.assertFalse(d29 & d30)
        for name, (start, cnt) in DEV_RANGES.items():
            if name in ("dev29_selective_update", "dev30_selective_eval"):
                continue
            other = set(fps(start, cnt).values())
            self.assertFalse(d29 & other, f"dev29 overlaps {name}")
            self.assertFalse(d30 & other, f"dev30 overlaps {name}")
        for k, start in list(COHORTS.items()) + [("C", 4_000_000), ("D", 5_000_000)]:
            cf = set(fps(start, FINAL_N).values())
            self.assertFalse(d29 & cf, f"dev29 overlaps cohort {k}")
            self.assertFalse(d30 & cf, f"dev30 overlaps cohort {k}")

    def test_counterbalanced_64_specs_and_exact_bit_for_bit_pixel_isolation(self):
        specs = su.build_counterbalanced_specs(1_997_000, 64)
        self.assertEqual(len(specs), 64)
        # Verify exact counterbalancing across all 4x2x2x4 = 64 cells
        cells = {(s.dir_a, s.turn_sign, s.vis_which, s.f_a, s.f_b) for s in specs}
        self.assertEqual(len(cells), 64)
        for sp in specs:
            inv = su.verify_quad_invariants(sp)
            self.assertTrue(inv["pixel_isolated"], f"Pixel isolation failed on seed {sp.seed}")
            self.assertTrue(inv["truth_ok"], f"Truth distance mismatch on seed {sp.seed}")
            self.assertGreater(inv["max_vis_diff_a"], 10)
            self.assertGreater(inv["max_vis_diff_b"], 10)

    def test_two_decision_route_counterfactual_sensitivity_and_oracle_100pct(self):
        specs = su.build_counterbalanced_specs(1_997_000, 16)
        for sp in specs:
            tw = su.target_world_at_vis(sp)
            # Oracle chooses enter iff open (f == 0)
            oracle_res = su.execute_two_decision_route(
                tw, sp, enter_vis=(sp.f_vis == 0), enter_hid=(sp.f_hid == 0)
            )
            self.assertTrue(oracle_res["route_complete"])
            self.assertFalse(oracle_res["collision_any"])

            # Counterfactual 1: flip f_vis while holding f_hid fixed -> Leg Vis MUST fail, Leg Hid MUST still pass!
            sp_flip_vis = su.TwoFactSpec(
                seed=sp.seed, dir_a=sp.dir_a, turn_sign=sp.turn_sign, dir_b=sp.dir_b,
                vis_which=sp.vis_which,
                f_a=(1 - sp.f_a) if sp.vis_which == "A" else sp.f_a,
                f_b=(1 - sp.f_b) if sp.vis_which == "B" else sp.f_b,
            )
            res_fv = su.execute_two_decision_route(
                su.target_world_at_vis(sp_flip_vis), sp_flip_vis,
                enter_vis=(sp.f_vis == 0), enter_hid=(sp.f_hid == 0),
            )
            self.assertFalse(res_fv["vis_ok"])
            self.assertTrue(res_fv["hid_ok"])
            self.assertFalse(res_fv["route_complete"])

            # Counterfactual 2: flip f_hid while holding f_vis fixed -> Leg Hid MUST fail, Leg Vis MUST still pass!
            sp_flip_hid = su.TwoFactSpec(
                seed=sp.seed, dir_a=sp.dir_a, turn_sign=sp.turn_sign, dir_b=sp.dir_b,
                vis_which=sp.vis_which,
                f_a=(1 - sp.f_a) if sp.vis_which == "B" else sp.f_a,
                f_b=(1 - sp.f_b) if sp.vis_which == "A" else sp.f_b,
            )
            res_fh = su.execute_two_decision_route(
                su.target_world_at_vis(sp_flip_hid), sp_flip_hid,
                enter_vis=(sp.f_vis == 0), enter_hid=(sp.f_hid == 0),
            )
            self.assertTrue(res_fh["vis_ok"])
            self.assertFalse(res_fh["hid_ok"])
            self.assertFalse(res_fh["route_complete"])


if __name__ == "__main__":
    unittest.main()
