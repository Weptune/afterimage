"""Permanent regression tests for Track B v5 auditable harness, unconfounded split, & negative manifest checks."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from track_b_v5.freeze_v5 import build_v5_manifest_object, freeze_v5_manifest, validate_v5_manifest_design
from track_b_v5.harness_v5 import StrictComparisonSessionV5, forecast_bank_digest_v5
from track_b_v5.scorer_v5 import verify_frozen_manifest_v5


class TrackBV5HarnessAndSplitTests(unittest.TestCase):
    def test_1_full_path_and_hazard_bank_digest_rejects_tamper_and_empty_paths(self) -> None:
        base = {
            "actor_path": [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]],
            "end_pos": [1.0, 0.0, 0.0],
            "forbidden_hit": False,
            "obstacle_hit": False,
            "min_forbidden_clearance_m": 0.5,
            "min_obstacle_clearance_m": 0.8,
            "contact_prediction_status": "nominal_unchanged",
            "contact_order": [],
        }
        ids = [f"A{i:03d}" for i in range(4)]
        d0 = forecast_bank_digest_v5([copy.deepcopy(base) for _ in range(4)], ids, 4)

        # Midpoint change MUST change commitment!
        mid_chg = copy.deepcopy(base)
        mid_chg["actor_path"][1] = [0.5, 0.0, 1.5]
        d_mid = forecast_bank_digest_v5([mid_chg] + [copy.deepcopy(base) for _ in range(3)], ids, 4)
        self.assertNotEqual(d0, d_mid)

        # Hazard flag change MUST change commitment!
        haz_chg = copy.deepcopy(base)
        haz_chg["forbidden_hit"] = True
        d_haz = forecast_bank_digest_v5([haz_chg] + [copy.deepcopy(base) for _ in range(3)], ids, 4)
        self.assertNotEqual(d0, d_haz)

        # Empty path MUST be rejected!
        with self.assertRaises(ValueError):
            forecast_bank_digest_v5([dict(base, actor_path=[])], ["A000"], 1)

        # Inconsistent end_pos MUST be rejected!
        with self.assertRaises(ValueError):
            forecast_bank_digest_v5([dict(base, end_pos=[9.0, 0.0, 0.0])], ["A000"], 1)

        # NaN coordinate MUST be rejected!
        bad_nan = copy.deepcopy(base)
        bad_nan["actor_path"][1][0] = float("nan")
        with self.assertRaises(ValueError):
            forecast_bank_digest_v5([bad_nan], ["A000"], 1)

    def test_2_session_refuses_phase_reopen_and_overwrite(self) -> None:
        m = build_v5_manifest_object()
        w = m["units"][0]["twins"][0]

        class _StubGrader:
            def observe(self, action, label, noise_offset):
                return {"action": list(action), "actor_path": [[0, 0, 0], [1, 0, 0]], "end_pos": [1, 0, 0]}

        sess = StrictComparisonSessionV5(w, _StubGrader())
        sess.phase1_public_setup()
        # Reopening phase 1 MUST fail!
        with self.assertRaises(RuntimeError):
            sess.phase1_public_setup()

        row = {"actor_path": [[0, 0, 0], [1, 0, 0]], "end_pos": [1, 0, 0], "forbidden_hit": False, "obstacle_hit": False}
        sess.phase2_commit_pre_t4_forecast([copy.deepcopy(row) for _ in range(64)])
        # Overwriting pre-Test-4 bank MUST fail!
        with self.assertRaises(RuntimeError):
            sess.phase2_commit_pre_t4_forecast([copy.deepcopy(row) for _ in range(64)])

    def test_3_v5_split_design_validation_and_three_negative_manifest_checks(self) -> None:
        """Validates unconfounded v5 split AND reproduces all 3 audit.py negative manifest rejections."""
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "v5_test_manifest.json"
            m = freeze_v5_manifest(mp)
            val = validate_v5_manifest_design(m)
            self.assertTrue(val["valid"])
            self.assertEqual(val["unseen_intersection_pairs"], 16)
            self.assertEqual(val["unseen_union_pairs"], 44)
            self.assertEqual(val["independent_ordinary_worlds"], 16)

            # Clean manifest passes verifier
            rebuilt = verify_frozen_manifest_v5(mp)
            self.assertEqual(rebuilt["specs_sha256"], m["specs_sha256"])

            # Refuses overwriting existing manifest
            with self.assertRaises(FileExistsError):
                freeze_v5_manifest(mp)

            meta = json.loads(mp.read_text(encoding="utf-8"))
            # Negative check 1: altered dependency
            t_dep = copy.deepcopy(meta)
            t_dep["dependencies"]["numpy"] = "99.99.99"
            p_dep = Path(td) / "bad_dep.json"
            p_dep.write_text(json.dumps(t_dep), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_frozen_manifest_v5(p_dep)

            # Negative check 2: altered canonical_freeze_sha256
            t_dig = copy.deepcopy(meta)
            t_dig["canonical_freeze_sha256"] = "0" * 64
            p_dig = Path(td) / "bad_dig.json"
            p_dig.write_text(json.dumps(t_dig), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_frozen_manifest_v5(p_dig)

            # Negative check 3: omitted one source entry in code_sha256 (even if canonical digest is recomputed!)
            from track_b.manifest import stable_hash
            t_omit = copy.deepcopy(meta)
            first_key = next(iter(t_omit["code_sha256"]))
            del t_omit["code_sha256"][first_key]
            t_omit["canonical_freeze_sha256"] = stable_hash({k: v for k, v in t_omit.items() if k != "canonical_freeze_sha256"})
            p_omit = Path(td) / "bad_omit.json"
            p_omit.write_text(json.dumps(t_omit), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_frozen_manifest_v5(p_omit)


if __name__ == "__main__":
    unittest.main()
