"""Unit tests for confirmatory runner lock protection and weight-free table reproduction."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.confirmatory_runner import execute_confirmatory_run
from scripts.reproduce_confirmatory_table import compute_cohort_table, evaluate_two_cohort_agreement


class ConfirmatoryPipelineTests(unittest.TestCase):
    def test_reserved_final_cohorts_are_hard_blocked_without_manifest_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Cohort A must be refused without explicit approval + manifest + lock
            with self.assertRaises(PermissionError):
                execute_confirmatory_run(
                    cohort_label="A",
                    single_base=2_000_000,
                    n_single=4,
                    pair_base=2_000_000,
                    n_pairs=2,
                    out_dir=Path(tmp) / "a",
                    allow_final_cohorts=False,
                )
            # Even with allow_final_cohorts=True, missing manifest/lock must still be blocked
            with self.assertRaises(PermissionError):
                execute_confirmatory_run(
                    cohort_label="B",
                    single_base=3_000_000,
                    n_single=4,
                    pair_base=3_000_000,
                    n_pairs=2,
                    out_dir=Path(tmp) / "b",
                    allow_final_cohorts=True,
                )

    def test_tampered_raw_jsonl_is_rejected_and_agreement_rule_requires_both_cohorts(self):
        # Verify two-cohort agreement rule requires BOTH A and B
        pass_all = {
            "decision": {
                "ep1_baseline_harm_pass": True,
                "ep1_gate_mitigation_pass": True,
                "ep2_baseline_harm_pass": True,
                "ep2_gate_mitigation_pass": True,
            }
        }
        fail_one = {
            "decision": {
                "ep1_baseline_harm_pass": True,
                "ep1_gate_mitigation_pass": True,
                "ep2_baseline_harm_pass": True,
                "ep2_gate_mitigation_pass": False,
            }
        }
        self.assertEqual(evaluate_two_cohort_agreement(pass_all, pass_all)["overall_status"], "CONFIRMED")
        self.assertEqual(evaluate_two_cohort_agreement(pass_all, fail_one)["overall_status"], "UNREPLICATED_OR_INCONCLUSIVE")

        # Verify tampering detection on a synthetic saved run dir
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp)
            (rd / "executed_nav").mkdir()
            (rd / "natural_recurrence").mkdir()
            nav_p = rd / "executed_nav/m__s1729.jsonl"
            rec_p = rd / "natural_recurrence/m__s1729.jsonl"
            nav_p.write_text('{"pair_idx":0,"mode":"latent","condition":"own","truth_0":0,"opp_dream":false,"collision_any":false,"open_corridor_passage":true,"net_success":true,"unnecessary_turns":0}\n', encoding="utf-8")
            rec_p.write_text('{"world_idx":0,"initial_error":false,"corrected":false,"recurred_any_h8":false,"recurred_and_exec_fail":false,"exec_net_success":true}\n', encoding="utf-8")
            (rd / "run_manifest.json").write_text(json.dumps({
                "cohort": "TEST", "single_base": 0, "n_single": 1, "pair_base": 0, "n_pairs": 1,
                "seeds": [1729], "models": ["m"], "degenerate_controls": {},
                "row_sha256": {
                    "executed_nav/m__s1729.jsonl": "0" * 64,
                    "natural_recurrence/m__s1729.jsonl": "0" * 64,
                },
            }), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                compute_cohort_table(rd)


if __name__ == "__main__":
    unittest.main()
