"""Comprehensive tests for NeuralWarehouseRevisionBackend, shared-evidence switching,
cross-scenario ticket rejection, irregular timestamps, layout edits, missing weights, and worker parity."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

from afterimage_core.neural_warehouse import (
    extract_warehouse_history_tokens,
    resample_path_by_timestamps,
    simulate_warehouse_nonlinear_belt,
)
from afterimage_core.warehouse_api import run
from afterimage_core.warehouse_scene import create_warehouse_world
from afterimage_core.world_state import ObservationRecord


class NeuralWarehouseIntegrationTests(unittest.TestCase):
    def test_1_neural_to_analytical_switch_matches_direct_analytical_on_same_evidence(self) -> None:
        """Reproduces warehouse_http.py bug fix: switching neural -> analytical fits the same evidence identically."""
        for scen in ("standard", "nonlinear_belt"):
            s0_nn = run(dict(op="start", backend="neural", scenario=scen))
            p_nn = run(dict(op="probe", world=s0_nn["snapshot"], backend="neural", scenario=scen))
            sw_ana = run(dict(op="replan", world=p_nn["snapshot"], backend="analytical", scenario=scen))

            s0_ana = run(dict(op="start", backend="analytical", scenario=scen))
            p_ana = run(dict(op="probe", world=s0_ana["snapshot"], backend="analytical", scenario=scen))

            self.assertEqual(sw_ana["routes"][0]["id"], p_ana["routes"][0]["id"])
            self.assertAlmostEqual(sw_ana["routes"][0]["dist_m"], p_ana["routes"][0]["dist_m"], places=4)
            self.assertEqual(sw_ana["backend_meta"]["fit_report"]["fit_status"], "fitted")

    def test_2_cross_scenario_and_nominal_on_neural_verify_strictly_rejected(self) -> None:
        """Reproduces warehouse_http.py lines 16-17: rejects cross-scenario & unfitted-nominal neural checks."""
        s0 = run(dict(op="start", backend="neural", scenario="nonlinear_belt"))
        p = run(dict(op="probe", world=s0["snapshot"], backend="neural", scenario="nonlinear_belt"))
        rid = p["routes"][0]["id"]

        # Valid reference verify on matching scenario succeeds
        ok = run(dict(op="verify", world=p["snapshot"], digest=p["digest"], id=rid, reference=True, backend="neural", scenario="nonlinear_belt"))
        self.assertIn("verified_pass", ok)
        self.assertIn("predicted_pass_before_verify", ok)

        # Cross-scenario verify MUST be rejected!
        with self.assertRaises(ValueError):
            run(dict(op="verify", world=p["snapshot"], digest=p["digest"], id=rid, reference=True, backend="neural", scenario="standard"))

        # Non-reference unfitted nominal replay on neural forecast MUST be rejected!
        with self.assertRaises(ValueError):
            run(dict(op="verify", world=p["snapshot"], digest=p["digest"], id=rid, reference=False, backend="neural", scenario="nonlinear_belt"))

    def test_3_irregular_timestamps_and_layout_edits_between_recordings(self) -> None:
        """Verifies timestamp-aware resampling and observation-time layout preservation across edits."""
        s0 = run(dict(op="start", backend="neural", scenario="standard"))
        w0 = create_warehouse_world()
        raw = simulate_warehouse_nonlinear_belt(w0, [5.4, 0.0, 0.1])
        # Construct strongly irregular timestamps by keeping uneven subset of samples [0, 0.1, 0.2, 0.8, 1.5, 2.0]
        keep = [0, 1, 2, 8, 15, 20]
        irr_ts = [raw["timestamps"][i] for i in keep]
        irr_path = [raw["path"][i] for i in keep]
        rec_irr = {"action": [5.4, 0.0, 0.1], "timestamps": irr_ts, "actor_path": irr_path, "mass_kg": 2.0}

        # Resampling with actual timestamps MUST differ meaningfully from naive uniform index resampling
        r_time = resample_path_by_timestamps(irr_path, irr_ts, 24)
        r_unif = resample_path_by_timestamps(irr_path, None, 24)
        self.assertGreater(float(abs(r_time[12, 0] - r_unif[12, 0])), 0.25)

        # Observe irregular track, then edit mass & barrier, then replan both neural & analytical cleanly!
        p1 = run(dict(op="observe", world=s0["snapshot"], recording=rec_irr, backend="neural", scenario="standard"))
        ed = run(dict(op="edit", world=p1["snapshot"], mass=4.0, barrier=[3.9, -0.7], backend="neural", scenario="standard"))
        self.assertEqual(len(ed["routes"]), 256)
        cmp_res = run(dict(op="compare", world=ed["snapshot"], scenario="standard"))
        self.assertEqual(set(cmp_res["contenders"].keys()), {"nominal", "analytical", "neural"})
        self.assertIn("fit_status", cmp_res["contenders"]["analytical"])

    def test_4_missing_weights_labeled_cleanly_and_worker_parity(self) -> None:
        """Missing weights degrade honestly without crashing; persistent worker matches one-shot run()."""
        s0 = run(dict(op="start", backend="neural", scenario="standard", simulate_missing_weights=True))
        p_miss = run(dict(op="probe", world=s0["snapshot"], backend="neural", scenario="standard", simulate_missing_weights=True))
        self.assertEqual(p_miss["backend_meta"]["neural_status"], "missing_weights")
        self.assertEqual(p_miss["backend_meta"]["checkpoint_sha256"], "NONE")

        # Persistent worker JSON-lines parity vs direct run()
        repo = Path(__file__).resolve().parent.parent
        proc = subprocess.Popen(
            [sys.executable, "-B", "-u", "-m", "afterimage_core.warehouse_worker"],
            cwd=repo, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            req = {"__req_id": 1, "payload": {"op": "open", "world": p_miss["snapshot"], "backend": "neural", "scenario": "standard"}}
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline())
            direct = run(req["payload"])
            self.assertEqual(resp["__req_id"], 1)
            self.assertEqual(resp["result"]["digest"], direct["digest"])
            self.assertEqual(resp["result"]["routes"], direct["routes"])
        finally:
            proc.stdin.close()
            proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
