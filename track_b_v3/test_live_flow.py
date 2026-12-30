"""End-to-end live HTTP tests for the unified Afterimage Revision Studio (Arm + Tabletop)."""
from __future__ import annotations

import json
import threading
import unittest
import urllib.request
from pathlib import Path

from .live_server import start_server


def _http_json(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


class LiveRevisionStudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.srv, cls.sess = start_server("127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.sess.close()

    def test_1_ui_served_and_scenarios_listed(self) -> None:
        with urllib.request.urlopen(f"{self.base}/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
        self.assertIn("Afterimage · Live Revision Studio", html)
        sc = _http_json(f"{self.base}/api/scenarios")["scenarios"]
        keys = {s["key"] for s in sc}
        self.assertIn("tabletop_rough_patch", keys)
        self.assertIn("arm_slipping_belt", keys)
        self.assertIn("tabletop_inconclusive", keys)
        self.assertIn("tabletop_crosswind_failure", keys)

    def test_2_live_tabletop_informative_retarget_and_verify(self) -> None:
        st0 = _http_json(f"{self.base}/api/load_pair", {"scenario_key": "tabletop_rough_patch"})
        self.assertFalse(st0["experiment_run"])
        self.assertGreater(st0["live_load_ms"], 0.0)
        # Before Test 4, Twin A & Twin B choose the exact same nominal action
        self.assertEqual(
            st0["twins"]["twin_a"]["cached_score_changes"]["old_choice_id"],
            st0["twins"]["twin_b"]["cached_score_changes"]["old_choice_id"],
        )

        st1 = _http_json(f"{self.base}/api/run_experiment", {})
        self.assertTrue(st1["experiment_run"])
        self.assertFalse(st1["twins"]["twin_a"]["inferred_parameters"]["effect_detected"])
        self.assertTrue(st1["twins"]["twin_b"]["inferred_parameters"]["effect_detected"])
        self.assertGreater(len(st1["twins"]["twin_b"]["revision_summary"]["changed_indices"]), 0)

        # User changes target goal live AND selects custom candidate A020!
        st2 = _http_json(f"{self.base}/api/retarget", {"target_coords": [3.85, 1.55], "selected_action_id": "A020"})
        self.assertEqual(st2["current_goal"]["target_xz"], [3.85, 1.55])
        self.assertEqual(st2["twins"]["twin_b"]["focused_candidate"]["action_id"], "A020")

        # User asks for independent dual-rate verification! (MUST match authoritative selection A020 or reset to Auto first!)
        ver_a020 = _http_json(f"{self.base}/api/verify", {
            "twin_slot": "twin_b",
            "action_id": "A020",
            "state_version": st2["state_version"],
            "pair_id": st2["pair_id"],
            "goal_hash": st2["goal_hash"],
            "experiment_run": st2["experiment_run"],
        })
        self.assertEqual(ver_a020["epistemic_label"], "simulated_hidden_world_dual_rate_grade")
        self.assertIn("SIMULATED HIDDEN-WORLD GRADE", ver_a020["disclaimer"])
        self.assertGreater(ver_a020["cold_verify_ms"], 0.0)

        # Stale state_version MUST be rejected with HTTP 409!
        with self.assertRaises(Exception):
            _http_json(f"{self.base}/api/verify", {
                "twin_slot": "twin_b",
                "action_id": "A020",
                "state_version": st2["state_version"] - 1,
            })

    def test_3_live_arm_informative_and_verify(self) -> None:
        _http_json(f"{self.base}/api/load_pair", {"scenario_key": "arm_slipping_belt"})
        st1 = _http_json(f"{self.base}/api/run_experiment", {})
        self.assertFalse(st1["twins"]["twin_a"]["inferred_parameters"]["effect_detected"])
        self.assertTrue(st1["twins"]["twin_b"]["inferred_parameters"]["effect_detected"])
        self.assertLess(st1["twins"]["twin_b"]["inferred_parameters"]["fitted_torque_limit_nm"], 24.0)
        new_id_b = st1["twins"]["twin_b"]["cached_score_changes"]["new_choice_id"]
        ver = _http_json(f"{self.base}/api/verify", {"twin_slot": "twin_b", "action_id": new_id_b})
        self.assertTrue(ver["pass_verified"])

    def test_4_inconclusive_observation_reports_unidentifiable(self) -> None:
        _http_json(f"{self.base}/api/load_pair", {"scenario_key": "tabletop_inconclusive"})
        st1 = _http_json(f"{self.base}/api/run_experiment", {})
        self.assertFalse(st1["twins"]["twin_a"]["inferred_parameters"]["effect_detected"])
        self.assertFalse(st1["twins"]["twin_b"]["inferred_parameters"]["effect_detected"])
        self.assertIn("Insufficient evidence", st1["twins"]["twin_b"]["inferred_parameters"]["status_message"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
