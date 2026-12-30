"""End-to-end backend tests for Unified Interactive Rigid-Body Workspace + Frozen v6 dense_small."""
from __future__ import annotations

import copy
import json
import time
import unittest

from afterimage_core.workspace_engine import (
    DEFAULT_V6_CHECKPOINT,
    UnifiedWorkspaceService,
    check_v6_neural_support,
    scene_dict_to_world,
)


class UnifiedWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.svc = UnifiedWorkspaceService()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.svc.close()

    def test_1_corridor_observe_revise_edit_replan_and_save_reopen_roundtrip(self) -> None:
        # 1. Start corridor scene (rough_patch hidden in reference only)
        r0 = self.svc.handle({"op": "start", "scene_id": "corridor_split", "backend": "neural_v6", "anomaly": "rough_patch"})
        self.assertEqual(len(r0["routes"]), 128)
        self.assertTrue(r0["support"]["supported"])
        top0 = r0["routes"][0]
        self.assertTrue(top0["pred_pass"])

        # 2. Verify initial nominal choice in reference physics -> fails due to unseen rough patch!
        v0 = self.svc.handle({
            "op": "verify", "world": r0["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "reference": True,
            "ticket": {"action_id": top0["id"], "action": top0["action"], "bound_digest": r0["bound_digest"]},
        })
        self.assertFalse(v0["verified_pass"], "Initial nominal top choice should fail on rough patch")

        # 3. Feed that exact failed run as an observation -> neural_v6 revises all 64 futures!
        r1 = self.svc.handle({
            "op": "observe", "world": r0["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "observation": {
                "label": f"Failed run {top0['id']}",
                "action": top0["action"],
                "actor_path": v0["actual_path"],
                "timestamps": v0["actual_timestamps"],
                "source_kind": "simulator_probe",
            },
        })
        self.assertTrue(r1["inference"]["surprise_detected"])
        self.assertGreater(len(r1["world"]["physical_memory"]), 0)
        if DEFAULT_V6_CHECKPOINT.exists():
            self.assertEqual(r1["backend_meta"]["status"], "trained_v6_dense_small")
            self.assertFalse(r1["backend_meta"]["abstained"])
        top1 = r1["routes"][0]

        # 4. Verify revised neural_v6 recommendation in authoritative dual-rate Rapier (120 & 240 Hz)!
        v1 = self.svc.handle({
            "op": "verify", "world": r1["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "reference": True,
            "ticket": {"action_id": top1["id"], "action": top1["action"], "bound_digest": r1["bound_digest"]},
        })
        print(
            f"[corridor] before={top0['id']} ({v0['rates'][0]['distance_m']}m PASS={v0['verified_pass']}) -> "
            f"after={top1['id']} ({v1['rates'][0]['distance_m']}m PASS={v1['verified_pass']}) | "
            f"rev_ms={r1['backend_meta']['revision_ms']} obs_fit={r1['backend_meta'].get('obs_self_fit_ratio')}"
        )
        self.assertTrue(v1["verified_pass"], f"Neural v6 revised choice should pass in dual-rate Rapier: {v1['rates']}")

        # 5. Stale bound ticket after goal edit MUST be strictly rejected!
        r2 = self.svc.handle({
            "op": "edit", "world": r1["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "edits": {"goal_xz": [3.85, 1.75], "label": "Move target closer"},
        })
        self.assertEqual(len(r2["world"]["observations"]), 1, "Observations must persist across edits")
        self.assertGreater(len(r2["world"]["physical_memory"]), 0, "Physical memory must persist across edits")
        with self.assertRaises(ValueError):
            self.svc.handle({
                "op": "verify", "world": r2["world"], "backend": "neural_v6", "anomaly": "rough_patch",
                "reference": True,
                "ticket": {"action_id": top1["id"], "action": top1["action"], "bound_digest": r1["bound_digest"]},
            })

        # 6. Save .aiworld JSON and reopen in a clean import -> memory & observations survive!
        saved_json = json.dumps(r2["world"])
        r3 = self.svc.handle({"op": "import_scene", "data": saved_json, "backend": "neural_v6", "anomaly": "rough_patch"})
        self.assertEqual(len(r3["world"]["observations"]), 1)
        self.assertEqual(len(r3["world"]["physical_memory"]), len(r2["world"]["physical_memory"]))
        self.assertEqual(r3["routes"][0]["id"], r2["routes"][0]["id"])

    def test_2_arbitrary_custom_rotated_offset_imported_scene(self) -> None:
        """Import a brand-new user scene at offset origin (-4.5, 3.2) and rotated -28 deg yaw!"""
        custom_scene = {
            "schema_version": "afterimage_rigid_scene_v1",
            "scene_id": "user_lab_custom",
            "title": "User Custom Lab Table (-28 deg)",
            "domain": "rigid_tabletop",
            "gravity": 9.81,
            "seconds": 2.4,
            "launch_yaw_deg": -28.0,
            "floor": {"friction": 0.21, "bounce": 0.15, "slope_deg": 0.0, "size_xz": [11.0, 9.0], "center_xz": [-2.0, 1.8]},
            "actor": {"name": "Lab Puck", "kind": "Cylinder", "pos": [-4.5, 0.16, 3.2], "size": [0.36, 0.30, 0.36], "mass": 1.0, "friction": 0.21, "bounce": 0.38, "drag": 0.04},
            "goal": {"target_xz": [-0.35, 2.55], "radius_m": 0.58, "label": "Target Cup"},
            "obstacles": [
                {"id": "pillar_a", "name": "Center Post", "kind": "Box", "role": "obstacle", "pos": [-2.65, 0.35, 2.22], "size": [0.40, 0.70, 0.62], "rot": [0.0, -28.0, 0.0]},
            ],
            "hazards": [
                {"id": "glass_a", "name": "Beaker Zone", "cx": [-2.55, 0.0][0], "cz": 0.55, "hx": 0.34, "hz": 0.34},
            ],
        }
        r0 = self.svc.handle({"op": "import_scene", "data": custom_scene, "backend": "neural_v6", "anomaly": "crosswind_pos"})
        self.assertTrue(r0["support"]["supported"])
        self.assertEqual(len(r0["routes"]), 128)

        # Observe probe in rotated frame -> canonical adapter must handle SE(2) transform cleanly!
        t0 = time.perf_counter()
        r1 = self.svc.handle({"op": "observe", "world": r0["world"], "backend": "neural_v6", "anomaly": "crosswind_pos"})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(r1["inference"]["surprise_detected"])
        self.assertAlmostEqual(r1["backend_meta"].get("canonical_yaw_deg", 0.0), -28.0, places=1)

        # Verify revised choice on the rotated custom scene
        top1 = r1["routes"][0]
        v1 = self.svc.handle({
            "op": "verify", "world": r1["world"], "backend": "neural_v6", "anomaly": "crosswind_pos",
            "reference": True,
            "ticket": {"action_id": top1["id"], "action": top1["action"], "bound_digest": r1["bound_digest"]},
        })
        print(
            f"[custom rotated -28 deg] obs_err={r1['inference']['end_error_m']}m -> "
            f"top={top1['id']} dist={v1['rates'][0]['distance_m']}m PASS={v1['verified_pass']} | "
            f"warm_total={elapsed_ms:.1f}ms neural_rev={r1['backend_meta']['revision_ms']}ms"
        )
        # Ensure flat portable obs_layout never nests prior observations!
        r2 = self.svc.handle({"op": "observe", "world": r1["world"], "backend": "neural_v6", "anomaly": "crosswind_pos"})
        for obs in r2["world"]["observations"]:
            self.assertNotIn("observations", obs["obs_layout"], "obs_layout must be a flat portable scene snapshot!")
            self.assertEqual(obs["obs_layout"]["schema_version"], "afterimage_rigid_scene_v1")

    def test_3_unsupported_scene_honestly_abstains_and_add_obstacle_works(self) -> None:
        r_unsup = self.svc.handle({"op": "start", "scene_id": "unsupported_slope", "backend": "neural_v6", "anomaly": "none"})
        self.assertFalse(r_unsup["support"]["supported"])
        self.assertTrue(r_unsup["backend_meta"]["abstained"])
        self.assertEqual(r_unsup["backend_meta"]["status"], "abstained_out_of_envelope")
        self.assertGreaterEqual(len(r_unsup["support"]["reasons"]), 2)

        # Adding a new obstacle dynamically on a supported scene works and increments entity count
        r_base = self.svc.handle({"op": "start", "scene_id": "open_gallery", "backend": "neural_v6", "anomaly": "none"})
        n_before = len(r_base["world"]["entities"])
        r_add = self.svc.handle({
            "op": "edit", "world": r_base["world"], "backend": "neural_v6", "anomaly": "none",
            "edits": {"add_obstacle": {"name": "Extra Wall", "pos_xz": [2.8, 0.9], "size": [0.45, 0.70, 0.55]}},
        })
        self.assertEqual(len(r_add["world"]["entities"]), n_before + 1)
        self.assertNotEqual(r_add["world"]["revision"], r_base["world"]["revision"])


if __name__ == "__main__":
    unittest.main()
