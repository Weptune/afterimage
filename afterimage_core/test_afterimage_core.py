"""Comprehensive unit & integration tests for Unified Afterimage Core (Systems 1-3 + 6-Scene Warehouse)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from afterimage_core import (
    CounterfactualEngine,
    InterventionSpec,
    OperatingMode,
    UnifiedWorldModel,
    load_aiworld_v2,
    run_six_scene_warehouse_demo,
    save_aiworld_v2,
)
from afterimage_core.warehouse_scene import WarehouseHybridRevisionBackend, WarehousePhysicsBackend, create_warehouse_world, make_warehouse_action_bank


class AfterimageCoreTests(unittest.TestCase):
    def test_1_persistence_roundtrip_and_epistemic_highlights(self) -> None:
        w = create_warehouse_world()
        highlights = w.uncertain_highlights()
        self.assertTrue(any(h["entity_id"] == "conv_01" for h in highlights))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "wh.aiworld.json"
            save_aiworld_v2(w, p)
            w2 = load_aiworld_v2(p)
            self.assertEqual(w.revision, w2.revision)
            self.assertEqual(len(w.entities), len(w2.entities))

    def test_2_strict_verification_binding_rejects_stale_and_cross_branch_tickets(self) -> None:
        w = create_warehouse_world()
        wm = UnifiedWorldModel(physics_backend=WarehousePhysicsBackend(), hybrid_backend=WarehouseHybridRevisionBackend())
        eng = CounterfactualEngine(wm)
        aids, acts = make_warehouse_action_bank(256)
        goal = {"target_xz": [6.2, 0.10], "radius_m": 0.65, "avoid_hazard": True, "avoid_obstacle": True}
        res = eng.imagine(w, aids, acts, goal)
        ticket = res["ticket"]

        # Apply an intervention -> new branch & new revision
        forked, _ = eng.intervene_and_replan(
            w, InterventionSpec("i1", "shift barrier", entity_edits=[{"entity_id": "barrier_01", "pose_delta": [0, 0, 0.3, 0, 0, 0]}]),
            "b2", "Shifted", aids, acts, goal,
        )
        # Old ticket MUST be rejected on forked world (cross-branch + stale revision)!
        with self.assertRaises(ValueError):
            eng.verify_bound(forked, ticket, goal, lambda _w, _a, _g: {"verified_pass": True})

        # Changed goal MUST be rejected on original world!
        with self.assertRaises(ValueError):
            eng.verify_bound(w, ticket, dict(goal, target_xz=[5.0, 0.0]), lambda _w, _a, _g: {"verified_pass": True})

    def test_3_all_three_operating_modes_routable(self) -> None:
        w = create_warehouse_world()
        wm = UnifiedWorldModel(physics_backend=WarehousePhysicsBackend(), hybrid_backend=WarehouseHybridRevisionBackend())
        aids, acts = make_warehouse_action_bank(256)
        for m in (OperatingMode.PHYSICS_DOMINANT, OperatingMode.HYBRID_REVISION, OperatingMode.LEARNING_DOMINANT):
            used, fcs = wm.forecast(w, aids[:8], acts[:8], mode=m)
            self.assertEqual(used, m)
            self.assertEqual(len(fcs), 8)
            self.assertTrue(all(f.mode_used == m.value for f in fcs))

    def test_4_full_six_scene_warehouse_learns_intervenes_and_transfers_memory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = run_six_scene_warehouse_demo(Path(td) / "warehouse_learned.aiworld.json")
            # Scene 1: uncertain conveyor highlighted
            self.assertTrue(any(h["entity_id"] == "conv_01" for h in out["scene1_import"]["uncertain_highlights"]))
            # Scene 2: nominal imagines a pass, which ACTUALLY FAILS on hidden real conveyor!
            self.assertTrue(out["scene2_imagine"]["nominal_pred_pass"])
            self.assertFalse(out["scene2_imagine"]["hidden_truth_if_executed_unlearned"]["verified_pass"])
            # Scene 3 & 4: localizes conveyor, revises 128 futures, finds new collision risks, & VERIFIED PASS!
            s4 = out["scene3_4_surprise_and_learn"]
            self.assertTrue(s4["inference"]["surprise_detected"])
            self.assertEqual(s4["inference"]["localized_entity_id"], "conv_01")
            self.assertGreater(len(s4["diff_summary"]["newly_invalidated_ids"]), 0)
            self.assertGreater(len(s4["diff_summary"]["new_collision_risk_ids"]), 0)
            self.assertTrue(s4["diff_summary"]["recommendation_changed"])
            self.assertTrue(s4["verified_after_learning"])
            # Scene 5: compound intervention (2x mass + shifted barrier) forks branch & VERIFIED PASS!
            self.assertTrue(out["scene5_intervene"]["verified_after_intervention"])
            # Scene 6: persistence across save/reload AND cross-warehouse memory transfer with ZERO new recordings!
            s6 = out["scene6_remember"]
            self.assertTrue(s6["reloaded_revision_matches"])
            self.assertGreaterEqual(s6["reloaded_memory_count"], 1)
            self.assertTrue(s6["reloaded_verified_pass"])
            self.assertGreaterEqual(len(s6["transferred_memory_ids"]), 1)
            self.assertTrue(s6["sister_warehouse_verified_pass_zero_new_recordings"])


if __name__ == "__main__":
    unittest.main()
