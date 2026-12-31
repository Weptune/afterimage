"""Comprehensive regression tests for the hardened Unified Interactive Rigid-Body Workspace.

Covers every item in outputs/workspace-review/NEXT_FOR_NEON.md:
  1. Entity-ID native contact adapter (A019 Center Pillar, custom A053 Lab Pillar, wall rebound,
     duplicate user names, clean corridor A086).
  2. Separate native simulation vs. neural support gates (retargeted 18-deg slope blocked;
     flat heavy-mass scene abstains ML while preserving native Rapier verification).
  3. Exact canonical bound command (1e-9), mode-bound receipts, strict observation clock validation,
     uneven-timestamp resampling, anomaly carryover guard, and non-default anomaly save/reopen.
  4. Bounded session cache: 0 sims / 0 neural calls on goal move, [1, 1] checks on warm verify,
     invalidation on mass/obstacle/evidence/checkpoint changes, session isolation, cold/warm parity.
  5. 20-case development regression matrix (4 scenes x 5 anomalies) with contact traces & paired diffs.
"""
from __future__ import annotations

import copy
import json
import math
import time
import unittest
from pathlib import Path

from afterimage_core.workspace_engine import (
    DEFAULT_V6_CHECKPOINT,
    REPO_ROOT,
    UnifiedWorkspaceService,
    V6DenseSmallRevisionBackend,
    get_starter_scenes,
    projected_half_extents_xz,
)


CUSTOM_SCENE_PATH = REPO_ROOT / "sandbox" / "examples" / "custom-lab-scene.json"


class HardenedWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.svc = UnifiedWorkspaceService()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.svc.close()

    def test_1_contact_adapter_pillar_wall_duplicate_names_and_clean_a086(self) -> None:
        sid = "t1_contacts"
        # (a) A019 Center Pillar reproducer (exact Codex coordinates!)
        r0 = self.svc.handle({"op": "start", "session_id": sid, "scene_id": "corridor_split", "backend": "nominal", "anomaly": "none"})
        r_a019 = self.svc.handle({
            "op": "edit", "session_id": sid, "world": r0["world"], "backend": "nominal", "anomaly": "none",
            "edits": {"goal_xz": [1.6158, -0.2548], "goal_radius_m": 0.55},
        })
        a019 = next(r for r in r_a019["routes"] if r["id"] == "A019")
        self.assertTrue(a019["obstacle"], "Nominal A019 must flag Center Pillar obstacle contact")
        self.assertFalse(a019["pred_pass"])
        v_a019 = self.svc.handle({
            "op": "verify", "session_id": sid, "world": r_a019["world"], "backend": "nominal", "anomaly": "none",
            "reference": True,
            "ticket": {"action_id": "A019", "action": a019["action"], "bound_digest": r_a019["bound_digest"]},
        })
        self.assertFalse(v_a019["verified_pass"], "A019 hits Center Pillar and MUST fail verification")
        for rt in v_a019["rates"]:
            self.assertTrue(rt["obstacle"], f"Expected obstacle=True at {rt['hz']} Hz: {rt}")
            obs_evs = [c for c in rt["contact_events"] if c["category"] == "obstacle"]
            self.assertTrue(any(c["entity_id"] == "obs_01" and c["time_s"] > 0.0 for c in obs_evs), obs_evs)

        # (b) Custom scene Lab Pillar contact (verify actual native obs_post hit at both rates!)
        custom_raw = json.loads(CUSTOM_SCENE_PATH.read_text(encoding="utf-8"))
        rc = self.svc.handle({"op": "import_scene", "session_id": sid, "data": custom_raw, "backend": "nominal", "anomaly": "none"})
        hit_cand = next(r for r in rc["routes"] if any(c["entity_id"] == "obs_post" for c in r["contact_events"]))
        self.assertTrue(hit_cand["obstacle"], f"Custom {hit_cand['id']} hits Lab Pillar and MUST be flagged obstacle=True")
        vc = self.svc.handle({
            "op": "verify", "session_id": sid, "world": rc["world"], "backend": "nominal", "anomaly": "none",
            "reference": True,
            "ticket": {"action_id": hit_cand["id"], "action": hit_cand["action"], "bound_digest": rc["bound_digest"]},
        })
        self.assertFalse(vc["verified_pass"])
        self.assertTrue(all(rt["obstacle"] and any(c["entity_id"] == "obs_post" for c in rt["contact_events"]) for rt in vc["rates"]))

        # (c) Wall rebound policy: permitted under allow_wall_rebound, forbidden under forbid_walls!
        rw = self.svc.handle({"op": "start", "session_id": sid, "scene_id": "corridor_split", "backend": "nominal", "anomaly": "crosswind_pos"})
        a054_w = next(r for r in rw["routes"] if r["id"] == "A054")
        vw_allow = self.svc.handle({
            "op": "verify", "session_id": sid, "world": rw["world"], "backend": "nominal", "anomaly": "crosswind_pos",
            "wall_policy": "allow_wall_rebound", "reference": True,
            "ticket": {"action_id": "A054", "action": a054_w["action"], "bound_digest": rw["bound_digest"]},
        })
        self.assertTrue(vw_allow["rates"][0]["wall_hit"], "Expected North Bank Wall rebound")
        self.assertTrue(any(c["entity_id"] == "wall_02" and c["category"] == "rebound_wall" for c in vw_allow["rates"][0]["contact_events"]))
        self.assertFalse(vw_allow["rates"][0]["obstacle"], "Permitted wall rebound must not set obstacle=True")

        rw_forbid = self.svc.handle({
            "op": "replan", "session_id": sid, "world": rw["world"], "backend": "nominal",
            "anomaly": "crosswind_pos", "wall_policy": "forbid_walls",
        })
        a054_f = next(r for r in rw_forbid["routes"] if r["id"] == "A054")
        vw_forbid = self.svc.handle({
            "op": "verify", "session_id": sid, "world": rw_forbid["world"], "backend": "nominal",
            "anomaly": "crosswind_pos", "wall_policy": "forbid_walls", "reference": True,
            "ticket": {"action_id": "A054", "action": a054_f["action"], "bound_digest": rw_forbid["bound_digest"]},
        })
        self.assertTrue(vw_forbid["rates"][0]["obstacle"], "forbid_walls policy must reject wall rebound")
        self.assertFalse(vw_forbid["verified_pass"])

        # (d) Duplicate display names ("Pillar" x 2) attributed by distinct entity_id!
        dup_scene = {
            "schema_version": "afterimage_rigid_scene_v1",
            "scene_id": "dup_names_test",
            "title": "Duplicate Pillar Names",
            "domain": "rigid_tabletop",
            "gravity": 9.81, "seconds": 2.4, "launch_yaw_deg": 0.0,
            "floor": {"friction": 0.21, "bounce": 0.15, "slope_deg": 0.0, "size_xz": [10.0, 6.8], "center_xz": [3.0, 0.0]},
            "actor": {"name": "Pillar", "kind": "Box", "pos": [0.0, 0.16, 0.0], "size": [0.36, 0.30, 0.36], "mass": 1.0},
            "goal": {"target_xz": [1.6158, -0.2548], "radius_m": 0.55, "label": "Pad"},
            "obstacles": [
                {"id": "dup_center", "name": "Pillar", "kind": "Box", "role": "obstacle", "pos": [2.10, 0.35, 0.05], "size": [0.42, 0.70, 0.64]},
                {"id": "dup_far", "name": "Pillar", "kind": "Box", "role": "obstacle", "pos": [5.50, 0.35, -1.80], "size": [0.42, 0.70, 0.64]},
            ],
            "hazards": [],
        }
        rd = self.svc.handle({"op": "import_scene", "session_id": sid, "data": dup_scene, "backend": "nominal", "anomaly": "none"})
        hit_routes = [r for r in rd["routes"] if any(c["entity_id"] == "dup_center" for c in r["contact_events"])]
        self.assertGreater(len(hit_routes), 0, "Duplicate-name collision must attribute specifically to entity_id='dup_center'")
        self.assertTrue(all(r["obstacle"] for r in hit_routes))

        # (e) Clean corridor A086 after observing rough_patch -> VERIFIED PASS with zero contacts!
        rc0 = self.svc.handle({"op": "start", "session_id": sid, "scene_id": "corridor_split", "backend": "neural_v6", "anomaly": "rough_patch"})
        top0 = rc0["routes"][0]
        vc0 = self.svc.handle({
            "op": "verify", "session_id": sid, "world": rc0["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "reference": True, "ticket": {"action_id": top0["id"], "action": top0["action"], "bound_digest": rc0["bound_digest"]},
        })
        self.assertFalse(vc0["verified_pass"])
        rc1 = self.svc.handle({
            "op": "observe", "session_id": sid, "world": rc0["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "observation": {
                "label": f"Failed {top0['id']}", "action": top0["action"],
                "actor_path": vc0["actual_path"], "timestamps": vc0["actual_timestamps"], "source_kind": "simulator_probe",
            },
        })
        top1 = rc1["routes"][0]
        self.assertEqual(top1["id"], "A086")
        vc1 = self.svc.handle({
            "op": "verify", "session_id": sid, "world": rc1["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "reference": True, "ticket": {"action_id": top1["id"], "action": top1["action"], "bound_digest": rc1["bound_digest"]},
        })
        self.assertTrue(vc1["verified_pass"], f"Clean A086 must pass both rates: {vc1['rates']}")
        self.assertEqual(vc1["rates"][0]["contact_events"], [])
        self.assertEqual(vc1["rates"][1]["contact_events"], [])

    def test_2_separate_native_and_neural_support_gates(self) -> None:
        sid = "t2_gates"
        # (a) Retargeted 18-deg sloped starter MUST block native verification!
        rs0 = self.svc.handle({"op": "start", "session_id": sid, "scene_id": "unsupported_slope", "backend": "neural_v6", "anomaly": "none"})
        self.assertFalse(rs0["native_support"]["supported"])
        self.assertFalse(rs0["support"]["supported"])
        self.assertTrue(rs0["backend_meta"]["abstained"])
        end0 = rs0["routes"][0]["end_pos"]
        rs1 = self.svc.handle({
            "op": "edit", "session_id": sid, "world": rs0["world"], "backend": "neural_v6", "anomaly": "none",
            "edits": {"goal_xz": [end0[0], end0[2]]},
        })
        vs = self.svc.handle({
            "op": "verify", "session_id": sid, "world": rs1["world"], "backend": "neural_v6", "anomaly": "none",
            "reference": True,
            "ticket": {"action_id": rs1["routes"][0]["id"], "action": rs1["routes"][0]["action"], "bound_digest": rs1["bound_digest"]},
        })
        self.assertTrue(vs["verification_blocked"], "Unsupported 18-deg slope MUST block verification claims!")
        self.assertFalse(vs["verified_pass"])
        self.assertEqual(vs["rates"], [])

        # (b) Flat heavy-actor scene (mass=8 kg): neural abstains, native Rapier verification STILL WORKS!
        r_base = self.svc.handle({"op": "start", "session_id": sid, "scene_id": "corridor_split", "backend": "neural_v6", "anomaly": "none"})
        r_heavy = self.svc.handle({
            "op": "edit", "session_id": sid, "world": r_base["world"], "backend": "neural_v6", "anomaly": "none",
            "edits": {"mass_kg": 8.0},
        })
        self.assertTrue(r_heavy["native_support"]["supported"], "Flat 8 kg rigid body IS supported by native Rapier!")
        self.assertFalse(r_heavy["support"]["supported"], "8 kg is outside v6 neural envelope [0.25, 5.0] kg")
        self.assertTrue(r_heavy["backend_meta"]["abstained"])
        vh = self.svc.handle({
            "op": "verify", "session_id": sid, "world": r_heavy["world"], "backend": "neural_v6", "anomaly": "none",
            "reference": True,
            "ticket": {"action_id": r_heavy["routes"][0]["id"], "action": r_heavy["routes"][0]["action"], "bound_digest": r_heavy["bound_digest"]},
        })
        self.assertFalse(vh["verification_blocked"])
        self.assertEqual(len(vh["rates"]), 2)

    def test_3_command_binding_receipts_clocks_uneven_resampling_and_carryover(self) -> None:
        sid = "t3_provenance"
        r0 = self.svc.handle({"op": "start", "session_id": sid, "scene_id": "corridor_split", "backend": "neural_v6", "anomaly": "rough_patch"})
        top0 = r0["routes"][0]

        # (a) Reject +0.0009 tampered bound command!
        bad_act = [top0["action"][0] + 0.0009, top0["action"][1], top0["action"][2]]
        with self.assertRaises(ValueError):
            self.svc.handle({
                "op": "verify", "session_id": sid, "world": r0["world"], "backend": "neural_v6", "anomaly": "rough_patch",
                "reference": True, "ticket": {"action_id": top0["id"], "action": bad_act, "bound_digest": r0["bound_digest"]},
            })

        # (b) Execution mode bound into verification receipt!
        v_ref = self.svc.handle({
            "op": "verify", "session_id": sid, "world": r0["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "reference": True, "ticket": {"action_id": top0["id"], "action": top0["action"], "bound_digest": r0["bound_digest"]},
        })
        v_nom = self.svc.handle({
            "op": "verify", "session_id": sid, "world": r0["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "reference": False, "ticket": {"action_id": top0["id"], "action": top0["action"], "bound_digest": r0["bound_digest"]},
        })
        self.assertEqual(v_ref["ticket"]["execution_mode"], "reference_simulation")
        self.assertEqual(v_nom["ticket"]["execution_mode"], "nominal_simulation")
        self.assertNotEqual(v_ref["ticket"]["receipt_sha256"], v_nom["ticket"]["receipt_sha256"])

        # (c) Reject malformed observation clocks (duplicate timestamps & mismatched lengths)!
        with self.assertRaises(ValueError):
            self.svc.handle({
                "op": "observe", "session_id": sid, "world": r0["world"], "backend": "neural_v6", "anomaly": "rough_patch",
                "observation": {"label": "Bad dup clock", "action": top0["action"], "actor_path": v_ref["actual_path"], "timestamps": [0.0, 0.0]},
            })
        bad_ts = list(v_ref["actual_timestamps"])
        bad_ts[5] = bad_ts[4]  # duplicate timestamp
        with self.assertRaises(ValueError):
            self.svc.handle({
                "op": "observe", "session_id": sid, "world": r0["world"], "backend": "neural_v6", "anomaly": "rough_patch",
                "observation": {"label": "Non-increasing clock", "action": top0["action"], "actor_path": v_ref["actual_path"], "timestamps": bad_ts},
            })

        # (d) Legitimate uneven timestamps align closely with uniform sampling!
        pts = v_ref["actual_path"]
        ts = v_ref["actual_timestamps"]
        # Subsample unevenly (dense early, sparse mid, dense late)
        uneven_idx = sorted(set(list(range(0, 12)) + list(range(12, len(pts) - 8, 4)) + list(range(len(pts) - 8, len(pts)))))
        r_unif = self.svc.handle({
            "op": "observe", "session_id": sid, "world": r0["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "observation": {"label": "Uniform", "action": top0["action"], "actor_path": pts, "timestamps": ts, "source_kind": "simulator_probe"},
        })
        r_unev = self.svc.handle({
            "op": "observe", "session_id": sid, "world": r0["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "observation": {
                "label": "Uneven", "action": top0["action"],
                "actor_path": [pts[i] for i in uneven_idx],
                "timestamps": [ts[i] for i in uneven_idx],
                "source_kind": "simulator_probe",
            },
        })
        self.assertEqual(r_unif["routes"][0]["id"], r_unev["routes"][0]["id"])

        # (e) Switching anomaly clears incompatible synthetic probe observations instead of silent carryover!
        r_switched = self.svc.handle({
            "op": "replan", "session_id": sid, "world": r_unif["world"], "backend": "neural_v6", "anomaly": "none",
        })
        self.assertEqual(len(r_switched["world"]["observations"]), 0)
        self.assertIsNotNone(r_switched["evidence_cleared_notice"])
        self.assertEqual(r_switched["routes"][0]["id"], top0["id"])

        # (f) Save & reopen preserves non-default reference anomaly (crosswind_neg)!
        rcn = self.svc.handle({"op": "start", "session_id": sid, "scene_id": "corridor_split", "backend": "neural_v6", "anomaly": "crosswind_neg"})
        rcn_obs = self.svc.handle({"op": "observe", "session_id": sid, "world": rcn["world"], "backend": "neural_v6", "anomaly": "crosswind_neg"})
        saved_json = json.dumps(rcn_obs["world"])
        reopened = self.svc.handle({"op": "import_scene", "session_id": "fresh_reopen_tab", "data": saved_json, "backend": "neural_v6"})
        self.assertEqual(reopened["anomaly"], "crosswind_neg")
        self.assertEqual(len(reopened["world"]["observations"]), 1)
        self.assertEqual(reopened["routes"][0]["id"], rcn_obs["routes"][0]["id"])

    def test_4_session_cache_zero_sim_goal_move_warm_verify_invalidation_and_parity(self) -> None:
        sid = "t4_cache"
        r0 = self.svc.handle({"op": "start", "session_id": sid, "scene_id": "corridor_split", "backend": "neural_v6", "anomaly": "rough_patch"})
        self.assertEqual(r0["telemetry"]["sim_batch_sizes"], [128])
        r1 = self.svc.handle({"op": "observe", "session_id": sid, "world": r0["world"], "backend": "neural_v6", "anomaly": "rough_patch"})
        self.assertEqual(r1["telemetry"]["neural_calls"], 1)

        # (a) Pure goal move -> EXACTLY 0 simulator calls and 0 neural passes!
        t0 = time.perf_counter()
        r_goal = self.svc.handle({
            "op": "edit", "session_id": sid, "world": r1["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "edits": {"goal_xz": [3.95, 1.65]},
        })
        goal_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(r_goal["telemetry"]["sim_calls"], 0, f"Pure goal move ran sims: {r_goal['telemetry']}")
        self.assertEqual(r_goal["telemetry"]["neural_calls"], 0, f"Pure goal move ran neural pass: {r_goal['telemetry']}")
        self.assertTrue(r_goal["telemetry"]["nominal_cache_hit"])
        self.assertTrue(r_goal["telemetry"]["revision_cache_hit"])

        # (b) Warm verify -> ONLY the two independent checks [1, 1] and 0 neural passes!
        top_g = r_goal["routes"][0]
        v_warm = self.svc.handle({
            "op": "verify", "session_id": sid, "world": r_goal["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "reference": True, "ticket": {"action_id": top_g["id"], "action": top_g["action"], "bound_digest": r_goal["bound_digest"]},
        })
        self.assertEqual(v_warm["telemetry"]["sim_batch_sizes"], [1, 1], f"Warm verify did extra sims: {v_warm['telemetry']}")
        self.assertTrue(v_warm["telemetry"]["verify_cache_hit"])

        # (c) Mass edit & obstacle edit MUST invalidate nominal + revision caches!
        r_mass = self.svc.handle({
            "op": "edit", "session_id": sid, "world": r_goal["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "edits": {"mass_kg": 1.6},
        })
        self.assertFalse(r_mass["telemetry"]["nominal_cache_hit"])
        self.assertEqual(r_mass["telemetry"]["sim_batch_sizes"], [128])
        self.assertEqual(r_mass["telemetry"]["neural_calls"], 1)

        r_obs_move = self.svc.handle({
            "op": "edit", "session_id": sid, "world": r_mass["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "edits": {"move_obstacle": {"entity_id": "obs_01", "pos_xz": [2.25, -0.15]}},
        })
        self.assertFalse(r_obs_move["telemetry"]["nominal_cache_hit"])
        self.assertEqual(r_obs_move["telemetry"]["sim_batch_sizes"], [128])

        # (d) Cold vs Warm exact parity + isolated session cold verify rebuild!
        cold_svc = UnifiedWorkspaceService(rollout_backend=self.svc.rollout, neural_backend=self.svc.neural)
        cold_goal = cold_svc.handle({
            "op": "replan", "session_id": "cold_isolated_tab", "world": r_goal["world"], "backend": "neural_v6", "anomaly": "rough_patch",
        })
        self.assertEqual(cold_goal["bound_digest"], r_goal["bound_digest"])
        self.assertEqual(cold_goal["forecast_digest"], r_goal["forecast_digest"])
        self.assertEqual(cold_goal["routes"][0]["id"], r_goal["routes"][0]["id"])

        # Verify on a brand-new cold session rebuilds safely and matches warm verify!
        cold_svc2 = UnifiedWorkspaceService(rollout_backend=self.svc.rollout, neural_backend=self.svc.neural)
        v_cold = cold_svc2.handle({
            "op": "verify", "session_id": "cold_verify_tab", "world": r_goal["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "reference": True, "ticket": {"action_id": top_g["id"], "action": top_g["action"], "bound_digest": r_goal["bound_digest"]},
        })
        self.assertFalse(v_cold["telemetry"]["verify_cache_hit"])
        self.assertEqual(v_cold["verified_pass"], v_warm["verified_pass"])
        self.assertEqual(v_cold["ticket"]["receipt_sha256"], v_warm["ticket"]["receipt_sha256"])
        print(f"[cache] pure goal move={goal_ms:.1f}ms (0 sims, 0 neural), warm verify={v_warm['telemetry']['sim_batch_sizes']}")

    def test_5_twenty_case_development_regression_matrix(self) -> None:
        """Development regression across the 4 example scenes x 5 reference conditions with contact traces."""
        custom_raw = json.loads(CUSTOM_SCENE_PATH.read_text(encoding="utf-8"))
        scenes = [
            ("corridor_split", None),
            ("rotated_workshop", None),
            ("open_gallery", None),
            ("custom_lab_table", custom_raw),
        ]
        anomalies = ("rough_patch", "crosswind_pos", "crosswind_neg", "unseen_bumper", "none")
        counts = {"nominal": 0, "analytical": 0, "neural_v6": 0}
        details = {}

        for sc_name, sc_raw in scenes:
            for anom in anomalies:
                sid = f"reg_{sc_name}_{anom}"
                if sc_raw is None:
                    r0 = self.svc.handle({"op": "start", "session_id": sid, "scene_id": sc_name, "backend": "nominal", "anomaly": anom})
                else:
                    r0 = self.svc.handle({"op": "import_scene", "session_id": sid, "data": sc_raw, "backend": "nominal", "anomaly": anom})
                top0 = r0["routes"][0]
                v0 = self.svc.handle({
                    "op": "verify", "session_id": sid, "world": r0["world"], "backend": "nominal", "anomaly": anom,
                    "reference": True, "ticket": {"action_id": top0["id"], "action": top0["action"], "bound_digest": r0["bound_digest"]},
                })
                r_obs = self.svc.handle({
                    "op": "observe", "session_id": sid, "world": r0["world"], "backend": "neural_v6", "anomaly": anom,
                    "observation": {
                        "label": f"Init {top0['id']}", "action": top0["action"],
                        "actor_path": v0["actual_path"], "timestamps": v0["actual_timestamps"], "source_kind": "simulator_probe",
                    },
                })
                case_rec = {}
                for bk in ("nominal", "analytical", "neural_v6"):
                    rb = self.svc.handle({"op": "replan", "session_id": sid, "world": r_obs["world"], "backend": bk, "anomaly": anom})
                    t_bk = rb["routes"][0]
                    vb = self.svc.handle({
                        "op": "verify", "session_id": sid, "world": rb["world"], "backend": bk, "anomaly": anom,
                        "reference": True, "ticket": {"action_id": t_bk["id"], "action": t_bk["action"], "bound_digest": rb["bound_digest"]},
                    })
                    if vb["verified_pass"]:
                        counts[bk] += 1
                    case_rec[bk] = {
                        "action_id": t_bk["id"],
                        "verified_pass": vb["verified_pass"],
                        "rates_dist_m": [rt["distance_m"] for rt in vb["rates"]],
                        "rates_obstacle": [rt["obstacle"] for rt in vb["rates"]],
                        "rates_wall_hit": [rt["wall_hit"] for rt in vb["rates"]],
                        "contacts_120hz": vb["rates"][0]["contact_events"],
                        "contacts_240hz": vb["rates"][1]["contact_events"],
                    }
                details[f"{sc_name}__{anom}"] = case_rec

        # Save dev regression artifact under gitignored sandbox/test-output (never dirty tracked files!)
        out_dir = REPO_ROOT / "sandbox" / "test-output" / "workspace-backend"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "regression_20_cases.json").write_text(
            json.dumps({"counts": counts, "wall_policy": "allow_wall_rebound", "details": details}, indent=2),
            encoding="utf-8",
        )
        print("[20-case dev regression (strict entity-ID contacts, allow_wall_rebound)]:", counts)
        # Honest invariant checks:
        self.assertTrue(details["corridor_split__rough_patch"]["neural_v6"]["verified_pass"])
        self.assertFalse(details["corridor_split__rough_patch"]["nominal"]["verified_pass"])
        # All 4 extreme-drag (unseen_bumper) cases fail honestly without pretending OOD detection
        for sc_name, _ in scenes:
            self.assertFalse(details[f"{sc_name}__unseen_bumper"]["neural_v6"]["verified_pass"])
        # Neural v6 must strictly beat both nominal and analytical on this dev regression panel
        self.assertGreater(counts["neural_v6"], counts["analytical"])
        self.assertGreater(counts["neural_v6"], counts["nominal"])

    def test_6_predicates_equal_hazards_partial_clips_finite_floor_lossless_cache_compare(self) -> None:
        """Covers all four 1873f0e reproducers, explicit goal predicates, and 3-planner comparison."""
        # (a) Explicit goal predicates: vessel containment declined; A086 passes proximity, fails full footprint!
        raw_box = copy.deepcopy(get_starter_scenes()["corridor_split"])
        raw_box["goal"]["half_extents_xz"] = [0.46, 0.46]
        raw_box["goal"]["radius_m"] = 0.598
        raw_box["goal"]["predicate"] = "center_near"
        rb0 = self.svc.handle({"op": "import_scene", "session_id": "t6_pred", "data": raw_box, "backend": "neural_v6", "anomaly": "rough_patch"})
        top0 = rb0["routes"][0]
        vb0 = self.svc.handle({
            "op": "verify", "session_id": "t6_pred", "world": rb0["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "ticket": {"action_id": top0["id"], "action": top0["action"], "bound_digest": rb0["bound_digest"]},
        })
        rb1 = self.svc.handle({
            "op": "observe", "session_id": "t6_pred", "world": rb0["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "observation": {"label": "Init", "action": top0["action"], "actor_path": vb0["actual_path"], "timestamps": vb0["actual_timestamps"], "source_kind": "simulator_probe"},
        })
        a086_near = next(r for r in rb1["routes"] if r["id"] == "A086")
        v_near = self.svc.handle({
            "op": "verify", "session_id": "t6_pred", "world": rb1["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "ticket": {"action_id": "A086", "action": a086_near["action"], "bound_digest": rb1["bound_digest"]},
        })
        self.assertTrue(v_near["verified_pass"], f"A086 should satisfy center_near: {v_near['rates']}")

        # Switch ONLY predicate to footprint_inside_box -> 0 sims, 0 neural calls, A086 MUST FAIL (crate overhangs!)
        rb_fp = self.svc.handle({
            "op": "edit", "session_id": "t6_pred", "world": rb1["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "edits": {"goal_predicate": "footprint_inside_box"},
        })
        self.assertEqual(rb_fp["telemetry"]["sim_calls"], 0)
        self.assertEqual(rb_fp["telemetry"]["neural_calls"], 0)
        a086_fp = next(r for r in rb_fp["routes"] if r["id"] == "A086")
        v_fp = self.svc.handle({
            "op": "verify", "session_id": "t6_pred", "world": rb_fp["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "ticket": {"action_id": "A086", "action": a086_fp["action"], "bound_digest": rb_fp["bound_digest"]},
        })
        self.assertFalse(v_fp["verified_pass"], "A086 overhangs 0.92 m box at 120 Hz and MUST fail footprint_inside_box!")
        self.assertGreater(v_fp["rates"][0]["overhang_m"], 0.1)

        # Vessel containment MUST block verification until user explicitly accepts proximity!
        rb_ves = self.svc.handle({
            "op": "edit", "session_id": "t6_pred", "world": rb1["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "edits": {"goal_predicate": "contain_in_vessel", "goal_is_vessel": True},
        })
        self.assertFalse(rb_ves["native_support"]["supported"])
        self.assertTrue(rb_ves["native_support"]["can_accept_proximity"])
        self.assertFalse(any(r["pred_pass"] for r in rb_ves["routes"]))
        v_ves = self.svc.handle({
            "op": "verify", "session_id": "t6_pred", "world": rb_ves["world"], "backend": "neural_v6", "anomaly": "rough_patch",
            "ticket": {"action_id": "A086", "action": a086_near["action"], "bound_digest": rb_ves["bound_digest"]},
        })
        self.assertTrue(v_ves["verification_blocked"])
        self.assertFalse(v_ves["verified_pass"])

        # (b) Equal-resolution continuous hazard sweep: A124 crossing, swapped IDs, reversed order, near miss
        raw_h = copy.deepcopy(get_starter_scenes()["corridor_split"])
        raw_h.update(default_anomaly="none", seconds=1.5, obstacles=[], hazards=[])
        raw_h["actor"].update(kind="Cylinder", pos=[0.0, 0.046, 0.0], size=[0.05, 0.09, 0.05], bounce=0.0)
        raw_h["floor"].update(size_xz=[24.0, 12.0], center_xz=[5.0, 0.0])
        rh0 = self.svc.handle({"op": "import_scene", "session_id": "t6_haz", "data": raw_h, "backend": "nominal"})
        rt_a124 = next(r for r in rh0["routes"] if r["id"] == "A124")
        cx = (rt_a124["path"][0][0] + rt_a124["path"][1][0]) * 0.5
        cz = (rt_a124["path"][0][2] + rt_a124["path"][1][2]) * 0.5
        raw_h["goal"]["target_xz"] = [rt_a124["end_pos"][0], rt_a124["end_pos"][2]]
        raw_h["goal"]["radius_m"] = 1.0
        times_seen = []
        for swapped in (True, False):
            hz_list = [
                {"id": "b" if swapped else "a", "cx": cx, "cz": cz, "hx": 0.08, "hz": 0.08, "name": "On Path"},
                {"id": "a" if swapped else "b", "cx": -2.0, "cz": -2.0, "hx": 0.08, "hz": 0.08, "name": "Off Path"},
            ]
            if not swapped:
                hz_list = list(reversed(hz_list))
            raw_h["hazards"] = hz_list
            rr = self.svc.handle({"op": "import_scene", "session_id": "t6_haz", "data": raw_h, "backend": "nominal"})
            r_sel = next(r for r in rr["routes"] if r["id"] == "A124")
            vv = self.svc.handle({
                "op": "verify", "session_id": "t6_haz", "world": rr["world"], "backend": "nominal",
                "ticket": {"action_id": "A124", "action": r_sel["action"], "bound_digest": rr["bound_digest"]},
            })
            self.assertFalse(vv["verified_pass"])
            self.assertTrue(all(rt["hazard"] for rt in vv["rates"]))
            times_seen.append([rt["contact_events"][0]["time_s"] for rt in vv["rates"]])
        self.assertEqual(times_seen[0], times_seen[1])

        raw_h["hazards"] = [{"id": "nm", "cx": cx, "cz": cz + 0.25, "hx": 0.08, "hz": 0.08, "name": "Near Miss"}]
        rr_nm = self.svc.handle({"op": "import_scene", "session_id": "t6_haz", "data": raw_h, "backend": "nominal"})
        r_nm = next(r for r in rr_nm["routes"] if r["id"] == "A124")
        vv_nm = self.svc.handle({
            "op": "verify", "session_id": "t6_haz", "world": rr_nm["world"], "backend": "nominal",
            "ticket": {"action_id": "A124", "action": r_nm["action"], "bound_digest": rr_nm["bound_digest"]},
        })
        self.assertTrue(vv_nm["verified_pass"])

        # (c) Physical finite 2x2 m floor rejects A124 exit!
        raw_h["hazards"] = []
        raw_h["floor"].update(size_xz=[2.0, 2.0], center_xz=[0.0, 0.0])
        rr_sf = self.svc.handle({"op": "import_scene", "session_id": "t6_floor", "data": raw_h, "backend": "nominal"})
        r_sf = next(r for r in rr_sf["routes"] if r["id"] == "A124")
        vv_sf = self.svc.handle({
            "op": "verify", "session_id": "t6_floor", "world": rr_sf["world"], "backend": "nominal",
            "ticket": {"action_id": "A124", "action": r_sf["action"], "bound_digest": rr_sf["bound_digest"]},
        })
        self.assertFalse(vv_sf["verified_pass"])
        self.assertTrue(all(rt["floor_exit"] for rt in vv_sf["rates"]))

        # (d) Partial recording clip: 0.4 s nominal prefix -> 0 error, no surprise pin; informative partial -> v6 abstains!
        base_nom = self.svc.handle({"op": "start", "session_id": "t6_part", "anomaly": "none"})
        t_nom = base_nom["routes"][0]
        v_nom = self.svc.handle({
            "op": "verify", "session_id": "t6_part", "world": base_nom["world"], "backend": "neural_v6", "anomaly": "none",
            "ticket": {"action_id": t_nom["id"], "action": t_nom["action"], "bound_digest": base_nom["bound_digest"]},
        })
        q13 = self.svc.handle({
            "op": "observe", "session_id": "t6_part", "world": base_nom["world"], "anomaly": "none",
            "observation": {"label": "Partial nominal", "action": t_nom["action"], "actor_path": v_nom["actual_path"][:13], "timestamps": v_nom["actual_timestamps"][:13], "source_kind": "recorded_clip"},
        })
        self.assertFalse(q13["inference"]["surprise_detected"])
        self.assertLess(q13["inference"]["end_error_m"], 0.01)
        self.assertEqual(len(q13["world"]["physical_memory"]), 0)
        self.assertEqual(q13["routes"][0]["id"], t_nom["id"])

        # Reopened .aiworld with corrupted observation timestamps MUST be rejected!
        bad_world = copy.deepcopy(q13["world"])
        bad_world["observations"][0]["timestamps"][3] = bad_world["observations"][0]["timestamps"][2]
        with self.assertRaises(ValueError):
            self.svc.handle({"op": "import_scene", "session_id": "t6_bad_reopen", "data": bad_world})

        # (e) Lossless cache keys (0.55001 vs 0.55049) match cold run identically!
        raw_c = copy.deepcopy(get_starter_scenes()["corridor_split"])
        raw_c["obstacles"][0]["bounce"] = 0.55001
        self.svc.handle({"op": "import_scene", "session_id": "t6_round", "data": raw_c, "backend": "nominal"})
        raw_c["obstacles"][0]["bounce"] = 0.55049
        two = self.svc.handle({"op": "import_scene", "session_id": "t6_round", "data": raw_c, "backend": "nominal"})
        cold = self.svc.handle({"op": "import_scene", "session_id": "t6_cold", "data": raw_c, "backend": "nominal"})
        self.assertEqual(two["telemetry"]["sim_calls"], 128)
        self.assertEqual(two["bound_digest"], cold["bound_digest"])
        self.assertEqual(two["routes"], cold["routes"])

        # (f) compare_planners deduplicates ties and replays unique actions at 120 & 240 Hz
        rw = self.svc.handle({"op": "start", "session_id": "t6_cmp", "scene_id": "rotated_workshop", "anomaly": "crosswind_neg"})
        rw_obs = self.svc.handle({"op": "observe", "session_id": "t6_cmp", "world": rw["world"], "anomaly": "crosswind_neg"})
        cmp_res = self.svc.handle({"op": "compare_planners", "session_id": "t6_cmp", "world": rw_obs["world"], "anomaly": "crosswind_neg"})
        self.assertFalse(cmp_res["verification_blocked"])
        self.assertEqual(len(cmp_res["comparisons"]), 3)
        by_bk = {c["backend"]: c for c in cmp_res["comparisons"]}
        self.assertFalse(by_bk["nominal"]["measured"]["verified_pass"])
        self.assertTrue(by_bk["neural_v6"]["measured"]["verified_pass"])

    def test_7_oriented_footprint_a088_box_corner_hazard_and_preflight(self) -> None:
        """Permanent regressions from 8208a36 review: A088 rotating box, A054 corner overlap, near miss, preflight & abstention split."""
        # (a) Exact A088 rotating rectangular package regression (pose.json): MUST FAIL with ~0.3229 / 0.2236 m overhang!
        pose_scene = copy.deepcopy(get_starter_scenes()["corridor_split"])
        pose_scene["default_anomaly"] = "none"
        pose_scene["floor"]["size_xz"] = [24.0, 20.0]
        pose_scene["actor"].update(kind="Box", pos=[0.0, 0.13, 0.0], size=[0.80, 0.25, 0.16])
        pose_scene["goal"].update(
            target_xz=[7.305, -1.40855],
            radius_m=0.55,
            half_extents_xz=[0.5903, 0.29305],
            predicate="footprint_inside_box",
        )
        pose_scene["hazards"] = []
        r_pose = self.svc.handle({"op": "import_scene", "session_id": "t7_pose", "data": pose_scene, "backend": "nominal"})
        a088 = next(r for r in r_pose["routes"] if r["id"] == "A088")
        self.assertTrue(a088["footprint_exact"])
        self.assertFalse(a088["pred_pass"], "Nominal A088 rotates and overhangs target box!")
        v_pose = self.svc.handle({
            "op": "verify", "session_id": "t7_pose", "world": r_pose["world"], "backend": "nominal",
            "ticket": {"action_id": "A088", "action": a088["action"], "bound_digest": r_pose["bound_digest"]},
        })
        self.assertFalse(v_pose["verified_pass"], f"Rotating box A088 MUST FAIL footprint_inside_box: {v_pose['rates']}")
        self.assertAlmostEqual(v_pose["rates"][0]["overhang_m"], 0.3229, delta=0.008)
        self.assertAlmostEqual(v_pose["rates"][1]["overhang_m"], 0.2236, delta=0.008)

        # (b) Exact A054 initial square-box corner overlap (corner.json): MUST FAIL at t=0.0 on both rates!
        cor_scene = copy.deepcopy(get_starter_scenes()["corridor_split"])
        cor_scene["default_anomaly"] = "none"
        cor_scene["floor"]["size_xz"] = [24.0, 20.0]
        cor_scene["actor"].update(kind="Box", pos=[0.0, 0.15, 0.0], size=[0.36, 0.30, 0.36])
        cor_scene["goal"].update(target_xz=[4.2357, 1.908], radius_m=1.0, predicate="center_near")
        cor_scene["obstacles"] = []
        cor_scene["hazards"] = [{"id": "corner", "name": "corner", "cx": -0.235, "cz": -0.235, "hx": 0.08, "hz": 0.08}]
        r_cor = self.svc.handle({"op": "import_scene", "session_id": "t7_corner", "data": cor_scene, "backend": "nominal"})
        a054 = next(r for r in r_cor["routes"] if r["id"] == "A054")
        self.assertTrue(a054["hazard"], "Square corner overlap at t=0 MUST set hazard=True")
        v_cor = self.svc.handle({
            "op": "verify", "session_id": "t7_corner", "world": r_cor["world"], "backend": "nominal",
            "ticket": {"action_id": "A054", "action": a054["action"], "bound_digest": r_cor["bound_digest"]},
        })
        self.assertFalse(v_cor["verified_pass"])
        self.assertTrue(all(rt["hazard"] and rt["contact_events"][0]["time_s"] == 0.0 for rt in v_cor["rates"]))

        # Clear near miss for square box (4 cm gap on both axes) -> MUST PASS!
        nm_scene = copy.deepcopy(cor_scene)
        nm_scene["hazards"][0].update(cx=-0.30, cz=-0.30)
        r_nm = self.svc.handle({"op": "import_scene", "session_id": "t7_nm", "data": nm_scene, "backend": "nominal"})
        a054_nm = next(r for r in r_nm["routes"] if r["id"] == "A054")
        v_nm = self.svc.handle({
            "op": "verify", "session_id": "t7_nm", "world": r_nm["world"], "backend": "nominal",
            "ticket": {"action_id": "A054", "action": a054_nm["action"], "bound_digest": r_nm["bound_digest"]},
        })
        self.assertTrue(v_nm["verified_pass"])
        self.assertTrue(all(not rt["hazard"] for rt in v_nm["rates"]))

        # (c) Tilted cylinder exact projected half-extents + shifted forecast must NOT claim footprint_exact!
        hx_c, hz_c, tilt_c = projected_half_extents_xz("Cylinder", [0.20, 0.60, 0.20], [0.70710678, 0.0, 0.0, 0.70710678])
        self.assertAlmostEqual(hx_c, 0.10, delta=1e-4)
        self.assertAlmostEqual(hz_c, 0.30, delta=1e-4)
        self.assertAlmostEqual(tilt_c, 90.0, delta=0.2)

        rc0 = self.svc.handle({"op": "start", "session_id": "t7_fpe", "scene_id": "corridor_split", "backend": "neural_v6", "anomaly": "rough_patch"})
        rc_obs = self.svc.handle({"op": "observe", "session_id": "t7_fpe", "world": rc0["world"], "backend": "neural_v6", "anomaly": "rough_patch"})
        rc_fp = self.svc.handle({"op": "edit", "session_id": "t7_fpe", "world": rc_obs["world"], "backend": "neural_v6", "anomaly": "rough_patch", "edits": {"goal_predicate": "footprint_inside_box"}})
        self.assertTrue(any(r["footprint_exact"] is False for r in rc_fp["routes"]), "Shifted neural forecasts must mark footprint_exact=False!")

        # (d) Preflight blocks actor embedded inside static room box (simple_room failure mode) & repairs via remove_entity / move_actor!
        emb_scene = copy.deepcopy(cor_scene)
        emb_scene["hazards"] = []
        emb_scene["obstacles"] = [{"id": "room_box", "name": "Simple room", "kind": "Box", "role": "wall", "pos": [0.0, 1.0, 0.0], "size": [10.0, 2.0, 10.0]}]
        r_emb = self.svc.handle({"op": "import_scene", "session_id": "t7_pf", "data": emb_scene, "backend": "nominal"})
        self.assertFalse(r_emb["native_support"]["supported"], "Embedded actor MUST block native verification!")
        self.assertEqual(r_emb["native_support"]["status"], "blocked_preflight_overlap")
        self.assertFalse(r_emb["preflight"]["ok"])

        # Repair by excluding room_box -> now supported, and explicitly flags empty_physics_scene=True!
        r_rep = self.svc.handle({"op": "edit", "session_id": "t7_pf", "world": r_emb["world"], "backend": "nominal", "edits": {"remove_entity": "room_box"}})
        self.assertTrue(r_rep["native_support"]["supported"])
        self.assertTrue(r_rep["preflight"]["empty_physics_scene"])
        self.assertEqual(r_rep["preflight"]["retained_solids_count"], 0)

        # (e) compare_planners MUST report ABSTAINED (not ABSTAINED_PASS) when neural_v6 abstains!
        heavy = self.svc.handle({"op": "edit", "session_id": "t7_pf", "world": r_rep["world"], "backend": "neural_v6", "edits": {"mass_kg": 8.0}})
        cmp_h = self.svc.handle({"op": "compare_planners", "session_id": "t7_pf", "world": heavy["world"], "anomaly": "none"})
        n_row = next(c for c in cmp_h["comparisons"] if c["backend"] == "neural_v6")
        self.assertEqual(n_row["verdict_summary"], "ABSTAINED")
        self.assertTrue(n_row["fallback_only"])

    def test_8_video_command_compat_frozen_predict_and_heldout_scoring(self):
        """Video blind-forecast contract: stable table frame, valid-interval analytical, crossing vs control pairs, & strict receipt binding."""
        import numpy as np
        from afterimage_core.workspace_engine import build_hidden_reference_mechanism, scene_dict_to_world, world_to_rapier_spec

        base = {
            "schema_version": "afterimage_rigid_scene_v1",
            "scene_id": "vid_unit_table",
            "title": "Unit Video Tabletop",
            "domain": "rigid_tabletop",
            "gravity": 9.81,
            "seconds": 2.4,
            "launch_yaw_deg": 0.0,
            "floor": {"friction": 0.21, "bounce": 0.15, "slope_deg": 0.0, "size_xz": [6.0, 4.0], "center_xz": [3.0, 2.0]},
            "actor": {"name": "Tracked Box", "kind": "Box", "pos": [0.65, 0.155, 2.0], "size": [0.36, 0.30, 0.36], "mass": 1.0, "friction": 0.21, "bounce": 0.35, "drag": 0.04},
            "goal": {"target_xz": [4.6, 2.0], "radius_m": 0.5, "predicate": "center_near", "label": "Goal"},
            "obstacles": [],
            "hazards": [],
            "default_anomaly": "none",
        }
        imp = self.svc.handle({"op": "import_scene", "session_id": "t8_vid", "data": base, "backend": "neural_v6", "anomaly": "none"})
        w0 = imp["world"]

        # (a) Out-of-envelope launch speed (0.25 m/s) -> neural_v6 abstains cleanly; omitted source_kind -> "unknown"!
        p_slow = self.svc.handle({
            "op": "predict_single_action", "session_id": "t8_vid", "world": w0,
            "action": [0.25, 0.0, 0.0], "anomaly": "none",
        })
        self.assertFalse(p_slow["command_compatibility"]["compatible"])
        self.assertTrue(p_slow["committed"]["predictions"]["neural_v6"]["abstained"])
        self.assertTrue(p_slow["committed"]["predictions"]["neural_v6"]["fallback_only"])
        self.assertEqual(p_slow["committed"]["source_kind"], "unknown")

        # (b) Verify BOTH pairs from physics.json on the 6 x 4 m tabletop:
        #     Pair 1 (non-crossing control): 0 active rough-strip ticks, identical nominal vs hidden paths!
        #     Pair 2 (crossing pair): both clips genuinely cross the rough strip (>150 ticks, >1.5 m drift)!
        w_obj = scene_dict_to_world(w0)
        spec_nom = world_to_rapier_spec(w_obj, hidden_mechanism=None)
        spec_ref = world_to_rapier_spec(w_obj, hidden_mechanism=build_hidden_reference_mechanism(w_obj, "rough_patch"))

        ctrl_c1 = [4.07, 0.0, 0.319]
        ctrl_c2 = [4.114, 0.0, -0.313]
        for act in (ctrl_c1, ctrl_c2):
            sn = self.svc.rollout.simulate_one(spec_nom, act, rate_hz=120)
            sr = self.svc.rollout.simulate_one(spec_ref, act, rate_hz=120)
            self.assertEqual(int(sr.get("diagnostics", {}).get("rough_strip_ticks", 0)), 0)
            max_d = max(float(np.linalg.norm(np.asarray(a) - np.asarray(b))) for a, b in zip(sn["actor_path"], sr["actor_path"]))
            self.assertAlmostEqual(max_d, 0.0, places=5)

        cross_c1 = [4.07, 0.0, 1.12]
        cross_c2 = [4.114, 0.0, 1.30]
        sim_c1 = self.svc.rollout.simulate_one(spec_ref, cross_c1, rate_hz=120)
        sim_c2 = self.svc.rollout.simulate_one(spec_ref, cross_c2, rate_hz=120)
        sim_c1_nom = self.svc.rollout.simulate_one(spec_nom, cross_c1, rate_hz=120)
        sim_c2_nom = self.svc.rollout.simulate_one(spec_nom, cross_c2, rate_hz=120)
        self.assertGreater(int(sim_c1.get("diagnostics", {}).get("rough_strip_ticks", 0)), 150)
        self.assertGreater(int(sim_c2.get("diagnostics", {}).get("rough_strip_ticks", 0)), 150)
        self.assertGreater(float(np.linalg.norm(np.asarray(sim_c1["end_pos"]) - np.asarray(sim_c1_nom["end_pos"]))), 1.4)
        self.assertGreater(float(np.linalg.norm(np.asarray(sim_c2["end_pos"]) - np.asarray(sim_c2_nom["end_pos"]))), 1.5)

        # Truncate Clip 1 to 2.1667 s (valid-interval test inside a 2.4 s requested forecast horizon!)
        c1_cut = [i for i, t in enumerate(sim_c1["timestamps"]) if t <= 2.17]
        c1_path_217 = [sim_c1["actor_path"][i] for i in c1_cut]
        c1_ts_217 = [sim_c1["timestamps"][i] for i in c1_cut]

        # Zero-evidence replay on Clip 2 first
        p_noev = self.svc.handle({
            "op": "predict_single_action", "session_id": "t8_vid", "world": w0,
            "action": cross_c2, "prefix_cutoff_s": 0.2333, "source_kind": "synthetic_video_integration", "anomaly": "none",
        })
        sc_noev = self.svc.handle({
            "op": "score_heldout_clip", "session_id": "t8_vid", "world": w0,
            "committed": p_noev["committed"], "prediction_digest": p_noev["prediction_digest"],
            "measured_path": sim_c2["actor_path"], "measured_timestamps": sim_c2["timestamps"],
            "source_kind": "synthetic_video_integration",
        })
        noev_by_bk = {s["backend"]: s for s in sc_noev["scores"]}
        self.assertAlmostEqual(noev_by_bk["nominal"]["endpoint_err_m"], noev_by_bk["analytical"]["endpoint_err_m"], places=4)
        self.assertAlmostEqual(noev_by_bk["nominal"]["endpoint_err_m"], noev_by_bk["neural_v6"]["endpoint_err_m"], places=4)

        # Now observe Clip 1 (2.1667 s valid duration under 2.4 s horizon) and predict held-out Clip 2!
        obs_r = self.svc.handle({
            "op": "observe", "session_id": "t8_vid", "world": w0, "backend": "neural_v6", "anomaly": "none",
            "observation": {
                "label": "Clip 1 crossing",
                "action": cross_c1,
                "actor_path": c1_path_217,
                "timestamps": c1_ts_217,
                "source_kind": "synthetic_video_integration",
            },
        })
        w_frozen = obs_r["world"]
        calib_receipt = {"width_m": 6.0, "depth_m": 4.0, "forward_axis": "+x", "physical_calibration_checked": True}
        pred_c2 = self.svc.handle({
            "op": "predict_single_action", "session_id": "t8_vid", "world": w_frozen,
            "action": cross_c2, "start_pos_xz": [0.66, 2.01], "prefix_cutoff_s": 0.2333,
            "calibration": calib_receipt, "source_kind": "synthetic_video_integration", "anomaly": "none",
        })
        self.assertEqual(pred_c2["committed"]["observation_count"], 1)
        self.assertFalse(pred_c2["committed"]["predictions"]["neural_v6"]["abstained"])

        # Strict receipt integrity checks:
        # 1) Tampered forecast -> REJECTED
        tampered = copy.deepcopy(pred_c2["committed"])
        tampered["predictions"]["nominal"]["actor_path"][-1][0] += 0.05
        with self.assertRaises(ValueError):
            self.svc.handle({
                "op": "score_heldout_clip", "session_id": "t8_vid", "world": w_frozen,
                "committed": tampered, "prediction_digest": pred_c2["prediction_digest"],
                "calibration": calib_receipt, "measured_path": sim_c2["actor_path"],
                "measured_timestamps": sim_c2["timestamps"], "source_kind": "synthetic_video_integration",
            })
        # 2) Cross-world receipt (submitted against rotated_workshop!) -> REJECTED
        rw_start = self.svc.handle({"op": "start", "session_id": "t8_rw", "scene_id": "rotated_workshop", "backend": "nominal", "anomaly": "none"})
        with self.assertRaises(ValueError):
            self.svc.handle({
                "op": "score_heldout_clip", "session_id": "t8_rw", "world": rw_start["world"],
                "committed": pred_c2["committed"], "prediction_digest": pred_c2["prediction_digest"],
                "measured_path": sim_c2["actor_path"], "measured_timestamps": sim_c2["timestamps"],
            })
        # 3) Provenance relabelling (synthetic -> recorded_video_homography) -> REJECTED
        with self.assertRaises(ValueError):
            self.svc.handle({
                "op": "score_heldout_clip", "session_id": "t8_vid", "world": w_frozen,
                "committed": pred_c2["committed"], "prediction_digest": pred_c2["prediction_digest"],
                "calibration": calib_receipt, "measured_path": sim_c2["actor_path"],
                "measured_timestamps": sim_c2["timestamps"], "source_kind": "recorded_video_homography",
            })
        # 4) No unseen future samples after cutoff -> explicit no_future_samples=True!
        pred_late = self.svc.handle({
            "op": "predict_single_action", "session_id": "t8_vid", "world": w_frozen,
            "action": cross_c2, "prefix_cutoff_s": 2.4, "calibration": calib_receipt,
            "source_kind": "synthetic_video_integration", "anomaly": "none",
        })
        sc_nf = self.svc.handle({
            "op": "score_heldout_clip", "session_id": "t8_vid", "world": w_frozen,
            "committed": pred_late["committed"], "prediction_digest": pred_late["prediction_digest"],
            "calibration": calib_receipt, "measured_path": sim_c2["actor_path"],
            "measured_timestamps": sim_c2["timestamps"], "source_kind": "synthetic_video_integration",
        })
        self.assertTrue(sc_nf["no_future_samples"])
        self.assertIsNone(sc_nf["best_non_abstained_backend"])

        # Valid score_heldout_clip on legitimate shifted start_pos_xz -> scores ONLY unseen samples (> 0.2333 s)!
        scored = self.svc.handle({
            "op": "score_heldout_clip", "session_id": "t8_vid", "world": w_frozen,
            "committed": pred_c2["committed"], "prediction_digest": pred_c2["prediction_digest"],
            "calibration": calib_receipt, "measured_path": sim_c2["actor_path"],
            "measured_timestamps": sim_c2["timestamps"], "source_kind": "synthetic_video_integration",
        })
        self.assertTrue(scored["is_synthetic"])
        self.assertIn("NOT physical validation", scored["validation_scope_label"])
        self.assertFalse(scored["no_future_samples"])
        self.assertGreater(scored["scored_interval_s"][0], 0.2333)
        by_bk = {s["backend"]: s for s in scored["scores"]}
        # Valid-interval analytical MUST activate even with 2.1667 s Clip 1 under 2.4 s horizon (no zero-padded tail!)
        self.assertLess(by_bk["analytical"]["endpoint_err_m"], by_bk["nominal"]["endpoint_err_m"] - 0.15)
        self.assertLess(by_bk["neural_v6"]["endpoint_err_m"], by_bk["nominal"]["endpoint_err_m"] - 0.50)

        # (c) Exact 90°-rotated representation of the SAME 6x4 m table & patch (+Z forward) + different launch direction!
        from afterimage_core.workspace_engine import compute_canonical_frame
        rot_base = copy.deepcopy(base)
        rot_base["scene_id"] = "vid_unit_table_rot90"
        rot_base["launch_yaw_deg"] = 90.0
        rot_base["floor"]["size_xz"] = [4.0, 6.0]
        rot_base["floor"]["center_xz"] = [2.0, 3.0]
        rot_base["actor"]["pos"] = [2.0, 0.155, 0.65]
        rot_base["goal"]["target_xz"] = [2.0, 4.6]
        imp_rot = self.svc.handle({"op": "import_scene", "session_id": "t8_rot", "data": rot_base, "backend": "neural_v6", "anomaly": "none"})
        w_rot_obj = scene_dict_to_world(imp_rot["world"])
        rot_frame = compute_canonical_frame(w_rot_obj)
        # Rotate the EXACT same physical patch [x_local in 1.05..3.45, z_local in 0.45..2.50] into world coords!
        rc_pts = [rot_frame.to_world_pt([lx, 0.0, lz]) for lx in (1.05, 3.45) for lz in (0.45, 2.50)]
        rot_patch = {
            "kind": "localized_rough_strip",
            "box": [
                round(min(p[0] for p in rc_pts), 3), round(max(p[0] for p in rc_pts), 3),
                round(min(p[2] for p in rc_pts), 3), round(max(p[2] for p in rc_pts), 3),
            ],
            "extra_decel": 3.15,
        }
        spec_rot_ref = world_to_rapier_spec(w_rot_obj, hidden_mechanism=rot_patch)
        rot_c1 = [round(c, 4) for c in rot_frame.to_world_vec([4.07, 0.0, 1.12])]
        rot_c2 = [round(c, 4) for c in rot_frame.to_world_vec([4.15, 0.0, 0.98])]
        sim_rc1 = self.svc.rollout.simulate_one(spec_rot_ref, rot_c1, rate_hz=120)
        sim_rc2 = self.svc.rollout.simulate_one(spec_rot_ref, rot_c2, rate_hz=120)
        self.assertGreater(int(sim_rc1.get("diagnostics", {}).get("rough_strip_ticks", 0)), 100)
        obs_rot = self.svc.handle({
            "op": "observe", "session_id": "t8_rot", "world": imp_rot["world"], "backend": "neural_v6", "anomaly": "none",
            "observation": {
                "label": "Clip 1 rot90", "action": rot_c1,
                "actor_path": sim_rc1["actor_path"], "timestamps": sim_rc1["timestamps"],
                "source_kind": "synthetic_video_integration",
            },
        })
        p_rot = self.svc.handle({
            "op": "predict_single_action", "session_id": "t8_rot", "world": obs_rot["world"],
            "action": rot_c2, "prefix_cutoff_s": 0.2333, "source_kind": "synthetic_video_integration", "anomaly": "none",
        })
        sc_rot = self.svc.handle({
            "op": "score_heldout_clip", "session_id": "t8_rot", "world": obs_rot["world"],
            "committed": p_rot["committed"], "prediction_digest": p_rot["prediction_digest"],
            "measured_path": sim_rc2["actor_path"], "measured_timestamps": sim_rc2["timestamps"],
            "source_kind": "synthetic_video_integration",
        })
        rot_by_bk = {s["backend"]: s for s in sc_rot["scores"]}
        self.assertFalse(rot_by_bk["neural_v6"]["abstained"])
        self.assertLess(rot_by_bk["neural_v6"]["endpoint_err_m"], rot_by_bk["nominal"]["endpoint_err_m"])

        # (d) Out-of-envelope mass (0.08 kg): neural_v6 abstains cleanly & best_non_abstained_backend picks nominal/analytical!
        light_scene = copy.deepcopy(base)
        light_scene["actor"]["mass"] = 0.08
        imp_l = self.svc.handle({"op": "import_scene", "session_id": "t8_light", "data": light_scene, "backend": "neural_v6", "anomaly": "none"})
        pred_l = self.svc.handle({
            "op": "predict_single_action", "session_id": "t8_light", "world": imp_l["world"],
            "action": cross_c2, "source_kind": "recorded_video_homography", "anomaly": "none",
        })
        self.assertTrue(pred_l["committed"]["predictions"]["neural_v6"]["abstained"])
        sc_l = self.svc.handle({
            "op": "score_heldout_clip", "session_id": "t8_light", "world": imp_l["world"],
            "committed": pred_l["committed"], "prediction_digest": pred_l["prediction_digest"],
            "measured_path": pred_l["committed"]["predictions"]["nominal"]["actor_path"],
            "measured_timestamps": pred_l["committed"]["predictions"]["nominal"]["timestamps"],
            "source_kind": "recorded_video_homography",
        })
        self.assertFalse(sc_l["is_synthetic"])
        self.assertIn(sc_l["best_non_abstained_backend"], ("nominal", "analytical"))
        self.assertTrue(next(s for s in sc_l["scores"] if s["backend"] == "neural_v6")["abstained"])

        # (e) Physical consistency & integrity regressions (fast.json inherited-fall, left-domain, omitted calib, synthetic->real):
        # 1) Omitted required calibration at score time MUST be rejected!
        with self.assertRaises(ValueError):
            self.svc.handle({
                "op": "score_heldout_clip", "session_id": "t8_vid", "world": w_frozen,
                "committed": pred_c2["committed"], "prediction_digest": pred_c2["prediction_digest"],
                "measured_path": sim_c2["actor_path"], "measured_timestamps": sim_c2["timestamps"],
                "source_kind": "synthetic_video_integration",
            })
        # 2) Relabelling synthetic observations as real video at prediction time MUST be rejected!
        with self.assertRaises(ValueError):
            self.svc.handle({
                "op": "predict_single_action", "session_id": "t8_vid", "world": w_frozen,
                "action": cross_c2, "source_kind": "recorded_video_homography", "anomaly": "none",
            })
        # 3) Exact fast.json 20%-faster launch ([5.0139, 0, 1.3912]): nominal exits table & falls validly,
        #    while revised trajectories that inherit falling Y while supported MUST be invalidated & excluded from winner!
        fast_act = [5.0139, 0.0, 1.3912]
        sim_fast_ref = self.svc.rollout.simulate_one(spec_ref, fast_act, rate_hz=120)
        p_fast = self.svc.handle({
            "op": "predict_single_action", "session_id": "t8_vid", "world": w_frozen,
            "action": fast_act, "start_pos_xz": [0.6807, 2.0136], "prefix_cutoff_s": 0.2333,
            "calibration": calib_receipt, "source_kind": "synthetic_video_integration", "anomaly": "none",
        })
        sc_fast = self.svc.handle({
            "op": "score_heldout_clip", "session_id": "t8_vid", "world": w_frozen,
            "committed": p_fast["committed"], "prediction_digest": p_fast["prediction_digest"],
            "calibration": calib_receipt, "measured_path": sim_fast_ref["actor_path"],
            "measured_timestamps": sim_fast_ref["timestamps"], "source_kind": "synthetic_video_integration",
        })
        fast_by_bk = {s["backend"]: s for s in sc_fast["scores"]}
        self.assertTrue(fast_by_bk["nominal"]["physically_valid"])
        self.assertTrue(fast_by_bk["nominal"]["predicted_fall"])
        self.assertFalse(fast_by_bk["neural_v6"]["physically_valid"])
        self.assertEqual(fast_by_bk["neural_v6"]["invalidity_code"], "inherited_fall_while_supported")
        self.assertTrue(fast_by_bk["neural_v6"]["excluded_from_winner"])
        self.assertIsNone(fast_by_bk["neural_v6"]["endpoint_err_m"])
        self.assertIsNotNone(fast_by_bk["neural_v6"]["raw_endpoint_err_m"])
        self.assertFalse(fast_by_bk["analytical"]["physically_valid"])
        self.assertEqual(sc_fast["best_non_abstained_backend"], "nominal")
        self.assertEqual(sc_fast["best_primary_backend"], "nominal")
        self.assertEqual(sc_fast["valid_primary_count"], 1)
        self.assertIsNotNone(sc_fast["pre_reveal_recommendation"])
        self.assertEqual(sc_fast["pre_reveal_recommendation"]["primary_backend"], "nominal")
        self.assertIsNotNone(sc_fast["baseline_clip1_replay_score"])
        self.assertIsNotNone(sc_fast["native_revised_replay_score"])
        self.assertEqual(sc_fast["native_revised_replay_score"]["extra_sim_calls"], 1)
        # Shared post-prefix time mask MUST have identical sample count across ALL scored methods!
        c_n = sc_fast["common_samples"]
        self.assertGreater(c_n, 20)
        for s in sc_fast["scores"]:
            self.assertEqual(s["overlap_samples"], c_n)
        self.assertEqual(sc_fast["baseline_clip1_replay_score"]["overlap_samples"], c_n)
        self.assertEqual(sc_fast["native_revised_replay_score"]["overlap_samples"], c_n)
        # Overall retrospective lowest observed MUST identify the 0.13-0.25 m native inferred replay, NOT the 3 m fall!
        self.assertEqual(sc_fast["lowest_overall_observed"]["id"], "native_revised_replay")
        self.assertLess(sc_fast["lowest_overall_observed"]["endpoint_err_m"], 0.40)
        # Valid prefix drawn for neural_v6 must stop strictly before first_invalid_tick!
        nv6_pred = p_fast["committed"]["predictions"]["neural_v6"]
        self.assertEqual(len(nv6_pred["valid_actor_path"]), nv6_pred["first_invalid_tick"])

        # 3b) Exploratory rerun & manual velocity provenance enforcement + separate editable assumption what-if!
        p_exp = self.svc.handle({
            "op": "predict_single_action", "session_id": "t8_vid", "world": w_frozen,
            "action": [4.1, 0.0, -0.3], "start_pos_xz": [0.65, 2.0], "prefix_cutoff_s": 0.2333,
            "calibration": calib_receipt, "source_kind": "synthetic_video_integration",
            "attempt_kind": "blind_first_attempt",  # previewed_before_commit=True MUST force exploratory_rerun!
            "previewed_before_commit": True, "launch_velocity_source": "manual_override",
            "anomaly": "none",
        })
        self.assertEqual(p_exp["committed"]["attempt_kind"], "exploratory_rerun")
        self.assertEqual(p_exp["committed"]["launch_velocity_source"], "manual_override")
        inf_asm = p_fast["committed"]["inferred_assumption"]
        self.assertIsNotNone(inf_asm)
        self.assertIn("observed_slowdown_box", inf_asm)
        self.assertAlmostEqual(inf_asm["assumed_padding_m"], 0.65, places=3)
        # Separate post-reveal what-if replay (shrinking Z_min so bypass misses the patch)
        sim_bypass_ref = self.svc.rollout.simulate_one(spec_ref, ctrl_c2, rate_hz=120)
        wi_resp = self.svc.handle({
            "op": "replay_assumption_whatif", "session_id": "t8_vid", "world": w_frozen,
            "action": ctrl_c2, "start_pos_xz": [0.65, 2.0],
            "assumption": {"box": [1.8, 3.9, 2.45, 3.4], "extra_decel": inf_asm["extra_decel"], "enabled": True},
            "edited_after_reveal": True, "prefix_cutoff_s": 0.2333,
            "measured_path": sim_bypass_ref["actor_path"], "measured_timestamps": sim_bypass_ref["timestamps"],
        })
        self.assertFalse(wi_resp["is_blind_forecast"])
        self.assertTrue(wi_resp["edited_after_reveal"])
        self.assertEqual(wi_resp["extra_sim_calls"], 1)
        self.assertLess(wi_resp["score"]["endpoint_err_m"], 0.10)

        # 3c) Recording byte-SHA256 evidence binding & pre-reveal consequential disagreement!
        demo_sha = "a" * 64
        other_sha = "b" * 64
        obs_sha = self.svc.handle({
            "op": "observe", "session_id": "t8_sha", "world": imp["world"], "backend": "neural_v6", "anomaly": "none",
            "observation": {
                "label": "Clip 1 with byte digest", "action": cross_c1,
                "actor_path": sim_c1["actor_path"], "timestamps": sim_c1["timestamps"],
                "source_kind": "synthetic_video_integration",
                "recording_content_sha256": demo_sha,
            },
        })
        p_same_ev = self.svc.handle({
            "op": "predict_single_action", "session_id": "t8_sha", "world": obs_sha["world"],
            "action": cross_c1, "start_pos_xz": [0.65, 2.0], "prefix_cutoff_s": 0.2333,
            "calibration": calib_receipt, "source_kind": "synthetic_video_integration",
            "recording_content_sha256": demo_sha, "attempt_kind": "blind_first_attempt",
            "anomaly": "none",
        })
        self.assertTrue(p_same_ev["committed"]["is_in_evidence"])
        self.assertEqual(p_same_ev["committed"]["attempt_kind"], "evidence_reconstruction")
        self.assertTrue(p_same_ev["committed"]["previewed_before_commit"])
        p_new_clip = self.svc.handle({
            "op": "predict_single_action", "session_id": "t8_sha", "world": obs_sha["world"],
            "action": fast_act, "start_pos_xz": [0.6807, 2.0136], "prefix_cutoff_s": 0.2333,
            "calibration": calib_receipt, "source_kind": "synthetic_video_integration",
            "recording_content_sha256": other_sha, "attempt_kind": "blind_first_attempt",
            "anomaly": "none",
        })
        self.assertFalse(p_new_clip["committed"]["is_in_evidence"])
        self.assertEqual(p_new_clip["committed"]["attempt_kind"], "blind_first_attempt")
        dis = p_new_clip["committed"]["consequential_disagreement"]
        self.assertTrue(dis["has_disagreement"])
        self.assertEqual(dis["kind"], "fall_vs_stop")
        self.assertEqual(len(dis["outcomes"]), 2)

        # 4) Revised on-table trajectory leaving supported planar domain MUST be invalidated at exit tick!
        from afterimage_core.workspace_engine import audit_forecast_physical_consistency
        nom_stay = self.svc.rollout.simulate_one(spec_nom, ctrl_c1, rate_hz=120)
        fake_exit_path = [list(p) for p in nom_stay["actor_path"]]
        fake_exit_path[-3] = [6.35, 0.15, 2.3]
        fake_exit_path[-2] = [6.50, 0.15, 2.3]
        fake_exit_path[-1] = [6.65, 0.15, 2.3]
        aud_exit = audit_forecast_physical_consistency(
            w_obj, nom_stay, fake_exit_path, nom_stay["timestamps"], backend="neural_v6"
        )
        self.assertFalse(aud_exit["physically_valid"])
        self.assertEqual(aud_exit["invalidity_code"], "left_supported_domain")
        self.assertEqual(aud_exit["first_invalid_tick"], len(fake_exit_path) - 3)

    def test_9_auto_video_horizon_terminal_states_and_evidence_compat(self) -> None:
        """Regressions from 3554989 review: horizon.py auto-finish, still_moving state, and strict Clip 1 evidence compatibility."""
        import numpy as np

        # (a) Exact horizon.py vs long.py parity: low-friction 1.0 s clip pushed 1.2x MUST exit edge at ~2.84 s,
        # NEVER falsely declared stopped at 1.6 s!
        ts = np.arange(31) / 30.0
        xs = 0.1 + 0.3 * ts - 0.5 * 0.03 * (ts ** 2)
        req_h = {
            "op": "auto_explore_video",
            "obs_path_xz": [[float(x), 0.33] for x in xs],
            "obs_timestamps": [float(t) for t in ts],
            "plane_mode": "plane_relative",
            "plane_bounds": [1.0, 0.66],
            "scale_known": False,
            "intervention": {"speed_scale": 1.2, "angle_delta_deg": 0.0, "friction_scale": 1.0, "label": "20% faster"},
        }
        rh = self.svc.handle(req_h)
        rl = self.svc.handle(dict(req_h, horizon_s=4.0))
        self.assertEqual(rh["decision_mode"], "consensus_fall")
        self.assertEqual(rl["decision_mode"], "consensus_fall")
        self.assertEqual(rh["displayed_forecasts"][0]["terminal_state"], "edge_exit")
        self.assertAlmostEqual(rh["displayed_forecasts"][0]["fall_time_s"], 2.84, delta=0.06)
        self.assertAlmostEqual(rh["displayed_forecasts"][0]["fall_time_s"], rl["displayed_forecasts"][0]["fall_time_s"], delta=1e-4)

        # (b) Bounded simulation cap while moving (and image_relative without visible edges) MUST report still_moving, NEVER rest!
        r_cap = self.svc.handle(dict(req_h, max_sim_s=1.2))
        self.assertEqual(r_cap["decision_mode"], "consensus_still_moving")
        self.assertEqual(r_cap["displayed_forecasts"][0]["terminal_state"], "still_moving")
        self.assertGreater(r_cap["displayed_forecasts"][0]["final_speed_units_s"], 0.25)

        r_img_zero = self.svc.handle(dict(
            req_h,
            plane_mode="image_relative",
            intervention={"speed_scale": 1.0, "angle_delta_deg": 0.0, "friction_scale": 0.0, "label": "Zero friction"},
        ))
        self.assertEqual(r_img_zero["displayed_forecasts"][0]["terminal_state"], "still_moving")
        self.assertFalse(r_img_zero["displayed_forecasts"][0]["predicted_fall"])

        # (c) Strict Clip 1 evidence compatibility on localized rough patch:
        # Build a clean rough-patch Clip 1 (smooth entry x=0.10..0.44, rough zone x>=0.44 stops at x~0.60)
        from afterimage_core.workspace_engine import _integrate_planar_slide_2d
        sim_c1 = _integrate_planar_slide_2d(
            [0.10, 0.35], [0.78, 0.0],
            a_base=0.20, auto_finish=True, max_sim_s=4.0,
            plane_mode="plane_relative", width_u=1.0, depth_u=0.66,
            patch_box=[0.42, 0.72, 0.15, 0.55], a_extra=1.25,
        )
        req_patch = {
            "op": "auto_explore_video",
            "obs_path_xz": sim_c1["path_xz"],
            "obs_timestamps": sim_c1["timestamps"],
            "plane_mode": "plane_relative",
            "plane_bounds": [1.0, 0.66],
            "scale_known": False,
            "intervention": {"speed_scale": 1.2, "angle_delta_deg": 0.0, "friction_scale": 1.0, "label": "20% faster"},
        }
        rp12 = self.svc.handle(req_patch)
        self.assertTrue(rp12["inferred_summary"]["has_local_slowdown"])
        compat_ids = [e["id"] for e in rp12["all_explanations"]]
        diag_ids = [e["id"] for e in rp12["diagnostic_explanations"]]
        self.assertIn("local_slowdown_ends", compat_ids)
        self.assertIn("local_slowdown_continues", compat_ids)
        self.assertNotIn("smooth_baseline", compat_ids, "Clip-1-falsified smooth_baseline must NEVER be an evidence-compatible explanation!")
        self.assertIn("smooth_baseline", diag_ids)
        # Every displayed forecast must be evidence-compatible on Clip 1!
        for f in rp12["displayed_forecasts"]:
            self.assertTrue(f["evidence_compatible"])
            self.assertLess(f["obs_mean_err_frac"], 0.06)
            self.assertLess(f["obs_end_err_frac"], 0.10)

        # At 1.45x faster, genuine evidence-compatible stop-vs-edge disagreement appears between the two patch extents!
        rp145 = self.svc.handle(dict(
            req_patch,
            intervention={"speed_scale": 1.45, "angle_delta_deg": 0.0, "friction_scale": 1.0, "label": "45% faster"},
        ))
        self.assertEqual(rp145["decision_mode"], "material_disagreement_fall_vs_stop")
        self.assertEqual(len(rp145["displayed_forecasts"]), 2)
        self.assertEqual({f["terminal_state"] for f in rp145["displayed_forecasts"]}, {"rest", "edge_exit"})
        self.assertTrue(all(f["evidence_compatible"] for f in rp145["displayed_forecasts"]))

        # (d) Truncated 1 s still-moving clip (unfinished.py & countercheck.py regressions):
        #     NEVER reject a model for an edge exit predicted AFTER the recording ended!
        ts_u = np.arange(31) / 30.0
        for dec_u, expect_mode in [(0.048, "material_disagreement_fall_vs_stop"), (0.03, "consensus_fall")]:
            xs_u = 0.1 + 0.3 * ts_u - 0.5 * dec_u * (ts_u ** 2)
            req_u = {
                "op": "auto_explore_video",
                "obs_path_xz": [[float(x), 0.3] for x in xs_u],
                "obs_timestamps": ts_u.tolist(),
                "obs_start_xz": [0.1, 0.3],
                "obs_raw_prefix_vel_xz": [0.3 - 0.12 * dec_u, 0.0],
                "plane_mode": "plane_relative",
                "plane_bounds": [1.0, 0.66],
                "scale_known": False,
                "intervention": {"speed_scale": 1.0, "angle_delta_deg": 0.0, "friction_scale": 1.0, "label": "Same speed"},
            }
            ru = self.svc.handle(req_u)
            self.assertEqual(ru["decision_mode"], expect_mode, f"dec={dec_u} failed: {ru['decision_mode']}")
            self.assertEqual(len(ru["all_explanations"]), 3)
            self.assertEqual(ru["best_supported_id"], "uniform_surface")
            if dec_u == 0.048:
                # Nonzero clock origin (+2 s and +10 s) MUST give bit-for-bit identical fits & predictions!
                ru2 = self.svc.handle(dict(req_u, obs_timestamps=(ts_u + 2.0).tolist()))
                ru10 = self.svc.handle(dict(req_u, obs_timestamps=(ts_u + 10.0).tolist()))
                self.assertEqual(ru["decision_mode"], ru2["decision_mode"])
                self.assertEqual(ru["decision_mode"], ru10["decision_mode"])
                self.assertEqual(ru["all_explanations"], ru2["all_explanations"])
                self.assertEqual(ru["all_explanations"], ru10["all_explanations"])
                self.assertEqual(ru["inferred_summary"], ru10["inferred_summary"])

        # (e) Genuine within-window early-exit contradiction:
        #     Fast launch that hits a mid-table rough patch and stays inside bounds through t=1.8 s
        #     makes smooth_baseline predict an exit DURING the recording -> MUST be rejected with contradiction reason!
        sim_early_stop = _integrate_planar_slide_2d(
            [0.10, 0.33], [1.15, 0.0],
            a_base=0.12, auto_finish=False, horizon_s=1.8,
            plane_mode="plane_relative", width_u=1.0, depth_u=0.66,
            patch_box=[0.42, 0.85, 0.10, 0.56], a_extra=2.1,
        )
        r_wc = self.svc.handle({
            "op": "auto_explore_video",
            "obs_path_xz": sim_early_stop["path_xz"],
            "obs_timestamps": sim_early_stop["timestamps"],
            "plane_mode": "plane_relative",
            "plane_bounds": [1.0, 0.66],
            "scale_known": False,
            "intervention": {"speed_scale": 1.0, "angle_delta_deg": 0.0, "friction_scale": 1.0, "label": "Same speed"},
        })
        sb_diag = next((d for d in r_wc["diagnostic_explanations"] if d["id"] == "smooth_baseline"), None)
        self.assertIsNotNone(sb_diag, "smooth_baseline must be rejected into diagnostic_explanations")
        self.assertIn("later recorded frames stayed inside", sb_diag["rejection_reason"])

        # (f) Zero-compatible-model honesty (boomerang curved track no linear slide can explain):
        #     MUST report no_compatible_model, NEVER promote rejected model into all_explanations or displayed_forecasts!
        ts_b = np.arange(40) / 30.0
        pts_b = [[float(0.15 + 0.55 * np.sin(2.5 * t)), float(0.25 + 0.30 * (1.0 - np.cos(2.5 * t)))] for t in ts_b]
        r_zero = self.svc.handle({
            "op": "auto_explore_video",
            "obs_path_xz": pts_b,
            "obs_timestamps": ts_b.tolist(),
            "plane_mode": "plane_relative",
            "plane_bounds": [1.0, 0.66],
            "scale_known": False,
            "intervention": {"speed_scale": 1.0, "angle_delta_deg": 0.0, "friction_scale": 1.0, "label": "Same speed"},
        })
        self.assertEqual(r_zero["decision_mode"], "no_compatible_model")
        self.assertIsNone(r_zero["best_supported_id"])
        self.assertEqual(len(r_zero["all_explanations"]), 0)
        self.assertEqual(len(r_zero["displayed_forecasts"]), 0)
        self.assertGreaterEqual(len(r_zero["diagnostic_explanations"]), 1)
        self.assertNotIn("±0%", r_zero["headline"])


if __name__ == "__main__":
    unittest.main()
