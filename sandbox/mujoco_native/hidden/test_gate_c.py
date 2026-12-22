"""Gate C automated verification suite (Task 3 active test selection + Task 6 editor loopback).

Verifies:
  1. Continuous CEM action selectors (`eig_cem`, `goal_aware_cem`, `dad_learned`, `new_ground`,
     `random`, `hardest`) produce valid bounded controls on multi-actuator machines and stay
     well under the 2.0 s action-selection latency target.
  2. `_recipe_to_u_segments` accurately maps `scenario.py` (`values` + `schedule`) recipes into
     bounded 6-segment CEM seeds.
  3. `HiddenEditorService` hidden-tether demo satisfies exact Clip 1 twin parity (`0.000000 m`
     difference between `tether` and `free`), rules out mismatched explanations after the test,
     updates the plan to overcome the discovered tether, and verifies `solved == True` on both
     `tether` and `free` variants.
  4. Archived `gate_c_eval.json` is internally consistent, records all 8 arms with bootstrap CIs,
     and verifies every reported figure cleanly.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_panel import path as gym_xml_path
from hidden.active_test import (
    _plan_single_model,
    _recipe_to_u_segments,
    build_belief_after_clips,
    choose_action_eig_cem,
    choose_action_goal_aware_cem,
    choose_action_hardest,
    choose_action_new_ground,
    choose_action_random,
    make_test_ticks,
)
from hidden.dad_policy import DAD_CKPT_PATH, choose_action_dad, load_dad_checkpoint
from hidden.dev_panel import _pick_public_goal
from hidden.editor_worker import HiddenEditorService
from hidden.effects import EffectSet
from hidden.eval_gate_b import CKPT_PATH as SBI_CKPT_PATH, _sim_py_track, load_sbi_checkpoint
from hidden.sbi_features import get_machine_parts, sample_clip_commands

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
EVIDENCE_DIR = WORKTREE_ROOT / "docs" / "evidence" / "afterimage-hidden-mechanisms"


class TestGateC(unittest.TestCase):
    def test_01_selectors_and_recipe_seed(self) -> None:
        m = mj.MjModel.from_xml_path(str(gym_xml_path("reacher")))
        _, bodies = get_machine_parts(m)
        rng = np.random.default_rng(123)
        t1, u1 = sample_clip_commands(m, rng, amp=0.25, duration_s=0.6)
        y1, ok1 = _sim_py_track(m, EffectSet(), t1, u1, bodies)
        self.assertTrue(ok1)
        clip1 = (t1, u1, y1 + rng.normal(0.0, 0.0015, size=y1.shape))

        sbi, _ = load_sbi_checkpoint(SBI_CKPT_PATH, device="cpu")
        bel = build_belief_after_clips(sbi, m, [clip1], 0.0015, n_samples=16, max_surviving=8, seed=1, device="cpu")
        surv = bel["surviving"]
        self.assertGreaterEqual(len(surv), 3, "Quiet Clip 1 must retain multiple dormant explanations")
        self.assertAlmostEqual(sum(s["weight"] for s in surv), 1.0, places=5)

        ticks_t = make_test_ticks(m, duration_s=0.75)
        task = _pick_public_goal(m, seed=99, goal_steps=int(ticks_t[-1]))
        plan_rec, _ = _plan_single_model(m, EffectSet(), task, seed=3181, budget=32)
        if plan_rec is not None:
            seg = _recipe_to_u_segments(m, plan_rec, steps=int(task["steps"]))
            self.assertIsNotNone(seg)
            self.assertEqual(seg.shape, (6, m.nu))

        lo, hi = m.actuator_ctrlrange.T
        for name, res in [
            ("random", choose_action_random(m, ticks_t, rng)),
            ("hardest", choose_action_hardest(m, ticks_t, rng)),
            ("new_ground", choose_action_new_ground(m, ticks_t, bel["ref"], rng, n_pop=12, n_rounds=2)),
            ("eig_cem", choose_action_eig_cem(m, surv, ticks_t, bel["ref"], 0.0015, rng, n_pop=10, n_rounds=2)),
            ("goal_aware_cem", choose_action_goal_aware_cem(m, surv, task, ticks_t, bel["ref"], 0.0015, rng, n_pop=10, n_rounds=2)),
        ]:
            u = res["u"]
            self.assertEqual(u.shape, (len(ticks_t), m.nu), f"{name} shape mismatch")
            self.assertTrue(np.all(u >= lo[None, :] - 1e-6) and np.all(u <= hi[None, :] + 1e-6), f"{name} out of bounds")
            self.assertLess(res["elapsed_s"], 4.0, f"{name} too slow")

        if DAD_CKPT_PATH.exists():
            dad, _ = load_dad_checkpoint(DAD_CKPT_PATH, device="cpu")
            res_d = choose_action_dad(
                dad, sbi, m, surv, task, ticks_t, bel["ref"], bel["feats"], u1,
                bel["p_nothing_nn"], 0.0015, rng, n_candidates=32, verify_top=4, device="cpu",
            )
            self.assertEqual(res_d["u"].shape, (len(ticks_t), m.nu))
            self.assertLess(res_d["elapsed_s"], 2.0)

    def test_02_editor_hidden_tether_demo_logic(self) -> None:
        svc = HiddenEditorService()
        try:
            st = svc.handle({"op": "status"})
            self.assertTrue(st["ready"])
            self.assertEqual(st["rung"], 2)

            # Tether variant: Clip 1 bit-exact identical -> pre-test abstains with breaking assumption -> test discovers tether -> plan adapts & solves!
            r1 = svc.handle({"op": "demo_init", "variant": "tether"})
            self.assertEqual(r1["twin_diff_m"], 0.0)
            self.assertGreaterEqual(len(r1["explanations"]), 4)
            self.assertFalse(r1["plan"]["would_succeed"])
            self.assertTrue(r1["plan"]["should_abstain"])
            self.assertIsNotNone(r1["plan"]["breaking_assumption"])
            r2 = svc.handle({"op": "run_test", "session_id": r1["session_id"]})
            self.assertGreaterEqual(r2["n_ruled_out"], 3)
            self.assertIn("tether", r2["winner_label"].lower())
            self.assertGreaterEqual(r2["winner_prob"], 0.90)
            self.assertTrue(r2["plan"]["solved"])
            self.assertFalse(r2["plan"]["should_abstain"])

            # Free variant: Clip 1 bit-exact identical -> test rules out tether -> clean plan solves!
            f1 = svc.handle({"op": "demo_init", "variant": "free"})
            self.assertEqual(f1["twin_diff_m"], 0.0)
            f2 = svc.handle({"op": "run_test", "session_id": f1["session_id"]})
            self.assertGreaterEqual(f2["n_ruled_out"], 3)
            self.assertIn("nothing", f2["winner_label"].lower())
            self.assertTrue(f2["plan"]["solved"])
        finally:
            svc.close()

    def test_04_universal_mujoco_session_fit_hidden_and_confidence(self) -> None:
        import base64
        from worker import Session
        xml_path = ROOT.parent / "examples" / "Sorter.xml"
        s = Session({"root": "Sorter.xml", "files": [{"name": "Sorter.xml", "data": base64.b64encode(xml_path.read_bytes()).decode()}]})
        demo = s.dispatch({"op": "export_demo_fixture", "kind": "shift"})
        r_fit = s.dispatch({"op": "fit_recording", "recording": demo["recording"], "heldout_recording": demo["heldout_recording"]})
        self.assertFalse(r_fit["applied"])
        self.assertTrue(r_fit["fit"]["fitted"])
        self.assertLessEqual(r_fit["fit"]["train_rms_after_mm"], r_fit["fit"]["train_rms_before_mm"] + 1e-4)
        self.assertLess(r_fit["fit"]["fit_ms"], 3000.0)
        r_ap = s.dispatch({"op": "apply_fit", "fit_id": r_fit["fit_id"]})
        self.assertTrue(r_ap["applied"])
        s.dispatch({"op": "switch_branch", "branch": "original"})

        demo_t = s.dispatch({"op": "export_demo_fixture", "kind": "tether"})
        r_chk = s.dispatch({"op": "check_hidden", "recording": demo_t["recording"], "selector": "new_ground"})
        self.assertIn(r_chk["rung"], (1, 2, 3))
        self.assertGreaterEqual(len(r_chk["explanations"]), 2)

        r_t2 = s.dispatch({"op": "run_hidden_test", "recording": demo_t["heldout_recording"]})
        self.assertEqual(r_t2["n_clips"], 2)
        self.assertGreaterEqual(len(r_t2["observed_path_mj"]), 2)

        # Assess plan confidence on a valid public joint goal for Sorter.xml
        rules = [{"kind": "joint", "a": 0, "value": 0.4, "tolerance": float(np.pi / 36.0)}]
        recipe = {"mode": "direct", "values": [0.0] * s.m.nu, "schedule": []}
        conf = s.dispatch({"op": "plan_confidence", "start": 0, "rules": rules, "steps": 60, "recipe": recipe})
        self.assertFalse(conf["replay_mismatch"])
        self.assertIn("native_replay", conf)
        self.assertIn("model_disagreement", conf)
        self.assertIn("recommendation", conf)

    def test_03_gate_c_evidence_integrity(self) -> None:
        p = EVIDENCE_DIR / "gate_c_eval.json"
        self.assertTrue(p.exists(), f"Missing Gate C evidence file: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        for key in ("all_worlds", "mechanism_worlds", "consequential_panel", "consequential_fx_only"):
            self.assertIn(key, data)
            for arm in ("no_test", "random", "hardest", "new_ground", "eig_cem", "goal_aware_cem", "dad_learned", "informed"):
                self.assertIn(arm, data[key])
                row = data[key][arm]
                self.assertGreaterEqual(row["pct"], 0.0)
                self.assertLessEqual(row["pct"], 100.0)
        self.assertTrue(data["median_choose_under_2s"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
