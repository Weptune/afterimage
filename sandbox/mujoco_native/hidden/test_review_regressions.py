"""Maintained numerical regression suite for every defect reproduced in the independent audit.

Covers:
  1. Exact branch-state evaluation (keyframe, nonzero branch tick, edited controls, PD + schedule,
     and replay-mismatch suppression guard).
  2. Non-destructive recording fit on copy, held-out clip check, explicit Apply to new branch,
     original branch/timeline preservation, and portable calibration reopen parity.
  3. Strict recording schema validation on BOTH Clip 1 and Clip 2 (rejects missing, malformed,
     partial bodies, wrong XYZ, non-increasing ticks, NaN/Inf, wrong sample count, wrong start key).
  4. Honest inconclusive handling when Clip 2 cannot distinguish dormant hypotheses (never promotes
     Nothing hidden to 100%), stable hypothesis IDs, exact action matching, informative positive &
     clean controls, 3rd-clip rejection, and reset state invalidation.
  5. Shared Gate B clean-calibrated surprise threshold (8.699) and optional-dependency capability check.
"""
from __future__ import annotations

import base64
from copy import copy
from pathlib import Path
import sys
import unittest

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scenario import Search
from worker import Session, controller
from hidden.cautious_planner import (
    assess_plan_under_belief,
    get_hidden_capabilities,
    simulate_fx_track,
)
from hidden.editor_worker import TETHER_DEMO_XML
from hidden.effects import EffectSet, EffectTerm
from hidden.recording import build_recording, validate_recording
from hidden.rung3 import GATE_B_CALIBRATED_THRESHOLD
from hidden.sbi_features import N_TICKS, get_machine_parts

SANDBOX = ROOT.parent


def _load_session(xml_bytes: bytes, calibration: dict | None = None) -> Session:
    pkg = {
        "root": "model.xml",
        "files": [{"name": "model.xml", "data": base64.b64encode(xml_bytes).decode()}],
    }
    if calibration is not None:
        pkg["calibration"] = calibration
    return Session(pkg)


class TestReviewRegressions(unittest.TestCase):
    def test_01_slider_keyframe_nonzero_branch_pd_and_mismatch_guard(self) -> None:
        slider_xml = (
            b"<mujoco><worldbody><body>"
            b"<joint type='slide' name='s' axis='1 0 0'/>"
            b"<geom type='sphere' size='.2'/>"
            b"</body></worldbody>"
            b"<actuator><motor joint='s' ctrlrange='-1 1'/></actuator>"
            b"<keyframe><key name='shift' qpos='1'/></keyframe></mujoco>"
        )
        s = _load_session(slider_xml)
        s.reset(0)  # keyframe starts at qpos = 1.0 m!
        self.assertAlmostEqual(s.frames[0]["qpos"][0], 1.0, places=6)

        task = {"steps": 10, "rules": [{"kind": "joint", "a": 0, "value": 0.0, "tolerance": 0.01}]}
        recipe_zero = {"mode": "direct", "values": [0.0], "schedule": []}
        q_nat = dict(task, start=0, mode="direct", kp=42, kd=9, budget=1, stages=1)
        nat = Search(s, q_nat, controller).assess(recipe_zero)
        self.assertFalse(nat["ok"])

        rep = s.plan_confidence(dict(task, start=0, recipe=recipe_zero, evaluated_source="edited_controls"))
        self.assertFalse(rep["replay_mismatch"])
        self.assertFalse(rep["native_replay"]["ok"])
        self.assertAlmostEqual(rep["native_replay"]["loss"], nat["loss"], places=5)
        self.assertEqual(rep["est_success_prob"], 0.0)
        self.assertTrue(rep["should_abstain"])
        self.assertEqual(rep["evidence_quality"], "nominal_only")
        self.assertIn("Fails native replay", rep["recommendation"])

        # Nonzero branch tick (start=5) with PD controller and scheduled command!
        s.run(0, 5, {"mode": "direct", "values": [-1.0], "schedule": []}, 1)
        self.assertIn(5, s.samples)
        recipe_pd = {
            "mode": "pd",
            "values": [0.0],
            "kp": 42.0,
            "kd": 9.0,
            "schedule": [{"tick": 5, "values": [0.2]}],
        }
        q_pd = dict(task, start=5, mode="pd", kp=42, kd=9, budget=1, stages=2)
        nat_pd = Search(s, q_pd, controller).assess(recipe_pd)
        rep_pd = s.plan_confidence(dict(task, start=5, recipe=recipe_pd, evaluated_source="edited_controls"))
        self.assertFalse(rep_pd["replay_mismatch"])
        self.assertEqual(rep_pd["native_replay"]["ok"], nat_pd["ok"])
        self.assertAlmostEqual(rep_pd["native_replay"]["loss"], nat_pd["loss"], places=5)
        self.assertEqual(rep_pd["start_tick"], 5)

        # Deliberate mismatch guard must suppress confidence and set replay_mismatch=True
        fake_nat = {"ok": True, "loss": 0.0}
        rep_bad = assess_plan_under_belief(
            s.m, [{"id": "h_clean", "weight": 1.0, "fx": EffectSet()}], task, recipe_zero,
            snapshot=s.samples[0], start_tick=0, native_verdict=fake_nat,
        )
        self.assertTrue(rep_bad["replay_mismatch"])
        self.assertTrue(rep_bad["confidence_suppressed"])
        self.assertIsNone(rep_bad["est_success_prob"])
        self.assertTrue(rep_bad["should_abstain"])

    def test_02_sorter_nondestructive_fit_branch_preservation_and_portable_reopen(self) -> None:
        xml = (SANDBOX / "examples" / "Sorter.xml").read_bytes()
        s = _load_session(xml)
        s.run(0, 30, {"mode": "direct", "values": [0.1] * s.m.nu, "schedule": []}, 1)
        self.assertEqual(len(s.controls), 30)
        self.assertEqual(len(s.frames), 31)
        orig_g = s.m.opt.gravity.tolist()

        # Ordinary fit without a recording MUST fail visibly (never silently fabricate!)
        with self.assertRaises(ValueError):
            s.fit_recording({})

        # Export an explicit synthetic shift fixture (must NOT touch session timeline or physics!)
        demo = s.export_demo_fixture({"kind": "shift", "seed": 42})
        self.assertEqual(len(s.controls), 30)
        self.assertEqual(len(s.frames), 31)
        self.assertEqual(s.m.opt.gravity.tolist(), orig_g)

        # Preview fit with held-out clip: MUST NOT mutate live model or timeline!
        fit_res = s.fit_recording({"recording": demo["recording"], "heldout_recording": demo["heldout_recording"]})
        self.assertFalse(fit_res["applied"])
        self.assertTrue(fit_res["fit"]["fitted"])
        self.assertTrue(fit_res["fit"]["heldout_evaluated"])
        self.assertEqual(len(s.controls), 30)
        self.assertEqual(len(s.frames), 31)
        self.assertEqual(s.m.opt.gravity.tolist(), orig_g)

        # Explicit Apply creates a new calibrated branch while preserving "original"
        ap = s.apply_fit({"fit_id": fit_res["fit_id"]})
        self.assertTrue(ap["applied"])
        self.assertNotEqual(ap["branch"], "original")
        cal_g = s.m.opt.gravity.tolist()

        # Run 12 steps on calibrated branch, export portable trace + calibration, reopen cleanly
        s.run(0, 12, {"mode": "direct", "values": [0.2] * s.m.nu, "schedule": []}, 1)
        cal_last_qpos = s.frames[12]["qpos"]
        tr = s.dispatch({"op": "trace"})
        self.assertIn("calibration", tr)

        # Switch back to "original" -> exact 30 controls, 31 frames, original gravity restored!
        sw = s.switch_branch({"branch": "original"})
        self.assertEqual(sw["controls_count"], 30)
        self.assertEqual(len(s.frames), 31)
        self.assertEqual(s.m.opt.gravity.tolist(), orig_g)

        # Reopen a fresh session from saved calibration -> bit-exact physics & replay parity!
        s_reopen = _load_session(xml, calibration=tr["calibration"])
        self.assertAlmostEqual(s_reopen.m.opt.gravity[2], cal_g[2], places=9)
        s_reopen.run(0, 12, {"mode": "direct", "values": [0.2] * s_reopen.m.nu, "schedule": []}, 1)
        np.testing.assert_allclose(s_reopen.frames[12]["qpos"], cal_last_qpos, atol=1e-9)

    def test_03_recording_schema_strict_validation(self) -> None:
        xml = (SANDBOX / "examples" / "Sorter.xml").read_bytes()
        s = _load_session(xml)
        demo = s.export_demo_fixture({"kind": "clean", "seed": 7})
        good = demo["recording"]
        # Valid passes
        (tk, u, y), meta = validate_recording(good, s.m, expected_key=-1, require_samples=N_TICKS)
        self.assertEqual(len(tk), N_TICKS)
        self.assertEqual(meta["source"], "synthetic_demo_clean")

        # Reject wrong format
        bad = dict(good, format="other")
        with self.assertRaises(ValueError):
            validate_recording(bad, s.m)

        # Reject partial body observation
        bad_bodies = dict(good, bodies=good["bodies"][:-1])
        with self.assertRaises(ValueError):
            validate_recording(bad_bodies, s.m)

        # Reject wrong XYZ shape
        bad_xyz = copy(good)
        bad_xyz["xipos"] = [[pt[:2] for pt in frame] for frame in good["xipos"]]
        with self.assertRaises(ValueError):
            validate_recording(bad_xyz, s.m)

        # Reject non-increasing ticks
        bad_ticks = dict(good, ticks=[good["ticks"][0]] * len(good["ticks"]))
        with self.assertRaises(ValueError):
            validate_recording(bad_ticks, s.m)

        # Reject non-finite values
        bad_nan = copy(good)
        bad_nan["u"] = [[float("nan")] * s.m.nu] + good["u"][1:]
        with self.assertRaises(ValueError):
            validate_recording(bad_nan, s.m)

        # Reject wrong sample count without silent truncation
        bad_len = dict(good, ticks=good["ticks"][:-1], u=good["u"][:-1], xipos=good["xipos"][:-1])
        with self.assertRaises(ValueError):
            validate_recording(bad_len, s.m, require_samples=N_TICKS)

        # Reject mismatched initial keyframe / start state
        s.reset(0)  # "Ready" keyframe on Sorter.xml differs from default pose (-1)!
        with self.assertRaises(ValueError):
            s.check_hidden({"recording": good})

    def test_04_uninformative_sorter_inconclusive_plus_positive_and_clean_controls(self) -> None:
        # Part A: Sorter uninformative Clip 2 MUST return inconclusive and preserve dormant hypotheses + IDs!
        xml = (SANDBOX / "examples" / "Sorter.xml").read_bytes()
        s = _load_session(xml)
        teth = s.export_demo_fixture({"kind": "tether", "seed": 20261222})
        r1 = s.check_hidden({"recording": teth["recording"]})
        pre_ids = [e["id"] for e in r1["explanations"]]
        self.assertGreaterEqual(len(pre_ids), 2)
        self.assertEqual(r1["surprise"]["threshold"], round(GATE_B_CALIBRATED_THRESHOLD, 3))

        # Construct an uninformative Clip 2 (zero control -> zero separation between dormant hypotheses!)
        _, bodies = get_machine_parts(s.m)
        tk2 = np.asarray(r1["test_action"]["ticks"], dtype=np.int64)
        u2_quiet = np.zeros((len(tk2), s.m.nu), dtype=np.float64)
        y2_quiet, ok_q = simulate_fx_track(s.m, EffectSet(), tk2, u2_quiet, bodies)
        self.assertTrue(ok_q)
        rec2_quiet = build_recording(s.m, tk2, u2_quiet, y2_quiet, source="external_quiet_clip2", model_name="model.xml", key=-1)
        r2 = s.run_hidden_test({"recording": rec2_quiet})
        post_ids = [e["id"] for e in r2["explanations"]]
        self.assertEqual(pre_ids, post_ids)
        self.assertTrue(r2["inconclusive"])
        self.assertEqual(r2["verdict"], "inconclusive")
        self.assertLess(r2["explanations"][0]["prob"], 0.80, "Uninformative test must NOT promote Nothing hidden to 100%")
        self.assertEqual(r2["executed_test_action"]["u"], u2_quiet.tolist())
        self.assertEqual(r2["n_clips"], 2)

        # Reject 3rd clip cleanly
        with self.assertRaises(ValueError):
            s.run_hidden_test({"recording": rec2_quiet})

        # Reset invalidates stale hidden state!
        s.reset(-1)
        self.assertIsNone(s._hidden)

        # Part B: Informative positive control & clean control on 1-DOF ball-on-track tether model!
        s_ball = _load_session(TETHER_DEMO_XML.encode("utf-8"))
        _, b_ball = get_machine_parts(s_ball.m)
        ticks1 = np.rint(np.linspace(4, 60, N_TICKS)).astype(np.int64)
        u1 = np.full((N_TICKS, 1), 0.80, dtype=np.float64)
        u1[N_TICKS // 2 :] = 0.0
        fx_tether = EffectSet(terms=(
            EffectTerm("joint", "pos", "pull", idx=0, side=1.0, threshold=0.45, strength=6.0, width=0.20).resolved(s_ball.m),
        ))
        y1_t, _ = simulate_fx_track(s_ball.m, fx_tether, ticks1, u1, b_ball)
        rec1 = build_recording(s_ball.m, ticks1, u1, y1_t, source="external_ball_clip1", model_name="ball.xml", key=-1)

        # Informative Clip 2 pushing strongly past x = 0.45 m
        c1_ball = s_ball.check_hidden({"recording": rec1})
        tk_push = np.asarray(c1_ball["test_action"]["ticks"], dtype=np.int64)
        u_push = np.full((len(tk_push), 1), 4.5, dtype=np.float64)
        y2_tether, _ = simulate_fx_track(s_ball.m, fx_tether, tk_push, u_push, b_ball)
        rec2_tether = build_recording(s_ball.m, tk_push, u_push, y2_tether, source="external_ball_tether_clip2", model_name="ball.xml", key=-1)
        res_pos = s_ball.run_hidden_test({"recording": rec2_tether})
        self.assertFalse(res_pos["inconclusive"])
        self.assertGreater(res_pos["tracked_body"]["all_bodies_max_sep_m"], 0.05)
        clean_row = next(e for e in res_pos["explanations"] if e["id"] == "h_clean")
        self.assertTrue(clean_row["ruled_out"])

        # Informative clean control (same strong push, NO hidden tether!)
        s_clean = _load_session(TETHER_DEMO_XML.encode("utf-8"))
        s_clean.check_hidden({"recording": rec1})
        y2_clean, _ = simulate_fx_track(s_clean.m, EffectSet(), tk_push, u_push, b_ball)
        rec2_clean = build_recording(s_clean.m, tk_push, u_push, y2_clean, source="external_ball_clean_clip2", model_name="ball.xml", key=-1)
        res_clean = s_clean.run_hidden_test({"recording": rec2_clean})
        self.assertFalse(res_clean["inconclusive"])
        self.assertIn(res_clean["verdict"], ("clean_supported", "partially_resolved"))
        clean_row2 = next(e for e in res_clean["explanations"] if e["id"] == "h_clean")
        self.assertFalse(clean_row2["ruled_out"])
        self.assertGreater(res_clean["n_ruled_out"], 0)

    def test_05_capabilities_check(self) -> None:
        caps = get_hidden_capabilities()
        self.assertIn("torch", caps)
        self.assertIn("passive_dll_cached", caps)
        self.assertTrue(caps["pure_python_fallback"])

    def test_06_no_torch_subprocess_degradation(self) -> None:
        import subprocess
        code = (
            "import sys, base64; from pathlib import Path; sys.modules['torch'] = None; "
            "from worker import Session; "
            "xml = Path('../examples/Sorter.xml').read_bytes(); "
            "s = Session(dict(root='Sorter.xml', files=[dict(name='Sorter.xml', data=base64.b64encode(xml).decode())])); "
            "s.run(0, 20, dict(mode='direct', values=[0.1]*s.m.nu, schedule=[]), 1); "
            "exp = s.export_recording(dict(samples=18)); "
            "f = s.fit_recording(dict(recording=exp['recording'])); "
            "c = s.check_hidden(dict(recording=exp['recording'])); "
            "p = s.plan_confidence(dict(start=0, steps=20, rules=[dict(kind='joint', a=0, value=0.0, tolerance=0.08726646259971647)], recipe=dict(mode='direct', values=[0.0]*s.m.nu, schedule=[]))); "
            "assert f['fit']['fitted'] and len(c['explanations']) >= 2 and not p['replay_mismatch']"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"No-torch run failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")

    def test_07_lossless_v2_recording_roundtrip_and_export_limit(self) -> None:
        slider_xml = (
            b"<mujoco><option timestep='.01'/><worldbody><body name='cart'>"
            b"<joint type='slide' name='x' axis='1 0 0'/>"
            b"<geom type='sphere' size='0.1' mass='1'/>"
            b"</body></worldbody>"
            b"<actuator><motor name='drive' joint='x' ctrlrange='-10 10'/></actuator>"
            b"<keyframe><key name='offset' qpos='1'/></keyframe></mujoco>"
        )
        # 1. Constant, sub-interval scheduled (+10 for 5, -10 for 5, 0 rest), and PD controller round-trips
        cases = [
            ("constant", -1, dict(mode="direct", values=[1.0], schedule=[], kp=40, kd=6), True, None),
            (
                "scheduled",
                -1,
                dict(mode="direct", values=[10.0], schedule=[dict(tick=5, values=[-10.0]), dict(tick=10, values=[0.0])], kp=40, kd=6),
                False,
                "subinterval_varying_controls",
            ),
            ("pd", -1, dict(mode="pd", values=[0.5], schedule=[], kp=40.0, kd=6.0), False, "subinterval_varying_controls"),
            (
                "keyframe_scheduled",
                0,
                dict(mode="direct", values=[10.0], schedule=[dict(tick=5, values=[-10.0]), dict(tick=10, values=[0.0])], kp=40, kd=6),
                False,
                "non_default_initial_state",
            ),
        ]
        for name, key, recipe, exp_const, exp_sbi_reason in cases:
            s = _load_session(slider_xml)
            if key != -1:
                s.reset(key)
            s.run(0, 180, recipe, 1)
            rec = s.export_recording({"samples": 18})["recording"]
            self.assertEqual(rec["version"], 2, msg=name)
            self.assertEqual(rec["control_encoding"], "dense", msg=name)
            self.assertEqual(len(rec["ctrl"]), 180, msg=name)
            self.assertEqual(rec["controller_recipe"]["mode"], recipe["mode"], msg=name)
            (ticks, ctrl, obs), meta = validate_recording(
                rec, s.m, expected_key=key, expected_initial_state=s._current_initial_state()
            )
            self.assertEqual(meta["is_interval_constant"], exp_const, msg=name)
            path, ok = simulate_fx_track(
                s.m, EffectSet(), ticks, ctrl, get_machine_parts(s.m)[1], initial_state=meta["initial_state"]
            )
            self.assertTrue(ok, msg=name)
            err_mm = float(np.max(np.abs(obs - path)) * 1000.0)
            self.assertLess(err_mm, 1e-9, msg=f"{name} replay drift {err_mm} mm")
            if name == "scheduled":
                self.assertAlmostEqual(float(obs[-1, 0, 0]), 0.025, places=6)
                self.assertAlmostEqual(float(path[-1, 0, 0]), 0.025, places=6)
            if exp_sbi_reason is not None:
                chk = s.check_hidden({"recording": rec})
                self.assertFalse(chk["sbi_used"], msg=name)
                if chk["sbi_disabled_reason"] != "sbi_unavailable":
                    self.assertEqual(chk["sbi_disabled_reason"], exp_sbi_reason, msg=name)

        # 2. Contact-rich Sorter.xml with scheduled + PD controller: 0.0 mm replay drift + exact goal-outcome parity
        sorter_xml = (SANDBOX / "examples" / "Sorter.xml").read_bytes()
        s_sort = _load_session(sorter_xml)
        s_sort.reset(0)  # Ready keyframe
        sort_recipe = dict(
            mode="pd",
            values=[0.72, 0.0, 0.0, 0.012],
            kp=42.0,
            kd=9.0,
            schedule=[dict(tick=7, values=[0.4, 0.25, -0.1, 0.0]), dict(tick=23, values=[0.1, -0.2, 0.15, 0.01])],
        )
        s_sort.run(0, 180, sort_recipe, 1)
        rec_sort = s_sort.export_recording({"samples": 18})["recording"]
        (tk_s, c_s, obs_s), meta_s = validate_recording(
            rec_sort, s_sort.m, expected_key=0, expected_initial_state=s_sort._current_initial_state()
        )
        path_s, ok_s = simulate_fx_track(
            s_sort.m, EffectSet(), tk_s, c_s, get_machine_parts(s_sort.m)[1], initial_state=meta_s["initial_state"]
        )
        self.assertTrue(ok_s)
        self.assertLess(float(np.max(np.abs(obs_s - path_s)) * 1000.0), 1e-9)
        # Goal-outcome parity between live session and replayed dense controls
        import math
        rule = [{"kind": "joint", "a": 0, "value": float(s_sort.frames[180]["qpos"][0]), "tolerance": math.radians(5.0)}]
        live_chk = s_sort.dispatch({"op": "check", "start": 0, "rules": rule})
        self.assertTrue(live_chk["ok"] and live_chk["goal"]["ok"])
        s_sort_re = _load_session(sorter_xml)
        s_sort_re.reset(0)
        ctrl_sched = [{"tick": i, "values": row} for i, row in enumerate(rec_sort["ctrl"])]
        s_sort_re.run(0, len(rec_sort["ctrl"]), dict(mode="direct", values=rec_sort["ctrl"][0], schedule=ctrl_sched[1:]), 1)
        re_chk = s_sort_re.dispatch({"op": "check", "start": 0, "rules": rule})
        self.assertEqual(re_chk["goal"]["ok"], live_chk["goal"]["ok"])
        self.assertAlmostEqual(re_chk["goal"]["loss"], live_chk["goal"]["loss"], places=9)

        # 3. Export duration limit enforced cleanly (6001 steps rejected at export, not only on reload)
        s_long = _load_session(slider_xml)
        s_long.run(0, 6001, dict(mode="direct", values=[0.0], schedule=[]), 100)
        with self.assertRaises(ValueError):
            s_long.export_recording({"samples": 18})

        # 4. Malformed v2 dense ctrl length rejected strictly
        bad_v2 = dict(rec_sort, ctrl=rec_sort["ctrl"][:-1])
        with self.assertRaises(ValueError):
            validate_recording(bad_v2, s_sort.m, expected_key=0, expected_initial_state=s_sort._current_initial_state())

    def test_08_nondefault_keyframe_hidden_inference_clean_and_positive_controls(self) -> None:
        slider_xml = (
            b"<mujoco><option timestep='.01'/><worldbody><body name='cart'>"
            b"<joint type='slide' name='x' axis='1 0 0'/>"
            b"<geom type='sphere' size='0.1' mass='1'/>"
            b"</body></worldbody>"
            b"<actuator><motor name='drive' joint='x' ctrlrange='-10 10'/></actuator>"
            b"<keyframe><key name='offset' qpos='1'/></keyframe></mujoco>"
        )
        # Part A: Stationary slider at keyframe qpos=1.0 with u=0 -> nothing_rms == 0.0, Nothing hidden retained!
        s = _load_session(slider_xml)
        s.reset(0)
        s.run(0, 180, dict(mode="direct", values=[0.0], schedule=[]), 1)
        rec = s.export_recording({"samples": 18})["recording"]
        q = s.check_hidden({"recording": rec})
        self.assertFalse(q["sbi_used"])
        self.assertIn(q["sbi_disabled_reason"], ("non_default_initial_state", "sbi_unavailable"))
        self.assertLess(q["surprise"]["nothing_rms_mm"], 1e-6)
        self.assertFalse(q["surprise"]["triggered"])
        self.assertEqual(q["evidence_quality"], "inconclusive")
        self.assertEqual(q["explanations"][0]["id"], "h_clean")
        self.assertGreaterEqual(q["explanations"][0]["prob"], 0.30)
        self.assertLess(q["explanations"][0]["prob"], 0.80)

        # Part B: Positive control on the SAME non-default keyframe (qpos=1.0) with dormant tether past x > 1.35 m
        _, bodies = get_machine_parts(s.m)
        init_st = s._current_initial_state()
        fx_tether = EffectSet(terms=(
            EffectTerm("joint", "pos", "pull", idx=0, side=1.0, threshold=1.35, strength=18.0, width=0.20).resolved(s.m),
        ))
        tk2 = np.asarray(q["test_action"]["ticks"], dtype=np.int64)
        u2_push = np.full((len(tk2), 1), 6.0, dtype=np.float64)
        y2_teth, ok2 = simulate_fx_track(s.m, fx_tether, tk2, u2_push, bodies, initial_state=init_st)
        self.assertTrue(ok2)
        rec2 = build_recording(s.m, tk2, u2_push, y2_teth, source="external_keyframe_tether", model_name="model.xml", key=0, initial_state=init_st)
        r2 = s.run_hidden_test({"recording": rec2, "evidence_id": q["evidence_id"]})
        self.assertFalse(r2["inconclusive"])
        clean_row = next(e for e in r2["explanations"] if e["id"] == "h_clean")
        self.assertTrue(clean_row["ruled_out"])

    def test_09_chained_calibration_unique_revisions_and_branch_bound_previews(self) -> None:
        xml = (SANDBOX / "examples" / "Sorter.xml").read_bytes()
        s = _load_session(xml)

        def _fit_id(seed: int) -> str:
            rec = s.export_demo_fixture({"kind": "shift", "seed": seed})["recording"]
            return s.fit_recording({"recording": rec})["fit_id"]

        def _phys(sess: Session) -> np.ndarray:
            return np.concatenate([sess.m.body_mass, sess.m.opt.gravity, sess.m.geom_friction[:, 0]])

        a = s.apply_fit({"fit_id": _fit_id(42)})
        re_a = _load_session(xml, calibration=s.dispatch({"op": "trace"})["calibration"])
        self.assertEqual(float(np.max(np.abs(_phys(s) - _phys(re_a)))), 0.0)

        # Compute preview on branch A, then switch to original and create sibling branch B
        preview_a = _fit_id(43)
        s.switch_branch({"branch": "original"})
        fit_b = _fit_id(44)
        b = s.apply_fit({"fit_id": fit_b})
        # Sibling branches MUST have distinct monotonic model revisions
        self.assertNotEqual(a["model_version"], b["model_version"])
        self.assertEqual([a["model_version"], b["model_version"]], [2, 3])
        # Double-applying the same preview MUST fail
        with self.assertRaises(ValueError):
            s.apply_fit({"fit_id": fit_b})
        # Applying a preview computed on branch A while on branch B MUST fail
        with self.assertRaises(ValueError):
            s.apply_fit({"fit_id": preview_a})

        # Chain a second calibration C on top of B -> save & reopen MUST be bit-exact (0.0 mass & qpos error!)
        c = s.apply_fit({"fit_id": _fit_id(45)})
        self.assertEqual(c["model_version"], 4)
        tr_c = s.dispatch({"op": "trace"})
        self.assertEqual(len(tr_c["calibration"]["chain"]), 2)
        re_c = _load_session(xml, calibration=tr_c["calibration"])
        self.assertEqual(float(np.max(np.abs(s.m.body_mass - re_c.m.body_mass))), 0.0)
        self.assertEqual(float(np.max(np.abs(s.m.opt.gravity - re_c.m.opt.gravity))), 0.0)
        self.assertEqual(float(np.max(np.abs(s.m.geom_friction[:, 0] - re_c.m.geom_friction[:, 0]))), 0.0)
        s.run(0, 120, dict(mode="direct", values=[0.2] * s.m.nu, schedule=[]), 1)
        re_c.run(0, 120, dict(mode="direct", values=[0.2] * re_c.m.nu, schedule=[]), 1)
        self.assertEqual(float(np.max(np.abs(np.asarray(s.frames[120]["qpos"]) - np.asarray(re_c.frames[120]["qpos"])))), 0.0)

        # Backwards compatibility: legacy v1 single-fit calibration dict (no 'chain') still opens and chains cleanly
        legacy_cal = {
            k: v for k, v in tr_c["calibration"].items()
            if k in ("body_ids", "mass_scales_exact", "gravity_scale_exact", "friction_scale_exact", "source", "recording_digest")
        }
        s_leg = _load_session(xml, calibration=legacy_cal)
        self.assertEqual(float(np.max(np.abs(s.m.body_mass - s_leg.m.body_mass))), 0.0)
        leg_rec = s_leg.export_demo_fixture({"kind": "shift", "seed": 46})["recording"]
        leg_fit = s_leg.fit_recording({"recording": leg_rec})
        s_leg.apply_fit({"fit_id": leg_fit["fit_id"]})
        s_leg_re = _load_session(xml, calibration=s_leg.dispatch({"op": "trace"})["calibration"])
        self.assertEqual(float(np.max(np.abs(s_leg.m.body_mass - s_leg_re.m.body_mass))), 0.0)

    def test_10_evidence_sync_retrack_clear_and_strict_plan_confidence(self) -> None:
        xml = (SANDBOX / "examples" / "Sorter.xml").read_bytes()
        s = _load_session(xml)
        s.run(0, 60, dict(mode="direct", values=[0.0] * s.m.nu, schedule=[]), 1)
        rec1 = s.export_recording({"samples": 18})["recording"]
        r1 = s.check_hidden({"recording": rec1})
        ev1 = r1["evidence_id"]
        self.assertTrue(ev1.startswith("ev_"))
        self.assertEqual(r1["n_clips"], 1)

        import math
        task = dict(
            rules=[dict(kind="joint", a=0, value=0.0, tolerance=math.radians(5.0))],
            steps=10,
            recipe=dict(mode="direct", values=[0.0] * s.m.nu, schedule=[]),
        )
        # 1. Omitted evidence_id MUST run nominal_only (n_total=1), NEVER silently reusing self._hidden!
        rep_nom = s.plan_confidence(task)
        self.assertEqual(rep_nom["evidence_quality"], "nominal_only")
        self.assertEqual(rep_nom["model_disagreement"]["n_total"], 1)
        self.assertIsNone(rep_nom["evidence_id"])

        # 2. Matching evidence_id evaluates surviving hidden hypotheses
        rep_ev1 = s.plan_confidence(dict(task, evidence_id=ev1))
        self.assertEqual(rep_ev1["evidence_id"], ev1)
        self.assertGreaterEqual(rep_ev1["model_disagreement"]["n_total"], 2)

        # 3. Mismatched evidence_id MUST raise ValueError
        with self.assertRaises(ValueError):
            s.plan_confidence(dict(task, evidence_id="ev_bogus"))

        # 4. Clip 2 + retrack_hidden MUST preserve 2 clips, digests, weights, verdict, and 2-clip limit!
        r2 = s.run_hidden_test({"recording": rec1, "evidence_id": ev1})
        ev2 = r2["evidence_id"]
        self.assertEqual(len(s._hidden["clips"]), 2)
        self.assertEqual(r2["n_clips"], 2)
        self.assertTrue(r2["max_clips_reached"])

        bodies = [b["id"] for b in r1["available_bodies"]]
        other_body = next(b for b in bodies if b != r2["tracked_body"]["id"])
        rt = s.retrack_hidden({"track_body": other_body, "evidence_id": ev2})
        self.assertEqual(len(s._hidden["clips"]), 2)
        self.assertEqual(rt["n_clips"], 2)
        self.assertTrue(rt["max_clips_reached"])
        self.assertEqual(rt["evidence_id"], ev2)
        self.assertEqual(rt["clip_digests"], r2["clip_digests"])
        self.assertEqual(rt["verdict"], r2["verdict"])
        self.assertEqual(rt["tracked_body"]["id"], other_body)
        self.assertEqual([(e["id"], e["prob"], e["ruled_out"]) for e in rt["explanations"]],
                         [(e["id"], e["prob"], e["ruled_out"]) for e in r2["explanations"]])
        # 3rd clip MUST still be rejected after retrack!
        with self.assertRaises(ValueError):
            s.run_hidden_test({"recording": rec1, "evidence_id": ev2})

        # 5. clear_hidden invalidates old evidence_id cleanly
        s.clear_hidden()
        self.assertIsNone(s._hidden)
        with self.assertRaises(ValueError):
            s.plan_confidence(dict(task, evidence_id=ev2))

    def test_11_missing_dll_and_missing_compiler_fallback_without_masking_errors(self) -> None:
        from unittest.mock import patch
        import hidden.fast_sim as fast_sim

        slider_xml = (
            b"<mujoco><option timestep='.01'/><worldbody><body name='cart'>"
            b"<joint type='slide' name='x' axis='1 0 0'/>"
            b"<geom type='sphere' size='0.1' mass='1'/>"
            b"</body></worldbody>"
            b"<actuator><motor name='drive' joint='x' ctrlrange='-10 10'/></actuator>"
            b"<keyframe><key name='offset' qpos='1'/></keyframe></mujoco>"
        )
        s = _load_session(slider_xml)
        s.run(0, 180, dict(mode="direct", values=[0.0], schedule=[]), 1)
        rec = s.export_recording({"samples": 18})["recording"]
        s._sbi = False

        # Part A: Simulate BOTH missing cached DLL AND missing MSVC compiler (`_find_vcvars64` raises FileNotFoundError)
        with patch.object(fast_sim, "_DLL_CACHE", None), \
             patch.object(fast_sim, "BUILD_DIR", Path(ROOT / "_nonexistent_build_dir_test")), \
             patch.object(fast_sim, "_find_vcvars64", side_effect=FileNotFoundError("no MSVC compiler")):
            c1 = s.check_hidden({"recording": rec})
            self.assertGreaterEqual(len(c1["explanations"]), 2)
            c2 = s.run_hidden_test({"recording": rec, "evidence_id": c1["evidence_id"]})
            self.assertEqual(c2["n_clips"], 2)
            task = dict(
                rules=[dict(kind="joint", a=0, value=0.0, tolerance=0.01)],
                steps=10,
                recipe=dict(mode="direct", values=[0.0], schedule=[]),
                evidence_id=c2["evidence_id"],
            )
            rep = s.plan_confidence(task)
            self.assertFalse(rep["replay_mismatch"])
            self.assertGreaterEqual(rep["model_disagreement"]["n_total"], 2)

        # Part B: Pure-Python fallback matches C rollout to numerical precision (< 1e-10 m)
        fx_teth = EffectSet(terms=(
            EffectTerm("joint", "pos", "pull", idx=0, side=1.0, threshold=0.2, strength=12.0, width=0.15).resolved(s.m),
        ))
        tk = np.arange(10, 181, 10, dtype=np.int64)
        ctrl = np.full((1, 180, 1), 4.0, dtype=np.float64)
        b_ids = np.asarray(get_machine_parts(s.m)[1], dtype=np.int32)
        tr_c, ok_c = fast_sim.rollout_tracks_c(s.m, fx_teth, tk, ctrl, b_ids)
        with patch.object(fast_sim, "load_passive_dll", side_effect=FileNotFoundError("no DLL")):
            tr_py, ok_py = fast_sim.rollout_tracks_c(s.m, fx_teth, tk, ctrl, b_ids)
        self.assertTrue(bool(ok_c[0]) and bool(ok_py[0]))
        self.assertLess(float(np.max(np.abs(tr_c - tr_py))), 1e-10)

        # Part C: Non-compiler errors (e.g., bad sealed effect in C path) MUST NOT be masked as missing compiler!
        fx_sealed = EffectSet(sealed=lambda m, d: None)
        with self.assertRaises(ValueError):
            fast_sim.rollout_tracks_c(s.m, fx_sealed, tk, ctrl, b_ids)

    def test_12_mocap_pos_quat_and_eq_active_batched_parity(self) -> None:
        from hidden.fast_fit import FastBody
        from hidden.fast_sim import rollout_tracks_c

        # Part A: Mocap position weld keyframe (exact fixture from paired_probe.py)
        mocap_pos_xml = (
            b"<mujoco><option timestep='.002' gravity='0 0 0'/><worldbody>"
            b"<body name='target' mocap='true'><geom type='sphere' size='.01' contype='0' conaffinity='0'/></body>"
            b"<body name='cart'><joint type='slide' name='x' axis='1 0 0'/><geom type='sphere' size='.02' mass='1'/></body>"
            b"</worldbody><equality><weld body1='target' body2='cart'/></equality>"
            b"<actuator><motor joint='x' ctrlrange='-10 10'/></actuator>"
            b"<keyframe><key name='offset' mpos='.1 0 0' qpos='0'/></keyframe></mujoco>"
        )
        s = _load_session(mocap_pos_xml)
        s.reset(0)
        s.run(0, 180, dict(mode="direct", values=[0.0], schedule=[]), 1)
        rec = s.export_recording({})["recording"]
        (tk, u, y), meta = validate_recording(rec, s.m, expected_key=0)
        st = meta["initial_state"]
        ids = np.asarray(get_machine_parts(s.m)[1], dtype=np.int32)
        direct, ok_d = simulate_fx_track(s.m, EffectSet(), tk, u, ids, initial_state=st)
        batch, ok_b = rollout_tracks_c(s.m, None, tk, u[None], ids, initial_state=st, nthread=1)
        with FastBody(s.m, ids, nthread=1, initial_state=st) as fb:
            fit_tr = fb.run_batch([np.zeros(fb.n)], tk, u)[0]
        self.assertTrue(ok_d and bool(ok_b[0]) and fit_tr is not None)
        self.assertLess(float(np.max(np.abs(y - direct)) * 1000.0), 1e-9)
        self.assertLess(float(np.max(np.abs(y - batch[0])) * 1000.0), 1e-9)
        self.assertLess(float(np.max(np.abs(y - fit_tr)) * 1000.0), 1e-9)
        chk = s.check_hidden({"recording": rec})
        self.assertFalse(chk["surprise"]["triggered"])
        self.assertLess(chk["surprise"]["nothing_rms_mm"], 1e-6)

        # Part B: Mocap orientation (mquat rotated 90 deg around Z on a welded asymmetric body)
        mocap_quat_xml = (
            b"<mujoco><option timestep='.002' gravity='0 0 0'/><worldbody>"
            b"<body name='target' mocap='true'><geom type='sphere' size='.01' contype='0' conaffinity='0'/></body>"
            b"<body name='bar'><joint type='hinge' name='rz' axis='0 0 1'/>"
            b"<geom type='box' pos='.2 0 0' size='.2 .02 .02' mass='1'/></body>"
            b"</worldbody><equality><weld body1='target' body2='bar'/></equality>"
            b"<actuator><motor joint='rz' ctrlrange='-5 5'/></actuator>"
            b"<keyframe><key name='rot90' mpos='0 0 0' mquat='.70710678 0 0 .70710678' qpos='0'/></keyframe></mujoco>"
        )
        sq = _load_session(mocap_quat_xml)
        sq.reset(0)
        sq.run(0, 120, dict(mode="direct", values=[0.0], schedule=[]), 1)
        rec_q = sq.export_recording({})["recording"]
        (tk_q, u_q, y_q), meta_q = validate_recording(rec_q, sq.m, expected_key=0)
        ids_q = np.asarray(get_machine_parts(sq.m)[1], dtype=np.int32)
        st_q = meta_q["initial_state"]
        # Confirm welded bar actually rotated away from X-axis toward +Y-axis under rotated mocap target
        bar_col = len(ids_q) - 1
        self.assertGreater(abs(float(y_q[-1, bar_col, 1])), 0.05)
        batch_q, ok_bq = rollout_tracks_c(sq.m, None, tk_q, u_q[None], ids_q, initial_state=st_q, nthread=1)
        with FastBody(sq.m, ids_q, nthread=1, initial_state=st_q) as fb_q:
            fit_q = fb_q.run_batch([np.zeros(fb_q.n)], tk_q, u_q)[0]
        self.assertTrue(bool(ok_bq[0]) and fit_q is not None)
        self.assertLess(float(np.max(np.abs(y_q - batch_q[0])) * 1000.0), 1e-9)
        self.assertLess(float(np.max(np.abs(y_q - fit_q)) * 1000.0), 1e-9)

        # Part C: Equality activation toggled off (`eq_active=[0]`) vs on (`eq_active=[1]`)
        st_off = dict(st, eq_active=[0])
        ser_off, ok_so = simulate_fx_track(s.m, EffectSet(), tk, u, ids, initial_state=st_off)
        bat_off, ok_bo = rollout_tracks_c(s.m, None, tk, u[None], ids, initial_state=st_off, nthread=1)
        with FastBody(s.m, ids, nthread=1, initial_state=st_off) as fb_off:
            fit_off = fb_off.run_batch([np.zeros(fb_off.n)], tk, u)[0]
        self.assertTrue(ok_so and bool(ok_bo[0]) and fit_off is not None)
        self.assertLess(float(np.max(np.abs(ser_off - bat_off[0])) * 1000.0), 1e-9)
        self.assertLess(float(np.max(np.abs(ser_off - fit_off)) * 1000.0), 1e-9)
        # With weld disabled, cart (last dynamic body column) stays at 0.0 instead of moving to 0.1 m!
        cart_col = len(ids) - 1
        self.assertLess(abs(float(ser_off[-1, cart_col, 0])), 1e-9)
        self.assertGreater(abs(float(y[-1, cart_col, 0]) - float(ser_off[-1, cart_col, 0])), 0.05)

    def test_13_recording_digest_binding_and_stale_preview_rejection(self) -> None:
        xml = (SANDBOX / "examples" / "Sorter.xml").read_bytes()
        s = _load_session(xml)
        rec_a = s.export_demo_fixture({"kind": "shift", "seed": 42})["recording"]
        fit_a = s.fit_recording({"recording": rec_a})
        s.clear_hidden()
        rec_b = s.export_demo_fixture({"kind": "shift", "seed": 43})["recording"]
        fit_b = s.fit_recording({"recording": rec_b})

        # Submitting stale preview A with recording B's digest MUST fail
        with self.assertRaises(ValueError):
            s.apply_fit({"fit_id": fit_a["fit_id"], "recording_digest": fit_b["source"]["digest"]})
        # Submitting stale preview A even without recording_digest MUST fail after B replaced A
        with self.assertRaises(ValueError):
            s.apply_fit({"fit_id": fit_a["fit_id"]})
        # Submitting preview B with wrong recording_digest MUST fail
        with self.assertRaises(ValueError):
            s.apply_fit({"fit_id": fit_b["fit_id"], "recording_digest": fit_a["source"]["digest"]})
        # Submitting preview B with matching digest succeeds cleanly
        ap = s.apply_fit({"fit_id": fit_b["fit_id"], "recording_digest": fit_b["source"]["digest"]})
        self.assertTrue(ap["applied"])

    def test_14_counterfactual_controller_audit_slider_calibration_and_negative_control(self) -> None:
        slider_xml = (
            b"<mujoco><option timestep='.01'/><worldbody><body name='cart'>"
            b"<joint name='x' type='slide' axis='1 0 0'/><geom type='sphere' size='.1' mass='1'/></body></worldbody>"
            b"<actuator><motor name='drive' joint='x' ctrlrange='-10 10'/></actuator></mujoco>"
        )
        s = _load_session(slider_xml)
        pd_recipe = dict(mode="pd", kp=40.0, kd=6.0, values=[0.5], schedule=[])
        s.run(0, 180, pd_recipe, 1)
        rules = [dict(kind="joint", a=0, value=0.5, tolerance=0.01)]

        # 1. Scale 1.0x (no intervention): exact identity across all 3 runs
        a10 = s.audit_counterfactual(dict(intervention=dict(kind="body_mass_scale", body_id=1, scale=1.0), rules=rules, stride=1))
        self.assertAlmostEqual(a10["runs"]["original"]["final_primary"], 0.5023342594, places=6)
        self.assertTrue(a10["runs"]["original"]["goal"]["ok"])
        self.assertTrue(a10["runs"]["original"]["verification"]["ok"])
        self.assertTrue(a10["runs"]["fixed_replay"]["verification"]["ok"])
        self.assertTrue(a10["runs"]["reactive"]["verification"]["ok"])
        self.assertEqual(a10["divergence"]["max_qpos_diff_fixed_vs_original"], 0.0)
        self.assertEqual(a10["divergence"]["max_qpos_diff_reactive_vs_original"], 0.0)
        self.assertIsNone(a10["divergence"]["first_observation_tick_vs_original"])
        self.assertIsNone(a10["divergence"]["first_control_tick_vs_original"])
        self.assertIsNone(a10["divergence"]["first_position_tick_vs_fixed"])

        # 2. Scale 1.5x: exact calibration fixture numbers & divergence ticks (1, 12, 13)
        a15 = s.audit_counterfactual(dict(
            intervention=dict(kind="body_mass_scale", body_id=1, scale=1.5),
            rules=rules, prompt="Set joint x to 50 cm", stride=1,
        ))
        self.assertAlmostEqual(a15["runs"]["fixed_replay"]["final_primary"], 0.3348895063, places=6)
        self.assertAlmostEqual(a15["runs"]["reactive"]["final_primary"], 0.5022393732, places=6)
        self.assertFalse(a15["runs"]["fixed_replay"]["goal"]["ok"])
        self.assertTrue(a15["runs"]["reactive"]["goal"]["ok"])
        self.assertTrue(a15["runs"]["fixed_replay"]["verification"]["ok"])
        self.assertTrue(a15["runs"]["reactive"]["verification"]["ok"])
        self.assertEqual(a15["divergence"]["first_observation_tick_vs_original"], 1)
        self.assertEqual(a15["divergence"]["first_control_tick_vs_original"], 12)
        self.assertEqual(a15["divergence"]["first_position_tick_vs_fixed"], 13)
        self.assertTrue(a15["divergence"]["outcome_flipped_vs_fixed"])
        self.assertGreaterEqual(a15["runs"]["original"]["saturation"]["saturated_ticks"], 12)
        self.assertTrue(a15["controller_spec"]["reactive"])
        self.assertEqual(a15["controller_spec"]["observations_used"][0]["joint_name"], "x")
        # Original model and branch MUST stay completely untouched!
        self.assertEqual(float(s.m.body_mass[1]), 1.0)
        self.assertEqual(len(s.controls), 180)

        # 3. Scale 2.0x: both fixed replay and reactive feedback fail
        a20 = s.audit_counterfactual(dict(intervention=dict(kind="body_mass_scale", body_id=1, scale=2.0), rules=rules, stride=1))
        self.assertAlmostEqual(a20["runs"]["fixed_replay"]["final_primary"], 0.2511671297, places=6)
        self.assertAlmostEqual(a20["runs"]["reactive"]["final_primary"], 0.4739508743, places=6)
        self.assertFalse(a20["runs"]["fixed_replay"]["goal"]["ok"])
        self.assertFalse(a20["runs"]["reactive"]["goal"]["ok"])

        # 4. Direct-command negative control: open-loop commands never react (reactive == fixed_replay)
        s_dir = _load_session(slider_xml)
        s_dir.run(0, 180, dict(mode="direct", values=[1.5], schedule=[]), 1)
        a_dir = s_dir.audit_counterfactual(dict(intervention=dict(kind="body_mass_scale", body_id=1, scale=1.5), stride=1))
        self.assertFalse(a_dir["controller_spec"]["reactive"])
        self.assertEqual(a_dir["controller_spec"]["observations_used"], [])
        self.assertIsNone(a_dir["divergence"]["first_control_tick_vs_original"])
        self.assertIsNone(a_dir["divergence"]["first_position_tick_vs_fixed"])
        self.assertEqual(a_dir["divergence"]["max_qpos_diff_reactive_vs_fixed"], 0.0)

    def test_15_policy_provenance_save_reopen_and_unavailable_handling(self) -> None:
        slider_xml = (
            b"<mujoco><option timestep='.01'/><worldbody><body name='cart'>"
            b"<joint name='x' type='slide' axis='1 0 0'/><geom type='sphere' size='.1' mass='1'/></body></worldbody>"
            b"<actuator><motor name='drive' joint='x' ctrlrange='-10 10'/></actuator></mujoco>"
        )
        s = _load_session(slider_xml)
        pd_recipe = dict(mode="pd", kp=40.0, kd=6.0, values=[0.5], schedule=[])
        s.run(0, 180, pd_recipe, 1)
        rules = [dict(kind="joint", a=0, value=0.5, tolerance=0.01)]
        tr = s.dispatch({"op": "trace"})
        self.assertIn("controller_recipe", tr)
        self.assertIn("policy_provenance", tr)
        self.assertEqual(tr["controller_recipe"]["mode"], "pd")

        # 1. Reopen in a fresh Session, replay dense ctrl log (as openNative does), then restore_policy!
        s_re = _load_session(slider_xml)
        sched = [{"tick": i, "values": u} for i, u in enumerate(tr["ctrl"])]
        s_re.run(0, len(tr["ctrl"]), dict(mode="direct", values=tr["ctrl"][0], schedule=sched[1:]), 1)
        restored = s_re.restore_policy(dict(
            controller_recipe=tr["controller_recipe"],
            policy_provenance=tr["policy_provenance"],
        ))
        self.assertTrue(restored["policy_provenance"]["available"])
        self.assertTrue(restored["policy_provenance"]["verified"])
        self.assertLessEqual(restored["policy_provenance"]["max_ctrl_err"], 1e-10)
        # Re-running the 1.5x audit after reopen reproduces identical results!
        a_re = s_re.audit_counterfactual(dict(intervention=dict(kind="body_mass_scale", body_id=1, scale=1.5), rules=rules, stride=1))
        self.assertAlmostEqual(a_re["runs"]["fixed_replay"]["final_primary"], 0.3348895063, places=6)
        self.assertAlmostEqual(a_re["runs"]["reactive"]["final_primary"], 0.5022393732, places=6)
        # Exporting recording after verified restore preserves the original PD recipe
        re_rec = s_re.export_recording({})["recording"]
        self.assertEqual(re_rec["controller_recipe"]["mode"], "pd")

        # 2. Tampered recipe (wrong kp=20) MUST fail validation cleanly while keeping replay intact
        bad_recipe = dict(tr["controller_recipe"], kp=20.0)
        bad_res = s_re.restore_policy(dict(controller_recipe=bad_recipe, policy_provenance=tr["policy_provenance"]))
        self.assertFalse(bad_res["policy_provenance"]["available"])
        self.assertFalse(bad_res["policy_provenance"]["verified"])
        self.assertIn("did not reproduce", bad_res["policy_provenance"]["reason"])
        with self.assertRaises(ValueError):
            s_re.audit_counterfactual(dict(intervention=dict(kind="body_mass_scale", body_id=1, scale=1.5), rules=rules))

        # 3. Missing recipe (legacy replay-only .aiworld) reports clear reason while replay check still passes!
        miss_res = s_re.restore_policy({})
        self.assertFalse(miss_res["policy_provenance"]["available"])
        self.assertIn("open-loop control log only", miss_res["policy_provenance"]["reason"])
        chk_replay = s_re.dispatch({"op": "check", "start": 0, "rules": rules})
        self.assertTrue(chk_replay["ok"] and chk_replay["goal"]["ok"])

    def test_16_multi_world_contact_and_external_mjcf_counterfactual_audits(self) -> None:
        import math
        from verify import GYM, package

        # 1. Contact-rich Sweep arm (Sorter.xml): pre-registered contact goal ("topple orange parcel, avoid blue")
        sorter_xml = (SANDBOX / "examples" / "Sorter.xml").read_bytes()
        s_sort = _load_session(sorter_xml)
        s_sort.reset(0)
        sort_recipe = dict(mode="pd", kp=42.0, kd=9.0, values=[1.4, 0.0, 0.0, 0.0], schedule=[])
        s_sort.run(0, 1200, sort_recipe, 8)
        sort_rules = [dict(kind="topple", a=5, value=60), dict(kind="avoid", a=4, b=7)]
        # Intervene on Orange parcel (body 5): identical until arm impact at tick 348!
        aud_s15 = s_sort.audit_counterfactual(dict(
            intervention=dict(kind="body_mass_scale", body_id=5, scale=1.5),
            rules=sort_rules, stride=8,
        ))
        self.assertTrue(aud_s15["runs"]["original"]["goal"]["ok"])
        self.assertFalse(aud_s15["runs"]["fixed_replay"]["goal"]["ok"])
        self.assertTrue(aud_s15["runs"]["reactive"]["goal"]["ok"])
        self.assertTrue(all(aud_s15["runs"][k]["verification"]["ok"] for k in ("original", "fixed_replay", "reactive")))
        self.assertGreater(aud_s15["divergence"]["first_observation_tick_vs_original"], 100)
        self.assertEqual(aud_s15["divergence"]["first_observation_tick_vs_original"],
                         aud_s15["divergence"]["first_control_tick_vs_original"])
        # Failure case at 5.0x orange parcel mass: both fail
        aud_s50 = s_sort.audit_counterfactual(dict(
            intervention=dict(kind="body_mass_scale", body_id=5, scale=5.0),
            rules=sort_rules, stride=8,
        ))
        self.assertFalse(aud_s50["runs"]["fixed_replay"]["goal"]["ok"])
        self.assertFalse(aud_s50["runs"]["reactive"]["goal"]["ok"])

        # 2. Externally supplied Gymnasium pusher_v5.xml (7-DOF actuated arm with contacts)
        s_pu = Session(package(GYM / "pusher_v5.xml"))
        pu_recipe = dict(mode="pd", kp=12.0, kd=2.0, values=[0.5236, -0.3, 0.1, -0.5, 0.0, 0.0, 0.0], schedule=[])
        s_pu.run(0, 160, pu_recipe, 2)
        pu_rules = [dict(kind="joint", a=0, value=0.5236, tolerance=math.radians(5.0))]
        sw_pu = s_pu.audit_sweep(dict(body_id=4, scales=[1.0, 3.5, 5.0], rules=pu_rules))
        rows = {r["scale"]: r for r in sw_pu["rows"]}
        # Baseline passes; at 3.5x heavier upper arm, underdamped reactive PD overshoots & fails while fixed passes; at 5.0x both fail!
        self.assertTrue(rows[1.0]["fixed_ok"] and rows[1.0]["reactive_ok"])
        self.assertTrue(rows[3.5]["fixed_ok"] and (not rows[3.5]["reactive_ok"]))
        self.assertTrue((not rows[5.0]["fixed_ok"]) and (not rows[5.0]["reactive_ok"]))
        self.assertTrue(all(r["fixed_replay_ok"] and r["reactive_replay_ok"] for r in sw_pu["rows"]))

    def test_17_unaligned_branch_restore_and_custom_recipe_provenance(self) -> None:
        xml = (SANDBOX / "examples" / "Sorter.xml").read_bytes()
        s = _load_session(xml)
        s.reset(0)
        pd = dict(mode="pd", kp=42.0, kd=9.0, values=[1.4, 0.0, 0.0, 0.0], schedule=[])
        # Branch at unaligned tick 101 (not divisible by stride=8!)
        s.run(0, 101, pd, 8)
        s.run(101, 300, pd, 8)
        a_live = s.audit_counterfactual(dict(intervention=dict(body_id=5, scale=1.5), stride=8))
        self.assertEqual(a_live["start_tick"], 101)
        self.assertEqual(a_live["runs"]["original"]["frames"][0]["abs_tick"], 101)
        self.assertEqual(a_live["runs"]["original"]["frames"][-1]["abs_tick"], 401)
        trace = s.dispatch({"op": "trace"})

        # Reopen with stride=8 (skips tick 101 during initial playback) -> restore_policy MUST reconstruct tick 101 & verify!
        s2 = _load_session(xml)
        s2.reset(trace["key"])
        ctrl = trace["ctrl"]
        sched = [dict(tick=i, values=u) for i, u in enumerate(ctrl)]
        reopened = s2.run(0, len(ctrl), dict(mode="direct", values=ctrl[0], schedule=sched[1:]), 8)
        self.assertTrue(reopened["verification"]["ok"])
        restored = s2.restore_policy(trace)
        self.assertTrue(restored["policy_provenance"]["verified"])
        self.assertTrue(restored["policy_provenance"]["available"])
        self.assertIn(101, s2.samples)
        self.assertIn(401, s2.samples)
        a_re = s2.audit_counterfactual(dict(intervention=dict(body_id=5, scale=1.5), stride=8))
        np.testing.assert_allclose(a_live["runs"]["reactive"]["final_qpos"], a_re["runs"]["reactive"]["final_qpos"], atol=1e-12)

        # Custom recipe audit MUST NOT inherit unrelated verified provenance
        custom = dict(mode="pd", kp=20.0, kd=4.0, values=[0.5, 0.0, 0.0, 0.0], schedule=[])
        a_cust = s2.audit_counterfactual(dict(recipe=custom, start=101, steps=60, intervention=dict(body_id=5, scale=1.5), stride=8))
        self.assertFalse(a_cust["policy_provenance"]["verified"])
        self.assertEqual(a_cust["policy_provenance"]["source"], "custom_experiment")

    def test_18_numerical_stability_sensitive_sorter_and_stable_slider(self) -> None:
        # Part A: Stable positive control — simple 1-DOF slider at 1.5x mass across 100 / 200 / 400 Hz (frozen 100 Hz control)
        slider_xml = (
            b"<mujoco><option timestep='.01'/><worldbody><body name='cart'>"
            b"<joint name='x' type='slide' axis='1 0 0'/><geom type='sphere' size='.1' mass='1'/></body></worldbody>"
            b"<actuator><motor name='drive' joint='x' ctrlrange='-10 10'/></actuator></mujoco>"
        )
        s_sl = _load_session(slider_xml)
        s_sl.run(0, 180, dict(mode="pd", kp=40.0, kd=6.0, values=[0.5], schedule=[]), 1)
        st_sl = s_sl.audit_stability(dict(
            intervention=dict(kind="body_mass_scale", body_id=1, scale=1.5),
            rules=[dict(kind="joint", a=0, value=0.5, tolerance=0.01)],
        ))
        self.assertEqual(st_sl["status"], "STABLE")
        self.assertEqual(st_sl["agreement_count"], 3)
        self.assertTrue(st_sl["baseline_stable"])
        self.assertTrue(st_sl["paired_effect_stable"])
        for row in st_sl["settings"]:
            self.assertTrue(row["baseline"]["ok"] and (not row["fixed_same_log"]["ok"]) and row["reactive"]["ok"])
            self.assertTrue(row["baseline"]["replay_ok"] and row["fixed_same_log"]["replay_ok"] and row["reactive"]["replay_ok"])

        # Part B: Revealing sensitive contact example — Sorter.xml at 500 / 1000 / 2000 Hz (frozen 500 Hz control)
        # Note: exact high-rate reactive pass/fail on the chaotic 1.5x contact varies across OS/BLAS
        # (Windows: [True, False, True]; Linux: [True, False, False]), so assert the cross-platform
        # sensitivity invariants and record the platform rather than hard-coding the Linux/Windows row.
        import platform
        sorter_xml = (SANDBOX / "examples" / "Sorter.xml").read_bytes()
        s_so = _load_session(sorter_xml)
        s_so.reset(0)
        s_so.run(0, 1200, dict(mode="pd", kp=42.0, kd=9.0, values=[1.4, 0.0, 0.0, 0.0], schedule=[]), 8)
        st_so = s_so.audit_stability(dict(
            intervention=dict(kind="body_mass_scale", body_id=5, scale=1.5),
            rules=[dict(kind="topple", a=5, value=60), dict(kind="avoid", a=4, b=7)],
        ))
        self.assertEqual(st_so["status"], "SENSITIVE", msg=f"platform={platform.system()}")
        self.assertFalse(st_so["baseline_stable"], msg=f"platform={platform.system()}")
        base_oks = [r["baseline"]["ok"] for r in st_so["settings"]]
        react_oks = [r["reactive"]["ok"] for r in st_so["settings"]]
        self.assertTrue(base_oks[0] and not all(base_oks), msg=f"platform={platform.system()} base={base_oks}")
        self.assertTrue(react_oks[0] and not all(react_oks), msg=f"platform={platform.system()} reactive={react_oks}")
        self.assertTrue(any("Unmodified baseline" in w for w in st_so["warnings"]))
        self.assertTrue(all(r["baseline"]["replay_ok"] and r["fixed_same_log"]["replay_ok"] and r["reactive"]["replay_ok"] for r in st_so["settings"]))

    def test_19_deadline_margin_analysis_and_nonmonotonic_four_regime_sweep(self) -> None:
        import math
        from verify import GYM, package

        # Part A: Pusher 3.5x upper arm — deadline miss (+5.285 deg at 1.60 s) with late recovery at tick 163 (+30 ms)!
        s_pu = Session(package(GYM / "pusher_v5.xml"))
        s_pu.run(0, 160, dict(mode="pd", kp=12.0, kd=2.0, values=[0.5236, -0.3, 0.1, -0.5, 0.0, 0.0, 0.0], schedule=[]), 2)
        pu_rules = [dict(kind="joint", a=0, value=0.5236, tolerance=math.radians(5.0))]
        a_pu = s_pu.audit_counterfactual(dict(intervention=dict(body_id=4, scale=3.5), rules=pu_rules, stride=1))
        dl_r = a_pu["runs"]["reactive"]["deadline"]
        self.assertFalse(a_pu["runs"]["reactive"]["goal"]["ok"])
        self.assertFalse(dl_r["passed_at_deadline"])
        self.assertAlmostEqual(dl_r["signed_error_at_deadline"], 5.2854, places=2)
        self.assertEqual(dl_r["first_return_to_tol_tick"], 163)
        self.assertAlmostEqual(dl_r["late_by_ms"], 30.0, places=2)
        self.assertEqual(dl_r["classification"], "missed_deadline_late_recovery")
        self.assertAlmostEqual(dl_r["signed_error_after_grace"], 0.6199, places=2)

        # Part B: Sorter 14-scale discrete Mass sweep — all 4 regimes + non-monotonicity!
        sorter_xml = (SANDBOX / "examples" / "Sorter.xml").read_bytes()
        s_so = _load_session(sorter_xml)
        s_so.reset(0)
        s_so.run(0, 1200, dict(mode="pd", kp=42.0, kd=9.0, values=[1.4, 0.0, 0.0, 0.0], schedule=[]), 8)
        sw = s_so.audit_sweep(dict(
            body_id=5,
            scales=[0.5, 0.75, 1.0, 1.25, 1.4, 1.5, 1.6, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0],
            rules=[dict(kind="topple", a=5, value=60), dict(kind="avoid", a=4, b=7)],
        ))
        by_sc = {r["scale"]: r for r in sw["rows"]}
        self.assertEqual(by_sc[1.0]["regime"], "both_pass")
        self.assertEqual(by_sc[1.5]["regime"], "reactive_rescues")
        self.assertEqual(by_sc[2.0]["regime"], "reactive_regresses")
        self.assertEqual(by_sc[3.0]["regime"], "both_pass")
        self.assertEqual(by_sc[5.0]["regime"], "both_fail")
        self.assertTrue(sw["non_monotonic_fixed"] and sw["non_monotonic_reactive"])
        for reg in ("both_pass", "both_fail", "reactive_rescues", "reactive_regresses"):
            self.assertGreaterEqual(sw["regime_counts"][reg], 2)

    def test_20_direct_control_honesty_and_full_trace_divergence_reconstruction(self) -> None:
        # Part A: Direct control negative control with gear=2
        xml_g2 = (
            b"<mujoco><option timestep='.01'/><worldbody><body name='cart'>"
            b"<joint type='slide' name='x' axis='1 0 0'/><geom type='sphere' size='.1' mass='1'/></body></worldbody>"
            b"<actuator><motor name='drive' joint='x' gear='2' ctrlrange='-10 10'/></actuator></mujoco>"
        )
        s_dir = _load_session(xml_g2)
        s_dir.run(0, 180, dict(mode="direct", values=[1.0], schedule=[]), 1)
        a_dir = s_dir.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.5), stride=1))
        self.assertFalse(a_dir["controller_spec"]["reactive"])
        self.assertEqual(a_dir["controller_spec"]["observations_used"], [])
        self.assertIn("gear=2", a_dir["controller_spec"]["action_units"][0]["unit"])
        self.assertFalse(a_dir["divergence"]["policy_observation_available"])
        self.assertIsNone(a_dir["divergence"]["first_observation_tick_vs_original"])
        self.assertEqual(a_dir["divergence"]["first_physical_state_tick_vs_original"], 1)
        self.assertIsNone(a_dir["divergence"]["first_control_tick_vs_original"])
        self.assertIsNone(a_dir["divergence"]["first_position_tick_vs_fixed"])
        self.assertEqual(a_dir["runs"]["reactive"]["label"], "Direct rerun (open-loop)")

        # Part B: Full-resolution trace reconstruction (recompute EVERY reported divergence purely from exported JSON!)
        slider_xml = (
            b"<mujoco><option timestep='.01'/><worldbody><body name='cart'>"
            b"<joint name='x' type='slide' axis='1 0 0'/><geom type='sphere' size='.1' mass='1'/></body></worldbody>"
            b"<actuator><motor name='drive' joint='x' ctrlrange='-10 10'/></actuator></mujoco>"
        )
        s_sl = _load_session(slider_xml)
        s_sl.run(0, 180, dict(mode="pd", kp=40.0, kd=6.0, values=[0.5], schedule=[]), 1)
        exported = s_sl.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.5), stride=6))
        tol = exported["tolerance"]
        ptol = exported["physical_shift_tol_m"]
        self.assertEqual(len(exported["state_ticks_full"]), 181)
        self.assertIn("initial_state", exported)

        ro = exported["runs"]["original"]
        rf = exported["runs"]["fixed_replay"]
        rr = exported["runs"]["reactive"]
        self.assertEqual(len(ro["qpos_end_to_end"]), 181)
        self.assertEqual(len(ro["qvel_end_to_end"]), 181)
        self.assertEqual(len(ro["ctrl"]), 180)
        self.assertEqual(len(ro["body_xipos_end_to_end"]), 181)

        qo, qf, qr = np.asarray(ro["qpos_end_to_end"]), np.asarray(rf["qpos_end_to_end"]), np.asarray(rr["qpos_end_to_end"])
        vo, vr = np.asarray(ro["qvel_end_to_end"]), np.asarray(rr["qvel_end_to_end"])
        uo, ur = np.asarray(ro["ctrl"]), np.asarray(rr["ctrl"])
        bo, bf, br = np.asarray(ro["body_xipos_end_to_end"]), np.asarray(rf["body_xipos_end_to_end"]), np.asarray(rr["body_xipos_end_to_end"])

        # Recompute divergence indices from exported data alone
        obs_o = np.concatenate([qo[:, [0]], vo[:, [0]]], axis=1)
        obs_r = np.concatenate([qr[:, [0]], vr[:, [0]]], axis=1)
        rec_obs = int(np.flatnonzero(np.max(np.abs(obs_o - obs_r), axis=1) > tol)[0])
        rec_ctrl = int(np.flatnonzero(np.max(np.abs(uo - ur), axis=1) > tol)[0])
        rec_pos = int(np.flatnonzero(np.max(np.abs(qf - qr), axis=1) > tol)[0])
        rec_body_1mm = int(np.flatnonzero(np.linalg.norm(bo - br, axis=1) > ptol)[0])

        div = exported["divergence"]
        self.assertEqual(rec_obs, div["first_observation_tick_vs_original"])
        self.assertEqual(rec_ctrl, div["first_control_tick_vs_original"])
        self.assertEqual(rec_pos, div["first_position_tick_vs_fixed"])
        self.assertEqual(rec_body_1mm, div["first_body_1mm_tick_vs_original"])

        # Part C: Per-drive saturation on Sorter separates PD drives from resting direct channel (Tool slide at 0.0)
        sorter_xml = (SANDBOX / "examples" / "Sorter.xml").read_bytes()
        s_so = _load_session(sorter_xml)
        s_so.reset(0)
        s_so.run(0, 1200, dict(mode="pd", kp=42.0, kd=9.0, values=[1.4, 0.0, 0.0, 0.0], schedule=[]), 8)
        a_so = s_so.audit_counterfactual(dict(
            intervention=dict(body_id=5, scale=1.5),
            rules=[dict(kind="topple", a=5, value=60), dict(kind="avoid", a=4, b=7)],
            stride=8,
        ))
        sat = a_so["runs"]["reactive"]["saturation"]
        self.assertEqual(sat["direct_channels_saturated_ticks"], 1200)
        self.assertLess(sat["pd_motors_saturated_ticks"], 1200)
        self.assertEqual(a_so["plot"]["primary_q_kind"], "tilt_deg")
        self.assertEqual(a_so["plot"]["goal_target"], 60.0)

    def test_21_compound_deadline_order_invariance_and_avoid_preservation(self) -> None:
        # Part A: Two motionless sliders with [x=0, y=0.50 m] vs reversed [y=0.50 m, x=0] must produce
        # identical order-invariant `compound_miss` without bogus +10 ms late-recovery claims!
        two_xml = (
            b"<mujoco><option timestep='.01'/><worldbody>"
            b"<body name='cart'><joint type='slide' name='x' axis='1 0 0'/><geom type='sphere' size='.1' mass='1'/></body>"
            b"<body name='other' pos='0 1 0'><joint type='slide' name='y' axis='1 0 0'/><geom type='sphere' size='.1' mass='1'/></body>"
            b"</worldbody><actuator>"
            b"<motor name='drive' joint='x' ctrlrange='-10 10'/>"
            b"<motor name='second' joint='y' ctrlrange='-10 10'/>"
            b"</actuator></mujoco>"
        )
        s = _load_session(two_xml)
        s.run(0, 35, dict(mode="pd", kp=40.0, kd=0.0, values=[0.0, 0.0], schedule=[]), 1)
        r_x = dict(kind="joint", a=0, value=0.0, tolerance=0.01)
        r_y = dict(kind="joint", a=1, value=0.5, tolerance=0.01)
        a_xy = s.audit_counterfactual(dict(intervention=dict(body_id=1, scale=0.5), rules=[r_x, r_y]))
        a_yx = s.audit_counterfactual(dict(intervention=dict(body_id=1, scale=0.5), rules=[r_y, r_x]))
        dl_xy = a_xy["runs"]["reactive"]["deadline"]
        dl_yx = a_yx["runs"]["reactive"]["deadline"]
        self.assertFalse(a_xy["runs"]["reactive"]["goal"]["ok"])
        self.assertFalse(a_yx["runs"]["reactive"]["goal"]["ok"])
        self.assertEqual(dl_xy["classification"], "compound_miss")
        self.assertEqual(dl_yx["classification"], "compound_miss")
        self.assertIsNone(dl_xy["first_return_to_tol_tick"])
        self.assertIsNone(dl_xy["late_by_ms"])
        self.assertEqual(dl_xy["grace_steps"], 0)
        self.assertEqual(dl_xy["failing_clauses"], dl_yx["failing_clauses"])
        self.assertEqual(dl_xy["summary"], dl_yx["summary"])
        self.assertEqual(len(dl_xy["failing_clauses"]), 1)
        self.assertEqual(dl_xy["failing_clauses"][0]["a"], 1)
        # Order-invariant audit_identity key across reordered rules
        self.assertEqual(a_xy["audit_identity"]["key"], a_yx["audit_identity"]["key"])

        # Part B: Earlier `avoid` contact violation must NEVER be erased by grace even when joint clause passes!
        avoid_xml = (
            b"<mujoco><option timestep='.01'/><worldbody>"
            b"<body name='a' pos='0 0 0'><joint type='slide' name='x' axis='1 0 0'/><geom type='sphere' size='.1' mass='1'/></body>"
            b"<body name='b' pos='0.15 0 0'><geom type='sphere' size='.1'/></body>"
            b"</worldbody><actuator><motor name='drive' joint='x' ctrlrange='-10 10'/></actuator></mujoco>"
        )
        s_av = _load_session(avoid_xml)
        s_av.run(0, 20, dict(mode="pd", kp=20.0, kd=4.0, values=[0.0], schedule=[]), 1)
        r_j = dict(kind="joint", a=0, value=0.0, tolerance=0.01)
        r_av = dict(kind="avoid", a=1, b=2)
        a_av1 = s_av.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.2), rules=[r_j, r_av]))
        a_av2 = s_av.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.2), rules=[r_av, r_j]))
        self.assertFalse(a_av1["runs"]["reactive"]["goal"]["ok"])
        self.assertEqual(a_av1["runs"]["reactive"]["deadline"]["classification"], "compound_miss")
        self.assertEqual(a_av1["runs"]["reactive"]["deadline"]["summary"], a_av2["runs"]["reactive"]["deadline"]["summary"])
        self.assertIsNone(a_av1["runs"]["reactive"]["deadline"]["late_by_ms"])
        self.assertEqual(a_av1["runs"]["reactive"]["deadline"]["failing_clauses"][0]["kind"], "avoid")

    def test_22_stability_unscored_rematched_sensitivity_and_identity_binding(self) -> None:
        slider_xml = (
            b"<mujoco><option timestep='.01'/><worldbody><body name='cart'>"
            b"<joint type='slide' name='x' axis='1 0 0'/><geom type='sphere' size='.1' mass='1'/></body></worldbody>"
            b"<actuator><motor name='drive' joint='x' ctrlrange='-10 10'/></actuator></mujoco>"
        )
        s = _load_session(slider_xml)
        s.run(0, 50, dict(mode="pd", kp=40.0, kd=6.0, values=[0.5], schedule=[]), 1)
        q = dict(intervention=dict(body_id=1, scale=1.5))

        # Part A: No rules MUST return UNSCORED (never STABLE 3/3) with raw values
        st_none = s.audit_stability(q)
        self.assertEqual(st_none["status"], "UNSCORED")
        self.assertIsNone(st_none["agreement_count"])
        self.assertTrue(st_none["all_replays_ok"])
        self.assertTrue(len(st_none["warnings"]) >= 1)

        # Part B: Synthetic boundary where fixed_rematched flips [F, T, T] while same-log columns stay [F, F, F]
        # MUST report SENSITIVE (never STABLE) while preserving same_log_agreement_count == 3 separately!
        vals = sorted({row["fixed_rematched"]["primary_value"] for row in st_none["settings"]})
        self.assertGreaterEqual(len(vals), 2)
        boundary_found = False
        for a_val, b_val in zip(vals, vals[1:]):
            for sign in (1.0, -1.0):
                tgt = 0.5 * (a_val + b_val) + sign * 0.01
                r_b = s.audit_stability(dict(q, rules=[dict(kind="joint", a=0, value=tgt, tolerance=0.01)]))
                if not r_b["fixed_rematched_stable"] and r_b["same_log_stable"]:
                    self.assertEqual(r_b["status"], "SENSITIVE")
                    self.assertEqual(r_b["same_log_agreement_count"], 3)
                    self.assertLess(r_b["agreement_count"], 3)
                    self.assertTrue(any("Rate-matched" in w or "Fixed-command" in w for w in r_b["warnings"]))
                    boundary_found = True
                    break
            if boundary_found:
                break
        self.assertTrue(boundary_found, "Expected synthetic fixed_rematched boundary case to be reproduced")

        # Part C: Factor validation rejects non-1x reference and duplicate factors
        with self.assertRaises(ValueError):
            s.audit_stability(dict(q, factors=[2, 4]))
        with self.assertRaises(ValueError):
            s.audit_stability(dict(q, factors=[1, 2, 2]))

        # Part D: Captured audit_identity matches between audit_counterfactual & audit_stability and changes on scale edit
        rules = [dict(kind="joint", a=0, value=0.5, tolerance=0.01)]
        aud_15 = s.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.5), rules=rules))
        stb_15 = s.audit_stability(dict(intervention=dict(body_id=1, scale=1.5), rules=rules))
        stb_50 = s.audit_stability(dict(intervention=dict(body_id=1, scale=5.0), rules=rules))
        self.assertEqual(aud_15["audit_identity"]["key"], stb_15["audit_identity"]["key"])
        self.assertNotEqual(aud_15["audit_identity"]["key"], stb_50["audit_identity"]["key"])

        # Part E: Trajectory-equivalent saturated PD controllers produce distinct fingerprints and counterfactuals
        s_eq = _load_session(slider_xml)
        pd_a = dict(mode="pd", kp=40.0, kd=0.0, values=[1.0], schedule=[])
        pd_b = dict(mode="pd", kp=40.0, kd=0.0, values=[2.0], schedule=[])
        s_eq.run(0, 35, pd_a, 1)
        tr = s_eq.dispatch(dict(op="trace"))
        self.assertEqual(tr["policy_provenance"]["verification_scope"], "live_captured")
        fp_a = tr["policy_provenance"]["policy_fingerprint"]
        a_a = s_eq.audit_counterfactual(dict(intervention=dict(body_id=1, scale=0.25)))
        rest_b = s_eq.restore_policy(dict(
            controller_recipe=pd_b,
            policy_provenance=dict(tr["policy_provenance"], recipe=pd_b),
        ))["policy_provenance"]
        self.assertTrue(rest_b["verified"])
        self.assertEqual(rest_b["verification_scope"], "trajectory_consistent")
        self.assertNotEqual(fp_a, rest_b["policy_fingerprint"])
        a_b = s_eq.audit_counterfactual(dict(intervention=dict(body_id=1, scale=0.25)))
        self.assertGreater(abs(a_a["runs"]["reactive"]["final_qpos"][0] - a_b["runs"]["reactive"]["final_qpos"][0]), 0.5)

    def test_23_frozen_learned_halfcheetah_sac_parity_audit_stability_and_tamper(self) -> None:
        import json
        from hidden.learned_policy import list_available_policies, load_frozen_policy

        hc_dir = SANDBOX / "examples" / "half_cheetah_sac"
        xml_bytes = (hc_dir / "half_cheetah.xml").read_bytes()
        spec = json.loads((hc_dir / "policy_spec.json").read_text(encoding="utf-8"))
        s = _load_session(xml_bytes)

        # 1. Bundled policy discovery & compatibility
        avail = list_available_policies(s.m)
        self.assertTrue(any(p["policy_id"] == "sb3-sac-halfcheetah-v3" for p in avail))

        recipe = dict(
            mode="learned",
            policy_id=spec["policy_id"],
            weights_sha256=spec["weights_sha256"],
            frame_skip=5,
        )
        # 2. Standalone reference-runner parity (HalfCheetah obs=[qpos[1:], qvel], frame_skip=5)
        pol = load_frozen_policy(recipe, s.m)
        d_ref = mj.MjData(s.m)
        mj.mj_resetData(s.m, d_ref)
        mj.mj_forward(s.m, d_ref)
        ref_ctrl = []
        for step in range(50):
            obs = np.concatenate([d_ref.qpos[1:].ravel(), d_ref.qvel.ravel()])
            u = pol.act(obs)
            for _ in range(5):
                d_ref.ctrl[:] = u
                ref_ctrl.append(u.copy())
                mj.mj_step(s.m, d_ref)
        run_res = s.run(0, 250, recipe, 2)
        self.assertTrue(run_res["verification"]["ok"])
        self.assertTrue(run_res["policy_provenance"]["verified"])
        self.assertEqual(run_res["policy_provenance"]["recording_consistency"], "live_captured")
        self.assertEqual(run_res["policy_provenance"]["source_identity"]["weights_sha256"], spec["weights_sha256"])
        self.assertEqual(float(np.max(np.abs(np.asarray(s.controls) - np.asarray(ref_ctrl)))), 0.0)
        self.assertLessEqual(float(np.max(np.abs(np.asarray(s.frames[250]["qpos"]) - d_ref.qpos))), 1e-12)

        rules = [dict(kind="move", a=1, axis=1, value=8.0)]
        # 3. Zero-intervention parity (scale = 1.0)
        a_10 = s.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.0), rules=rules, stride=2))
        self.assertIsNone(a_10["divergence"]["first_observation_tick_vs_original"])
        self.assertIsNone(a_10["divergence"]["first_control_tick_vs_original"])
        self.assertEqual(a_10["divergence"]["max_ctrl_diff_reactive_vs_original"], 0.0)
        self.assertEqual(a_10["divergence"]["max_qpos_diff_reactive_vs_original"], 0.0)

        # 4. 1.5x torso mass counterfactual audit -> fixed fails (~4.85 m), reactive SAC rescues (~9.15 m), reacts at tick 5
        a_15 = s.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.5), rules=rules, stride=2))
        self.assertTrue(a_15["runs"]["original"]["goal"]["ok"])
        self.assertFalse(a_15["runs"]["fixed_replay"]["goal"]["ok"])
        self.assertTrue(a_15["runs"]["reactive"]["goal"]["ok"])
        self.assertEqual(a_15["regime"], "reactive_rescues")
        self.assertEqual(a_15["divergence"]["first_observation_tick_vs_original"], 5)
        self.assertEqual(a_15["divergence"]["first_control_tick_vs_original"], 5)
        self.assertEqual(a_15["divergence"]["first_position_tick_vs_fixed"], 6)
        self.assertTrue(all(a_15["runs"][k]["verification"]["ok"] for k in ("original", "fixed_replay", "reactive")))
        self.assertGreater(a_15["timings_ms"]["inference"], 0.0)

        # 3.0x torso mass honest failure regime (both_fail)
        a_30 = s.audit_counterfactual(dict(intervention=dict(body_id=1, scale=3.0), rules=rules, stride=5, collect_frames=False))
        self.assertEqual(a_30["regime"], "both_fail")

        # 5. Numerical stability (100 / 200 / 400 Hz physics at FROZEN 20 Hz policy control period) -> STABLE 3/3
        st_15 = s.audit_stability(dict(intervention=dict(body_id=1, scale=1.5), rules=rules))
        self.assertEqual(st_15["status"], "STABLE")
        self.assertEqual(st_15["agreement_count"], 3)
        self.assertEqual(st_15["control_hz"], 20.0)
        self.assertEqual([r["physics_hz"] for r in st_15["settings"]], [100.0, 200.0, 400.0])
        self.assertTrue(st_15["all_replays_ok"])

        # 6. Reopen with valid policy (trajectory_consistent) vs tampered/missing policy asset (replay preserved, claims disabled!)
        tr = s.dispatch(dict(op="trace"))
        s_re = _load_session(xml_bytes)
        s_re.run(0, len(tr["ctrl"]), dict(mode="direct", values=tr["ctrl"][0],
                 schedule=[dict(tick=t, values=v) for t, v in enumerate(tr["ctrl"])]), 4)
        ok_rest = s_re.restore_policy(dict(
            controller_recipe=tr["controller_recipe"],
            policy_provenance=tr["policy_provenance"],
        ))["policy_provenance"]
        self.assertTrue(ok_rest["verified"])
        self.assertEqual(ok_rest["recording_consistency"], "trajectory_consistent")

        bad_sha = dict(tr["controller_recipe"], weights_sha256="0" * 64)
        bad_rest = s_re.restore_policy(dict(
            controller_recipe=bad_sha,
            policy_provenance=dict(tr["policy_provenance"], recipe=bad_sha),
        ))["policy_provenance"]
        self.assertFalse(bad_rest["verified"])
        self.assertEqual(bad_rest["recording_consistency"], "asset_unavailable")
        self.assertIn("SHA-256", bad_rest["reason"])

        miss_pol = dict(tr["controller_recipe"], policy_id="nonexistent-agent-v9")
        miss_rest = s_re.restore_policy(dict(
            controller_recipe=miss_pol,
            policy_provenance=dict(tr["policy_provenance"], recipe=miss_pol),
        ))["policy_provenance"]
        self.assertFalse(miss_rest["verified"])
        self.assertEqual(miss_rest["recording_consistency"], "asset_unavailable")
        self.assertIn("not installed", miss_rest["reason"])

    def test_24_learned_phase_continuation_strict_contract_and_xpos_plot_parity(self) -> None:
        import json
        from hidden.learned_policy import PolicyAssetError, list_available_policies, load_frozen_policy

        hc_dir = SANDBOX / "examples" / "half_cheetah_sac"
        xml_bytes = (hc_dir / "half_cheetah.xml").read_bytes()
        spec = json.loads((hc_dir / "policy_spec.json").read_text(encoding="utf-8"))
        recipe = dict(mode="learned", policy_id=spec["policy_id"], weights_sha256=spec["weights_sha256"], frame_skip=5)

        # Part A: Exact phase & held-control preservation across cuts at 100, 102, and 104 (+ explicit reset_phase)
        ref = _load_session(xml_bytes)
        ref.run(0, 250, recipe, 2)
        ref_ctrl = np.asarray(ref.controls)
        ref_qpos = np.asarray(ref.frames[250]["qpos"])

        for cut in (100, 102, 104):
            seg = _load_session(xml_bytes)
            seg.run(0, cut, recipe, 2)
            seg.run(cut, 250 - cut, recipe, 2)
            self.assertEqual(float(np.max(np.abs(np.asarray(seg.controls) - ref_ctrl))), 0.0)
            self.assertEqual(float(np.max(np.abs(np.asarray(seg.frames[250]["qpos"]) - ref_qpos))), 0.0)
            # Zero-intervention audit from unaligned cut reproduces exact trajectory and observation timestamps
            a_zero = seg.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.0), stride=2))
            self.assertIsNone(a_zero["divergence"]["first_observation_tick_vs_original"])
            self.assertEqual(a_zero["divergence"]["max_ctrl_diff_reactive_vs_original"], 0.0)
            # Save/reopen on unaligned cut restores verified phase-preserving provenance!
            tr = seg.dispatch(dict(op="trace"))
            re = _load_session(xml_bytes)
            re.run(0, len(tr["ctrl"]), dict(mode="direct", values=tr["ctrl"][0],
                   schedule=[dict(tick=t, values=v) for t, v in enumerate(tr["ctrl"])]), 4)
            rest = re.restore_policy(dict(
                controller_recipe=tr["controller_recipe"],
                policy_provenance=tr["policy_provenance"],
            ))["policy_provenance"]
            self.assertTrue(rest["verified"])
            self.assertEqual(rest["recipe"]["phase_offset"], cut % 5)
            # Under mass intervention from cut=102, first policy observation is at relative tick (5 - 2) = 3 (abs tick 105)!
            if cut == 102:
                a_15 = re.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.5), stride=2))
                self.assertEqual(a_15["divergence"]["first_observation_tick_vs_original"], 3)
                self.assertEqual(a_15["divergence"]["first_control_tick_vs_original"], 3)
                # Only commands issued inside the new clip count toward its delay.
                opts = dict(intervention=dict(body_id=1, scale=1.5))
                sweep = re.audit_handover_sweep(dict(opts, handover_ticks=[0, 3, 73, 78, 148]))
                self.assertEqual([row["decisions"] for row in sweep["rows"]], [0, 0, 14, 15, 29])
                for row in sweep["rows"]:
                    audit = re.audit_counterfactual(dict(opts, handover_tick=row["handover_tick"], stride=2))
                    self.assertEqual(audit["handover"]["decisions"], row["decisions"])
                    self.assertTrue(audit["handover"]["replay_ok"])

        # Explicit reset_phase=True intentionally restarts phase at cut=102
        seg_rst = _load_session(xml_bytes)
        seg_rst.run(0, 102, recipe, 2)
        seg_rst.run(102, 148, dict(recipe, reset_phase=True), 2)
        self.assertGreater(float(np.max(np.abs(np.asarray(seg_rst.controls[102]) - ref_ctrl[102]))), 0.1)

        # Part B: Grace continuation at unaligned deadline (cut=102) enters tolerance at tick 112 (matching uninterrupted run)
        track = _load_session(xml_bytes)
        track.run(0, 142, recipe, 1)
        dl_s = _load_session(xml_bytes)
        dl_s.run(0, 102, recipe, 2)
        a_dl = dl_s.audit_counterfactual(dict(
            intervention=dict(body_id=1, scale=1.5),
            rules=[dict(kind="joint", a=0, value=2.34, tolerance=0.01)],
            stride=2,
        ))
        dl = a_dl["runs"]["original"]["deadline"]
        self.assertEqual(dl["classification"], "missed_deadline_late_recovery")
        self.assertEqual(dl["first_return_to_tol_tick"], 112)
        self.assertAlmostEqual(dl["signed_error_after_grace"], (track.frames[142]["qpos"][0] - 2.34) * 100.0, places=3)

        # Part C: Strict model contract & clock validation
        # 1) dt=0.005 with explicit frame_skip=5 (would be 40 Hz!) MUST be rejected; omitting frame_skip adapts to skip=10 (true 20 Hz)
        dt005_xml = xml_bytes.replace(b'timestep="0.01"', b'timestep="0.005"')
        s_dt = _load_session(dt005_xml)
        with self.assertRaises(PolicyAssetError):
            load_frozen_policy(recipe, s_dt.m)
        avail_dt = list_available_policies(s_dt.m)
        self.assertEqual(len(avail_dt), 1)
        self.assertEqual(avail_dt[0]["frame_skip"], 10)
        self.assertEqual(avail_dt[0]["control_hz"], 20.0)
        pol_dt = load_frozen_policy(dict(mode="learned", policy_id=spec["policy_id"]), s_dt.m)
        self.assertEqual(pol_dt.control_hz, 20.0)
        self.assertEqual(pol_dt.frame_skip, 10)

        # 2) Incompatible non-divisor dt=0.003 MUST be rejected completely
        s_bad_dt = _load_session(xml_bytes.replace(b'timestep="0.01"', b'timestep="0.003"'))
        self.assertEqual(list_available_policies(s_bad_dt.m), [])
        with self.assertRaises(PolicyAssetError):
            load_frozen_policy(dict(mode="learned", policy_id=spec["policy_id"]), s_bad_dt.m)

        # 3) Swapped rootx/rootz joint order MUST be rejected (no silent channel swap)
        swap_xml = (
            xml_bytes
            .replace(b'name="rootx"', b'name="temp"')
            .replace(b'name="rootz"', b'name="rootx"')
            .replace(b'name="temp"', b'name="rootz"')
            .replace(b'axis="1 0 0" damping="0" limited="false" name="rootz"', b'axis="0 0 1" damping="0" limited="false" name="rootz"')
            .replace(b'axis="0 0 1" damping="0" limited="false" name="rootx"', b'axis="1 0 0" damping="0" limited="false" name="rootx"')
        )
        s_swap = _load_session(swap_xml)
        self.assertEqual(list_available_policies(s_swap.m), [])
        with self.assertRaises(PolicyAssetError):
            load_frozen_policy(recipe, s_swap.m)

        # Part D: Exact xpos coordinate parity between goal card and move/displace plot (including nonzero offset + rotation!)
        a_hc = ref.audit_counterfactual(dict(
            intervention=dict(body_id=1, scale=1.5),
            rules=[dict(kind="move", a=1, axis=1, value=8.0)],
            stride=2,
        ))
        self.assertEqual(a_hc["plot"]["coordinate_frame"], "body_xpos")
        for run_k, q_k in (("original", "original_q"), ("fixed_replay", "fixed_q"), ("reactive", "reactive_q")):
            card_v = a_hc["runs"][run_k]["goal"]["rows"][0]["value"]
            plot_v = a_hc["plot"][q_k][-1]
            self.assertAlmostEqual(card_v, plot_v, places=12)

        # Synthetic rotating body with large COM offset from body origin (xpos != xipos!)
        offset_xml = (
            b"<mujoco><option timestep='.01' gravity='0 0 0'/><worldbody>"
            b"<body name='arm' pos='0.3 0 0.5'>"
            b"<joint name='sx' type='slide' axis='1 0 0'/>"
            b"<joint name='ry' type='hinge' axis='0 1 0'/>"
            b"<geom type='box' pos='0.4 0 0' size='0.1 0.05 0.05' mass='1.0'/>"
            b"</body></worldbody><actuator>"
            b"<motor name='mx' joint='sx' ctrlrange='-5 5'/>"
            b"<motor name='my' joint='ry' ctrlrange='-5 5'/>"
            b"</actuator></mujoco>"
        )
        s_off = _load_session(offset_xml)
        s_off.run(0, 60, dict(mode="direct", values=[1.5, 2.0], schedule=[]), 1)
        a_off = s_off.audit_counterfactual(dict(
            intervention=dict(body_id=1, scale=1.5),
            rules=[dict(kind="move", a=1, axis=1, value=0.2)],
            stride=1,
        ))
        # Confirm COM (xipos) genuinely differs from body origin (xpos), yet plot matches goal card bit-for-bit!
        xpos_end = np.asarray(a_off["runs"]["reactive"]["body_xpos_end_to_end"][-1])
        xipos_end = np.asarray(a_off["runs"]["reactive"]["body_com_xipos_end_to_end"][-1])
        self.assertGreater(float(np.linalg.norm(xpos_end - xipos_end)), 0.1)
        self.assertAlmostEqual(
            a_off["runs"]["reactive"]["goal"]["rows"][0]["value"],
            a_off["plot"]["reactive_q"][-1],
            places=12,
        )

    def test_25_feedback_handover_boundaries_seed21_seed0_and_save_reopen(self) -> None:
        import json

        hc_dir = SANDBOX / "examples" / "half_cheetah_sac"
        xml_bytes = (hc_dir / "half_cheetah.xml").read_bytes()
        spec = json.loads((hc_dir / "policy_spec.json").read_text(encoding="utf-8"))
        recipe = dict(mode="learned", policy_id=spec["policy_id"], weights_sha256=spec["weights_sha256"], frame_skip=5)
        rules = [dict(kind="move", a=1, axis=1, value=8.0)]

        # Part A: Default pose boundary identities (0 ms == full feedback, 50 ms == 0 ms, 2500 ms == fixed replay)
        s_def = _load_session(xml_bytes)
        s_def.run(0, 250, recipe, 2)
        a_0 = s_def.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.5), rules=rules, handover_tick=0, stride=5))
        a_5 = s_def.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.5), rules=rules, handover_tick=5, stride=5))
        a_250 = s_def.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.5), rules=rules, handover_tick=250, stride=5))
        self.assertAlmostEqual(a_0["runs"]["handover"]["goal"]["rows"][0]["value"], a_0["runs"]["reactive"]["goal"]["rows"][0]["value"], places=12)
        self.assertAlmostEqual(a_5["runs"]["handover"]["goal"]["rows"][0]["value"], a_0["runs"]["handover"]["goal"]["rows"][0]["value"], places=12)
        self.assertAlmostEqual(a_250["runs"]["handover"]["goal"]["rows"][0]["value"], a_250["runs"]["fixed_replay"]["goal"]["rows"][0]["value"], places=12)
        self.assertTrue(a_0["runs"]["handover"]["verification"]["ok"] and a_250["runs"]["handover"]["verification"]["ok"])
        # Misaligned handover tick (not on 5-tick decision boundary) MUST be rejected!
        with self.assertRaises(ValueError):
            s_def.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.5), rules=rules, handover_tick=7, stride=5))
        # Different handover ticks produce distinct audit_identity keys!
        self.assertNotEqual(a_0["audit_identity"]["key"], a_250["audit_identity"]["key"])

        # Part B: Reproducible Seed 21 (selected after inspection for visual clarity):
        # 750 ms PASS across 100/200/400 Hz (8.236 / 8.384 / 8.121 m), 1000 ms FAIL across 100/200/400 Hz (7.742 / 7.755 / 7.354 m)!
        s21 = _load_session(xml_bytes)
        s21.reset(-1, noise_seed=21)
        s21.run(0, 250, recipe, 2)
        st21_750 = s21.audit_stability(dict(intervention=dict(body_id=1, scale=1.5), rules=rules, handover_tick=75))
        self.assertEqual(st21_750["status"], "STABLE")
        self.assertTrue(st21_750["all_replays_ok"])
        self.assertEqual([r["handover_rematched"]["ok"] for r in st21_750["settings"]], [True, True, True])
        vals_750 = [r["handover_rematched"]["primary_value"] for r in st21_750["settings"]]
        self.assertAlmostEqual(vals_750[0], 8.2362, places=3)
        self.assertAlmostEqual(vals_750[1], 8.3845, places=3)
        self.assertAlmostEqual(vals_750[2], 8.1208, places=3)

        st21_1000 = s21.audit_stability(dict(intervention=dict(body_id=1, scale=1.5), rules=rules, handover_tick=100))
        self.assertEqual(st21_1000["status"], "STABLE")
        self.assertTrue(st21_1000["all_replays_ok"])
        self.assertEqual([r["handover_rematched"]["ok"] for r in st21_1000["settings"]], [False, False, False])
        vals_1000 = [r["handover_rematched"]["primary_value"] for r in st21_1000["settings"]]
        self.assertAlmostEqual(vals_1000[0], 7.7425, places=3)
        self.assertAlmostEqual(vals_1000[1], 7.7554, places=3)
        self.assertAlmostEqual(vals_1000[2], 7.3539, places=3)

        # Handover sweep on Seed 21 verifies all replays and matches 750 ms / 1000 ms endpoints
        sw21 = s21.audit_handover_sweep(dict(intervention=dict(body_id=1, scale=1.5), rules=rules))
        self.assertTrue(all(r["replay_ok"] for r in sw21["rows"]))
        by_ms = {int(round(r["handover_ms"])): r for r in sw21["rows"]}
        self.assertTrue(by_ms[750]["goal_ok"])
        self.assertFalse(by_ms[1000]["goal_ok"])

        # Save & reopen Seed 21 with active handover_tick=75 preserves noise_seed, policy provenance, and exact replay!
        a21_750 = s21.audit_counterfactual(dict(intervention=dict(body_id=1, scale=1.5), rules=rules, handover_tick=75, stride=5))
        tr21 = s21.dispatch(dict(op="trace"))
        self.assertEqual(tr21["noise_seed"], 21)
        self.assertEqual(tr21["audit"]["handover_tick"], 75)
        self.assertEqual(a21_750["audit_identity"]["key"], st21_750["audit_identity"]["key"])
        re21 = _load_session(xml_bytes)
        re21.reset(-1, noise_seed=tr21["noise_seed"])
        re21.run(0, len(tr21["ctrl"]), dict(mode="direct", values=tr21["ctrl"][0],
                 schedule=[dict(tick=t, values=v) for t, v in enumerate(tr21["ctrl"])]), 4)
        rest21 = re21.restore_policy(dict(
            controller_recipe=tr21["controller_recipe"],
            policy_provenance=tr21["policy_provenance"],
        ))["policy_provenance"]
        self.assertTrue(rest21["verified"])

        # Part C: Reproducible Seed 0 at 750 ms is rate-sensitive -> MUST report SENSITIVE!
        s0 = _load_session(xml_bytes)
        s0.reset(-1, noise_seed=0)
        s0.run(0, 250, recipe, 2)
        st0_750 = s0.audit_stability(dict(intervention=dict(body_id=1, scale=1.5), rules=rules, handover_tick=75))
        self.assertEqual(st0_750["status"], "SENSITIVE")
        self.assertFalse(st0_750["handover_rematched_stable"])
        self.assertEqual([r["handover_rematched"]["ok"] for r in st0_750["settings"]], [False, True, True])
        self.assertTrue(any("Handover" in w for w in st0_750["warnings"]))

    def test_26_external_feedforward_agent_custom_channels_rejection_and_portable_reopen(self):
        """Independently supplied external feedforward MLP with its own model & custom trigonometric channels:
        loads without repo edits, rejects wrong channels/clocks/hashes explicitly, audits cleanly, and reopens standalone.
        """
        import base64
        import json
        from hidden.learned_policy import (
            clear_external_policy_store,
            discover_bundled_policies,
            list_available_policies,
        )

        ext_dir = Path(__file__).resolve().parents[2] / "examples" / "external_agents" / "cartpole_mlp"
        xml_bytes = (ext_dir / "cart_pole.xml").read_bytes()
        bundle = json.loads((ext_dir / "cart_pole_mlp.aipolicy.json").read_text(encoding="utf-8"))
        bad_bundle = json.loads((ext_dir / "cart_pole_wrong_channel.aipolicy.json").read_text(encoding="utf-8"))

        # 1. Must NOT be auto-discovered in bundled repository policies!
        self.assertNotIn(bundle["policy_id"], discover_bundled_policies())
        clear_external_policy_store()
        s = _load_session(xml_bytes)
        self.assertEqual(list_available_policies(s.m, external_policies=s.external_policies), [])

        # 2. Explicit incompatibility diagnostics: swapped joint channel, missing channel, wrong actuator, wrong clock, bad SHA-256
        rej_swap = s.load_policy(dict(policy=bad_bundle))
        self.assertFalse(rej_swap["ok"])
        self.assertFalse(rej_swap["compatible"])
        self.assertIn("hinge", rej_swap["error"])
        self.assertIn("slider", rej_swap["error"])

        bad_missing_ch = json.loads(json.dumps(bundle))
        bad_missing_ch["observation"]["channels"][1]["joint"] = "nonexistent_joint"
        rej_ch = s.load_policy(dict(policy=bad_missing_ch))
        self.assertFalse(rej_ch["ok"])
        self.assertIn("nonexistent_joint", rej_ch["error"])

        bad_act = json.loads(json.dumps(bundle))
        bad_act["model_contract"]["actuators"][0]["name"] = "wrong_motor"
        rej_act = s.load_policy(dict(policy=bad_act))
        self.assertFalse(rej_act["ok"])
        self.assertIn("wrong_motor", rej_act["error"])

        bad_clock = json.loads(json.dumps(bundle))
        bad_clock["action"]["control_period_s"] = 0.015
        rej_clk = s.load_policy(dict(policy=bad_clock))
        self.assertFalse(rej_clk["ok"])
        self.assertIn("control period", rej_clk["error"])

        bad_sha = json.loads(json.dumps(bundle))
        bad_sha["weights_sha256"] = "0" * 64
        rej_sha = s.load_policy(dict(policy=bad_sha))
        self.assertFalse(rej_sha["ok"])
        self.assertIn("SHA-256", rej_sha["error"])

        # After all rejected uploads, available_policies must remain empty!
        self.assertEqual(list_available_policies(s.m, external_policies=s.external_policies), [])

        # 3. Load valid external feedforward policy (zero repo edits) & run audit + handover + stability!
        ok_res = s.load_policy(dict(policy=bundle))
        self.assertTrue(ok_res["ok"], ok_res.get("error"))
        self.assertEqual(ok_res["policy"]["source_kind"], "external")
        self.assertEqual(ok_res["policy"]["control_hz"], 50.0)
        self.assertEqual(ok_res["policy"]["obs_dim"], 5)

        s.reset(0)  # Tilted start
        recipe = dict(mode="learned", policy_id=bundle["policy_id"], weights_sha256=bundle["weights_sha256"], frame_skip=2)
        run_res = s.run(0, 250, recipe, 5)
        self.assertTrue(run_res["verification"]["ok"])

        rules = [
            {"kind": "move", "a": 1, "axis": 1, "value": 0.45},
            {"kind": "height", "a": 3, "value": 0.75, "sign": 1, "always": True},
        ]
        aud = s.audit_counterfactual(dict(intervention=dict(body_id=1, scale=2.0), stride=5, rules=rules))
        self.assertTrue(aud["runs"]["original"]["goal"]["ok"])
        self.assertFalse(aud["runs"]["fixed_replay"]["goal"]["ok"])
        self.assertTrue(aud["runs"]["reactive"]["goal"]["ok"])
        self.assertEqual(aud["divergence"]["first_control_tick_vs_original"], 2)

        ah_pass = s.audit_counterfactual(dict(intervention=dict(body_id=1, scale=2.0), stride=5, rules=rules, handover_tick=40))
        ah_fail = s.audit_counterfactual(dict(intervention=dict(body_id=1, scale=2.0), stride=5, rules=rules, handover_tick=80))
        self.assertTrue(ah_pass["runs"]["handover"]["goal"]["ok"])
        self.assertFalse(ah_fail["runs"]["handover"]["goal"]["ok"])

        stab = s.audit_stability(dict(intervention=dict(body_id=1, scale=2.0), rules=rules))
        self.assertEqual(stab["status"], "STABLE")
        self.assertEqual(stab["agreement_count"], 3)

        # 4. Export trace (with embedded external_policy), WIPE external policy store, reopen in a fresh Session!
        tr = s.dispatch(dict(op="trace"))
        self.assertIn("external_policy", tr)
        self.assertEqual(tr["external_policy"]["spec"]["policy_id"], bundle["policy_id"])
        clear_external_policy_store()

        import base64
        s_re = Session(dict(
            root="cart_pole.xml",
            files=[dict(name="cart_pole.xml", data=base64.b64encode(xml_bytes).decode("ascii"))],
            external_policy=tr["external_policy"],
        ))
        s_re.reset(tr["key"])
        ctrl_log = tr["ctrl"]
        s_re.run(0, len(ctrl_log), dict(mode="direct", values=ctrl_log[0], schedule=[dict(tick=k, values=u) for k, u in enumerate(ctrl_log)]), 5)
        rest = s_re.restore_policy(dict(
            controller_recipe=tr["controller_recipe"],
            policy_provenance=tr["policy_provenance"],
            external_policy=tr["external_policy"],
        ))
        self.assertTrue(rest["policy_provenance"]["verified"], rest["policy_provenance"].get("reason"))
        self.assertEqual(rest["policy_provenance"]["recording_consistency"], "trajectory_consistent")
        aud_re = s_re.audit_counterfactual(dict(intervention=dict(body_id=1, scale=2.0), stride=5, rules=rules))
        self.assertTrue(aud_re["runs"]["original"]["goal"]["ok"])
        self.assertFalse(aud_re["runs"]["fixed_replay"]["goal"]["ok"])
        self.assertTrue(aud_re["runs"]["reactive"]["goal"]["ok"])

        # 5. Tampering with weights_sha256 in the saved external_policy MUST downgrade cleanly to Replay-only!
        clear_external_policy_store()
        tampered_ext = json.loads(json.dumps(tr["external_policy"]))
        tampered_ext["spec"]["weights_sha256"] = "f" * 64
        s_bad = Session(dict(
            root="cart_pole.xml",
            files=[dict(name="cart_pole.xml", data=base64.b64encode(xml_bytes).decode("ascii"))],
            external_policy=tampered_ext,
        ))
        s_bad.reset(tr["key"])
        s_bad.run(0, len(ctrl_log), dict(mode="direct", values=ctrl_log[0], schedule=[dict(tick=k, values=u) for k, u in enumerate(ctrl_log)]), 5)
        rest_bad = s_bad.restore_policy(dict(
            controller_recipe=tr["controller_recipe"],
            policy_provenance=tr["policy_provenance"],
            external_policy=tampered_ext,
        ))
        self.assertFalse(rest_bad["policy_provenance"]["verified"])
        self.assertIn("SHA-256", rest_bad["policy_provenance"]["reason"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
