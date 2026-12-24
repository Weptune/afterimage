"""Policy files and recorded runs: what the audit calls Original must be the run that was recorded,
and a policy file is either read exactly or refused with the field named."""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hidden import learned_policy as lp
from worker import Session

EXT = ROOT.parent / "examples/external_agents/cartpole_mlp"
XML = (EXT / "cart_pole.xml").read_text(encoding="utf-8")
BUNDLE = json.loads((EXT / "cart_pole_mlp.aipolicy.json").read_text(encoding="utf-8"))
MASS = dict(body_id=1, scale=1.0)


def session(xml=XML, **extra):
    data = base64.b64encode(xml.encode()).decode()
    return Session(dict(root="m.xml", files=[dict(name="m.xml", data=data)], **extra))


def npz(**arrays):
    out = io.BytesIO()
    np.savez(out, **arrays)
    return out.getvalue()


def bundle(raw=None, **changes):
    b = copy.deepcopy(BUNDLE)
    for k, v in changes.items():
        if v is None:
            b.pop(k, None)
        else:
            b[k] = v
    if raw is not None:
        b["weights_npz_b64"] = base64.b64encode(raw).decode()
        b["weights_sha256"] = hashlib.sha256(raw).hexdigest()
    return b


def recipe(b):
    return dict(mode="learned", policy_id=b["policy_id"], weights_sha256=b["weights_sha256"])


def linear(channel, gain, bias, period):
    raw = npz(w0=np.array([[gain]], "f4"), b0=np.array([bias], "f4"))
    return bundle(
        raw,
        observation=dict(kind="channels", dim=1, channels=[channel]),
        action=dict(dim=1, control_period_s=period, squash="none", low=[-1], high=[1]),
        runtime={},
    )


def height(period):
    return linear(dict(source="body_xpos", body="tip", axis=2), 8.0, -6.0, period)


def reopen(trace, xml=XML):
    s = session(xml, **({"external_policy": trace["external_policy"]} if "external_policy" in trace else {}))
    s.reset(trace["key"])
    s.run(0, len(trace["ctrl"]), dict(mode="direct", values=trace["ctrl"][0],
          schedule=[dict(tick=t, values=u) for t, u in enumerate(trace["ctrl"])]), 1)
    out = s.restore_policy({k: trace[k] for k in ("controller_recipe", "policy_provenance", "external_policy") if k in trace})
    return s, out["policy_provenance"]


class RecordedRun(unittest.TestCase):
    def setUp(self):
        lp.clear_external_policy_store()

    def check_same_run(self, b, xml=XML):
        s = session(xml)
        self.assertTrue(s.load_policy(dict(policy=b))["ok"])
        s.reset(0)
        end = s.run(0, 50, recipe(b), 1)["frames"][-1]["qpos"]
        a = s.audit_counterfactual(dict(intervention=MASS, stride=10))
        np.testing.assert_allclose(a["runs"]["original"]["final_qpos"], end, atol=1e-9)
        return s

    def test_position_policy_sees_the_current_position(self):
        for period in (.02, .1, .5):
            with self.subTest(period=period):
                b = height(period)
                s = self.check_same_run(b)
                d = mj.MjData(s.m)
                mj.mj_resetDataKeyframe(s.m, d, 0)
                mj.mj_forward(s.m, d)
                z = float(d.body("tip").xpos[2])
                self.assertAlmostEqual(float(s.controls[0][0]), float(np.clip(8 * z - 6, -1, 1)), places=6)
                # Decisions later in the run use the position of that step too.
                skip = round(period / s.m.opt.timestep)
                for t in range(skip, 50, skip):
                    z = s.frames[t]["poses"][s.m.body("tip").id][2]
                    self.assertAlmostEqual(float(s.controls[t][0]), float(np.clip(8 * z - 6, -1, 1)), places=6)
                self.assertTrue(reopen(s.dispatch(dict(op="trace")))[1]["verified"])

    def test_sensor_policy_sees_the_current_sensor(self):
        xml = XML.replace("</mujoco>", '<sensor><framepos name="tip_at" objtype="xbody" objname="tip"/></sensor></mujoco>')
        b = linear(dict(source="sensor", sensor="tip_at", index=2), 8.0, -6.0, .02)
        s = self.check_same_run(b, xml)
        for t in range(0, 50, 2):
            z = s.frames[t]["sensors"][2]
            self.assertAlmostEqual(float(s.controls[t][0]), float(np.clip(8 * z - 6, -1, 1)), places=6)

    def test_audit_refuses_when_original_is_not_the_recording(self):
        b = bundle()
        s = session()
        s.load_policy(dict(policy=b))
        s.reset(0)
        s.run(0, 50, recipe(b), 5)
        s.controls[10] = s.controls[10] + .25
        for call, q in ((s.audit_counterfactual, dict(intervention=MASS)),
                        (s.audit_sweep, dict(body_id=1, scales=[1.0])),
                        (s.audit_handover_sweep, dict(intervention=MASS)),
                        (s.audit_stability, dict(intervention=MASS))):
            with self.subTest(call=call.__name__), self.assertRaisesRegex(ValueError, "could not reproduce the recorded run"):
                call(q)

    def test_run_saved_before_the_fix_replays_but_is_not_audited(self):
        b = height(.1)
        s = session()
        s.load_policy(dict(policy=b))
        s.reset(0)
        s.run(0, 50, recipe(b), 1)
        old = json.loads(json.dumps(s.dispatch(dict(op="trace"))))
        # The old build started from zeros and then used positions one step late.
        d = mj.MjData(s.m)
        mj.mj_resetDataKeyframe(s.m, d, 0)
        old["ctrl"] = []
        for t in range(50):
            if t % 10 == 0:
                u = float(np.clip(8 * d.body("tip").xpos[2] - 6, -1, 1))
            d.ctrl[:] = u
            old["ctrl"].append([u])
            mj.mj_step(s.m, d)
        for r in (old["controller_recipe"], old["policy_provenance"]["recipe"]):
            r.pop("derived_inputs")
        s, prov = reopen(old)
        self.assertFalse(prov["verified"])
        self.assertIn("saved by an older version", prov["reason"])
        self.assertIn("Simulate again", prov["reason"])
        self.assertEqual(len(s.controls), 50)
        with self.assertRaisesRegex(ValueError, "saved by an older version"):
            s.audit_counterfactual(dict(intervention=MASS))


class PolicyIdentity(unittest.TestCase):
    """Two files can share an id and weights and still be different policies."""

    def setUp(self):
        lp.clear_external_policy_store()
        self.a = bundle()
        self.b = bundle(action=dict(self.a["action"], scale=[-1.0]))
        self.s = session()
        self.s.load_policy(dict(policy=self.a))
        self.s.reset(0)
        self.end = self.s.run(0, 100, recipe(self.a), 1)["frames"][-1]["qpos"]

    def test_loading_another_file_leaves_the_recorded_run_alone(self):
        self.assertTrue(self.s.load_policy(dict(policy=self.b))["ok"])
        got = self.s.audit_counterfactual(dict(intervention=MASS, stride=10))["runs"]["original"]["final_qpos"]
        np.testing.assert_allclose(got, self.end, atol=1e-9)
        trace = json.loads(json.dumps(self.s.dispatch(dict(op="trace"))))
        # A new run uses the file loaded last.
        self.s.reset(0)
        end = self.s.run(0, 100, recipe(self.b), 1)["frames"][-1]["qpos"]
        self.assertGreater(abs(end[0] - self.end[0]), .1)
        # The saved file carries the policy that made the run.
        self.assertNotIn("scale", trace["external_policy"]["spec"]["action"])
        lp.clear_external_policy_store()
        self.assertTrue(reopen(trace)[1]["verified"])

    def test_saved_run_with_another_file_is_refused(self):
        trace = json.loads(json.dumps(self.s.dispatch(dict(op="trace"))))
        lp.clear_external_policy_store()
        for old in (False, True):
            with self.subTest(saved_before_the_file_digest=old):
                t = copy.deepcopy(trace)
                t["external_policy"]["spec"]["action"]["scale"] = [1.0]
                if old:
                    t["controller_recipe"].pop("spec_sha256")
                prov = reopen(t)[1]
                self.assertFalse(prov["verified"])
                self.assertIn("another version of policy", prov["reason"])

    def test_older_saved_run_still_opens(self):
        trace = json.loads(json.dumps(self.s.dispatch(dict(op="trace"))))
        trace["controller_recipe"].pop("spec_sha256")
        lp.clear_external_policy_store()
        self.assertTrue(reopen(trace)[1]["verified"])

    def test_whole_number_floats_give_the_same_digest(self):
        self.assertEqual(lp._spec_sha256(dict(a=[1.0, .5])), lp._spec_sha256(dict(a=[1, .5])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
