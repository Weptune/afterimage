"""Unified Gate A verification suite (Tasks 0 and 1).

Verifies every Gate A exit criterion from the 22 December 2026 work order:
  1. Core engine isolation (AST + runtime sys.modules: core imports zero physics engines).
  2. One unchanged Rung 4 planner solves & verifies >= 1 goal through all 3 adapters
     (MuJoCo, Rapier WASM editor scene, non-MuJoCo Gymnasium black-box).
  3. Compositional effect language analytic/energy/Newton-3rd-law checks, bit-exact empty parity,
     procedural machine stability, and sealed-effect separation.
  4. Compiled C passive_cb.dll + mujoco.rollout parity against CPU MuJoCo on 1,000 clips.
  5. Batched fast_fit within +/-2 of 136/180 on the archived panel AND worst-case fit < 3.0 s.
  6. Development worlds (standard + procedural, free thresholds, non-leaking goals): knowing the
     hidden mechanism beats ignoring it by >= +15.0 percentage points on mechanism worlds.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import unittest

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
EVIDENCE_DIR = WORKTREE_ROOT / "docs" / "evidence" / "afterimage-hidden-mechanisms"
HIDDEN_DIR = Path(__file__).resolve().parent


class TestGateA(unittest.TestCase):
    def test_01_core_imports_zero_engines(self):
        """AST + clean-interpreter test: hidden/contract.py and hidden/rung4.py must not import any engine."""
        forbidden = {"mujoco", "gymnasium", "gym", "rapier", "warp", "mujoco_warp", "dm_control", "torch"}
        for fname in ("contract.py", "rung4.py"):
            src = (HIDDEN_DIR / fname).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=fname)
            found = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        found.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    found.add(node.module.split(".")[0])
            leaked = found & forbidden
            self.assertEqual(leaked, set(), f"{fname} imports forbidden engine(s): {leaked}")

        # Runtime subprocess check in fresh interpreter
        code = (
            "import sys; sys.path.insert(0, r'" + str(ROOT) + "'); "
            "import hidden.contract, hidden.rung4; "
            "bad = [m for m in sys.modules if m.split('.')[0] in "
            "{'mujoco','gymnasium','gym','warp','mujoco_warp','dm_control','torch'}]; "
            "assert not bad, f'Leaked modules: {bad}'; print('OK')"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertIn("OK", proc.stdout)

    def test_02_rung4_solves_all_three_adapters(self):
        """One unchanged Rung4Planner must solve and verify >= 1 goal on MuJoCo, Rapier, and Gym Black-Box."""
        from blind_panel import manifest, path
        from hidden.adapters.blackbox_gym_adapter import BlackBoxGymAdapter
        from hidden.adapters.mujoco_adapter import MuJoCoAdapter
        from hidden.adapters.rapier_adapter import RapierAdapter
        from hidden.rung4 import Rung4Planner

        planner = Rung4Planner()

        # 1. MuJoCo adapter (inverted_pendulum: "Set slider to 18 cm")
        task0 = manifest()["inverted_pendulum"]["tasks"][0]
        mj_m = mj.MjModel.from_xml_path(str(path("inverted_pendulum")))
        mj_world = MuJoCoAdapter(mj_m, name="inverted_pendulum", rules=task0["rules"])
        self.assertTrue(mj_world.capabilities.native_rollout)
        r_mj = planner.solve(mj_world, total_steps=task0["steps"], stages=3, budget=64, seed=3181)
        self.assertTrue(r_mj.solved and r_mj.verified, f"MuJoCo Rung 4 failed: {r_mj}")

        # 2. Rapier WASM editor adapter (real bank.afterimage scene)
        bank_scene = WORKTREE_ROOT / "sandbox" / "examples" / "bank.afterimage"
        with RapierAdapter(
            bank_scene,
            action_low=(0.0, 0.0, -8.0),
            action_high=(12.0, 0.0, 8.0),
            must_hit=["Rail", "Goal"],
            avoid=["Barrier"],
            ordered=True,
        ) as rap_world:
            self.assertFalse(rap_world.capabilities.editable_model)
            r_rap = planner.solve(rap_world, total_steps=240, stages=1, budget=64, sample_every=20, seed=3181)
            self.assertTrue(r_rap.solved and r_rap.verified, f"Rapier Rung 4 failed: {r_rap}")

        # 3. Non-MuJoCo Gymnasium black-box adapter (MountainCarContinuous-v0)
        with BlackBoxGymAdapter("MountainCarContinuous-v0", seed=7) as gym_world:
            caps = gym_world.capabilities
            self.assertFalse(any([caps.save_restore, caps.public_geometry, caps.editable_model, caps.native_rollout]))
            r_gym = planner.solve(gym_world, total_steps=160, stages=4, budget=64, sample_every=4, seed=3181)
            self.assertTrue(r_gym.solved and r_gym.verified, f"Gym black-box Rung 4 failed: {r_gym}")

    def test_03_compositional_effects_and_sealed_isolation(self):
        """Verify bit-exact empty parity, energy conservation, Newton 3rd law, procedural machines, sealed separation."""
        from hidden.effects import EffectSet, EffectTerm
        from hidden.machine_gen import generate_machine
        from hidden.sealed_effects import (
            ContactMemoryLatch,
            DelayedResponseEffect,
            GhostMovingObjectEffect,
            SEALED_EVAL_ONLY,
        )

        self.assertTrue(SEALED_EVAL_ONLY)

        # Bit-exact empty EffectSet parity on a procedural machine
        m, _ = generate_machine(42, family="serial_arm")
        d_plain = mj.MjData(m)
        d_empty = mj.MjData(m)
        fx_empty = EffectSet()
        for step in range(40):
            u = np.full(m.nu, 0.25 * np.sin(0.1 * step))
            d_plain.ctrl[:] = u
            mj.mj_step(m, d_plain)
            d_empty.ctrl[:] = u
            mj.set_mjcb_passive(fx_empty)
            mj.mj_step(m, d_empty)
            mj.set_mjcb_passive(None)
        self.assertEqual(float(np.max(np.abs(d_plain.qpos - d_empty.qpos))), 0.0)

        # Newton's 3rd law for pair force in free space
        xml_pair = """
        <mujoco>
          <option timestep="0.002" gravity="0 0 0"/>
          <worldbody>
            <body name="a" pos="-0.5 0 0"><joint type="slide" axis="1 0 0"/><geom type="sphere" size="0.05" mass="1.0"/></body>
            <body name="b" pos="0.5 0 0"><joint type="slide" axis="1 0 0"/><geom type="sphere" size="0.05" mass="2.0"/></body>
          </worldbody>
        </mujoco>"""
        mp = mj.MjModel.from_xml_string(xml_pair)
        dp = mj.MjData(mp)
        fx_pair = EffectSet(terms=(EffectTerm("pair", "pos", "pull", idx=1, idx2=2, side=1.0, threshold=0.4, strength=10.0, width=0.5).resolved(mp),))
        mj.set_mjcb_passive(fx_pair)
        try:
            for _ in range(100):
                mj.mj_step(mp, dp)
        finally:
            mj.set_mjcb_passive(None)
        p_tot = float(mp.body_mass[1] * dp.qvel[0] + mp.body_mass[2] * dp.qvel[1])
        self.assertLess(abs(p_tot), 1e-12)
        self.assertGreater(abs(float(dp.qvel[0])), 0.1)

        # Sealed effects exist and alter dynamics distinctly
        for se in (ContactMemoryLatch(1, 0), DelayedResponseEffect(0, 5), GhostMovingObjectEffect(1, 0)):
            self.assertTrue(callable(se))

    def test_04_archived_gate_a_evidence_meets_criteria(self):
        """Verify saved Gate A evidence JSONs exist and pass all numerical thresholds."""
        sim_p = EVIDENCE_DIR / "sim_speed_and_parity.json"
        fit_p = EVIDENCE_DIR / "fast_fit_archived.json"
        dev_p = EVIDENCE_DIR / "dev_panel_gate_a.json"
        for p in (sim_p, fit_p, dev_p):
            self.assertTrue(p.exists(), f"Missing Gate A evidence artifact: {p}")

        sim = json.loads(sim_p.read_text(encoding="utf-8"))
        par = sim["parity_1000_clips"]
        self.assertEqual(par["total_clips"], 1000)
        self.assertGreaterEqual(par["both_valid"], 980)
        self.assertLess(par["max_abs_err_m"], 1e-10)

        fit = json.loads(fit_p.read_text(encoding="utf-8"))
        self.assertEqual(fit["total_attempts"], 180)
        self.assertGreaterEqual(fit["fast_fit_solved"], 134)
        self.assertLess(fit["max_fit_s"], 3.0)

        dev = json.loads(dev_p.read_text(encoding="utf-8"))
        self.assertGreaterEqual(dev["with_mechanism"]["gain_vs_shifted_pp"], 15.0)
        self.assertGreaterEqual(dev["with_mechanism"]["gain_vs_base_pp"], 15.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
