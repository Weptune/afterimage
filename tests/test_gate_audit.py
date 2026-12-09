"""Unit tests for native Layer-0 gate audit and natural recurrence helpers."""

import unittest

import numpy as np
import torch

from afterimage import contamination as c
from afterimage.environment import Action
from afterimage.model import WorldModel, _epistemic_l0_mask
from afterimage.provenance import ProvenanceAgent
from scripts.audit_native_l0gate import fog_frame
from scripts.natural_recurrence_assay import _action_flipped_under_same_truth


class GateAuditUnitTests(unittest.TestCase):
    def test_epistemic_l0_mask_r1_r4_and_two_cycle(self):
        # Pure observed prefix -> no blocking
        m_obs = _epistemic_l0_mask(torch.tensor([True, True, True, True]))
        self.assertIsNone(m_obs)

        # R=1 after blind gap: obs(2), blind(3), rec1(1), dark(2)
        flags_r1 = torch.tensor([True, True, False, False, False, True, False, False])
        m_r1 = _epistemic_l0_mask(flags_r1)
        self.assertIsNotNone(m_r1)
        # Query at rec1 (idx 5) and dark (idx 6, 7) block keys 0..4 (all pre-recontact tokens)
        for q in (5, 6, 7):
            self.assertEqual(m_r1[q].tolist(), [True, True, True, True, True, False, False, False])

        # R=4 consecutive real frames after blind gap: obs(2), blind(2), rec(4), dark(1)
        flags_r4 = torch.tensor([True, True, False, False, True, True, True, True, False])
        m_r4 = _epistemic_l0_mask(flags_r4)
        self.assertIsNotNone(m_r4)
        # Documented exact behavior: because seen_imag stays True, each subsequent real frame
        # advances last_rec, so at idx 7 (rec4) and idx 8 (dark1), keys 0..6 (including rec1..rec3!) are blocked in Layer 0.
        self.assertEqual(m_r4[7].tolist(), [True] * 7 + [False, False])
        self.assertEqual(m_r4[8].tolist(), [True] * 7 + [False, False])

        # Two cycles: obs(1), blind1(2), rec1(1), dark1(2), rec2(1), dark2(1)
        flags_2c = torch.tensor([True, False, False, True, False, False, True, False])
        m_2c = _epistemic_l0_mask(flags_2c)
        self.assertIsNotNone(m_2c)
        # During cycle 1 (idx 3, 4, 5), keys 0..2 blocked
        for q in (3, 4, 5):
            self.assertEqual(m_2c[q].tolist(), [True, True, True, False, False, False, False, False])
        # During cycle 2 (idx 6, 7), keys 0..5 blocked (rec2 is the new boundary)
        for q in (6, 7):
            self.assertEqual(m_2c[q].tolist(), [True] * 6 + [False, False])

    def test_direct_agent_matches_provenance_standard_bit_identically(self):
        torch.manual_seed(42)
        model = WorldModel(
            (48, 64), latent=16, hidden=32, channels=8,
            kind="transformer", observation_head="layernorm",
            context_window=16, source_tags=True, epistemic_l0_gate=True,
        )
        model.eval()
        rng = np.random.default_rng(7)
        frames = [rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8) for _ in range(6)]
        ag_raw = c.Agent(model, persistence=0.0)
        ag_wrap = ProvenanceAgent(c.Agent(model, persistence=0.0), policy="standard")

        # Observe 2, imagine 3, recontact 2, imagine 3
        for t in range(2):
            obs = c.Observation(frames[t], t)
            ag_raw.see(obs)
            ag_wrap.see(obs)
            ag_raw.imagine(Action.WAIT)
            ag_wrap.imagine(Action.WAIT)
        for _ in range(3):
            ag_raw.imagine(Action.LEFT)
            ag_wrap.imagine(Action.LEFT)
        for t in range(2, 4):
            obs = c.Observation(frames[t], t + 3)
            ag_raw.see(obs)
            ag_wrap.see(obs)
            ag_raw.imagine(Action.WAIT)
            ag_wrap.imagine(Action.WAIT)
        for _ in range(3):
            ag_raw.imagine(Action.WAIT)
            ag_wrap.imagine(Action.WAIT)

        self.assertEqual(float((ag_raw.state.memory - ag_wrap.state.memory).abs().max().item()), 0.0)
        self.assertEqual(float((ag_raw.state.latent - ag_wrap.state.latent).abs().max().item()), 0.0)
        self.assertEqual(float((ag_raw.state.context - ag_wrap.state.context).abs().max().item()), 0.0)

    def test_fog_frame_endpoints_and_action_flip_helper(self):
        img = np.full((8, 8, 3), 200, dtype=np.uint8)
        self.assertTrue(np.array_equal(fog_frame(img, 1.0), img))
        self.assertTrue(np.all(fog_frame(img, 0.0) == 128))
        mid = fog_frame(img, 0.5)
        self.assertTrue(np.all(mid == 164))

        # Truth=1 -> right action is RIGHT; t=1 RIGHT, t=2 RIGHT, t=3 FORWARD while wall still ahead -> flipped at t=3!
        trace = [
            {"t": 1, "action": int(Action.RIGHT), "wall_ahead_before": 1},
            {"t": 2, "action": int(Action.RIGHT), "wall_ahead_before": 1},
            {"t": 3, "action": int(Action.FORWARD), "wall_ahead_before": 1},
        ]
        self.assertEqual(_action_flipped_under_same_truth(trace, 1), (True, 3))
        # If wall cleared before turning to FORWARD, NOT an erroneous flip!
        trace_ok = [
            {"t": 1, "action": int(Action.RIGHT), "wall_ahead_before": 1},
            {"t": 2, "action": int(Action.FORWARD), "wall_ahead_before": 0},
        ]
        self.assertEqual(_action_flipped_under_same_truth(trace_ok, 1), (False, None))


if __name__ == "__main__":
    unittest.main()
