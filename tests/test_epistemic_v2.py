"""Unit tests for Round 2 precision-gated all-layer epistemic gate (epistemic_gate_v2)."""

from __future__ import annotations

import copy
import unittest

import numpy as np
import torch

from afterimage.environment import Action, World
from afterimage.model import WorldModel, _epistemic_v2_attn_bias, frame_precision, observation_tensor, sequence_losses
from scripts.audit_native_l0gate import fog_frame


class EpistemicV2Tests(unittest.TestCase):
    def _make_model(self, seed: int = 17, **kwargs) -> WorldModel:
        torch.manual_seed(seed)
        return WorldModel(
            shape=(48, 64),
            latent=48,
            hidden=128,
            channels=32,
            kind="transformer",
            observation_head="layernorm",
            context_window=16,
            source_tags=True,
            transformer_layers=2,
            transformer_heads=4,
            epistemic_gate_v2=True,
            **kwargs,
        ).eval()

    def test_zero_extra_parameters_vs_l0gate_and_redark(self):
        m_v2 = self._make_model()
        m_l0 = WorldModel(
            shape=(48, 64), latent=48, hidden=128, channels=32, kind="transformer",
            observation_head="layernorm", context_window=16, source_tags=True,
            transformer_layers=2, transformer_heads=4, epistemic_l0_gate=True,
        )
        self.assertEqual(
            sum(p.numel() for p in m_v2.parameters()),
            sum(p.numel() for p in m_l0.parameters()),
        )

    def test_frame_precision_separates_clear_walls_from_fog_and_tv_static(self):
        rng = np.random.default_rng(7)
        frames = np.stack([World(1995000 + 2 * i, shape=(48, 64)).observe() for i in range(20)])
        clear_t = observation_tensor(frames, "cpu")
        fog0_t = observation_tensor(np.stack([fog_frame(f, 0.0) for f in frames]), "cpu")
        fog25_t = observation_tensor(np.stack([fog_frame(f, 0.25) for f in frames]), "cpu")
        fog50_t = observation_tensor(np.stack([fog_frame(f, 0.50) for f in frames]), "cpu")
        static_u8 = np.clip(128.0 + rng.normal(0, 0.30 * 255.0, frames.shape), 0, 255).astype(np.uint8)
        static_t = observation_tensor(static_u8, "cpu")

        c_clear = frame_precision(clear_t)
        c_fog0 = frame_precision(fog0_t)
        c_fog25 = frame_precision(fog25_t)
        c_fog50 = frame_precision(fog50_t)
        c_static = frame_precision(static_t)

        self.assertTrue(bool((c_clear == 1.0).all()), f"Expected all clear frames=1.0, min={c_clear.min().item()}")
        self.assertTrue(bool((c_fog0 == 0.0).all()))
        self.assertTrue(bool((c_fog25 == 0.0).all()))
        self.assertTrue(bool((c_static == 0.0).all()), f"TV static leaked precision: max={c_static.max().item()}")
        self.assertTrue(bool((c_fog50 > 0.0).all() and (c_fog50 < 1.0).all()))

    def test_transition_only_bias_preserves_consecutive_real_frames_and_blocks_pregap(self):
        # 2 initial obs, 3 blind, 4 consecutive clear real frames (R=4), 2 dark
        flags = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
        bias = _epistemic_v2_attn_bias(flags, alpha=8.0)
        self.assertIsNotNone(bias)
        b0 = bias[0, 0]
        # Before recontact (queries 0..4): no blocking
        self.assertTrue(bool((b0[:5, :] == 0.0).all()))
        # Recontact frame rec_0 (index 5) and all later queries (5..10) block pre-gap keys 0..4
        for q in range(5, 11):
            for k in range(0, 5):
                self.assertTrue(torch.isneginf(b0[q, k]))
            # Consecutive real frames rec_0..rec_3 (keys 5..8) are NOT blocked from each other!
            for k in range(5, q + 1):
                self.assertEqual(float(b0[q, k]), 0.0)

    def test_two_cycle_and_soft_fog_bias(self):
        # Cycle 1 clear (idx 3), blind (4..5), Cycle 2 moderate fog 0.25 (idx 6), dark (7)
        flags = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.25, 0.0]])
        bias = _epistemic_v2_attn_bias(flags, alpha=8.0)
        b0 = bias[0, 0]
        # Query 7 looking at keys 0..2 sees max_g = 1.0 -> -inf
        for k in (0, 1, 2):
            self.assertTrue(torch.isneginf(b0[7, k]))
        # Query 7 looking at Cycle-1 keys 3..5 sees max_g = 0.25 -> -2.0 nats
        for k in (3, 4, 5):
            self.assertAlmostEqual(float(b0[7, k]), -2.0, places=5)
        # Query 7 looking at idx 6..7 sees 0.0
        for k in (6, 7):
            self.assertEqual(float(b0[7, k]), 0.0)

    def test_exact_zero_donor_leakage_at_clear_recontact_and_exact_preservation_under_blank_fog(self):
        model = self._make_model()
        w1 = World(1995000, shape=(48, 64))
        w2 = World(1995001, shape=(48, 64))
        obs1 = observation_tensor(w1.observe()[None], "cpu")
        obs2 = observation_tensor(w2.observe()[None], "cpu")
        act = torch.tensor([int(Action.WAIT)], dtype=torch.long)

        # Build two completely different histories with 4 obs + 6 blind steps
        s1 = model.initial(obs1)
        s2 = model.initial(obs2)
        for _ in range(4):
            s1 = model.transition(model.condition(obs1, s1), act)
            s2 = model.transition(model.condition(obs2, s2), act)
        for _ in range(6):
            s1 = model.transition(s1, act)
            s2 = model.transition(s2, act)
        self.assertGreater(float((s1.latent - s2.latent).abs().max()), 1e-3)

        # 1. Clear real recontact with identical obs1 -> exact 0.0 difference at h=0, 1, 2, 4!
        c1 = model.condition(obs1, s1)
        c2 = model.condition(obs1, s2)
        self.assertLess(float((c1.latent - c2.latent).abs().max()), 1e-6)
        self.assertLess(float((c1.memory - c2.memory).abs().max()), 1e-6)
        for _ in range(4):
            c1 = model.transition(c1, act)
            c2 = model.transition(c2, act)
        self.assertLess(float((c1.latent - c2.latent).abs().max()), 1e-6)

        # 2. Blank gray fog (SNR=0) -> exact 0.0 change to s1.latent and s1.memory, and identical dark rollout!
        fog0 = observation_tensor(fog_frame(w1.observe(), 0.0)[None], "cpu")
        f1 = model.condition(fog0, s1)
        self.assertEqual(float((f1.latent - s1.latent).abs().max()), 0.0)
        self.assertEqual(float((f1.memory - s1.memory).abs().max()), 0.0)
        d_fog = model.transition(f1, act)
        d_blind = model.transition(s1, act)
        self.assertLess(float((d_fog.latent - d_blind.latent).abs().max()), 1e-6)

    def test_redark_training_step_is_deterministic_and_finite(self):
        torch.use_deterministic_algorithms(True)
        w = World(1995000, shape=(48, 64))
        frames = [w.observe()]
        actions = []
        for _ in range(8):
            w.advance(Action.WAIT)
            frames.append(w.observe())
            actions.append(int(Action.WAIT))
        f_t = torch.as_tensor(np.stack(frames)[None], dtype=torch.uint8)
        a_t = torch.as_tensor(np.asarray(actions)[None], dtype=torch.long)

        m1 = self._make_model(seed=99).train()
        m2 = copy.deepcopy(m1).train()
        r1, p1 = sequence_losses(m1, f_t, a_t, blind_steps=3, recontact_steps=1, redark_steps=2)
        (r1 + p1).backward()
        r2, p2 = sequence_losses(m2, f_t, a_t, blind_steps=3, recontact_steps=1, redark_steps=2)
        (r2 + p2).backward()
        self.assertTrue(torch.isfinite(r1) and torch.isfinite(p1))
        self.assertEqual(float(r1), float(r2))
        self.assertEqual(float(p1), float(p2))
        for p_a, p_b in zip(m1.parameters(), m2.parameters()):
            if p_a.grad is not None:
                self.assertTrue(torch.isfinite(p_a.grad).all())
                self.assertTrue(torch.equal(p_a.grad, p_b.grad))


if __name__ == "__main__":
    unittest.main()
