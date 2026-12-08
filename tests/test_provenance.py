"""Tests for inference-time Transformer KV provenance policies."""

import copy
import unittest

import torch

from afterimage import contamination as c
from afterimage import matched_history as mh
from afterimage.environment import Action
from afterimage.model import WorldModel
from afterimage.provenance import ProvenanceAgent, transformer_transition_masked


class ProvenancePolicyTests(unittest.TestCase):
    def _make_transformer(self, source_tags: bool = False) -> WorldModel:
        torch.manual_seed(42)
        m = WorldModel(
            shape=(48, 64), latent=16, hidden=32, channels=16,
            kind="transformer", observation_head="layernorm",
            context_window=16, source_tags=source_tags,
            transformer_layers=2, transformer_heads=4,
        )
        m.eval()
        return m

    def test_unmasked_matches_model_transition_exactly(self):
        m = self._make_transformer(source_tags=False)
        ag, ev, _, _, step0 = mh._run_prefix(m, seed=101, rng_seed=101, blind=6, shape=(48, 64))
        ag.see(c.Observation(ev.world.observe(), step0 + 1))
        act = torch.tensor([int(Action.WAIT)], dtype=torch.long)
        with torch.inference_mode():
            ref = m.transition(ag.state, act)
            got_none = transformer_transition_masked(m, ag.state, act, None)
            zeros = torch.zeros(ref.context.shape[1], dtype=torch.bool)
            got_zero = transformer_transition_masked(m, ag.state, act, zeros)
        self.assertTrue(torch.allclose(ref.memory, got_none.memory, atol=1e-6))
        self.assertTrue(torch.allclose(ref.latent, got_none.latent, atol=1e-6))
        self.assertTrue(torch.allclose(ref.context, got_none.context, atol=1e-6))
        self.assertTrue(torch.allclose(ref.memory, got_zero.memory, atol=1e-6))
        self.assertTrue(torch.allclose(ref.latent, got_zero.latent, atol=1e-6))

    def test_provenance_mask_blocks_stale_imagined_tokens_completely(self):
        m = self._make_transformer(source_tags=False)
        ag, ev, _, _, step0 = mh._run_prefix(m, seed=202, rng_seed=202, blind=6, shape=(48, 64))
        obs = c.Observation(ev.world.observe(), step0 + 1)

        pa_clean = ProvenanceAgent.from_blind_prefix(ag, policy="provenance_mask")
        pa_corrupt = ProvenanceAgent.from_blind_prefix(ag, policy="provenance_mask")
        # Corrupt ONLY the purely imagined KV tokens (indices 5..end), keeping memory and all 5 real observed tokens 0..4 identical.
        ctx_bad = pa_corrupt.state.context.clone()
        torch.manual_seed(999)
        ctx_bad[:, mh.OBSERVED_PREFIX_TOKENS:, :m.latent] += 5.0 * torch.randn_like(ctx_bad[:, mh.OBSERVED_PREFIX_TOKENS:, :m.latent])
        pa_corrupt.state = pa_corrupt.state._replace(context=ctx_bad)

        pa_clean.see(obs)
        pa_corrupt.see(obs)

        # Verify standard policy DOES leak the corruption, while provenance_mask blocks it to exact zero.
        std_clean = ProvenanceAgent.from_blind_prefix(ag, policy="standard")
        std_corrupt = ProvenanceAgent.from_blind_prefix(ag, policy="standard")
        std_corrupt.state = std_corrupt.state._replace(context=ctx_bad.clone())
        std_clean.see(obs)
        std_corrupt.see(obs)

        for step in range(1, 13):
            a = Action.WAIT if step % 2 else Action.LEFT
            pa_clean.imagine(a)
            pa_corrupt.imagine(a)
            std_clean.imagine(a)
            std_corrupt.imagine(a)
            max_diff_masked = float((pa_clean.state.latent - pa_corrupt.state.latent).abs().max().item())
            self.assertEqual(max_diff_masked, 0.0, f"Stale imagined tokens leaked at h={step}: {max_diff_masked}")
            if step == 1:
                max_diff_std = float((std_clean.state.latent - std_corrupt.state.latent).abs().max().item())
                self.assertGreater(max_diff_std, 1e-4, "Standard policy should be affected by KV corruption")

    def test_provenance_mask_preserves_pre_gap_observed_tokens_unlike_flush(self):
        m = self._make_transformer(source_tags=False)
        ag, ev, _, _, step0 = mh._run_prefix(m, seed=303, rng_seed=303, blind=6, shape=(48, 64))
        obs = c.Observation(ev.world.observe(), step0 + 1)

        ctx_obs_mod = ag.state.context.clone()
        torch.manual_seed(777)
        ctx_obs_mod[:, :c.OBSERVE_STEPS, :m.latent] += 2.0 * torch.randn_like(ctx_obs_mod[:, :c.OBSERVE_STEPS, :m.latent])

        # Under provenance_mask, modifying pre-gap OBSERVED tokens 0..3 MUST affect post-recontact state.
        pm_a = ProvenanceAgent.from_blind_prefix(ag, policy="provenance_mask")
        pm_b = ProvenanceAgent.from_blind_prefix(ag, policy="provenance_mask")
        pm_b.state = pm_b.state._replace(context=ctx_obs_mod.clone())
        pm_a.see(obs); pm_b.see(obs)
        pm_a.imagine(Action.WAIT); pm_b.imagine(Action.WAIT)
        self.assertGreater(float((pm_a.state.latent - pm_b.state.latent).abs().max().item()), 1e-4)

        # Under kv_flush and full_reset, modifying pre-gap OBSERVED tokens 0..3 has zero effect.
        for pol in ("kv_flush", "full_reset"):
            fa = ProvenanceAgent.from_blind_prefix(ag, policy=pol)
            fb = ProvenanceAgent.from_blind_prefix(ag, policy=pol)
            fb.state = fb.state._replace(context=ctx_obs_mod.clone())
            fa.see(obs); fb.see(obs)
            fa.imagine(Action.WAIT); fb.imagine(Action.WAIT)
            self.assertEqual(float((fa.state.latent - fb.state.latent).abs().max().item()), 0.0)

    def test_provenance_mask_aligns_exactly_with_source_tag_flags_across_gaps(self):
        m = self._make_transformer(source_tags=True)
        for blind in (2, 4, 8, 12):
            ag, _, _, _, _ = mh._run_prefix(m, seed=505, rng_seed=505, blind=blind, shape=(48, 64))
            pa = ProvenanceAgent.from_blind_prefix(ag, policy="provenance_mask")
            flags = [float(v) for v in ag.state.context[0, :, -1].tolist()]
            expected_imagined = [f == 0.0 for f in flags]
            self.assertEqual(flags.count(1.0), 5, f"Expected 5 observed tokens at blind={blind}")
            self.assertEqual(pa.ctx_imagined, expected_imagined, f"Provenance mask mismatch at blind={blind}")

    def test_l0_flush_masks_only_layer0_and_supports_4_layers(self):
        torch.manual_seed(99)
        m4 = WorldModel(
            shape=(48, 64), latent=16, hidden=32, channels=16,
            kind="transformer", observation_head="layernorm",
            context_window=16, source_tags=False,
            transformer_layers=4, transformer_heads=4,
        ).eval()
        ag, ev, _, _, step0 = mh._run_prefix(m4, seed=606, rng_seed=606, blind=6, shape=(48, 64))
        obs = c.Observation(ev.world.observe(), step0 + 1)

        pa_l0 = ProvenanceAgent.from_blind_prefix(ag, policy="l0_flush")
        pa_std = ProvenanceAgent.from_blind_prefix(ag, policy="standard")
        pa_l0.see(obs); pa_std.see(obs)
        self.assertTrue(all(pa_l0.ctx_stale))
        pa_l0.imagine(Action.WAIT); pa_std.imagine(Action.WAIT)
        # New recontact token is unmasked (False); pre-recontact tokens remain True
        self.assertFalse(pa_l0.ctx_stale[-1])
        self.assertTrue(all(pa_l0.ctx_stale[:-1]))
        # Output differs from standard (L0 was masked) and preserves full context length
        self.assertEqual(pa_l0.state.context.shape, pa_std.state.context.shape)
        self.assertGreater(float((pa_l0.state.latent - pa_std.state.latent).abs().max().item()), 1e-4)

    def test_full_reset_blocks_both_memory_and_context_carryover(self):
        m = self._make_transformer(source_tags=True)
        ag, ev, _, _, step0 = mh._run_prefix(m, seed=404, rng_seed=404, blind=6, shape=(48, 64))
        obs = c.Observation(ev.world.observe(), step0 + 1)

        fa = ProvenanceAgent.from_blind_prefix(ag, policy="full_reset")
        fb = ProvenanceAgent.from_blind_prefix(ag, policy="full_reset")
        fb.state = fb.state._replace(
            memory=torch.ones_like(fb.state.memory) * 0.9,
            context=torch.ones_like(fb.state.context) * 0.9,
        )
        fa.see(obs); fb.see(obs)
        self.assertEqual(float((fa.state.latent - fb.state.latent).abs().max().item()), 0.0)
        fa.imagine(Action.WAIT); fb.imagine(Action.WAIT)
        self.assertEqual(float((fa.state.latent - fb.state.latent).abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
