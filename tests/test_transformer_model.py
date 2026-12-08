import unittest
import numpy as np
import torch

from afterimage import contamination as c
from afterimage import matched_history as mh
from afterimage import dark_reemergence as dr
from afterimage.model import WorldModel, sequence_losses

SHAPE = (32, 48)


def tiny_transformer(*, source_tags=False):
    torch.manual_seed(0)
    return WorldModel(
        SHAPE, 8, 16, 8, kind="transformer", observation_head="layernorm",
        context_window=16, source_tags=source_tags, transformer_layers=2, transformer_heads=4,
    ).eval()


class TransformerWorldModelTests(unittest.TestCase):
    def test_source_tags_mark_observed_vs_imagined_tokens(self):
        obs = torch.zeros(1, 3, *SHAPE)
        act = torch.tensor([0], dtype=torch.long)
        for tagged, expected_first in ((False, 0.0), (True, 1.0)):
            m = tiny_transformer(source_tags=tagged)
            st = m.initial(obs)
            st = m.condition(obs, st)
            self.assertTrue(st.observed)
            st = m.transition(st, act)
            self.assertFalse(st.observed)
            self.assertEqual(st.context.shape, (1, 1, 8 + 5 + 1))
            self.assertAlmostEqual(float(st.context[0, 0, -1]), expected_first)
            # Second step without condition() is imagined -> flag always 0.0
            st = m.transition(st, act)
            self.assertEqual(st.context.shape, (1, 2, 8 + 5 + 1))
            self.assertAlmostEqual(float(st.context[0, 1, -1]), 0.0)

    def test_sequence_losses_with_blind_gap_and_recontact_is_deterministic(self):
        torch.use_deterministic_algorithms(True)
        try:
            m = tiny_transformer(source_tags=True).train()
            frames = torch.randint(0, 256, (2, 9, *SHAPE, 3), dtype=torch.uint8)
            actions = torch.randint(0, 5, (2, 8), dtype=torch.long)
            rec, pred = sequence_losses(m, frames, actions, blind_steps=4, recontact_steps=2)
            loss = 0.5 * rec + pred
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            # Verify frames inside the blind gap (t=3,4,5,6) are never conditioned on:
            # perturb frames[:, 3:7] and check that reconstruction loss (only on t=0,1,2,7) is unchanged
            m.eval()
            with torch.inference_mode():
                r1, _ = sequence_losses(m, frames, actions, blind_steps=4, recontact_steps=2)
                frames2 = frames.clone()
                frames2[:, 3:7] = 255 - frames2[:, 3:7]
                r2, _ = sequence_losses(m, frames2, actions, blind_steps=4, recontact_steps=2)
            self.assertAlmostEqual(float(r1), float(r2), places=6)
        finally:
            torch.use_deterministic_algorithms(False)

    def test_sequence_losses_redark_schedule_never_conditions_on_blind_or_redark_frames(self):
        m = tiny_transformer(source_tags=True).eval()
        frames = torch.randint(0, 256, (2, 9, *SHAPE, 3), dtype=torch.uint8)
        actions = torch.randint(0, 5, (2, 8), dtype=torch.long)
        with torch.inference_mode():
            # blind_steps=3, recontact_steps=1, redark_steps=2 on count=9 -> obs at {0,1,5}, blind at {2,3,4,6,7}
            r1, _ = sequence_losses(m, frames, actions, blind_steps=3, recontact_steps=1, redark_steps=2)
            frames2 = frames.clone()
            for idx in (2, 3, 4, 6, 7):
                frames2[:, idx] = 255 - frames2[:, idx]
            r2, _ = sequence_losses(m, frames2, actions, blind_steps=3, recontact_steps=1, redark_steps=2)
            self.assertAlmostEqual(float(r1), float(r2), places=6)
            # Perturbing recontact frame t=5 MUST change reconstruction loss
            frames3 = frames.clone()
            frames3[:, 5] = 255 - frames3[:, 5]
            r3, _ = sequence_losses(m, frames3, actions, blind_steps=3, recontact_steps=1, redark_steps=2)
            self.assertNotAlmostEqual(float(r1), float(r3), places=4)

    def test_transformer_runs_in_contamination_matched_history_and_dark_reemergence(self):
        m = tiny_transformer(source_tags=False)
        rows, _, _ = c.assay(m, n_probe=10, n_worlds=4, blind=3, shape=SHAPE, dev_base=1_930_000)
        self.assertEqual(len(rows), 16)
        self.assertTrue(all(r["same_real_inputs"] for r in rows))

        mrows, _ = mh.run_matched_assay(
            m, n_probe=10, n_calib=10, n_worlds=4, blind=3, shape=SHAPE, dev_base=1_930_000
        )
        self.assertTrue(all(r["same_real_inputs"] for r in mrows))

        drows, _ = dr.run_dark_assay(
            m, n_probe=10, n_calib=10, n_worlds=3, blind=3, shape=SHAPE,
            dev_base=1_940_000, horizons=(0, 1, 4), off_horizons=(0, 4),
        )
        self.assertTrue(all(r["same_real_inputs"] for r in drows))

    def test_epistemic_l0_gate_blocks_pre_recontact_in_layer0_only_and_trains_deterministically(self):
        torch.manual_seed(11)
        m = WorldModel(
            shape=SHAPE, latent=8, hidden=16, channels=8,
            kind="transformer", observation_head="layernorm",
            context_window=12, source_tags=True,
            transformer_layers=2, transformer_heads=4,
            epistemic_l0_gate=True,
        ).eval()
        frames = torch.randint(0, 256, (2, 9, *SHAPE, 3), dtype=torch.uint8)
        actions = torch.randint(0, 5, (2, 8), dtype=torch.long)
        with torch.inference_mode():
            r1, p1 = sequence_losses(m, frames, actions, blind_steps=3, recontact_steps=1, redark_steps=2)
            r2, p2 = sequence_losses(m, frames, actions, blind_steps=3, recontact_steps=1, redark_steps=2)
            self.assertAlmostEqual(float(r1), float(r2), places=6)
            self.assertAlmostEqual(float(p1), float(p2), places=6)
            # Verify mask triggers cleanly at post-gap recontact and does NOT trigger before gap
            from afterimage.model import _epistemic_l0_mask
            self.assertIsNone(_epistemic_l0_mask(torch.tensor([True, True, False, False])))
            msk = _epistemic_l0_mask(torch.tensor([True, True, False, False, True, False]))
            self.assertIsNotNone(msk)
            # Queries 0..3 unmasked; queries 4..5 mask keys 0..3 and keep 4..5
            self.assertFalse(bool(msk[:4].any()))
            self.assertTrue(bool(msk[4:, :4].all()))
            self.assertFalse(bool(msk[4:, 4:].any()))

    def test_transformer_matched_edit_preserves_observed_context_tokens_and_matches_sham_norm(self):
        m = tiny_transformer(source_tags=True)
        direction = mh.fit_wall_direction(m, range(900_000, 900_012), blind=4, shape=SHAPE)
        ag, *_ = mh._run_prefix(m, 1_930_000, 1_930_000, blind=4, shape=SHAPE)
        states, _ = mh.build_arm_states(ag.state, direction, world_seed=1_930_000, edit_scale=1.0)
        base_ctx = states["base"].context[0].numpy()
        # Verify exact 5-token observed boundary matches source-tag column (4 obs actions + 1st blind transition from obs_4)
        self.assertEqual(mh.OBSERVED_PREFIX_TOKENS, 5)
        np.testing.assert_array_equal(base_ctx[:mh.OBSERVED_PREFIX_TOKENS, -1], np.ones(mh.OBSERVED_PREFIX_TOKENS))
        np.testing.assert_array_equal(base_ctx[mh.OBSERVED_PREFIX_TOKENS:, -1], np.zeros(base_ctx.shape[0] - mh.OBSERVED_PREFIX_TOKENS))
        for arm in ("wall", "no_wall", "sham_pos", "sham_neg"):
            ctx = states[arm].context[0].numpy()
            # All 5 observed prefix tokens (0..4) must be bit-identical
            np.testing.assert_array_equal(ctx[:mh.OBSERVED_PREFIX_TOKENS], base_ctx[:mh.OBSERVED_PREFIX_TOKENS])
            # Action & source-tag columns of purely imagined tokens (5..end) must also be untouched
            np.testing.assert_array_equal(ctx[mh.OBSERVED_PREFIX_TOKENS:, 8:], base_ctx[mh.OBSERVED_PREFIX_TOKENS:, 8:])
        # Purely imagined context token norms match between wall and sham_pos
        for idx in range(mh.OBSERVED_PREFIX_TOKENS, base_ctx.shape[0]):
            nw = np.linalg.norm(states["wall"].context[0, idx, :8].numpy() - base_ctx[idx, :8])
            ns = np.linalg.norm(states["sham_pos"].context[0, idx, :8].numpy() - base_ctx[idx, :8])
            self.assertAlmostEqual(float(nw), float(ns), places=5)


if __name__ == "__main__":
    unittest.main()
