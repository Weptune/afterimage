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


if __name__ == "__main__":
    unittest.main()
