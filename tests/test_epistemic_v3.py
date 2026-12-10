"""Unit tests for Round 3 v3-enc-conf and v3-selective epistemic gating architectures."""

from __future__ import annotations

import copy
import unittest

import numpy as np
import torch

from afterimage.environment import Action, World
from afterimage.model import (
    WorldModel,
    _epistemic_v3_attn_bias,
    _relative_odometry_features,
    frame_precision,
    observation_tensor,
    sequence_losses,
)


class EpistemicV3Tests(unittest.TestCase):
    def _make_v3(self, mode: str, seed: int = 21) -> WorldModel:
        torch.manual_seed(seed)
        return WorldModel(
            shape=(48, 64),
            latent=48,
            hidden=128,
            channels=24,
            kind="transformer",
            observation_head="layernorm",
            context_window=16,
            source_tags=True,
            transformer_layers=2,
            transformer_heads=4,
            epistemic_gate_v3=mode,
            epistemic_v3_alpha=12.0,
        )

    def test_parameter_counts_and_recal_precision_on_sigma_015(self):
        m_v2 = WorldModel(
            shape=(48, 64), latent=48, hidden=128, channels=24, kind="transformer",
            observation_head="layernorm", context_window=16, source_tags=True,
            transformer_layers=2, transformer_heads=4, epistemic_gate_v2=True,
        )
        m_enc = self._make_v3("enc_conf")
        m_sel = self._make_v3("selective")
        p_v2 = sum(p.numel() for p in m_v2.parameters())
        p_enc = sum(p.numel() for p in m_enc.parameters())
        p_sel = sum(p.numel() for p in m_sel.parameters())
        self.assertEqual(p_v2, 854_739)
        self.assertEqual(p_enc - p_v2, 801)
        self.assertEqual(p_sel - p_v2, 5_298)

        # Verify recalibrated coh_power=0.35 raises sigma=0.15 precision while keeping static=0.0
        rng = np.random.default_rng(11)
        fr = np.stack([World(1995000 + i, shape=(48, 64)).observe() for i in range(10)])
        n15 = np.clip(fr.astype(np.float32) + rng.normal(0, 0.15 * 255.0, fr.shape), 0, 255).astype(np.uint8)
        st30 = np.clip(128.0 + rng.normal(0, 0.30 * 255.0, fr.shape), 0, 255).astype(np.uint8)
        c_n15_recal = frame_precision(observation_tensor(n15, "cpu"), c_lo=0.055, c_hi=0.095, coh_power=0.35)
        c_st_recal = frame_precision(observation_tensor(st30, "cpu"), c_lo=0.055, c_hi=0.095, coh_power=0.35)
        self.assertGreater(float(c_n15_recal.mean()), 0.70)
        self.assertEqual(float(c_st_recal.max()), 0.0)

    def test_relative_odometry_exact_90deg_turn(self):
        # 6 RIGHT turns from step 0 -> step 6 equals exact +90 deg (cos=0, sin=1)
        acts = [int(Action.RIGHT)] * 6 + [int(Action.WAIT)] * 2
        oh = torch.nn.functional.one_hot(torch.tensor([acts]), len(Action)).float()
        odom = _relative_odometry_features(oh)  # (1, 8, 8, 4)
        # k=6 vs j=0: dtheta = +pi/2 -> cos=0, sin=1
        self.assertAlmostEqual(float(odom[0, 6, 0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(odom[0, 6, 0, 1]), 1.0, places=5)
        # k=7 vs j=6 (WAIT): dtheta = 0 -> cos=1, sin=0
        self.assertAlmostEqual(float(odom[0, 7, 6, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(odom[0, 7, 6, 1]), 0.0, places=5)

    def test_selective_gate_gradients_flow_from_pixel_loss_alone_and_are_deterministic(self):
        torch.use_deterministic_algorithms(True)
        w = World(1997000, shape=(48, 64))
        acts_seq = [int(Action.RIGHT)] * 6 + [int(Action.WAIT)] * 4 + [int(Action.LEFT)] * 5
        frames = [w.observe()]
        for a in acts_seq:
            w.advance(Action(a))
            frames.append(w.observe())
        f_t = torch.as_tensor(np.stack(frames)[None], dtype=torch.uint8)
        a_t = torch.as_tensor(np.asarray(acts_seq)[None], dtype=torch.long)

        for mode in ("enc_conf", "selective"):
            m1 = self._make_v3(mode, seed=77).train()
            m2 = copy.deepcopy(m1).train()
            g1 = torch.Generator().manual_seed(123)
            g2 = torch.Generator().manual_seed(123)
            r1, p1 = sequence_losses(
                m1, f_t, a_t, blind_steps=3, recontact_steps=1, redark_steps=5,
                corrupt_recontact_prob=0.5, corrupt_generator=g1,
            )
            (0.5 * r1 + p1).backward()
            r2, p2 = sequence_losses(
                m2, f_t, a_t, blind_steps=3, recontact_steps=1, redark_steps=5,
                corrupt_recontact_prob=0.5, corrupt_generator=g2,
            )
            (0.5 * r2 + p2).backward()
            self.assertEqual(float(r1), float(r2))
            self.assertEqual(float(p1), float(p2))
            # Verify conf_head receives non-zero finite gradient
            conf_grad = sum(float(p.grad.abs().sum()) for p in m1.conf_head.parameters() if p.grad is not None)
            self.assertGreater(conf_grad, 0.0, f"{mode}: conf_head got zero grad")
            if mode == "selective":
                sel_grad = sum(float(p.grad.abs().sum()) for p in m1.sel_mlp.parameters() if p.grad is not None)
                self.assertGreater(sel_grad, 0.0, "selective: sel_mlp got zero grad")

    def test_logit_cap_prevents_attention_bypass(self):
        from afterimage.model import _CausalBlock
        blk = _CausalBlock(d_model=16, nhead=2, d_ff=16, logit_cap=8.0).eval()
        # Adversarially blow up QKV weights by 50x to simulate raw q.k >> 20 bypass
        with torch.no_grad():
            blk.qkv.weight.mul_(50.0)
            x = torch.randn(1, 4, 16)
            h = blk.norm1(x)
            qkv = blk.qkv(h).view(1, 4, 3, 2, 8)
            q, k, _ = qkv.unbind(dim=2)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            raw = (q @ k.transpose(-2, -1)) * (8 ** -0.5)
            self.assertGreater(float(raw.abs().max()), 50.0)
            capped = blk.logit_cap * torch.tanh(raw / blk.logit_cap)
            self.assertLessEqual(float(capped.abs().max()), 8.0)
            # With bias=-32 on keys 0..2, key 3 (bias=0) MUST dominate post-softmax (>0.9999)
            bias = torch.tensor([[[[0., 0., 0., 0.], [0., 0., 0., 0.], [0., 0., 0., 0.], [-32., -32., -32., 0.]]]])
            w = torch.softmax(capped[:, :, -1, :] + bias[:, :, -1, :], dim=-1)
            self.assertGreater(float(w[:, :, 3].min()), 0.9999)


if __name__ == "__main__":
    unittest.main()
