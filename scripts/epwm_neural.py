"""Path 2: End-to-End Neural Self-Calibrating Epistemic World Model (EPWM).

Removes ALL hand-supplied symbolic machinery above the frozen zero-label vision CNN:
  - ZERO supplied PHYS4 physical rate matrix
  - ZERO supplied ALL_PERMS 24-permutation table
  - ZERO supplied 144-state Bayes filter
  - ZERO supplied exact Bellman DP

Trains 4 matched neural world models (3 seeds paired 1-to-1 with the 3 saved zero-label
FullBoardChangeCNN-PU checkpoints) strictly on the 16 training permutations and 6,144
training boards across clean / noise_stale / jitter_illum (ZERO contact with the 8 held-out
deployment permutations, 42 disjoint test sign patches, combined_ood, or blur_dark_ood):
  1. Passive-GRU-WM      : Flat single-state GRU over opaque button one-hots + continuous PU scores.
  2. Flat-Transformer-WM : 2-layer causal Transformer over the identical flat sequence.
  3. EPWM-NoSelfCal      : Permutation-equivariant 4-slot slow instrument encoder (z_inst) +
                           fast within-room GRU world state (z_world), planning via 2-step
                           imagined predictive-variance reduction (Neural BrierGain).
  4. EPWM-Full (Ours)    : Adds 10-dim permutation-invariant online unlabelled channel context
                           (W=8 idle wait stats + A=8 unlabelled calibration-click stats, ZERO
                           extra clicks, ZERO change labels) + generic scalar score-channel
                           augmentation during training (ZERO OOD image exposure).

Training protocol (identical across all 4 neural models):
  - Phase A (100% self-supervised, ZERO fault/repair/permutation labels): predict next-step
    in-distribution PU CNN continuous scores q1_hat[u] and current-channel 4-bin obs logits.
  - Phase B (frozen-latent readouts): freeze ALL world-model weights and fit tiny identical
    2-layer MLP readouts on frozen latent z to output Q2 (P(y=1)) and Q3 (P(cam_alive))
    strictly on the 16 training permutations & 6,144 training boards.
  - Active planning uses ONLY Phase A's zero-label Neural BrierGain (expected terminal
    consequence variance V_Q1(z) = mean_u q(u)(1 - q(u))) over 2-step imagined rollouts!

Evaluates all 4 neural models directly paired on the exact same held-out 36x36 RGB episodes
(8 held-out permutations x 42 disjoint test sign patches, N=256 x 3 seeds) against strongest
fixed schedules, independent replay, and the Exact 144-State Bayesian Ceiling!
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.dq_vision import (
    DATA, OLD, OUT as DQ_OUT, TRAIN_SHIFTS,
    FullBoardChangeCNN, render_physical_after, predict_full,
)
from scripts.dq_ladder import (
    PHYS4, PHYS144, PRIOR6, EQ_COSTS4, ALL_PERMS, HELDOUT_PERM_IDS,
    STATE144_TARGET, STATE144_CF, TARGET6, CF_RATE6, CAM_ALIVE6, DEFER_PAYOFF,
    NORM4, build_channel_tensor_144, exact_dp_next_action,
    score_frozen_belief_episode, aggregate_episodes, paired_bootstrap_ci,
    run_calibration_phase,
)
from scripts.epwm_online_cal import corrupt_extended, update_channel_pu_deconv

OUT = Path("docs/evidence/epwm-self-cal")
MODELS_DIR = OUT / "models"

TRAIN_PERM_IDS = [p for p in range(24) if p not in HELDOUT_PERM_IDS]
assert len(TRAIN_PERM_IDS) == 16 and len(HELDOUT_PERM_IDS) == 8
assert set(TRAIN_PERM_IDS).isdisjoint(HELDOUT_PERM_IDS)

# Fixed generic score-bin boundaries & canonical anchor values for neural imagination
# (zero data fitting, zero calibration tuning!)
OBS_BIN_EDGES = np.array([0.22, 0.50, 0.82], dtype=np.float32)
OBS_ANCHORS = (0.04, 0.36, 0.66, 0.96)


def sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def enc_scalar_t(o: torch.Tensor) -> torch.Tensor:
    """Map continuous PU CNN score o in [0,1] -> 2-dim smooth bounded encoding."""
    x = torch.clamp(2.0 * o - 1.0, -0.995, 0.995)
    at = torch.atanh(x) / 5.0
    return torch.stack([o, at], dim=-1)


def compute_channel_ctx_np(wait_scores: np.ndarray, cal0: np.ndarray, cal1: np.ndarray) -> np.ndarray:
    """Compute 10-dim permutation-invariant online unlabelled channel context from
    W=8 idle wait scores + A=8 unlabelled calibration-click scores (ZERO extra clicks, ZERO labels).

    Shape: wait_scores (N, 8), cal0 (N, 4), cal1 (N, 4) -> returns (N, 10) float32.
    Because cal0 and cal1 are pooled symmetrically across buttons u=0..3, this vector is
    100% invariant to any permutation of button IDs!
    """
    w = wait_scores.astype(np.float32)
    a = np.concatenate([cal0, cal1], axis=-1).astype(np.float32)  # (N, 8)
    w_mean = w.mean(axis=-1)
    w_std = w.std(axis=-1)
    w_med = np.median(w, axis=-1)
    w_q75 = np.quantile(w, 0.75, axis=-1)
    w_max = w.max(axis=-1)
    w_hi = (w > 0.36).mean(axis=-1)

    a_mean = a.mean(axis=-1)
    a_std = a.std(axis=-1)
    a_q75 = np.quantile(a, 0.75, axis=-1)
    a_hi = (a > 0.82).mean(axis=-1)
    return np.stack([w_mean, w_std, w_med, w_q75, w_max, w_hi, a_mean, a_std, a_q75, a_hi], axis=-1).astype(np.float32)


def _norm_contrast(o: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
    """Self-calibrated contrast features comparing score o against room's unlabelled wait/active scale."""
    w_mean = ctx[..., 0]
    w_std = ctx[..., 1]
    a_q75 = ctx[..., 8]
    c_std = torch.clamp((o - w_mean) / (w_std + 0.05), -6.0, 6.0) / 6.0
    c_span = torch.clamp((o - w_mean) / torch.clamp(a_q75 - w_mean, min=0.12), -2.0, 2.0) / 2.0
    return torch.stack([c_std, c_span], dim=-1)


# =====================================================================
# 1. FOUR MATCHED NEURAL WORLD-MODEL ARCHITECTURES
# =====================================================================
class PassiveGRUWM(nn.Module):
    """Flat single-state GRU world model (no fast/slow split, no slot equivariance, no online self-cal)."""
    def __init__(self, d_hid: int = 112):
        super().__init__()
        self.d_hid = d_hid
        # Token: onehot(u)[4] + phase_onehot(cal0,cal1,room)[3] + enc_obs[2] = 9 dims
        self.in_proj = nn.Sequential(nn.Linear(9, 64), nn.SiLU())
        self.gru = nn.GRUCell(64, d_hid)
        self.q1_head = nn.Sequential(nn.Linear(d_hid, 64), nn.SiLU(), nn.Linear(64, 4))
        self.obs_head = nn.Sequential(nn.Linear(d_hid, 64), nn.SiLU(), nn.Linear(64, 16))
        # Frozen-latent Phase B readouts (zero gradients back to world model!)
        self.q2_head = nn.Sequential(nn.Linear(d_hid + 3, 48), nn.SiLU(), nn.Linear(48, 1))
        self.q3_head = nn.Sequential(nn.Linear(d_hid + 3, 48), nn.SiLU(), nn.Linear(48, 1))

    def wm_parameters(self):
        return (list(self.in_proj.parameters()) + list(self.gru.parameters()) +
                list(self.q1_head.parameters()) + list(self.obs_head.parameters()))

    def readout_parameters(self):
        return list(self.q2_head.parameters()) + list(self.q3_head.parameters())

    def encode_calibration(self, cal0: torch.Tensor, cal1: torch.Tensor, ctx: torch.Tensor):
        B = cal0.shape[0]
        dev = cal0.device
        h = torch.zeros(B, self.d_hid, device=dev)
        eye4 = torch.eye(4, device=dev)
        p0 = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(B, 3)
        p1 = torch.tensor([0.0, 1.0, 0.0], device=dev).expand(B, 3)
        for u in range(4):
            uh = eye4[u].expand(B, 4)
            tok = torch.cat([uh, p0, enc_scalar_t(cal0[:, u])], dim=-1)
            h = self.gru(self.in_proj(tok), h)
        for u in range(4):
            uh = eye4[u].expand(B, 4)
            tok = torch.cat([uh, p1, enc_scalar_t(cal1[:, u])], dim=-1)
            h = self.gru(self.in_proj(tok), h)
        return h, None

    def step_world(self, state, inst, u_idx: torch.Tensor, obs: torch.Tensor, ctx: torch.Tensor):
        B = state.shape[0]
        dev = state.device
        uh = F.one_hot(u_idx.long(), num_classes=4).float()
        pr = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(B, 3)
        tok = torch.cat([uh, pr, enc_scalar_t(obs)], dim=-1)
        return self.gru(self.in_proj(tok), state)

    def predict_wm(self, state, inst, ctx: torch.Tensor):
        q1_logits = self.q1_head(state)                          # (B, 4)
        obs_logits = self.obs_head(state).view(-1, 4, 4)         # (B, 4, 4)
        return q1_logits, obs_logits

    def predict_readouts(self, state, inst, cal0: torch.Tensor, cal1: torch.Tensor, ctx: torch.Tensor):
        q1_hat = torch.sigmoid(self.q1_head(state))
        delta = ((cal1 - cal0) * q1_hat).sum(dim=-1, keepdim=True)
        qmax = q1_hat.amax(dim=-1, keepdim=True)
        qmean = q1_hat.mean(dim=-1, keepdim=True)
        feat = torch.cat([state, delta, qmax, qmean], dim=-1)
        return self.q2_head(feat).squeeze(-1), self.q3_head(feat).squeeze(-1)


class FlatTransformerWM(nn.Module):
    """2-layer causal Transformer over the identical flat sequence (no slot equivariance, no online self-cal)."""
    def __init__(self, d_model: int = 64, nhead: int = 4):
        super().__init__()
        self.d_model = d_model
        self.in_proj = nn.Linear(9, d_model)
        self.pos_emb = nn.Embedding(16, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=160,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tf = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.q1_head = nn.Sequential(nn.Linear(d_model, 64), nn.SiLU(), nn.Linear(64, 4))
        self.obs_head = nn.Sequential(nn.Linear(d_model, 64), nn.SiLU(), nn.Linear(64, 16))
        self.q2_head = nn.Sequential(nn.Linear(d_model + 3, 48), nn.SiLU(), nn.Linear(48, 1))
        self.q3_head = nn.Sequential(nn.Linear(d_model + 3, 48), nn.SiLU(), nn.Linear(48, 1))

    def wm_parameters(self):
        return (list(self.in_proj.parameters()) + list(self.pos_emb.parameters()) +
                list(self.tf.parameters()) + list(self.ln.parameters()) +
                list(self.q1_head.parameters()) + list(self.obs_head.parameters()))

    def readout_parameters(self):
        return list(self.q2_head.parameters()) + list(self.q3_head.parameters())

    def _run_seq(self, toks: torch.Tensor) -> torch.Tensor:
        T = toks.shape[1]
        pos = torch.arange(T, device=toks.device)
        x = self.in_proj(toks) + self.pos_emb(pos)[None, :, :]
        mask = torch.triu(torch.ones(T, T, device=toks.device, dtype=torch.bool), diagonal=1)
        h = self.ln(self.tf(x, mask=mask))
        return h[:, -1, :]

    def encode_calibration(self, cal0: torch.Tensor, cal1: torch.Tensor, ctx: torch.Tensor):
        B = cal0.shape[0]
        dev = cal0.device
        eye4 = torch.eye(4, device=dev)
        p0 = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(B, 3)
        p1 = torch.tensor([0.0, 1.0, 0.0], device=dev).expand(B, 3)
        seq = []
        for u in range(4):
            seq.append(torch.cat([eye4[u].expand(B, 4), p0, enc_scalar_t(cal0[:, u])], dim=-1))
        for u in range(4):
            seq.append(torch.cat([eye4[u].expand(B, 4), p1, enc_scalar_t(cal1[:, u])], dim=-1))
        toks = torch.stack(seq, dim=1)  # (B, 8, 9)
        return toks, None

    def step_world(self, state, inst, u_idx: torch.Tensor, obs: torch.Tensor, ctx: torch.Tensor):
        B = state.shape[0]
        dev = state.device
        uh = F.one_hot(u_idx.long(), num_classes=4).float()
        pr = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(B, 3)
        tok = torch.cat([uh, pr, enc_scalar_t(obs)], dim=-1).unsqueeze(1)
        return torch.cat([state, tok], dim=1)

    def predict_wm(self, state, inst, ctx: torch.Tensor):
        h = self._run_seq(state)
        return self.q1_head(h), self.obs_head(h).view(-1, 4, 4)

    def predict_readouts(self, state, inst, cal0: torch.Tensor, cal1: torch.Tensor, ctx: torch.Tensor):
        h = self._run_seq(state)
        q1_hat = torch.sigmoid(self.q1_head(h))
        delta = ((cal1 - cal0) * q1_hat).sum(dim=-1, keepdim=True)
        qmax = q1_hat.amax(dim=-1, keepdim=True)
        qmean = q1_hat.mean(dim=-1, keepdim=True)
        feat = torch.cat([h, delta, qmax, qmean], dim=-1)
        return self.q2_head(feat).squeeze(-1), self.q3_head(feat).squeeze(-1)


class SlotAttnBlock(nn.Module):
    """Permutation-equivariant multi-head self-attention block over the 4 button slots (NO positional encoding)."""
    def __init__(self, d_slot: int, nhead: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_slot)
        self.attn = nn.MultiheadAttention(d_slot, nhead, dropout=0.0, batch_first=True)
        self.ln2 = nn.LayerNorm(d_slot)
        self.ffn = nn.Sequential(nn.Linear(d_slot, d_slot * 2), nn.SiLU(), nn.Linear(d_slot * 2, d_slot))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.ln1(x)
        a, _ = self.attn(xn, xn, xn, need_weights=False)
        x = x + a
        return x + self.ffn(self.ln2(x))


class EPWM(nn.Module):
    """End-to-End Dynamic Slot-Equivariant Self-Calibrating Epistemic World Model.

    Key architectural principle (resolving calibration-time button symmetry):
      - After calibration, Excl and Flash share identical healthy-fixture responses (both fire
        in s=0 and s=1). A static slot encoder would lock z_inst[Excl] == z_inst[Flash] forever,
        preventing within-room disambiguation when one returns 0 and the other returns 1.
      - Instead, EPWM maintains 4 LIVE permutation-equivariant slot states h_slots in R^{4 x d_slot}:
        1. Calibration initializes h_slots via shared per-slot MLP + 2 layers of slot self-attention
           (ZERO button-ID positional encodings -> mathematically 100% equivariant to all 24 perms!).
        2. At every room step t, pressing button u_t with observation o_t delivers a pressed-slot
           message to slot u_t and an unpressed marker to the other 3 slots, updates every slot via
           a shared GRUCell, and couples all 4 slots with 1 layer of permutation-equivariant
           self-attention! This breaks Excl/Flash symmetry dynamically inside the room while
           remaining mathematically 100% permutation-equivariant!
        3. Q1 consequence & 4-bin obs heads read each slot h_slots[:, u] identically; Q2 & Q3
           readouts pool symmetrically [mean(h_slots), max(h_slots)] -> 100% permutation-invariant!
    """
    def __init__(self, use_self_cal: bool = True, d_slot: int = 44):
        super().__init__()
        self.use_self_cal = use_self_cal
        self.d_slot = d_slot

        # Per-slot calibration input: enc(cal0)[2] + enc(cal1)[2] + (contrast0[2]+contrast1[2]+ctx[10] if self_cal)
        slot_in = 4 + (14 if use_self_cal else 0)
        self.slot_proj = nn.Sequential(nn.Linear(slot_in, d_slot), nn.SiLU(), nn.Linear(d_slot, d_slot))
        self.slot_b1 = SlotAttnBlock(d_slot, nhead=4)
        self.slot_b2 = SlotAttnBlock(d_slot, nhead=4)
        self.slot_ln = nn.LayerNorm(d_slot)

        # Within-room per-slot dynamic update: [is_pressed(1), enc(obs)(2), (contrast(2)+ctx(10) if self_cal)]
        step_in = 1 + 2 + (12 if use_self_cal else 0)
        self.step_proj = nn.Sequential(nn.Linear(step_in, d_slot), nn.SiLU())
        self.slot_gru = nn.GRUCell(d_slot, d_slot)
        self.room_attn = SlotAttnBlock(d_slot, nhead=4)
        self.room_ln = nn.LayerNorm(d_slot)

        # Per-slot zero-label consequence & 4-bin imagined-obs heads
        self.q1_head = nn.Sequential(nn.Linear(d_slot * 2, 48), nn.SiLU(), nn.Linear(48, 1))
        obs_in = d_slot * 2 + (10 if use_self_cal else 0)
        self.obs_head = nn.Sequential(nn.Linear(obs_in, 48), nn.SiLU(), nn.Linear(48, 4))

        # Frozen-latent Phase B readouts on permutation-invariant pooled slot state + calibration contrast
        self.q2_head = nn.Sequential(nn.Linear(d_slot * 3 + 3, 48), nn.SiLU(), nn.Linear(48, 1))
        self.q3_head = nn.Sequential(nn.Linear(d_slot * 3 + 3, 48), nn.SiLU(), nn.Linear(48, 1))

    def wm_parameters(self):
        return (list(self.slot_proj.parameters()) + list(self.slot_b1.parameters()) +
                list(self.slot_b2.parameters()) + list(self.slot_ln.parameters()) +
                list(self.step_proj.parameters()) + list(self.slot_gru.parameters()) +
                list(self.room_attn.parameters()) + list(self.room_ln.parameters()) +
                list(self.q1_head.parameters()) + list(self.obs_head.parameters()))

    def readout_parameters(self):
        return list(self.q2_head.parameters()) + list(self.q3_head.parameters())

    def encode_calibration(self, cal0: torch.Tensor, cal1: torch.Tensor, ctx: torch.Tensor):
        e0 = enc_scalar_t(cal0)  # (B, 4, 2)
        e1 = enc_scalar_t(cal1)  # (B, 4, 2)
        if self.use_self_cal:
            ctx4 = ctx.unsqueeze(1).expand(-1, 4, -1)
            c0 = _norm_contrast(cal0, ctx4)
            c1 = _norm_contrast(cal1, ctx4)
            x = torch.cat([e0, e1, c0, c1, ctx4], dim=-1)
        else:
            x = torch.cat([e0, e1], dim=-1)
        h_slots = self.slot_ln(self.slot_b2(self.slot_b1(self.slot_proj(x))))  # (B, 4, d_slot)
        return h_slots, None

    def step_world(self, state, inst, u_idx: torch.Tensor, obs: torch.Tensor, ctx: torch.Tensor):
        # state: (B, 4, d_slot), u_idx: (B,), obs: (B,), ctx: (B, 10)
        B = state.shape[0]
        pressed = F.one_hot(u_idx.long(), num_classes=4).float().unsqueeze(-1)  # (B, 4, 1)
        eo = enc_scalar_t(obs).unsqueeze(1).expand(-1, 4, -1) * pressed         # (B, 4, 2), nonzero only on u_t!
        if self.use_self_cal:
            ctx4 = ctx.unsqueeze(1).expand(-1, 4, -1)
            co = _norm_contrast(obs, ctx).unsqueeze(1).expand(-1, 4, -1) * pressed
            xin = torch.cat([pressed, eo, co, ctx4], dim=-1)
        else:
            xin = torch.cat([pressed, eo], dim=-1)
        msg = self.step_proj(xin).reshape(B * 4, self.d_slot)
        h_upd = self.slot_gru(msg, state.reshape(B * 4, self.d_slot)).view(B, 4, self.d_slot)
        return self.room_ln(self.room_attn(h_upd))

    def predict_wm(self, state, inst, ctx: torch.Tensor):
        g_mean = state.mean(dim=1, keepdim=True).expand(-1, 4, -1)
        pair = torch.cat([state, g_mean], dim=-1)  # (B, 4, 2*d_slot)
        q1_logits = self.q1_head(pair).squeeze(-1)  # (B, 4)
        if self.use_self_cal:
            ctx4 = ctx.unsqueeze(1).expand(-1, 4, -1)
            obs_logits = self.obs_head(torch.cat([pair, ctx4], dim=-1))
        else:
            obs_logits = self.obs_head(pair)
        return q1_logits, obs_logits

    def predict_readouts(self, state, inst, cal0: torch.Tensor, cal1: torch.Tensor, ctx: torch.Tensor):
        q1_l, _ = self.predict_wm(state, inst, ctx)
        q1_hat = torch.sigmoid(q1_l)
        diff = (cal1 - cal0)  # (B, 4)
        cal_pool = (diff.unsqueeze(-1) * state).mean(dim=1)  # (B, d_slot), 100% perm-invariant!
        delta = (diff * q1_hat).sum(dim=-1, keepdim=True)
        qmax = q1_hat.amax(dim=-1, keepdim=True)
        qmean = q1_hat.mean(dim=-1, keepdim=True)
        g = torch.cat([state.mean(dim=1), state.amax(dim=1), cal_pool, delta, qmax, qmean], dim=-1)
        return self.q2_head(g).squeeze(-1), self.q3_head(g).squeeze(-1)


# =====================================================================
# 2. VECTORIZED 2-STEP NEURAL IMAGINATION PLANNER (100% ZERO-LABEL BRIERGAIN)
# =====================================================================
@torch.no_grad()
def neural_expected_brier_var(model: nn.Module, state, inst, ctx: torch.Tensor) -> torch.Tensor:
    """Zero-label epistemic uncertainty: expected consequence predictive variance mean_u q(u)(1 - q(u))."""
    q1_logits, _ = model.predict_wm(state, inst, ctx)
    q = torch.sigmoid(q1_logits)
    return (q * (1.0 - q)).mean(dim=-1)  # (N,)


@torch.no_grad()
def neural_plan_next_action(model: nn.Module, state, inst, ctx: torch.Tensor, left: int) -> torch.Tensor:
    """Exact vectorized 1-step or 2-step imagined Neural BrierGain lookahead (ZERO labels, ZERO symbolic DP)."""
    B = ctx.shape[0]
    dev = ctx.device
    anchors = torch.tensor(OBS_ANCHORS, device=dev, dtype=torch.float32)  # (4,)
    _, obs_logits0 = model.predict_wm(state, inst, ctx)
    p_obs0 = F.softmax(obs_logits0, dim=-1)  # (B, 4_act, 4_bin)

    def _expand_state(st, rep: int):
        if st.ndim == 2:
            return st.unsqueeze(1).expand(st.shape[0], rep, st.shape[1]).reshape(-1, st.shape[1])
        return st.unsqueeze(1).expand(st.shape[0], rep, st.shape[1], st.shape[2]).reshape(-1, st.shape[1], st.shape[2])

    def _expand_inst(ins, rep: int):
        if ins is None:
            return None
        return ins.unsqueeze(1).expand(ins.shape[0], rep, ins.shape[1], ins.shape[2]).reshape(-1, ins.shape[1], ins.shape[2])

    # Expand all 16 (a0, k0) children simultaneously
    st1_in = _expand_state(state, 16)
    in1_in = _expand_inst(inst, 16)
    ctx1 = ctx.unsqueeze(1).expand(B, 16, 10).reshape(-1, 10)
    a0_grid = torch.arange(4, device=dev).repeat_interleave(4).repeat(B)   # (B*16,)
    o0_grid = anchors.repeat(4 * B)                                         # (B*16,)
    st1 = model.step_world(st1_in, in1_in, a0_grid, o0_grid, ctx1)

    if left == 1:
        v1 = neural_expected_brier_var(model, st1, in1_in, ctx1).view(B, 4, 4)  # (B, a0, k0)
        exp_v = (p_obs0 * v1).sum(dim=-1)  # (B, 4_act) -> minimize!
        return torch.argmin(exp_v, dim=-1)

    if left == 2:
        _, obs_logits1 = model.predict_wm(st1, in1_in, ctx1)
        p_obs1 = F.softmax(obs_logits1, dim=-1).view(B * 16, 4, 4)  # (B*16, a1, k1)

        st2_in = _expand_state(st1, 16)
        in2_in = _expand_inst(in1_in, 16)
        ctx2 = ctx1.unsqueeze(1).expand(B * 16, 16, 10).reshape(-1, 10)
        a1_grid = torch.arange(4, device=dev).repeat_interleave(4).repeat(B * 16)
        o1_grid = anchors.repeat(4 * B * 16)
        st2 = model.step_world(st2_in, in2_in, a1_grid, o1_grid, ctx2)

        v2 = neural_expected_brier_var(model, st2, in2_in, ctx2).view(B * 16, 4, 4)  # (B*16, a1, k1)
        best_after_1 = (p_obs1 * v2).sum(dim=-1).min(dim=-1).values.view(B, 4, 4)    # (B, a0, k0)
        exp_v0 = (p_obs0 * best_after_1).sum(dim=-1)  # (B, 4_act) -> minimize!
        return torch.argmin(exp_v0, dim=-1)

    raise ValueError(left)


@torch.no_grad()
def neural_best_fixed_pair(model: nn.Module, state, inst, ctx: torch.Tensor) -> torch.Tensor:
    """Open-loop 2-step best fixed button pair (a0, a1) minimizing expected terminal Brier variance
    WITHOUT branching on step-1's outcome."""
    B = ctx.shape[0]
    dev = ctx.device
    anchors = torch.tensor(OBS_ANCHORS, device=dev, dtype=torch.float32)
    _, obs_logits0 = model.predict_wm(state, inst, ctx)
    p_obs0 = F.softmax(obs_logits0, dim=-1)  # (B, 4, 4)

    def _expand_state(st, rep: int):
        if st.ndim == 2:
            return st.unsqueeze(1).expand(st.shape[0], rep, st.shape[1]).reshape(-1, st.shape[1])
        return st.unsqueeze(1).expand(st.shape[0], rep, st.shape[1], st.shape[2]).reshape(-1, st.shape[1], st.shape[2])

    def _expand_inst(ins, rep: int):
        if ins is None:
            return None
        return ins.unsqueeze(1).expand(ins.shape[0], rep, ins.shape[1], ins.shape[2]).reshape(-1, ins.shape[1], ins.shape[2])

    st1_in = _expand_state(state, 16)
    in1_in = _expand_inst(inst, 16)
    ctx1 = ctx.unsqueeze(1).expand(B, 16, 10).reshape(-1, 10)
    a0_grid = torch.arange(4, device=dev).repeat_interleave(4).repeat(B)
    o0_grid = anchors.repeat(4 * B)
    st1 = model.step_world(st1_in, in1_in, a0_grid, o0_grid, ctx1)

    _, obs_logits1 = model.predict_wm(st1, in1_in, ctx1)
    p_obs1 = F.softmax(obs_logits1, dim=-1).view(B * 16, 4, 4)
    st2_in = _expand_state(st1, 16)
    in2_in = _expand_inst(in1_in, 16)
    ctx2 = ctx1.unsqueeze(1).expand(B * 16, 16, 10).reshape(-1, 10)
    a1_grid = torch.arange(4, device=dev).repeat_interleave(4).repeat(B * 16)
    o1_grid = anchors.repeat(4 * B * 16)
    st2 = model.step_world(st2_in, in2_in, a1_grid, o1_grid, ctx2)

    v2 = neural_expected_brier_var(model, st2, in2_in, ctx2).view(B, 4, 4, 4, 4)  # (B, a0, k0, a1, k1)
    ev_a0k0a1 = (p_obs1.view(B, 4, 4, 4, 4) * v2).sum(dim=-1)  # (B, a0, k0, a1)
    # Fixed a1 cannot depend on k0 -> average over k0 BEFORE taking min over (a0, a1)!
    ev_a0a1 = (p_obs0.unsqueeze(-1) * ev_a0k0a1).sum(dim=2).view(B, 16)  # (B, 16)
    best_flat = torch.argmin(ev_a0a1, dim=-1)
    return torch.stack([best_flat // 4, best_flat % 4], dim=-1)  # (B, 2)


# =====================================================================
# 3. REAL FROZEN-CNN TRAINING SCORE BANK (STRICTLY 6,144 TRAIN BOARDS!)
# =====================================================================
def build_train_score_bank(train_boards: np.ndarray, pu_model: nn.Module,
                           device: torch.device, seed: int) -> dict:
    """Pre-extract real frozen-PU-CNN continuous score pools strictly on the 6,144 training boards
    across in-distribution shifts (clean, noise_stale, jitter_illum). ZERO test/OOD contact!"""
    rng = np.random.default_rng(seed)
    bank = {}
    n_per_shift = 4096
    for sh in TRAIN_SHIFTS:
        bi = rng.integers(len(train_boards), size=n_per_shift)
        doors = rng.integers(4, size=n_per_shift)
        y = rng.random(n_per_shift) < 0.5
        raw_b = train_boards[bi]
        raw_a = render_physical_after(raw_b, doors, doors == 3, y)
        bc, ac = corrupt_extended(raw_b, raw_a, sh, rng, is_wait=False)
        sc = predict_full(pu_model, bc, ac, device)
        # Idle wait pairs on train boards
        bw, aw = corrupt_extended(raw_b[:2048], raw_b[:2048], sh, rng, is_wait=True)
        sw = predict_full(pu_model, bw, aw, device)
        bank[sh] = dict(
            y0=sc[~y].astype(np.float32),
            y1=sc[y].astype(np.float32),
            wait=sw.astype(np.float32),
        )
    return bank


def sample_train_batch(bank: dict, batch_size: int, rng: np.random.Generator,
                       augment_channel: bool, device: torch.device):
    """Sample a training batch strictly from the 16 TRAIN_PERM_IDS and real train-board PU CNN scores.

    When `augment_channel=True` (EPWM-Full ONLY), applies a generic synthetic scalar channel
    perturbation (random false-positive spike rate, attenuation rate, baseline shift) identically
    to wait, calibration, and room observations while preserving clean in-distribution PU targets
    (ZERO OOD images, ZERO simulator change labels!).
    """
    perms = rng.choice(TRAIN_PERM_IDS, size=batch_size)
    s_true = rng.choice(6, size=batch_size, p=PRIOR6)
    sh_ids = rng.integers(len(TRAIN_SHIFTS), size=batch_size)

    # Physical change realizations for cal0 (4), cal1 (4), room B=3 steps (3 x 4), and future probe (4)
    r_cal0 = PHYS4[0, ALL_PERMS[perms]]        # (B, 4)
    r_cal1 = PHYS4[1, ALL_PERMS[perms]]        # (B, 4)
    r_room = PHYS144[6 * perms + s_true]       # (B, 4)

    y_cal0 = rng.random((batch_size, 4)) < r_cal0
    y_cal1 = rng.random((batch_size, 4)) < r_cal1
    y_room = rng.random((batch_size, 3, 4)) < r_room[:, None, :]
    y_fut = rng.random((batch_size, 4)) < r_room

    cal0 = np.empty((batch_size, 4), dtype=np.float32)
    cal1 = np.empty((batch_size, 4), dtype=np.float32)
    o_room = np.empty((batch_size, 3, 4), dtype=np.float32)
    o_fut_clean = np.empty((batch_size, 4), dtype=np.float32)
    o_wait = np.empty((batch_size, 8), dtype=np.float32)

    for si, sh in enumerate(TRAIN_SHIFTS):
        m = (sh_ids == si)
        nm = int(m.sum())
        if nm == 0:
            continue
        p0, p1, pw = bank[sh]["y0"], bank[sh]["y1"], bank[sh]["wait"]

        def _draw(y_arr):
            out = np.empty(y_arr.shape, dtype=np.float32)
            n1 = int(y_arr.sum())
            n0 = y_arr.size - n1
            if n1:
                out[y_arr] = p1[rng.integers(len(p1), size=n1)]
            if n0:
                out[~y_arr] = p0[rng.integers(len(p0), size=n0)]
            return out

        cal0[m] = _draw(y_cal0[m])
        cal1[m] = _draw(y_cal1[m])
        o_room[m] = _draw(y_room[m])
        o_fut_clean[m] = _draw(y_fut[m])
        o_wait[m] = pw[rng.integers(len(pw), size=(nm, 8))]

    # Current-channel next observation for self-supervised obs-bin prediction
    o_next_cur = o_fut_clean.copy()

    if augment_channel:
        # Generic synthetic scalar score-channel corruption on 35% of episodes (ZERO OOD image contact!)
        aug_mask = rng.random(batch_size) < 0.35
        na = int(aug_mask.sum())
        if na > 0:
            p_fp = rng.uniform(0.0, 0.50, size=(na, 1)).astype(np.float32)
            p_fn = rng.uniform(0.0, 0.45, size=(na, 1)).astype(np.float32)
            bias = rng.uniform(-0.04, 0.16, size=(na, 1)).astype(np.float32)
            sig = rng.uniform(0.01, 0.06, size=(na, 1)).astype(np.float32)

            def _perturb(arr, is_y1_arr=None):
                shp = arr.shape
                flat = arr.reshape(na, -1).copy()
                # Apply false-positive spikes to low scores (<=0.55) and attenuation to high scores (>0.55)
                is_hi = flat > 0.55
                fp_hit = (~is_hi) & (rng.random(flat.shape) < p_fp)
                fn_hit = is_hi & (rng.random(flat.shape) < p_fn)
                flat[fp_hit] = rng.uniform(0.40, 0.92, size=int(fp_hit.sum())).astype(np.float32)
                flat[fn_hit] = rng.uniform(0.32, 0.78, size=int(fn_hit.sum())).astype(np.float32)
                flat = flat + bias + rng.normal(0.0, 1.0, size=flat.shape).astype(np.float32) * sig
                return np.clip(flat, 0.005, 0.999).reshape(shp)

            o_wait[aug_mask] = _perturb(o_wait[aug_mask])
            cal0[aug_mask] = _perturb(cal0[aug_mask])
            cal1[aug_mask] = _perturb(cal1[aug_mask])
            o_room[aug_mask] = _perturb(o_room[aug_mask])
            o_next_cur[aug_mask] = _perturb(o_next_cur[aug_mask])

    ctx = compute_channel_ctx_np(o_wait, cal0, cal1)
    # Random room exploration actions (3 steps)
    u_seq = rng.integers(4, size=(batch_size, 3))
    o_seq = o_room[np.arange(batch_size)[:, None], np.arange(3)[None, :], u_seq]  # (B, 3)

    # Zero-label binary target from clean in-distribution PU CNN future observation (threshold 0.50:
    # clean/noise_stale/jitter_illum PU CNN scores sit at ~0.35 for unchanged and ~0.999 for changed!)
    fut_soft = np.clip((o_fut_clean - 0.35) / 0.65, 0.0, 1.0).astype(np.float32)
    next_bins = np.digitize(o_next_cur, OBS_BIN_EDGES).astype(np.int64)  # (B, 4)

    y_target = TARGET6[s_true].astype(np.float32)
    cam_alive = CAM_ALIVE6[s_true].astype(np.float32)

    return (
        torch.from_numpy(cal0).to(device),
        torch.from_numpy(cal1).to(device),
        torch.from_numpy(ctx).to(device),
        torch.from_numpy(u_seq).to(device),
        torch.from_numpy(o_seq).to(device),
        torch.from_numpy(fut_soft).to(device),
        torch.from_numpy(next_bins).to(device),
        torch.from_numpy(y_target).to(device),
        torch.from_numpy(cam_alive).to(device),
    )


def train_readouts_only(model: nn.Module, bank: dict, augment_channel: bool,
                        seed: int, device: torch.device,
                        readout_steps: int = 1000, batch_size: int = 256):
    """Phase B ONLY: Freeze ALL world-model weights and fit Q2/Q3 readouts strictly on 16 train perms."""
    torch.manual_seed(seed + 500)
    np.random.seed(seed + 500)
    rng = np.random.default_rng(seed + 500)
    for p in model.wm_parameters():
        p.requires_grad_(False)
    for p in model.readout_parameters():
        p.requires_grad_(True)
    opt_rd = torch.optim.AdamW(model.readout_parameters(), lr=3e-3, weight_decay=1e-4)
    model.eval()
    for _ in range(readout_steps):
        cal0, cal1, ctx, u_seq, o_seq, _, _, y_target, cam_alive = sample_train_batch(
            bank, batch_size, rng, augment_channel, device
        )
        with torch.no_grad():
            st, inst = model.encode_calibration(cal0, cal1, ctx)
            sts = [st]
            for t in range(3):
                st = model.step_world(st, inst, u_seq[:, t], o_seq[:, t], ctx)
                sts.append(st)
        loss = 0.0
        for st_t in sts:
            q2_l, q3_l = model.predict_readouts(st_t.detach(), None if inst is None else inst.detach(), cal0, cal1, ctx)
            loss = loss + F.binary_cross_entropy_with_logits(q2_l, y_target) + F.binary_cross_entropy_with_logits(q3_l, cam_alive)
        loss = loss / 4.0
        opt_rd.zero_grad(set_to_none=True)
        loss.backward()
        opt_rd.step()
    model.eval()
    return model


def train_neural_model(model: nn.Module, bank: dict, augment_channel: bool,
                       seed: int, device: torch.device,
                       wm_steps: int = 2400, readout_steps: int = 1000, batch_size: int = 256):
    """Two-phase matched training:
      Phase A: 100% self-supervised world-model training (ZERO fault/repair/permutation labels).
      Phase B: Freeze world model completely, train lightweight Q2/Q3 readouts on frozen latent z.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Phase A: Self-supervised World Model
    opt_wm = torch.optim.AdamW(model.wm_parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_wm, T_max=wm_steps, eta_min=2e-4)
    model.train()
    for _ in range(wm_steps):
        cal0, cal1, ctx, u_seq, o_seq, fut_soft, next_bins, _, _ = sample_train_batch(
            bank, batch_size, rng, augment_channel, device
        )
        st, inst = model.encode_calibration(cal0, cal1, ctx)
        loss = 0.0
        for t in range(4):
            q1_l, obs_l = model.predict_wm(st, inst, ctx)
            l_q1 = F.binary_cross_entropy_with_logits(q1_l, fut_soft)
            l_obs = F.cross_entropy(obs_l.reshape(-1, 4), next_bins.reshape(-1))
            loss = loss + (l_q1 + 0.35 * l_obs)
            if t < 3:
                st = model.step_world(st, inst, u_seq[:, t], o_seq[:, t], ctx)
        loss = loss / 4.0
        opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.wm_parameters(), 2.0)
        opt_wm.step()
        sched.step()

    return train_readouts_only(model, bank, augment_channel, seed, device, readout_steps, batch_size)


@torch.no_grad()
def verify_permutation_equivariance(model: EPWM, device: torch.device) -> dict:
    """Exact mathematical verification of button-permutation equivariance (q1) and invariance (q2, q3)."""
    model.eval()
    rng = np.random.default_rng(99901)
    N = 32
    cal0 = torch.from_numpy(rng.uniform(0.05, 0.98, size=(N, 4)).astype(np.float32)).to(device)
    cal1 = torch.from_numpy(rng.uniform(0.05, 0.98, size=(N, 4)).astype(np.float32)).to(device)
    wait = rng.uniform(0.05, 0.55, size=(N, 8)).astype(np.float32)
    ctx = torch.from_numpy(compute_channel_ctx_np(wait, cal0.cpu().numpy(), cal1.cpu().numpy())).to(device)
    u0 = torch.from_numpy(rng.integers(4, size=N)).to(device)
    o0 = torch.from_numpy(rng.uniform(0.05, 0.98, size=N).astype(np.float32)).to(device)

    perm = [2, 0, 3, 1]
    inv_perm = [0] * 4
    for i, p in enumerate(perm):
        inv_perm[p] = i
    perm_t = torch.tensor(perm, device=device)
    inv_t = torch.tensor(inv_perm, device=device)

    # Original
    st, inst = model.encode_calibration(cal0, cal1, ctx)
    st = model.step_world(st, inst, u0, o0, ctx)
    q1_a = torch.sigmoid(model.predict_wm(st, inst, ctx)[0])
    q2_a, q3_a = model.predict_readouts(st, inst, cal0, cal1, ctx)

    # Permuted button slots: slot i gets old slot perm[i]
    cal0_p = cal0[:, perm_t]
    cal1_p = cal1[:, perm_t]
    ctx_p = torch.from_numpy(compute_channel_ctx_np(wait, cal0_p.cpu().numpy(), cal1_p.cpu().numpy())).to(device)
    u0_p = inv_t[u0]  # new button index of the SAME physical button!
    st_p, inst_p = model.encode_calibration(cal0_p, cal1_p, ctx_p)
    st_p = model.step_world(st_p, inst_p, u0_p, o0, ctx_p)
    q1_b = torch.sigmoid(model.predict_wm(st_p, inst_p, ctx_p)[0])
    q2_b, q3_b = model.predict_readouts(st_p, inst_p, cal0_p, cal1_p, ctx_p)

    return dict(
        q1_max_equiv_err=float((q1_b - q1_a[:, perm_t]).abs().max().item()),
        q2_max_invar_err=float((torch.sigmoid(q2_b) - torch.sigmoid(q2_a)).abs().max().item()),
        q3_max_invar_err=float((torch.sigmoid(q3_b) - torch.sigmoid(q3_a)).abs().max().item()),
    )


# =====================================================================
# 4. SCORE FROZEN NEURAL PREDICTIONS ON IDENTICAL METRIC CONTRACT AS BAYES
# =====================================================================
def score_neural_episode(q1_hat: np.ndarray, p_y1: float, p_alive: float,
                         true_s: int, deploy_perm: int, total_fee: float, nc: dict) -> dict:
    r1_true = PHYS4[true_s, ALL_PERMS[deploy_perm]]
    q1_mse = float(np.mean((q1_hat - r1_true) ** 2 + r1_true * (1.0 - r1_true)))

    p_y0 = 1.0 - p_y1
    act2 = int(np.argmax([p_y0, p_y1, DEFER_PAYOFF]))
    true_y = int(TARGET6[true_s])
    if act2 == 2:
        q2_raw, q2_corr, q2_wrong, q2_defer = DEFER_PAYOFF, 0.0, 0.0, 1.0
    else:
        ok = float(act2 == true_y)
        q2_raw, q2_corr, q2_wrong, q2_defer = ok, ok, 1.0 - ok, 0.0
    q2_net = q2_raw - total_fee

    q3_hat = 0.95 * p_alive
    r3_true = float(CF_RATE6[true_s])
    q3_mse = float((q3_hat - r3_true) ** 2 + r3_true * (1.0 - r3_true))
    q3_acc = float(int(p_alive >= 0.5) == int(CAM_ALIVE6[true_s]))

    s1 = (nc["q1_base"] - q1_mse) / (nc["q1_base"] - nc["q1_opt"])
    s2 = (q2_raw - nc["q2_base"]) / (nc["q2_opt"] - nc["q2_base"])
    s3 = (nc["q3_base"] - q3_mse) / (nc["q3_base"] - nc["q3_opt"])
    delayed_norm = (s1 + s2 + s3) / 3.0

    return dict(
        q1_mse=q1_mse, q2_raw=q2_raw, q2_net=q2_net,
        q2_corr=q2_corr, q2_wrong=q2_wrong, q2_defer=q2_defer,
        q3_mse=q3_mse, q3_acc=q3_acc, fee=total_fee,
        delayed_norm=delayed_norm, map_acc=0.0, map_ent=0.0,
    )


@torch.no_grad()
def eval_neural_on_episodes(model: nn.Module, cal0_np: np.ndarray, cal1_np: np.ndarray,
                            wait_np: np.ndarray, room_scores_np: np.ndarray,
                            s_true: np.ndarray, deploy_perms: np.ndarray,
                            mode: str, device: torch.device, nc: dict) -> tuple[list[dict], np.ndarray]:
    """Evaluate neural model on N held-out episodes under `mode in {'adaptive', 'fixed', 'replay'}`."""
    model.eval()
    N = len(s_true)
    B = 2
    cal0 = torch.from_numpy(cal0_np.astype(np.float32)).to(device)
    cal1 = torch.from_numpy(cal1_np.astype(np.float32)).to(device)
    ctx = torch.from_numpy(compute_channel_ctx_np(wait_np, cal0_np, cal1_np)).to(device)

    st, inst = model.encode_calibration(cal0, cal1, ctx)
    chosen = np.zeros((N, B), dtype=np.int64)

    if isinstance(mode, np.ndarray):
        # Independent schedule replay using provided (N, B) sequence array rolled by +1
        for t in range(B):
            u_t = mode[:, t]
            chosen[:, t] = u_t
            o_t = room_scores_np[np.arange(N), t, u_t].astype(np.float32)
            st = model.step_world(st, inst, torch.from_numpy(u_t).to(device), torch.from_numpy(o_t).to(device), ctx)
    elif mode == "fixed":
        fpair = neural_best_fixed_pair(model, st, inst, ctx).cpu().numpy()  # (N, 2)
        for t in range(B):
            u_t = fpair[:, t]
            chosen[:, t] = u_t
            o_t = room_scores_np[np.arange(N), t, u_t].astype(np.float32)
            st = model.step_world(st, inst, torch.from_numpy(u_t).to(device), torch.from_numpy(o_t).to(device), ctx)
    elif mode == "adaptive":
        for t in range(B):
            u_t = neural_plan_next_action(model, st, inst, ctx, left=B - t).cpu().numpy()
            chosen[:, t] = u_t
            o_t = room_scores_np[np.arange(N), t, u_t].astype(np.float32)
            st = model.step_world(st, inst, torch.from_numpy(u_t).to(device), torch.from_numpy(o_t).to(device), ctx)
    else:
        raise ValueError(mode)

    q1_hat = torch.sigmoid(model.predict_wm(st, inst, ctx)[0]).cpu().numpy()
    q2_l, q3_l = model.predict_readouts(st, inst, cal0, cal1, ctx)
    p_y1 = torch.sigmoid(q2_l).cpu().numpy()
    p_alive = torch.sigmoid(q3_l).cpu().numpy()

    total_fee = float((8 + B) * 0.05)  # exact same fee accounting as Rung 3 sandbox_cal_c8!
    rows = [
        score_neural_episode(q1_hat[i], float(p_y1[i]), float(p_alive[i]),
                             int(s_true[i]), int(deploy_perms[i]), total_fee, nc)
        for i in range(N)
    ]
    return rows, chosen


# =====================================================================
# 5. MAIN EXPERIMENT: TRAIN 4 ARCHITECTURES x 3 SEEDS & EVALUATE ON 8 HELD-OUT PERMS
# =====================================================================
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cal_doc = json.loads((DQ_OUT / "vision_calibration.json").read_text(encoding="utf-8"))
    with np.load(DATA / "joint-training.npz") as f:
        train_boards = f["raw"][:6144]
    # Evaluation split: `val` = 2,048 visual-calibration boards (joint-training.npz[6144:], disjoint from
    # WM training) with a distinct RNG stream, used for ALL architecture decisions; `test` = 2,048 held-out
    # boards (42 disjoint sign patches), run ONCE on the frozen final design.
    split = "val" if "--split=val" in sys.argv else "test"
    if split == "val":
        with np.load(DATA / "joint-training.npz") as f:
            test_boards = f["raw"][6144:]
        rng_base = 23000
    else:
        with np.load(OLD / "boards.npz") as f:
            test_boards = f["raw"]
        rng_base = 22000
    out_name = "path2_neural_epwm_val.json" if split == "val" else "path2_neural_epwm.json"

    pu_seeds = [int(s) for s in cal_doc["pu_seeds"]]  # [19101, 19102, 19103]
    pu_models = []
    for s in pu_seeds:
        m = FullBoardChangeCNN().to(device)
        m.load_state_dict(torch.load(DQ_OUT / "models" / f"fullboard_pu_s{s}.pt", map_location=device, weights_only=True))
        m.eval()
        pu_models.append((s, m))

    print(f"=== Path 2: End-to-End Neural Self-Calibrating EPWM (device={device}) ===", flush=True)
    print(f"  Disjoint splits: 6,144 train boards x 16 train perms | 2,048 test boards (42 disjoint signs) x 8 held-out perms", flush=True)

    # Train all 4 neural architectures x 3 seeds (paired 1-to-1 with the 3 frozen PU CNN seeds!)
    arch_specs = [
        ("passive_gru",      lambda: PassiveGRUWM(),           False),
        ("flat_transformer", lambda: FlatTransformerWM(),      False),
        ("epwm_no_self_cal", lambda: EPWM(use_self_cal=False), False),
        ("epwm_full",        lambda: EPWM(use_self_cal=True),  True),
    ]

    trained = {name: [] for name, _, _ in arch_specs}
    param_counts = {}
    ckpt_hashes = {}
    equiv_checks = {}

    eval_only = "--eval-only" in sys.argv
    retrain_epwm = "--retrain-epwm" in sys.argv
    refit_readouts = "--refit-readouts" in sys.argv
    for si, (pu_s, pu_m) in enumerate(pu_models):
        wm_seed = 21101 + si
        print(f"\n--- Seed {si + 1}/3 (PU CNN seed {pu_s}, WM seed {wm_seed}) ---", flush=True)
        bank = None if eval_only else build_train_score_bank(train_boards, pu_m, device, seed=21000 + si)

        for name, ctor, aug_flag in arch_specs:
            t_m = time.time()
            model = ctor().to(device)
            if name not in param_counts:
                param_counts[name] = dict(
                    wm_params=sum(p.numel() for p in model.wm_parameters()),
                    readout_params=sum(p.numel() for p in model.readout_parameters()),
                    total_params=sum(p.numel() for p in model.parameters()),
                )
            ckpt_p = MODELS_DIR / f"{name}_s{wm_seed}.pt"
            load_existing = (eval_only or (retrain_epwm and not name.startswith("epwm_"))) and ckpt_p.exists()
            if refit_readouts and ckpt_p.exists():
                sd = torch.load(ckpt_p, map_location=device, weights_only=True)
                wm_sd = {k: v for k, v in sd.items() if not k.startswith("q2_head.") and not k.startswith("q3_head.")}
                model.load_state_dict(wm_sd, strict=False)
                train_readouts_only(model, bank, aug_flag, seed=wm_seed, device=device)
                torch.save(model.state_dict(), ckpt_p)
                tag = "RefitRD"
            elif load_existing:
                model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
                model.eval()
                tag = "Loaded "
            else:
                train_neural_model(model, bank, aug_flag, seed=wm_seed, device=device)
                torch.save(model.state_dict(), ckpt_p)
                tag = "Trained"
            ckpt_hashes[ckpt_p.name] = sha256_short(ckpt_p)
            trained[name].append(model)

            eq_str = ""
            if isinstance(model, EPWM):
                eq = verify_permutation_equivariance(model, device)
                equiv_checks[f"{name}_s{wm_seed}"] = eq
                assert eq["q1_max_equiv_err"] < 1e-4 and eq["q2_max_invar_err"] < 1e-4 and eq["q3_max_invar_err"] < 1e-4
                eq_str = f" | equiv_err={eq['q1_max_equiv_err']:.1e}"
            print(f"  {tag} {name:18s} ({param_counts[name]['total_params']:,} params) in {time.time()-t_m:4.1f}s{eq_str}", flush=True)

    # Evaluate on N=256 paired held-out episodes x 3 seeds across ALL 6 visual shifts + remap_after_cal!
    print(f"\n=== {split.upper()} Evaluation (8 unseen perms, {len(test_boards)} {split} boards, N=256 x 3 seeds, B=2) ===", flush=True)
    eval_cases = [
        ("clean",                    "clean",                    False),
        ("noise_stale",              "noise_stale",              False),
        ("jitter_illum",             "jitter_illum",             False),
        ("combined_ood",             "combined_ood",             False),
        ("blur_dark_ood",            "blur_dark_ood",            False),
        ("action_only_artifact_ood", "action_only_artifact_ood", False),
        ("remap_after_cal",          "noise_stale",              True),
    ]
    n_ep = 256
    B = 2
    nc = NORM4[B]
    eval_out = {}

    for ci_idx, (cname, shift, do_remap) in enumerate(eval_cases):
        rng = np.random.default_rng(rng_base + ci_idx)
        s_true = rng.choice(6, size=n_ep, p=PRIOR6)
        b_idx = rng.integers(len(test_boards), size=n_ep)
        cal_perms = rng.choice(HELDOUT_PERM_IDS, size=n_ep)
        if do_remap:
            deploy_perms = np.array([
                next(q for q in range(24) if np.all(ALL_PERMS[q] != ALL_PERMS[p])) for p in cal_perms
            ])
        else:
            deploy_perms = cal_perms.copy()

        # Render exact actual 36x36x3 corrupted RGB frames for:
        #   (1) W=8 idle wait pairs per episode
        #   (2) C=8 sandbox calibration clicks (s_cal=0 x 4, s_cal=1 x 4) under cal_perms
        #   (3) B=2 room steps x 4 buttons under deploy_perms
        raw_w = np.repeat(test_boards[b_idx], 8, axis=0)
        bw, aw = corrupt_extended(raw_w, raw_w, shift, rng, is_wait=True)

        raw_sb = np.repeat(test_boards[b_idx], 8, axis=0)
        sb_doors = np.empty(n_ep * 8, dtype=np.int64)
        sb_ch = np.zeros(n_ep * 8, dtype=bool)
        idx = 0
        for i in range(n_ep):
            p = int(cal_perms[i])
            for st_i in range(8):
                sc_i = 0 if st_i < 4 else 1
                u = st_i % 4
                role = int(ALL_PERMS[p, u])
                sb_doors[idx] = role
                sb_ch[idx] = bool(rng.random() < PHYS4[sc_i, role])
                idx += 1
        raw_sa = render_physical_after(raw_sb, sb_doors, sb_doors == 3, sb_ch)
        bsb, asb = corrupt_extended(raw_sb, raw_sa, shift, rng, is_wait=False)

        raw_rb = np.repeat(test_boards[b_idx], B * 4, axis=0)
        rb_doors = np.empty(n_ep * B * 4, dtype=np.int64)
        rb_ch = np.zeros(n_ep * B * 4, dtype=bool)
        idx = 0
        for i in range(n_ep):
            p = int(deploy_perms[i])
            st_i = int(s_true[i])
            for t in range(B):
                for u in range(4):
                    role = int(ALL_PERMS[p, u])
                    rb_doors[idx] = role
                    rb_ch[idx] = bool(rng.random() < PHYS4[st_i, role])
                    idx += 1
        raw_ra = render_physical_after(raw_rb, rb_doors, rb_doors == 3, rb_ch)
        brb, arb = corrupt_extended(raw_rb, raw_ra, shift, rng, is_wait=False)

        # Evaluate ALL 4 neural architectures + Bayes-144 ceilings across all 3 seeds on IDENTICAL RGB frames!
        methods = (
            "passive_gru_adp", "passive_gru_fix",
            "flat_transformer_adp",
            "epwm_no_self_cal_adp",
            "epwm_full_adp", "epwm_full_fix", "epwm_full_replay",
            "bayes144_frozen", "bayes144_pu_deconv",
        )
        per_seed_aggs = {m: [] for m in methods}
        per_seed_ep_norm = {m: [] for m in methods}

        for si, (pu_s, pu_m) in enumerate(pu_models):
            w_sc = predict_full(pu_m, bw, aw, device).reshape(n_ep, 8)
            sb_sc = predict_full(pu_m, bsb, asb, device).reshape(n_ep, 8)
            cal0_sc = sb_sc[:, :4]
            cal1_sc = sb_sc[:, 4:]
            rm_sc = predict_full(pu_m, brb, arb, device).reshape(n_ep, B, 4)

            # Neural evaluations
            r_pg_a, _ = eval_neural_on_episodes(trained["passive_gru"][si], cal0_sc, cal1_sc, w_sc, rm_sc, s_true, deploy_perms, "adaptive", device, nc)
            r_pg_f, _ = eval_neural_on_episodes(trained["passive_gru"][si], cal0_sc, cal1_sc, w_sc, rm_sc, s_true, deploy_perms, "fixed", device, nc)
            r_tf_a, _ = eval_neural_on_episodes(trained["flat_transformer"][si], cal0_sc, cal1_sc, w_sc, rm_sc, s_true, deploy_perms, "adaptive", device, nc)
            r_ns_a, _ = eval_neural_on_episodes(trained["epwm_no_self_cal"][si], cal0_sc, cal1_sc, w_sc, rm_sc, s_true, deploy_perms, "adaptive", device, nc)
            r_ef_a, ef_seq = eval_neural_on_episodes(trained["epwm_full"][si], cal0_sc, cal1_sc, w_sc, rm_sc, s_true, deploy_perms, "adaptive", device, nc)
            r_ef_f, _ = eval_neural_on_episodes(trained["epwm_full"][si], cal0_sc, cal1_sc, w_sc, rm_sc, s_true, deploy_perms, "fixed", device, nc)
            r_ef_r, _ = eval_neural_on_episodes(trained["epwm_full"][si], cal0_sc, cal1_sc, w_sc, rm_sc, s_true, deploy_perms, np.roll(ef_seq, -1, axis=0), device, nc)

            # Exact 144-State Bayesian Ceilings (Frozen pooled_id AND Online W=8,A=8 Active+Wait PU Deconv)
            ci = cal_doc["pu_seeds"][str(pu_s)]
            edges = ci["soft4_edges"]
            base_ch = ci["soft4_channels"]["pooled_id"]
            w_bins = np.digitize(w_sc, edges)
            sb_bins = np.digitize(sb_sc, edges)
            rm_bins = np.digitize(rm_sc, edges)
            C144_frz = build_channel_tensor_144(base_ch)

            r_bf, r_bd = [], []
            for i in range(n_ep):
                st_i = int(s_true[i])
                p_cal = int(cal_perms[i])
                p_dep = int(deploy_perms[i])
                # Build (8, 4) cal_bins array expected by run_calibration_phase
                cb_mat = np.zeros((8, 4), dtype=np.int64)
                for st_k in range(8):
                    cb_mat[st_k, st_k % 4] = sb_bins[i, st_k]

                for b_mode in ("frozen", "deconv"):
                    C144 = C144_frz if b_mode == "frozen" else build_channel_tensor_144(
                        update_channel_pu_deconv(base_ch, w_bins[i], sb_bins[i])
                    )
                    b, cal_fee, _, _ = run_calibration_phase("sandbox_cal_c8", st_i, p_cal, C144, cb_mat, EQ_COSTS4, False)
                    fee = cal_fee
                    for t in range(B):
                        u = exact_dp_next_action(b, C144, B - t, PHYS144, STATE144_TARGET, STATE144_CF, nc, "delayed")
                        ob = int(rm_bins[i, t, u])
                        w = b * C144[:, u, ob]
                        sw = float(w.sum())
                        b = w / sw if sw > 0 else np.kron(np.full(24, 1.0 / 24.0), PRIOR6)
                        fee += float(EQ_COSTS4[u])
                    row = score_frozen_belief_episode(b, st_i, p_dep, fee, nc)
                    if b_mode == "frozen":
                        r_bf.append(row)
                    else:
                        r_bd.append(row)

            mapping = dict(
                passive_gru_adp=r_pg_a, passive_gru_fix=r_pg_f,
                flat_transformer_adp=r_tf_a, epwm_no_self_cal_adp=r_ns_a,
                epwm_full_adp=r_ef_a, epwm_full_fix=r_ef_f, epwm_full_replay=r_ef_r,
                bayes144_frozen=r_bf, bayes144_pu_deconv=r_bd,
            )
            for mk, rlist in mapping.items():
                per_seed_aggs[mk].append(aggregate_episodes(rlist))
                per_seed_ep_norm[mk].append([r["delayed_norm"] for r in rlist])

        # Aggregate across 3 seeds + paired layout-clustered 95% CIs
        ep_means = {mk: np.mean(per_seed_ep_norm[mk], axis=0) for mk in methods}
        aggs = {
            mk: {k: float(np.mean([x[k] for x in per_seed_aggs[mk]])) for k in per_seed_aggs[mk][0]}
            for mk in methods
        }
        aggs_std = {
            mk: float(np.std([x["delayed_norm"] for x in per_seed_aggs[mk]])) for mk in methods
        }
        cis = dict(
            epwm_full_minus_passive_gru=paired_bootstrap_ci(ep_means["epwm_full_adp"], ep_means["passive_gru_adp"], seed=22100 + ci_idx * 10),
            epwm_full_minus_flat_tf=paired_bootstrap_ci(ep_means["epwm_full_adp"], ep_means["flat_transformer_adp"], seed=22101 + ci_idx * 10),
            epwm_full_minus_no_self_cal=paired_bootstrap_ci(ep_means["epwm_full_adp"], ep_means["epwm_no_self_cal_adp"], seed=22102 + ci_idx * 10),
            epwm_full_adp_minus_fix=paired_bootstrap_ci(ep_means["epwm_full_adp"], ep_means["epwm_full_fix"], seed=22103 + ci_idx * 10),
            epwm_full_adp_minus_replay=paired_bootstrap_ci(ep_means["epwm_full_adp"], ep_means["epwm_full_replay"], seed=22104 + ci_idx * 10),
            epwm_full_minus_bayes_frozen=paired_bootstrap_ci(ep_means["epwm_full_adp"], ep_means["bayes144_frozen"], seed=22105 + ci_idx * 10),
            epwm_full_minus_bayes_deconv=paired_bootstrap_ci(ep_means["epwm_full_adp"], ep_means["bayes144_pu_deconv"], seed=22106 + ci_idx * 10),
        )
        eval_out[cname] = dict(
            shift=shift,
            remap=do_remap,
            methods=aggs,
            seed_std_delayed_norm=aggs_std,
            paired_cis=cis,
        )
        print(
            f"  [{cname:24s}] GRU={aggs['passive_gru_adp']['delayed_norm']*100:5.1f}% | "
            f"TF={aggs['flat_transformer_adp']['delayed_norm']*100:5.1f}% | "
            f"EPWM-NoCal={aggs['epwm_no_self_cal_adp']['delayed_norm']*100:5.1f}% | "
            f"EPWM-Full={aggs['epwm_full_adp']['delayed_norm']*100:5.1f}% "
            f"(fix={aggs['epwm_full_fix']['delayed_norm']*100:5.1f}%, rep={aggs['epwm_full_replay']['delayed_norm']*100:5.1f}%) | "
            f"BayesFrz={aggs['bayes144_frozen']['delayed_norm']*100:5.1f}% | "
            f"BayesDeconv={aggs['bayes144_pu_deconv']['delayed_norm']*100:5.1f}%",
            flush=True,
        )

    doc = dict(
        elapsed_sec=round(time.time() - t0, 2),
        device=str(device),
        train_perm_ids=TRAIN_PERM_IDS,
        heldout_perm_ids=HELDOUT_PERM_IDS,
        pu_seeds=pu_seeds,
        wm_seeds=[21101, 21102, 21103],
        n_episodes=n_ep,
        budget=B,
        param_counts=param_counts,
        ckpt_hashes=ckpt_hashes,
        equivariance_checks=equiv_checks,
        eval_cases=eval_out,
    )
    doc["split"] = split
    (OUT / out_name).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\nSaved Path 2 ({split}) results to {OUT / out_name} in {doc['elapsed_sec']}s")


if __name__ == "__main__":
    main()
