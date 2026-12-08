"""Inference-time KV provenance policies for Causal Transformer world models.

Provides four inference-time policies applied at real sensory recontact without
modifying trained checkpoint weights or breaking positional alignment:

  * ``standard``: Unmodified sliding KV context (baseline).
  * ``provenance_mask``: Tracks per-token provenance (observed vs. imagined). When a real
    observation arrives, marks all prior imagined tokens in the KV context as stale and
    masks their keys in causal self-attention softmax for all subsequent (non-stale) queries,
    while preserving earlier real observed tokens and exact positional embeddings.
  * ``kv_flush``: Clears ``state.context`` immediately after ``condition()`` at recontact,
    starting a fresh KV window from the recontact observation while leaving ``condition()``
    itself untouched.
  * ``full_reset``: Zeroes ``state.memory`` and clears ``state.context`` immediately before
    ``condition()`` at recontact, eliminating both recurrent-memory and KV-context carryover.
"""

from __future__ import annotations

import copy
from typing import Literal

import numpy as np
import torch
from torch.nn import functional as F

from . import contamination as c
from .environment import Action
from .model import State, WorldModel

KVPolicy = Literal["standard", "provenance_mask", "l0_flush", "kv_flush", "full_reset"]
KV_POLICIES: tuple[KVPolicy, ...] = ("standard", "provenance_mask", "l0_flush", "kv_flush", "full_reset")


def _causal_block_masked(block, x: torch.Tensor, key_ignore_mask: torch.Tensor | None) -> torch.Tensor:
    """Run one ``_CausalBlock`` with an optional per-position ``key_ignore_mask`` (shape ``(T,)``).

    Non-stale query positions (``~key_ignore_mask[i]``) are forbidden from attending to stale
    key positions (``key_ignore_mask[j]``), in addition to standard causal masking (``j > i``).
    Stale query positions keep standard causal masking so no softmax row is ever all ``-inf``,
    and because no non-stale query ever attends to a stale key at any layer, stale tokens
    contribute exact zero gradient/activation to every post-recontact output.
    """
    b, t, d = x.shape
    h = block.norm1(x)
    qkv = block.qkv(h).view(b, t, 3, block.nhead, block.head_dim)
    q, k, v = qkv.unbind(dim=2)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    scores = torch.matmul(q, k.transpose(-2, -1)) * (block.head_dim ** -0.5)
    mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
    if key_ignore_mask is not None and bool(key_ignore_mask.any()):
        km = key_ignore_mask.to(device=x.device, dtype=torch.bool)
        if km.shape != (t,):
            raise ValueError(f"Expected key_ignore_mask shape ({t},), got {tuple(km.shape)}")
        stale_block = (~km).unsqueeze(1) & km.unsqueeze(0)
        mask = mask | stale_block
    scores = scores.masked_fill(mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
    x = x + block.proj(out)
    x = x + block.ffn(block.norm2(x))
    return x


def transformer_transition_masked(
    model: WorldModel,
    state: State,
    action: torch.Tensor,
    key_ignore_mask: torch.Tensor | None = None,
    *,
    mask_layers: set[int] | None = None,
) -> State:
    """Run ``WorldModel.transition`` for ``kind=='transformer'`` with optional stale-key masking.

    ``key_ignore_mask`` aligns with the post-append sliding context window ``ctx`` (length ``T``).
    When ``mask_layers`` is provided, masking is applied only in those layer indices (e.g. ``{0}``
    for ``l0_flush``). When ``key_ignore_mask`` is ``None`` or all-False, outputs match
    ``model.transition`` identically.
    """
    if model.kind != "transformer":
        raise ValueError(f"transformer_transition_masked requires kind='transformer', got {model.kind!r}")
    encoded = F.one_hot(action, len(Action)).to(state.latent.dtype)
    flag_val = 1.0 if (model.source_tags and state.observed) else 0.0
    flag = state.latent.new_full((state.latent.shape[0], 1), flag_val)
    tok = torch.cat((state.latent, encoded, flag), dim=-1).unsqueeze(1)
    ctx = tok if (state.context is None or state.context.shape[1] == 0) else torch.cat((state.context, tok), dim=1)
    if ctx.shape[1] > model.context_window:
        ctx = ctx[:, -model.context_window:, :]
    if key_ignore_mask is not None and len(key_ignore_mask) > model.context_window:
        key_ignore_mask = key_ignore_mask[-model.context_window:]
    h = model.token_in(ctx) + model.pos_emb[:, :ctx.shape[1], :]
    for li, block in enumerate(model.dynamics):
        use_mask = key_ignore_mask if (mask_layers is None or li in mask_layers) else None
        h = _causal_block_masked(block, h, use_mask)
    h = model.ctx_norm(h)
    memory = torch.tanh(h[:, -1, :])
    return State(
        memory,
        model.prior(memory),
        model.view_memory.advance(state.views, action) if model.view_memory else None,
        ctx,
        False,
    )


class ProvenanceAgent:
    """Wrapper around ``contamination.Agent`` tracking per-token provenance for Transformer KV policies."""

    def __init__(self, agent: c.Agent, *, policy: KVPolicy = "standard",
                 ctx_imagined: list[bool] | None = None,
                 ctx_stale: list[bool] | None = None):
        if policy not in KV_POLICIES:
            raise ValueError(f"Unknown KV policy {policy!r}")
        self.agent = agent
        self.model: WorldModel = agent.predictor._model
        self.policy: KVPolicy = policy
        ctx_len = 0 if (agent.state is None or agent.state.context is None) else int(agent.state.context.shape[1])
        self.ctx_imagined: list[bool] = list(ctx_imagined) if ctx_imagined is not None else [False] * ctx_len
        self.ctx_stale: list[bool] = list(ctx_stale) if ctx_stale is not None else [False] * ctx_len
        if len(self.ctx_imagined) != ctx_len or len(self.ctx_stale) != ctx_len:
            raise ValueError("Provenance masks must match current state.context length")

    @classmethod
    def from_blind_prefix(cls, base_agent: c.Agent, *, policy: KVPolicy = "standard",
                          observe_steps: int = c.OBSERVE_STEPS + 1) -> "ProvenanceAgent":
        """Initialize from a blind-end agent produced by ``matched_history._run_prefix``.

        ``observe_steps`` defaults to ``OBSERVE_STEPS + 1 = 5`` because the four observed
        transitions plus the first blind transition (which starts from the final real
        observation) all encode real observations (``flag == 1.0`` on source-tagged models).
        """
        ag = copy.deepcopy(base_agent)
        if ag.state is None or ag.state.context is None:
            return cls(ag, policy=policy, ctx_imagined=[], ctx_stale=[])
        ctx_len = int(ag.state.context.shape[1])
        obs_n = min(observe_steps, ctx_len)
        ctx_imagined = [False] * obs_n + [True] * (ctx_len - obs_n)
        ctx_stale = [False] * ctx_len
        return cls(ag, policy=policy, ctx_imagined=ctx_imagined, ctx_stale=ctx_stale)

    @property
    def state(self) -> State:
        return self.agent.state

    @state.setter
    def state(self, val: State):
        self.agent.state = val

    def features(self) -> np.ndarray:
        return self.agent.features()

    def clone(self) -> "ProvenanceAgent":
        return ProvenanceAgent(
            copy.deepcopy(self.agent),
            policy=self.policy,
            ctx_imagined=list(self.ctx_imagined),
            ctx_stale=list(self.ctx_stale),
        )

    def _empty_ctx(self) -> torch.Tensor:
        return self.agent.state.context[:, :0, :]

    def see(self, obs: c.Observation) -> None:
        if self.model.kind == "transformer" and self.agent.state is not None:
            if self.policy == "full_reset":
                self.agent.state = self.agent.state._replace(
                    memory=torch.zeros_like(self.agent.state.memory),
                    context=self._empty_ctx(),
                )
                self.ctx_imagined = []
                self.ctx_stale = []
        self.agent.see(obs)
        if self.model.kind == "transformer" and self.agent.state is not None:
            if self.policy == "kv_flush":
                self.agent.state = self.agent.state._replace(context=self._empty_ctx())
                self.ctx_imagined = []
                self.ctx_stale = []
            elif self.policy == "provenance_mask":
                # Discredit all prior imagined tokens upon receiving a fresh real observation.
                self.ctx_stale = [s or im for s, im in zip(self.ctx_stale, self.ctx_imagined)]
            elif self.policy == "l0_flush":
                # Block all pre-recontact tokens in Layer 0 only, keeping deeper layers open.
                self.ctx_stale = [True] * len(self.ctx_stale)

    def _next_masks(self, was_observed: bool) -> tuple[list[bool], list[bool]]:
        new_im = self.ctx_imagined + [not was_observed]
        new_st = self.ctx_stale + [False]
        win = self.model.context_window
        if len(new_im) > win:
            new_im = new_im[-win:]
            new_st = new_st[-win:]
        return new_im, new_st

    def imagine(self, action: int | Action) -> None:
        act = Action(action)
        self.agent.ledger.act(act)
        if self.model.kind != "transformer" or self.policy == "standard":
            self.agent.state, _ = self.agent.predictor.predict(self.agent.state, act)
            if self.model.kind == "transformer":
                was_obs = bool(self.agent.state.observed) if self.agent.state is not None else False
                # Track for consistency (note: agent.state already updated above)
                # Use length alignment only when standard.
                ctx_len = int(self.agent.state.context.shape[1])
                self.ctx_imagined = (self.ctx_imagined + [not was_obs])[-ctx_len:]
                self.ctx_stale = (self.ctx_stale + [False])[-ctx_len:]
        else:
            was_obs = bool(self.agent.state.observed)
            new_im, new_st = self._next_masks(was_obs)
            device = self.agent.state.latent.device
            act_t = torch.tensor([int(act)], device=device, dtype=torch.long)
            mask_t = torch.tensor(new_st, device=device, dtype=torch.bool) if self.policy in ("provenance_mask", "l0_flush") else None
            mask_layers = {0} if self.policy == "l0_flush" else None
            with torch.inference_mode():
                self.agent.state = transformer_transition_masked(
                    self.model, self.agent.state, act_t, mask_t, mask_layers=mask_layers
                )
            self.ctx_imagined = new_im
            self.ctx_stale = new_st
        self.agent.trace.append(("imagine", int(act)))

    def native_forecast_errors(self, truth_frame_u8: np.ndarray) -> dict[str, float]:
        """Score decoded state and 1-step Action.WAIT visual forecast under the active KV policy."""
        target = truth_frame_u8.astype(np.float64) / 255.0
        w = target.shape[1]
        c0, c1 = w // 3, (2 * w) // 3
        with torch.inference_mode():
            dec = self.model.decode(self.agent.state)[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)
            branch = self.clone()
            branch.imagine(Action.WAIT)
            nxt = self.model.decode(branch.state)[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)
        return {
            "decode_mse_full": float(np.mean((dec - target) ** 2)),
            "decode_mse_center": float(np.mean((dec[:, c0:c1] - target[:, c0:c1]) ** 2)),
            "native_mse_full": float(np.mean((nxt - target) ** 2)),
            "native_mse_center": float(np.mean((nxt[:, c0:c1] - target[:, c0:c1]) ** 2)),
        }

    def off_heading_latent_reads(self, latent_probe, offsets=(-6, -2, 2, 6)) -> dict[str, float]:
        h_dim = self.model.hidden
        out = {}
        for o in offsets:
            branch = self.clone()
            for _ in range(abs(o)):
                branch.imagine(c.turn_action(o))
            out[str(o)] = float(latent_probe(branch.features()[h_dim:]))
        return out
