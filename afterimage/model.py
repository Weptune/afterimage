"""Compact deterministic recurrent state-space model."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .environment import Action
from .view_memory import ViewMemory, Views


class State(NamedTuple):
    memory: torch.Tensor
    latent: torch.Tensor
    views: Views | None = None
    context: torch.Tensor | None = None
    observed: bool = False
    obs_conf: torch.Tensor | None = None


class _CausalBlock(nn.Module):
    """Deterministic pre-LN causal self-attention block compatible with use_deterministic_algorithms(True)."""

    def __init__(self, d_model: int, nhead: int, d_ff: int):
        super().__init__()
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, T, H, D)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # (B, H, T, D)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        if attn_mask is not None:
            mask = mask | attn_mask
        if attn_bias is not None:
            # attn_bias has shape (B, 1, T, T) or (T, T); mask any -inf entries cleanly
            inf_mask = torch.isneginf(attn_bias)
            finite_bias = torch.where(inf_mask, torch.zeros_like(attn_bias), attn_bias)
            scores = scores + finite_bias
            mask = mask | inf_mask
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


def _epistemic_l0_mask(obs_flags: torch.Tensor) -> torch.Tensor | None:
    """Build causal (T, T) True=blocked mask for Layer 0 at post-gap recontact boundaries.

    ``obs_flags`` is a 1D bool tensor (T,) marking real observed tokens. Whenever an observed
    token appears *after* at least one imagined token, queries at or after that recontact
    token mask out all keys strictly preceding that latest recontact boundary in Layer 0.
    """
    t = int(obs_flags.shape[0])
    flags = obs_flags.tolist()
    seen_imag = False
    last_rec = -1
    rows = []
    any_block = False
    for i, is_obs in enumerate(flags):
        if is_obs:
            if seen_imag:
                last_rec = i
        else:
            seen_imag = True
        if last_rec > 0:
            rows.append([j < last_rec for j in range(t)])
            any_block = True
        else:
            rows.append([False] * t)
    if not any_block:
        return None
    return torch.tensor(rows, device=obs_flags.device, dtype=torch.bool)


def frame_precision(
    observation: torch.Tensor,
    *,
    c_lo: float = 0.045,
    c_hi: float = 0.105,
) -> torch.Tensor:
    """Intrinsic simulator-free structural visual precision in [0, 1] per frame (B, 1).

    Combines 4x4 block-averaged spatial contrast with spatial coherence
    ``var(pool(x)) / (var(x) + 1e-6)`` so both uniform gray fog (zero contrast) and
    high-frequency additive white noise / TV static (near-zero coherence) map to 0.0,
    while structured real scenes map cleanly to 1.0.
    """
    pooled = F.avg_pool2d(observation.float(), kernel_size=4, stride=4)
    v_raw = observation.float().var(dim=(1, 2, 3), unbiased=False)
    v_pool = pooled.var(dim=(1, 2, 3), unbiased=False)
    coherence = v_pool / (v_raw + 1e-6)
    signal = torch.sqrt(v_pool.clamp_min(0.0)) * coherence
    conf = ((signal - c_lo) / max(c_hi - c_lo, 1e-6)).clamp(0.0, 1.0)
    return conf.to(dtype=observation.dtype).unsqueeze(-1)


def _epistemic_v2_attn_bias(
    flags: torch.Tensor,
    *,
    alpha: float = 8.0,
    imag_thresh: float = 0.5,
) -> torch.Tensor | None:
    """Build batched (B, 1, T, T) transition-only, precision-weighted epistemic attention bias.

    ``flags`` has shape ``(B, T)`` with values in ``[0, 1]`` recording token sensory precision
    (``0.0`` for imagined or blank-fog tokens, ``(0, 1)`` for foggy observations, ``1.0`` for
    clear real observations). A position ``k`` is a post-gap recontact transition iff ``k > 0``,
    ``flags[b, k] > 0``, and ``flags[b, k - 1] < imag_thresh`` — so consecutive clear real
    frames (``R = 2, 4, 8``) never block each other. For each query ``i`` and earlier key
    ``j < i``, let ``g`` be the maximum transition precision at any ``k`` with ``j < k <= i``:
      * ``g == 0`` -> ``0.0`` (unblocked)
      * ``g >= 0.999`` -> ``-inf`` (exact hard block)
      * ``0 < g < 0.999`` -> ``-alpha * g`` (smooth precision-weighted logit penalty)
    """
    b, t = flags.shape
    if t <= 1:
        return None
    f_list = flags.detach().to(dtype=torch.float32).cpu().tolist()
    any_nonzero = False
    out = [[[0.0] * t for _ in range(t)] for _ in range(b)]
    for bi in range(b):
        row_f = f_list[bi]
        # Mark transition-only post-gap recontact strengths per position k
        trans = [0.0] * t
        for k in range(1, t):
            if row_f[k] > 0.0 and row_f[k - 1] < imag_thresh:
                trans[k] = float(row_f[k])
        if not any(v > 0.0 for v in trans):
            continue
        any_nonzero = True
        for i in range(t):
            max_g = 0.0
            for j in range(i - 1, -1, -1):
                if trans[j + 1] > max_g:
                    max_g = trans[j + 1]
                if max_g >= 0.999:
                    out[bi][i][j] = float("-inf")
                elif max_g > 0.0:
                    out[bi][i][j] = -alpha * max_g
    if not any_nonzero:
        return None
    return torch.tensor(out, device=flags.device, dtype=flags.dtype).unsqueeze(1)


class WorldModel(nn.Module):
    def __init__(self, shape, latent, hidden, channels, kind="recurrent", observation_head="plain",
                 view_memory=False, view_code_width=0, context_window=16, source_tags=False,
                 transformer_layers=2, transformer_heads=4, epistemic_l0_gate=False,
                 epistemic_gate_v2=False, epistemic_v2_alpha=8.0):
        super().__init__()
        height, width = shape
        if min(shape) < 8 or height % 8 or width % 8:
            raise ValueError("Observation height and width must be positive multiples of eight")
        if kind not in ("recurrent", "feedforward", "transformer"):
            raise ValueError(f"Unknown dynamics model {kind!r}")
        if observation_head not in ("plain", "layernorm"):
            raise ValueError(f"Unknown observation head {observation_head!r}")
        self.kind, self.hidden, self.latent = kind, hidden, latent
        self.context_window = int(context_window)
        self.source_tags = bool(source_tags)
        self.epistemic_l0_gate = bool(epistemic_l0_gate)
        self.epistemic_gate_v2 = bool(epistemic_gate_v2)
        self.epistemic_v2_alpha = float(epistemic_v2_alpha)
        self.view_memory = ViewMemory(width, height, view_code_width) if view_memory else None
        features = channels * 2
        base = (features, height // 8, width // 8)
        flattened = base[0] * base[1] * base[2]
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(channels, features, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(features, features, 4, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(flattened, latent),
        )
        head = [nn.Linear(latent + hidden, latent)]
        if observation_head == "layernorm":
            # Normalize each example independently and keep both arms parameter-matched.
            head.append(nn.LayerNorm(latent, elementwise_affine=False))
        self.posterior = nn.Sequential(*head, nn.Tanh())
        if kind == "recurrent":
            self.dynamics = nn.GRUCell(latent + len(Action), hidden)
        elif kind == "feedforward":
            self.dynamics = nn.Sequential(nn.Linear(latent + len(Action), hidden), nn.Tanh())
        else:
            self.token_in = nn.Linear(latent + len(Action) + 1, hidden)
            self.pos_emb = nn.Parameter(torch.zeros(1, self.context_window, hidden))
            nn.init.normal_(self.pos_emb, std=0.02)
            self.dynamics = nn.Sequential(*[
                _CausalBlock(hidden, transformer_heads, hidden) for _ in range(transformer_layers)
            ])
            self.ctx_norm = nn.LayerNorm(hidden)
        self.prior = nn.Sequential(nn.Linear(hidden, latent), nn.Tanh())
        self.decoder = nn.Sequential(
            nn.Linear(hidden + latent, flattened), nn.Unflatten(1, base), nn.SiLU(),
            nn.ConvTranspose2d(features, features, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(features, channels, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(channels, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def initial(self, observation):
        ctx = observation.new_zeros(observation.shape[0], 0, self.latent + len(Action) + 1) if self.kind == "transformer" else None
        return State(observation.new_zeros(observation.shape[0], self.hidden),
                     observation.new_zeros(observation.shape[0], self.latent),
                     self.view_memory.initial(observation) if self.view_memory else None,
                     ctx, False)

    def condition(self, observation, state):
        memory = state.memory if self.kind in ("recurrent", "transformer") else torch.zeros_like(state.memory)
        code = self.encoder(observation)
        if self.kind == "transformer" and self.epistemic_gate_v2 and self.source_tags:
            conf = frame_precision(observation).to(dtype=memory.dtype)  # (B, 1)
            if state.context is not None and state.context.shape[1] > 0:
                prev_imag = (state.context[:, -1, -1:] < 0.5).to(dtype=memory.dtype)
            else:
                prev_imag = torch.zeros_like(conf)
            # Decouple stale blind memory at imagined -> observed transition in proportion to precision
            decouple = prev_imag * conf
            mem_in = (1.0 - decouple) * memory
            z_post = self.posterior(torch.cat((code, mem_in), dim=-1))
            # Precision-weighted belief update: uninformative fog (conf=0) preserves prior state
            latent = conf * z_post + (1.0 - conf) * state.latent
            mem_out = mem_in
            return State(mem_out, latent,
                         self.view_memory.observe(state.views, observation) if self.view_memory else None,
                         state.context, True, conf)
        return State(memory, self.posterior(torch.cat((code, memory), dim=-1)),
                     self.view_memory.observe(state.views, observation) if self.view_memory else None,
                     state.context, True, None)

    def transition(self, state, action):
        encoded = F.one_hot(action, len(Action)).to(state.latent.dtype)
        if self.kind == "transformer":
            if self.epistemic_gate_v2 and self.source_tags and state.observed and state.obs_conf is not None:
                flag = state.obs_conf.to(device=state.latent.device, dtype=state.latent.dtype)
            else:
                flag_val = 1.0 if (self.source_tags and state.observed) else 0.0
                flag = state.latent.new_full((state.latent.shape[0], 1), flag_val)
            tok = torch.cat((state.latent, encoded, flag), dim=-1).unsqueeze(1)
            ctx = tok if (state.context is None or state.context.shape[1] == 0) else torch.cat((state.context, tok), dim=1)
            if ctx.shape[1] > self.context_window:
                ctx = ctx[:, -self.context_window:, :]
            h = self.token_in(ctx) + self.pos_emb[:, :ctx.shape[1], :]
            if self.epistemic_gate_v2 and self.source_tags:
                v2_bias = _epistemic_v2_attn_bias(ctx[:, :, -1], alpha=self.epistemic_v2_alpha)
                for blk in self.dynamics:
                    h = blk(h, attn_bias=v2_bias)
                h = self.ctx_norm(h)
            elif self.epistemic_l0_gate and self.source_tags:
                l0_mask = _epistemic_l0_mask(ctx[0, :, -1] > 0.5)
                for li, blk in enumerate(self.dynamics):
                    h = blk(h, l0_mask if li == 0 else None)
                h = self.ctx_norm(h)
            else:
                h = self.ctx_norm(self.dynamics(h))
            memory = torch.tanh(h[:, -1, :])
            return State(memory, self.prior(memory),
                         self.view_memory.advance(state.views, action) if self.view_memory else None,
                         ctx, False, None)
        values = torch.cat((state.latent, encoded), dim=-1)
        memory = self.dynamics(values, state.memory) if self.kind == "recurrent" else self.dynamics(values)
        return State(memory, self.prior(memory),
                     self.view_memory.advance(state.views, action) if self.view_memory else None,
                     None, False, None)

    def decode(self, state):
        fallback = self.decoder(torch.cat((state.memory, state.latent), dim=-1))
        return self.view_memory.read(state.views, fallback) if self.view_memory else fallback


def observation_tensor(frames, device):
    """Convert uint8 NHWC frames to float NCHW on the chosen device."""
    return torch.as_tensor(frames, device=device).permute(0, 3, 1, 2).float().div_(255)


def sequence_losses(model, frames, actions, *, reset=False, blind_steps=0, recontact_steps=0, redark_steps=0):
    """Predict frame t+1 before conditioning on it; backpropagate through the clip.

    When ``blind_steps > 0`` and ``recontact_steps == 0``, the final ``blind_steps``
    transitions run open-loop (original behavior).  When ``recontact_steps > 0`` and
    ``redark_steps == 0``, the blind gap ends ``recontact_steps`` steps before the end
    of the clip so the model experiences real sensory recontact during training.  When
    ``redark_steps > 0``, the clip runs ``initial_obs -> blind_1 -> recontact -> redark``
    so the loss directly supervises post-recontact dark rollout after sensory correction.
    """
    batch, count = frames.shape[:2]
    if redark_steps < 0 or recontact_steps < 0 or blind_steps < 0:
        raise ValueError("Blind, recontact, and redark steps must be non-negative")
    if reset and (blind_steps or redark_steps):
        raise ValueError("Blind/redark schedules require continuous recurrent state")
    if redark_steps > 0:
        if blind_steps < 1 or recontact_steps < 1 or (1 + blind_steps + recontact_steps + redark_steps > count - 1):
            raise ValueError("Redark schedule requires positive blind/recontact steps fitting inside count - 1")
    elif not 0 <= blind_steps < count or blind_steps + recontact_steps >= count:
        raise ValueError("Blind suffix requires a valid horizon and continuous recurrent state")
    normalized = observation_tensor(frames.flatten(0, 1), frames.device).unflatten(0, (batch, count))
    reconstruction, prediction = [], []
    state = model.initial(normalized[:, 0])
    if redark_steps > 0:
        redark_start = count - 1 - redark_steps
        recontact_start = redark_start - recontact_steps
        blind1_start = recontact_start - blind_steps
    else:
        blind_start = count - 1 - blind_steps - recontact_steps
        blind_end = count - 1 - recontact_steps
    for t in range(count - 1):
        current = normalized[:, t]
        if reset:
            state = model.initial(current)
        if redark_steps > 0:
            is_blind = (blind1_start <= t < recontact_start) or (t >= redark_start)
        else:
            is_blind = bool(blind_steps > 0 and blind_start < t <= blind_end)
        if not is_blind:
            state = model.condition(current, state)
            reconstruction.append(F.l1_loss(model.decode(state), current))
        state = model.transition(state, actions[:, t])
        prediction.append(F.l1_loss(model.decode(state), normalized[:, t + 1]))
    return torch.stack(reconstruction).mean(), torch.stack(prediction).mean()
