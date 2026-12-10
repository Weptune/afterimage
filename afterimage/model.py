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

    def __init__(self, d_model: int, nhead: int, d_ff: int, logit_cap: float | None = None):
        super().__init__()
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.logit_cap = None if logit_cap is None else float(logit_cap)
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
        if self.logit_cap is not None:
            scores = self.logit_cap * torch.tanh(scores / self.logit_cap)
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
    coh_power: float = 1.0,
) -> torch.Tensor:
    """Intrinsic simulator-free structural visual precision in [0, 1] per frame (B, 1).

    Combines 4x4 block-averaged spatial contrast with spatial coherence
    ``(var(pool(x)) / (var(x) + 1e-6)) ** coh_power`` so both uniform gray fog (zero contrast)
    and high-frequency additive white noise / TV static (near-zero coherence) map to 0.0,
    while structured real scenes map cleanly to 1.0.
    """
    pooled = F.avg_pool2d(observation.float(), kernel_size=4, stride=4)
    v_raw = observation.float().var(dim=(1, 2, 3), unbiased=False)
    v_pool = pooled.var(dim=(1, 2, 3), unbiased=False)
    coherence = (v_pool / (v_raw + 1e-6)).clamp(0.0, 1.0)
    if coh_power != 1.0:
        coherence = coherence.pow(coh_power)
    signal = torch.sqrt(v_pool.clamp_min(0.0)) * coherence
    conf = ((signal - c_lo) / max(c_hi - c_lo, 1e-6)).clamp(0.0, 1.0)
    return conf.to(dtype=observation.dtype).unsqueeze(-1)


def _relative_odometry_features(ctx_actions: torch.Tensor) -> torch.Tensor:
    """Compute (B, T, T, 4) relative motor-stream features (cos_dth, sin_dth, dx_loc, dy_loc) for (k, j).

    Uses ONLY the model's own action one-hot vectors already inside the KV context buffer
    (Action: FORWARD=0, BACKWARD=1, LEFT=2, RIGHT=3, WAIT=4) — zero simulator access.
    """
    b, t, _ = ctx_actions.shape
    a = ctx_actions.float()
    turn_delta = (a[:, :, int(Action.RIGHT)] - a[:, :, int(Action.LEFT)]) * (3.141592653589793 / 12.0)
    step_delta = a[:, :, int(Action.FORWARD)] - a[:, :, int(Action.BACKWARD)]
    # Heading before step m (theta[:, 0] = 0); step m moves along theta[:, m] then turns
    theta_steps = torch.cumsum(turn_delta, dim=1)
    theta = torch.cat((torch.zeros(b, 1, device=a.device, dtype=a.dtype), theta_steps[:, :-1]), dim=1)
    dx_step = step_delta * torch.cos(theta)
    dy_step = step_delta * torch.sin(theta)
    px_steps = torch.cumsum(dx_step, dim=1)
    py_steps = torch.cumsum(dy_step, dim=1)
    px = torch.cat((torch.zeros(b, 1, device=a.device, dtype=a.dtype), px_steps[:, :-1]), dim=1)
    py = torch.cat((torch.zeros(b, 1, device=a.device, dtype=a.dtype), py_steps[:, :-1]), dim=1)

    # Pairwise (k, j): k along dim 1, j along dim 2
    dth = theta.unsqueeze(2) - theta.unsqueeze(1)          # (B, T, T)
    cos_dth = torch.cos(dth)
    sin_dth = torch.sin(dth)
    dpx = px.unsqueeze(2) - px.unsqueeze(1)
    dpy = py.unsqueeze(2) - py.unsqueeze(1)
    th_j = theta.unsqueeze(1)
    dx_loc = (dpx * torch.cos(th_j) + dpy * torch.sin(th_j)) / 6.0
    dy_loc = (-dpx * torch.sin(th_j) + dpy * torch.cos(th_j)) / 6.0
    return torch.stack((cos_dth, sin_dth, dx_loc, dy_loc), dim=-1)


def _epistemic_v3_attn_bias(
    flags: torch.Tensor,
    s_kj: torch.Tensor | None = None,
    *,
    alpha: float = 12.0,
    imag_thresh: float = 0.5,
) -> torch.Tensor | None:
    """Vectorized differentiable (B, 1, T, T) transition-only epistemic attention bias.

    ``flags`` has shape ``(B, T)`` in ``[0, 1]`` (token sensory precision; blind tokens are 0.0).
    Optional ``s_kj`` has shape ``(B, T, T)`` in ``[0, 1]`` giving selective supersession weight
    of recontact transition ``k`` on earlier key ``j < k`` (defaults to 1.0 everywhere).
    For query ``i`` and key ``j < i``:
      ``eff[b, i, j] = max_{j < k <= i, k is transition} (flags[b, k] * s_kj[b, k, j])``
      ``bias[b, 0, i, j] = -alpha * eff[b, i, j]``
    Uses exact deterministic tensor ops (no cummax) for CUDA deterministic compatibility.
    """
    b, t = flags.shape
    if t <= 1:
        return None
    f = flags.float()
    # Transition k >= 1 where prev token was imagined/uninformative (< imag_thresh) and current > 0
    is_trans = torch.zeros(b, t, device=f.device, dtype=torch.bool)
    is_trans[:, 1:] = (f[:, 1:] > 0.0) & (f[:, :-1] < imag_thresh)
    if not bool(is_trans.any()):
        return None

    k_conf = torch.where(is_trans, f, torch.zeros_like(f))  # (B, T)
    if s_kj is None:
        contrib = k_conf.unsqueeze(2).expand(b, t, t)       # (B, T_k, T_j)
    else:
        contrib = k_conf.unsqueeze(2) * s_kj.float()        # (B, T_k, T_j)

    # Strictly j < k
    idx = torch.arange(t, device=f.device)
    strict_jk = (idx.view(t, 1) > idx.view(1, t)).unsqueeze(0)  # (1, T_k, T_j)
    contrib = torch.where(strict_jk, contrib, torch.zeros_like(contrib))

    # For each query i, take max over k with k <= i (100% deterministic on CPU & CUDA)
    le_ik = (idx.view(t, 1, 1) >= idx.view(1, t, 1))            # (T_i, T_k, 1)
    # Expand contrib to (B, T_i, T_k, T_j) -> amax over T_k
    eff = torch.where(le_ik.unsqueeze(0), contrib.unsqueeze(1), torch.zeros_like(contrib.unsqueeze(1))).amax(dim=2)
    return (-alpha * eff).to(dtype=flags.dtype).unsqueeze(1)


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
                 epistemic_gate_v2=False, epistemic_v2_alpha=8.0,
                 precision_c_lo=0.045, precision_c_hi=0.105, precision_coh_power=1.0,
                 epistemic_gate_v3=None, epistemic_v3_alpha=12.0, attn_logit_cap=None):
        super().__init__()
        height, width = shape
        if min(shape) < 8 or height % 8 or width % 8:
            raise ValueError("Observation height and width must be positive multiples of eight")
        if kind not in ("recurrent", "feedforward", "transformer"):
            raise ValueError(f"Unknown dynamics model {kind!r}")
        if observation_head not in ("plain", "layernorm"):
            raise ValueError(f"Unknown observation head {observation_head!r}")
        if epistemic_gate_v3 not in (None, "enc_conf", "selective", "selective_no_motor", "selective_no_content"):
            raise ValueError(f"Unknown epistemic_gate_v3 mode {epistemic_gate_v3!r}")
        self.kind, self.hidden, self.latent = kind, hidden, latent
        self.context_window = int(context_window)
        self.source_tags = bool(source_tags)
        self.epistemic_l0_gate = bool(epistemic_l0_gate)
        self.epistemic_gate_v2 = bool(epistemic_gate_v2)
        self.epistemic_v2_alpha = float(epistemic_v2_alpha)
        self.precision_c_lo = float(precision_c_lo)
        self.precision_c_hi = float(precision_c_hi)
        self.precision_coh_power = float(precision_coh_power)
        self.epistemic_gate_v3 = epistemic_gate_v3
        self.epistemic_v3_alpha = float(epistemic_v3_alpha)
        self.attn_logit_cap = None if attn_logit_cap is None else float(attn_logit_cap)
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
                _CausalBlock(hidden, transformer_heads, hidden, logit_cap=self.attn_logit_cap)
                for _ in range(transformer_layers)
            ])
            self.ctx_norm = nn.LayerNorm(hidden)
            if self.epistemic_gate_v3 is not None:
                self.conf_head = nn.Sequential(
                    nn.Linear(latent, 16),
                    nn.SiLU(),
                    nn.Linear(16, 1),
                )
                nn.init.constant_(self.conf_head[-1].bias, 2.0)
                if self.epistemic_gate_v3.startswith("selective"):
                    self.sel_q = nn.Linear(hidden, 16)
                    self.sel_k = nn.Linear(hidden, 16)
                    self.sel_mlp = nn.Sequential(
                        nn.Linear(16 + 5, 16),
                        nn.SiLU(),
                        nn.Linear(16, 1),
                    )
                    nn.init.constant_(self.sel_mlp[-1].bias, 0.0)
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
        if self.kind == "transformer" and self.source_tags and (self.epistemic_gate_v2 or self.epistemic_gate_v3 is not None):
            if self.epistemic_gate_v3 is not None:
                # Detach encoder code so conf_head cannot drive encoder into a dead-zone collapse
                conf = torch.sigmoid(self.conf_head(code.detach())).to(dtype=memory.dtype)  # (B, 1)
            else:
                conf = frame_precision(
                    observation,
                    c_lo=self.precision_c_lo,
                    c_hi=self.precision_c_hi,
                    coh_power=self.precision_coh_power,
                ).to(dtype=memory.dtype)
            if state.context is not None and state.context.shape[1] > 0:
                prev_imag = (state.context[:, -1, -1:] < 0.5).to(dtype=memory.dtype)
            else:
                prev_imag = torch.zeros_like(conf)
            # Decouple stale blind memory at imagined -> observed transition in proportion to precision
            decouple = prev_imag * conf
            mem_in = (1.0 - decouple) * memory
            z_post = self.posterior(torch.cat((code, mem_in), dim=-1))
            if self.epistemic_gate_v3 is not None:
                # During initial/continuous vision (prev_imag == 0), apply full posterior update so
                # encoder/posterior always train cleanly; gate belief update only at post-gap recontact.
                eff_w = prev_imag * conf + (1.0 - prev_imag)
                latent = eff_w * z_post + (1.0 - eff_w) * state.latent
                out_conf = eff_w
            else:
                latent = conf * z_post + (1.0 - conf) * state.latent
                out_conf = conf
            mem_out = mem_in
            return State(mem_out, latent,
                         self.view_memory.observe(state.views, observation) if self.view_memory else None,
                         state.context, True, out_conf)
        return State(memory, self.posterior(torch.cat((code, memory), dim=-1)),
                     self.view_memory.observe(state.views, observation) if self.view_memory else None,
                     state.context, True, None)

    def _compute_selective_weights(self, h: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """Compute (B, T, T) selective supersession weights s(k, j) in (0, 1) for mode='selective*'."""
        b, t, _ = h.shape
        qk = self.sel_q(h).unsqueeze(2) * self.sel_k(h).unsqueeze(1)  # (B, T_k, T_j, 16)
        if self.epistemic_gate_v3 == "selective_no_content":
            qk = torch.zeros_like(qk)
        odom = _relative_odometry_features(ctx[:, :, self.latent:self.latent + len(Action)]).to(dtype=h.dtype)
        if self.epistemic_gate_v3 == "selective_no_motor":
            odom = torch.zeros_like(odom)
        conf_j = ctx[:, :, -1].unsqueeze(1).expand(b, t, t).unsqueeze(-1).to(dtype=h.dtype)
        feat = torch.cat((qk, odom, conf_j), dim=-1)
        return torch.sigmoid(self.sel_mlp(feat).squeeze(-1))

    def transition(self, state, action):
        encoded = F.one_hot(action, len(Action)).to(state.latent.dtype)
        if self.kind == "transformer":
            if (self.epistemic_gate_v2 or self.epistemic_gate_v3 is not None) and self.source_tags and state.observed and state.obs_conf is not None:
                flag = state.obs_conf.to(device=state.latent.device, dtype=state.latent.dtype)
            else:
                flag_val = 1.0 if (self.source_tags and state.observed) else 0.0
                flag = state.latent.new_full((state.latent.shape[0], 1), flag_val)
            tok = torch.cat((state.latent, encoded, flag), dim=-1).unsqueeze(1)
            ctx = tok if (state.context is None or state.context.shape[1] == 0) else torch.cat((state.context, tok), dim=1)
            if ctx.shape[1] > self.context_window:
                ctx = ctx[:, -self.context_window:, :]
            h = self.token_in(ctx) + self.pos_emb[:, :ctx.shape[1], :]
            if self.epistemic_gate_v3 is not None and self.source_tags:
                s_kj = self._compute_selective_weights(h, ctx) if self.epistemic_gate_v3.startswith("selective") else None
                v3_bias = _epistemic_v3_attn_bias(ctx[:, :, -1], s_kj, alpha=self.epistemic_v3_alpha)
                for blk in self.dynamics:
                    h = blk(h, attn_bias=v3_bias)
                h = self.ctx_norm(h)
            elif self.epistemic_gate_v2 and self.source_tags:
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


def _corrupt_recontact_batch(clean: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Apply disclosed random training-time corruptions to a batch of recontact frames (B, C, H, W).

    Draws per-sample uniformly from 7 corruptions (zero held-out occluder leakage):
      0: blank gray fog (SNR=0.0)
      1: heavy fog (SNR=0.25)
      2: moderate fog (SNR=0.50)
      3: light Gaussian noise (sigma=0.05)
      4: moderate Gaussian noise (sigma=0.15)
      5: heavy Gaussian noise (sigma=0.30)
      6: pure TV static (gray + sigma=0.30)
    Targets remain the clean ground-truth frames so precision heads learn strictly from pixel loss.
    """
    b = clean.shape[0]
    out = clean.clone()
    gray = 128.0 / 255.0
    choices = torch.randint(0, 7, (b,), device=clean.device, generator=generator)
    noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
    for i in range(b):
        c_id = int(choices[i].item())
        if c_id == 0:
            out[i] = gray
        elif c_id == 1:
            out[i] = 0.25 * clean[i] + 0.75 * gray
        elif c_id == 2:
            out[i] = 0.50 * clean[i] + 0.50 * gray
        elif c_id == 3:
            out[i] = (clean[i] + 0.05 * noise[i]).clamp(0.0, 1.0)
        elif c_id == 4:
            out[i] = (clean[i] + 0.15 * noise[i]).clamp(0.0, 1.0)
        elif c_id == 5:
            out[i] = (clean[i] + 0.30 * noise[i]).clamp(0.0, 1.0)
        else:
            out[i] = (gray + 0.30 * noise[i]).clamp(0.0, 1.0)
    return out


def _partial_mismatch_frames(frames_norm: torch.Tensor, actions: torch.Tensor, recontact_t: int, mask_b: torch.Tensor) -> torch.Tensor:
    """Create disclosed self-supervised partial-mismatch training inputs from in-batch clips.

    For selected batch items ``mask_b`` (bool, shape (B,)), replaces pre-recontact observed
    frames ``t < recontact_t`` whose heading is within +/-45 deg of the recontact heading
    (cos(dtheta) > 0.7) with the shifted batch clip ``(b + 1) % B``, while keeping out-of-cone
    observed frames (cos(dtheta) <= 0.7) from the original clip ``b``. Targets remain 100%
    clean clip ``b``. Zero simulator wall labels; uses only batch actions.
    """
    b, count = frames_norm.shape[:2]
    if b < 2 or not bool(mask_b.any()):
        return frames_norm
    out = frames_norm.clone()
    shifted = torch.roll(frames_norm, shifts=-1, dims=0)
    # Integrate heading from actions[:, :recontact_t]
    a_pre = actions[:, :recontact_t]
    dth_step = ((a_pre == int(Action.RIGHT)).float() - (a_pre == int(Action.LEFT)).float()) * (3.141592653589793 / 12.0)
    theta_steps = torch.cumsum(dth_step, dim=1)
    theta = torch.cat((torch.zeros(b, 1, device=frames_norm.device), theta_steps), dim=1)  # (B, recontact_t+1)
    th_rec = theta[:, recontact_t:recontact_t + 1]
    same_cone = (torch.cos(theta[:, :recontact_t] - th_rec) > 0.7)  # (B, recontact_t)
    replace_bt = mask_b.unsqueeze(1) & same_cone                    # (B, recontact_t)
    out[:, :recontact_t] = torch.where(replace_bt.view(b, recontact_t, 1, 1, 1), shifted[:, :recontact_t], out[:, :recontact_t])
    return out


def sequence_losses(model, frames, actions, *, reset=False, blind_steps=0, recontact_steps=0, redark_steps=0,
                    corrupt_recontact_prob=0.0, partial_mismatch_prob=0.0, corrupt_generator=None,
                    train_conf_loss=True):
    """Predict frame t+1 before conditioning on it; backpropagate through the clip.

    When ``blind_steps > 0`` and ``recontact_steps == 0``, the final ``blind_steps``
    transitions run open-loop (original behavior).  When ``recontact_steps > 0`` and
    ``redark_steps == 0``, the blind gap ends ``recontact_steps`` steps before the end
    of the clip so the model experiences real sensory recontact during training.  When
    ``redark_steps > 0``, the clip runs ``initial_obs -> blind_1 -> recontact -> redark``
    so the loss directly supervises post-recontact dark rollout after sensory correction.
    When ``corrupt_recontact_prob > 0`` (training only), recontact input frames are randomly
    corrupted while reconstruction and prediction targets remain the clean ground-truth frames;
    for ``epistemic_gate_v3`` models, ``conf_head`` receives a purely self-supervised target
    comparing encoder-only vs prior-state L1 error against the clean frame (zero wall labels).
    When ``partial_mismatch_prob > 0`` (training only), pre-recontact frames facing the same
    cone as the recontact view are swapped from another in-batch clip while out-of-cone frames
    and all targets stay from the original clip, exposing selective gates to partial revision.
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
    reconstruction, prediction, conf_losses = [], [], []
    if redark_steps > 0:
        redark_start = count - 1 - redark_steps
        recontact_start = redark_start - recontact_steps
        blind1_start = recontact_start - blind_steps
    else:
        blind_start = count - 1 - blind_steps - recontact_steps
        blind_end = count - 1 - recontact_steps
        recontact_start = blind_end + 1 if recontact_steps > 0 else count

    obs_source = normalized
    mismatch_mask = torch.zeros(batch, device=frames.device, dtype=torch.bool)
    if partial_mismatch_prob > 0.0 and batch >= 2 and recontact_start < count:
        mismatch_mask = (torch.rand((batch,), device=frames.device, generator=corrupt_generator) < partial_mismatch_prob)
        obs_source = _partial_mismatch_frames(normalized, actions, recontact_start, mismatch_mask)

    state = model.initial(obs_source[:, 0])
    for t in range(count - 1):
        current_target = normalized[:, t]
        current_obs = obs_source[:, t]
        if reset:
            state = model.initial(current_obs)
        if redark_steps > 0:
            is_blind = (blind1_start <= t < recontact_start) or (t >= redark_start)
            is_recontact = (recontact_start <= t < redark_start)
        else:
            is_blind = bool(blind_steps > 0 and blind_start < t <= blind_end)
            is_recontact = bool(recontact_steps > 0 and t > blind_end)
        if not is_blind:
            obs_in = current_obs
            if is_recontact and corrupt_recontact_prob > 0.0:
                # Never corrupt the same clip that has a partial mismatch so recontact teaches clean correction
                c_mask = (torch.rand((batch,), device=current_obs.device, generator=corrupt_generator) < corrupt_recontact_prob) & (~mismatch_mask)
                if bool(c_mask.any()):
                    corrupted = _corrupt_recontact_batch(current_obs, generator=corrupt_generator)
                    obs_in = torch.where(c_mask.view(batch, 1, 1, 1), corrupted, current_obs)
            if train_conf_loss and is_recontact and getattr(model, "epistemic_gate_v3", None) is not None and model.source_tags:
                # Self-supervised confidence target: fraction of visual error explained by obs_in
                # relative to an uninformative blank-gray observation (zero wall labels / thresholds).
                with torch.no_grad():
                    zeros_mem = torch.zeros_like(state.memory)
                    gray_obs = torch.full_like(obs_in, 128.0 / 255.0)
                    z_fresh = model.posterior(torch.cat((model.encoder(obs_in), zeros_mem), dim=-1))
                    z_gray = model.posterior(torch.cat((model.encoder(gray_obs), zeros_mem), dim=-1))
                    dec_fresh = model.decoder(torch.cat((zeros_mem, z_fresh), dim=-1))
                    dec_gray = model.decoder(torch.cat((zeros_mem, z_gray), dim=-1))
                    err_obs = (dec_fresh - current_target).abs().mean(dim=(1, 2, 3))
                    err_gray = (dec_gray - current_target).abs().mean(dim=(1, 2, 3))
                    conf_tgt = ((err_gray - err_obs) / (0.70 * err_gray + 1e-4)).clamp(0.0, 1.0).unsqueeze(-1)
                conf_logit = model.conf_head(model.encoder(obs_in).detach())
                conf_losses.append(F.binary_cross_entropy_with_logits(conf_logit.float(), conf_tgt.float()))
            state = model.condition(obs_in, state)
            # Reconstruct against clean input for pre-gap obs (or clean target at recontact)
            rec_tgt = current_target if is_recontact else current_obs
            reconstruction.append(F.l1_loss(model.decode(state), rec_tgt))
        state = model.transition(state, actions[:, t])
        # During pre-gap on mismatched clips, predict obs_source so pre-gap dynamics stay coherent;
        # from recontact onward, always predict clean target clip!
        pred_tgt = normalized[:, t + 1] if (t >= recontact_start - 1) else obs_source[:, t + 1]
        if is_blind and t < recontact_start - 1:
            pred_tgt = obs_source[:, t + 1]
        prediction.append(F.l1_loss(model.decode(state), pred_tgt))
    rec_loss = torch.stack(reconstruction).mean()
    pred_loss = torch.stack(prediction).mean()
    if conf_losses:
        pred_loss = pred_loss + 0.1 * torch.stack(conf_losses).mean().to(dtype=pred_loss.dtype)
    return rec_loss, pred_loss
