"""Gate B1 Autoregressive Counterfactual World Model with Separate Observation & Branch Memory Banks.

Implements all 6 matched neural world model variants in one unified, capacity-matched architecture:
  1. `dense_mem`       : Full 196-patch self-attention + 8 private writable branch memory slots
  2. `dense_nomem`     : Full 196-patch self-attention, NO branch memory slots (Markov spatial grid)
  3. `persistent_mem`  : Afterimage — k=32 exact KV-replace into autoregressive reference R(t) +
                         persistent spatial residuals Z_b(t) = R(t) + Delta_b(t) + 8 branch memory slots
  4. `strict_mem`      : k=32 exact KV-replace into R(t) (reset inactive patches to R(t)) + 8 branch memory slots
  5. `persistent_nomem`: k=32 exact KV-replace + persistent spatial residuals, NO branch memory slots
  6. `active_only_mem` : k=32 local self-attention over active patches ONLY (no ref KV) + 8 branch memory slots

Architectural integrity guarantees (all unit-tested):
  - Immutable Observation Bank (`M_obs`) is updated ONLY by `observe_step` and NEVER mutated during imagination.
  - Writable Per-Branch Memory (`M_branch`) is initialized by cloning `M_obs` at fork time and updated independently
    per branch via gated cross-attention from active spatial tokens + action embeddings.
  - Explicit Memory Read Path: active spatial queries attend directly to `[K_spatial, K_mem]` in every Transformer
    layer, enabling active tokens to read private branch memory even when hidden-region patches are excluded.
  - Visual-Only Outcome Readouts: collision, emergence, and exit-position heads read STRICTLY from the
    autoregressively imagined terminal DINOv2 patch grid `Z_hat(H)` (no side-channel skip from `M_branch`),
    so branch memory can only succeed by causally rendering the hidden collision outcome into DINOv2 patch space.
  - Supports exact causal interventions at the silent cut `t_cut`: `none`, `erase_mem`, `reset_mem_ref`,
    `swap_mem`, `clear_delta`, `swap_delta`, and `force_mask_arch`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

N_PATCH = 196
GRID = 14
D_DINO = 384


def _make_pos2d(device: torch.device) -> torch.Tensor:
    gy, gx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, GRID, device=device),
        torch.linspace(-1.0, 1.0, GRID, device=device),
        indexing="ij",
    )
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (196, 2)


class ActionEncoder(nn.Module):
    """Step-local action encoder taking standardized (a_t, a_t - a_{t-1}) + sinusoidal harmonics -> D_model.

    Resolving centimeter-scale push offsets (e.g. +-1.1 cm oblique strikes) cleanly without any action-history shortcut.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.register_buffer("act_scale", torch.tensor([0.25, 0.08, 0.15, 0.05], dtype=torch.float32))
        freqs = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32) * math.pi
        self.register_buffer("freqs", freqs)
        in_dim = 4 + 4 * len(freqs) * 2  # 4 + 32 = 36
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, a_t: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        raw = torch.cat([a_t, a_t - a_prev], dim=-1) / self.act_scale.to(a_t.device)
        angles = raw[..., None] * self.freqs.to(a_t.device)
        emb = torch.cat([raw, torch.sin(angles).flatten(-2), torch.cos(angles).flatten(-2)], dim=-1)
        return self.net(emb)


class SparseMemTransformerBlock(nn.Module):
    """Transformer block supporting Dense, Exact KV-Replace, and Active-Only + Explicit Memory Slot Read."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, mlp_ratio: float = 3.0, use_memory: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_memory = use_memory

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        if use_memory:
            # Dedicated unobstructed Memory-Read Cross-Attention (zero dilution by 196 static background patches!)
            self.mem_q_norm = nn.LayerNorm(d_model)
            self.mem_kv_norm = nn.LayerNorm(d_model)
            self.mem_q = nn.Linear(d_model, d_model)
            self.mem_kv = nn.Linear(d_model, 2 * d_model)
            self.mem_proj = nn.Linear(d_model, d_model)
            self.mem_scale = nn.Parameter(torch.tensor(0.5))

        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        b, n, _ = t.shape
        return t.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        ref_kv: torch.Tensor | None = None,
        ids: torch.Tensor | None = None,
        mem: torch.Tensor | None = None,
        sparse_mode: str = "dense",
        return_mem_attn_mass: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        b, n, d = x.shape
        q, kv_sp = self.qkv(self.norm1(x)).split([d, 2 * d], dim=-1)

        if ref_kv is not None and sparse_mode in ("persistent", "strict"):
            if ref_kv.shape[0] == 1:
                kv_base = ref_kv.expand(b, -1, -1).clone()
            elif ref_kv.shape[0] == b:
                kv_base = ref_kv.clone()
            else:
                kv_base = ref_kv.repeat_interleave(b // ref_kv.shape[0], dim=0)
            kv_grid = kv_base.scatter_(
                1, ids[..., None].expand(-1, -1, 2 * d), kv_sp
            )
        else:
            kv_grid = kv_sp

        k_sp, v_sp = kv_grid.chunk(2, dim=-1)
        attn = F.scaled_dot_product_attention(
            self._split_heads(q), self._split_heads(k_sp), self._split_heads(v_sp)
        ).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(attn)

        # Explicit unobstructed Memory Read Path from private branch memory slots `M_branch`
        mem_mass = None
        if self.use_memory and mem is not None:
            qm = self._split_heads(self.mem_q(self.mem_q_norm(x)))
            km, vm = self.mem_kv(self.mem_kv_norm(mem)).chunk(2, dim=-1)
            m_ctx = F.scaled_dot_product_attention(
                qm, self._split_heads(km), self._split_heads(vm)
            ).transpose(1, 2).reshape(b, n, d)
            m_delta = self.mem_scale * self.mem_proj(m_ctx)
            if return_mem_attn_mass:
                # Report normalized relative memory read contribution ||m_delta|| / (||x|| + ||m_delta||)
                mn = m_delta.float().norm(dim=-1).mean(dim=-1)
                xn = x.float().norm(dim=-1).mean(dim=-1) + 1e-6
                mem_mass = mn / (xn + mn)
            x = x + m_delta

        x = x + self.ff(self.norm2(x))
        return x, kv_grid, mem_mass


class BranchMemoryWriter(nn.Module):
    """Explicit gated cross-attention memory writer with retain-by-default prior.

    Updates `M_{t+1} = (1 - g_t) * M_t + g_t * M_cand`, where `M_cand` cross-attends from
    memory slots to `[tokens, delta_tok]` + action token, so moving objects immediately stand out
    above static background patches, while stationary delays keep `g_t` low to retain memory unchanged.
    """

    def __init__(self, d_model: int = 256, n_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_norm = nn.LayerNorm(d_model)
        self.tok_fuse = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, d_model))
        self.kv_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.cand_ff = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        # Per-slot scalar write gate g_t in (0, 1) using BOTH max and mean spatial change!
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 4, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        # Balanced initial write gate (0.50 on active steps); stationary-delay copy rule enforces exact 0.0 during silent delays!
        nn.init.constant_(self.gate_net[-1].bias, 0.0)

    def forward(
        self,
        mem: torch.Tensor,      # (B, S, D)
        tokens: torch.Tensor,   # (B, K, D) active spatial tokens (or full 196 for dense)
        delta_tok: torch.Tensor,# (B, K, D) step token change (tokens_out - tokens_in)
        act_emb: torch.Tensor,  # (B, D)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, s, d = mem.shape
        fused_tok = self.tok_fuse(torch.cat([tokens, delta_tok], dim=-1))
        kv_in = torch.cat([fused_tok, act_emb[:, None, :]], dim=1)  # (B, K+1, D)
        q = self.q_proj(self.q_norm(mem)).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(self.kv_norm(kv_in)).chunk(2, dim=-1)
        k = k.view(b, -1, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, -1, self.n_heads, self.head_dim).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, d)
        cand = mem + self.out_proj(ctx)
        cand = cand + self.cand_ff(cand)

        abs_d = delta_tok.abs()
        tok_mean = abs_d.mean(dim=1, keepdim=True).expand(-1, s, -1)
        tok_max = abs_d.max(dim=1, keepdim=True).values.expand(-1, s, -1)
        act_exp = act_emb[:, None, :].expand(-1, s, -1)
        g = torch.sigmoid(self.gate_net(torch.cat([mem, tok_mean, tok_max, act_exp], dim=-1)))  # (B, S, 1)
        mem_next = (1.0 - g) * mem + g * cand
        return mem_next, g.squeeze(-1)  # (B, S, D), (B, S)


class DeployableChangeRouter(nn.Module):
    """Matched zero-oracle spatial change router used identically across ALL sparse models.

    Predicts `log1p(||Z_b(t) - R(t)||^2)` per patch from `(h_prev, delta_h_prev, a_b - a_ref, pos2d)`.
    """

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.tok_p = nn.Linear(d_model, 32)
        self.del_p = nn.Linear(d_model, 32)
        self.act_p = nn.Linear(4, 32)
        self.pos_p = nn.Linear(2, 16)
        self.head = nn.Sequential(
            nn.GELU(),
            nn.Linear(32 + 32 + 32 + 16, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )

    def forward(
        self,
        h_prev: torch.Tensor,   # (B, 196, D)
        d_prev: torch.Tensor,   # (B, 196, D)
        a_diff: torch.Tensor,   # (B, 4): [a_b - a_ref, (a_b - a_b_prev)]
        pos2d: torch.Tensor,    # (196, 2)
    ) -> torch.Tensor:
        b, n, _ = h_prev.shape
        x = torch.cat([
            self.tok_p(h_prev),
            self.del_p(d_prev),
            self.act_p(a_diff)[:, None, :].expand(-1, n, -1),
            self.pos_p(pos2d)[None, :, :].expand(b, -1, -1),
        ], dim=-1)
        return self.head(x).squeeze(-1)  # (B, 196)


class VisualOutcomeHead(nn.Module):
    """Visual-only readout operating STRICTLY on the imagined 14x14 DINOv2 grid `Z_hat(H)` (no memory bypass!)."""

    def __init__(self, d_dino: int = D_DINO):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(d_dino, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, stride=2, padding=1),  # 7x7
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),   # 4x4
            nn.GELU(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(64 * 16, 128),
            nn.GELU(),
            nn.Linear(128, 4),  # [collision_logit, exit_logit, exit_rel_x, exit_rel_y]
        )

    def forward(self, z_grid: torch.Tensor) -> dict[str, torch.Tensor]:
        # z_grid: (B, 196, 384)
        b = z_grid.shape[0]
        fmap = z_grid.transpose(1, 2).reshape(b, D_DINO, GRID, GRID)
        h = self.conv(fmap).reshape(b, -1)
        out = self.mlp(h)
        return {
            "collision_logit": out[:, 0],
            "exit_logit": out[:, 1],
            "exit_rel_xy": out[:, 2:4],
        }


@dataclass(frozen=True)
class ModelSpec:
    name: str
    sparse_mode: str   # "dense", "persistent", "strict", "active_only"
    use_memory: bool
    k_active: int
    n_slots: int = 8
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4


ALL_MODEL_SPECS: dict[str, ModelSpec] = {
    "dense_mem": ModelSpec("dense_mem", "dense", True, 196),
    "dense_nomem": ModelSpec("dense_nomem", "dense", False, 196),
    "persistent_mem": ModelSpec("persistent_mem", "persistent", True, 32),
    "strict_mem": ModelSpec("strict_mem", "strict", True, 32),
    "persistent_nomem": ModelSpec("persistent_nomem", "persistent", False, 32),
    "active_only_mem": ModelSpec("active_only_mem", "active_only", True, 32),
}


class AfterimageWorldModel(nn.Module):
    """Unified Action-Conditioned Visual World Model with Explicit Observation vs. Branch Memory."""

    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.spec = spec
        d = spec.d_model
        self.in_proj = nn.Sequential(nn.LayerNorm(D_DINO), nn.Linear(D_DINO, d))
        self.out_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, D_DINO))
        # Initialize residual decoder small so 21-step autoregressive rollouts stay strictly on-manifold!
        nn.init.normal_(self.out_proj[-1].weight, std=0.015)
        nn.init.zeros_(self.out_proj[-1].bias)

        self.pos_emb = nn.Parameter(torch.randn(1, N_PATCH, d) * 0.02)
        self.act_enc = ActionEncoder(d)
        self.blocks = nn.ModuleList([
            SparseMemTransformerBlock(d, spec.n_heads, mlp_ratio=3.0, use_memory=spec.use_memory)
            for _ in range(spec.n_layers)
        ])
        self.final_norm = nn.LayerNorm(d)

        if spec.use_memory:
            self.mem_init = nn.Parameter(torch.randn(1, spec.n_slots, d) * 0.02)
            self.mem_writer = BranchMemoryWriter(d, spec.n_heads)
        else:
            self.mem_init = None
            self.mem_writer = None

        if spec.sparse_mode != "dense":
            self.router = DeployableChangeRouter(d)
        else:
            self.router = None

        self.outcome_head = VisualOutcomeHead(D_DINO)
        self.register_buffer("pos2d", _make_pos2d(torch.device("cpu")), persistent=False)

    def init_obs_memory(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor | None:
        if not self.spec.use_memory:
            return None
        dev = device if device is not None else self.mem_init.device
        return self.mem_init.to(dev).expand(batch_size, -1, -1).clone()

    def observe_prefix(
        self,
        z_obs_seq: torch.Tensor,   # (B, T_obs, 196, 384) real observed DINOv2 frames
        a_obs_seq: torch.Tensor,   # (B, T_obs, 2) actions leading into each observed frame (a[0] = home)
    ) -> torch.Tensor | None:
        """Process real observed prefix frames to populate immutable observation memory `M_obs`.
        Returns `M_obs` of shape (B, S_mem, D) (or None if `use_memory=False`).
        """
        if not self.spec.use_memory:
            return None
        b, t_obs, _, _ = z_obs_seq.shape
        m_obs = self.init_obs_memory(b, z_obs_seq.device)
        h_prev = None
        for t in range(t_obs):
            h_cur = self.in_proj(z_obs_seq[:, t]) + self.pos_emb
            a_t = a_obs_seq[:, t]
            a_prev = a_obs_seq[:, t - 1] if t > 0 else a_t
            a_emb = self.act_enc(a_t, a_prev)
            delta_h = (h_cur - h_prev) if h_prev is not None else torch.zeros_like(h_cur)
            cand_m, _ = self.mem_writer(m_obs, h_cur, delta_h, a_emb)
            if t == 0:
                m_obs = cand_m
            else:
                # Copy M_obs unchanged when observed frame is visually static & action is stationary!
                vis_chg = (z_obs_seq[:, t] - z_obs_seq[:, t - 1]).pow(2).mean(dim=-1).max(dim=-1).values > 0.02
                act_chg = (a_t - a_prev).norm(dim=-1) > 1e-4
                eff = (vis_chg | act_chg).to(m_obs.dtype)[:, None, None]
                m_obs = (1.0 - eff) * m_obs + eff * cand_m
            h_prev = h_cur
        return m_obs

    def _dense_step(
        self,
        z_cur: torch.Tensor,          # (B, 196, 384)
        a_t: torch.Tensor,            # (B, 2)
        a_prev: torch.Tensor,         # (B, 2)
        mem: torch.Tensor | None,     # (B, S, D) or None
        save_kv: bool = False,
        return_telemetry: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor], dict]:
        h_in = self.in_proj(z_cur) + self.pos_emb
        a_emb = self.act_enc(a_t, a_prev)
        x = h_in + a_emb[:, None, :]
        kv_cache = []
        mem_masses = []
        for blk in self.blocks:
            x, kv, mm = blk(x, None, None, mem, "dense", return_mem_attn_mass=return_telemetry)
            if save_kv:
                kv_cache.append(kv)
            if mm is not None:
                mem_masses.append(mm)
        h_out = self.final_norm(x)
        z_next = z_cur + self.out_proj(h_out)
        gate_val = None
        if self.spec.use_memory and mem is not None:
            # Explicit Stationary-Delay Copy Rule (Gate-B1-brief.md):
            # Copy branch memory unchanged when action is stationary (||a_t - a_{t-1}|| < 1e-4)!
            active_mask = ((a_t - a_prev).norm(dim=-1) > 1e-4).to(mem.dtype)  # (B,)
            cand_mem, raw_g = self.mem_writer(mem, h_out, h_out - h_in, a_emb)
            eff_m = active_mask[:, None, None]
            mem_next = (1.0 - eff_m) * mem + eff_m * cand_mem
            gate_val = raw_g * active_mask[:, None]
        else:
            mem_next = None
        tele = {}
        if gate_val is not None:
            tele["write_gate"] = gate_val.mean(dim=-1)
        elif return_telemetry:
            tele["write_gate"] = torch.zeros(z_cur.shape[0], device=z_cur.device)
        if return_telemetry:
            tele["mem_read_mass"] = torch.stack(mem_masses, dim=0).mean(dim=0) if mem_masses else torch.zeros(z_cur.shape[0], device=z_cur.device)
        return z_next, mem_next, kv_cache, tele

    def rollout_counterfactual(
        self,
        z_start: torch.Tensor,           # (B, 196, 384) last observed frame at fork/cut
        m_obs: torch.Tensor | None,      # (B, S, D) immutable observation memory (NEVER mutated!)
        actions: torch.Tensor,           # (B, H_rem, 2) candidate action streams after fork
        a_init: torch.Tensor,            # (B, 2) action preceding first imagined step
        ref_actions: torch.Tensor | None = None,  # (n_groups, H_rem, 2)
        n_groups: int = 1,               # number of independent scenes in batch (B = n_groups * sib_per_scene)
        cut_step: int | None = None,     # step index inside [0..H_rem] for causal intervention
        intervention: str = "none",      # none | erase_mem | reset_mem_ref | swap_mem | clear_delta | swap_delta
        arch_mask: torch.Tensor | None = None,  # (B, 196) bool mask of bridge-roof patches
        force_mask_arch: bool = False,   # exclude arch patches from active selection during rollout
        return_all_z: bool = False,
        return_telemetry: bool = False,
        return_write_gates: bool = False,
    ) -> dict:
        """100% AUTOREGRESSIVE counterfactual rollout from `z_start` and immutable `m_obs`.

        ZERO simulator frames or states are passed after `z_start`!
        For sparse models, the shared reference `R(t)` is ALSO rolled out 100% autoregressively
        starting from each group's root `z_start` and `ref_actions` (zero-action or executed mean-action).
        """
        b, h_rem, _ = actions.shape
        dev = z_start.device
        pos2d = self.pos2d.to(dev)
        sib_per_g = b // n_groups

        # Clone immutable observation memory into private writable branch memory!
        m_branch = m_obs.clone() if (self.spec.use_memory and m_obs is not None) else None
        z_cur = z_start.clone()
        a_prev = a_init.clone()

        # Shared reference state for sparse modes (100% autoregressive!)
        is_sparse = self.spec.sparse_mode != "dense"
        if is_sparse:
            # First branch of each scene group seeds that group's shared reference (shape: n_groups, ...)
            g_idx = torch.arange(0, b, sib_per_g, device=dev)
            z_ref = z_start[g_idx].clone()
            m_ref = m_obs[g_idx].clone() if (self.spec.use_memory and m_obs is not None) else None
            a_ref_prev = a_init[g_idx].clone()
            if ref_actions is None:
                ref_actions = a_init[g_idx, None, :].expand(n_groups, h_rem, 2).clone()
            delta_buf = torch.zeros_like(z_cur)  # persistent spatial residual Z_b(t) - R(t)
        else:
            z_ref = None
            m_ref = None
            a_ref_prev = None
            delta_buf = None

        z_hist = [] if return_all_z else None
        router_preds = []
        write_gates = []
        mem_reads = []
        arch_sel_fracs = []
        k = self.spec.k_active

        def _expand_ref(t_ref: torch.Tensor) -> torch.Tensor:
            if n_groups == 1:
                return t_ref.expand(b, *t_ref.shape[1:])
            return t_ref.repeat_interleave(sib_per_g, dim=0)

        for t in range(h_rem):
            # Apply causal memory/residual intervention at the exact silent cut `cut_step`!
            if cut_step is not None and t == cut_step:
                if intervention == "erase_mem" and m_branch is not None:
                    m_branch = torch.zeros_like(m_branch)
                elif intervention == "reset_mem_ref" and m_branch is not None:
                    if m_ref is not None:
                        m_branch = _expand_ref(m_ref).clone()
                    else:
                        m_branch = self.init_obs_memory(b, dev)
                elif intervention == "swap_mem" and m_branch is not None:
                    perm = torch.arange(b, device=dev).view(-1, 2).flip(-1).reshape(-1)
                    m_branch = m_branch[perm].clone()
                elif intervention == "clear_delta" and delta_buf is not None:
                    delta_buf = torch.zeros_like(delta_buf)
                    z_cur = _expand_ref(z_ref).clone()
                elif intervention == "swap_delta" and delta_buf is not None:
                    perm = torch.arange(b, device=dev).view(-1, 2).flip(-1).reshape(-1)
                    delta_buf = delta_buf[perm].clone()
                    z_cur = _expand_ref(z_ref) + delta_buf

            a_t = actions[:, t]
            if not is_sparse:
                z_cur, m_branch, _, tele = self._dense_step(
                    z_cur, a_t, a_prev, m_branch, save_kv=False, return_telemetry=return_telemetry
                )
                if (return_telemetry or return_write_gates) and "write_gate" in tele:
                    write_gates.append(tele["write_gate"])
                if return_telemetry:
                    mem_reads.append(tele["mem_read_mass"])
                    arch_sel_fracs.append(torch.ones(b, device=dev))
            else:
                # 1. Step shared reference R(t) autoregressively (n_groups dense steps for all B siblings!)
                a_ref_t = ref_actions[:, t]
                z_ref_next, m_ref, kv_cache, _ = self._dense_step(
                    z_ref, a_ref_t, a_ref_prev, m_ref, save_kv=True, return_telemetry=False
                )
                a_ref_prev = a_ref_t

                # 2. Deployable zero-oracle router selects top-k active patches per branch
                h_prev = self.in_proj(z_cur) + self.pos_emb
                h_ref_prev = _expand_ref(self.in_proj(z_ref)) + self.pos_emb
                d_prev_h = h_prev - h_ref_prev
                a_diff = torch.cat([a_t - _expand_ref(a_ref_t), a_t - a_prev], dim=-1)
                scores = self.router(h_prev, d_prev_h, a_diff, pos2d)  # (B, 196)
                router_preds.append(scores)

                sel_scores = scores
                if force_mask_arch and arch_mask is not None:
                    sel_scores = sel_scores.masked_fill(arch_mask, -1e4)
                ids = sel_scores.topk(k, dim=1, sorted=False).indices  # (B, k)

                if return_telemetry and arch_mask is not None:
                    picked_arch = arch_mask.gather(1, ids).float().mean(dim=-1)
                    arch_sel_fracs.append(picked_arch)

                # 3. Gather ONLY k active tokens and run sparse KV-replaced Transformer + memory read!
                ix_d = ids[..., None].expand(-1, -1, self.spec.d_model)
                ix_z = ids[..., None].expand(-1, -1, D_DINO)
                y_in = h_prev.gather(1, ix_d)
                a_emb = self.act_enc(a_t, a_prev)
                y = y_in + a_emb[:, None, :]

                mem_masses = []
                for li, blk in enumerate(self.blocks):
                    y, _, mm = blk(
                        y,
                        None if self.spec.sparse_mode == "active_only" else kv_cache[li],
                        ids,
                        m_branch,
                        self.spec.sparse_mode,
                        return_mem_attn_mass=return_telemetry,
                    )
                    if mm is not None:
                        mem_masses.append(mm)
                y_out = self.final_norm(y)
                z_active_next = z_cur.gather(1, ix_z) + self.out_proj(y_out)

                # 4. Write branch memory from active tokens + action (explicit stationary-delay copy rule!)
                gate_val = None
                if self.spec.use_memory and m_branch is not None:
                    active_mask = ((a_t - a_prev).norm(dim=-1) > 1e-4).to(m_branch.dtype)
                    cand_mem, raw_g = self.mem_writer(m_branch, y_out, y_out - y_in, a_emb)
                    eff_m = active_mask[:, None, None]
                    m_branch = (1.0 - eff_m) * m_branch + eff_m * cand_mem
                    gate_val = raw_g * active_mask[:, None]

                # 5. Reconstruct full grid via Persistent Residual vs. Strict Reset
                z_ref_exp = _expand_ref(z_ref_next)
                if self.spec.sparse_mode == "persistent":
                    delta_active = z_active_next - z_ref_exp.gather(1, ix_z)
                    delta_buf = delta_buf.scatter(1, ix_z, delta_active)
                    z_cur = z_ref_exp + delta_buf
                else:
                    z_cur = z_ref_exp.clone().scatter(1, ix_z, z_active_next)
                    delta_buf = z_cur - z_ref_exp

                z_ref = z_ref_next
                if (return_telemetry or return_write_gates) and gate_val is not None:
                    write_gates.append(gate_val.mean(dim=-1))
                if return_telemetry:
                    if gate_val is None:
                        write_gates.append(torch.zeros(b, device=dev))
                    mem_reads.append(torch.stack(mem_masses, dim=0).mean(dim=0) if mem_masses else torch.zeros(b, device=dev))

            a_prev = a_t
            if return_all_z:
                z_hist.append(z_cur)

        outcomes = self.outcome_head(z_cur)
        res = {
            "z_final": z_cur,
            "m_final": m_branch,
            "outcomes": outcomes,
            "router_scores": torch.stack(router_preds, dim=1) if router_preds else None,
        }
        if return_all_z:
            res["z_seq"] = torch.stack(z_hist, dim=1)
        if return_telemetry or return_write_gates:
            res["write_gates"] = torch.stack(write_gates, dim=1) if write_gates else None
        if return_telemetry:
            res["mem_reads"] = torch.stack(mem_reads, dim=1) if mem_reads else None
            res["arch_sel_fracs"] = torch.stack(arch_sel_fracs, dim=1) if arch_sel_fracs else None
        return res


class ActionOnlyBaseline(nn.Module):
    """Action-only GRU baseline (zero visual input!) to verify visual-evidence necessity on Test 1 & Test 2."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(4, hidden, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 4))

    def forward(self, actions: torch.Tensor, a_init: torch.Tensor) -> dict[str, torch.Tensor]:
        prev = torch.cat([a_init[:, None, :], actions[:, :-1, :]], dim=1)
        feat = torch.cat([actions, actions - prev], dim=-1)
        h, _ = self.gru(feat)
        out = self.head(h[:, -1])
        return {
            "collision_logit": out[:, 0],
            "exit_logit": out[:, 1],
            "exit_rel_xy": out[:, 2:4],
        }


class FrozenDINOVisualProbe(nn.Module):
    """Independent visual-only probe fitted STRICTLY on training ground-truth DINOv2 terminal frames `Z_true(H)`.

    Evaluated on each world model's autoregressively imagined `Z_hat(H)` to verify whether
    the emerging target puck was genuinely rendered in DINOv2 patch space at the predicted exit!
    """

    def __init__(self, d_dino: int = D_DINO):
        super().__init__()
        self.head = VisualOutcomeHead(d_dino)

    def forward(self, z_grid: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.head(z_grid)
