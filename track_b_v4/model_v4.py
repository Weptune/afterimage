"""Track B v4 Trainable ~5M EvidenceRevisionWorldModel (Untrained — Zero Optimizer Steps Run).

Architecture:
  1. SharedHistoryEncoder: encodes up to M observed trajectories (command, nominal prediction,
     observed trajectory, residual, residual velocity, valid mask, public scene geometry) into
     a compact evidence embedding e_ctx [256]. Supports no-fourth, swapped, & shuffled controls.
  2. CachedNominalTrunk: encodes each candidate's public nominal rollout ONCE (command, nominal
     trajectory & velocity segments, public contact/clearance/torque context, public geometry)
     into cached representations H_cache [N, 512].
  3. DenseRevisionHead: FiLM + additive conditioning of H_cache on e_ctx to predict:
     - Bounded trajectory residuals delta_p [N, T, 3] = max_res * tanh(...) with EXACT ZERO-OUTPUT INIT
     - Per-candidate uncertainty sigma_m [N, 1] and invalidation logit [N, 1].
  4. New goals ONLY re-score cached revised trajectories (zero neural forward pass).
  5. New commands explicitly pay their own nominal-trunk encoding + head conditioning cost.

STRICT PUBLIC-ONLY CONTRACT:
  - Rejects hidden_mechanism, true_world, world_id, pair_id, twin_slot, and goal_new in revision inputs!
  - Training is PAUSED: is_trained == False until owner explicitly approves training.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


HORIZON = 24
PUBLIC_GEOM_DIM = 16
CAND_TOKEN_DIM = 4 + HORIZON * 3 + HORIZON * 3 + 4 + PUBLIC_GEOM_DIM  # 168
HIST_STEP_DIM = 4 + 3 + 3 + 3 + 3 + 1 + PUBLIC_GEOM_DIM                # 33

FORBIDDEN_INPUT_KEYS = (
    "hidden_mechanism", "true_world", "world_id", "pair_id", "twin_slot",
    "pair_regime", "hidden_kind", "goal_new", "new_goal", "target_xz", "target_xyz",
)


def assert_public_only_dict(d: dict[str, Any], ctx: str = "input") -> None:
    for k in FORBIDDEN_INPUT_KEYS:
        if k in d:
            raise ValueError(f"Forbidden non-public or objective key '{k}' passed to {ctx}!")


def resample_path(path: list[list[float]], horizon: int = HORIZON) -> np.ndarray:
    """Linearly resample a [L, 3] path onto a fixed [horizon, 3] grid."""
    arr = np.asarray(path, dtype=np.float32)
    if len(arr) == 0:
        return np.zeros((horizon, 3), dtype=np.float32)
    if len(arr) == 1:
        return np.repeat(arr, horizon, axis=0)
    src_t = np.linspace(0.0, 1.0, len(arr), dtype=np.float32)
    dst_t = np.linspace(0.0, 1.0, horizon, dtype=np.float32)
    out = np.empty((horizon, 3), dtype=np.float32)
    for j in range(3):
        out[:, j] = np.interp(dst_t, src_t, arr[:, j])
    return out


def extract_public_geometry(nominal_world: dict[str, Any]) -> np.ndarray:
    """Extract a fixed 16-D public scene geometry vector (strictly no IDs, truth, or goals!)."""
    assert_public_only_dict(nominal_world, "extract_public_geometry")
    g = np.zeros(PUBLIC_GEOM_DIM, dtype=np.float32)
    dom = nominal_world.get("domain", "tabletop")
    if dom == "tabletop":
        g[0] = 1.0
        g[1] = float(nominal_world.get("floor_friction", 0.22))
        g[2] = float(nominal_world.get("gravity", 9.81)) / 10.0
        items = nominal_world.get("items", [])
        if items:
            a0 = items[0]
            g[3] = 1.0 if a0.get("kind") == "Cylinder" else 0.0
            g[4] = float(a0.get("mass", 1.0))
            g[5] = float(a0.get("friction", 0.22))
        if len(items) > 1:
            p1 = items[1].get("pos", [2.1, 0.35, 0.0])
            g[6], g[7] = float(p1[0]) / 5.0, float(p1[2]) / 3.0
        g[8] = 1.0 if len(items) > 3 else 0.0  # banked upper wall present
        fz = nominal_world.get("forbidden_zone")
        if isinstance(fz, dict):
            g[9] = float(fz.get("cx", 0.0)) / 5.0
            g[10] = float(fz.get("cz", 0.0)) / 3.0
            g[11] = float(fz.get("hx", 0.34))
            g[12] = float(fz.get("hz", 0.34))
    else:
        g[0] = 0.0
        g[1] = float(nominal_world.get("l1", 0.42))
        g[2] = float(nominal_world.get("l2", 0.36))
        g[3] = float(nominal_world.get("m1", 0.80))
        g[4] = float(nominal_world.get("m2", 0.55))
        g[5] = float(nominal_world.get("seconds", 0.38))
        kp = nominal_world.get("kp", [34.0, 38.0, 28.0])
        g[6], g[7], g[8] = float(kp[0]) / 40.0, float(kp[1]) / 40.0, float(kp[2]) / 40.0
        obs = nominal_world.get("obstacle", [0.45, 0.32, 0.52, 0.05])
        g[9], g[10], g[11], g[12] = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
        fz = nominal_world.get("forbidden_zone")
        if isinstance(fz, list) and len(fz) >= 4:
            g[13], g[14], g[15] = float(fz[0]), float(fz[1]), float(fz[2])
    return g


def extract_candidate_tokens(
    nominal_world: dict[str, Any],
    actions: list[list[float]],
    nominal_rows: list[dict[str, Any]],
    horizon: int = HORIZON,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode public nominal candidate rollouts into [N, 168] tokens and [N, T, 3] nominal paths."""
    assert_public_only_dict(nominal_world, "extract_candidate_tokens")
    g_pub = extract_public_geometry(nominal_world)
    n = len(actions)
    tokens = np.zeros((n, CAND_TOKEN_DIM), dtype=np.float32)
    nom_paths = np.zeros((n, horizon, 3), dtype=np.float32)

    for i, (act, row) in enumerate(zip(actions, nominal_rows)):
        u = np.zeros(4, dtype=np.float32)
        u[: min(4, len(act))] = [float(x) for x in act[:4]]
        p = resample_path(row["actor_path"], horizon)
        nom_paths[i] = p
        v = np.zeros_like(p)
        v[1:] = p[1:] - p[:-1]

        # Public contact & torque context
        ctx4 = np.array([
            min(5.0, float(row.get("min_obstacle_clearance_m", 5.0))) / 5.0,
            min(5.0, float(row.get("min_forbidden_clearance_m", 5.0))) / 5.0,
            1.0 if len(row.get("contacts", [])) > 0 else 0.0,
            min(25.0, float(row.get("diagnostics", {}).get("max_tau", np.linalg.norm(u[:3])))) / 25.0,
        ], dtype=np.float32)

        off = 0
        tokens[i, off: off + 4] = u; off += 4
        tokens[i, off: off + horizon * 3] = p.reshape(-1); off += horizon * 3
        tokens[i, off: off + horizon * 3] = v.reshape(-1); off += horizon * 3
        tokens[i, off: off + 4] = ctx4; off += 4
        tokens[i, off: off + PUBLIC_GEOM_DIM] = g_pub
    return tokens, nom_paths


def extract_history_tokens(
    nominal_world: dict[str, Any],
    observations: list[dict[str, Any]],
    obs_nominal_rows: list[dict[str, Any]],
    *,
    max_obs: int = 4,
    horizon: int = HORIZON,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode observed history into [max_obs, horizon, 33] tensor + [max_obs] boolean valid mask."""
    assert_public_only_dict(nominal_world, "extract_history_tokens")
    g_pub = extract_public_geometry(nominal_world)
    hist = np.zeros((max_obs, horizon, HIST_STEP_DIM), dtype=np.float32)
    mask = np.zeros((max_obs,), dtype=np.bool_)

    for m_idx, (obs, nom_row) in enumerate(zip(observations[:max_obs], obs_nominal_rows[:max_obs])):
        assert_public_only_dict(obs, f"observation[{m_idx}]")
        mask[m_idx] = True
        u = np.zeros(4, dtype=np.float32)
        act = obs["action"]
        u[: min(4, len(act))] = [float(x) for x in act[:4]]
        p_obs = resample_path(obs["actor_path"], horizon)
        p_nom = resample_path(nom_row["actor_path"], horizon)
        res = p_obs - p_nom
        dres = np.zeros_like(res)
        dres[1:] = res[1:] - res[:-1]

        hist[m_idx, :, 0:4] = u[None, :]
        hist[m_idx, :, 4:7] = p_nom
        hist[m_idx, :, 7:10] = p_obs
        hist[m_idx, :, 10:13] = res
        hist[m_idx, :, 13:16] = dres
        hist[m_idx, :, 16] = 1.0
        hist[m_idx, :, 17: 17 + PUBLIC_GEOM_DIM] = g_pub[None, :]
    return hist, mask


class _PreLNResBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class SharedHistoryEncoder(nn.Module):
    """Encodes [B_obs, T, 33] observation residuals into a permutation-robust evidence vector [1, d_ctx]."""

    def __init__(self, step_dim: int = HIST_STEP_DIM, d_hist: int = 192, d_ctx: int = 256) -> None:
        super().__init__()
        self.step_proj = nn.Sequential(
            nn.Linear(step_dim, d_hist),
            nn.LayerNorm(d_hist),
            nn.GELU(),
        )
        # 2 compact temporal self-attention blocks over the T=24 trajectory steps
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_hist, nhead=4, dim_feedforward=d_hist * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.obs_proj = nn.Sequential(
            nn.LayerNorm(d_hist * 2),
            nn.Linear(d_hist * 2, d_ctx),
            nn.GELU(),
            nn.Linear(d_ctx, d_ctx),
            nn.LayerNorm(d_ctx),
        )

    def forward(self, hist_tokens: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        # hist_tokens: [M, T, 33], obs_mask: [M] bool
        if not torch.any(obs_mask):
            return torch.zeros((1, self.obs_proj[-1].normalized_shape[0]), device=hist_tokens.device, dtype=hist_tokens.dtype)
        active = hist_tokens[obs_mask]  # [M_act, T, 33]
        h = self.temporal(self.step_proj(active))  # [M_act, T, d_hist]
        # Combine mean and max pooling over time, then mean + max across observations (order-invariant set pooling!)
        obs_feat = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)  # [M_act, 2*d_hist]
        emb = self.obs_proj(obs_feat)  # [M_act, d_ctx]
        # Mean + max residual pooling preserves a single surprising 4th observation without drowning it in 3 ordinary demos!
        pooled = 0.5 * emb.mean(dim=0, keepdim=True) + 0.5 * emb.max(dim=0, keepdim=True).values
        return pooled  # [1, d_ctx]


class CachedNominalTrunk(nn.Module):
    """Encodes public nominal candidate tokens [N, 168] ONCE into cached representations [N, d_model]."""

    def __init__(self, in_dim: int = CAND_TOKEN_DIM, d_model: int = 512, n_blocks: int = 3) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.blocks = nn.ModuleList([_PreLNResBlock(d_model, d_model * 2) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, cand_tokens: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(cand_tokens)
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)


class DenseRevisionHead(nn.Module):
    """Shared dense late-conditioned head predicting bounded residuals & uncertainty from (H_cache, e_ctx)."""

    def __init__(self, d_model: int = 512, d_ctx: int = 256, horizon: int = HORIZON) -> None:
        super().__init__()
        self.horizon = horizon
        self.film = nn.Linear(d_ctx, d_model * 2)  # FiLM (gamma, beta) conditioning
        self.res_block = _PreLNResBlock(d_model, d_model * 2)
        self.pre_out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU())
        self.delta_out = nn.Linear(d_model // 2, horizon * 3)
        self.unc_out = nn.Linear(d_model // 2, 2)  # [sigma_raw, invalidation_logit]

        # EXACT ZERO-OUTPUT INITIALIZATION so untrained model has 0.0000 m parity with cached nominal!
        nn.init.zeros_(self.delta_out.weight)
        nn.init.zeros_(self.delta_out.bias)
        nn.init.zeros_(self.unc_out.weight)
        nn.init.constant_(self.unc_out.bias, -1.5)  # low initial invalidation logit & moderate uncertainty

    def forward(
        self,
        h_cache: torch.Tensor,
        e_ctx: torch.Tensor,
        max_residual_m: float = 2.5,
        unc_floor_m: float = 0.03,
    ) -> dict[str, torch.Tensor]:
        # FiLM conditioning: h_mod = h_cache * (1 + gamma) + beta
        gb = self.film(e_ctx)  # [1, 2*d_model]
        gamma, beta = gb.chunk(2, dim=-1)
        h = self.res_block(h_cache * (1.0 + 0.1 * torch.tanh(gamma)) + beta)
        feat = self.pre_out(h)
        raw_delta = self.delta_out(feat).view(-1, self.horizon, 3)
        delta_p = float(max_residual_m) * torch.tanh(raw_delta)
        unc_raw = self.unc_out(feat)
        sigma_m = float(unc_floor_m) + F.softplus(unc_raw[:, 0:1]) * 0.15
        invalid_prob = torch.sigmoid(unc_raw[:, 1:2])
        return {"delta_p": delta_p, "sigma_m": sigma_m, "invalid_prob": invalid_prob}


class EvidenceRevisionWorldModel(nn.Module):
    """~5M-parameter Evidence-Conditioned Revision World Model (training PAUSED)."""

    def __init__(self, d_model: int = 512, d_ctx: int = 256, d_hist: int = 192, n_trunk_blocks: int = 3) -> None:
        super().__init__()
        self.is_trained = False
        self.history_encoder = SharedHistoryEncoder(HIST_STEP_DIM, d_hist, d_ctx)
        self.nominal_trunk = CachedNominalTrunk(CAND_TOKEN_DIM, d_model, n_trunk_blocks)
        self.revision_head = DenseRevisionHead(d_model, d_ctx, HORIZON)

    def parameter_breakdown(self) -> dict[str, int]:
        h_p = sum(p.numel() for p in self.history_encoder.parameters())
        t_p = sum(p.numel() for p in self.nominal_trunk.parameters())
        r_p = sum(p.numel() for p in self.revision_head.parameters())
        return {
            "history_encoder": int(h_p),
            "cached_nominal_trunk": int(t_p),
            "dense_revision_head": int(r_p),
            "total": int(h_p + t_p + r_p),
        }

    def encode_nominal_cache(self, cand_tokens: torch.Tensor) -> torch.Tensor:
        return self.nominal_trunk(cand_tokens)

    def encode_evidence(self, hist_tokens: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        return self.history_encoder(hist_tokens, obs_mask)

    def revise_from_cache(
        self,
        h_cache: torch.Tensor,
        e_ctx: torch.Tensor,
        nominal_paths: torch.Tensor,
        *,
        domain: str,
    ) -> dict[str, torch.Tensor]:
        max_res = 2.5 if domain == "tabletop" else 0.45
        floor_u = 0.06 if domain == "tabletop" else 0.018
        out = self.revision_head(h_cache, e_ctx, max_residual_m=max_res, unc_floor_m=floor_u)
        out["revised_paths"] = nominal_paths + out["delta_p"]
        return out

    def forward_full_recompute(
        self,
        cand_tokens: torch.Tensor,
        hist_tokens: torch.Tensor,
        obs_mask: torch.Tensor,
        nominal_paths: torch.Tensor,
        *,
        domain: str,
    ) -> dict[str, torch.Tensor]:
        """Same-capacity full-recompute comparator (re-runs nominal trunk every revision without caching)."""
        h = self.encode_nominal_cache(cand_tokens)
        e = self.encode_evidence(hist_tokens, obs_mask)
        return self.revise_from_cache(h, e, nominal_paths, domain=domain)


class CheapDenseLateBaseline(nn.Module):
    """Lightweight (~0.35M) dense late-conditioned baseline comparator (no attention, small width)."""

    def __init__(self, d_model: int = 192, d_ctx: int = 96) -> None:
        super().__init__()
        self.is_trained = False
        self.hist_enc = nn.Sequential(nn.Linear(HIST_STEP_DIM * HORIZON, d_ctx), nn.LayerNorm(d_ctx), nn.GELU())
        self.trunk = nn.Sequential(nn.Linear(CAND_TOKEN_DIM, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
        self.head = DenseRevisionHead(d_model, d_ctx, HORIZON)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def encode_nominal_cache(self, cand_tokens: torch.Tensor) -> torch.Tensor:
        return self.trunk(cand_tokens)

    def encode_evidence(self, hist_tokens: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        if not torch.any(obs_mask):
            return torch.zeros((1, 96), device=hist_tokens.device, dtype=hist_tokens.dtype)
        flat = hist_tokens[obs_mask].reshape(-1, HIST_STEP_DIM * HORIZON)
        return self.hist_enc(flat).mean(dim=0, keepdim=True)

    def revise_from_cache(self, h_cache: torch.Tensor, e_ctx: torch.Tensor, nominal_paths: torch.Tensor, *, domain: str) -> dict[str, torch.Tensor]:
        max_res = 2.5 if domain == "tabletop" else 0.45
        floor_u = 0.06 if domain == "tabletop" else 0.018
        out = self.head(h_cache, e_ctx, max_residual_m=max_res, unc_floor_m=floor_u)
        out["revised_paths"] = nominal_paths + out["delta_p"]
        return out
