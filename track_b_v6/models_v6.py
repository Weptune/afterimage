"""Track B v6 Domain-Normalized 2x2 Crossed Model Family (Size x Encoder Architecture).

Cleanly unconfounds encoder architecture from parameter count AND fixes the 26x cross-domain
residual scale imbalance discovered in v5 diagnosis:
  - dense_small       (~0.36M): Flattened step-aligned history encoder, width 192
  - dense_5m          (~5.15M): Flattened step-aligned history encoder, width 512, 3 trunk ResBlocks
  - transformer_small (~0.38M): 2-layer Temporal Transformer history encoder, width 192
  - transformer_5m    (~5.47M): 2-layer Temporal Transformer history encoder, width 512, 3 trunk ResBlocks

All 4 architectures share:
  - Identical public-only candidate tokens [N, 168] and time-aware history tokens [M<=4, 24, 33]
  - Optional per-domain input & loss normalization (domain_norm=True by default; toggleable for ablation!)
  - Identical FiLM revision head with exact ZERO-OUTPUT initialization and bounded residuals.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from track_b_v4.model_v4 import (
    CAND_TOKEN_DIM,
    HIST_STEP_DIM,
    HORIZON,
    CachedNominalTrunk,
    DenseRevisionHead,
    SharedHistoryEncoder,
    _PreLNResBlock,
)
from track_b_v5.model_v5 import MAX_RESIDUAL_M, UNC_FLOOR_M


def normalize_history_tokens_for_domain(hist_tokens: torch.Tensor, domain: str, domain_norm: bool = True) -> torch.Tensor:
    """Scale observed residual & residual-velocity channels (10..15) by 1/MAX_RESIDUAL_M[domain].

    Brings 33 mm arm residuals (~0.073) and 862 mm tabletop residuals (~0.345) onto the same O(1) scale
    so LayerNorm & shared linear layers never drown small-magnitude arm evidence!
    """
    if not domain_norm:
        return hist_tokens
    scale = float(MAX_RESIDUAL_M[domain])
    out = hist_tokens.clone()
    out[..., 10:16] = out[..., 10:16] / scale
    return out


class FlattenedHistoryEncoder(nn.Module):
    """Order-invariant across clips, step-aligned within each clip (generalized from 0.36M lead baseline)."""

    def __init__(self, d_ctx: int = 96, hidden_dim: int | None = None) -> None:
        super().__init__()
        in_dim = HIST_STEP_DIM * HORIZON  # 792
        self.d_ctx = d_ctx
        if hidden_dim is None:
            self.net = nn.Sequential(
                nn.Linear(in_dim, d_ctx),
                nn.LayerNorm(d_ctx),
                nn.GELU(),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, d_ctx),
                nn.LayerNorm(d_ctx),
                nn.GELU(),
            )

    def forward(self, hist_tokens: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        if not torch.any(obs_mask):
            return torch.zeros((1, self.d_ctx), device=hist_tokens.device, dtype=hist_tokens.dtype)
        active = hist_tokens[obs_mask]
        flat = active.reshape(active.shape[0], -1)
        emb = self.net(flat)
        return 0.5 * emb.mean(dim=0, keepdim=True) + 0.5 * emb.max(dim=0, keepdim=True).values


class CrossedRevisionModelV6(nn.Module):
    """Unified 2x2 crossed revision model supporting {dense, transformer} x {small ~0.36M, 5m ~5.2M}."""

    def __init__(
        self,
        *,
        encoder_kind: str,  # "dense" | "transformer"
        size_tier: str,     # "small" | "5m"
        domain_norm: bool = True,
    ) -> None:
        super().__init__()
        assert encoder_kind in ("dense", "transformer")
        assert size_tier in ("small", "5m")
        self.encoder_kind = encoder_kind
        self.size_tier = size_tier
        self.domain_norm = bool(domain_norm)
        self.arch_name = f"{encoder_kind}_{size_tier}" + ("" if domain_norm else "_nonorm")
        self.is_trained = False
        self.optimizer_steps_run = 0

        if size_tier == "small":
            d_model, d_ctx, n_blocks = 192, 96, 1
            if encoder_kind == "dense":
                self.history_encoder = FlattenedHistoryEncoder(d_ctx=d_ctx, hidden_dim=None)
            else:
                self.history_encoder = SharedHistoryEncoder(HIST_STEP_DIM, d_hist=64, d_ctx=d_ctx)
        else:
            d_model, d_ctx, n_blocks = 512, 256, 3
            if encoder_kind == "dense":
                self.history_encoder = FlattenedHistoryEncoder(d_ctx=d_ctx, hidden_dim=512)
            else:
                self.history_encoder = SharedHistoryEncoder(HIST_STEP_DIM, d_hist=192, d_ctx=d_ctx)

        self.nominal_trunk = CachedNominalTrunk(CAND_TOKEN_DIM, d_model, n_blocks)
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

    def encode_evidence(self, hist_tokens: torch.Tensor, obs_mask: torch.Tensor, *, domain: str) -> torch.Tensor:
        h_in = normalize_history_tokens_for_domain(hist_tokens, domain, self.domain_norm)
        return self.history_encoder(h_in, obs_mask)

    def revise_from_cache(
        self,
        h_cache: torch.Tensor,
        e_ctx: torch.Tensor,
        nominal_paths: torch.Tensor,
        *,
        domain: str,
    ) -> dict[str, torch.Tensor]:
        out = self.revision_head(
            h_cache, e_ctx,
            max_residual_m=MAX_RESIDUAL_M[domain],
            unc_floor_m=UNC_FLOOR_M[domain],
        )
        out["revised_paths"] = nominal_paths + out["delta_p"]
        return out


def compute_v6_losses(
    pred: dict[str, torch.Tensor],
    delta_target: torch.Tensor,
    invalid_target: torch.Tensor,
    *,
    domain: str,
    domain_norm: bool = True,
) -> dict[str, torch.Tensor]:
    """Domain-normalized revision loss giving arm (~33 mm) and tabletop (~862 mm) balanced gradient scale!"""
    if domain_norm:
        scale = float(MAX_RESIDUAL_M[domain])
        dp_n = pred["delta_p"] / scale
        dt_n = delta_target / scale
        delta_loss = F.smooth_l1_loss(dp_n, dt_n, beta=0.04)
        # Extra endpoint weight (direct planning target)
        end_loss = F.smooth_l1_loss(dp_n[:, -1, :], dt_n[:, -1, :], beta=0.04)
        # Normalized Gaussian NLL on endpoint error
        end_err_sq_n = ((dp_n[:, -1, :] - dt_n[:, -1, :]) ** 2).sum(dim=-1, keepdim=True)
        sigma_n = (pred["sigma_m"] / scale).clamp(min=0.01)
        unc_nll = (0.5 * end_err_sq_n / (sigma_n ** 2) + torch.log(sigma_n)).mean()
        inv_p = pred["invalid_prob"].clamp(1e-5, 1.0 - 1e-5)
        inv_bce = F.binary_cross_entropy(inv_p, invalid_target)
        total = delta_loss + 0.5 * end_loss + 0.10 * unc_nll + 0.15 * inv_bce
    else:
        # Unnormalized v5 loss for direct ablation comparison
        beta = 0.08 if domain == "tabletop" else 0.02
        delta_loss = F.smooth_l1_loss(pred["delta_p"], delta_target, beta=beta)
        end_err_sq = ((pred["delta_p"][:, -1, :] - delta_target[:, -1, :]) ** 2).sum(dim=-1, keepdim=True)
        sigma = pred["sigma_m"].clamp(min=UNC_FLOOR_M[domain] * 0.5)
        unc_nll = (0.5 * end_err_sq / (sigma ** 2) + torch.log(sigma)).mean()
        inv_p = pred["invalid_prob"].clamp(1e-5, 1.0 - 1.0e-5)
        inv_bce = F.binary_cross_entropy(inv_p, invalid_target)
        total = delta_loss + 0.15 * unc_nll + 0.20 * inv_bce
    return {"total_loss": total, "delta_loss": delta_loss, "unc_nll": unc_nll, "inv_bce": inv_bce}
