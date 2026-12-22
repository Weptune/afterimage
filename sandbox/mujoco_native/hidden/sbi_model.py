"""Task 2 Simulation-Based Inference (SBI) Graph/Set-Transformer Posterior Network (~2M params).

Accepts variable numbers of joints & moving bodies and 1 or 2 recordings, and outputs a factorized
autoregressive posterior over 0..3 compositional `EffectTerm` sentences:
  - Term existence (`0 terms = Nothing hidden` is slot 0 stop),
  - `where` (4-way, masked to machine structure),
  - Pointer over joint/body tokens (`loc1`, and `loc2 != loc1` for `pair`),
  - `axis` (3-way), `when` (5-way), `what` (5-way), `side` (2-way),
  - 4-component Mixture Density Network (MDN) over `(t_norm, log_strength, log_width, extra_norm)`.

Trained via exact Neural Posterior Estimation (NPE) negative log-likelihood `-log q_phi(theta | y)`
so Bayes optimality yields calibrated posteriors, SBC uniformity, and honest priors on unvisited regions.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .effects import EffectSet
from .sbi_features import (
    MAX_SLOTS,
    NODE_STATIC_DIM,
    N_TICKS,
    ReferenceFrame,
    TS_CHAN_DIM,
    decode_term,
)

GLOBAL_DIM = 12
CONT_DIM = 4
N_WHERE = 4
N_WHEN = 5
N_WHAT = 5
N_AXIS = 3
N_SIDE = 2


class TemporalPartEncoder(nn.Module):
    """Encodes a part's (C=2, T=18, F=18) time series into a d_model embedding per part."""

    def __init__(self, in_ch: int = TS_CHAN_DIM, d_model: int = 192):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, d_model // 2, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(d_model // 2, d_model, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, d_model // 2)
        self.norm2 = nn.GroupNorm(8, d_model)
        self.norm3 = nn.GroupNorm(8, d_model)
        self.attn_score = nn.Linear(d_model, 1)
        self.clip_emb = nn.Parameter(torch.randn(2, d_model) * 0.02)
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, node_ts: torch.Tensor, clip_mask: torch.Tensor) -> torch.Tensor:
        # node_ts: (B, N, 2, T, F), clip_mask: (B, 2)
        B, N, C, T, F_in = node_ts.shape
        x = node_ts.reshape(B * N * C, T, F_in).transpose(1, 2)  # (BNC, F, T)
        h = F.gelu(self.norm1(self.conv1(x)))
        h2 = F.gelu(self.norm2(self.conv2(h)))
        h3 = F.gelu(self.norm3(self.conv3(h2))) + h2  # residual temporal block
        h_t = h3.transpose(1, 2)  # (BNC, T, D)

        # Multi-scale temporal pooling: attention pool + max pool + mean pool
        w = torch.softmax(self.attn_score(h_t), dim=1)  # (BNC, T, 1)
        p_attn = (w * h_t).sum(dim=1)
        p_max = h_t.max(dim=1).values
        p_mean = h_t.mean(dim=1)
        clip_feat = self.fuse(torch.cat([p_attn, p_max, p_mean], dim=-1))  # (BNC, D)
        clip_feat = clip_feat.view(B, N, C, -1) + self.clip_emb.view(1, 1, C, -1)

        cm = clip_mask.view(B, 1, C, 1)  # (B, 1, 2, 1)
        denom = cm.sum(dim=2).clamp(min=1.0)
        mean_c = (clip_feat * cm).sum(dim=2) / denom
        # Max across present clips preserves loud Clip 2 signal even when Clip 1 is quiet!
        masked_c = clip_feat.masked_fill(cm < 0.5, -1e4)
        max_c = masked_c.max(dim=2).values
        return 0.5 * (mean_c + max_c)  # (B, N, D)


class HiddenMechanismSBI(nn.Module):
    """~2.0M-parameter Graph/Set-Transformer + Autoregressive Pointer-MDN Posterior Network."""

    def __init__(
        self,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 4,
        dim_ff: int = 512,
        n_mdn: int = 4,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_mdn = n_mdn

        self.static_proj = nn.Sequential(
            nn.Linear(NODE_STATIC_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.ts_encoder = TemporalPartEncoder(TS_CHAN_DIM, d_model)
        self.node_norm = nn.LayerNorm(d_model)

        self.global_proj = nn.Sequential(
            nn.Linear(GLOBAL_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.global_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

        # Autoregressive slot state (up to MAX_SLOTS = 3 terms)
        self.slot_pos_emb = nn.Embedding(MAX_SLOTS, d_model)
        self.term_gru = nn.GRUCell(d_model, d_model)
        self.prev_term_proj = nn.Sequential(
            nn.Linear(d_model * 2 + 4 * 24 + CONT_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Factorized discrete embeddings for conditioning downstream heads
        self.where_emb = nn.Embedding(N_WHERE, 24)
        self.when_emb = nn.Embedding(N_WHEN, 24)
        self.what_emb = nn.Embedding(N_WHAT, 24)
        self.side_axis_emb = nn.Embedding(N_SIDE * N_AXIS, 24)

        # Slot heads
        self.continue_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.where_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, N_WHERE))

        # Pointer attention for loc1 (joint or body) and loc2 (body != loc1 for pair)
        self.ptr1_q = nn.Linear(d_model + 24, d_model)
        self.ptr1_k = nn.Linear(d_model, d_model)
        self.ptr2_q = nn.Linear(d_model * 2 + 24, d_model)
        self.ptr2_k = nn.Linear(d_model, d_model)

        ctx_dim = d_model * 3 + 24  # [h_slot, p1_emb, p2_emb, where_emb]
        self.axis_head = nn.Sequential(nn.Linear(ctx_dim, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, N_AXIS))
        self.when_head = nn.Sequential(nn.Linear(ctx_dim, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, N_WHEN))
        self.what_head = nn.Sequential(nn.Linear(ctx_dim + 24, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, N_WHAT))
        self.side_head = nn.Sequential(nn.Linear(ctx_dim + 48, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, N_SIDE))

        # 4-component diagonal Gaussian MDN over 4 continuous parameters (thresh, log_str, log_w, extra)
        mdn_in = ctx_dim + 72  # + when_emb(24) + what_emb(24) + side_axis_emb(24)
        self.mdn_trunk = nn.Sequential(
            nn.Linear(mdn_in, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.mdn_pi = nn.Linear(d_model, n_mdn)
        self.mdn_mu = nn.Linear(d_model, n_mdn * CONT_DIM)
        self.mdn_logstd = nn.Linear(d_model, n_mdn * CONT_DIM)
        # Single scalar MDN dispersion calibration factor fitted strictly on validation set (never test!)
        self.register_buffer("mdn_std_scale", torch.tensor(1.0, dtype=torch.float32))

    def encode(
        self,
        node_static: torch.Tensor,
        node_ts: torch.Tensor,
        clip_mask: torch.Tensor,
        node_pad_mask: torch.Tensor,
        global_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode variable-size parts + 1..2 recordings into `(global_emb, part_embs)`."""
        B, N, _ = node_static.shape
        part_in = self.node_norm(self.static_proj(node_static) + self.ts_encoder(node_ts, clip_mask))
        g_in = self.global_token.expand(B, 1, -1) + self.global_proj(global_feats).unsqueeze(1)
        tokens = torch.cat([g_in, part_in], dim=1)  # (B, 1+N, D)

        g_pad = torch.zeros((B, 1), dtype=torch.bool, device=node_pad_mask.device)
        full_pad = torch.cat([g_pad, node_pad_mask], dim=1)
        enc = self.final_norm(self.transformer(tokens, src_key_padding_mask=full_pad))
        return enc[:, 0, :], enc[:, 1:, :]  # (B, D), (B, N, D)

    def _pointer_logits(
        self,
        q_vec: torch.Tensor,
        part_embs: torch.Tensor,
        valid_mask: torch.Tensor,
        q_proj: nn.Linear,
        k_proj: nn.Linear,
    ) -> torch.Tensor:
        q = q_proj(q_vec).unsqueeze(1)  # (B, 1, D)
        k = k_proj(part_embs)           # (B, N, D)
        scores = (q * k).sum(dim=-1) / math.sqrt(self.d_model)  # (B, N)
        # Mask invalid nodes safely with large negative finite value (FP16-safe!)
        scores = scores.masked_fill(~valid_mask, -1e4)
        return scores

    def _where_mask(self, node_is_joint: torch.Tensor, node_is_body: torch.Tensor) -> torch.Tensor:
        nj = node_is_joint.sum(dim=1)  # (B,)
        nb = node_is_body.sum(dim=1)   # (B,)
        return torch.stack([nj >= 1, nb >= 1, nb >= 2, nb >= 1], dim=1)  # (B, 4)

    def _slot_mdn_params(self, mdn_in: torch.Tensor, apply_cal: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.mdn_trunk(mdn_in)
        B = h.shape[0]
        log_pi = F.log_softmax(self.mdn_pi(h).float(), dim=-1)  # (B, M)
        mu = self.mdn_mu(h).float().view(B, self.n_mdn, CONT_DIM)
        logstd = self.mdn_logstd(h).float().view(B, self.n_mdn, CONT_DIM).clamp(-3.2, 1.5)
        if apply_cal:
            logstd = logstd + torch.log(self.mdn_std_scale.clamp(min=0.5, max=2.5))
        return log_pi, mu, logstd

    def _mdn_nll(
        self,
        log_pi: torch.Tensor,
        mu: torch.Tensor,
        logstd: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # log_pi: (B, M), mu/logstd: (B, M, 4), target/mask: (B, 4)
        tgt = target.float().unsqueeze(1)   # (B, 1, 4)
        msk = mask.float().unsqueeze(1)     # (B, 1, 4)
        std = torch.exp(logstd)
        z = (tgt - mu) / std
        log_gauss_d = -0.5 * (z ** 2 + 2.0 * logstd + math.log(2.0 * math.pi))
        log_prob_comp = (log_gauss_d * msk).sum(dim=-1)  # (B, M)
        log_prob = torch.logsumexp(log_pi + log_prob_comp, dim=-1)  # (B,)
        return -log_prob

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        """Exact Neural Posterior Estimation negative log-likelihood `-log q_phi(theta | y)`."""
        g_emb, part_embs = self.encode(
            batch["node_static"],
            batch["node_ts"],
            batch["clip_mask"],
            batch["node_pad_mask"],
            batch["global_feats"],
        )
        B, N, D = part_embs.shape
        device = g_emb.device
        node_is_joint = batch["node_is_joint"]
        node_is_body = batch["node_is_body"]
        w_valid = self._where_mask(node_is_joint, node_is_body)

        h = g_emb
        total_nll = torch.zeros(B, dtype=torch.float32, device=device)
        metrics = {"nll_stop": 0.0, "nll_disc": 0.0, "nll_ptr": 0.0, "nll_cont": 0.0}

        for k in range(MAX_SLOTS):
            slot_h = h + self.slot_pos_emb(torch.full((B,), k, dtype=torch.long, device=device))
            # Exists flag for slot k (all worlds at k=0 get scored; k>0 only if k-1 existed)
            prev_active = torch.ones(B, dtype=torch.bool, device=device) if k == 0 else batch["slot_valid"][:, k - 1]
            cur_valid = batch["slot_valid"][:, k]  # (B,) bool

            cont_logit = self.continue_head(slot_h).squeeze(-1).float()
            loss_stop = F.binary_cross_entropy_with_logits(cont_logit, cur_valid.float(), reduction="none")
            loss_stop = loss_stop * prev_active.float()
            total_nll = total_nll + loss_stop
            metrics["nll_stop"] += float(loss_stop.mean().item())

            if not cur_valid.any():
                break

            w_tgt = batch["where"][:, k]
            when_tgt = batch["when"][:, k]
            what_tgt = batch["what"][:, k]
            side_tgt = batch["side"][:, k]
            axis_tgt = batch["axis"][:, k]
            ptr1_tgt = batch["ptr1"][:, k]  # global node index in [0..N-1]
            ptr2_tgt = batch["ptr2"][:, k]  # global node index in [0..N-1]
            cont_tgt = batch["cont"][:, k]
            cont_msk = batch["cont_mask"][:, k]
            cv_f = cur_valid.float()

            # 1. Where loss
            w_logits = self.where_head(slot_h).float().masked_fill(~w_valid, -1e4)
            loss_w = F.cross_entropy(w_logits, w_tgt, reduction="none") * cv_f

            # 2. Pointer 1 loss (over joints if where==0, else over bodies)
            w_e = self.where_emb(w_tgt)
            is_j_term = (w_tgt == 0).unsqueeze(1)
            ptr1_mask = torch.where(is_j_term, node_is_joint, node_is_body)
            ptr1_logits = self._pointer_logits(torch.cat([slot_h, w_e], dim=-1), part_embs, ptr1_mask, self.ptr1_q, self.ptr1_k).float()
            loss_p1 = F.cross_entropy(ptr1_logits, ptr1_tgt, reduction="none") * cv_f

            # Gather part1 embedding
            idx1 = ptr1_tgt.view(B, 1, 1).expand(B, 1, D)
            p1_emb = part_embs.gather(1, idx1).squeeze(1)

            # 3. Pointer 2 loss (only for where == 2 'pair', excluding ptr1)
            is_pair = (w_tgt == 2) & cur_valid
            ptr2_mask = node_is_body.clone()
            ptr2_mask.scatter_(1, ptr1_tgt.unsqueeze(1), False)
            # Ensure at least one True on non-pair rows to avoid NaN softmax
            safe_p2_mask = torch.where(is_pair.unsqueeze(1), ptr2_mask, node_is_body | node_is_joint)
            ptr2_logits = self._pointer_logits(torch.cat([slot_h, p1_emb, w_e], dim=-1), part_embs, safe_p2_mask, self.ptr2_q, self.ptr2_k).float()
            loss_p2 = F.cross_entropy(ptr2_logits, ptr2_tgt, reduction="none") * is_pair.float()

            idx2 = ptr2_tgt.view(B, 1, 1).expand(B, 1, D)
            p2_emb = torch.where(is_pair.unsqueeze(1), part_embs.gather(1, idx2).squeeze(1), torch.zeros_like(p1_emb))

            # 4. Axis, When, What, Side losses
            ctx = torch.cat([slot_h, p1_emb, p2_emb, w_e], dim=-1)
            use_axis = (w_tgt != 0) & cur_valid
            loss_ax = F.cross_entropy(self.axis_head(ctx).float(), axis_tgt, reduction="none") * use_axis.float()

            when_logits = self.when_head(ctx).float()
            loss_when = F.cross_entropy(when_logits, when_tgt, reduction="none") * cv_f
            when_e = self.when_emb(when_tgt)

            what_logits = self.what_head(torch.cat([ctx, when_e], dim=-1)).float()
            loss_what = F.cross_entropy(what_logits, what_tgt, reduction="none") * cv_f
            what_e = self.what_emb(what_tgt)

            side_logits = self.side_head(torch.cat([ctx, when_e, what_e], dim=-1)).float()
            loss_side = F.cross_entropy(side_logits, side_tgt, reduction="none") * cv_f
            sa_e = self.side_axis_emb(side_tgt * N_AXIS + axis_tgt)

            # 5. MDN continuous parameter loss
            log_pi, mu, logstd = self._slot_mdn_params(torch.cat([ctx, when_e, what_e, sa_e], dim=-1))
            loss_cont = self._mdn_nll(log_pi, mu, logstd, cont_tgt, cont_msk) * cv_f

            loss_disc = loss_w + loss_ax + loss_when + loss_what + loss_side
            loss_ptr = loss_p1 + loss_p2
            total_nll = total_nll + loss_disc + loss_ptr + loss_cont
            metrics["nll_disc"] += float(loss_disc.mean().item())
            metrics["nll_ptr"] += float(loss_ptr.mean().item())
            metrics["nll_cont"] += float(loss_cont.mean().item())

            # Update autoregressive hidden state with teacher-forced term embedding
            term_in = self.prev_term_proj(torch.cat([p1_emb, p2_emb, w_e, when_e, what_e, sa_e, cont_tgt], dim=-1))
            h = torch.where(cur_valid.unsqueeze(1), self.term_gru(term_in, h), h)

        loss = total_nll.mean()
        metrics["nll_total"] = float(loss.item())
        return loss, metrics

    @torch.no_grad()
    def sample_posterior(
        self,
        feats: dict[str, np.ndarray],
        m_fit: Any,
        ref: ReferenceFrame,
        *,
        n_samples: int = 32,
        temperature: float = 1.0,
        force_non_empty: bool = False,
        apply_cal: bool = True,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        """Draw `n_samples` full explanations from `q_phi(theta | y)` with exact log-probabilities.

        Deterministic given `(feats, seed)` so exact twin recordings produce bit-identical posteriors.
        """
        self.eval()
        dev = torch.device(device)
        batch = collate_sbi_batch([{"feats": feats, "terms": [], "n_terms": 0}], device=dev)
        g_emb, part_embs = self.encode(
            batch["node_static"],
            batch["node_ts"],
            batch["clip_mask"],
            batch["node_pad_mask"],
            batch["global_feats"],
        )
        node_is_joint = batch["node_is_joint"]  # (1, N)
        node_is_body = batch["node_is_body"]    # (1, N)
        w_valid = self._where_mask(node_is_joint, node_is_body)
        Nj = int(feats["n_joints"])

        # Exact P(nothing hidden) at slot 0
        slot0_h = g_emb + self.slot_pos_emb(torch.zeros(1, dtype=torch.long, device=dev))
        p_has_any = float(torch.sigmoid(self.continue_head(slot0_h).squeeze()).item())
        p_nothing = 1.0 - p_has_any

        # Vectorized sampling of S = n_samples independent draws from q_phi
        S = int(n_samples)
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))

        h = g_emb.expand(S, -1).clone()
        pe = part_embs.expand(S, -1, -1)
        nj_s = node_is_joint.expand(S, -1)
        nb_s = node_is_body.expand(S, -1)
        wv_s = w_valid.expand(S, -1)

        alive = torch.ones(S, dtype=torch.bool, device=dev)
        logq = torch.zeros(S, dtype=torch.float32, device=dev)
        raw_terms: list[list[dict[str, Any]]] = [[] for _ in range(S)]

        for k in range(MAX_SLOTS):
            if not alive.any():
                break
            slot_h = h + self.slot_pos_emb(torch.full((S,), k, dtype=torch.long, device=dev))
            c_logit = self.continue_head(slot_h).squeeze(-1).float() / max(temperature, 1e-3)
            p_cont = torch.sigmoid(c_logit)
            u_draw = torch.rand(S, generator=gen, device=dev)
            if k == 0 and force_non_empty:
                go = alive.clone()
            else:
                go = alive & (u_draw < p_cont)
            stop_now = alive & (~go)
            logq = logq + torch.where(go, F.logsigmoid(c_logit), torch.where(stop_now, F.logsigmoid(-c_logit), torch.zeros_like(logq)))
            alive = go
            if not alive.any():
                break

            def _cat_sample(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                lp = F.log_softmax(logits.float() / max(temperature, 1e-3), dim=-1)
                probs = torch.exp(lp)
                idx = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
                return idx, lp.gather(1, idx.unsqueeze(1)).squeeze(1)

            w_logits = self.where_head(slot_h).float().masked_fill(~wv_s, -1e4)
            w_idx, lp_w = _cat_sample(w_logits)
            w_e = self.where_emb(w_idx)

            ptr1_mask = torch.where((w_idx == 0).unsqueeze(1), nj_s, nb_s)
            p1_logits = self._pointer_logits(torch.cat([slot_h, w_e], dim=-1), pe, ptr1_mask, self.ptr1_q, self.ptr1_k)
            p1_idx, lp_p1 = _cat_sample(p1_logits)
            p1_emb = pe.gather(1, p1_idx.view(S, 1, 1).expand(S, 1, self.d_model)).squeeze(1)

            is_pair = (w_idx == 2) & alive
            ptr2_mask = nb_s.clone()
            ptr2_mask.scatter_(1, p1_idx.unsqueeze(1), False)
            safe_p2 = torch.where(is_pair.unsqueeze(1), ptr2_mask, nb_s | nj_s)
            p2_logits = self._pointer_logits(torch.cat([slot_h, p1_emb, w_e], dim=-1), pe, safe_p2, self.ptr2_q, self.ptr2_k)
            p2_idx, lp_p2 = _cat_sample(p2_logits)
            p2_emb = torch.where(is_pair.unsqueeze(1), pe.gather(1, p2_idx.view(S, 1, 1).expand(S, 1, self.d_model)).squeeze(1), torch.zeros_like(p1_emb))

            ctx = torch.cat([slot_h, p1_emb, p2_emb, w_e], dim=-1)
            ax_idx, lp_ax = _cat_sample(self.axis_head(ctx))
            when_idx, lp_when = _cat_sample(self.when_head(ctx))
            when_e = self.when_emb(when_idx)
            what_idx, lp_what = _cat_sample(self.what_head(torch.cat([ctx, when_e], dim=-1)))
            what_e = self.what_emb(what_idx)
            side_idx, lp_side = _cat_sample(self.side_head(torch.cat([ctx, when_e, what_e], dim=-1)))
            sa_e = self.side_axis_emb(side_idx * N_AXIS + ax_idx)

            log_pi, mu, logstd = self._slot_mdn_params(torch.cat([ctx, when_e, what_e, sa_e], dim=-1), apply_cal=apply_cal)
            comp_idx, _ = _cat_sample(log_pi)
            mu_c = mu.gather(1, comp_idx.view(S, 1, 1).expand(S, 1, CONT_DIM)).squeeze(1)
            std_c = torch.exp(logstd.gather(1, comp_idx.view(S, 1, 1).expand(S, 1, CONT_DIM)).squeeze(1))
            eps = torch.randn((S, CONT_DIM), generator=gen, device=dev)
            cont_draw = mu_c + std_c * eps
            # Evaluate exact continuous log-density under full mixture (using active masks)
            use_th = ((when_idx == 1) | (when_idx == 2) | (when_idx == 3)).float()
            use_wd = ((what_idx == 0) | (what_idx == 1) | (what_idx == 4)).float()
            use_ex = (what_idx == 4).float()
            cmask = torch.stack([use_th, torch.ones_like(use_th), use_wd, use_ex], dim=-1)
            lp_cont = -self._mdn_nll(log_pi, mu, logstd, cont_draw, cmask)

            step_lp = lp_w + lp_p1 + torch.where(is_pair, lp_p2, torch.zeros_like(lp_p2)) \
                + torch.where(w_idx != 0, lp_ax, torch.zeros_like(lp_ax)) + lp_when + lp_what + lp_side + lp_cont
            logq = logq + torch.where(alive, step_lp, torch.zeros_like(logq))

            # Record decoded terms on CPU
            alive_np = alive.cpu().numpy()
            w_np, p1_np, p2_np = w_idx.cpu().numpy(), p1_idx.cpu().numpy(), p2_idx.cpu().numpy()
            ax_np, wn_np, wt_np, sd_np = ax_idx.cpu().numpy(), when_idx.cpu().numpy(), what_idx.cpu().numpy(), side_idx.cpu().numpy()
            c_np = cont_draw.cpu().numpy()
            for si in range(S):
                if alive_np[si]:
                    loc1 = int(p1_np[si]) if w_np[si] == 0 else int(p1_np[si]) - Nj
                    loc2 = int(p2_np[si]) - Nj if w_np[si] == 2 else 0
                    raw_terms[si].append({
                        "where": int(w_np[si]),
                        "when": int(wn_np[si]),
                        "what": int(wt_np[si]),
                        "side": int(sd_np[si]),
                        "axis": int(ax_np[si]),
                        "loc1": loc1,
                        "loc2": loc2,
                        "cont": c_np[si],
                    })

            term_in = self.prev_term_proj(torch.cat([p1_emb, p2_emb, w_e, when_e, what_e, sa_e, cont_draw], dim=-1))
            h = torch.where(alive.unsqueeze(1), self.term_gru(term_in, h), h)

        effect_sets = []
        for si in range(S):
            terms = tuple(
                decode_term(
                    m_fit, ref,
                    rt["where"], rt["when"], rt["what"], rt["side"], rt["axis"],
                    rt["loc1"], rt["loc2"], rt["cont"],
                )
                for rt in raw_terms[si]
            )
            effect_sets.append(EffectSet(terms=terms))

        return {
            "p_nothing": p_nothing,
            "p_has_mechanism": p_has_any,
            "effect_sets": effect_sets,
            "raw_terms": raw_terms,
            "logq": logq.cpu().numpy(),
        }

    @torch.no_grad()
    def slot0_conditionals(
        self,
        feats: dict[str, np.ndarray],
        true_term: dict[str, Any] | None,
        *,
        device: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        """Exact posterior marginals & conditional MDN parameters at slot 0 (for SBC & honesty audit)."""
        self.eval()
        dev = torch.device(device)
        batch = collate_sbi_batch([{"feats": feats, "terms": [true_term] if true_term else [], "n_terms": 1 if true_term else 0}], device=dev)
        g_emb, part_embs = self.encode(
            batch["node_static"],
            batch["node_ts"],
            batch["clip_mask"],
            batch["node_pad_mask"],
            batch["global_feats"],
        )
        slot0_h = g_emb + self.slot_pos_emb(torch.zeros(1, dtype=torch.long, device=dev))
        p_has = float(torch.sigmoid(self.continue_head(slot0_h).squeeze()).item())
        w_valid = self._where_mask(batch["node_is_joint"], batch["node_is_body"])
        p_where = F.softmax(self.where_head(slot0_h).float().masked_fill(~w_valid, -1e4), dim=-1)[0].cpu().numpy()

        out: dict[str, Any] = {
            "p_nothing": 1.0 - p_has,
            "p_has_mechanism": p_has,
            "p_where": p_where,
        }
        if true_term is not None:
            w_t = batch["where"][:, 0]
            wn_t = batch["when"][:, 0]
            wt_t = batch["what"][:, 0]
            sd_t = batch["side"][:, 0]
            ax_t = batch["axis"][:, 0]
            p1_t = batch["ptr1"][:, 0]
            p2_t = batch["ptr2"][:, 0]
            w_e = self.where_emb(w_t)
            p1_emb = part_embs[0, p1_t[0]].unsqueeze(0)
            p2_emb = part_embs[0, p2_t[0]].unsqueeze(0) if int(w_t[0]) == 2 else torch.zeros_like(p1_emb)
            ctx = torch.cat([slot0_h, p1_emb, p2_emb, w_e], dim=-1)
            when_e = self.when_emb(wn_t)
            what_e = self.what_emb(wt_t)
            sa_e = self.side_axis_emb(sd_t * N_AXIS + ax_t)
            log_pi, mu, logstd = self._slot_mdn_params(torch.cat([ctx, when_e, what_e, sa_e], dim=-1), apply_cal=True)
            out["mdn_pi"] = torch.exp(log_pi)[0].cpu().numpy()
            out["mdn_mu"] = mu[0].cpu().numpy()
            out["mdn_std"] = torch.exp(logstd)[0].cpu().numpy()
        return out


def collate_sbi_batch(
    episodes: list[dict[str, Any]],
    *,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Pad variable-size part graphs into a dense PyTorch batch."""
    B = len(episodes)
    max_n = max(int(ep["feats"]["node_static"].shape[0]) for ep in episodes)

    node_static = np.zeros((B, max_n, NODE_STATIC_DIM), dtype=np.float32)
    node_ts = np.zeros((B, max_n, 2, N_TICKS, TS_CHAN_DIM), dtype=np.float32)
    clip_mask = np.zeros((B, 2), dtype=np.float32)
    node_pad = np.ones((B, max_n), dtype=bool)
    node_is_joint = np.zeros((B, max_n), dtype=bool)
    node_is_body = np.zeros((B, max_n), dtype=bool)
    global_feats = np.zeros((B, GLOBAL_DIM), dtype=np.float32)

    slot_valid = np.zeros((B, MAX_SLOTS), dtype=bool)
    where = np.zeros((B, MAX_SLOTS), dtype=np.int64)
    when = np.zeros((B, MAX_SLOTS), dtype=np.int64)
    what = np.zeros((B, MAX_SLOTS), dtype=np.int64)
    side = np.zeros((B, MAX_SLOTS), dtype=np.int64)
    axis = np.zeros((B, MAX_SLOTS), dtype=np.int64)
    ptr1 = np.zeros((B, MAX_SLOTS), dtype=np.int64)
    ptr2 = np.zeros((B, MAX_SLOTS), dtype=np.int64)
    cont = np.zeros((B, MAX_SLOTS, CONT_DIM), dtype=np.float32)
    cont_mask = np.zeros((B, MAX_SLOTS, CONT_DIM), dtype=np.float32)

    for bi, ep in enumerate(episodes):
        f = ep["feats"]
        N = int(f["node_static"].shape[0])
        Nj = int(f["n_joints"])
        node_static[bi, :N] = f["node_static"]
        node_ts[bi, :N] = f["node_ts"]
        clip_mask[bi] = f["clip_mask"]
        node_pad[bi, :N] = False
        node_is_joint[bi, :N] = f["node_is_joint"]
        node_is_body[bi, :N] = f["node_is_body"]
        global_feats[bi] = f["global_feats"]

        for k, t in enumerate(ep["terms"][:MAX_SLOTS]):
            slot_valid[bi, k] = True
            w_id = int(t["where"])
            where[bi, k] = w_id
            when[bi, k] = int(t["when"])
            what[bi, k] = int(t["what"])
            side[bi, k] = int(t["side"])
            axis[bi, k] = int(t["axis"])
            ptr1[bi, k] = int(t["loc1"]) if w_id == 0 else (Nj + int(t["loc1"]))
            ptr2[bi, k] = (Nj + int(t["loc2"])) if w_id == 2 else 0
            cont[bi, k] = t["cont"]
            cont_mask[bi, k] = t["cont_mask"]

    dev = torch.device(device)
    return {
        "node_static": torch.from_numpy(node_static).to(dev),
        "node_ts": torch.from_numpy(node_ts).to(dev),
        "clip_mask": torch.from_numpy(clip_mask).to(dev),
        "node_pad_mask": torch.from_numpy(node_pad).to(dev),
        "node_is_joint": torch.from_numpy(node_is_joint).to(dev),
        "node_is_body": torch.from_numpy(node_is_body).to(dev),
        "global_feats": torch.from_numpy(global_feats).to(dev),
        "slot_valid": torch.from_numpy(slot_valid).to(dev),
        "where": torch.from_numpy(where).to(dev),
        "when": torch.from_numpy(when).to(dev),
        "what": torch.from_numpy(what).to(dev),
        "side": torch.from_numpy(side).to(dev),
        "axis": torch.from_numpy(axis).to(dev),
        "ptr1": torch.from_numpy(ptr1).to(dev),
        "ptr2": torch.from_numpy(ptr2).to(dev),
        "cont": torch.from_numpy(cont).to(dev),
        "cont_mask": torch.from_numpy(cont_mask).to(dev),
    }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
