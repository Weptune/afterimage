"""Models and non-neural baselines for Neon Film Dynamics.

All models consume ONLY strictly observable features from inputs.npz (never ground truth,
visibility masks, seed IDs, or second-film outcomes).

Included:
  1. TrainNorm: train-only feature standardization (fit on train split only).
  2. AnalyticalResidualLinear: ridge regression residual correction on observable contact/residual
     features + non-neural logistic risk & value calibrators.
  3. DirectNeural: matched-capacity (~0.6M params) permutation-invariant surface-set + Demo 1
     encoder + cross-attention temporal GRU predicting trajectory WITHOUT frozen nominal path.
  4. PhysicsResidualNeural: proposed compact (~0.65M params) contact-aware residual dynamics
     model conditioned on Demo 1 track, variable-size surface tokens (with per-step surface
     cross-attention), intervention, and frozen nominal trajectory + contact phase features.
     Outputs anchored residual (dx, dy), sequence risk logit, per-step risk logits, and
     expected 2nd-film gain logit.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T_HZ = 60
T_HORIZON = 4.0
T_STEPS = 241
T_GRID = np.linspace(0.0, T_HORIZON, T_STEPS, dtype=np.float32)

# Strictly observable keys used by models (enforced by zero-leakage invariance test)
OBSERVABLE_KEYS = (
    "course_scalars",
    "interv",
    "demo1_seq",
    "surf_feats",
    "surf_mask",
    "nom_xy",
    "nom_uv",
    "nom_vxy",
    "ens_spread",
    "ens_mean_dxy",
    "contact_feats",
    "px_est",
    "sure_t",
    "sure_empty",
    "nom_hit_untouched",
    "nom_hit_tip",
    "nom_first_hit_t",
)


class TrainNorm:
    """Standardization statistics computed strictly on the training split (query_ok == True)."""

    def __init__(self, stats: dict):
        self.stats = stats

    @classmethod
    def fit(cls, inp: dict):
        ok = inp["query_ok"]
        stats = {}
        for k in ("course_scalars", "interv", "demo1_seq", "nom_xy", "nom_vxy", "ens_mean_dxy", "contact_feats"):
            x = inp[k][ok].astype(np.float64)
            axes = tuple(range(x.ndim - 1))
            mu = x.mean(axis=axes)
            sd = x.std(axis=axes)
            sd = np.where(sd < 1e-4, 1.0, sd)
            stats[k] = (mu.astype(np.float32), sd.astype(np.float32))
        # Masked surface stats
        sf = inp["surf_feats"][ok]
        sm = inp["surf_mask"][ok]
        valid_sf = sf[sm].astype(np.float64)
        mu_s = valid_sf.mean(axis=0)
        sd_s = valid_sf.std(axis=0)
        sd_s = np.where(sd_s < 1e-4, 1.0, sd_s)
        stats["surf_feats"] = (mu_s.astype(np.float32), sd_s.astype(np.float32))

        es = inp["ens_spread"][ok].astype(np.float64)
        stats["ens_spread"] = (
            np.array(es.mean(), dtype=np.float32),
            np.array(max(1e-4, es.std()), dtype=np.float32),
        )
        return cls(stats)

    def norm_np(self, k: str, x: np.ndarray) -> np.ndarray:
        mu, sd = self.stats[k]
        return np.clip((x - mu) / sd, -8.0, 8.0).astype(np.float32)

    def state_dict(self) -> dict:
        return {k: (mu.tolist(), sd.tolist()) for k, (mu, sd) in self.stats.items()}

    @classmethod
    def from_state_dict(cls, d: dict):
        return cls({k: (np.array(mu, dtype=np.float32), np.array(sd, dtype=np.float32)) for k, (mu, sd) in d.items()})


def extract_risk_tabular(inp: dict) -> np.ndarray:
    """Strictly observable 22-dim summary vector for non-neural risk & value calibrators."""
    cs = inp["course_scalars"]
    iv = inp["interv"]
    es = inp["ens_spread"]
    cf = inp["contact_feats"]
    sf = inp["surf_feats"]
    sm = inp["surf_mask"]
    N = len(cs)
    out = np.zeros((N, 22), dtype=np.float32)
    # Summary of observable ensemble spread over time
    in_frame_nom = (cf[:, :, 9] < 0.5)  # observable nominal in-frame indicator
    max_es = np.where(in_frame_nom, es, 0.0).max(axis=1)
    mean_es = (np.where(in_frame_nom, es, 0.0).sum(axis=1)) / np.maximum(1.0, in_frame_nom.sum(axis=1))
    # Max e_std across valid surfaces
    e_std_max = np.where(sm, sf[:, :, 20], 0.0).max(axis=1)
    n_untouched_surf = np.where(sm, 1.0 - sf[:, :, 16], 0.0).sum(axis=1)
    max_cum_hits = cf[:, :, 0].max(axis=1)
    max_cum_edges = cf[:, :, 3].max(axis=1)
    max_vn = cf[:, :, 8].max(axis=1)
    nom_dur = in_frame_nom.sum(axis=1) / float(T_HZ)
    sure_frac = np.minimum(inp["sure_t"], np.maximum(0.05, nom_dur)) / np.maximum(0.05, nom_dur)

    out[:, 0] = cs[:, 3]  # fit_off_px
    out[:, 1] = cs[:, 4]  # fit_off_m
    out[:, 2] = cs[:, 5]  # demo1_res_rms_m
    out[:, 3] = cs[:, 6]  # n_ways / 14
    out[:, 4] = cs[:, 7]  # n_surfaces_fit
    out[:, 5] = cs[:, 8]  # n_surfaces_added
    out[:, 6] = cs[:, 9]  # lost_clicks
    out[:, 7] = inp["sure_t"]
    out[:, 8] = inp["sure_empty"].astype(np.float32)
    out[:, 9] = sure_frac
    out[:, 10] = max_es
    out[:, 11] = mean_es
    out[:, 12] = inp["nom_hit_untouched"].astype(np.float32)
    out[:, 13] = inp["nom_hit_tip"].astype(np.float32)
    out[:, 14] = inp["nom_first_hit_t"]
    out[:, 15] = max_cum_hits
    out[:, 16] = max_cum_edges
    out[:, 17] = max_vn
    out[:, 18] = iv[:, 0]  # is_moved
    out[:, 19] = np.abs(iv[:, 1]) + np.hypot(iv[:, 2], iv[:, 3]) + np.abs(iv[:, 4])  # interv magnitude
    out[:, 20] = e_std_max
    out[:, 21] = n_untouched_surf
    return out


class LogisticCalibrator:
    """L2-regularized logistic regression fitted with PyTorch LBFGS (no sklearn dependency)."""

    def __init__(self, l2: float = 1.0):
        self.l2 = l2
        self.mu = None
        self.sd = None
        self.w = None
        self.b = 0.0
        self.temp = 1.0
        self.bias_cal = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = X.astype(np.float64)
        y = y.astype(np.float64)
        self.mu = X.mean(axis=0)
        self.sd = np.where(X.std(axis=0) < 1e-4, 1.0, X.std(axis=0))
        Xn = np.clip((X - self.mu) / self.sd, -8.0, 8.0)
        xt = torch.tensor(Xn, dtype=torch.float64)
        yt = torch.tensor(y, dtype=torch.float64)
        w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=100)

        def closure():
            opt.zero_grad()
            logits = xt @ w + b
            loss = F.binary_cross_entropy_with_logits(logits, yt) + 0.5 * self.l2 * (w * w).sum() / len(y)
            loss.backward()
            return loss

        opt.step(closure)
        self.w = w.detach().numpy()
        self.b = float(b.detach().item())
        return self

    def raw_logits(self, X: np.ndarray) -> np.ndarray:
        Xn = np.clip((X.astype(np.float64) - self.mu) / self.sd, -8.0, 8.0)
        return (Xn @ self.w + self.b).astype(np.float64)

    def calibrate_platt(self, X_cal: np.ndarray, y_cal: np.ndarray):
        """Platt scaling on independent calibration partition."""
        z = torch.tensor(self.raw_logits(X_cal), dtype=torch.float64)
        yt = torch.tensor(y_cal.astype(np.float64), dtype=torch.float64)
        a = torch.ones(1, dtype=torch.float64, requires_grad=True)
        c = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([a, c], lr=0.5, max_iter=80)

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(a * z + c, yt) + 1e-3 * ((a - 1.0) ** 2 + c ** 2)
            loss.backward()
            return loss

        opt.step(closure)
        self.temp = float(max(0.05, a.detach().item()))
        self.bias_cal = float(c.detach().item())
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = self.temp * self.raw_logits(X) + self.bias_cal
        return (1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))).astype(np.float32)


def fit_platt_1d(scores_cal: np.ndarray, y_cal: np.ndarray):
    """Fit 1D Platt scaling (a * score + c) on calibration partition only."""
    z = torch.tensor(scores_cal.astype(np.float64), dtype=torch.float64)
    yt = torch.tensor(y_cal.astype(np.float64), dtype=torch.float64)
    a = torch.ones(1, dtype=torch.float64, requires_grad=True)
    c = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, c], lr=0.5, max_iter=80)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a * z + c, yt) + 1e-3 * ((a - 1.0) ** 2 + c ** 2)
        loss.backward()
        return loss

    opt.step(closure)
    a_v, c_v = float(a.detach().item()), float(c.detach().item())
    return lambda s: (1.0 / (1.0 + np.exp(-np.clip(a_v * s + c_v, -30.0, 30.0)))).astype(np.float32)


class AnalyticalResidualLinear:
    """Baseline #2: Non-neural residual correction (ridge regression on observable Demo 1
    residuals, ensemble mean shift, contact phase, and intervention features) + calibrated
    logistic risk & value baselines.
    """

    def __init__(self, alpha: float = 100.0):
        self.alpha = alpha
        self.mu = None
        self.sd = None
        self.W = None
        self.risk_clf = LogisticCalibrator(l2=2.0)
        self.value_reg = None

    @staticmethod
    def _step_features(inp: dict, idx: np.ndarray) -> np.ndarray:
        # Per-timestep observable features: [M, T, D]
        M = len(idx)
        t_norm = np.broadcast_to(T_GRID[None, :, None] / T_HORIZON, (M, T_STEPS, 1))
        t_sq = t_norm ** 2
        nom_xy = inp["nom_xy"][idx]
        nom_vxy = inp["nom_vxy"][idx]
        es = inp["ens_spread"][idx][:, :, None]
        emd = inp["ens_mean_dxy"][idx]
        cf = inp["contact_feats"][idx]
        # Demo 1 residual summary (observable!)
        d1 = inp["demo1_seq"][idx]  # [M, 64, 5] -> cols 3,4 are (dx_res, dy_res)
        d1_mean = np.broadcast_to(d1[:, :, 3:5].mean(axis=1, keepdims=True), (M, T_STEPS, 2))
        d1_end = np.broadcast_to(d1[:, -8:, 3:5].mean(axis=1, keepdims=True), (M, T_STEPS, 2))
        iv = np.broadcast_to(inp["interv"][idx][:, None, :], (M, T_STEPS, 5))
        cs_sub = np.broadcast_to(inp["course_scalars"][idx][:, None, [0, 1, 3, 11, 12, 13]], (M, T_STEPS, 6))
        # Interactions: t * d1_mean, t * emd
        feats = np.concatenate([
            t_norm, t_sq, nom_xy, nom_vxy, es, emd, cf[:, :, :9],
            d1_mean, d1_end, t_norm * d1_mean, iv, cs_sub,
        ], axis=-1).astype(np.float32)
        return feats

    def fit(self, inp_tr: dict, tgt_tr: dict, inp_cal: dict, tgt_cal: dict):
        ok = np.flatnonzero(inp_tr["query_ok"])
        F_tr = self._step_features(inp_tr, ok)  # [M, T, D]
        vis = tgt_tr["vis"][ok]                 # [M, T]
        Y_tr = tgt_tr["res_xy_m"][ok]           # [M, T, 2]
        # Mask to visible steps and clip extreme outliers (>0.25 m) for robust linear fit
        X = F_tr[vis].astype(np.float64)
        Y = np.clip(Y_tr[vis].astype(np.float64), -0.25, 0.25)
        self.mu = X.mean(axis=0)
        self.sd = np.where(X.std(axis=0) < 1e-4, 1.0, X.std(axis=0))
        Xn = np.clip((X - self.mu) / self.sd, -6.0, 6.0)
        D = Xn.shape[1]
        A = Xn.T @ Xn + self.alpha * len(Xn) / 1000.0 * np.eye(D)
        B = Xn.T @ Y
        self.W = np.linalg.solve(A, B).astype(np.float32)

        # Fit non-neural risk classifier (P(film1_fail)) on train, Platt-calibrate on cal
        X_rk_tr = extract_risk_tabular(inp_tr)[ok]
        y_rk_tr = (~tgt_tr["film1_all30"][ok]).astype(np.float32)
        self.risk_clf.fit(X_rk_tr, y_rk_tr)

        ok_cal = np.flatnonzero(inp_cal["query_ok"])
        if len(ok_cal) > 0:
            self.risk_clf.calibrate_platt(extract_risk_tabular(inp_cal)[ok_cal], (~tgt_cal["film1_all30"][ok_cal]).astype(np.float32))

        # Fit non-neural 2nd-film expected gain regressor: y_gain = int(film2_pass) - int(film1_pass)
        y_gain_tr = tgt_tr["film2_all30"][ok].astype(np.float64) - tgt_tr["film1_all30"][ok].astype(np.float64)
        Xg = np.clip((X_rk_tr.astype(np.float64) - self.risk_clf.mu) / self.risk_clf.sd, -6.0, 6.0)
        Xg_b = np.concatenate([Xg, np.ones((len(Xg), 1))], axis=1)
        Dg = Xg_b.shape[1]
        reg = 20.0 * np.eye(Dg); reg[-1, -1] = 0.0
        self.value_reg = np.linalg.solve(Xg_b.T @ Xg_b + reg, Xg_b.T @ y_gain_tr).astype(np.float64)
        return self

    def predict(self, inp: dict):
        N = len(inp["query_ok"])
        ok = np.flatnonzero(inp["query_ok"])
        uv_pred = inp["nom_uv"].copy()
        risk_prob = np.ones((N,), dtype=np.float32)  # fit failed -> risk 1.0
        exp_gain = np.zeros((N,), dtype=np.float32)
        if len(ok) > 0:
            F_all = self._step_features(inp, ok)
            Xn = np.clip((F_all - self.mu) / self.sd, -6.0, 6.0)
            dxy = Xn @ self.W  # [M, T, 2] in fitted meters
            # Anchor smoothly to 0 at t=0
            gate = np.minimum(1.0, T_GRID / 0.05)[None, :, None]
            dxy = np.clip(dxy * gate, -0.35, 0.35)
            px = inp["px_est"][ok][:, None]
            uv_pred[ok, :, 0] = inp["nom_uv"][ok, :, 0] + dxy[:, :, 0] * px
            uv_pred[ok, :, 1] = inp["nom_uv"][ok, :, 1] - dxy[:, :, 1] * px

            X_rk = extract_risk_tabular(inp)[ok]
            risk_prob[ok] = self.risk_clf.predict_proba(X_rk)
            Xg = np.clip((X_rk.astype(np.float64) - self.risk_clf.mu) / self.risk_clf.sd, -6.0, 6.0)
            Xg_b = np.concatenate([Xg, np.ones((len(Xg), 1))], axis=1)
            exp_gain[ok] = (Xg_b @ self.value_reg).astype(np.float32)
        return {"uv_pred": uv_pred, "risk_prob": risk_prob, "exp_gain": exp_gain}


# ---------------- Neural Architectures (~0.55M - 0.70M params) ----------------

class DemoEncoder(nn.Module):
    """Encodes the 64-step observed Demo 1 track + analytical fit residual."""

    def __init__(self, in_dim: int = 5, d_model: int = 96):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True, bidirectional=True)
        self.proj = nn.Sequential(nn.Linear(d_model * 4, d_model), nn.LayerNorm(d_model), nn.GELU())

    def forward(self, demo_seq: torch.Tensor) -> torch.Tensor:
        # demo_seq: [B, 64, 5]
        h = self.conv(demo_seq.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)  # [B, 64, 2*d]
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.proj(pooled)  # [B, d_model]


class SurfaceSetEncoder(nn.Module):
    """Strictly permutation-invariant & padding-invariant encoder for variable-size surface tokens."""

    def __init__(self, in_dim: int = 24, d_model: int = 96, n_heads: int = 4):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.pool_attn = nn.Linear(d_model, 1)

    def forward(self, surf_feats: torch.Tensor, surf_mask: torch.Tensor):
        # surf_feats: [B, S, 24], surf_mask: [B, S] (True = valid surface)
        # Zero out padded slots BEFORE any linear layer -> strict padding invariance!
        m = surf_mask.unsqueeze(-1).to(surf_feats.dtype)
        x = self.in_proj(surf_feats * m) * m
        # Protect against all-masked dummy rows (if any)
        any_valid = surf_mask.any(dim=1)
        pad_mask = ~surf_mask
        if not any_valid.all():
            pad_mask = pad_mask.clone()
            pad_mask[~any_valid, 0] = False
        toks = self.enc(x, src_key_padding_mask=pad_mask) * m
        # Permutation-invariant attention + mean pooling
        scores = self.pool_attn(toks).squeeze(-1).masked_fill(~surf_mask, -1e9)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1) * m
        attn_pool = (toks * w).sum(dim=1)
        mean_pool = toks.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return toks, torch.cat([attn_pool, mean_pool], dim=-1)  # [B, S, d], [B, 2*d]


class SurfaceCrossAttention(nn.Module):
    """Lets each trajectory timestep query the variable-size surface token set."""

    def __init__(self, d_q: int, d_s: int, n_heads: int = 4):
        super().__init__()
        self.q_norm = nn.LayerNorm(d_q)
        self.s_norm = nn.LayerNorm(d_s)
        self.attn = nn.MultiheadAttention(d_q, n_heads, kdim=d_s, vdim=d_s, dropout=0.05, batch_first=True)
        self.out_proj = nn.Linear(d_q, d_q)

    def forward(self, q: torch.Tensor, surf_toks: torch.Tensor, surf_mask: torch.Tensor) -> torch.Tensor:
        pad_mask = ~surf_mask
        any_valid = surf_mask.any(dim=1)
        if not any_valid.all():
            pad_mask = pad_mask.clone()
            pad_mask[~any_valid, 0] = False
        qn = self.q_norm(q)
        sn = self.s_norm(surf_toks)
        ctx, _ = self.attn(qn, sn, sn, key_padding_mask=pad_mask, need_weights=False)
        return q + self.out_proj(ctx)


class FilmDynamicsNet(nn.Module):
    """Unified architecture supporting both:
      - mode='physics_residual': Physics-conditioned residual dynamics model (proposed)
      - mode='direct': Direct trajectory predictor with matched capacity, WITHOUT nominal future
    """

    def __init__(self, mode: str = "physics_residual", d_enc: int = 96, d_hid: int = 144):
        super().__init__()
        assert mode in ("physics_residual", "direct")
        self.mode = mode
        self.demo_enc = DemoEncoder(in_dim=5, d_model=d_enc)
        self.surf_enc = SurfaceSetEncoder(in_dim=24, d_model=d_enc, n_heads=4)
        # Context: demo(96) + surf_pool(192) + course_scalars(15) + interv(5) + summary_flags(4) = 312
        self.ctx_proj = nn.Sequential(
            nn.Linear(d_enc * 3 + 15 + 5 + 4, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Linear(d_hid, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
        )
        # Per-step input dim
        # time Fourier/poly features (6) + context (d_hid) + physics features (17 if residual else 0)
        phys_dim = 17 if mode == "physics_residual" else 0
        self.step_in = nn.Sequential(
            nn.Linear(6 + d_hid + phys_dim, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
        )
        self.cross_attn = SurfaceCrossAttention(d_q=d_hid, d_s=d_enc, n_heads=4)
        self.temporal = nn.GRU(d_hid, d_hid, num_layers=2, batch_first=True, bidirectional=True, dropout=0.05)
        self.post = nn.Sequential(
            nn.Linear(d_hid * 2, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
        )
        # Position head (delta_xy for residual, absolute relative xy for direct)
        self.pos_head = nn.Linear(d_hid, 2)
        if mode == "physics_residual":
            # Start near exact frozen analytical physics prior!
            nn.init.zeros_(self.pos_head.weight)
            nn.init.zeros_(self.pos_head.bias)

        # Per-step risk head (P(err(t) > 30mm))
        self.step_risk_head = nn.Linear(d_hid, 1)
        # Sequence-level risk head (P(peak_err > 30mm)) and expected 2nd-film gain head
        self.seq_pool = nn.Linear(d_hid, 1)
        self.risk_head = nn.Sequential(
            nn.Linear(d_hid * 2 + 4, d_hid // 2),
            nn.GELU(),
            nn.Linear(d_hid // 2, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(d_hid * 2 + 4, d_hid // 2),
            nn.GELU(),
            nn.Linear(d_hid // 2, 1),
        )

        # Precompute fixed time basis [1, 241, 6]
        t = torch.linspace(0.0, T_HORIZON, T_STEPS)
        t_norm = t / T_HORIZON
        t_basis = torch.stack([
            t_norm,
            t_norm ** 2,
            torch.sin(math.pi * t_norm),
            torch.cos(math.pi * t_norm),
            torch.sin(2.0 * math.pi * t_norm),
            torch.cos(2.0 * math.pi * t_norm),
        ], dim=-1).unsqueeze(0)
        self.register_buffer("t_basis", t_basis, persistent=False)
        self.register_buffer("start_gate", torch.clamp(t / 0.05, 0.0, 1.0).view(1, T_STEPS, 1), persistent=False)

    def forward(self, batch: dict) -> dict:
        B = batch["course_scalars"].shape[0]
        z_demo = self.demo_enc(batch["demo1_seq"])
        surf_toks, z_surf = self.surf_enc(batch["surf_feats"], batch["surf_mask"])

        if self.mode == "physics_residual":
            flags = torch.stack([
                batch["sure_t"] / T_HORIZON,
                batch["sure_empty"].float(),
                batch["nom_hit_untouched"].float(),
                batch["nom_hit_tip"].float(),
            ], dim=-1)
        else:
            # Direct baseline gets ZERO nominal physics future flags!
            flags = torch.zeros((B, 4), device=z_demo.device, dtype=z_demo.dtype)

        ctx = self.ctx_proj(torch.cat([z_demo, z_surf, batch["course_scalars"], batch["interv"], flags], dim=-1))
        ctx_t = ctx.unsqueeze(1).expand(B, T_STEPS, -1)
        tb = self.t_basis.expand(B, T_STEPS, -1)

        if self.mode == "physics_residual":
            phys_t = torch.cat([
                batch["nom_xy"],
                batch["nom_vxy"],
                batch["ens_spread"].unsqueeze(-1),
                batch["ens_mean_dxy"],
                batch["contact_feats"],
            ], dim=-1)  # 2+2+1+2+10 = 17
            x = torch.cat([tb, ctx_t, phys_t], dim=-1)
        else:
            x = torch.cat([tb, ctx_t], dim=-1)

        h = self.step_in(x)
        h = self.cross_attn(h, surf_toks, batch["surf_mask"])
        h, _ = self.temporal(h)
        h = self.post(h)

        raw_xy = self.pos_head(h) * self.start_gate  # strictly 0 at t=0
        step_risk_logit = self.step_risk_head(h).squeeze(-1)  # [B, T]

        # Attention + max pool for sequence risk and value heads
        w = torch.softmax(self.seq_pool(h).squeeze(-1), dim=-1).unsqueeze(-1)
        h_pool = torch.cat([(h * w).sum(dim=1), h.max(dim=1).values, flags], dim=-1)
        risk_logit = self.risk_head(h_pool).squeeze(-1)
        value_pred = torch.tanh(self.value_head(h_pool).squeeze(-1))  # expected gain in [-1, 1]

        return {
            "pred_xy": raw_xy,              # delta_xy_m if physics_residual, abs rel xy_m if direct
            "risk_logit": risk_logit,
            "step_risk_logit": step_risk_logit,
            "value_pred": value_pred,
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def pack_torch_batch(inp: dict, norm: TrainNorm, indices: np.ndarray, device: torch.device) -> dict:
    """Convert strictly observable inputs at `indices` into normalized PyTorch tensors."""
    return {
        "course_scalars": torch.tensor(norm.norm_np("course_scalars", inp["course_scalars"][indices]), device=device),
        "interv": torch.tensor(norm.norm_np("interv", inp["interv"][indices]), device=device),
        "demo1_seq": torch.tensor(norm.norm_np("demo1_seq", inp["demo1_seq"][indices]), device=device),
        "surf_feats": torch.tensor(norm.norm_np("surf_feats", inp["surf_feats"][indices]), device=device),
        "surf_mask": torch.tensor(inp["surf_mask"][indices], dtype=torch.bool, device=device),
        "nom_xy": torch.tensor(norm.norm_np("nom_xy", inp["nom_xy"][indices]), device=device),
        "nom_vxy": torch.tensor(norm.norm_np("nom_vxy", inp["nom_vxy"][indices]), device=device),
        "ens_spread": torch.tensor(norm.norm_np("ens_spread", inp["ens_spread"][indices]), device=device),
        "ens_mean_dxy": torch.tensor(norm.norm_np("ens_mean_dxy", inp["ens_mean_dxy"][indices]), device=device),
        "contact_feats": torch.tensor(norm.norm_np("contact_feats", inp["contact_feats"][indices]), device=device),
        "sure_t": torch.tensor(inp["sure_t"][indices], dtype=torch.float32, device=device),
        "sure_empty": torch.tensor(inp["sure_empty"][indices], dtype=torch.bool, device=device),
        "nom_hit_untouched": torch.tensor(inp["nom_hit_untouched"][indices], dtype=torch.bool, device=device),
        "nom_hit_tip": torch.tensor(inp["nom_hit_tip"][indices], dtype=torch.bool, device=device),
    }


def pred_xy_to_uv(pred_xy: np.ndarray, inp: dict, indices: np.ndarray, mode: str) -> np.ndarray:
    """Convert model position output (meters) back to 640x400 camera pixels using strictly observable fitted px."""
    px = inp["px_est"][indices][:, None]
    if mode == "physics_residual":
        u = inp["nom_uv"][indices, :, 0] + pred_xy[:, :, 0] * px
        v = inp["nom_uv"][indices, :, 1] - pred_xy[:, :, 1] * px
    else:
        # Direct mode predicts relative xy_m from query start pixel nom_uv[:, 0]
        u = inp["nom_uv"][indices, 0:1, 0] + pred_xy[:, :, 0] * px
        v = inp["nom_uv"][indices, 0:1, 1] - pred_xy[:, :, 1] * px
    return np.stack([u, v], axis=-1).astype(np.float32)


if __name__ == "__main__":
    m_res = FilmDynamicsNet("physics_residual")
    m_dir = FilmDynamicsNet("direct")
    print(f"PhysicsResidualNeural params: {count_parameters(m_res):,}")
    print(f"DirectNeural params:          {count_parameters(m_dir):,}")
