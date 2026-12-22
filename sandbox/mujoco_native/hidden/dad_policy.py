"""Task 3 Step 3: Learned Deep Adaptive Design (DAD) Contrastive EIG Critic & Policy (~250k params).

Trained on a contrastive InfoNCE / Prior-Contrastive-Estimation (PCE) bound of goal-aware
Expected Information Gain (EIG) across variable-actuator machines. Its job is matching
Task 3 Step 2 (`choose_action_goal_aware_cem`) in far less wall time.

Architecture (variable-nu actuator set transformer):
  - Encodes each actuator `a in 0..nu-1` using its frozen Gate B SBI joint embedding (`d=160`),
    its candidate 6-segment action `u_cand[:, a]`, its Clip-1 command summary, and its nominal
    goal-plan command `u_goal[:, a]`.
  - Attends across `[global_emb, act_0..act_{nu-1}]` with 2 Pre-LN Transformer blocks (`d=96`).
  - Outputs:
      1. Scalar predicted goal-aware EIG score `f_psi(ctx, goal, u)` trained with contrastive
         InfoNCE loss across candidate actions + Huber regression to physics goal-aware EIG.
      2. Direct continuous residual policy `pi_psi(ctx, goal)` proposing high-EIG actions in <5 ms.
"""
from __future__ import annotations

import argparse
from copy import copy
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import mujoco as mj
import mujoco.rollout as mj_rollout
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_panel import path as gym_xml_path
from hidden.active_test import (
    N_SEGMENTS,
    _assess_recipe_under_fx,
    _ctrl_bounds,
    _eval_candidates_under_hypotheses,
    _pairwise_eig_score,
    _plan_single_model,
    _recipe_to_u_segments,
    _segments_to_u,
    build_belief_after_clips,
    make_test_ticks,
)
from hidden.dev_panel import _pick_public_goal
from hidden.effects import EffectSet, sample_effect_set
from hidden.eval_gate_b import CKPT_PATH as SBI_CKPT_PATH, _sim_py_track, load_sbi_checkpoint
from hidden.fast_sim import build_control_array
from hidden.machine_gen import FAMILIES as PROC_FAMILIES, generate_machine
from hidden.sbi_features import (
    TRAIN_STD_MACHINES,
    extract_observation,
    get_machine_parts,
    sample_clip_commands,
)
from hidden.sbi_model import HiddenMechanismSBI, collate_sbi_batch

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
DAD_CKPT_PATH = Path(__file__).resolve().parent / "_checkpoints" / "dad_v1.pt"
OUT_DIR = WORKTREE_ROOT / "docs" / "evidence" / "afterimage-hidden-mechanisms"

ACT_FEAT_DIM = 22  # u_cand(6) + u_goal(6) + abs_diff(6) + [dot, norm_u, norm_g, clip1_amp]


class DADGoalCriticPolicy(nn.Module):
    """Variable-actuator Set-Transformer Contrastive EIG Critic + Fast Action Proposal Policy."""

    def __init__(self, sbi_d_model: int = 160, d_model: int = 96, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.d_model = d_model
        self.g_proj = nn.Sequential(nn.Linear(sbi_d_model + 4, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.part_proj = nn.Linear(sbi_d_model, d_model)
        self.act_proj = nn.Sequential(nn.Linear(ACT_FEAT_DIM, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 3,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        # Contrastive EIG scalar critic head
        self.critic_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 1))
        # Direct per-actuator 6-segment proposal residual head (conditioned on part_emb + u_goal + global)
        self.policy_head = nn.Sequential(
            nn.Linear(sbi_d_model * 2 + 8, d_model),
            nn.GELU(),
            nn.Linear(d_model, N_SEGMENTS),
            nn.Tanh(),
        )

    def score_candidates(
        self,
        g_emb: torch.Tensor,          # (B, Ds)
        act_part_embs: torch.Tensor,  # (B, nu, Ds)
        act_mask: torch.Tensor,       # (B, nu) bool (True = PAD)
        u_cands_n: torch.Tensor,      # (B, C, 6, nu) normalized in [-1, 1]
        u_goal_n: torch.Tensor,       # (B, 6, nu) normalized in [-1, 1]
        clip1_amp_n: torch.Tensor,    # (B, nu)
        goal_meta: torch.Tensor,      # (B, 4) [has_goal_seed, n_surv_norm, p_nothing, snr_log]
    ) -> torch.Tensor:
        """Score C candidate actions for each of B worlds -> (B, C) predicted goal-aware EIG."""
        B, C, S, nu = u_cands_n.shape
        # Build (B*C, nu, ACT_FEAT_DIM)
        uc = u_cands_n.permute(0, 1, 3, 2)                                   # (B, C, nu, 6)
        ug = u_goal_n.permute(0, 2, 1).unsqueeze(1).expand(B, C, nu, S)      # (B, C, nu, 6)
        adiff = torch.abs(uc - ug)                                           # (B, C, nu, 6)
        dot = (uc * ug).mean(dim=-1, keepdim=True)
        unorm = torch.sqrt((uc ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        gnorm = torch.sqrt((ug ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        c1a = clip1_amp_n.view(B, 1, nu, 1).expand(B, C, nu, 1)
        af = torch.cat([uc, ug, adiff, dot, unorm, gnorm, c1a], dim=-1)      # (B, C, nu, 22)

        af_flat = af.reshape(B * C, nu, ACT_FEAT_DIM)
        pe_flat = self.part_proj(act_part_embs).unsqueeze(1).expand(B, C, nu, self.d_model).reshape(B * C, nu, self.d_model)
        a_tok = pe_flat + self.act_proj(af_flat)

        g_in = self.g_proj(torch.cat([g_emb, goal_meta], dim=-1)).unsqueeze(1).expand(B, C, self.d_model).reshape(B * C, 1, self.d_model)
        toks = torch.cat([g_in, a_tok], dim=1)  # (BC, 1+nu, D)
        pad_flat = torch.cat(
            [torch.zeros((B * C, 1), dtype=torch.bool, device=act_mask.device),
             act_mask.unsqueeze(1).expand(B, C, nu).reshape(B * C, nu)],
            dim=1,
        )
        enc = self.norm(self.encoder(toks, src_key_padding_mask=pad_flat))
        g_out = enc[:, 0, :]
        valid_a = (~pad_flat[:, 1:]).float().unsqueeze(-1)
        a_pool = (enc[:, 1:, :] * valid_a).sum(dim=1) / valid_a.sum(dim=1).clamp(min=1.0)
        scores = self.critic_head(torch.cat([g_out, a_pool], dim=-1)).squeeze(-1)
        return scores.view(B, C)

    def propose_mean(
        self,
        g_emb: torch.Tensor,          # (B, Ds)
        act_part_embs: torch.Tensor,  # (B, nu, Ds)
        u_goal_n: torch.Tensor,       # (B, 6, nu)
        clip1_amp_n: torch.Tensor,    # (B, nu)
        has_goal: torch.Tensor,       # (B,) float
    ) -> torch.Tensor:
        """Fast direct policy proposing a revealing normalized action (B, 6, nu) in [-1, 1]."""
        B, nu, Ds = act_part_embs.shape
        g_exp = g_emb.unsqueeze(1).expand(B, nu, Ds)
        ug = u_goal_n.permute(0, 2, 1)  # (B, nu, 6)
        c1 = clip1_amp_n.unsqueeze(-1)
        hg = has_goal.view(B, 1, 1).expand(B, nu, 1)
        inp = torch.cat([g_exp, act_part_embs, ug, c1, hg], dim=-1)
        delta = self.policy_head(inp)   # (B, nu, 6) in [-1, 1]
        base = torch.where(hg > 0.5, ug, torch.zeros_like(ug))
        return torch.clamp(base + 0.65 * delta, -1.0, 1.0).permute(0, 2, 1)  # (B, 6, nu)


def _extract_actuator_context(
    sbi_model: HiddenMechanismSBI,
    m_fit: mj.MjModel,
    feats: dict[str, np.ndarray],
    u_clip1: np.ndarray,
    goal_seed: np.ndarray | None,
    n_surv: int,
    p_nothing: float,
    device: str,
) -> dict[str, torch.Tensor]:
    """Encode Clip 1 with frozen Gate B SBI and align per-actuator embeddings + normalized goal seed."""
    dev = torch.device(device)
    batch = collate_sbi_batch([{"feats": feats, "terms": [], "n_terms": 0}], device=dev)
    with torch.no_grad():
        g_emb, part_embs = sbi_model.encode(
            batch["node_static"], batch["node_ts"], batch["clip_mask"], batch["node_pad_mask"], batch["global_feats"]
        )
    joints, _ = get_machine_parts(m_fit)
    j_to_l = {j: i for i, j in enumerate(joints)}
    nu = int(m_fit.nu)
    Ds = int(g_emb.shape[-1])
    act_pe = torch.zeros((1, nu, Ds), dtype=g_emb.dtype, device=dev)
    for ai in range(nu):
        if int(m_fit.actuator_trntype[ai]) == int(mj.mjtTrn.mjTRN_JOINT):
            jid = int(m_fit.actuator_trnid[ai, 0])
            if jid in j_to_l:
                act_pe[0, ai] = part_embs[0, j_to_l[jid]]
                continue
        act_pe[0, ai] = g_emb[0]

    lo, hi, mid, half = _ctrl_bounds(m_fit, scale=0.95)
    safe_half = np.maximum(half, 1e-4)
    if goal_seed is not None:
        ug_n = np.clip((goal_seed - mid[None, :]) / safe_half[None, :], -1.0, 1.0)
        has_g = 1.0
    else:
        ug_n = np.zeros((N_SEGMENTS, nu), dtype=np.float64)
        has_g = 0.0
    c1_amp = np.clip(np.abs((u_clip1 - mid[None, :]) / safe_half[None, :]).max(axis=0), 0.0, 1.5)
    snr_log = float(feats["global_feats"][3])

    return {
        "g_emb": g_emb.detach(),
        "act_part_embs": act_pe.detach(),
        "act_mask": torch.zeros((1, nu), dtype=torch.bool, device=dev),
        "u_goal_n": torch.from_numpy(ug_n.astype(np.float32)).unsqueeze(0).to(dev),
        "clip1_amp_n": torch.from_numpy(c1_amp.astype(np.float32)).unsqueeze(0).to(dev),
        "goal_meta": torch.tensor([[has_g, min(1.0, n_surv / 8.0), p_nothing, snr_log]], dtype=torch.float32, device=dev),
        "has_goal": torch.tensor([has_g], dtype=torch.float32, device=dev),
    }


@torch.no_grad()
def choose_action_dad(
    dad_model: DADGoalCriticPolicy,
    sbi_model: HiddenMechanismSBI,
    m_fit: mj.MjModel,
    surviving: list[dict[str, Any]],
    task: dict,
    ticks: np.ndarray,
    ref: ReferenceFrame,
    feats: dict[str, np.ndarray],
    u_clip1: np.ndarray,
    p_nothing: float,
    sigma_obs: float,
    rng: np.random.Generator,
    *,
    n_candidates: int = 64,
    verify_top: int = 4,
    device: str = "cuda",
    nthread: int = 12,
    rollout_pool: mj_rollout.Rollout | None = None,
) -> dict[str, Any]:
    """Task 3 Step 3: Fast amortized DAD contrastive critic + policy with tiny top-4 C verification."""
    t0 = perf_counter()
    dad_model.eval()
    lo, hi, mid, half = _ctrl_bounds(m_fit, scale=0.95)
    nu = int(m_fit.nu)

    top_s = surviving[:8]
    fxs = [s["fx"] for s in top_s]
    w = np.asarray([s["weight"] for s in top_s], dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)

    # 1. Fast nominal goal plan seed (budget=24 -> ~0.025 s)
    best_plan, _ = _plan_single_model(m_fit, fxs[0], task, seed=3181, budget=24)
    if best_plan is None and not fxs[0].is_empty:
        best_plan, _ = _plan_single_model(m_fit, None, task, seed=3181, budget=24)
    goal_seed = _recipe_to_u_segments(m_fit, best_plan, steps=int(task["steps"]))

    # 2. Extract actuator context & propose + score 64 candidates in ONE ~4 ms GPU forward pass!
    ctx = _extract_actuator_context(sbi_model, m_fit, feats, u_clip1, goal_seed, len(top_s), p_nothing, device)
    u_prop_n = dad_model.propose_mean(ctx["g_emb"], ctx["act_part_embs"], ctx["u_goal_n"], ctx["clip1_amp_n"], ctx["has_goal"])[0].cpu().numpy()

    cands_n = np.empty((n_candidates, N_SEGMENTS, nu), dtype=np.float32)
    cands_n[0] = u_prop_n
    for k in range(1, 16):
        cands_n[k] = np.clip(u_prop_n + rng.normal(0.0, 0.25, size=(N_SEGMENTS, nu)), -1.0, 1.0)
    if goal_seed is not None:
        ug_n = ctx["u_goal_n"][0].cpu().numpy()
        cands_n[16] = ug_n
        for k in range(17, 32):
            cands_n[k] = np.clip(ug_n + rng.normal(0.0, 0.35, size=(N_SEGMENTS, nu)), -1.0, 1.0)
    else:
        cands_n[16:32] = rng.uniform(-1.0, 1.0, size=(16, N_SEGMENTS, nu))
    cands_n[32:] = rng.uniform(-1.0, 1.0, size=(n_candidates - 32, N_SEGMENTS, nu))

    dev = torch.device(device)
    scores_nn = dad_model.score_candidates(
        ctx["g_emb"], ctx["act_part_embs"], ctx["act_mask"],
        torch.from_numpy(cands_n).unsqueeze(0).to(dev),
        ctx["u_goal_n"], ctx["clip1_amp_n"], ctx["goal_meta"],
    )[0].cpu().numpy()

    top_idx = np.argsort(-scores_nn)[:verify_top]
    top_segs = [np.clip(mid[None, :] + cands_n[i] * half[None, :], lo, hi) for i in top_idx]

    # 3. Verify ONLY the top-4 neural picks in ONE tiny C batch (4*M <= 32 rollouts -> ~0.025 s!)
    body_ids = np.asarray(ref.bodies, dtype=np.int32)
    M = len(fxs)
    goal_ok = np.zeros(M, dtype=bool)
    goal_loss = np.zeros(M, dtype=np.float64)
    for mi, fx in enumerate(fxs):
        ok_m, loss_m = _assess_recipe_under_fx(m_fit, fx, task, best_plan)
        goal_ok[mi] = ok_m
        goal_loss[mi] = min(loss_m, 5.0)
    pair_w = 2.0 * (goal_ok[:, None] != goal_ok[None, :]).astype(np.float64) + np.minimum(np.abs(goal_loss[:, None] - goal_loss[None, :]) * 5.0, 2.0)
    np.fill_diagonal(pair_w, 0.0)

    own_pool = rollout_pool is None
    if own_pool:
        rollout_pool = mj_rollout.Rollout(nthread=nthread)
    try:
        u_list = [_segments_to_u(seg, len(ticks)) for seg in top_segs]
        tracks, valid = _eval_candidates_under_hypotheses(m_fit, fxs, ticks, u_list, body_ids, nthread=nthread, rollout_pool=rollout_pool)
        ver_scores = [_pairwise_eig_score(tracks[ci], valid[ci], w, sigma_obs, pair_weights=pair_w) for ci in range(len(top_segs))]
        best_i = int(np.argmax(ver_scores))
        best_seg = top_segs[best_i]
        best_score = float(ver_scores[best_i])
    finally:
        if own_pool:
            rollout_pool.close()

    return {
        "u": _segments_to_u(best_seg, len(ticks)),
        "u_seg": best_seg,
        "score": round(best_score, 4),
        "nn_top_score": round(float(scores_nn[top_idx[0]]), 4),
        "elapsed_s": perf_counter() - t0,
        "method": "dad_learned",
    }


def train_dad(
    *,
    n_train_worlds: int = 360,
    n_cands_per_world: int = 24,
    epochs: int = 25,
    lr: float = 1e-3,
    seed: int = 20261222,
) -> dict:
    """Generate goal-aware EIG training tuples on TRAIN machines only, then train DAD via InfoNCE + regression."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    sbi_model, _ = load_sbi_checkpoint(SBI_CKPT_PATH, device=device)
    sbi_model.eval()
    std_cache = {nm: mj.MjModel.from_xml_path(str(gym_xml_path(nm))) for nm in TRAIN_STD_MACHINES}

    print(f"[DAD] Generating {n_train_worlds} training worlds ({n_cands_per_world} candidates each) on TRAIN machines only...", flush=True)
    t0 = perf_counter()
    dataset: list[dict[str, Any]] = []

    with mj_rollout.Rollout(nthread=12) as pool:
        for wi in range(n_train_worlds):
            use_std = (wi % 4 == 0)
            if use_std:
                nm = TRAIN_STD_MACHINES[(wi // 4) % len(TRAIN_STD_MACHINES)]
                base_m = std_cache[nm]
            else:
                fam = PROC_FAMILIES[wi % len(PROC_FAMILIES)]
                base_m = None
                for _ in range(6):
                    try:
                        base_m, _ = generate_machine(int(rng.integers(150000, 189999)), family=fam)
                        break
                    except AssertionError:
                        continue
                if base_m is None:
                    continue

            joints, bodies = get_machine_parts(base_m)
            mt = copy(base_m)
            mf = copy(base_m)
            t1, u1 = sample_clip_commands(mt, rng, amp=0.30, duration_s=0.8)
            ticks_t = make_test_ticks(mt, duration_s=0.85)

            # Sample 0..2 hidden effects (training split only!)
            d_r = mj.MjData(mt); mj.mj_resetData(mt, d_r)
            c1 = build_control_array(t1, u1)
            qr, vr, xr = [], [], []
            for s in range(len(c1)):
                d_r.ctrl[:] = c1[s]; mj.mj_step(mt, d_r)
                qr.append(d_r.qpos.copy()); vr.append(d_r.qvel.copy()); xr.append(d_r.xipos.copy())
            fx_t = sample_effect_set(mt, rng, q_ref=np.stack(qr), v_ref=np.stack(vr), x_ref=np.stack(xr), allow_smooth=False)
            y1, ok1 = _sim_py_track(mt, fx_t, t1, u1, bodies)
            if not ok1:
                continue
            sigma_obs = 0.0015
            clip1 = (t1, u1, y1 + rng.normal(0.0, sigma_obs, size=y1.shape))

            # Pick public non-leaking goal + build Clip 1 belief
            gsteps = int(ticks_t[-1])
            task = _pick_public_goal(base_m, seed=seed + 9000 + wi, goal_steps=gsteps)
            bel = build_belief_after_clips(sbi_model, mf, [clip1], sigma_obs, n_samples=24, max_surviving=8, seed=wi, device=device, rollout_pool=pool)
            surv = bel["surviving"][:8]
            fxs = [s["fx"] for s in surv]
            w = np.asarray([s["weight"] for s in surv], dtype=np.float64)
            w = w / max(float(w.sum()), 1e-12)
            if len(fxs) <= 1:
                continue

            best_plan, _ = _plan_single_model(mf, fxs[0], task, seed=3181, budget=24)
            if best_plan is None and not fxs[0].is_empty:
                best_plan, _ = _plan_single_model(mf, None, task, seed=3181, budget=24)
            goal_seed = _recipe_to_u_segments(mf, best_plan, steps=int(task["steps"]))

            M = len(fxs)
            g_ok = np.zeros(M, dtype=bool)
            g_loss = np.zeros(M, dtype=np.float64)
            for mi, fx in enumerate(fxs):
                om, lm = _assess_recipe_under_fx(mf, fx, task, best_plan)
                g_ok[mi] = om; g_loss[mi] = min(lm, 5.0)
            pair_w = 2.0 * (g_ok[:, None] != g_ok[None, :]).astype(np.float64) + np.minimum(np.abs(g_loss[:, None] - g_loss[None, :]) * 5.0, 2.0)
            np.fill_diagonal(pair_w, 0.0)

            lo, hi, mid, half = _ctrl_bounds(mf, scale=0.95)
            nu = int(mf.nu)
            cands_n = rng.uniform(-1.0, 1.0, size=(n_cands_per_world, N_SEGMENTS, nu)).astype(np.float32)
            if goal_seed is not None:
                ug_n = np.clip((goal_seed - mid[None, :]) / np.maximum(half, 1e-4)[None, :], -1.0, 1.0)
                cands_n[0] = ug_n
                for k in range(1, 8):
                    cands_n[k] = np.clip(ug_n + rng.normal(0.0, 0.30, size=(N_SEGMENTS, nu)), -1.0, 1.0)
            u_list = [_segments_to_u(np.clip(mid[None, :] + cands_n[ci] * half[None, :], lo, hi), len(ticks_t)) for ci in range(n_cands_per_world)]
            tracks, valid = _eval_candidates_under_hypotheses(mf, fxs, ticks_t, u_list, np.asarray(bodies, dtype=np.int32), nthread=12, rollout_pool=pool)
            eigs = np.array([_pairwise_eig_score(tracks[ci], valid[ci], w, sigma_obs, pair_weights=pair_w) for ci in range(n_cands_per_world)], dtype=np.float32)
            if not np.isfinite(eigs).all() or float(eigs.max() - eigs.min()) < 1e-4:
                continue

            ctx = _extract_actuator_context(sbi_model, mf, bel["feats"], u1, goal_seed, M, bel["p_nothing_nn"], device)
            dataset.append({
                "g_emb": ctx["g_emb"][0].cpu(),
                "act_part_embs": ctx["act_part_embs"][0].cpu(),
                "u_goal_n": ctx["u_goal_n"][0].cpu(),
                "clip1_amp_n": ctx["clip1_amp_n"][0].cpu(),
                "goal_meta": ctx["goal_meta"][0].cpu(),
                "has_goal": ctx["has_goal"][0].cpu(),
                "cands_n": torch.from_numpy(cands_n),
                "eigs": torch.from_numpy(eigs),
                "nu": nu,
            })
            if (wi + 1) % 60 == 0:
                print(f"  [DAD-DATA] {wi+1}/{n_train_worlds} worlds ({len(dataset)} valid) in {perf_counter()-t0:.1f}s", flush=True)

    print(f"[DAD] Dataset ready: {len(dataset)} worlds in {perf_counter()-t0:.1f}s. Training contrastive critic+policy...", flush=True)
    dad = DADGoalCriticPolicy(sbi_d_model=sbi_model.d_model, d_model=96, nhead=4, num_layers=2).to(device)
    n_params = sum(p.numel() for p in dad.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(dad.parameters(), lr=lr, weight_decay=1e-4)

    n_val = max(16, min(len(dataset) // 5, 40))
    if len(dataset) <= n_val:
        n_val = max(1, len(dataset) // 5)
    val_ds, tr_ds = dataset[:n_val], dataset[n_val:]

    def _collate(items: list[dict]) -> dict[str, torch.Tensor]:
        B = len(items)
        max_nu = max(it["nu"] for it in items)
        Ds = items[0]["g_emb"].shape[0]
        C = items[0]["cands_n"].shape[0]
        g_emb = torch.stack([it["g_emb"] for it in items]).to(device)
        act_pe = torch.zeros((B, max_nu, Ds), device=device)
        act_mask = torch.ones((B, max_nu), dtype=torch.bool, device=device)
        u_goal = torch.zeros((B, N_SEGMENTS, max_nu), device=device)
        c1_amp = torch.zeros((B, max_nu), device=device)
        cands = torch.zeros((B, C, N_SEGMENTS, max_nu), device=device)
        for bi, it in enumerate(items):
            nu = it["nu"]
            act_pe[bi, :nu] = it["act_part_embs"]
            act_mask[bi, :nu] = False
            u_goal[bi, :, :nu] = it["u_goal_n"]
            c1_amp[bi, :nu] = it["clip1_amp_n"]
            cands[bi, :, :, :nu] = it["cands_n"]
        return {
            "g_emb": g_emb,
            "act_pe": act_pe,
            "act_mask": act_mask,
            "u_goal": u_goal,
            "c1_amp": c1_amp,
            "goal_meta": torch.stack([it["goal_meta"] for it in items]).to(device),
            "has_goal": torch.stack([it["has_goal"] for it in items]).to(device),
            "cands": cands,
            "eigs": torch.stack([it["eigs"] for it in items]).to(device),
        }

    best_val_top1 = -1.0
    best_state = None
    for ep in range(epochs):
        dad.train()
        perm = rng.permutation(len(tr_ds))
        tr_loss = 0.0
        nb = 0
        for i in range(0, len(tr_ds), 24):
            mb = _collate([tr_ds[j] for j in perm[i : i + 24]])
            pred = dad.score_candidates(mb["g_emb"], mb["act_pe"], mb["act_mask"], mb["cands"], mb["u_goal"], mb["c1_amp"], mb["goal_meta"])
            # Contrastive InfoNCE / soft-target PCE loss over candidate actions + Huber EIG regression
            tgt_prob = F.softmax(mb["eigs"] * 6.0, dim=-1)
            loss_nce = -(tgt_prob * F.log_softmax(pred * 4.0, dim=-1)).sum(dim=-1).mean()
            loss_reg = F.smooth_l1_loss(pred, mb["eigs"])
            # Policy imitation of the top-EIG candidate action per world
            best_idx = mb["eigs"].argmax(dim=-1)  # (B,)
            best_u = mb["cands"][torch.arange(len(best_idx), device=device), best_idx]  # (B, 6, max_nu)
            prop_u = dad.propose_mean(mb["g_emb"], mb["act_pe"], mb["u_goal"], mb["c1_amp"], mb["has_goal"])
            valid_u = (~mb["act_mask"]).float().unsqueeze(1)
            loss_pol = (((prop_u - best_u) ** 2) * valid_u).sum() / valid_u.sum().clamp(min=1.0) / N_SEGMENTS
            loss = loss_nce + 0.5 * loss_reg + 0.5 * loss_pol
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dad.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item()); nb += 1

        # Validation: fraction of max-EIG captured by critic's top-4 picks!
        dad.eval()
        with torch.no_grad():
            vb = _collate(val_ds)
            vp = dad.score_candidates(vb["g_emb"], vb["act_pe"], vb["act_mask"], vb["cands"], vb["u_goal"], vb["c1_amp"], vb["goal_meta"])
            top4 = vp.topk(4, dim=-1).indices
            best_of_4 = vb["eigs"].gather(1, top4).max(dim=-1).values
            max_eig = vb["eigs"].max(dim=-1).values.clamp(min=1e-5)
            cap_ratio = float((best_of_4 / max_eig).mean().item())
            if cap_ratio > best_val_top1:
                best_val_top1 = cap_ratio
                best_state = {k: v.cpu().clone() for k, v in dad.state_dict().items()}
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  [DAD-EP {ep+1:2d}/{epochs}] loss={tr_loss/max(1,nb):.4f} | val_top4_eig_capture={cap_ratio*100:.1f}%", flush=True)

    DAD_CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best_state, "sbi_d_model": sbi_model.d_model, "n_params": n_params, "val_top4_capture": best_val_top1}, DAD_CKPT_PATH)
    log = {
        "checkpoint": str(DAD_CKPT_PATH),
        "n_params": n_params,
        "train_worlds": len(tr_ds),
        "val_worlds": len(val_ds),
        "val_top4_eig_capture_pct": round(best_val_top1 * 100.0, 2),
        "wall_s": round(perf_counter() - t0, 2),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "dad_train_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print("[DAD DONE]", json.dumps(log, indent=2))
    return log


def load_dad_checkpoint(ckpt_path: Path = DAD_CKPT_PATH, device: str = "cuda") -> tuple[DADGoalCriticPolicy, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    dad = DADGoalCriticPolicy(sbi_d_model=ckpt["sbi_d_model"], d_model=96, nhead=4, num_layers=2).to(device)
    dad.load_state_dict(ckpt["model_state"])
    dad.eval()
    return dad, ckpt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=240)
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()
    train_dad(n_train_worlds=args.worlds, epochs=args.epochs)
