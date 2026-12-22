"""Task 2 Physics Refinement, Hypothesis Dropping, and Equal-Wall-Time Prior+Rejection Baseline.

Both `infer_sbi_refined` and `infer_prior_rejection_refined` use the EXACT SAME batched C
simulator (`passive_cb.dll + mujoco.rollout`) and the EXACT SAME `refine_top_hypotheses`
physics polisher so the Gate B equal-wall-time comparison is strictly apples-to-apples.
"""
from __future__ import annotations

from copy import copy
from dataclasses import replace
import math
from time import perf_counter
from typing import TYPE_CHECKING, Any

import mujoco as mj
import mujoco.rollout as mj_rollout
import numpy as np

from .effects import EffectSet, EffectTerm, sample_effect_set
from .fast_sim import apply_initial_state, build_control_array, rollout_tracks_c
from .sbi_features import (
    ReferenceFrame,
    extract_observation,
    get_machine_parts,
)
if TYPE_CHECKING:
    from .sbi_model import HiddenMechanismSBI


def _eval_effect_sets_on_clips(
    m_fit: mj.MjModel,
    fx_list: list[EffectSet],
    clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    body_ids: np.ndarray,
    *,
    initial_state: dict[str, Any] | None = None,
    nthread: int = 12,
    rollout_pool: mj_rollout.Rollout | None = None,
) -> tuple[np.ndarray, list[list[np.ndarray]]]:
    """Evaluate `B = len(fx_list)` EffectSets across all clips in parallel using compiled C `passive_cb.dll`
    (with clean pure-Python fallback if the optional DLL is unavailable).

    Returns:
      - `rms_arr`: (B,) float64 RMS error across all clips (inf if invalid/unstable)
      - `preds_per_fx`: list of length B, each a list of (T, Nb, 3) predicted arrays per clip
    """
    B = len(fx_list)
    if B == 0:
        return np.empty(0, dtype=np.float64), []

    models = [copy(m_fit) for _ in range(B)]
    sq_err = np.zeros(B, dtype=np.float64)
    n_elems = 0
    valid_all = np.ones(B, dtype=bool)
    preds_per_fx: list[list[np.ndarray]] = [[] for _ in range(B)]

    for ticks, u, y_obs in clips:
        ctrl_1 = build_control_array(ticks, u)
        ctrl_b = np.broadcast_to(ctrl_1[None, :, :], (B, ctrl_1.shape[0], ctrl_1.shape[1])).copy()
        tracks, valid = rollout_tracks_c(
            models, fx_list, ticks, ctrl_b, body_ids,
            initial_state=initial_state, nthread=nthread, rollout_pool=rollout_pool,
        )
        valid_all &= valid
        diff = tracks - y_obs[None, :, :, :]
        sq_err += np.sum(diff ** 2, axis=(1, 2, 3))
        n_elems += int(y_obs.size)
        for bi in range(B):
            preds_per_fx[bi].append(tracks[bi])

    rms_arr = np.sqrt(sq_err / max(1, n_elems))
    rms_arr[~valid_all] = np.inf
    return rms_arr, preds_per_fx


def _perturb_fx(fx: EffectSet, term_idx: int, field: str, delta: float, ref: ReferenceFrame) -> EffectSet:
    """Create a new EffectSet perturbing one continuous parameter of `fx.terms[term_idx]`."""
    terms = list(fx.terms)
    t = terms[term_idx]
    if field == "threshold":
        if t.where == "joint":
            li = ref.joint_to_local.get(t.idx, 0)
            scale = ref.v_max[li] if t.when == "speed" else (ref.clip_duration if t.when == "time" else ref.q_span[li])
        elif t.where in ("body", "region"):
            li = ref.body_to_local.get(t.idx, 0)
            scale = 1.0 if t.when == "speed" else (ref.clip_duration if t.when == "time" else ref.x_span[li, t.axis])
        else:
            l1 = ref.body_to_local.get(t.idx, 0)
            l2 = ref.body_to_local.get(t.idx2, 0)
            scale = 1.0 if t.when == "speed" else (ref.clip_duration if t.when == "time" else ref.d_span[l1, l2])
        new_val = float(t.threshold + delta * scale)
        if t.when in ("speed", "time"):
            new_val = max(0.01, new_val)
        terms[term_idx] = replace(t, threshold=new_val)
    elif field == "strength":
        new_val = float(np.clip(t.strength * math.exp(delta), 0.05, 800.0))
        terms[term_idx] = replace(t, strength=new_val)
    elif field == "width":
        new_val = float(np.clip(t.width * math.exp(delta), 0.015, 5.0))
        terms[term_idx] = replace(t, width=new_val)
    elif field == "extra":
        new_val = float(((t.extra + delta * math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
        terms[term_idx] = replace(t, extra=new_val)
    elif field == "side":
        terms[term_idx] = replace(t, side=-float(t.side))
    return EffectSet(terms=tuple(terms))


def refine_top_hypotheses(
    m_fit: mj.MjModel,
    candidates: list[EffectSet],
    clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ref: ReferenceFrame,
    sigma_obs: float,
    *,
    initial_state: dict[str, Any] | None = None,
    p_nothing_prior: float = 1.0 / 3.0,
    top_k: int = 16,
    n_polish: int = 6,
    polish_rounds: int = 4,
    nthread: int = 12,
    rollout_pool: mj_rollout.Rollout | None = None,
) -> dict[str, Any]:
    """Evaluate candidates with real physics, polish top hypotheses in parallel, and drop mismatches."""
    body_ids = np.asarray(ref.bodies, dtype=np.int32)
    t_ev0 = perf_counter()
    # Always include "nothing hidden" as candidate 0
    pool_cands = [EffectSet()] + [c for c in candidates if not c.is_empty]
    rms0, preds0 = _eval_effect_sets_on_clips(
        m_fit, pool_cands, clips, body_ids, initial_state=initial_state, nthread=nthread, rollout_pool=rollout_pool
    )
    eval_s = perf_counter() - t_ev0
    t_pol0 = perf_counter()

    # Keep candidate 0 (nothing hidden) + best `top_k - 1` non-empty candidates
    non_empty_idx = list(range(1, len(pool_cands)))
    non_empty_idx.sort(key=lambda i: rms0[i])
    keep_idx = [0] + non_empty_idx[: max(0, top_k - 1)]

    kept_fx = [pool_cands[i] for i in keep_idx]
    kept_rms = [float(rms0[i]) for i in keep_idx]
    kept_preds = [preds0[i] for i in keep_idx]

    # Polish the top `n_polish` non-empty candidates simultaneously using batched C rollouts!
    polish_ids = [i for i in range(1, len(kept_fx))][:n_polish]
    step_sizes = (0.35, 0.16, 0.07, 0.03)[:polish_rounds]

    for r_idx, step in enumerate(step_sizes):
        if not polish_ids:
            break
        batch_fx: list[EffectSet] = []
        batch_meta: list[int] = []  # index in kept_fx
        for ki in polish_ids:
            fx = kept_fx[ki]
            for ti, term in enumerate(fx.terms):
                if r_idx == 0:
                    batch_fx.append(_perturb_fx(fx, ti, "side", 0.0, ref))
                    batch_meta.append(ki)
                fields = ["strength"]
                if term.when in ("pos", "speed", "time"):
                    fields.append("threshold")
                if term.what in ("pull", "resist", "field"):
                    fields.append("width")
                if term.what == "field":
                    fields.append("extra")
                for fld in fields:
                    for sgn in (+1.0, -1.0):
                        batch_fx.append(_perturb_fx(fx, ti, fld, sgn * step, ref))
                        batch_meta.append(ki)
        if not batch_fx:
            break
        b_rms, b_preds = _eval_effect_sets_on_clips(
            m_fit, batch_fx, clips, body_ids, initial_state=initial_state, nthread=nthread, rollout_pool=rollout_pool
        )
        # Apply best improving perturbation per polished hypothesis
        for ki in polish_ids:
            best_j = -1
            best_r = kept_rms[ki]
            for j, owner in enumerate(batch_meta):
                if owner == ki and b_rms[j] < best_r - 1e-8:
                    best_r = float(b_rms[j])
                    best_j = j
            if best_j >= 0:
                kept_fx[ki] = batch_fx[best_j]
                kept_rms[ki] = best_r
                kept_preds[ki] = b_preds[best_j]

    # Compute physics-weighted posterior over surviving explanations (with calibrated prior + BIC parsimony)
    n_obs = sum(int(c[2].size) for c in clips)
    sig_eff = max(float(sigma_obs), 0.002)
    p0 = float(np.clip(p_nothing_prior, 0.02, 0.98))
    log_p0 = math.log(p0)
    log_p_mech = math.log(1.0 - p0)
    log_post = np.empty(len(kept_fx), dtype=np.float64)
    for i, (fx, r) in enumerate(zip(kept_fx, kept_rms)):
        if not np.isfinite(r):
            log_post[i] = -1e12
        else:
            ll = -0.5 * n_obs * ((r / sig_eff) ** 2)
            # Shared BIC complexity penalty + Bayesian prior on nothing vs mechanism
            pen = 14.0 * len(fx.terms)
            prior_lp = log_p0 if fx.is_empty else log_p_mech
            log_post[i] = ll + prior_lp - pen

    # Normalize posterior weights & drop hypotheses that fail consistency
    order = np.argsort(-log_post)
    max_lp = float(log_post[order[0]])
    w_raw = np.exp(np.clip(log_post - max_lp, -60.0, 0.0))
    weights = w_raw / max(float(w_raw.sum()), 1e-12)

    best_rms = float(kept_rms[order[0]])
    surviving = []
    for idx in order:
        i = int(idx)
        # Drop hypotheses far worse than best match and carrying < 1e-3 weight
        if weights[i] < 1e-3 and kept_rms[i] > max(best_rms * 1.5, sig_eff * 3.0):
            continue
        surviving.append({
            "weight": float(weights[i]),
            "rms": float(kept_rms[i]),
            "log_post": float(log_post[i]),
            "fx": kept_fx[i],
            "preds": kept_preds[i],
        })
    # Re-normalize surviving weights
    w_sum = sum(s["weight"] for s in surviving)
    for s in surviving:
        s["weight"] /= max(w_sum, 1e-12)

    return {
        "best_fx": surviving[0]["fx"],
        "best_rms": surviving[0]["rms"],
        "best_preds": surviving[0]["preds"],
        "nothing_rms": float(kept_rms[0]),
        "nothing_preds": kept_preds[0],
        "surviving": surviving,
        "all_kept": [
            {"rms": float(kept_rms[int(idx)]), "fx": kept_fx[int(idx)], "preds": kept_preds[int(idx)]}
            for idx in order
        ],
        "n_evaluated": len(pool_cands),
        "eval_s": eval_s,
        "polish_s": perf_counter() - t_pol0,
    }


def infer_sbi_refined(
    model: HiddenMechanismSBI,
    m_fit: mj.MjModel,
    clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    sigma_obs: float,
    *,
    initial_state: dict[str, Any] | None = None,
    n_samples: int = 32,
    top_k: int = 16,
    n_polish: int = 6,
    polish_rounds: int = 4,
    seed: int = 0,
    device: str | Any = "cuda",
    nthread: int = 12,
    rollout_pool: mj_rollout.Rollout | None = None,
) -> dict[str, Any]:
    """Full Task 2 SBI inference + real-physics refinement (timed end-to-end)."""
    import torch
    t0 = perf_counter()
    feats, ref = extract_observation(m_fit, clips, sigma_obs=sigma_obs, initial_state=initial_state)
    t_feat = perf_counter() - t0

    t1 = perf_counter()
    # Since `refine_top_hypotheses` always evaluates EffectSet() explicitly as candidate 0,
    # draw `n_samples` sharp conditional non-empty proposals (apply_cal=False for tight proposals;
    # calibrated MDN dispersion is still used in slot0_conditionals / SBC / 90% regions!).
    samp = model.sample_posterior(
        feats,
        m_fit,
        ref,
        n_samples=n_samples,
        temperature=0.80,
        force_non_empty=True,
        apply_cal=False,
        seed=seed,
        device=device,
    )
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize()
    t_nn = perf_counter() - t1

    t2 = perf_counter()
    refined = refine_top_hypotheses(
        m_fit,
        samp["effect_sets"],
        clips,
        ref,
        sigma_obs,
        initial_state=initial_state,
        p_nothing_prior=float(samp["p_nothing"]),
        top_k=top_k,
        n_polish=n_polish,
        polish_rounds=polish_rounds,
        nthread=nthread,
        rollout_pool=rollout_pool,
    )
    t_ref = perf_counter() - t2
    total_s = perf_counter() - t0
    refined.update({
        "p_nothing_nn": float(samp["p_nothing"]),
        "elapsed_s": total_s,
        "feat_s": t_feat,
        "nn_s": t_nn,
        "refine_s": t_ref,
        "ref": ref,
        "feats": feats,
    })
    return refined


def infer_prior_rejection_refined(
    m_fit: mj.MjModel,
    clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ref: ReferenceFrame,
    sigma_obs: float,
    wall_budget_s: float,
    *,
    initial_state: dict[str, Any] | None = None,
    refine_time_est_s: float = 0.0,
    top_k: int = 16,
    n_polish: int = 6,
    polish_rounds: int = 4,
    seed: int = 0,
    nthread: int = 12,
    rollout_pool: mj_rollout.Rollout | None = None,
) -> dict[str, Any]:
    """Equal-wall-time non-learned baseline: random prior guesses + physics rejection + SAME refinement."""
    t0 = perf_counter()
    rng = np.random.default_rng(int(seed))
    body_ids = np.asarray(ref.bodies, dtype=np.int32)

    # Build reference rollout on m_fit for prior sampling (uses only public m_fit!)
    t_first, u_first, _ = clips[0]
    c_dense = build_control_array(t_first, u_first)
    d = mj.MjData(m_fit)
    apply_initial_state(m_fit, d, initial_state)
    nstep = len(c_dense)
    q_ref = np.empty((nstep, m_fit.nq), dtype=np.float64)
    v_ref = np.empty((nstep, m_fit.nv), dtype=np.float64)
    x_ref = np.empty((nstep, m_fit.nbody, 3), dtype=np.float64)
    for s in range(nstep):
        d.ctrl[:] = c_dense[s]
        mj.mj_step(m_fit, d)
        q_ref[s] = d.qpos
        v_ref[s] = d.qvel
        x_ref[s] = d.xipos

    # Allocate `wall_budget_s - polish_time_est_s` to random prior draws using adaptive 16-draw batches
    # so Prior+Rejection lands tightly at ~1.00x-1.08x of SBI's total wall time without massive overshoot!
    prop_budget = max(0.03, float(wall_budget_s) - float(refine_time_est_s))
    search_deadline = t0 + prop_budget
    best_pool: list[tuple[float, EffectSet]] = []
    total_prior_draws = 0
    batch_sz = 24

    while True:
        tb = perf_counter()
        batch_fx = [
            sample_effect_set(m_fit, rng, q_ref=q_ref, v_ref=v_ref, x_ref=x_ref, allow_smooth=False)
            for _ in range(batch_sz)
        ]
        rms_b, _ = _eval_effect_sets_on_clips(
            m_fit, batch_fx, clips, body_ids, initial_state=initial_state, nthread=nthread, rollout_pool=rollout_pool
        )
        dt_b = perf_counter() - tb
        total_prior_draws += len(batch_fx)
        for fx, r in zip(batch_fx, rms_b):
            if np.isfinite(r):
                best_pool.append((float(r), fx))
        best_pool.sort(key=lambda pair: pair[0])
        best_pool = best_pool[:top_k]
        # Stop if another batch would push us past the budget (always at least 24 draws)
        if perf_counter() + 0.5 * dt_b >= search_deadline and total_prior_draws >= batch_sz:
            break

    top_cands = [fx for _, fx in best_pool]
    refined = refine_top_hypotheses(
        m_fit,
        top_cands,
        clips,
        ref,
        sigma_obs,
        initial_state=initial_state,
        top_k=top_k,
        n_polish=n_polish,
        polish_rounds=polish_rounds,
        nthread=nthread,
        rollout_pool=rollout_pool,
    )
    refined.update({
        "elapsed_s": perf_counter() - t0,
        "prior_draws": total_prior_draws,
        "wall_budget_s": float(wall_budget_s),
    })
    return refined
