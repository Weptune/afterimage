"""Task 3: Choosing the Revealing Action (Steps 1 & 2 + Three Simple Rules).

Implements:
  Simple rules to beat:
    1. `choose_action_random`     : random allowed 6-segment motor sequence
    2. `choose_action_hardest`    : maximum-amplitude allowed bang-bang motor sequence
    3. `choose_action_new_ground` : CEM search on public `m_fit` maximizing joint + body excursion
                                    outside the range already visited in Clip 1 (the dangerous rule!)

  Active revealing-action selectors (continuous CEM optimization — NOT menu ranking!):
    4. `choose_action_eig_cem`        (Step 1, no learning): optimizes a continuous motor sequence
       to maximize noise-normalized Expected Information Gain across surviving explanations.
    5. `choose_action_goal_aware_cem` (Step 2, goal-aware): evaluates surviving explanations on
       candidate goal plans and optimizes a continuous motor sequence to settle disagreements
       that actually change whether the goal plan succeeds or fails.

Also provides `build_belief_after_clips` (using our trained Gate B SBI + real-physics refinement +
dormant-hypothesis retention so unvisited-region mechanisms remain alive until tested!) and
`plan_under_belief` (weighted multi-hypothesis `scenario.Search` + ground-truth replay).
"""
from __future__ import annotations

from copy import copy
import ctypes as ct
import math
from time import perf_counter
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import mujoco as mj
import mujoco.rollout as mj_rollout
import numpy as np

from blind_panel import STAGES
from scenario import Monitor, Search
from worker import controller, state
from .effects import EffectSet, EffectTerm, sample_effect_set
from . import fast_sim as _fast_sim
from .fast_sim import apply_initial_state, build_control_array, pack_effect_set, pack_rollout_controls, rollout_tracks_c
from .refine import _eval_effect_sets_on_clips, infer_sbi_refined, refine_top_hypotheses
from .sbi_features import (
    N_TICKS,
    ReferenceFrame,
    extract_observation,
    get_machine_parts,
    sample_clip_commands,
)
if TYPE_CHECKING:
    from .sbi_model import HiddenMechanismSBI

N_SEGMENTS = 6


def _segments_to_u(u_seg: np.ndarray, n_ticks: int = N_TICKS) -> np.ndarray:
    """Expand (6, nu) segment commands to (n_ticks, nu) per-tick commands."""
    rep = max(1, n_ticks // u_seg.shape[0])
    out = np.repeat(u_seg, rep, axis=0)
    if len(out) < n_ticks:
        out = np.vstack([out, np.repeat(u_seg[-1:], n_ticks - len(out), axis=0)])
    return out[:n_ticks]


def _ctrl_bounds(m: mj.MjModel, scale: float = 0.92) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lo, hi = m.actuator_ctrlrange.T
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) * scale
    return mid - half, mid + half, mid, half


def make_test_ticks(m: mj.MjModel, duration_s: float = 0.9, n_ticks: int = N_TICKS) -> np.ndarray:
    total_steps = max(n_ticks, min(220, int(round(duration_s / float(m.opt.timestep)))))
    ticks = np.rint(np.linspace(max(1, total_steps // n_ticks), total_steps, n_ticks)).astype(np.int64)
    ticks = np.maximum.accumulate(np.maximum(ticks, 1))
    for k in range(1, len(ticks)):
        if ticks[k] <= ticks[k - 1]:
            ticks[k] = ticks[k - 1] + 1
    return ticks


# ---------------------------------------------------------------------------
# Three Simple Rules (Baselines to Beat)
# ---------------------------------------------------------------------------
def choose_action_random(
    m_fit: mj.MjModel,
    ticks: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Simple rule 1: random allowed motor sequence."""
    t0 = perf_counter()
    lo, hi, _, _ = _ctrl_bounds(m_fit, scale=0.88)
    u_seg = rng.uniform(lo, hi, size=(N_SEGMENTS, m_fit.nu))
    return {"u": _segments_to_u(u_seg, len(ticks)), "u_seg": u_seg, "elapsed_s": perf_counter() - t0, "method": "random"}


def choose_action_hardest(
    m_fit: mj.MjModel,
    ticks: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Simple rule 2: maximum-amplitude allowed bang-bang sequence."""
    t0 = perf_counter()
    lo, hi, mid, half = _ctrl_bounds(m_fit, scale=0.95)
    signs = rng.choice([-1.0, 1.0], size=(N_SEGMENTS, m_fit.nu))
    # Ensure strong sustained push in first half and reverse in second half to excite both directions
    signs[:3] = signs[0:1]
    signs[3:] = -signs[0:1]
    u_seg = mid + signs * half
    return {"u": _segments_to_u(u_seg, len(ticks)), "u_seg": u_seg, "elapsed_s": perf_counter() - t0, "method": "hardest"}


def choose_action_new_ground(
    m_fit: mj.MjModel,
    ticks: np.ndarray,
    ref_clip1: ReferenceFrame,
    rng: np.random.Generator,
    *,
    initial_state: dict[str, Any] | None = None,
    n_pop: int = 24,
    n_rounds: int = 3,
    nthread: int = 12,
    rollout_pool: mj_rollout.Rollout | None = None,
) -> dict[str, Any]:
    """Simple rule 3 (the dangerous one): CEM on public `m_fit` pushing joints & bodies furthest outside Clip 1's range."""
    t0 = perf_counter()
    lo, hi, mid, half = _ctrl_bounds(m_fit, scale=0.95)
    nu = int(m_fit.nu)
    nstep = int(ticks[-1])
    joints = ref_clip1.joints
    bodies = np.asarray(ref_clip1.bodies, dtype=np.int32)
    q_lo, q_hi = ref_clip1.q_lo, ref_clip1.q_lo + ref_clip1.q_span
    x_lo, x_hi = ref_clip1.x_lo, ref_clip1.x_lo + ref_clip1.x_span
    qa_list = [int(m_fit.jnt_qposadr[j]) for j in joints]

    mean = np.broadcast_to(mid, (N_SEGMENTS, nu)).copy()
    std = np.broadcast_to(half * 0.75, (N_SEGMENTS, nu)).copy()

    state_spec = mj.mjtState.mjSTATE_FULLPHYSICS
    nstate = mj.mj_stateSize(m_fit, state_spec)
    d_tmp = mj.MjData(m_fit)
    apply_initial_state(m_fit, d_tmp, initial_state)
    st0 = np.empty(nstate, dtype=np.float64)
    mj.mj_getState(m_fit, d_tmp, st0, state_spec)
    sample_idx = np.asarray(ticks, dtype=np.int64) - 1
    view = mj.MjData(m_fit)
    apply_initial_state(m_fit, view, initial_state)

    best_score = -1e18
    best_seg = mean.copy()

    own_pool = rollout_pool is None
    if own_pool:
        rollout_pool = mj_rollout.Rollout(nthread=nthread)
    datas = [mj.MjData(m_fit) for _ in range(nthread)]

    try:
        for rd in range(n_rounds):
            if rd == 0:
                cands = rng.uniform(lo, hi, size=(n_pop, N_SEGMENTS, nu))
                # Include pure max-push candidates in both polarities
                cands[0] = hi
                cands[1] = lo
            else:
                cands = np.clip(rng.normal(mean, std, size=(n_pop, N_SEGMENTS, nu)), lo, hi)
                cands[0] = best_seg

            ctrl_b = np.empty((n_pop, nstep, nu), dtype=np.float64)
            for bi in range(n_pop):
                ctrl_b[bi] = build_control_array(ticks, _segments_to_u(cands[bi], len(ticks)))

            init_b = np.broadcast_to(st0[None, :], (n_pop, nstate)).copy()
            packed_ctrl, ctrl_spec = pack_rollout_controls(m_fit, ctrl_b, initial_state)
            states = np.empty((n_pop, nstep, nstate), dtype=np.float64)
            rollout_pool.rollout(
                [m_fit] * n_pop, datas, init_b, packed_ctrl,
                control_spec=ctrl_spec, nstep=nstep, state=states, skip_checks=True, chunk_size=1,
            )

            scores = np.full(n_pop, -1e9, dtype=np.float64)
            nq = m_fit.nq
            for bi in range(n_pop):
                st_b = states[bi, sample_idx]
                if not np.isfinite(st_b).all() or float(np.max(np.abs(st_b))) > 1e3:
                    continue
                q_tr = st_b[:, 1 : 1 + nq]
                # Normalized joint excursion outside Clip 1 [q_lo, q_hi]
                j_exc = 0.0
                for li, qa in enumerate(qa_list):
                    above = max(0.0, float(q_tr[:, qa].max()) - float(q_hi[li]))
                    below = max(0.0, float(q_lo[li]) - float(q_tr[:, qa].min()))
                    j_exc += (above + below) / float(ref_clip1.q_span[li])
                # Normalized body COM excursion outside Clip 1 [x_lo, x_hi]
                xs = np.empty((len(sample_idx), len(bodies), 3), dtype=np.float64)
                for ti in range(len(sample_idx)):
                    view.qpos[:] = q_tr[ti]
                    mj.mj_kinematics(m_fit, view)
                    xs[ti] = view.xipos[bodies]
                b_above = np.maximum(0.0, xs.max(axis=0) - x_hi)
                b_below = np.maximum(0.0, x_lo - xs.min(axis=0))
                b_exc = float(np.sum((b_above + b_below) / ref_clip1.x_span))
                scores[bi] = j_exc + 0.5 * b_exc

            order = np.argsort(-scores)
            if scores[order[0]] > best_score:
                best_score = float(scores[order[0]])
                best_seg = cands[order[0]].copy()
            elites = cands[order[: max(4, n_pop // 5)]]
            mean = elites.mean(axis=0)
            std = np.maximum(elites.std(axis=0), half * 0.12)
    finally:
        if own_pool:
            rollout_pool.close()

    return {
        "u": _segments_to_u(best_seg, len(ticks)),
        "u_seg": best_seg,
        "score": round(best_score, 4),
        "elapsed_s": perf_counter() - t0,
        "method": "new_ground",
    }


# ---------------------------------------------------------------------------
# Belief Builder (After 1 or 2 Clips — Preserving Dormant Unvisited Mechanisms!)
# ---------------------------------------------------------------------------
def build_belief_after_clips(
    model: HiddenMechanismSBI | None,
    m_fit: mj.MjModel,
    clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    sigma_obs: float,
    *,
    initial_state: dict[str, Any] | None = None,
    n_samples: int = 48,
    max_surviving: int = 12,
    seed: int = 0,
    device: str = "cuda",
    nthread: int = 12,
    rollout_pool: mj_rollout.Rollout | None = None,
) -> dict[str, Any]:
    """Infer surviving weighted explanations after 1 or 2 recordings.

    Crucially, after a quiet Clip 1, BOTH `EffectSet()` ("nothing hidden") AND plausible dormant
    mechanisms whose thresholds lie outside Clip 1 survive with calibrated posterior weights!
    After a revealing Clip 2, ruled-out explanations drop automatically via real-physics likelihood.
    """
    t0 = perf_counter()
    feats, ref = extract_observation(m_fit, clips, sigma_obs=sigma_obs, initial_state=initial_state)
    rng = np.random.default_rng(int(seed))

    cands: list[EffectSet] = []
    p_nothing_prior = 1.0 / 3.0
    if model is not None:
        samp = model.sample_posterior(
            feats, m_fit, ref, n_samples=n_samples, temperature=0.85, force_non_empty=True, apply_cal=False, seed=seed, device=device
        )
        cands.extend(samp["effect_sets"])
        p_nothing_prior = float(samp["p_nothing"])

    # Also add structured dormant-boundary probes covering unvisited joint & body thresholds on public m_fit
    # (mirrors the Bayes prior over unvisited regions even when neural proposals concentrate elsewhere!)
    joints = ref.joints
    bodies = ref.bodies
    dorm_probes: list[EffectSet] = []
    # 1. Primary joints: + / - position pull just outside Clip 1, plus high-speed resistance
    for li, j in enumerate(joints[:4]):
        jb = int(m_fit.jnt_bodyid[j])
        eff_m = float(m_fit.body_mass[jb]) if int(m_fit.jnt_type[j]) == int(mj.mjtJoint.mjJNT_SLIDE) else max(float(np.mean(m_fit.body_inertia[jb])), 0.05)
        f_cand = min(ref.base_F * 0.9, max(2.5, 22.0 * eff_m))
        w_cand = max(0.05, 0.35 * float(ref.q_span[li]))
        th_hi = float(ref.q_lo[li] + ref.q_span[li] * 1.15)
        th_lo = float(ref.q_lo[li] - ref.q_span[li] * 0.15)
        dorm_probes.append(EffectSet(terms=(EffectTerm("joint", "pos", "pull", idx=j, side=1.0, threshold=th_hi, strength=f_cand, width=w_cand).resolved(m_fit),)))
        dorm_probes.append(EffectSet(terms=(EffectTerm("joint", "pos", "pull", idx=j, side=-1.0, threshold=th_lo, strength=f_cand, width=w_cand).resolved(m_fit),)))
        th_v = float(ref.v_max[li] * 1.12)
        dorm_probes.append(EffectSet(terms=(EffectTerm("joint", "speed", "resist", idx=j, side=1.0, threshold=th_v, strength=min(f_cand, 15.0 * eff_m), width=max(0.1, 0.35 * float(ref.v_max[li]))).resolved(m_fit),)))
    # 2. Primary moving bodies: + / - X-axis spatial tether / region just outside Clip 1
    for bi_loc, b in enumerate(bodies[:2]):
        bm = max(float(m_fit.body_mass[b]), 0.1)
        f_b = min(ref.base_F * 0.9, max(3.0, 20.0 * bm))
        x_lo_b = float(ref.x_lo[bi_loc, 0])
        x_sp_b = float(ref.x_span[bi_loc, 0])
        w_b = max(0.05, 0.35 * x_sp_b)
        dorm_probes.append(EffectSet(terms=(EffectTerm("body", "pos", "pull", idx=b, axis=0, side=1.0, threshold=x_lo_b + x_sp_b * 1.15, strength=f_b, width=w_b).resolved(m_fit),)))
        dorm_probes.append(EffectSet(terms=(EffectTerm("body", "pos", "pull", idx=b, axis=0, side=-1.0, threshold=x_lo_b - x_sp_b * 0.15, strength=f_b, width=w_b).resolved(m_fit),)))
    cands.extend(dorm_probes)

    refined = refine_top_hypotheses(
        m_fit,
        cands,
        clips,
        ref,
        sigma_obs,
        initial_state=initial_state,
        p_nothing_prior=p_nothing_prior,
        top_k=16,
        n_polish=6 if len(clips) >= 2 else 4,
        polish_rounds=4 if len(clips) >= 2 else 3,
        nthread=nthread,
        rollout_pool=rollout_pool,
    )

    body_ids = np.asarray(bodies, dtype=np.int32)
    sig_eff = max(float(sigma_obs), 0.002)
    nothing_rms = float(refined["nothing_rms"])
    raw_surv = refined["surviving"]

    if nothing_rms < 2.5 * sig_eff:
        # Observations so far are consistent with clean physics ("nothing hidden").
        # Before the active test (Clip 1 only), dormant hypotheses that did NOT trigger during Clip 1
        # cannot be ruled out by BIC — they carry the calibrated prior mass `1 - p0`!
        if len(clips) == 1:
            d_rms, d_preds = _eval_effect_sets_on_clips(
                m_fit, dorm_probes, clips, body_ids, initial_state=initial_state, nthread=nthread, rollout_pool=rollout_pool
            )
            tol = max(nothing_rms * 1.15 + 1e-4, 2.5 * sig_eff)
            consistent: list[tuple[float, EffectSet, Any]] = []
            seen_keys: set[tuple] = set()
            for i, fx_d in enumerate(dorm_probes):
                if np.isfinite(d_rms[i]) and float(d_rms[i]) <= tol:
                    t0_d = fx_d.terms[0]
                    key = (t0_d.where, t0_d.when, t0_d.what, t0_d.idx, int(round(t0_d.side)))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        consistent.append((float(d_rms[i]), fx_d, d_preds[i]))
            # Also retain any consistent non-empty neural proposals for diversity
            for s in raw_surv:
                if s["fx"].is_empty or float(s["rms"]) > tol:
                    continue
                t0_d = s["fx"].terms[0]
                key = (t0_d.where, t0_d.when, t0_d.what, t0_d.idx, int(round(t0_d.side)))
                if key not in seen_keys:
                    seen_keys.add(key)
                    consistent.append((float(s["rms"]), s["fx"], s["preds"]))

            p0 = float(np.clip(p_nothing_prior, 0.30, 0.65))
            surv = [{
                "weight": p0,
                "rms": nothing_rms,
                "log_post": 0.0,
                "fx": EffectSet(),
                "preds": refined["nothing_preds"],
            }]
            keep_d = consistent[: max(0, max_surviving - 1)]
            if keep_d:
                w_each = (1.0 - p0) / len(keep_d)
                for r_val, fx_d, pr_d in keep_d:
                    surv.append({"weight": w_each, "rms": r_val, "log_post": 0.0, "fx": fx_d, "preds": pr_d})
            else:
                surv[0]["weight"] = 1.0
        else:
            # After 2 clean clips, `nothing` stays strongly preferred for planning (avoids clean-world overfitting)
            surv = raw_surv[:max_surviving]
    else:
        # Mechanism WAS clearly active! Re-weight surviving candidates with a physically realistic
        # effective sample size so genuinely close competing hypotheses retain non-zero belief mass,
        # while clearly mismatched hypotheses (including `nothing`) are ruled out.
        cands_active = refined.get("all_kept", raw_surv)[:max_surviving]
        if cands_active:
            best_r = min(float(s["rms"]) for s in cands_active)
            sig_lik = max(sig_eff, 0.005, 0.65 * best_r)
            n_eff = 6.0 * len(clips)
            lps = np.array([
                -0.5 * n_eff * ((float(s["rms"]) / sig_lik) ** 2) - 0.8 * len(s["fx"].terms)
                for s in cands_active
            ], dtype=np.float64)
            order = np.argsort(-lps)
            w_raw = np.exp(np.clip(lps - float(lps[order[0]]), -40.0, 0.0))
            w_norm = w_raw / max(float(w_raw.sum()), 1e-12)
            surv = []
            for idx in order:
                i = int(idx)
                if w_norm[i] < 1e-3 and float(cands_active[i]["rms"]) > max(best_r * 2.0, sig_eff * 3.0):
                    continue
                s_copy = dict(cands_active[i])
                s_copy["weight"] = float(w_norm[i])
                surv.append(s_copy)
            # Renormalize after dropping ruled-out hypotheses
            sw = sum(s["weight"] for s in surv)
            for s in surv:
                s["weight"] /= max(sw, 1e-12)
        else:
            surv = raw_surv[:max_surviving]

    refined["surviving"] = surv
    refined["ref"] = ref
    refined["feats"] = feats
    refined["p_nothing_nn"] = p_nothing_prior
    refined["elapsed_s"] = perf_counter() - t0
    return refined


# ---------------------------------------------------------------------------
# EIG & Goal-Impact Scoring Primitives
# ---------------------------------------------------------------------------
def _pairwise_eig_score(
    tracks: np.ndarray,      # (M, T, Nb, 3)
    valid: np.ndarray,       # (M,) bool
    weights: np.ndarray,     # (M,) float summing to 1
    sigma_obs: float,
    pair_weights: np.ndarray | None = None,  # optional (M, M) goal-disagreement matrix
) -> float:
    """Noise-normalized Gaussian-mixture Expected Information Gain (InfoNCE/Bhattacharyya lower bound)."""
    M = len(weights)
    if M <= 1:
        return 0.0
    # Penalize actions that make plausible hypotheses blow up
    if float(weights[~valid].sum()) > 0.25:
        return -1e6
    ok_idx = np.where(valid)[0]
    if len(ok_idx) <= 1:
        return 0.0
    w = weights[ok_idx]
    w = w / max(float(w.sum()), 1e-12)
    tr = tracks[ok_idx].reshape(len(ok_idx), -1)  # (K, D)
    diff = tr[:, None, :] - tr[None, :, :]        # (K, K, D)
    # Mean squared distance per coordinate normalized by sensor noise^2
    sig_eff = max(float(sigma_obs), 0.0025)
    msd = np.mean(diff ** 2, axis=-1)             # (K, K)
    # Effective SNR^2 across all T*Nb*3 observations (damped by sqrt(D) so saturation is smooth)
    d_scale = math.sqrt(float(tr.shape[1]))
    snr2 = (msd / (sig_eff ** 2)) * (0.25 * d_scale)

    if pair_weights is None:
        # Standard EIG: -sum_i w_i log( sum_j w_j exp(-snr2_ij / 4) )
        kern = np.exp(-np.clip(0.25 * snr2, 0.0, 40.0))
        eig = -float(np.sum(w * np.log(np.maximum(kern @ w, 1e-12))))
        tie = 0.03 * float(np.sum((w[:, None] * w[None, :]) * np.sqrt(np.maximum(msd, 0.0)))) / sig_eff
        return eig + min(tie, 0.5)

    # Goal-aware EIG: weight each pair (i, j) by how much they disagree on the goal plan!
    pw = pair_weights[np.ix_(ok_idx, ok_idx)]     # (K, K), symmetric >= 0
    # Probability that action u distinguishes pair (i, j): 1 - exp(-snr2_ij / 4)
    sep_prob = 1.0 - np.exp(-np.clip(0.25 * snr2, 0.0, 40.0))
    # Expected goal-critical separation + smooth RMS tie-breaker on goal-disagreeing pairs
    gw = (w[:, None] * w[None, :]) * pw
    gw_sum = float(gw.sum())
    if gw_sum <= 1e-12:
        # Fallback to standard EIG if all surviving hypotheses agree on the goal
        return _pairwise_eig_score(tracks, valid, weights, sigma_obs, pair_weights=None)
    score = float(np.sum(gw * sep_prob)) / gw_sum
    tie = 0.05 * float(np.sum(gw * np.sqrt(np.maximum(msd, 0.0)))) / (gw_sum * sig_eff)
    return score + min(tie, 0.35)


def _eval_candidates_under_hypotheses(
    m_fit: mj.MjModel,
    fxs: list[EffectSet],
    ticks: np.ndarray,
    u_cands: list[np.ndarray],  # list of C arrays each (n_ticks, nu) or (nstep, nu)
    body_ids: np.ndarray,
    *,
    initial_state: dict[str, Any] | None = None,
    nthread: int = 12,
    rollout_pool: mj_rollout.Rollout | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate C candidate actions x M hypotheses in ONE flattened batch of size C*M!

    Returns `(tracks, valid)` of shapes `(C, M, T, Nb, 3)` and `(C, M)`.
    """
    C = len(u_cands)
    M = len(fxs)
    nstep = int(ticks[-1])
    nu = int(m_fit.nu)
    B = C * M

    models_m = [copy(m_fit) for _ in range(M)]
    models_flat = []
    fxs_flat = []
    ctrl_flat = np.empty((B, nstep, nu), dtype=np.float64)

    for ci, u in enumerate(u_cands):
        c_dense = build_control_array(ticks, u)
        for mi in range(M):
            idx = ci * M + mi
            models_flat.append(models_m[mi])
            fxs_flat.append(fxs[mi])
            ctrl_flat[idx] = c_dense

    tracks_flat, valid_flat = rollout_tracks_c(
        models_flat, fxs_flat, ticks, ctrl_flat, body_ids,
        initial_state=initial_state, nthread=nthread, rollout_pool=rollout_pool,
    )
    T = len(ticks)
    Nb = len(body_ids)
    return tracks_flat.reshape(C, M, T, Nb, 3), valid_flat.reshape(C, M)


# ---------------------------------------------------------------------------
# Task 3 Step 1: Non-Learned EIG-CEM
# ---------------------------------------------------------------------------
def choose_action_eig_cem(
    m_fit: mj.MjModel,
    surviving: list[dict[str, Any]],
    ticks: np.ndarray,
    ref: ReferenceFrame,
    sigma_obs: float,
    rng: np.random.Generator,
    *,
    initial_state: dict[str, Any] | None = None,
    n_pop: int = 16,
    n_rounds: int = 3,
    nthread: int = 12,
    rollout_pool: mj_rollout.Rollout | None = None,
) -> dict[str, Any]:
    """Task 3 Step 1 (no learning): Continuous CEM maximizing noise-normalized EIG across surviving hypotheses."""
    t0 = perf_counter()
    lo, hi, mid, half = _ctrl_bounds(m_fit, scale=0.95)
    nu = int(m_fit.nu)
    body_ids = np.asarray(ref.bodies, dtype=np.int32)

    # Cap to top-8 highest-weight hypotheses so 16*8 = 128 rollouts per CEM round runs in ~0.08 s!
    top_s = surviving[:8]
    fxs = [s["fx"] for s in top_s]
    w = np.asarray([s["weight"] for s in top_s], dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)

    mean = np.broadcast_to(mid, (N_SEGMENTS, nu)).copy()
    std = np.broadcast_to(half * 0.80, (N_SEGMENTS, nu)).copy()
    best_score = -1e18
    best_seg = mean.copy()

    own_pool = rollout_pool is None
    if own_pool:
        rollout_pool = mj_rollout.Rollout(nthread=nthread)
    try:
        for rd in range(n_rounds):
            if rd == 0:
                cands = rng.uniform(lo, hi, size=(n_pop, N_SEGMENTS, nu))
                # Seed strong sustained positive & negative pushes so threshold-crossings are immediately discovered
                cands[0] = hi
                cands[1] = lo
                cands[2, :3] = hi; cands[2, 3:] = lo
                cands[3, :3] = lo; cands[3, 3:] = hi
            else:
                cands = np.clip(rng.normal(mean, std, size=(n_pop, N_SEGMENTS, nu)), lo, hi)
                cands[0] = best_seg

            u_list = [_segments_to_u(cands[ci], len(ticks)) for ci in range(n_pop)]
            tracks, valid = _eval_candidates_under_hypotheses(
                m_fit, fxs, ticks, u_list, body_ids,
                initial_state=initial_state, nthread=nthread, rollout_pool=rollout_pool,
            )
            scores = np.array([
                _pairwise_eig_score(tracks[ci], valid[ci], w, sigma_obs) for ci in range(n_pop)
            ], dtype=np.float64)

            order = np.argsort(-scores)
            if scores[order[0]] > best_score:
                best_score = float(scores[order[0]])
                best_seg = cands[order[0]].copy()
            elites = cands[order[: max(4, n_pop // 4)]]
            mean = elites.mean(axis=0)
            std = np.maximum(elites.std(axis=0), half * 0.14)
    finally:
        if own_pool:
            rollout_pool.close()

    return {
        "u": _segments_to_u(best_seg, len(ticks)),
        "u_seg": best_seg,
        "score": round(best_score, 4),
        "elapsed_s": perf_counter() - t0,
        "method": "eig_cem",
    }


# ---------------------------------------------------------------------------
# Task 3 Step 2: Goal-Aware EIG-CEM
# ---------------------------------------------------------------------------
def _run_with_effect_c(m: mj.MjModel, fx: EffectSet | None, fn):
    if fx is None or fx.is_empty:
        return fn()
    lib = None
    try:
        lib = _fast_sim.load_passive_dll()
    except (FileNotFoundError, OSError, RuntimeError):
        lib = None

    if lib is not None:
        lib.clear_effects()
        cfx = pack_effect_set(fx, m)
        lib.set_default_effect(ct.byref(cfx))
        if lib.install_passive_cb():
            try:
                return fn()
            finally:
                lib.uninstall_passive_cb()
                lib.clear_effects()
        lib.clear_effects()

    # Pure-Python fallback ONLY when MSVC DLL is unavailable or could not attach
    fx.reset_state()
    mj.set_mjcb_passive(fx)
    try:
        return fn()
    finally:
        mj.set_mjcb_passive(None)


def _plan_single_model(
    m: mj.MjModel,
    fx: EffectSet | None,
    task: dict,
    seed: int,
    budget: int = 40,
    *,
    snapshot: np.ndarray | None = None,
    mode: str = "direct",
    kp: float = 42.0,
    kd: float = 9.0,
):
    def _go():
        snap = snapshot if snapshot is not None else state(m, mj.MjData(m))
        session = SimpleNamespace(m=m, samples={0: snap})
        q = dict(
            start=0, steps=task["steps"], mode=mode, kp=kp, kd=kd,
            budget=budget, stages=STAGES, rules=task["rules"], seed=seed, strategy="native",
        )
        job = Search(session, q, controller)
        r = job.batch()
        while not r["done"]:
            r = job.batch()
        return job.winner, r.get("best")
    return _run_with_effect_c(m, fx, _go)


def _assess_recipe_under_fx(
    m: mj.MjModel,
    fx: EffectSet | None,
    task: dict,
    recipe: Any,
    *,
    snapshot: np.ndarray | None = None,
) -> tuple[bool, float]:
    if recipe is None:
        return False, 10.0
    r_mode = recipe.get("mode", "direct") if isinstance(recipe, dict) else "direct"
    r_kp = float(recipe.get("kp", 42.0)) if isinstance(recipe, dict) else 42.0
    r_kd = float(recipe.get("kd", 9.0)) if isinstance(recipe, dict) else 9.0

    def _go():
        snap = snapshot if snapshot is not None else state(m, mj.MjData(m))
        session = SimpleNamespace(m=m, samples={0: snap})
        q = dict(start=0, steps=task["steps"], mode=r_mode, kp=r_kp, kd=r_kd, budget=1, stages=STAGES, rules=task["rules"])
        res = Search(session, q, controller).assess(recipe)
        if not res:
            return False, 10.0
        return bool(res.get("ok")), float(res.get("loss", 10.0))
    return _run_with_effect_c(m, fx, _go)


def _recipe_to_u_segments(m: mj.MjModel, recipe: Any, steps: int = 100) -> np.ndarray | None:
    """Convert a `scenario.py` direct-mode recipe (`values` + `schedule`) into a (6, nu) segment seed for CEM."""
    if not isinstance(recipe, dict):
        return None
    nu = int(m.nu)
    lo, hi, mid, half = _ctrl_bounds(m, scale=0.95)
    vals0 = recipe.get("values")
    if vals0 is not None and len(vals0) == nu:
        sched = recipe.get("schedule") or []
        dense = np.empty((max(steps, N_SEGMENTS), nu), dtype=np.float64)
        dense[:] = np.asarray(vals0, dtype=np.float64)
        for row in sched:
            tk = int(row.get("tick", 0))
            rv = row.get("values")
            if rv is not None and len(rv) == nu and 0 <= tk < len(dense):
                dense[tk:] = np.asarray(rv, dtype=np.float64)
        # Average each of the N_SEGMENTS slices
        edges = np.linspace(0, len(dense), N_SEGMENTS + 1).round().astype(int)
        segs = np.empty((N_SEGMENTS, nu), dtype=np.float64)
        for si in range(N_SEGMENTS):
            a, b = edges[si], max(edges[si] + 1, edges[si + 1])
            segs[si] = dense[a:b].mean(axis=0)
        return np.clip(segs, lo, hi)
    return None


def choose_action_goal_aware_cem(
    m_fit: mj.MjModel,
    surviving: list[dict[str, Any]],
    task: dict,
    ticks: np.ndarray,
    ref: ReferenceFrame,
    sigma_obs: float,
    rng: np.random.Generator,
    *,
    initial_state: dict[str, Any] | None = None,
    n_pop: int = 16,
    n_rounds: int = 3,
    nthread: int = 12,
    rollout_pool: mj_rollout.Rollout | None = None,
) -> dict[str, Any]:
    """Task 3 Step 2 (goal-aware): Settles disagreements that change whether the goal plan works."""
    t0 = perf_counter()
    lo, hi, mid, half = _ctrl_bounds(m_fit, scale=0.95)
    nu = int(m_fit.nu)
    body_ids = np.asarray(ref.bodies, dtype=np.int32)

    top_s = surviving[:8]
    fxs = [s["fx"] for s in top_s]
    w = np.asarray([s["weight"] for s in top_s], dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    M = len(fxs)

    # 1. Compute candidate goal plan on MAP/nominal model (fast budget=32 -> ~0.04 s)
    best_plan, _ = _plan_single_model(m_fit, fxs[0], task, seed=3181, budget=32)
    if best_plan is None and not fxs[0].is_empty:
        best_plan, _ = _plan_single_model(m_fit, None, task, seed=3181, budget=32)

    # 2. Evaluate ALL M surviving explanations on the candidate goal plan!
    goal_ok = np.zeros(M, dtype=bool)
    goal_loss = np.zeros(M, dtype=np.float64)
    for mi, fx in enumerate(fxs):
        ok_m, loss_m = _assess_recipe_under_fx(m_fit, fx, task, best_plan)
        goal_ok[mi] = ok_m
        goal_loss[mi] = min(loss_m, 5.0)

    # Pairwise goal-disagreement matrix: HIGH when (i, j) flip goal success OR differ strongly in goal loss!
    ok_flip = (goal_ok[:, None] != goal_ok[None, :]).astype(np.float64)
    loss_diff = np.abs(goal_loss[:, None] - goal_loss[None, :])
    pair_weights = 2.0 * ok_flip + np.minimum(loss_diff * 5.0, 2.0)
    np.fill_diagonal(pair_weights, 0.0)

    # Extract goal-plan action seed so CEM immediately tests moving through the goal-relevant state region!
    goal_seed = _recipe_to_u_segments(m_fit, best_plan, steps=int(task["steps"]))

    mean = goal_seed.copy() if goal_seed is not None else np.broadcast_to(mid, (N_SEGMENTS, nu)).copy()
    std = np.broadcast_to(half * 0.65, (N_SEGMENTS, nu)).copy()
    best_score = -1e18
    best_seg = mean.copy()

    own_pool = rollout_pool is None
    if own_pool:
        rollout_pool = mj_rollout.Rollout(nthread=nthread)
    try:
        for rd in range(n_rounds):
            if rd == 0:
                cands = rng.uniform(lo, hi, size=(n_pop, N_SEGMENTS, nu))
                if goal_seed is not None:
                    # Seed exact goal action + scaled/perturbed goal probes (probes the exact goal path!)
                    cands[0] = goal_seed
                    cands[1] = np.clip(mid + 1.25 * (goal_seed - mid), lo, hi)
                    cands[2] = np.clip(mid + 0.75 * (goal_seed - mid), lo, hi)
                    for k_p in range(3, min(8, n_pop)):
                        cands[k_p] = np.clip(goal_seed + rng.normal(0.0, half * 0.25, size=goal_seed.shape), lo, hi)
            else:
                cands = np.clip(rng.normal(mean, std, size=(n_pop, N_SEGMENTS, nu)), lo, hi)
                cands[0] = best_seg

            u_list = [_segments_to_u(cands[ci], len(ticks)) for ci in range(n_pop)]
            tracks, valid = _eval_candidates_under_hypotheses(
                m_fit, fxs, ticks, u_list, body_ids,
                initial_state=initial_state, nthread=nthread, rollout_pool=rollout_pool,
            )
            scores = np.array([
                _pairwise_eig_score(tracks[ci], valid[ci], w, sigma_obs, pair_weights=pair_weights)
                for ci in range(n_pop)
            ], dtype=np.float64)

            order = np.argsort(-scores)
            if scores[order[0]] > best_score:
                best_score = float(scores[order[0]])
                best_seg = cands[order[0]].copy()
            elites = cands[order[: max(4, n_pop // 4)]]
            mean = elites.mean(axis=0)
            std = np.maximum(elites.std(axis=0), half * 0.14)
    finally:
        if own_pool:
            rollout_pool.close()

    return {
        "u": _segments_to_u(best_seg, len(ticks)),
        "u_seg": best_seg,
        "score": round(best_score, 4),
        "goal_disagreement": round(float(pair_weights.max()), 4),
        "n_goal_ok": int(goal_ok.sum()),
        "n_hyp": M,
        "elapsed_s": perf_counter() - t0,
        "method": "goal_aware_cem",
    }


def plan_and_verify_from_belief(
    m_fit: mj.MjModel,
    surviving: list[dict[str, Any]],
    m_truth: mj.MjModel,
    fx_truth: EffectSet,
    task: dict,
    seed: int = 3181,
    budget: int = 49,
) -> dict[str, Any]:
    """Plan using the MAP surviving explanation (or weighted belief check), then replay ONCE on ground truth."""
    map_fx = surviving[0]["fx"] if surviving else EffectSet()
    winner, best_info = _plan_single_model(m_fit, map_fx, task, seed=seed, budget=budget)
    # Also try planning on the second surviving hypothesis if top-2 are close in weight, pick higher weighted success!
    if len(surviving) >= 2 and surviving[1]["weight"] >= 0.20:
        cand2, _ = _plan_single_model(m_fit, surviving[1]["fx"], task, seed=seed, budget=max(24, budget // 2))
        cands = [r for r in (winner, cand2) if r is not None]
        if len(cands) == 2:
            best_w_ok = -1.0
            best_w_loss = 1e9
            for rec in cands:
                w_ok = 0.0
                w_loss = 0.0
                for s in surviving[:4]:
                    ok_s, loss_s = _assess_recipe_under_fx(m_fit, s["fx"], task, rec)
                    w_ok += s["weight"] * (1.0 if ok_s else 0.0)
                    w_loss += s["weight"] * min(loss_s, 5.0)
                if (w_ok > best_w_ok + 1e-6) or (abs(w_ok - best_w_ok) <= 1e-6 and w_loss < best_w_loss):
                    best_w_ok, best_w_loss, winner = w_ok, w_loss, rec

    actual_ok, actual_loss = _assess_recipe_under_fx(m_truth, fx_truth, task, winner)
    return {
        "solved": bool(actual_ok),
        "actual_loss": round(float(actual_loss), 5),
        "winner": winner,
        "map_n_terms": len(map_fx.terms),
    }
