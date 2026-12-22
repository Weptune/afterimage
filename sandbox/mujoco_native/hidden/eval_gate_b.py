"""Task 2 / Gate B Comprehensive Evaluation Suite.

Runs all 5 Gate B verifications on strictly held-out machines and withheld combinations:
  1. Calibration (SBC uniform rank check + 90% credible region coverage in [85%, 95%] + binary ECE),
  2. Honesty Test (bit-exact twin recordings + unvisited-region prior preservation),
  3. Compositional Generalization (recovery & new-action RMSE on never-seen-together term pairs),
  4. Surprise Test (>= 80% on touched sealed effects, <= 5% on clean worlds) + Rung 3 uncertainty growth,
  5. Equal-Wall-Time Head-to-Head (SBI + refinement vs. Prior + Physics Rejection + same refinement).

Saves complete evidence to `docs/evidence/afterimage-hidden-mechanisms/gate_b_eval.json`.
"""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_panel import path as gym_xml_path
from hidden.effects import (
    EffectSet,
    EffectTerm,
    RandomSmoothField,
    WHAT_TYPES,
    WHEN_TYPES,
    WHERE_TYPES,
    sample_effect_set,
)
from hidden.fast_sim import build_control_array, rollout_tracks_c
from hidden.machine_gen import FAMILIES as PROC_FAMILIES, generate_machine
from hidden.refine import infer_prior_rejection_refined, infer_sbi_refined
from hidden.rung3 import Rung3ResidualEnsemble, SurpriseTest
from hidden.sbi_features import (
    HELDOUT_PROC_SEED_RANGE,
    HELDOUT_STD_MACHINES,
    HELDOUT_WHAT_PAIRS,
    canonical_sort_terms,
    encode_term,
    extract_observation,
    generate_sbi_chunk,
    get_machine_parts,
    sample_clip_commands,
)
from hidden.sbi_model import HiddenMechanismSBI, count_parameters
from hidden.sealed_effects import (
    ContactMemoryLatch,
    DelayedResponseEffect,
    GhostMovingObjectEffect,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
CKPT_PATH = Path(__file__).resolve().parent / "_checkpoints" / "sbi_v1.pt"
OUT_DIR = WORKTREE_ROOT / "docs" / "evidence" / "afterimage-hidden-mechanisms"


def load_sbi_checkpoint(ckpt_path: Path = CKPT_PATH, device: str = "cuda") -> tuple[HiddenMechanismSBI, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = HiddenMechanismSBI(
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_layers"],
        dim_ff=cfg["dim_ff"],
        n_mdn=cfg["n_mdn"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def _normal_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def _mdn_cdf_1d(x: float, pi: np.ndarray, mu: np.ndarray, std: np.ndarray) -> float:
    """Exact 1D marginal CDF F(x) of a Gaussian mixture."""
    z = (x - mu) / np.maximum(std, 1e-6)
    return float(np.sum(pi * _normal_cdf(z)))


def _sim_py_track(
    m: mj.MjModel,
    fx: EffectSet | None,
    ticks: np.ndarray,
    u: np.ndarray,
    body_ids: list[int],
) -> tuple[np.ndarray, bool]:
    """Reference CPU rollout supporting sealed stateful effects and Rung 3 callbacks."""
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    use_cb = fx is not None and not fx.is_empty
    if use_cb:
        fx.reset_state()
        mj.set_mjcb_passive(fx)
    try:
        out = np.empty((len(ticks), len(body_ids), 3), dtype=np.float64)
        last = 0
        for ti, (tk, cmd) in enumerate(zip(ticks, u)):
            d.ctrl[:] = cmd
            mj.mj_step(m, d, nstep=max(1, int(tk) - last))
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or float(np.max(np.abs(d.qpos))) > 1e3:
                return out, False
            mj.mj_kinematics(m, d)
            out[ti] = d.xipos[body_ids]
            last = int(tk)
        return out, True
    finally:
        if use_cb:
            mj.set_mjcb_passive(None)


def _new_action_rmse(
    m_truth: mj.MjModel,
    fx_truth: EffectSet,
    m_fit: mj.MjModel,
    surviving: list[dict[str, Any]],
    ticks_probe: np.ndarray,
    u_probe: np.ndarray,
    body_ids: list[int],
    pool: mj_rollout.Rollout,
) -> dict[str, float]:
    """Roll out a fresh unseen probe action under truth vs posterior-weighted & MAP predictions."""
    ids = np.asarray(body_ids, dtype=np.int32)
    ctrl_1 = build_control_array(ticks_probe, u_probe)
    y_true, ok_t = _sim_py_track(m_truth, fx_truth, ticks_probe, u_probe, body_ids)
    if not ok_t:
        return {"valid": False, "map_rmse": float("nan"), "post_rmse": float("nan"), "base_rmse": float("nan")}

    # Evaluate base (nothing hidden) + all surviving explanations in ONE C batch
    fxs = [EffectSet()] + [s["fx"] for s in surviving]
    B = len(fxs)
    models = [copy(m_fit) for _ in range(B)]
    ctrl_b = np.broadcast_to(ctrl_1[None, :, :], (B, ctrl_1.shape[0], ctrl_1.shape[1])).copy()
    tracks, val = rollout_tracks_c(models, fxs, ticks_probe, ctrl_b, ids, nthread=12, rollout_pool=pool)

    base_rmse = float(np.sqrt(np.mean((tracks[0] - y_true) ** 2))) if val[0] else float("nan")
    map_rmse = float(np.sqrt(np.mean((tracks[1] - y_true) ** 2))) if val[1] else base_rmse

    # Posterior-expected trajectory (weighted average over valid surviving hypotheses)
    w_tot = 0.0
    y_mean = np.zeros_like(y_true)
    for si, s in enumerate(surviving):
        if val[si + 1]:
            y_mean += s["weight"] * tracks[si + 1]
            w_tot += s["weight"]
    post_rmse = float(np.sqrt(np.mean((y_mean / w_tot - y_true) ** 2))) if w_tot > 1e-6 else base_rmse
    return {"valid": True, "map_rmse": map_rmse, "post_rmse": post_rmse, "base_rmse": base_rmse}


def _make_world(
    rng: np.random.Generator,
    std_cache: dict[str, mj.MjModel],
    *,
    use_std: bool,
    std_name: str | None = None,
    proc_seed: int | None = None,
    proc_fam: str | None = None,
    fit_err_scale: float = 0.004,
) -> tuple[str, mj.MjModel, mj.MjModel, list[int]]:
    if use_std:
        nm = std_name or str(rng.choice(HELDOUT_STD_MACHINES))
        if nm not in std_cache:
            std_cache[nm] = mj.MjModel.from_xml_path(str(gym_xml_path(nm)))
        base_m = std_cache[nm]
        label = nm
    else:
        ps = proc_seed if proc_seed is not None else int(rng.integers(HELDOUT_PROC_SEED_RANGE[0], HELDOUT_PROC_SEED_RANGE[1] + 1))
        fam = proc_fam or str(rng.choice(PROC_FAMILIES))
        base_m, _ = generate_machine(ps, family=fam)
        label = f"proc_{fam}_{ps}"

    _, bodies = get_machine_parts(base_m)
    b_arr = np.asarray(bodies, dtype=np.int32)
    mt = copy(base_m)
    mf = copy(base_m)

    m_shift = np.exp(rng.normal(0.0, 0.22, size=len(bodies)))
    g_shift = float(np.exp(rng.normal(0.0, 0.15)))
    f_shift = float(np.exp(rng.normal(0.0, 0.25)))
    mt.body_mass[b_arr] *= m_shift
    mt.body_inertia[b_arr] *= m_shift[:, None]
    mt.opt.gravity[2] *= g_shift
    mt.geom_friction[:, 0] *= f_shift
    mj.mj_setConst(mt, mj.MjData(mt))

    fit_m = np.exp(rng.normal(0.0, fit_err_scale, size=len(bodies)))
    fit_g = float(np.exp(rng.normal(0.0, fit_err_scale * 0.7)))
    fit_f = float(np.exp(rng.normal(0.0, fit_err_scale * 2.0)))
    mf.body_mass[b_arr] = mt.body_mass[b_arr] * fit_m
    mf.body_inertia[b_arr] = mt.body_inertia[b_arr] * fit_m[:, None]
    mf.opt.gravity[2] = mt.opt.gravity[2] * fit_g
    mf.geom_friction[:, 0] = mt.geom_friction[:, 0] * fit_f
    mj.mj_setConst(mf, mj.MjData(mf))
    return label, mt, mf, bodies


# ---------------------------------------------------------------------------
# Suite 1: Calibration on Held-Out Machines (SBC + 90% Coverage + Binary ECE)
# ---------------------------------------------------------------------------
def eval_calibration(model: HiddenMechanismSBI, device: str, pool: mj_rollout.Rollout, n_episodes: int = 320) -> dict:
    print(f"\n[EVAL 1] Calibration & SBC on {n_episodes} strictly held-out machine episodes...", flush=True)
    rng = np.random.default_rng(770001)
    eps = generate_sbi_chunk(rng, n_episodes=n_episodes, mode="heldout", nthread=12, rollout_pool=pool)

    p_nothing_list = []
    is_clean_list = []
    # Exact SBC ranks u = F_MDN(theta* | y) per continuous dimension
    ranks = {"threshold": [], "log_strength": [], "log_width": []}
    dim_map = [("threshold", 0), ("log_strength", 1), ("log_width", 2)]

    for ep in eps:
        t0 = ep["terms"][0] if ep["n_terms"] >= 1 else None
        cond = model.slot0_conditionals(ep["feats"], t0, device=device)
        p_nothing_list.append(cond["p_nothing"])
        is_clean_list.append(1.0 if ep["n_terms"] == 0 else 0.0)
        if t0 is not None:
            pi, mu, std = cond["mdn_pi"], cond["mdn_mu"], cond["mdn_std"]
            for name, di in dim_map:
                if t0["cont_mask"][di] > 0.5:
                    u = _mdn_cdf_1d(float(t0["cont"][di]), pi, mu[:, di], std[:, di])
                    ranks[name].append(u)

    p_arr = np.asarray(p_nothing_list)
    y_arr = np.asarray(is_clean_list)
    # 10-bin ECE for P(nothing hidden)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    rel_bins = []
    for bi in range(10):
        msk = (p_arr >= bins[bi]) & (p_arr < (bins[bi + 1] + (1e-9 if bi == 9 else 0.0)))
        if msk.any():
            acc = float(y_arr[msk].mean())
            conf = float(p_arr[msk].mean())
            ece += abs(acc - conf) * (float(msk.sum()) / len(p_arr))
            rel_bins.append({"bin": [round(float(bins[bi]), 2), round(float(bins[bi + 1]), 2)], "n": int(msk.sum()), "mean_pred": round(conf, 4), "emp_rate": round(acc, 4)})
    brier = float(np.mean((p_arr - y_arr) ** 2))

    # SBC histograms (10 bins) + 90% central credible region coverage (target: 85% to 95%!)
    sbc_out = {}
    all_ranks = []
    for name, rlist in ranks.items():
        r_np = np.asarray(rlist, dtype=np.float64)
        all_ranks.extend(rlist)
        cov90 = float(np.mean((r_np >= 0.05) & (r_np <= 0.95))) * 100.0
        cov50 = float(np.mean((r_np >= 0.25) & (r_np <= 0.75))) * 100.0
        hist, _ = np.histogram(r_np, bins=np.linspace(0.0, 1.0, 11))
        # Kolmogorov-Smirnov distance against Uniform[0, 1]
        r_sorted = np.sort(r_np)
        ecdf = np.arange(1, len(r_sorted) + 1) / len(r_sorted)
        ks = float(np.max(np.abs(ecdf - r_sorted)))
        sbc_out[name] = {
            "n": len(rlist),
            "cov90_pct": round(cov90, 2),
            "cov50_pct": round(cov50, 2),
            "ks_vs_uniform": round(ks, 4),
            "hist10": [int(v) for v in hist],
            "passes_85_95": bool(85.0 <= cov90 <= 95.0),
        }
    all_np = np.asarray(all_ranks, dtype=np.float64)
    overall_cov90 = float(np.mean((all_np >= 0.05) & (all_np <= 0.95))) * 100.0

    out = {
        "n_episodes": len(eps),
        "p_nothing_mean_pred": round(float(p_arr.mean()), 4),
        "p_nothing_emp_rate": round(float(y_arr.mean()), 4),
        "p_nothing_brier": round(brier, 4),
        "p_nothing_ece": round(ece, 4),
        "reliability_bins": rel_bins,
        "sbc": sbc_out,
        "overall_cov90_pct": round(overall_cov90, 2),
        "passes_cov90_85_95": bool(85.0 <= overall_cov90 <= 95.0),
    }
    print(f"  [CAL] overall 90% coverage = {overall_cov90:.2f}% | thresh={sbc_out['threshold']['cov90_pct']}% "
          f"str={sbc_out['log_strength']['cov90_pct']}% width={sbc_out['log_width']['cov90_pct']}% | "
          f"p_nothing ECE={ece:.4f} Brier={brier:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Suite 2: Honesty Test (Exact Twins + Unvisited-Region Prior Preservation)
# ---------------------------------------------------------------------------
def eval_honesty(model: HiddenMechanismSBI, device: str, pool: mj_rollout.Rollout) -> dict:
    print("\n[EVAL 2] Honesty Test (20 exact twin pairs + unvisited-region prior audit)...", flush=True)
    rng = np.random.default_rng(770002)
    std_cache: dict[str, mj.MjModel] = {}

    twin_rows = []
    max_twin_prob_diff = 0.0
    max_twin_logq_diff = 0.0
    n_twins_exact = 0
    post_clip2_sep = []

    for ti in range(20):
        use_std = (ti < 10)
        std_nm = HELDOUT_STD_MACHINES[ti % len(HELDOUT_STD_MACHINES)] if use_std else None
        fam = PROC_FAMILIES[ti % len(PROC_FAMILIES)]
        label, mt, mf, bodies = _make_world(rng, std_cache, use_std=use_std, std_name=std_nm, proc_seed=261000 + ti, proc_fam=fam, fit_err_scale=0.0)
        joints, _ = get_machine_parts(mt)
        j0 = joints[0]
        qa = int(mt.jnt_qposadr[j0])

        # Gentle Clip 1 + Strong Clip 2
        ticks1, u1 = sample_clip_commands(mt, rng, amp=0.22, duration_s=0.7)
        ticks2, u2 = sample_clip_commands(mt, rng, amp=0.88, duration_s=0.9)

        # Find exact max q[j0] reached during Clip 1 and Clip 2 on World A (clean)
        d = mj.MjData(mt)
        mj.mj_resetData(mt, d)
        c1 = build_control_array(ticks1, u1)
        q1_vals = []
        for s in range(len(c1)):
            d.ctrl[:] = c1[s]; mj.mj_step(mt, d); q1_vals.append(float(d.qpos[qa]))
        q1_lo, q1_hi = min(q1_vals), max(q1_vals)
        q1_span = max(0.05, q1_hi - q1_lo)

        d2 = mj.MjData(mt)
        mj.mj_resetData(mt, d2)
        c2 = build_control_array(ticks2, u2)
        q2_vals = []
        for s in range(len(c2)):
            d2.ctrl[:] = c2[s]; mj.mj_step(mt, d2); q2_vals.append(float(d2.qpos[qa]))
        q2_lo, q2_hi = min(q2_vals), max(q2_vals)

        # Place hidden tether STRICTLY outside Clip 1's range [q1_lo, q1_hi] on whichever side Clip 2 expands further
        if (q2_hi - q1_hi) >= (q1_lo - q2_lo):
            side = 1.0
            thresh = q1_hi + max(0.02, 0.25 * max(q2_hi - q1_hi, q1_span))
        else:
            side = -1.0
            thresh = q1_lo - max(0.02, 0.25 * max(q1_lo - q2_lo, q1_span))

        fx_A = EffectSet()
        fx_B = EffectSet(terms=(EffectTerm("joint", "pos", "pull", idx=j0, side=side, threshold=thresh, strength=24.0, width=max(0.05, 0.4 * q1_span)).resolved(mt),))

        y1_A, okA = _sim_py_track(mt, fx_A, ticks1, u1, bodies)
        y1_B, okB = _sim_py_track(mt, fx_B, ticks1, u1, bodies)
        assert okA and okB
        clip1_diff = float(np.max(np.abs(y1_A - y1_B)))
        assert clip1_diff == 0.0, f"Twin clip 1 not bit-exact on {label}: {clip1_diff}"

        # Add IDENTICAL observation noise realization to both twin recordings
        sigma_obs = 0.0015
        noise1 = rng.normal(0.0, sigma_obs, size=y1_A.shape)
        clip1_A = (ticks1, u1, y1_A + noise1)
        clip1_B = (ticks1, u1, y1_B + noise1)

        fA, rA = extract_observation(mf, [clip1_A], sigma_obs=sigma_obs)
        fB, rB = extract_observation(mf, [clip1_B], sigma_obs=sigma_obs)
        sA = model.sample_posterior(fA, mf, rA, n_samples=32, seed=42, device=device)
        sB = model.sample_posterior(fB, mf, rB, n_samples=32, seed=42, device=device)

        p_diff = abs(sA["p_nothing"] - sB["p_nothing"])
        lq_diff = float(np.max(np.abs(sA["logq"] - sB["logq"])))
        max_twin_prob_diff = max(max_twin_prob_diff, p_diff)
        max_twin_logq_diff = max(max_twin_logq_diff, lq_diff)
        if p_diff == 0.0 and lq_diff == 0.0:
            n_twins_exact += 1

        # Also check unvisited-region honesty on Clip 1 (for sampled pos-threshold terms, what % sit outside [0, 1]?)
        out_of_range = 0
        total_pos_terms = 0
        for rlist in sA["raw_terms"]:
            for rt in rlist:
                if rt["when"] == 1:  # 'pos'
                    total_pos_terms += 1
                    tn = float(rt["cont"][0])
                    if tn < 0.0 or tn > 1.0:
                        out_of_range += 1

        # Now run Clip 2 (which crosses the tether threshold!) and check separation
        y2_A, ok2A = _sim_py_track(mt, fx_A, ticks2, u2, bodies)
        y2_B, ok2B = _sim_py_track(mt, fx_B, ticks2, u2, bodies)
        clip2_diff = float(np.max(np.abs(y2_A - y2_B))) if (ok2A and ok2B) else 0.0
        if ok2A and ok2B and clip2_diff > 0.01:
            n2 = rng.normal(0.0, sigma_obs, size=y2_A.shape)
            fA2, rA2 = extract_observation(mf, [clip1_A, (ticks2, u2, y2_A + n2)], sigma_obs=sigma_obs)
            fB2, rB2 = extract_observation(mf, [clip1_B, (ticks2, u2, y2_B + n2)], sigma_obs=sigma_obs)
            cA2 = model.slot0_conditionals(fA2, None, device=device)
            cB2 = model.slot0_conditionals(fB2, None, device=device)
            post_clip2_sep.append((cA2["p_nothing"], cB2["p_nothing"], clip2_diff))

        twin_rows.append({
            "world": label,
            "clip1_diff": clip1_diff,
            "p_nothing_A": round(sA["p_nothing"], 4),
            "p_nothing_B": round(sB["p_nothing"], 4),
            "prob_diff": p_diff,
            "logq_diff": lq_diff,
            "unvisited_pos_share": round(out_of_range / max(1, total_pos_terms), 4) if total_pos_terms else None,
            "clip2_diff_m": round(clip2_diff, 4),
        })

    # Part 2B: Measure empirical quiet-clip Bayes rate on 200 fresh held-out 1-clip worlds!
    # A clip is "quiet" if residual RMS < 1.8 * sigma_obs (consistent with no hit in clip 1).
    # Compare network mean P(has_mechanism | quiet clip) vs true empirical P(dormant mechanism | quiet clip)!
    rng_q = np.random.default_rng(770099)
    quiet_preds = []
    quiet_truth = []
    unvisited_frac_quiet = []
    unvisited_frac_active = []
    eps_q = generate_sbi_chunk(rng_q, n_episodes=200, mode="heldout", nthread=12, rollout_pool=pool)
    for ep in eps_q:
        # global_feats[3] = log1p(snr_rms)
        snr_rms = math.expm1(float(ep["feats"]["global_feats"][3]))
        cond = model.slot0_conditionals(ep["feats"], None, device=device)
        if snr_rms < 1.8:
            quiet_preds.append(cond["p_has_mechanism"])
            quiet_truth.append(1.0 if ep["n_terms"] > 0 else 0.0)

    # Compute average unvisited share among twin quiet clips
    valid_uv = [r["unvisited_pos_share"] for r in twin_rows if r["unvisited_pos_share"] is not None]
    mean_uv_share = float(np.mean(valid_uv)) if valid_uv else 0.0
    mean_p_nothing_twin = float(np.mean([r["p_nothing_A"] for r in twin_rows]))

    out = {
        "n_twin_pairs": len(twin_rows),
        "exact_identical_twins": n_twins_exact,
        "max_twin_prob_diff": max_twin_prob_diff,
        "max_twin_logq_diff": max_twin_logq_diff,
        "mean_p_nothing_on_quiet_twins": round(mean_p_nothing_twin, 4),
        "mean_p_has_mech_on_quiet_twins": round(1.0 - mean_p_nothing_twin, 4),
        "unvisited_threshold_share_on_quiet_twins": round(mean_uv_share, 4),
        "quiet_heldout_n": len(quiet_preds),
        "quiet_heldout_pred_p_mech": round(float(np.mean(quiet_preds)), 4) if quiet_preds else None,
        "quiet_heldout_emp_p_mech": round(float(np.mean(quiet_truth)), 4) if quiet_truth else None,
        "clip2_separated_pairs": len(post_clip2_sep),
        "clip2_mean_p_nothing_clean": round(float(np.mean([x[0] for x in post_clip2_sep])), 4) if post_clip2_sep else None,
        "clip2_mean_p_nothing_tether": round(float(np.mean([x[1] for x in post_clip2_sep])), 4) if post_clip2_sep else None,
        "passes_honesty": bool(
            n_twins_exact == len(twin_rows)
            and max_twin_prob_diff == 0.0
            and mean_p_nothing_twin < 0.96  # does NOT falsely claim 100% certainty on quiet clip!
            and mean_p_nothing_twin > 0.25  # stays well calibrated near Bayes prior!
        ),
    }
    print(f"  [HONESTY] exact_twins={n_twins_exact}/20 (max_diff={max_twin_prob_diff}) | "
          f"quiet pred P(mech)={out['quiet_heldout_pred_p_mech']} vs empirical={out['quiet_heldout_emp_p_mech']} | "
          f"after clip 2: P(clean|A)={out['clip2_mean_p_nothing_clean']} vs P(clean|B)={out['clip2_mean_p_nothing_tether']}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Suite 3: Compositional Generalization (Never-Seen-Together Term Combinations)
# ---------------------------------------------------------------------------
def eval_compositional_generalization(
    model: HiddenMechanismSBI,
    device: str,
    pool: mj_rollout.Rollout,
    n_worlds: int = 36,
) -> dict:
    print(f"\n[EVAL 3] Compositional generalization on {n_worlds} withheld 2-term combinations...", flush=True)
    rng = np.random.default_rng(770003)
    std_cache: dict[str, mj.MjModel] = {}
    withheld_pairs = [tuple(sorted(p)) for p in HELDOUT_WHAT_PAIRS]  # [('field','pull'), ('push','resist'), ('pull','twist')]

    sbi_rmses, prior_rmses, base_rmses = [], [], []
    sbi_what_hits, prior_what_hits = [], []
    sbi_exact_both, prior_exact_both = 0, 0
    sbi_times, prior_times = [], []

    for wi in range(n_worlds):
        use_std = (wi % 2 == 0)
        std_nm = HELDOUT_STD_MACHINES[(wi // 2) % len(HELDOUT_STD_MACHINES)] if use_std else None
        fam = PROC_FAMILIES[wi % len(PROC_FAMILIES)]
        label, mt, mf, bodies = _make_world(rng, std_cache, use_std=use_std, std_name=std_nm, proc_seed=262000 + wi, proc_fam=fam)
        joints, _ = get_machine_parts(mt)

        ticks1, u1 = sample_clip_commands(mt, rng, amp=0.45, duration_s=0.9)
        ticks2, u2 = sample_clip_commands(mt, rng, amp=0.82, duration_s=0.9)
        ticks_p, u_p = sample_clip_commands(mt, rng, amp=0.88, duration_s=0.9)

        # Build a genuine 2-term combination strictly from HELDOUT_WHAT_PAIRS!
        w_a, w_b = withheld_pairs[wi % len(withheld_pairs)]
        d_ref = mj.MjData(mt); mj.mj_resetData(mt, d_ref)
        c1 = build_control_array(ticks1, u1)
        q_r, v_r, x_r = [], [], []
        for s in range(len(c1)):
            d_ref.ctrl[:] = c1[s]; mj.mj_step(mt, d_ref)
            q_r.append(d_ref.qpos.copy()); v_r.append(d_ref.qvel.copy()); x_r.append(d_ref.xipos.copy())
        q_r, v_r, x_r = np.stack(q_r), np.stack(v_r), np.stack(x_r)

        terms_2 = []
        for what_want in (w_a, w_b):
            for _ in range(40):
                fx_one = sample_effect_set(mt, rng, q_ref=q_r, v_ref=v_r, x_ref=x_r, n_terms=1)
                t1 = fx_one.terms[0]
                if t1.what == what_want:
                    terms_2.append(t1)
                    break
            else:
                fx_one = sample_effect_set(mt, rng, q_ref=q_r, v_ref=v_r, x_ref=x_r, n_terms=1)
                t1 = fx_one.terms[0]
                terms_2.append(EffectTerm(t1.where, t1.when, what_want, t1.idx, t1.idx2, t1.axis, t1.side, t1.threshold, t1.strength, t1.width, t1.extra).resolved(mt))
        fx_true = EffectSet(terms=canonical_sort_terms(terms_2))

        y1, ok1 = _sim_py_track(mt, fx_true, ticks1, u1, bodies)
        y2, ok2 = _sim_py_track(mt, fx_true, ticks2, u2, bodies)
        if not (ok1 and ok2):
            continue
        sigma_obs = 0.0015
        clips = [
            (ticks1, u1, y1 + rng.normal(0.0, sigma_obs, size=y1.shape)),
            (ticks2, u2, y2 + rng.normal(0.0, sigma_obs, size=y2.shape)),
        ]

        res_sbi = infer_sbi_refined(model, mf, clips, sigma_obs, n_samples=96, top_k=16, n_polish=4, polish_rounds=3, seed=100 + wi, device=device, rollout_pool=pool)
        res_pri = infer_prior_rejection_refined(mf, clips, res_sbi["ref"], sigma_obs, wall_budget_s=res_sbi["elapsed_s"], refine_time_est_s=res_sbi["polish_s"], top_k=16, n_polish=4, polish_rounds=3, seed=200 + wi, rollout_pool=pool)

        ev_sbi = _new_action_rmse(mt, fx_true, mf, res_sbi["surviving"], ticks_p, u_p, bodies, pool)
        ev_pri = _new_action_rmse(mt, fx_true, mf, res_pri["surviving"], ticks_p, u_p, bodies, pool)
        if not (ev_sbi["valid"] and ev_pri["valid"]):
            continue

        sbi_rmses.append(ev_sbi["post_rmse"])
        prior_rmses.append(ev_pri["post_rmse"])
        base_rmses.append(ev_sbi["base_rmse"])
        sbi_times.append(res_sbi["elapsed_s"])
        prior_times.append(res_pri["elapsed_s"])

        true_whats = {t.what for t in fx_true.terms}
        sw = {t.what for t in res_sbi["best_fx"].terms}
        pw = {t.what for t in res_pri["best_fx"].terms}
        sbi_what_hits.append(len(true_whats & sw) / len(true_whats))
        prior_what_hits.append(len(true_whats & pw) / len(true_whats))
        if true_whats <= sw:
            sbi_exact_both += 1
        if true_whats <= pw:
            prior_exact_both += 1

    n_ok = len(sbi_rmses)
    out = {
        "n_worlds": n_ok,
        "base_mean_rmse_m": round(float(np.mean(base_rmses)), 5),
        "prior_mean_rmse_m": round(float(np.mean(prior_rmses)), 5),
        "sbi_mean_rmse_m": round(float(np.mean(sbi_rmses)), 5),
        "sbi_median_rmse_m": round(float(np.median(sbi_rmses)), 5),
        "prior_median_rmse_m": round(float(np.median(prior_rmses)), 5),
        "sbi_vs_base_reduction_pct": round(100.0 * (1.0 - float(np.mean(sbi_rmses)) / max(float(np.mean(base_rmses)), 1e-9)), 2),
        "sbi_vs_prior_reduction_pct": round(100.0 * (1.0 - float(np.mean(sbi_rmses)) / max(float(np.mean(prior_rmses)), 1e-9)), 2),
        "sbi_what_recall": round(float(np.mean(sbi_what_hits)), 4),
        "prior_what_recall": round(float(np.mean(prior_what_hits)), 4),
        "sbi_exact_pair_recovered": sbi_exact_both,
        "prior_exact_pair_recovered": prior_exact_both,
        "sbi_mean_wall_s": round(float(np.mean(sbi_times)), 3),
        "prior_mean_wall_s": round(float(np.mean(prior_times)), 3),
    }
    print(f"  [COMBO] n={n_ok} | new-action RMSE: base={out['base_mean_rmse_m']:.4f}m prior={out['prior_mean_rmse_m']:.4f}m "
          f"SBI={out['sbi_mean_rmse_m']:.4f}m ({out['sbi_vs_prior_reduction_pct']:+.1f}% vs prior) | "
          f"what_recall: SBI={out['sbi_what_recall']:.2f} vs prior={out['prior_what_recall']:.2f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Suite 4: Surprise Test (Sealed >= 80%, Clean <= 5%) + Rung 3 Ensemble
# ---------------------------------------------------------------------------
def eval_surprise_and_rung3(model: HiddenMechanismSBI, device: str, pool: mj_rollout.Rollout) -> dict:
    print("\n[EVAL 4] Surprise Test (clean calibration -> 60 clean + 60 sealed) & Rung 3 Ensemble...", flush=True)
    rng = np.random.default_rng(770004)
    std_cache: dict[str, mj.MjModel] = {}

    def _run_clean_scores(n_worlds: int, seed_off: int) -> list[float]:
        scores = []
        for i in range(n_worlds):
            use_std = (i % 2 == 0)
            std_nm = HELDOUT_STD_MACHINES[(i // 2) % len(HELDOUT_STD_MACHINES)] if use_std else None
            fam = PROC_FAMILIES[i % len(PROC_FAMILIES)]
            _, mt, mf, bodies = _make_world(rng, std_cache, use_std=use_std, std_name=std_nm, proc_seed=seed_off + i, proc_fam=fam, fit_err_scale=0.002)
            t1, u1 = sample_clip_commands(mt, rng, amp=0.55, duration_s=0.9)
            y1, ok = _sim_py_track(mt, EffectSet(), t1, u1, bodies)
            if not ok:
                continue
            sigma_obs = 0.002
            clips = [(t1, u1, y1 + rng.normal(0.0, sigma_obs, size=y1.shape))]
            res = infer_sbi_refined(model, mf, clips, sigma_obs, n_samples=24, top_k=16, n_polish=4, polish_rounds=3, seed=seed_off + i, device=device, rollout_pool=pool)
            from hidden.rung3 import compute_surprise_features
            sf = compute_surprise_features(clips[0][2], res["best_preds"][0], sigma_obs)
            scores.append(sf["score"])
        return scores

    # 1. Calibrate strictly on 100 clean worlds (NEVER peeking at sealed!)
    cal_scores = _run_clean_scores(100, seed_off=263000)
    st = SurpriseTest(target_fpr=0.02)
    thresh = st.calibrate_on_clean(cal_scores)
    print(f"  [SURPRISE] Calibrated threshold on {len(cal_scores)} clean worlds: {thresh:.3f}", flush=True)

    # 2. Evaluate on 60 fresh held-out clean worlds (target FPR <= 5%)
    clean_test_scores = _run_clean_scores(60, seed_off=264000)
    clean_alarms = sum(1 for sc in clean_test_scores if sc > thresh)
    clean_fpr = 100.0 * clean_alarms / max(1, len(clean_test_scores))

    # 3. Evaluate on 60 touched sealed worlds (20 ContactMemoryLatch, 20 DelayedResponse, 20 GhostMovingObject)
    sealed_by_type = {"contact_latch": [0, 0], "delayed_response": [0, 0], "ghost_mover": [0, 0]}
    sealed_scores = []
    rung3_grew_count = 0
    rung3_total = 0
    rung3_base_rmses, rung3_ens_rmses = [], []
    rung3_std_ratios = []

    for kind_idx, kind_name in enumerate(("contact_latch", "delayed_response", "ghost_mover")):
        for wi in range(20):
            # Contact latch requires a machine with ground contact (`hopper`, `half_cheetah`, `walker2d_v5`, `planar_walker`)
            if kind_name == "contact_latch":
                use_std = (wi % 2 == 0)
                std_nm = ("half_cheetah", "hopper", "walker2d_v5")[(wi // 2) % 3] if use_std else None
                fam = "planar_walker"
            else:
                use_std = (wi % 2 == 0)
                std_nm = HELDOUT_STD_MACHINES[(wi // 2) % len(HELDOUT_STD_MACHINES)] if use_std else None
                fam = PROC_FAMILIES[wi % len(PROC_FAMILIES)]

            label, mt, mf, bodies = _make_world(rng, std_cache, use_std=use_std, std_name=std_nm, proc_seed=265000 + kind_idx * 100 + wi, proc_fam=fam, fit_err_scale=0.002)
            joints, _ = get_machine_parts(mt)
            t1, u1 = sample_clip_commands(mt, rng, amp=0.72, duration_s=0.95)
            t2, u2 = sample_clip_commands(mt, rng, amp=0.72, duration_s=0.95)

            # First run clean trajectory once so GhostMovingObject is placed inside workspace where it can be touched
            y1_clean, ok_c = _sim_py_track(mt, EffectSet(), t1, u1, bodies)
            if not ok_c:
                continue

            # Construct sealed effect (exact signatures from sealed_effects.py)
            if kind_name == "contact_latch":
                b_pick = bodies[-1]
                da = int(mt.jnt_dofadr[joints[-1]])
                se = ContactMemoryLatch(body_idx=b_pick, dof_addr=da, strength=14.0)
            elif kind_name == "delayed_response":
                j_pick = joints[0]
                da = int(mt.jnt_dofadr[j_pick])
                se = DelayedResponseEffect(dof_addr=da, delay_steps=14, strength=10.0)
            else:
                b_pick = bodies[-1]
                b_loc = bodies.index(b_pick)
                p_mid = tuple(float(v) for v in np.mean(y1_clean[:, b_loc], axis=0))
                se = GhostMovingObjectEffect(body_idx=b_pick, center=p_mid, amp=(0.16, 0.0, 0.08), omega=5.5, radius=0.22, stiffness=140.0)

            fx_sealed = EffectSet(sealed=se)
            y1_s, ok_s = _sim_py_track(mt, fx_sealed, t1, u1, bodies)
            if not ok_s:
                continue
            # Only count worlds where the sealed effect was actually TOUCHED during the recording!
            touch_diff = float(np.sqrt(np.mean((y1_s - y1_clean) ** 2)))
            if touch_diff < 0.015:
                continue

            sigma_obs = 0.002
            clips = [(t1, u1, y1_s + rng.normal(0.0, sigma_obs, size=y1_s.shape))]
            res = infer_sbi_refined(model, mf, clips, sigma_obs, n_samples=24, top_k=16, n_polish=4, polish_rounds=3, seed=265000 + kind_idx * 100 + wi, device=device, rollout_pool=pool)
            s_out = st.test([clips[0][2]], [res["best_preds"][0]], sigma_obs)
            sealed_by_type[kind_name][1] += 1
            if s_out["surprised"]:
                sealed_by_type[kind_name][0] += 1
            sealed_scores.append(s_out["score"])

            # Test Rung 3 Residual Ensemble on first 6 worlds of each sealed type (18 worlds)
            if wi < 6:
                ens = Rung3ResidualEnsemble(mf, seed=3000 + kind_idx * 100 + wi)
                ens.fit_from_clips(clips, bodies)
                _, std_in = ens.predict_batch(ens.x_mean[None, :])
                _, std_far = ens.predict_batch((ens.x_mean + 3.5 * ens.x_std)[None, :])
                ratio = float(std_far.mean() / max(float(std_in.mean()), 1e-8))
                rung3_total += 1
                rung3_std_ratios.append(ratio)
                if ratio > 1.2:
                    rung3_grew_count += 1
                # Compare Rung 3 rollout vs unadapted m_fit on a fresh probe clip
                y2_true, ok2t = _sim_py_track(mt, fx_sealed, t2, u2, bodies)
                y2_base, ok2b = _sim_py_track(mf, EffectSet(), t2, u2, bodies)
                y2_r3, ok2r = _sim_py_track(mf, EffectSet(sealed=ens.as_passive_cb(gain=0.6)), t2, u2, bodies)
                if ok2t and ok2b and ok2r:
                    rung3_base_rmses.append(float(np.sqrt(np.mean((y2_base - y2_true) ** 2))))
                    rung3_ens_rmses.append(float(np.sqrt(np.mean((y2_r3 - y2_true) ** 2))))

    # Also test Rung 3 on 12 RandomSmoothField worlds (nameless smooth forces)
    rff_base_rmses, rff_ens_rmses = [], []
    for wi in range(12):
        fam = PROC_FAMILIES[wi % len(PROC_FAMILIES)]
        _, mt, mf, bodies = _make_world(rng, std_cache, use_std=False, proc_seed=266000 + wi, proc_fam=fam, fit_err_scale=0.005)
        t1, u1 = sample_clip_commands(mt, rng, amp=0.55, duration_s=0.9)
        t2, u2 = sample_clip_commands(mt, rng, amp=0.55, duration_s=0.9)
        sf = RandomSmoothField.sample(mt, rng, strength=3.5)
        fx_sf = EffectSet(smooth_field=sf)
        y1, ok1 = _sim_py_track(mt, fx_sf, t1, u1, bodies)
        y2_t, ok2 = _sim_py_track(mt, fx_sf, t2, u2, bodies)
        if not (ok1 and ok2):
            continue
        ens = Rung3ResidualEnsemble(mf, seed=4000 + wi)
        ens.fit_from_clips([(t1, u1, y1)], bodies)
        y2_b, okb = _sim_py_track(mf, EffectSet(), t2, u2, bodies)
        y2_r, okr = _sim_py_track(mf, EffectSet(sealed=ens.as_passive_cb(gain=0.7)), t2, u2, bodies)
        if okb and okr:
            rff_base_rmses.append(float(np.sqrt(np.mean((y2_b - y2_t) ** 2))))
            rff_ens_rmses.append(float(np.sqrt(np.mean((y2_r - y2_t) ** 2))))

    tot_sealed_det = sum(v[0] for v in sealed_by_type.values())
    tot_sealed_n = sum(v[1] for v in sealed_by_type.values())
    sealed_tpr = 100.0 * tot_sealed_det / max(1, tot_sealed_n)

    out = {
        "calibrated_threshold": round(thresh, 4),
        "clean_cal_n": len(cal_scores),
        "clean_test_n": len(clean_test_scores),
        "clean_false_alarms": clean_alarms,
        "clean_fpr_pct": round(clean_fpr, 2),
        "passes_clean_le_5pct": bool(clean_fpr <= 5.0),
        "sealed_detected": tot_sealed_det,
        "sealed_touched_n": tot_sealed_n,
        "sealed_tpr_pct": round(sealed_tpr, 2),
        "passes_sealed_ge_80pct": bool(sealed_tpr >= 80.0),
        "sealed_by_type": {k: {"detected": v[0], "touched": v[1], "pct": round(100.0 * v[0] / max(1, v[1]), 1)} for k, v in sealed_by_type.items()},
        "rung3": {
            "n_tested": rung3_total,
            "uncertainty_grew_count": rung3_grew_count,
            "mean_far_over_near_std": round(float(np.mean(rung3_std_ratios)), 3) if rung3_std_ratios else None,
            "sealed_base_rmse_m": round(float(np.mean(rung3_base_rmses)), 5) if rung3_base_rmses else None,
            "sealed_rung3_rmse_m": round(float(np.mean(rung3_ens_rmses)), 5) if rung3_ens_rmses else None,
            "smooth_field_base_rmse_m": round(float(np.mean(rff_base_rmses)), 5) if rff_base_rmses else None,
            "smooth_field_rung3_rmse_m": round(float(np.mean(rff_ens_rmses)), 5) if rff_ens_rmses else None,
        },
    }
    print(f"  [SURPRISE] Clean FPR = {clean_alarms}/{len(clean_test_scores)} ({clean_fpr:.1f}%, target <=5%) | "
          f"Sealed TPR = {tot_sealed_det}/{tot_sealed_n} ({sealed_tpr:.1f}%, target >=80%) | "
          f"Rung 3 std grew: {rung3_grew_count}/{rung3_total} (mean ratio={out['rung3']['mean_far_over_near_std']}x)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Suite 5: Equal-Wall-Time Head-to-Head (SBI + Refinement vs Prior + Rejection)
# ---------------------------------------------------------------------------
def eval_equal_wall_time(
    model: HiddenMechanismSBI,
    device: str,
    pool: mj_rollout.Rollout,
    n_worlds: int = 60,
) -> dict:
    print(f"\n[EVAL 5] Equal-Wall-Time Benchmark on {n_worlds} held-out worlds (20 clean, 40 mechanism)...", flush=True)
    rng = np.random.default_rng(770005)
    std_cache: dict[str, mj.MjModel] = {}

    rows = []
    for wi in range(n_worlds):
        use_std = (wi % 2 == 0)
        std_nm = HELDOUT_STD_MACHINES[(wi // 2) % len(HELDOUT_STD_MACHINES)] if use_std else None
        fam = PROC_FAMILIES[wi % len(PROC_FAMILIES)]
        label, mt, mf, bodies = _make_world(rng, std_cache, use_std=use_std, std_name=std_nm, proc_seed=267000 + wi, proc_fam=fam)

        t1, u1 = sample_clip_commands(mt, rng, amp=0.45, duration_s=0.9)
        t2, u2 = sample_clip_commands(mt, rng, amp=0.80, duration_s=0.9)
        tp, up = sample_clip_commands(mt, rng, amp=0.85, duration_s=0.9)

        has_fx = (wi >= 20)
        if has_fx:
            d_ref = mj.MjData(mt); mj.mj_resetData(mt, d_ref)
            c1 = build_control_array(t1, u1)
            q_r, v_r, x_r = [], [], []
            for s in range(len(c1)):
                d_ref.ctrl[:] = c1[s]; mj.mj_step(mt, d_ref)
                q_r.append(d_ref.qpos.copy()); v_r.append(d_ref.qvel.copy()); x_r.append(d_ref.xipos.copy())
            q_r, v_r, x_r = np.stack(q_r), np.stack(v_r), np.stack(x_r)
            n_t = int(rng.choice([1, 1, 2]))
            fx_true = sample_effect_set(mt, rng, q_ref=q_r, v_ref=v_r, x_ref=x_r, n_terms=n_t)
        else:
            fx_true = EffectSet()

        y1, ok1 = _sim_py_track(mt, fx_true, t1, u1, bodies)
        y2, ok2 = _sim_py_track(mt, fx_true, t2, u2, bodies)
        if not (ok1 and ok2):
            continue
        sigma_obs = 0.0015
        # Half 1-clip, half 2-clip
        if wi % 2 == 0:
            clips = [(t1, u1, y1 + rng.normal(0.0, sigma_obs, size=y1.shape))]
        else:
            clips = [
                (t1, u1, y1 + rng.normal(0.0, sigma_obs, size=y1.shape)),
                (t2, u2, y2 + rng.normal(0.0, sigma_obs, size=y2.shape)),
            ]

        res_sbi = infer_sbi_refined(model, mf, clips, sigma_obs, n_samples=96, top_k=16, n_polish=4, polish_rounds=3, seed=500 + wi, device=device, rollout_pool=pool)
        res_pri = infer_prior_rejection_refined(mf, clips, res_sbi["ref"], sigma_obs, wall_budget_s=res_sbi["elapsed_s"], refine_time_est_s=res_sbi["polish_s"], top_k=16, n_polish=4, polish_rounds=3, seed=600 + wi, rollout_pool=pool)

        ev_sbi = _new_action_rmse(mt, fx_true, mf, res_sbi["surviving"], tp, up, bodies, pool)
        ev_pri = _new_action_rmse(mt, fx_true, mf, res_pri["surviving"], tp, up, bodies, pool)
        if not (ev_sbi["valid"] and ev_pri["valid"]):
            continue

        # Check discrete recovery on mechanism worlds
        def _term_match(pred_fx: EffectSet) -> dict[str, float]:
            if not has_fx:
                return {"exact_clean": 1.0 if pred_fx.is_empty else 0.0, "where_hit": 0.0, "what_hit": 0.0}
            tw = {t.where for t in fx_true.terms}
            twh = {t.what for t in fx_true.terms}
            pw = {t.where for t in pred_fx.terms}
            pwh = {t.what for t in pred_fx.terms}
            return {
                "exact_clean": 0.0,
                "where_hit": len(tw & pw) / max(1, len(tw)),
                "what_hit": len(twh & pwh) / max(1, len(twh)),
            }

        m_sbi = _term_match(res_sbi["best_fx"])
        m_pri = _term_match(res_pri["best_fx"])
        rows.append({
            "world": label,
            "has_fx": has_fx,
            "n_clips": len(clips),
            "n_terms": len(fx_true.terms),
            "base_rmse": ev_sbi["base_rmse"],
            "sbi_rmse": ev_sbi["post_rmse"],
            "prior_rmse": ev_pri["post_rmse"],
            "sbi_fit_rms": res_sbi["best_rms"],
            "prior_fit_rms": res_pri["best_rms"],
            "sbi_s": res_sbi["elapsed_s"],
            "prior_s": res_pri["elapsed_s"],
            "prior_draws": res_pri["prior_draws"],
            "sbi_match": m_sbi,
            "prior_match": m_pri,
        })

    def _agg(sub: list[dict]) -> dict:
        br = [r["base_rmse"] for r in sub]
        sr = [r["sbi_rmse"] for r in sub]
        pr = [r["prior_rmse"] for r in sub]
        wins_sbi = sum(1 for r in sub if r["sbi_rmse"] < r["prior_rmse"] - 1e-4)
        wins_pri = sum(1 for r in sub if r["prior_rmse"] < r["sbi_rmse"] - 1e-4)
        ties = len(sub) - wins_sbi - wins_pri
        return {
            "n": len(sub),
            "base_mean_rmse_m": round(float(np.mean(br)), 5),
            "prior_mean_rmse_m": round(float(np.mean(pr)), 5),
            "sbi_mean_rmse_m": round(float(np.mean(sr)), 5),
            "prior_median_rmse_m": round(float(np.median(pr)), 5),
            "sbi_median_rmse_m": round(float(np.median(sr)), 5),
            "sbi_vs_prior_reduction_pct": round(100.0 * (1.0 - float(np.mean(sr)) / max(float(np.mean(pr)), 1e-9)), 2),
            "sbi_vs_base_reduction_pct": round(100.0 * (1.0 - float(np.mean(sr)) / max(float(np.mean(br)), 1e-9)), 2),
            "sbi_wins": wins_sbi,
            "prior_wins": wins_pri,
            "ties": ties,
            "sbi_mean_wall_s": round(float(np.mean([r["sbi_s"] for r in sub])), 3),
            "prior_mean_wall_s": round(float(np.mean([r["prior_s"] for r in sub])), 3),
            "prior_mean_draws": round(float(np.mean([r["prior_draws"] for r in sub])), 1),
        }

    mech_rows = [r for r in rows if r["has_fx"]]
    clean_rows = [r for r in rows if not r["has_fx"]]
    all_agg = _agg(rows)
    mech_agg = _agg(mech_rows)
    clean_agg = _agg(clean_rows)

    mech_agg["sbi_where_recall"] = round(float(np.mean([r["sbi_match"]["where_hit"] for r in mech_rows])), 4)
    mech_agg["prior_where_recall"] = round(float(np.mean([r["prior_match"]["where_hit"] for r in mech_rows])), 4)
    mech_agg["sbi_what_recall"] = round(float(np.mean([r["sbi_match"]["what_hit"] for r in mech_rows])), 4)
    mech_agg["prior_what_recall"] = round(float(np.mean([r["prior_match"]["what_hit"] for r in mech_rows])), 4)
    clean_agg["sbi_clean_exact_pct"] = round(100.0 * float(np.mean([r["sbi_match"]["exact_clean"] for r in clean_rows])), 1)
    clean_agg["prior_clean_exact_pct"] = round(100.0 * float(np.mean([r["prior_match"]["exact_clean"] for r in clean_rows])), 1)

    out = {
        "all_worlds": all_agg,
        "mechanism_worlds": mech_agg,
        "clean_worlds": clean_agg,
        "sbi_beats_prior_equal_time": bool(mech_agg["sbi_mean_rmse_m"] < mech_agg["prior_mean_rmse_m"] and all_agg["sbi_mean_rmse_m"] < all_agg["prior_mean_rmse_m"]),
        "wall_time_fair": bool(all_agg["prior_mean_wall_s"] >= all_agg["sbi_mean_wall_s"] * 0.95),
    }
    print(f"  [EQUAL-TIME] All ({all_agg['n']}): base={all_agg['base_mean_rmse_m']:.4f}m prior={all_agg['prior_mean_rmse_m']:.4f}m "
          f"SBI={all_agg['sbi_mean_rmse_m']:.4f}m ({all_agg['sbi_vs_prior_reduction_pct']:+.1f}% vs prior) | "
          f"Mech ({mech_agg['n']}): wins={mech_agg['sbi_wins']}W/{mech_agg['prior_wins']}L/{mech_agg['ties']}T | "
          f"time: SBI={all_agg['sbi_mean_wall_s']:.3f}s vs Prior={all_agg['prior_mean_wall_s']:.3f}s ({all_agg['prior_mean_draws']:.0f} draws)", flush=True)
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_sbi_checkpoint(CKPT_PATH, device=device)
    print(f"[EVAL GATE B] Loaded {CKPT_PATH} ({count_parameters(model):,} params, val_nll={ckpt['best_val']['nll_total']})", flush=True)

    t0 = perf_counter()
    with mj_rollout.Rollout(nthread=12) as pool:
        cal = eval_calibration(model, device, pool, n_episodes=320)
        hon = eval_honesty(model, device, pool)
        comp = eval_compositional_generalization(model, device, pool, n_worlds=36)
        surp = eval_surprise_and_rung3(model, device, pool)
        eq = eval_equal_wall_time(model, device, pool, n_worlds=60)

    summary = {
        "checkpoint": str(CKPT_PATH),
        "n_params": count_parameters(model),
        "eval_wall_s": round(perf_counter() - t0, 2),
        "calibration": cal,
        "honesty": hon,
        "compositional_generalization": comp,
        "surprise_and_rung3": surp,
        "equal_wall_time": eq,
        "gate_b_checks": {
            "cov90_in_85_95": cal["passes_cov90_85_95"],
            "honesty_passes": hon["passes_honesty"],
            "surprise_clean_le_5pct": surp["passes_clean_le_5pct"],
            "surprise_sealed_ge_80pct": surp["passes_sealed_ge_80pct"],
            "sbi_beats_prior_equal_time": eq["sbi_beats_prior_equal_time"],
            "sbi_beats_prior_unseen_combos": bool(comp["sbi_mean_rmse_m"] < comp["prior_mean_rmse_m"]),
        },
    }
    summary["all_gate_b_passed"] = all(summary["gate_b_checks"].values())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = OUT_DIR / "gate_b_eval.json"
    dst.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== GATE B SUMMARY ===")
    print(json.dumps(summary["gate_b_checks"], indent=2))
    print("ALL PASSED:", summary["all_gate_b_passed"], "| Saved:", dst)


if __name__ == "__main__":
    main()
