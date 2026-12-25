"""Productized cautious multi-hypothesis planner, fast recording-to-sim fitter, and universal model analyzer.

Works on ANY compiled MuJoCo model (`mj.MjModel`) with strict state/action/evidence invariants:
  1. `fit_model_to_clips`: batched C++ `fast_fit` on a copy (supports non-default `initial_state` and
     optional held-out clip evaluation; never mutates the caller's model).
  2. `assess_plan_under_belief` & `plan_cautiously`: evaluates a recipe from the EXACT branch integration
     snapshot (including keyframes, nonzero branch ticks, PD gains, and scheduled commands), cross-checks
     nominal replay against native `Search.assess`, and reports exact replay + model disagreement +
     evidence quality without unvalidated calibrated probability claims.
  3. `analyze_model_recording` & `evaluate_test_clip_against_hypotheses`: assigns stable hypothesis IDs,
     keeps full-precision controls, compares observed Clip 2 against predictions for that EXACT action,
     selects an informative tracked body (or user selection), preserves dormant hypotheses on inconclusive
     tests, and uses the single shared Gate B clean-calibrated `SurpriseTest` threshold (`8.699`).
"""
from __future__ import annotations

from copy import copy
import hashlib
import json
from time import perf_counter
from typing import Any

import mujoco as mj
import mujoco.rollout as mj_rollout
import numpy as np

from .active_test import (
    _assess_recipe_under_fx,
    _eval_candidates_under_hypotheses,
    _plan_single_model,
    build_belief_after_clips,
    choose_action_eig_cem,
    choose_action_new_ground,
    make_test_ticks,
)
from .effects import EffectSet
from .fast_fit import FastBody, fast_fit
from .fast_sim import apply_initial_state, build_control_array, is_interval_constant_controls
from .rung3 import GATE_B_CALIBRATED_THRESHOLD, SurpriseTest
from .sbi_features import N_TICKS, get_machine_parts

PALETTE = [
    "#0f766e",  # teal
    "#dc2626",  # vermilion
    "#7c3aed",  # violet
    "#0284c7",  # sky
    "#d97706",  # amber
    "#db2777",  # rose
    "#4f46e5",  # indigo
    "#059669",  # emerald
]


def get_hidden_capabilities() -> dict[str, Any]:
    """Inspect optional hidden-mechanism dependencies in <1 ms without importing PyTorch or crashing core MuJoCo."""
    import importlib.util
    from pathlib import Path
    has_torch = importlib.util.find_spec("torch") is not None
    ckpt_path = Path(__file__).resolve().parent / "_checkpoints" / "sbi_v1.pt"
    has_dll = any((Path(__file__).resolve().parent / "_build").glob("passive_cb_*.dll")) if (Path(__file__).resolve().parent / "_build").exists() else False
    return {
        "torch": has_torch,
        "sbi_checkpoint": bool(ckpt_path.exists()),
        "passive_dll_cached": has_dll,
        "pure_python_fallback": True,
    }


def stable_hypothesis_id(fx: EffectSet) -> str:
    """Content-addressed stable identifier for an EffectSet (never reused across different mechanisms)."""
    if fx is None or fx.is_empty:
        return "h_clean"
    sig = [
        (
            t.where, t.when, t.what, int(t.idx), int(t.idx2), int(t.axis),
            int(round(t.side)), round(float(t.threshold), 3), round(float(t.strength), 2),
        )
        for t in fx.terms
    ]
    digest = hashlib.sha256(json.dumps(sig).encode("utf-8")).hexdigest()[:10]
    return f"h_{digest}"


def describe_effect_plain(fx: EffectSet, m: mj.MjModel) -> tuple[str, str]:
    """Human-readable label and rule summary for any EffectSet on any MuJoCo model."""
    if fx is None or fx.is_empty:
        return "Nothing hidden", "Calibrated mass, gravity, and friction only"
    parts = []
    details = []
    for t in fx.terms[:2]:
        if t.where == "joint":
            nm = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, int(t.idx)) or f"joint {t.idx}"
            unit = "m" if (0 <= t.idx < m.njnt and int(m.jnt_type[t.idx]) == int(mj.mjtJoint.mjJNT_SLIDE)) else "rad"
        elif t.where == "body":
            nm = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(t.idx)) or f"body {t.idx}"
            unit = "m"
        elif t.where == "pair":
            a = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(t.idx)) or f"body {t.idx}"
            b = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(t.idx2)) or f"body {t.idx2}"
            nm = f"{a} <-> {b}"
            unit = "m"
        else:
            nm = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(t.idx)) or f"region {t.idx}"
            unit = "m"

        cmp_s = ">" if t.side >= 0 else "<"
        if t.when == "pos" and t.what == "pull":
            parts.append(f"Hidden tether on {nm} ({cmp_s} {t.threshold:+.2f} {unit})")
            details.append(f"Pulls back past {t.threshold:+.2f} {unit} (strength {t.strength:.1f})")
        elif t.when == "speed" and t.what == "resist":
            parts.append(f"Speed drag on {nm} (|v| > {t.threshold:.2f})")
            details.append(f"Extra resistance above {t.threshold:.2f} (strength {t.strength:.1f})")
        elif t.when == "pos" and t.what == "push":
            parts.append(f"Hidden push on {nm} ({cmp_s} {t.threshold:+.2f} {unit})")
            details.append(f"Extra push past {t.threshold:+.2f} {unit} (strength {t.strength:.1f})")
        elif t.what == "resist":
            parts.append(f"Sticky resistance on {nm}")
            details.append(f"Braking activated by {t.when} near {t.threshold:.2f}")
        elif t.what == "field":
            parts.append(f"Hidden force field on {nm}")
            details.append(f"Spatial/temporal field near {t.threshold:.2f} (strength {t.strength:.1f})")
        else:
            parts.append(f"Hidden {t.what} on {nm}")
            details.append(f"Triggers on {t.when} {cmp_s} {t.threshold:.2f}")

    if len(fx.terms) > 2:
        parts.append(f"+{len(fx.terms) - 2} more")
    return " + ".join(parts), "; ".join(details)


def simulate_fx_track(
    m: mj.MjModel,
    fx: EffectSet | None,
    ticks: np.ndarray,
    u: np.ndarray,
    body_ids: list[int] | np.ndarray,
    *,
    initial_state: dict[str, list[float]] | None = None,
) -> tuple[np.ndarray, bool]:
    """Exact trajectory rollout from `initial_state` under `fx` (uses C hook with Python fallback)."""
    from .active_test import _run_with_effect_c

    b_arr = np.asarray(body_ids, dtype=np.int32)
    c_dense = build_control_array(ticks, u)
    nstep = int(ticks[-1])
    tick_map = {int(tk): idx for idx, tk in enumerate(ticks)}

    def _go():
        d = mj.MjData(m)
        apply_initial_state(m, d, initial_state)
        out = np.empty((len(ticks), len(b_arr), 3), dtype=np.float64)
        for s in range(1, nstep + 1):
            d.ctrl[:] = c_dense[s - 1]
            mj.mj_step(m, d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or float(np.max(np.abs(d.qpos))) > 1e4:
                return out, False
            if s in tick_map:
                mj.mj_kinematics(m, d)
                out[tick_map[s]] = d.xipos[b_arr]
        return out, True

    return _run_with_effect_c(m, fx, _go)


def _is_default_initial_state(
    m: mj.MjModel,
    initial_state: dict[str, Any] | None,
) -> bool:
    if initial_state is None:
        return True
    d_def = mj.MjData(m)
    mj.mj_resetData(m, d_def)
    if not (
        np.allclose(initial_state["qpos"], d_def.qpos, atol=1e-6)
        and np.allclose(initial_state["qvel"], d_def.qvel, atol=1e-6)
        and (m.na == 0 or np.allclose(initial_state.get("act", d_def.act), d_def.act, atol=1e-6))
    ):
        return False
    if m.nmocap > 0:
        if "mocap_pos" in initial_state and not np.allclose(initial_state["mocap_pos"], d_def.mocap_pos, atol=1e-6):
            return False
        if "mocap_quat" in initial_state and not np.allclose(initial_state["mocap_quat"], d_def.mocap_quat, atol=1e-6):
            return False
    if m.neq > 0 and "eq_active" in initial_state:
        if not np.array_equal(np.asarray(initial_state["eq_active"], dtype=np.int64), d_def.eq_active.astype(np.int64)):
            return False
    return True


def _initial_body_positions(
    m: mj.MjModel,
    body_ids: list[int] | np.ndarray,
    initial_state: dict[str, Any] | None = None,
) -> np.ndarray:
    d = mj.MjData(m)
    apply_initial_state(m, d, initial_state)
    mj.mj_forward(m, d)
    return d.xipos[np.asarray(body_ids, dtype=np.int32)].copy()


def apply_calibration_to_model(
    m_base: mj.MjModel,
    body_ids: list[int] | np.ndarray,
    mass_scales: list[float] | np.ndarray,
    gravity_scale: float,
    friction_scale: float,
) -> mj.MjModel:
    """Deterministically apply saved calibration scales to a copy of `m_base`."""
    m = copy(m_base)
    ids = np.asarray(body_ids, dtype=np.int32)
    ms = np.asarray(mass_scales, dtype=np.float64)
    if len(ids) != len(ms):
        raise ValueError("Calibration mass_scales length does not match dynamic body count.")
    if not (np.isfinite(ms).all() and np.all(ms > 0) and np.isfinite(gravity_scale) and gravity_scale > 0 and np.isfinite(friction_scale) and friction_scale > 0):
        raise ValueError("Calibration scales must be finite positive numbers.")
    m.body_mass[ids] = m_base.body_mass[ids] * ms
    m.body_inertia[ids] = m_base.body_inertia[ids] * ms[:, None]
    m.opt.gravity[2] = m_base.opt.gravity[2] * float(gravity_scale)
    m.geom_friction[:, 0] = m_base.geom_friction[:, 0] * float(friction_scale)
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    mj.mj_setConst(m, d)
    return m


def fit_model_to_clips(
    m_base: mj.MjModel,
    clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    body_ids: np.ndarray,
    *,
    sigma: float = 0.002,
    nthread: int = 8,
    initial_state: dict[str, list[float]] | None = None,
    heldout_clip: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[mj.MjModel, dict[str, Any]]:
    """Run batched C++ `fast_fit` on a COPY of `m_base`. Never mutates `m_base`.

    Distinguishes training-clip residual (`train_rms_before_mm -> train_rms_after_mm`) from
    optional held-out action generalization (`heldout_rms_before_mm -> heldout_rms_after_mm`).
    """
    t0 = perf_counter()
    ids = np.asarray(body_ids, dtype=np.int32)
    if len(ids) == 0 or not clips:
        return copy(m_base), {
            "fitted": False,
            "fit_ms": 0.0,
            "train_rms_before_mm": 0.0,
            "train_rms_after_mm": 0.0,
            "rms_before_mm": 0.0,
            "rms_after_mm": 0.0,
            "heldout_evaluated": False,
            "gravity_scale": 1.0,
            "friction_scale": 1.0,
            "mass_scales": [],
            "body_ids": [],
            "simulations": 0,
        }

    with FastBody(m_base, ids, nthread=nthread, initial_state=initial_state) as fb:
        y0_list = [fb.run_batch([np.zeros(fb.n)], tk, build_control_array(tk, u))[0] for tk, u, _ in clips]
        errs_before = [
            float(np.sqrt(np.mean((y0 - obs) ** 2)))
            for y0, (_, _, obs) in zip(y0_list, clips)
            if y0 is not None
        ]
        rms_before = float(np.mean(errs_before)) if errs_before else 0.0

        x_best, info = fast_fit(fb, clips, sigma=max(float(sigma), 0.0015))
        m_fit = fb.set(x_best)

        y1_list = [fb.run_batch([x_best], tk, build_control_array(tk, u))[0] for tk, u, _ in clips]
        errs_after = [
            float(np.sqrt(np.mean((y1 - obs) ** 2)))
            for y1, (_, _, obs) in zip(y1_list, clips)
            if y1 is not None
        ]
        rms_after = float(np.mean(errs_after)) if errs_after else rms_before

        heldout_info: dict[str, Any] = {"heldout_evaluated": False}
        if heldout_clip is not None:
            htk, hu, hobs = heldout_clip
            hc = build_control_array(htk, hu)
            hy0 = fb.run_batch([np.zeros(fb.n)], htk, hc)[0]
            hy1 = fb.run_batch([x_best], htk, hc)[0]
            if hy0 is not None and hy1 is not None:
                h_before = float(np.sqrt(np.mean((hy0 - hobs) ** 2)))
                h_after = float(np.sqrt(np.mean((hy1 - hobs) ** 2)))
                heldout_info = {
                    "heldout_evaluated": True,
                    "heldout_rms_before_mm": round(h_before * 1000.0, 2),
                    "heldout_rms_after_mm": round(h_after * 1000.0, 2),
                    "heldout_improved": bool(h_after < h_before - 1e-5),
                }

    mass_scales = np.exp(x_best[:-2]).tolist()
    grav_scale = float(np.exp(x_best[-2]))
    fric_scale = float(np.exp(x_best[-1]))
    if rms_after > rms_before + 1e-5:
        m_fit = copy(m_base)
        rms_after = rms_before
        mass_scales = [1.0] * len(ids)
        grav_scale = 1.0
        fric_scale = 1.0

    # Compute full-precision scales for reproducible serialization and rounded copies for display
    out = {
        "fitted": True,
        "fit_ms": round((perf_counter() - t0) * 1000.0, 1),
        "train_rms_before_mm": round(rms_before * 1000.0, 2),
        "train_rms_after_mm": round(rms_after * 1000.0, 2),
        "rms_before_mm": round(rms_before * 1000.0, 2),
        "rms_after_mm": round(rms_after * 1000.0, 2),
        "training_only_warning": (
            "Training-clip fit only; supply a held-out clip to verify physical generalization."
            if not heldout_info["heldout_evaluated"]
            else None
        ),
        "body_ids": [int(b) for b in ids.tolist()],
        "mass_scales": [round(float(v), 4) for v in mass_scales],
        "mass_scales_exact": [float(v) for v in mass_scales],
        "mass_scale_min": round(float(min(mass_scales)), 3) if mass_scales else 1.0,
        "mass_scale_max": round(float(max(mass_scales)), 3) if mass_scales else 1.0,
        "gravity_scale": round(grav_scale, 4),
        "gravity_scale_exact": float(grav_scale),
        "friction_scale": round(fric_scale, 4),
        "friction_scale_exact": float(fric_scale),
        "simulations": int(info["simulations"]),
        **heldout_info,
    }
    return m_fit, out


def assess_plan_under_belief(
    m_fit: mj.MjModel,
    surviving: list[dict[str, Any]],
    task: dict,
    recipe: Any,
    *,
    snapshot: np.ndarray | None = None,
    start_tick: int = 0,
    native_verdict: dict[str, Any] | None = None,
    rung: int = 2,
    surprise_triggered: bool = False,
    evidence_quality: str = "informative",
    evaluated_source: str = "edited_controls",
    confidence_floor: float = 0.80,
    max_hyp: int = 8,
) -> dict[str, Any]:
    """Evaluate a recipe from the EXACT branch snapshot across surviving explanations.

    Cross-checks nominal replay (`EffectSet()`) against `native_verdict` when supplied; if they
    disagree, suppresses confidence and returns an explicit mismatch error. Separates exact
    native replay, model disagreement count/weight, and evidence quality.
    """
    hyps = surviving[:max_hyp] if surviving else [{"id": "h_clean", "weight": 1.0, "fx": EffectSet()}]
    w_sum = sum(float(h.get("weight", 0.0)) for h in hyps)
    norm_w = [float(h.get("weight", 0.0)) / max(w_sum, 1e-12) for h in hyps]

    # Exact nominal replay from the exact branch snapshot
    nom_ok, nom_loss = _assess_recipe_under_fx(m_fit, EffectSet(), task, recipe, snapshot=snapshot)

    # Zero-tolerance consistency check against native Search.assess on the same branch!
    replay_mismatch = False
    mismatch_detail = None
    if native_verdict is not None:
        nat_ok = bool(native_verdict.get("ok"))
        nat_loss = float(native_verdict.get("loss", 0.0))
        if nat_ok != bool(nom_ok) or abs(nat_loss - float(nom_loss)) > 1e-5:
            replay_mismatch = True
            mismatch_detail = (
                f"Risk nominal replay (ok={nom_ok}, loss={nom_loss:.6f}) disagreed with native "
                f"MuJoCo replay (ok={nat_ok}, loss={nat_loss:.6f}) at start_tick={start_tick}."
            )

    est_ok = 0.0
    est_loss = 0.0
    n_pass = 0
    per_hyp = []
    worst_fail_w = -1.0
    breaking_assumption = None

    for h, w in zip(hyps, norm_w):
        fx = h.get("fx", EffectSet())
        ok, loss = (nom_ok, nom_loss) if (fx is None or fx.is_empty) else _assess_recipe_under_fx(
            m_fit, fx, task, recipe, snapshot=snapshot
        )
        label, detail = describe_effect_plain(fx, m_fit)
        hid = h.get("id") or stable_hypothesis_id(fx)
        est_ok += w * (1.0 if ok else 0.0)
        est_loss += w * min(float(loss), 5.0)
        if ok:
            n_pass += 1
        per_hyp.append({
            "id": hid,
            "label": label,
            "detail": detail,
            "weight": round(w, 4),
            "ok": bool(ok),
            "loss": round(float(min(loss, 10.0)), 4),
        })
        if (not ok) and w > worst_fail_w:
            worst_fail_w = w
            breaking_assumption = {
                "id": hid,
                "label": label,
                "detail": detail,
                "weight": round(w, 4),
                "message": f"{label} (weight {w:.2f}) breaks this plan.",
            }

    n_total = len(per_hyp)
    clean_in_surv = any((h.get("fx") is None or h.get("fx").is_empty) for h in hyps)
    if replay_mismatch:
        should_abstain = True
        rec = f"Replay mismatch error: {mismatch_detail} Confidence suppressed."
    elif (not nom_ok) and (clean_in_surv or native_verdict is not None):
        should_abstain = True
        rec = f"Fails native replay on current model ({n_pass}/{n_total} alternatives pass; loss {nom_loss:.3f})."
    elif surprise_triggered or evidence_quality == "surprise_rung3":
        should_abstain = True
        rec = (
            f"Not sure, test this first: Rung 3 surprise triggered (recording disagrees with known laws; "
            f"{n_pass}/{n_total} checked models pass)."
        )
    elif evidence_quality == "nominal_only":
        should_abstain = False
        rec = "Nominal replay passed (no external recording checked; hidden effects untested)."
    elif n_pass < n_total:
        should_abstain = True
        brk = breaking_assumption["label"] if breaking_assumption else "an alternative hypothesis"
        if evidence_quality == "inconclusive":
            rec = (
                f"Inconclusive evidence: passes nominal replay, but fails under {n_total - n_pass}/{n_total} "
                f"plausible alternatives (including {brk})."
            )
        else:
            rec = (
                f"Not sure, test this first: passes {n_pass}/{n_total} surviving alternatives "
                f"(weight {est_ok:.2f}; {brk} breaks it)."
            )
    elif evidence_quality == "inconclusive":
        should_abstain = False
        rec = f"Passes all {n_pass}/{n_total} checked alternatives, though test evidence was inconclusive."
    else:
        should_abstain = False
        rec = f"Passes all {n_pass}/{n_total} surviving explanations (verified on current branch)."

    return {
        "rung": int(rung),
        "start_tick": int(start_tick),
        "evaluated_source": evaluated_source,
        "evidence_quality": evidence_quality,
        "surprise_triggered": bool(surprise_triggered),
        "replay_mismatch": replay_mismatch,
        "mismatch_detail": mismatch_detail,
        "confidence_suppressed": bool(replay_mismatch),
        "native_replay": {
            "ok": bool(nom_ok),
            "loss": round(float(nom_loss), 6),
        },
        "model_disagreement": {
            "n_pass": n_pass,
            "n_total": n_total,
            "passing_weight": None if replay_mismatch else round(float(est_ok), 4),
            "all_pass": bool(n_pass == n_total and not replay_mismatch),
        },
        "est_success_prob": None if replay_mismatch else round(float(est_ok), 4),
        "est_expected_loss": round(float(est_loss), 4),
        "confidence_floor": float(confidence_floor),
        "should_abstain": should_abstain,
        "recommendation": rec,
        "breaking_assumption": breaking_assumption,
        "per_hypothesis": per_hyp,
    }


def plan_cautiously(
    m_fit: mj.MjModel,
    surviving: list[dict[str, Any]],
    task: dict,
    *,
    snapshot: np.ndarray | None = None,
    start_tick: int = 0,
    mode: str = "direct",
    kp: float = 42.0,
    kd: float = 9.0,
    rung: int = 2,
    surprise_triggered: bool = False,
    evidence_quality: str = "informative",
    seed: int = 3181,
    budget: int = 64,
    confidence_floor: float = 0.80,
) -> dict[str, Any]:
    """Multi-hypothesis cautious planner starting from the exact branch snapshot."""
    t0 = perf_counter()
    hyps = surviving[:6] if surviving else [{"id": "h_clean", "weight": 1.0, "fx": EffectSet()}]
    candidates: list[Any] = []

    w0_fx = hyps[0]["fx"]
    rec0, _ = _plan_single_model(m_fit, w0_fx, task, seed=seed, budget=budget, snapshot=snapshot, mode=mode, kp=kp, kd=kd)
    if rec0 is not None:
        candidates.append(rec0)

    for h in hyps[1:3]:
        if float(h.get("weight", 0.0)) >= 0.12:
            rec_i, _ = _plan_single_model(
                m_fit, h["fx"], task, seed=seed + 17, budget=max(32, budget // 2),
                snapshot=snapshot, mode=mode, kp=kp, kd=kd,
            )
            if rec_i is not None:
                candidates.append(rec_i)

    if not candidates and not w0_fx.is_empty:
        rec_c, _ = _plan_single_model(m_fit, EffectSet(), task, seed=seed, budget=budget, snapshot=snapshot, mode=mode, kp=kp, kd=kd)
        if rec_c is not None:
            candidates.append(rec_c)

    if not candidates:
        report = assess_plan_under_belief(
            m_fit, hyps, task, None, snapshot=snapshot, start_tick=start_tick,
            rung=rung, surprise_triggered=surprise_triggered, evidence_quality=evidence_quality,
            confidence_floor=confidence_floor,
        )
        report["recipe"] = None
        report["found_any_plan"] = False
        report["elapsed_ms"] = round((perf_counter() - t0) * 1000.0, 1)
        return report

    best_rec = None
    best_rep = None
    for rec in candidates:
        rep = assess_plan_under_belief(
            m_fit, hyps, task, rec, snapshot=snapshot, start_tick=start_tick,
            rung=rung, surprise_triggered=surprise_triggered, evidence_quality=evidence_quality,
            confidence_floor=confidence_floor,
        )
        if best_rep is None:
            best_rec, best_rep = rec, rep
        else:
            p_new = rep["est_success_prob"] or 0.0
            p_old = best_rep["est_success_prob"] or 0.0
            better_ok = p_new > p_old + 1e-6
            tie_ok = abs(p_new - p_old) <= 1e-6
            if better_ok or (tie_ok and rep["est_expected_loss"] < best_rep["est_expected_loss"]):
                best_rec, best_rep = rec, rep

    assert best_rep is not None
    best_rep["recipe"] = best_rec
    best_rep["found_any_plan"] = True
    best_rep["n_candidates_checked"] = len(candidates)
    best_rep["elapsed_ms"] = round((perf_counter() - t0) * 1000.0, 1)
    return best_rep


def _rollout_hypotheses_exact(
    m_fit: mj.MjModel,
    fxs: list[EffectSet],
    ticks: np.ndarray,
    u: np.ndarray,
    body_ids: np.ndarray,
    *,
    initial_state: dict[str, Any] | None = None,
    nthread: int = 8,
    rollout_pool: mj_rollout.Rollout | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out M hypotheses under the EXACT full-precision `(ticks, u)` from `initial_state`."""
    tracks, valid = _eval_candidates_under_hypotheses(
        m_fit, fxs, ticks, [u], body_ids,
        initial_state=initial_state, nthread=nthread, rollout_pool=rollout_pool,
    )
    return tracks[0], valid[0]


def _pick_informative_body(
    bodies: list[int],
    tracks: np.ndarray,  # (M, T, Nb, 3)
    valid: np.ndarray,   # (M,)
    requested_body: int | None = None,
) -> tuple[int, int, float, float]:
    """Pick the body that displays the largest between-hypothesis disagreement (or honor user choice).

    Returns `(body_id, local_idx, tracked_body_max_sep_m, all_bodies_max_sep_m)`.
    """
    ok_idx = np.where(valid)[0]
    if len(ok_idx) >= 2:
        ok_tr = tracks[ok_idx]  # (K, T, Nb, 3)
        # Max axis spread across hypotheses per body
        sep_per_body = np.max(np.ptp(ok_tr, axis=0), axis=(0, 2))  # (Nb,)
        all_max_sep = float(np.max(sep_per_body)) if len(sep_per_body) else 0.0
    else:
        sep_per_body = np.zeros(len(bodies), dtype=np.float64)
        all_max_sep = 0.0

    if requested_body is not None and int(requested_body) in bodies:
        loc = bodies.index(int(requested_body))
        return int(requested_body), loc, float(sep_per_body[loc]), all_max_sep

    if all_max_sep > 1e-5:
        loc = int(np.argmax(sep_per_body))
        return int(bodies[loc]), loc, float(sep_per_body[loc]), all_max_sep

    # Fallback: body with largest motion amplitude during the test rollout
    if len(ok_idx) >= 1:
        motion = np.max(np.ptp(tracks[ok_idx[0]], axis=0), axis=1)  # (Nb,)
        loc = int(np.argmax(motion))
        return int(bodies[loc]), loc, 0.0, all_max_sep
    return int(bodies[-1]), len(bodies) - 1, 0.0, all_max_sep


def analyze_model_recording(
    m_base: mj.MjModel,
    clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    sbi_model: Any = None,
    task: dict | None = None,
    recipe: Any = None,
    snapshot: np.ndarray | None = None,
    start_tick: int = 0,
    native_verdict: dict[str, Any] | None = None,
    sigma_obs: float = 0.002,
    selector: str = "new_ground",
    fit_physics: bool = False,
    track_body: int | None = None,
    initial_state: dict[str, list[float]] | None = None,
    seed: int = 20261222,
    device: str = "cpu",
    nthread: int = 8,
    rollout_pool: mj_rollout.Rollout | None = None,
) -> dict[str, Any]:
    """Analyze Clip 1 for ANY imported MuJoCo model, assign stable hypothesis IDs, and propose a test."""
    t0 = perf_counter()
    _, bodies = get_machine_parts(m_base)
    body_arr = np.asarray(bodies, dtype=np.int32)
    if len(body_arr) == 0:
        raise ValueError("This MuJoCo model has no dynamic bodies to track.")

    if fit_physics:
        m_fit, fit_info = fit_model_to_clips(
            m_base, clips, body_arr, sigma=sigma_obs, nthread=nthread, initial_state=initial_state
        )
    else:
        m_fit = copy(m_base)
        fit_info = {"fitted": False, "fit_ms": 0.0, "rms_before_mm": 0.0, "rms_after_mm": 0.0}

    own_pool = rollout_pool is None
    if own_pool:
        rollout_pool = mj_rollout.Rollout(nthread=nthread)
    try:
        # Gate B SBI encoder was trained on default start states, 18 ticks, and interval-constant commands.
        # Disable SBI cleanly (with explicit provenance) whenever those assumptions do not hold!
        is_default_start = _is_default_initial_state(m_fit, initial_state)
        interval_const = is_interval_constant_controls(clips[0][0], clips[0][1])
        use_sbi = None
        sbi_used = False
        sbi_disabled_reason: str | None = None
        if sbi_model is None:
            sbi_disabled_reason = "sbi_unavailable"
        elif not is_default_start:
            sbi_disabled_reason = "non_default_initial_state"
        elif len(clips[0][0]) != N_TICKS:
            sbi_disabled_reason = "non_standard_tick_count"
        elif not interval_const:
            sbi_disabled_reason = "subinterval_varying_controls"
        else:
            use_sbi = sbi_model
            sbi_used = True

        bel = build_belief_after_clips(
            use_sbi, m_fit, clips, sigma_obs,
            initial_state=initial_state,
            n_samples=32 if use_sbi is not None else 0,
            max_surviving=6, seed=seed, device=device, nthread=nthread, rollout_pool=rollout_pool,
        )
        surv_raw = []
        seen_ids: set[str] = set()
        for s in bel["surviving"][:6]:
            fx = s["fx"]
            hid = stable_hypothesis_id(fx)
            if hid in seen_ids:
                continue
            seen_ids.add(hid)
            entry = dict(s)
            entry["id"] = hid
            surv_raw.append(entry)

        ref = bel["ref"]
        best_rms = float(surv_raw[0]["rms"]) if surv_raw else float(bel["nothing_rms"])
        nothing_rms = float(bel["nothing_rms"])
        sig_eff = max(float(sigma_obs), 0.002)

        # Verify clean batched rollout agrees with serial native rollout before reporting hidden effects!
        serial_nom, ok_ser = simulate_fx_track(
            m_fit, EffectSet(), clips[0][0], clips[0][1], body_arr, initial_state=initial_state
        )
        batched_nom = bel.get("nothing_preds")[0] if bel.get("nothing_preds") else None
        if ok_ser and batched_nom is not None and batched_nom.shape == serial_nom.shape:
            nom_parity_err = float(np.max(np.abs(serial_nom - batched_nom)))
            if nom_parity_err > 1e-5:
                raise RuntimeError(
                    f"Clean batched and serial native rollouts disagreed by {nom_parity_err * 1000.0:.3f} mm; "
                    "aborting hidden-mechanism inference to prevent spurious discoveries."
                )

        # Shared Gate B clean-calibrated surprise test (ONE threshold = 8.699 everywhere!)
        surprise = SurpriseTest(threshold=GATE_B_CALIBRATED_THRESHOLD)
        best_preds = surv_raw[0].get("preds") if surv_raw else bel.get("nothing_preds")
        if best_preds is not None and len(best_preds) == len(clips):
            surp_res = surprise.test([c[2] for c in clips], list(best_preds), sig_eff)
            surprise_triggered = bool(surp_res["surprised"])
        else:
            surp_res = {"surprised": False, "score": 0.0, "threshold": GATE_B_CALIBRATED_THRESHOLD}
            surprise_triggered = False

        if surprise_triggered:
            rung = 3
            rung_label = "Rung 3 · Unmodeled surprise (cautious fallback)"
            evidence_quality = "surprise_rung3"
        else:
            rung = 2
            rung_label = "Rung 2 · Candidate hidden mechanisms (untested)"
            evidence_quality = "inconclusive" if len(surv_raw) > 1 else "informative"

        # Choose suggested revealing test action (FULL float64 precision!) from exact `initial_state`
        ticks_test = make_test_ticks(
            m_fit,
            duration_s=min(0.95, max(0.5, float(clips[0][0][-1] * m_fit.opt.timestep) * 1.15)),
            n_ticks=N_TICKS,
        )
        rng_sel = np.random.default_rng(seed + 42)
        if m_fit.nu > 0:
            if selector == "eig_cem" and len(surv_raw) >= 2:
                test_act = choose_action_eig_cem(
                    m_fit, surv_raw, ticks_test, ref, sigma_obs, rng_sel,
                    initial_state=initial_state, n_pop=12, n_rounds=2, nthread=nthread, rollout_pool=rollout_pool,
                )
            else:
                test_act = choose_action_new_ground(
                    m_fit, ticks_test, ref, rng_sel,
                    initial_state=initial_state, n_pop=16, n_rounds=2, nthread=nthread, rollout_pool=rollout_pool,
                )
            u_test = np.asarray(test_act["u"], dtype=np.float64)
        else:
            test_act = {"method": "passive", "elapsed_s": 0.0, "score": 0.0}
            u_test = np.zeros((len(ticks_test), 0), dtype=np.float64)

        # Roll out EVERY surviving hypothesis on the EXACT full-precision `(ticks_test, u_test)` from `initial_state`!
        fxs = [s["fx"] for s in surv_raw]
        tracks, valid = _rollout_hypotheses_exact(
            m_fit, fxs, ticks_test, u_test, body_arr,
            initial_state=initial_state,
            nthread=nthread, rollout_pool=rollout_pool,
        )
        tb_id, tb_local, tb_sep_m, all_sep_m = _pick_informative_body(bodies, tracks, valid, requested_body=track_body)
        tb_name = mj.mj_id2name(m_fit, mj.mjtObj.mjOBJ_BODY, tb_id) or f"body_{tb_id}"
        p0_all = _initial_body_positions(m_fit, body_arr, initial_state=initial_state)
        p0_tb = p0_all[tb_local]

        explanations = []
        for i, s in enumerate(surv_raw):
            label, detail = describe_effect_plain(s["fx"], m_fit)
            pts_mj = np.vstack([p0_tb[None, :], tracks[i, :, tb_local, :]]) if valid[i] else np.vstack([p0_tb[None, :], p0_tb[None, :]])
            pts_three = [[round(float(p[0]), 4), round(float(p[2]), 4), round(-float(p[1]), 4)] for p in pts_mj]
            color = PALETTE[i % len(PALETTE)]
            s["color"] = color
            s["label"] = label
            s["detail"] = detail
            explanations.append({
                "id": s["id"],
                "label": label,
                "detail": detail,
                "color": color,
                "prob": round(float(s["weight"]), 4),
                "rms_mm": round(float(s["rms"]) * 1000.0, 2),
                "ruled_out": False,
                "path_mj": [[round(float(c), 4) for c in p] for p in pts_mj],
                "path_three": pts_three,
            })

        plan_report = None
        if task is not None and recipe is not None:
            plan_report = assess_plan_under_belief(
                m_fit, surv_raw, task, recipe,
                snapshot=snapshot, start_tick=start_tick, native_verdict=native_verdict,
                rung=rung, surprise_triggered=surprise_triggered, evidence_quality=evidence_quality,
            )

        body_choices = [
            {"id": int(b), "name": mj.mj_id2name(m_fit, mj.mjtObj.mjOBJ_BODY, int(b)) or f"body_{b}"}
            for b in bodies
        ]

        return {
            "rung": rung,
            "rung_label": rung_label,
            "evidence_quality": evidence_quality,
            "surprise": {
                "triggered": surprise_triggered,
                "score": round(float(surp_res.get("score", 0.0)), 3),
                "threshold": round(float(surp_res.get("threshold", GATE_B_CALIBRATED_THRESHOLD)), 3),
                "best_rms_mm": round(best_rms * 1000.0, 2),
                "nothing_rms_mm": round(nothing_rms * 1000.0, 2),
            },
            "fit": fit_info,
            "tracked_body": {
                "id": tb_id,
                "name": tb_name,
                "max_sep_m": round(tb_sep_m, 5),
                "all_bodies_max_sep_m": round(all_sep_m, 5),
            },
            "available_bodies": body_choices,
            "explanations": explanations,
            "test_action": {
                "method": test_act["method"],
                "ticks": [int(t) for t in ticks_test.tolist()],
                "u": u_test.tolist(),  # FULL float64 precision!
                "duration_s": round(float(ticks_test[-1] * m_fit.opt.timestep), 4),
                "choose_ms": round(float(test_act["elapsed_s"]) * 1000.0, 1),
            },
            "sbi_used": sbi_used,
            "sbi_disabled_reason": sbi_disabled_reason,
            "plan_confidence": plan_report,
            "m_fit": m_fit,
            "surviving_raw": surv_raw,
            "tracks_proposed": tracks,
            "valid_proposed": valid,
            "tracks_current": tracks,
            "valid_current": valid,
            "observed_current": None,
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 1),
        }
    finally:
        if own_pool:
            rollout_pool.close()


def evaluate_test_clip_against_hypotheses(
    m_fit: mj.MjModel,
    original_hyps: list[dict[str, Any]],
    clip1: tuple[np.ndarray, np.ndarray, np.ndarray],
    clip2: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    sigma_obs: float = 0.002,
    track_body: int | None = None,
    initial_state: dict[str, list[float]] | None = None,
    sbi_model: Any = None,
    task: dict | None = None,
    recipe: Any = None,
    snapshot: np.ndarray | None = None,
    start_tick: int = 0,
    native_verdict: dict[str, Any] | None = None,
    device: str = "cpu",
    nthread: int = 8,
) -> dict[str, Any]:
    """Compare observed Clip 2 against the ORIGINAL hypotheses simulated on Clip 2's EXACT action!

    Guarantees:
      1. Stable hypothesis IDs & labels from Clip 1 are preserved (never overwritten by rank!).
      2. Predicted trajectories (`path_mj`) and `observed_path_mj` come from the EXACT same `(ticks_2, u_2)`.
      3. If Clip 2 does not separate hypotheses above `3 * sigma_eff` (e.g., an uninformative test where
         dormant effects did not activate), marks `verdict = "inconclusive"` and preserves dormant
         hypotheses instead of falsely promoting `Nothing hidden` to 100%!
      4. Uses the single shared Gate B clean-calibrated `SurpriseTest` threshold (`8.699`).
    """
    t0 = perf_counter()
    _, bodies = get_machine_parts(m_fit)
    body_arr = np.asarray(bodies, dtype=np.int32)
    tk2, u2, obs2 = clip2
    sig_eff = max(float(sigma_obs), 0.002)
    sep_threshold = 3.0 * sig_eff

    fxs = [h["fx"] for h in original_hyps]
    with mj_rollout.Rollout(nthread=nthread) as pool:
        is_default_start = _is_default_initial_state(m_fit, initial_state)
        tracks2, valid2 = _rollout_hypotheses_exact(
            m_fit, fxs, tk2, u2, body_arr,
            initial_state=initial_state,
            nthread=nthread, rollout_pool=pool,
        )

        # Compute per-hypothesis RMS on Clip 2 and between-hypothesis separation on Clip 2!
        rms2 = np.full(len(fxs), float("inf"), dtype=np.float64)
        for i in range(len(fxs)):
            if valid2[i]:
                rms2[i] = float(np.sqrt(np.mean((tracks2[i] - obs2) ** 2)))

        tb_id, tb_local, tb_sep_m, all_sep_m = _pick_informative_body(bodies, tracks2, valid2, requested_body=track_body)
        tb_name = mj.mj_id2name(m_fit, mj.mjtObj.mjOBJ_BODY, tb_id) or f"body_{tb_id}"
        p0_all = _initial_body_positions(m_fit, body_arr, initial_state=initial_state)
        p0_tb = p0_all[tb_local]

        best_rms2 = float(np.min(rms2)) if len(rms2) else float("inf")
        rel_tol = max(best_rms2 * 1.6 + 2.0 * sig_eff, 3.0 * sig_eff)
        abs_contradict_tol = max(6.0 * sig_eff, 0.02)

        # A hypothesis is ruled out if Clip 2 clearly contradicts it (either far worse than best match OR > 6*sigma & > 20mm!)
        ruled_flags = [
            bool((not valid2[i]) or (rms2[i] > rel_tol) or (rms2[i] > abs_contradict_tol))
            for i in range(len(fxs))
        ]
        n_ruled_out = sum(1 for r in ruled_flags if r)
        n_consistent = len(fxs) - n_ruled_out

        # Check if Clip 2 actually observed a mechanism that broke `Nothing hidden`
        nothing_idx = next((i for i, fx in enumerate(fxs) if fx.is_empty), None)
        nothing_rms2 = float(rms2[nothing_idx]) if nothing_idx is not None else float("inf")
        nothing_contradicted = bool(nothing_idx is not None and ruled_flags[nothing_idx])

        # Inconclusive whenever the executed test did NOT separate hypotheses above noise AND clean physics wasn't contradicted!
        is_inconclusive = bool(
            (all_sep_m < sep_threshold and not nothing_contradicted)
            or (len(fxs) > 1 and n_ruled_out == 0 and not nothing_contradicted)
        )

        # Update weights honestly WITHOUT BIC-crushing unseparated dormant hypotheses!
        updated_hyps: list[dict[str, Any]] = []
        if is_inconclusive:
            raw_w = np.array([
                0.0 if ruled_flags[i] else max(float(original_hyps[i].get("weight", 1.0 / len(fxs))), 1e-4)
                for i in range(len(fxs))
            ], dtype=np.float64)
            w_post = raw_w / max(float(raw_w.sum()), 1e-12)
        elif n_consistent > 0:
            sig_lik = max(sig_eff * 2.0, 0.005, 0.5 * best_rms2)
            lps = np.array([
                -1e9 if ruled_flags[i] else (-0.5 * 10.0 * ((rms2[i] / sig_lik) ** 2))
                for i in range(len(fxs))
            ], dtype=np.float64)
            w_raw = np.exp(np.clip(lps - float(np.max(lps)), -50.0, 0.0))
            for i in range(len(fxs)):
                if ruled_flags[i]:
                    w_raw[i] = 0.0
            w_post = w_raw / max(float(w_raw.sum()), 1e-12)
        else:
            # All initial hypotheses contradicted by Clip 2! Weights will be assigned after refined discovery / Rung 3 check.
            w_post = np.zeros(len(fxs), dtype=np.float64)

        for i, h in enumerate(original_hyps):
            entry = dict(h)
            entry["weight"] = float(w_post[i])
            entry["rms_clip2"] = float(rms2[i])
            entry["ruled_out"] = bool(ruled_flags[i] or (not is_inconclusive and n_consistent > 0 and float(w_post[i]) < 0.02))
            updated_hyps.append(entry)

        # If Clip 2 contradicted `Nothing hidden` AND none of the original dormant guesses explained it tightly,
        # run refinement (+ SBI when valid) on [clip1, clip2] to propose a newly discovered explanation with its OWN new ID!
        discovered_extra = None
        sbi_used = False
        sbi_disabled_reason: str | None = "not_needed"
        if (not is_inconclusive) and nothing_contradicted and best_rms2 > 3.0 * sig_eff:
            both_interval_const = (
                is_interval_constant_controls(clip1[0], clip1[1])
                and is_interval_constant_controls(tk2, u2)
            )
            use_sbi = None
            if sbi_model is None:
                sbi_disabled_reason = "sbi_unavailable"
            elif not is_default_start:
                sbi_disabled_reason = "non_default_initial_state"
            elif len(clip1[0]) != N_TICKS or len(tk2) != N_TICKS:
                sbi_disabled_reason = "non_standard_tick_count"
            elif not both_interval_const:
                sbi_disabled_reason = "subinterval_varying_controls"
            else:
                use_sbi = sbi_model
                sbi_used = True
                sbi_disabled_reason = None

            bel_both = build_belief_after_clips(
                use_sbi, m_fit, [clip1, clip2], sigma_obs,
                initial_state=initial_state,
                n_samples=32 if use_sbi is not None else 0,
                max_surviving=4, seed=20261223, device=device, nthread=nthread, rollout_pool=pool,
            )
            if bel_both["surviving"]:
                cand_top = bel_both["surviving"][0]
                cand_fx = cand_top["fx"]
                cand_id = stable_hypothesis_id(cand_fx)
                if (not cand_fx.is_empty) and cand_id not in {h["id"] for h in updated_hyps}:
                    tr_c, ok_c = simulate_fx_track(m_fit, cand_fx, tk2, u2, body_arr, initial_state=initial_state)
                    if ok_c:
                        r_c = float(np.sqrt(np.mean((tr_c - obs2) ** 2)))
                        if r_c < best_rms2 * 0.75 or n_consistent == 0:
                            lbl, det = describe_effect_plain(cand_fx, m_fit)
                            discovered_extra = {
                                "id": cand_id,
                                "fx": cand_fx,
                                "label": lbl,
                                "detail": det,
                                "color": "#059669",
                                "rms_clip2": r_c,
                                "track2": tr_c,
                            }
                            best_rms2 = min(best_rms2, r_c)

        if discovered_extra is not None:
            for h in updated_hyps:
                if h["ruled_out"]:
                    h["weight"] = 0.0
                else:
                    h["weight"] *= 0.15
            new_h = {
                "id": discovered_extra["id"],
                "fx": discovered_extra["fx"],
                "label": discovered_extra["label"],
                "detail": discovered_extra["detail"],
                "color": discovered_extra["color"],
                "weight": 0.85 if n_consistent > 0 else 1.0,
                "rms_clip2": discovered_extra["rms_clip2"],
                "ruled_out": False,
                "newly_discovered": True,
            }
            updated_hyps.append(new_h)
            sw = sum(h["weight"] for h in updated_hyps)
            for h in updated_hyps:
                h["weight"] /= max(sw, 1e-12)
            tracks2 = np.concatenate([tracks2, discovered_extra["track2"][None, ...]], axis=0)
            valid2 = np.concatenate([valid2, np.array([True])], axis=0)

        # Pick best surviving hypothesis (or lowest-RMS hypothesis if all were contradicted)
        if any(h["weight"] > 0 for h in updated_hyps):
            best_h = max(updated_hyps, key=lambda h: h["weight"])
        else:
            best_h = min(updated_hyps, key=lambda h: h["rms_clip2"])
        tr1_best, _ = simulate_fx_track(m_fit, best_h["fx"], clip1[0], clip1[1], body_arr, initial_state=initial_state)
        best_h_idx = updated_hyps.index(best_h)
        tr2_best = tracks2[best_h_idx]
        surprise = SurpriseTest(threshold=GATE_B_CALIBRATED_THRESHOLD)
        surp_res = surprise.test([clip1[2], obs2], [tr1_best, tr2_best], sig_eff)
        surprise_triggered = bool(surp_res["surprised"])

        n_surviving_now = sum(1 for h in updated_hyps if not h["ruled_out"])
        if surprise_triggered or n_surviving_now == 0:
            rung = 3
            rung_label = "Rung 3 · Unmodeled surprise (cautious fallback)"
            evidence_quality = "surprise_rung3"
            verdict = "surprise_rung3"
            verdict_message = (
                f"Surprise triggered (score {surp_res['score']:.2f} vs threshold {surp_res['threshold']:.2f}): "
                "neither clean physics nor candidate laws explain Clip 2."
            )
        elif is_inconclusive:
            rung = 2
            rung_label = "Rung 2 · Inconclusive test (dormant effects remain possible)"
            evidence_quality = "inconclusive"
            verdict = "inconclusive"
            verdict_message = (
                f"Inconclusive test: max separation across bodies was {all_sep_m * 1000.0:.2f} mm "
                f"(below {sep_threshold * 1000.0:.2f} mm threshold). Competing explanations could not be distinguished."
            )
        elif best_h["fx"].is_empty and n_surviving_now == 1:
            rung = 1
            rung_label = "Rung 1 · Clean physics supported (tested alternatives ruled out)"
            evidence_quality = "informative"
            verdict = "clean_supported"
            verdict_message = (
                f"Informative test (max separation {all_sep_m * 1000.0:.2f} mm): ruled out "
                f"{sum(1 for h in updated_hyps if h['ruled_out'])} alternative explanations."
            )
        elif best_h["fx"].is_empty:
            rung = 2
            rung_label = "Rung 2 · Partially resolved (some alternatives still untested)"
            evidence_quality = "informative"
            verdict = "partially_resolved"
            verdict_message = (
                f"Ruled out {sum(1 for h in updated_hyps if h['ruled_out'])} alternatives "
                f"(max separation {all_sep_m * 1000.0:.2f} mm); {n_surviving_now - 1} untested-direction hypotheses remain plausible."
            )
        else:
            rung = 2
            rung_label = "Rung 2 · Hidden mechanism supported"
            evidence_quality = "informative"
            verdict = "mechanism_supported"
            verdict_message = (
                f"Informative test (max separation {all_sep_m * 1000.0:.2f} mm): "
                f"{best_h['label']} best matches Clip 2 ({best_h['rms_clip2'] * 1000.0:.2f} mm RMS)."
            )

        # Build output explanation cards preserving EXACT stable IDs & predicted paths for THIS executed Clip 2!
        explanations_out = []
        for i, h in enumerate(updated_hyps):
            pts_mj = np.vstack([p0_tb[None, :], tracks2[i, :, tb_local, :]]) if valid2[i] else np.vstack([p0_tb[None, :], p0_tb[None, :]])
            pts_three = [[round(float(p[0]), 4), round(float(p[2]), 4), round(-float(p[1]), 4)] for p in pts_mj]
            explanations_out.append({
                "id": h["id"],
                "label": h["label"],
                "detail": h["detail"],
                "color": h.get("color", PALETTE[i % len(PALETTE)]),
                "prob": round(float(h["weight"]), 4),
                "rms_clip2_mm": round(float(h["rms_clip2"]) * 1000.0, 2) if np.isfinite(h["rms_clip2"]) else None,
                "ruled_out": bool(h["ruled_out"]),
                "newly_discovered": bool(h.get("newly_discovered", False)),
                "path_mj": [[round(float(c), 4) for c in p] for p in pts_mj],
                "path_three": pts_three,
            })

        obs_pts_mj = np.vstack([p0_tb[None, :], obs2[:, tb_local, :]])
        plan_report = None
        if task is not None and recipe is not None:
            plan_report = assess_plan_under_belief(
                m_fit, updated_hyps, task, recipe,
                snapshot=snapshot, start_tick=start_tick, native_verdict=native_verdict,
                rung=rung, surprise_triggered=surprise_triggered, evidence_quality=evidence_quality,
            )

        body_choices = [
            {"id": int(b), "name": mj.mj_id2name(m_fit, mj.mjtObj.mjOBJ_BODY, int(b)) or f"body_{b}"}
            for b in bodies
        ]

        return {
            "rung": rung,
            "rung_label": rung_label,
            "verdict": verdict,
            "verdict_message": verdict_message,
            "inconclusive": is_inconclusive,
            "evidence_quality": evidence_quality,
            "n_clips": 2,
            "max_clips_reached": True,
            "sbi_used": sbi_used,
            "sbi_disabled_reason": sbi_disabled_reason,
            "executed_test_action": {
                "ticks": [int(t) for t in tk2.tolist()],
                "u": u2.tolist(),  # EXACT executed controls matching `path_mj` and `observed_path_mj`!
                "duration_s": round(float(tk2[-1] * m_fit.opt.timestep), 4),
            },
            "tracked_body": {
                "id": tb_id,
                "name": tb_name,
                "max_sep_m": round(tb_sep_m, 5),
                "all_bodies_max_sep_m": round(all_sep_m, 5),
            },
            "available_bodies": body_choices,
            "surprise": {
                "triggered": surprise_triggered,
                "score": round(float(surp_res["score"]), 3),
                "threshold": round(float(surp_res["threshold"]), 3),
            },
            "explanations": explanations_out,
            "n_ruled_out": sum(1 for e in explanations_out if e["ruled_out"]),
            "observed_path_mj": [[round(float(c), 4) for c in p] for p in obs_pts_mj],
            "plan_confidence": plan_report,
            "surviving_raw": updated_hyps,
            "tracks_current": tracks2,
            "valid_current": valid2,
            "observed_current": obs2,
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 1),
        }


def project_hidden_for_body(
    m_fit: mj.MjModel,
    hidden_state: dict[str, Any],
    track_body: int | None = None,
) -> dict[str, Any]:
    """Re-project an existing 1- or 2-clip hidden analysis onto a different tracked body without re-running inference.

    Preserves clip count, clip digests, evidence_id, hypothesis IDs, weights, ruled-out flags, and verdict.
    """
    _, bodies = get_machine_parts(m_fit)
    body_arr = np.asarray(bodies, dtype=np.int32)
    tracks = hidden_state["tracks_current"]
    valid = hidden_state["valid_current"]
    obs_cur = hidden_state.get("observed_current")
    init_st = hidden_state.get("initial_state")
    base_resp = hidden_state["last_response"]

    tb_id, tb_local, tb_sep_m, all_sep_m = _pick_informative_body(bodies, tracks, valid, requested_body=track_body)
    tb_name = mj.mj_id2name(m_fit, mj.mjtObj.mjOBJ_BODY, tb_id) or f"body_{tb_id}"
    p0_all = _initial_body_positions(m_fit, body_arr, initial_state=init_st)
    p0_tb = p0_all[tb_local]

    explanations_new = []
    for i, e in enumerate(base_resp["explanations"]):
        e_copy = dict(e)
        pts_mj = (
            np.vstack([p0_tb[None, :], tracks[i, :, tb_local, :]])
            if (i < len(valid) and valid[i])
            else np.vstack([p0_tb[None, :], p0_tb[None, :]])
        )
        e_copy["path_mj"] = [[round(float(c), 4) for c in p] for p in pts_mj]
        e_copy["path_three"] = [[round(float(p[0]), 4), round(float(p[2]), 4), round(-float(p[1]), 4)] for p in pts_mj]
        explanations_new.append(e_copy)

    out = dict(base_resp)
    out["tracked_body"] = {
        "id": tb_id,
        "name": tb_name,
        "max_sep_m": round(tb_sep_m, 5),
        "all_bodies_max_sep_m": round(all_sep_m, 5),
    }
    out["explanations"] = explanations_new
    if obs_cur is not None:
        obs_pts_mj = np.vstack([p0_tb[None, :], obs_cur[:, tb_local, :]])
        out["observed_path_mj"] = [[round(float(c), 4) for c in p] for p in obs_pts_mj]
    return out
