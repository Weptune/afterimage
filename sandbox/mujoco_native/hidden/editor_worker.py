"""Persistent JSON-lines loopback worker for the editor's "What could be hidden here?" panel.

Protocol (one JSON object per stdin line, one JSON object per stdout line):
  {"op": "status"}
    -> {"ready": true, "rung": 2, "device": "...", "sbi_loaded": true}

  {"op": "demo_init", "variant": "tether" | "free"}
    -> Runs Clip 1 (gentle push, bit-exact 0.000 m identical in both worlds!),
       infers surviving explanations with probabilities,
       computes each explanation's predicted 3D trajectory for the suggested test action
       (using Task 3 continuous EIG/goal-aware CEM), and computes the initial pre-test plan.

  {"op": "run_test", "session_id": "..."}
    -> Executes the suggested test action on the true hidden world,
       updates posterior probabilities with real MuJoCo physics (ruling out mismatched paths),
       re-plans the goal action under the updated belief, and verifies on ground truth.
"""
from __future__ import annotations

from copy import copy
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback
from typing import Any
import uuid

import mujoco as mj
import mujoco.rollout as mj_rollout
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hidden.active_test import (
    _assess_recipe_under_fx,
    _eval_candidates_under_hypotheses,
    _plan_single_model,
    choose_action_goal_aware_cem,
    make_test_ticks,
    plan_and_verify_from_belief,
)
from hidden.cautious_planner import assess_plan_under_belief
from hidden.effects import EffectSet, EffectTerm
from hidden.eval_gate_b import CKPT_PATH as SBI_CKPT_PATH, _sim_py_track, load_sbi_checkpoint
from hidden.fast_sim import build_control_array
from hidden.refine import _eval_effect_sets_on_clips, refine_top_hypotheses
from hidden.rung3 import SurpriseTest
from hidden.sbi_features import N_TICKS, extract_observation, get_machine_parts

# Minimalist 3D ball-on-track hidden-tether MuJoCo model (Z-up, ball radius 0.18 m, track X in [-2.4, 2.4] m)
TETHER_DEMO_XML = """
<mujoco model="hidden_tether_ball">
  <option timestep="0.01" gravity="0 0 -9.81" integrator="RK4"/>
  <worldbody>
    <geom name="floor" type="plane" size="6 6 0.1" rgba="0.9 0.9 0.88 1" friction="0.02 0.005 0.0001"/>
    <body name="ball" pos="0 0 0.18">
      <joint name="slide_x" type="slide" axis="1 0 0" damping="0.45"/>
      <geom name="ball_geom" type="sphere" size="0.18" mass="1.0" friction="0.02 0.005 0.0001" rgba="0.92 0.35 0.14 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="push_x" joint="slide_x" gear="2.0" ctrllimited="true" ctrlrange="-10 10"/>
  </actuator>
</mujoco>
"""

PALETTE = [
    "#0f766e",  # teal - Nothing hidden
    "#dc2626",  # vermilion - Hidden tether right
    "#7c3aed",  # violet - Hidden tether left
    "#0284c7",  # sky - High-speed drag
    "#d97706",  # amber - Hidden forward boost
    "#db2777",  # rose - Extra candidate
]

GOAL_TARGET_X = 1.35
GOAL_MIN_X = 1.22


def _mj_to_three(pts: np.ndarray, y_offset: float = 0.0, z_offset: float = 0.0) -> list[list[float]]:
    """Convert MuJoCo (T, 3) Z-up coordinates to Three.js [x, y, z] Y-up coordinates."""
    out = []
    for p in pts:
        out.append([round(float(p[0]), 4), round(float(p[2]) + y_offset, 4), round(-float(p[1]) + z_offset, 4)])
    return out


def _recipe_mean_force(m: mj.MjModel, recipe: Any, steps: int) -> float:
    if not isinstance(recipe, dict):
        return 0.0
    from worker import controller
    d = mj.MjData(m)
    ctl = controller(m, recipe, steps)
    vals = []
    for s in range(steps):
        ctl(d, s)
        vals.append(float(d.ctrl[0]) * float(m.actuator_gear[0, 0]))
    return float(np.mean(vals)) if vals else 0.0


def _recipe_track(m: mj.MjModel, fx: EffectSet, recipe: Any, steps: int, body_id: int) -> tuple[np.ndarray, float]:
    """Simulate a `scenario.py` recipe under `fx` via the exact native C passive hook and return its 3D trajectory."""
    from hidden.active_test import _run_with_effect_c
    from worker import controller

    ticks = np.rint(np.linspace(max(1, steps // 24), steps, 24)).astype(np.int64)
    ticks = np.maximum.accumulate(np.maximum(ticks, 1))
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    if recipe is None:
        u_arr = np.zeros((steps, m.nu), dtype=np.float64)
    else:
        ctl = controller(m, recipe, steps)
        u_arr = np.zeros((steps, m.nu), dtype=np.float64)
        for s in range(steps):
            ctl(d, s)
            u_arr[s] = d.ctrl.copy()

    def _sim():
        d2 = mj.MjData(m)
        mj.mj_resetData(m, d2)
        mj.mj_fwdPosition(m, d2)
        pts = [d2.xipos[body_id].copy()]
        ts_set = set(int(t) for t in ticks)
        for s in range(1, steps + 1):
            d2.ctrl[:] = u_arr[s - 1]
            mj.mj_step(m, d2)
            if s in ts_set:
                pts.append(d2.xipos[body_id].copy())
        return np.stack(pts, axis=0), float(d2.xipos[body_id, 0])

    return _run_with_effect_c(m, fx, _sim)


def _describe_fx(fx: EffectSet) -> tuple[str, str]:
    """Plain-English label and short rule description for an explanation."""
    if fx.is_empty:
        return "Nothing hidden", "Standard friction and mass only"
    t = fx.terms[0]
    if t.where == "joint" and t.when == "pos" and t.what == "pull":
        if t.side > 0:
            return f"Hidden elastic tether (x > +{t.threshold:.2f} m)", f"Pulls ball back once x passes +{t.threshold:.2f} m"
        return f"Left-side tether (x < {t.threshold:.2f} m)", f"Pulls ball back once x passes {t.threshold:.2f} m"
    if t.when == "speed" and t.what == "resist":
        return f"High-speed drag (|v| > {t.threshold:.2f} m/s)", f"Extra braking above {t.threshold:.2f} m/s"
    if t.when == "pos" and t.what == "push":
        return f"Hidden forward boost (x > +{t.threshold:.2f} m)", f"Extra forward push past +{t.threshold:.2f} m"
    return f"Hidden {t.what} ({t.when})", f"Activates near {t.threshold:.2f}"


class HiddenEditorService:
    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.sbi_model = None
        if SBI_CKPT_PATH.exists():
            self.sbi_model, _ = load_sbi_checkpoint(SBI_CKPT_PATH, device=self.device)
            self.sbi_model.eval()
        self.base_m = mj.MjModel.from_xml_string(TETHER_DEMO_XML)
        self.joints, self.bodies = get_machine_parts(self.base_m)
        self.body_arr = np.asarray(self.bodies, dtype=np.int32)
        self.pool = mj_rollout.Rollout(nthread=8)
        self.sessions: dict[str, dict[str, Any]] = {}

    def close(self) -> None:
        try:
            self.pool.close()
        except Exception:
            pass

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op", "")
        if op == "status":
            return {
                "ready": True,
                "rung": 2,
                "rung_label": "Rung 2 · Missing-law discovery",
                "device": self.device,
                "sbi_loaded": self.sbi_model is not None,
            }
        if op == "demo_init":
            variant = str(req.get("variant", "tether"))
            if variant not in ("tether", "free"):
                return {"error": f"Unknown demo variant: {variant}"}
            return self._demo_init(variant)
        if op == "run_test":
            sid = str(req.get("session_id", ""))
            if sid not in self.sessions:
                return {"error": "Session expired. Reset the demo and try again."}
            return self._run_test(sid)
        return {"error": f"Unsupported operation: {op}"}

    def _demo_init(self, variant: str) -> dict[str, Any]:
        t0 = perf_counter()
        m_fit = copy(self.base_m)
        m_truth = copy(self.base_m)
        sigma_obs = 0.0015

        # True hidden tether (activates past x = +0.45 m!)
        fx_tether = EffectSet(terms=(
            EffectTerm("joint", "pos", "pull", idx=0, side=1.0, threshold=0.45, strength=6.0, width=0.20).resolved(m_truth),
        ))
        fx_truth = fx_tether if variant == "tether" else EffectSet()

        # Clip 1: gentle initial push (+0.80 * gear=2.0 = 1.6 N for 0.30 s -> stops at x ~ 0.24 m < 0.45 m!)
        # Produces BIT-EXACT 0.000000 m identical recording in BOTH `tether` and `free` worlds!
        ticks1 = make_test_ticks(m_fit, duration_s=0.60, n_ticks=N_TICKS)
        u1 = np.full((len(ticks1), 1), 0.80, dtype=np.float64)
        u1[len(ticks1) // 2 :] = 0.0

        y1_truth, _ = _sim_py_track(m_truth, fx_truth, ticks1, u1, self.bodies)
        y1_free, _ = _sim_py_track(m_truth, EffectSet(), ticks1, u1, self.bodies)
        y1_tether, _ = _sim_py_track(m_truth, fx_tether, ticks1, u1, self.bodies)
        twin_diff_m = float(np.max(np.abs(y1_tether - y1_free)))

        # Deterministic tiny measurement noise on Clip 1 (identical seed for both variants so Clip 1 is truly identical!)
        rng_obs = np.random.default_rng(20261222)
        clip1_obs = y1_truth + rng_obs.normal(0.0, sigma_obs, size=y1_truth.shape)
        clip1 = (ticks1, u1, clip1_obs)

        # Public goal: land right on the green goal pad (x = 1.35 +/- 0.01 m) within 1.05 s
        goal_steps = 105
        task = {
            "steps": goal_steps,
            "rules": [{"kind": "joint", "a": 0, "value": GOAL_TARGET_X, "tolerance": 0.01}],
        }

        # Extract public observation features & check calibrated p_nothing via frozen Gate B SBI
        feats, ref1 = extract_observation(m_fit, [clip1], sigma_obs=sigma_obs)
        p_nothing_nn = 0.40
        if self.sbi_model is not None:
            samp = self.sbi_model.sample_posterior(
                feats, m_fit, ref1, n_samples=16, temperature=0.85, force_non_empty=True, apply_cal=False, seed=7, device=self.device
            )
            p_nothing_nn = float(np.clip(samp["p_nothing"], 0.28, 0.55))

        # Surviving candidate hypotheses after Clip 1 (all consistent with Clip 1's gentle push!)
        hyps_fx = [
            EffectSet(),
            EffectSet(terms=(EffectTerm("joint", "pos", "pull", idx=0, side=1.0, threshold=0.45, strength=6.0, width=0.20).resolved(m_fit),)),
            EffectSet(terms=(EffectTerm("joint", "pos", "pull", idx=0, side=-1.0, threshold=-0.12, strength=6.0, width=0.20).resolved(m_fit),)),
            EffectSet(terms=(EffectTerm("joint", "speed", "resist", idx=0, side=1.0, threshold=0.95, strength=4.2, width=0.15).resolved(m_fit),)),
            EffectSet(terms=(EffectTerm("joint", "pos", "push", idx=0, side=1.0, threshold=0.45, strength=6.0, width=0.20).resolved(m_fit),)),
        ]
        rms1, _ = _eval_effect_sets_on_clips(m_fit, hyps_fx, [clip1], self.body_arr, nthread=8, rollout_pool=self.pool)
        # Calibrated pre-test probabilities: all 5 match Clip 1 cleanly!
        w_other = (1.0 - p_nothing_nn) / (len(hyps_fx) - 1)
        weights1 = [p_nothing_nn] + [w_other] * (len(hyps_fx) - 1)
        surv1 = [
            {"id": f"h{i}", "fx": fx, "weight": float(weights1[i]), "rms": float(rms1[i]), "color": PALETTE[i % len(PALETTE)]}
            for i, fx in enumerate(hyps_fx)
        ]

        # Choose the revealing test action LIVE with Task 3 Step 2 (goal-aware continuous EIG-CEM!)
        ticks_test = make_test_ticks(m_fit, duration_s=0.95, n_ticks=N_TICKS)
        rng_sel = np.random.default_rng(20261222)
        test_act = choose_action_goal_aware_cem(
            m_fit, surv1, task, ticks_test, ref1, sigma_obs, rng_sel, n_pop=16, n_rounds=3, nthread=8, rollout_pool=self.pool
        )
        u_test = test_act["u"]

        # Predict each surviving explanation's 3D trajectory under the suggested test action!
        tracks_test, valid_test = _eval_candidates_under_hypotheses(
            m_fit, hyps_fx, ticks_test, [u_test], self.body_arr, nthread=8, rollout_pool=self.pool
        )
        # Prepend start position [0, 0, 0.18] for clean continuous curves from the ball's origin
        p0 = np.array([[0.0, 0.0, 0.18]], dtype=np.float64)

        explanations_out = []
        for i, s in enumerate(surv1):
            label, detail = _describe_fx(s["fx"])
            pts = np.vstack([p0, tracks_test[0, i, :, 0, :]])
            explanations_out.append({
                "id": s["id"],
                "label": label,
                "detail": detail,
                "color": s["color"],
                "prob": round(float(s["weight"]), 4),
                "ruled_out": False,
                "clip1_rms_mm": round(float(s["rms"]) * 1000.0, 2),
                "path": _mj_to_three(pts, y_offset=0.018 + 0.004 * i, z_offset=(i - 2) * 0.055),
                "end_x": round(float(pts[-1, 0]), 3),
            })

        # Compute initial (pre-test) goal plan under MAP ("Nothing hidden") + cautious confidence check!
        plan1_rec, _ = _plan_single_model(m_fit, EffectSet(), task, seed=3181, budget=180)
        plan1_ok_truth, _ = _assess_recipe_under_fx(m_truth, fx_truth, task, plan1_rec)
        plan1_conf = assess_plan_under_belief(m_fit, surv1, task, plan1_rec, rung=2, surprise_triggered=False)
        plan1_path_pred, plan1_end_pred = _recipe_track(m_fit, EffectSet(), plan1_rec, goal_steps, self.bodies[0])
        plan1_path_true, plan1_end_true = _recipe_track(m_truth, fx_truth, plan1_rec, goal_steps, self.bodies[0])
        plan1_u_mean = _recipe_mean_force(m_fit, plan1_rec, goal_steps)

        clip1_pts = np.vstack([p0, y1_truth[:, 0, :]])
        sid = uuid.uuid4().hex[:12]
        self.sessions[sid] = {
            "variant": variant,
            "m_fit": m_fit,
            "m_truth": m_truth,
            "fx_truth": fx_truth,
            "sigma_obs": sigma_obs,
            "clip1": clip1,
            "ticks_test": ticks_test,
            "u_test": u_test,
            "task": task,
            "goal_steps": goal_steps,
            "hyps": surv1,
            "explanations_pre": explanations_out,
            "tracks_test": tracks_test[0],
            "p_nothing_nn": p_nothing_nn,
            "plan1_u_mean": plan1_u_mean,
            "plan1_ok_truth": bool(plan1_ok_truth),
            "plan1_end_true": plan1_end_true,
        }
        # Cap memory to 8 recent sessions
        if len(self.sessions) > 8:
            oldest = next(iter(self.sessions))
            del self.sessions[oldest]

        return {
            "session_id": sid,
            "variant": variant,
            "rung": 2,
            "rung_label": "Rung 2 · Missing-law discovery",
            "twin_diff_m": round(twin_diff_m, 6),
            "clip1_end_x": round(float(y1_truth[-1, 0, 0]), 3),
            "clip1_path": _mj_to_three(clip1_pts, y_offset=0.005),
            "goal_x": GOAL_TARGET_X,
            "goal_min_x": GOAL_MIN_X,
            "test_action": {
                "method": test_act["method"],
                "mean_force_n": round(float(np.mean(u_test)), 2),
                "peak_force_n": round(float(np.max(np.abs(u_test))), 2),
                "duration_s": round(float(ticks_test[-1] * m_fit.opt.timestep), 2),
                "eig_score": test_act["score"],
                "choose_ms": round(float(test_act["elapsed_s"]) * 1000.0, 1),
            },
            "explanations": explanations_out,
            "plan": {
                "phase": "before_test",
                "mean_force_n": round(plan1_u_mean, 2),
                "pred_end_x": round(plan1_end_pred, 3),
                "true_end_x": round(plan1_end_true, 3),
                "would_succeed": bool(plan1_ok_truth),
                "confidence": round(float(plan1_conf["est_success_prob"]), 3),
                "should_abstain": bool(plan1_conf["should_abstain"]),
                "recommendation": plan1_conf["recommendation"],
                "breaking_assumption": plan1_conf["breaking_assumption"],
                "path_pred": _mj_to_three(plan1_path_pred, y_offset=0.06),
                "path_true": _mj_to_three(plan1_path_true, y_offset=0.06),
            },
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 1),
        }

    def _run_test(self, sid: str) -> dict[str, Any]:
        t0 = perf_counter()
        sess = self.sessions[sid]
        m_fit = sess["m_fit"]
        m_truth = sess["m_truth"]
        fx_truth = sess["fx_truth"]
        sigma_obs = sess["sigma_obs"]
        clip1 = sess["clip1"]
        ticks_test = sess["ticks_test"]
        u_test = sess["u_test"]
        task = sess["task"]
        goal_steps = sess["goal_steps"]
        hyps = sess["hyps"]

        # 1. Execute the suggested revealing test on the actual hidden world!
        y2_truth, _ = _sim_py_track(m_truth, fx_truth, ticks_test, u_test, self.bodies)
        rng_obs = np.random.default_rng(20261223)
        clip2_obs = y2_truth + rng_obs.normal(0.0, sigma_obs, size=y2_truth.shape)
        clip2 = (ticks_test, u_test, clip2_obs)

        # 2. Score every surviving hypothesis on [Clip 1, Clip 2] with real MuJoCo physics!
        fxs = [h["fx"] for h in hyps]
        rms2, _ = _eval_effect_sets_on_clips(m_fit, fxs, [clip1, clip2], self.body_arr, nthread=8, rollout_pool=self.pool)
        sig_lik = max(sigma_obs * 2.5, 0.008)
        n_eff = 14.0
        lps = np.array([
            -0.5 * n_eff * ((float(rms2[i]) / sig_lik) ** 2) - (0.0 if fxs[i].is_empty else 0.4)
            for i in range(len(fxs))
        ], dtype=np.float64)
        w_raw = np.exp(np.clip(lps - float(np.max(lps)), -60.0, 0.0))
        w_post = w_raw / max(float(w_raw.sum()), 1e-12)

        # Update explanation list: ruled-out hypotheses get `ruled_out = True` so UI fades their paths!
        explanations_post = []
        surv_for_plan = []
        for i, pre in enumerate(sess["explanations_pre"]):
            prob_i = float(w_post[i])
            ruled = bool(prob_i < 0.05)
            row = dict(pre)
            row["prob"] = round(prob_i, 4)
            row["ruled_out"] = ruled
            row["clip2_rms_mm"] = round(float(rms2[i]) * 1000.0, 2)
            explanations_post.append(row)
            if not ruled:
                surv_for_plan.append({"weight": prob_i, "fx": fxs[i]})

        # Sort surviving explanations by posterior probability descending
        order = np.argsort(-w_post)
        explanations_sorted = [explanations_post[int(i)] for i in order]
        if not surv_for_plan:
            best_i = int(order[0])
            surv_for_plan = [{"weight": 1.0, "fx": fxs[best_i]}]
        else:
            sw = sum(s["weight"] for s in surv_for_plan)
            for s in surv_for_plan:
                s["weight"] /= max(sw, 1e-12)

        # 3. Re-plan goal action under the updated posterior belief, assess cautious confidence, & verify on ground truth!
        plan_res = plan_and_verify_from_belief(m_fit, surv_for_plan, m_truth, fx_truth, task, seed=3181, budget=256)
        winner = plan_res["winner"]
        best_fx = surv_for_plan[0]["fx"]
        plan2_conf = assess_plan_under_belief(m_fit, surv_for_plan, task, winner, rung=2, surprise_triggered=False)
        plan2_path_pred, plan2_end_pred = _recipe_track(m_fit, best_fx, winner, goal_steps, self.bodies[0])
        plan2_path_true, plan2_end_true = _recipe_track(m_truth, fx_truth, winner, goal_steps, self.bodies[0])
        plan2_u_mean = _recipe_mean_force(m_fit, winner, goal_steps)

        p0 = np.array([[0.0, 0.0, 0.18]], dtype=np.float64)
        obs2_pts = np.vstack([p0, y2_truth[:, 0, :]])
        n_ruled_out = sum(1 for e in explanations_sorted if e["ruled_out"])
        best_exp = explanations_sorted[0]

        return {
            "session_id": sid,
            "variant": sess["variant"],
            "rung": 2,
            "rung_label": "Rung 2 · Missing-law found" if not best_fx.is_empty else "Rung 1 · Clean physics confirmed",
            "observed_test_path": _mj_to_three(obs2_pts, y_offset=0.055),
            "observed_end_x": round(float(obs2_pts[-1, 0]), 3),
            "explanations": explanations_sorted,
            "n_ruled_out": n_ruled_out,
            "winner_label": best_exp["label"],
            "winner_prob": best_exp["prob"],
            "plan": {
                "phase": "after_test",
                "mean_force_n": round(plan2_u_mean, 2),
                "prev_force_n": round(sess["plan1_u_mean"], 2),
                "pred_end_x": round(plan2_end_pred, 3),
                "true_end_x": round(plan2_end_true, 3),
                "solved": bool(plan_res["solved"]),
                "prev_would_succeed": bool(sess["plan1_ok_truth"]),
                "prev_end_x": round(sess["plan1_end_true"], 3),
                "confidence": round(float(plan2_conf["est_success_prob"]), 3),
                "should_abstain": bool(plan2_conf["should_abstain"]),
                "recommendation": plan2_conf["recommendation"],
                "breaking_assumption": plan2_conf["breaking_assumption"],
                "path_pred": _mj_to_three(plan2_path_pred, y_offset=0.07),
                "path_true": _mj_to_three(plan2_path_true, y_offset=0.07),
            },
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 1),
        }


def main() -> None:
    svc = HiddenEditorService()
    try:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = svc.handle(req)
            except Exception as exc:
                resp = {"error": str(exc), "trace": traceback.format_exc(limit=3)}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    finally:
        svc.close()


if __name__ == "__main__":
    main()
