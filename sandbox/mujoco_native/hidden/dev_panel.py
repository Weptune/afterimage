"""Task 1 Development World Suite & Threshold-Crossing Goal Benchmark.

Builds a diverse development panel (standard MuJoCo + procedural articulated machines from `machine_gen.py`)
with:
  - 1/3 clean worlds (no hidden mechanism), 2/3 worlds with 1..2 compositional hidden mechanisms,
  - Layered mass/gravity/friction shifts on every world (never assuming base parameters are exact),
  - FREE thresholds (landing both inside and outside the first recording — zero shortcut leaks),
  - Public, non-leaking threshold-crossing goals derived solely from a high-amplitude sweep of the
    PUBLIC nominal model (never reading the private threshold or hidden effect to pick goals!).

Gate A criterion (Task 1):
  On development worlds that have a hidden mechanism, knowing the mechanism must beat ignoring it
  by at least +15.0 percentage points.
"""
from __future__ import annotations

from copy import copy
import ctypes as ct
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_panel import STAGES, excitation, hidden, path
from scenario import Search
from v2_adapter import moving_bodies
from worker import controller, state
from hidden.effects import EffectSet, sample_effect_set
from hidden.fast_sim import load_passive_dll, pack_effect_set
from hidden.machine_gen import generate_machine

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = WORKTREE_ROOT / "docs" / "evidence" / "afterimage-hidden-mechanisms"

DEV_SEED_BASE = 200000
PLAN_BUDGET = 49


def _run_with_effect_c(m: mj.MjModel, fx: EffectSet | None, fn):
    """Execute `fn()` while `fx` is active via native C `passive_cb.dll` (zero Python callback overhead)."""
    if fx is None or fx.is_empty:
        return fn()
    lib = load_passive_dll()
    lib.clear_effects()
    cfx = pack_effect_set(fx, m)
    lib.set_default_effect(ct.byref(cfx))
    if not lib.install_passive_cb():
        raise RuntimeError("Failed to install native C passive callback")
    try:
        return fn()
    finally:
        lib.uninstall_passive_cb()
        lib.clear_effects()


def _sample_reference_clip(m: mj.MjModel, seed: int, steps: int = 80, amp: float = 0.35):
    """Run one moderate opening clip on `m` to collect (q_ref, v_ref, x_ref) and record (ticks, u)."""
    rng = np.random.default_rng(seed)
    lo, hi = m.actuator_ctrlrange.T
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    u_seg = rng.uniform(-amp, amp, size=(6, m.nu)) * half + mid
    ticks = np.rint(np.linspace(max(1, steps // 18), steps, 18)).astype(np.int64)
    ticks = np.maximum.accumulate(np.maximum(ticks, 1))
    u = np.repeat(u_seg, 3, axis=0)

    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    q_hist = np.empty((steps, m.nq), dtype=np.float64)
    v_hist = np.empty((steps, m.nv), dtype=np.float64)
    x_hist = np.empty((steps, m.nbody, 3), dtype=np.float64)
    ctrl_dense = np.empty((steps, m.nu), dtype=np.float64)
    prev = 0
    for tk, cmd in zip(ticks, u):
        t_i = int(tk)
        ctrl_dense[prev:t_i] = cmd
        prev = t_i
    if prev < steps:
        ctrl_dense[prev:] = u[-1]

    for s in range(steps):
        d.ctrl[:] = ctrl_dense[s]
        mj.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            return None
        q_hist[s] = d.qpos
        v_hist[s] = d.qvel
        x_hist[s] = d.xipos
    return ticks, u, ctrl_dense, q_hist, v_hist, x_hist


def _pick_public_goal(base_m: mj.MjModel, seed: int, goal_steps: int) -> dict:
    """Choose a non-leaking, large-excursion goal using ONLY the PUBLIC nominal model.

    Runs 28 high-amplitude 3-stage open-loop sweeps on `base_m`, picks a primary hinge/slide
    joint or moving body, and targets an upper-excursion value (70th-90th percentile away from rest)
    that naturally moves the machine well beyond a gentle opening clip without ever reading any
    private parameters or hidden thresholds.
    """
    rng = np.random.default_rng(seed + 50001)
    lo, hi = base_m.actuator_ctrlrange.T
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)

    hinge_slide = [
        j for j in range(base_m.njnt)
        if int(base_m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))
    ]
    d0 = mj.MjData(base_m)
    mj.mj_resetData(base_m, d0)
    mj.mj_forward(base_m, d0)
    q0 = d0.qpos.copy()
    x0 = d0.xpos.copy()

    # Collect end-of-horizon values from 28 public high-amplitude rollouts
    n_sweep = 28
    q_end = []
    x_end = []
    stage_len = max(1, goal_steps // 3)
    for _ in range(n_sweep):
        cmds = rng.uniform(-0.92, 0.92, size=(3, base_m.nu)) * half + mid
        d = mj.MjData(base_m)
        mj.mj_resetData(base_m, d)
        ok = True
        for s in range(goal_steps):
            d.ctrl[:] = cmds[min(2, s // stage_len)]
            mj.mj_step(base_m, d)
            if not np.isfinite(d.qpos).all():
                ok = False
                break
        if ok:
            mj.mj_fwdPosition(base_m, d)
            q_end.append(d.qpos.copy())
            x_end.append(d.xpos.copy())

    q_arr = np.stack(q_end)  # (N, nq)
    x_arr = np.stack(x_end)  # (N, nbody, 3)

    # Prefer a joint with substantial reachable excursion from rest; else fall back to body displacement
    best_j = None
    best_span = -1.0
    for j in hinge_slide:
        qa = int(base_m.jnt_qposadr[j])
        span = float(np.percentile(q_arr[:, qa], 92) - np.percentile(q_arr[:, qa], 8))
        # Normalize angular vs linear excursion slightly so both can be picked
        norm_span = span if int(base_m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_SLIDE) else 0.5 * span
        if norm_span > best_span:
            best_span = norm_span
            best_j = j

    # Pick either a joint target (65%) or a body-position target (35%) when moving bodies exist
    moving_b = [b for b in range(1, base_m.nbody) if base_m.body_mass[b] > 1e-6]
    use_body = (rng.random() < 0.35 and len(moving_b) >= 1) or best_j is None

    if not use_body and best_j is not None:
        # Pick among top-2 most responsive joints for variety
        scored = []
        for j in hinge_slide:
            qa = int(base_m.jnt_qposadr[j])
            sp = float(np.percentile(q_arr[:, qa], 92) - np.percentile(q_arr[:, qa], 8))
            scored.append((sp, j))
        scored.sort(reverse=True)
        top_k = [j for sp, j in scored[: min(2, len(scored))] if sp > 0.08]
        j = int(rng.choice(top_k)) if top_k else int(best_j)
        qa = int(base_m.jnt_qposadr[j])
        vals = q_arr[:, qa]
        rest = float(q0[qa])
        # Pick the side with larger excursion from rest, targeting 72nd-88th percentile
        hi_exc = float(np.percentile(vals, 85)) - rest
        lo_exc = rest - float(np.percentile(vals, 15))
        pct = float(rng.uniform(72.0, 86.0))
        if hi_exc >= lo_exc:
            target = float(np.percentile(vals, pct))
        else:
            target = float(np.percentile(vals, 100.0 - pct))
        span = max(0.08, float(np.percentile(vals, 92) - np.percentile(vals, 8)))
        is_slide = int(base_m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_SLIDE)
        tol = 0.01 if is_slide else (math.pi / 36.0)
        jname = mj.mj_id2name(base_m, mj.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
        return {
            "steps": goal_steps,
            "kind": "joint",
            "prompt": f"Set {jname} to {target:.3f} (+/-{tol:.3f})",
            "rules": [{"kind": "joint", "a": int(j), "value": float(target), "tolerance": float(tol)}],
        }

    # Body displacement target along x or z (most mobile axis) using scenario.py `displace` rule
    # Note: scenario.py `location` uses `d.xpos[b]`, so compute displacement from rest `d0.xpos[b]`.
    best_pair = (moving_b[-1], 0, 0.0)
    for b in moving_b:
        for ax in (0, 2):
            sp = float(np.percentile(x_arr[:, b, ax], 92) - np.percentile(x_arr[:, b, ax], 8))
            if sp > best_pair[2]:
                best_pair = (b, ax, sp)
    b, ax, span = best_pair
    vals = x_arr[:, b, ax]
    rest = float(x0[b, ax])
    hi_exc = float(np.percentile(vals, 85)) - rest
    lo_exc = rest - float(np.percentile(vals, 15))
    pct = float(rng.uniform(72.0, 86.0))
    if hi_exc >= lo_exc:
        disp = max(0.03, float(np.percentile(vals, pct)) - rest)
        signed_axis = int(ax + 1)
    else:
        disp = max(0.03, rest - float(np.percentile(vals, 100.0 - pct)))
        signed_axis = int(-(ax + 1))
    bname = mj.mj_id2name(base_m, mj.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
    ax_name = ("x", "y", "z")[ax]
    sign_str = "+" if signed_axis > 0 else "-"
    return {
        "steps": goal_steps,
        "kind": "displace",
        "prompt": f"Move {bname} {sign_str}{ax_name} by {disp:.3f} m",
        "rules": [{"kind": "displace", "a": int(b), "axis": signed_axis, "value": float(disp)}],
    }


def _plan_and_verify(
    plan_m: mj.MjModel,
    plan_fx: EffectSet | None,
    truth_m: mj.MjModel,
    truth_fx: EffectSet | None,
    task: dict,
    seed: int,
    budget: int = PLAN_BUDGET,
) -> tuple[bool, bool]:
    """Run standard Afterimage `Search` on `(plan_m, plan_fx)`, then verify the winner ONCE on `(truth_m, truth_fx)`."""
    def _do_search():
        session = SimpleNamespace(m=plan_m, samples={0: state(plan_m, mj.MjData(plan_m))})
        q = dict(
            start=0,
            steps=task["steps"],
            mode="direct",
            kp=42,
            kd=9,
            budget=budget,
            stages=STAGES,
            rules=task["rules"],
            seed=seed,
            strategy="native",
        )
        job = Search(session, q, controller)
        r = job.batch()
        while not r["done"]:
            r = job.batch()
        return job.winner, bool(r["found"])

    winner, predicted_ok = _run_with_effect_c(plan_m, plan_fx, _do_search)
    if winner is None:
        return False, predicted_ok

    def _do_verify():
        session = SimpleNamespace(m=truth_m, samples={0: state(truth_m, mj.MjData(truth_m))})
        q = dict(
            start=0,
            steps=task["steps"],
            mode="direct",
            kp=42,
            kd=9,
            budget=1,
            stages=STAGES,
            rules=task["rules"],
        )
        chk = Search(session, q, controller)
        res = chk.assess(winner)
        return bool(res and res.get("ok"))

    actual_ok = _run_with_effect_c(truth_m, truth_fx, _do_verify)
    return actual_ok, predicted_ok


def build_and_eval_dev_panel(out_path: Path | None = None) -> dict:
    """Construct 48 dev worlds (24 standard + 24 procedural; 1/3 clean, 2/3 hidden mechanisms) and evaluate."""
    load_passive_dll()
    std_machines = [
        ("inverted_pendulum", 65),
        ("inverted_double_pendulum", 70),
        ("reacher", 75),
        ("swimmer", 85),
        ("half_cheetah", 80),
        ("hopper", 140),
    ]
    proc_families = [
        ("serial_arm", 75),
        ("cart_chain", 75),
        ("branch_arm", 75),
        ("planar_walker", 80),
    ]

    # Build 48 world specs:
    # - 6 standard x 4 = 24 (k=0 clean, k=1,2,3 hidden) -> 6 clean, 18 hidden
    # - 4 procedural x 6 = 24 (k=0,1 clean -> wait: need 16 clean total -> 10 clean, 14 hidden:
    #   actually 6 std clean + 10 proc clean = 16 clean (exact 1/3) and 32 hidden (exact 2/3)!)
    specs = []
    idx = 0
    for name, gsteps in std_machines:
        for k in range(4):
            has_fx = k > 0  # 1 clean, 3 hidden per machine -> 6 clean, 18 hidden
            specs.append(("standard", name, gsteps, has_fx, DEV_SEED_BASE + idx))
            idx += 1
    for fi, (fam, gsteps) in enumerate(proc_families):
        n_clean = 3 if fi < 2 else 2  # 3 + 3 + 2 + 2 = 10 clean, 14 hidden -> total 16/48 clean, 32/48 hidden!
        for k in range(6):
            has_fx = k >= n_clean
            specs.append(("procedural", fam, gsteps, has_fx, DEV_SEED_BASE + idx))
            idx += 1

    rows = []
    t_all = perf_counter()
    for wi, (kind, name, gsteps, has_fx, wseed) in enumerate(specs):
        rng = np.random.default_rng(wseed)
        if kind == "standard":
            base_m = mj.MjModel.from_xml_path(str(path(name)))
            truth_m = mj.MjModel.from_xml_path(str(path(name)))
            label = f"{name}#{wi}"
        else:
            base_m, mmeta = generate_machine(wseed, family=name)
            truth_m = mj.MjModel.from_xml_string(mmeta["xml"])
            label = f"proc_{name}#{wi}"

        # Layer a real physical shift (mass/payload/mixed) on top of base_m
        shift_type = ("mass", "payload", "mixed")[wi % 3]
        shift_draw = hidden(truth_m, wseed - DEV_SEED_BASE + 500, shift_type)

        # Gentle first clip on nominal model to define realistic workspace scale (thresholds remain FREE)
        ref = _sample_reference_clip(base_m, seed=wseed + 1000, steps=gsteps, amp=0.32)
        assert ref is not None, f"Base reference clip failed on {label}"
        ticks, u_clip, ctrl_dense, q_ref, v_ref, x_ref = ref

        # Sample hidden compositional mechanism (0 terms on clean worlds, 1..2 strong terms on hidden worlds)
        if has_fx:
            n_terms = int(rng.choice([1, 1, 2]))
            fx = sample_effect_set(
                truth_m,
                rng,
                q_ref=q_ref,
                v_ref=v_ref,
                x_ref=x_ref,
                n_terms=n_terms,
            )
            # Check whether the hidden mechanism fired during the gentle first clip (for honest reporting)
            fx.reset_state()
            d_chk = mj.MjData(truth_m)
            mj.set_mjcb_passive(fx)
            try:
                for s in range(len(ctrl_dense)):
                    d_chk.ctrl[:] = ctrl_dense[s]
                    mj.mj_step(truth_m, d_chk)
            finally:
                mj.set_mjcb_passive(None)
            hit_in_clip1 = fx.hit_count > 0
            hit_steps_clip1 = int(fx.hit_count)
        else:
            fx = EffectSet()
            hit_in_clip1 = False
            hit_steps_clip1 = 0

        # Pick 2 PUBLIC non-leaking goals per world (evaluated with 2 planner seeds = 4 attempts per world)
        goals = [_pick_public_goal(base_m, seed=wseed + 7000 + 37 * g, goal_steps=gsteps) for g in range(2)]

        # Compare:
        #   - `ignore_base`: planner uses public `base_m` with NO hidden effect
        #   - `ignore_shifted`: planner knows exact mass/gravity/friction (`truth_m`) but IGNORES hidden effect
        #     (this isolates the pure value of knowing the hidden mechanism even after a perfect mass fit!)
        #   - `informed`: planner knows `truth_m` AND `fx`
        ignore_base_ok = 0
        ignore_shifted_ok = 0
        informed_ok = 0
        attempts = 0
        for g_idx, task in enumerate(goals):
            for p_seed in (3181, 8117):
                attempts += 1
                ok_b, _ = _plan_and_verify(base_m, None, truth_m, fx, task, seed=p_seed)
                ok_s, _ = _plan_and_verify(truth_m, None, truth_m, fx, task, seed=p_seed)
                ok_i, _ = _plan_and_verify(truth_m, fx, truth_m, fx, task, seed=p_seed)
                ignore_base_ok += int(ok_b)
                ignore_shifted_ok += int(ok_s)
                informed_ok += int(ok_i)

        row = {
            "world": label,
            "kind": kind,
            "family": name,
            "seed": wseed,
            "shift": shift_type,
            "has_mechanism": has_fx,
            "n_terms": len(fx.terms),
            "terms": [
                {
                    "where": t.where,
                    "when": t.when,
                    "what": t.what,
                    "threshold": round(t.threshold, 4),
                    "strength": round(t.strength, 4),
                }
                for t in fx.terms
            ],
            "hit_in_first_clip": hit_in_clip1,
            "hit_steps_first_clip": hit_steps_clip1,
            "attempts": attempts,
            "ignore_base_ok": ignore_base_ok,
            "ignore_shifted_ok": ignore_shifted_ok,
            "informed_ok": informed_ok,
        }
        rows.append(row)
        print(
            f"[{wi+1:2d}/48] {label:24s} | fx={len(fx.terms)} hit1={int(hit_in_clip1)} | "
            f"base={ignore_base_ok}/4 shifted_no_fx={ignore_shifted_ok}/4 informed={informed_ok}/4",
            flush=True,
        )

    def _agg(sub: list[dict]) -> dict:
        att = sum(r["attempts"] for r in sub)
        ib = sum(r["ignore_base_ok"] for r in sub)
        ish = sum(r["ignore_shifted_ok"] for r in sub)
        inf = sum(r["informed_ok"] for r in sub)
        return {
            "worlds": len(sub),
            "attempts": att,
            "ignore_base_solved": ib,
            "ignore_shifted_solved": ish,
            "informed_solved": inf,
            "ignore_base_pct": round(100.0 * ib / max(1, att), 2),
            "ignore_shifted_pct": round(100.0 * ish / max(1, att), 2),
            "informed_pct": round(100.0 * inf / max(1, att), 2),
            "gain_vs_shifted_pp": round(100.0 * (inf - ish) / max(1, att), 2),
            "gain_vs_base_pp": round(100.0 * (inf - ib) / max(1, att), 2),
        }

    with_fx = [r for r in rows if r["has_mechanism"]]
    clean = [r for r in rows if not r["has_mechanism"]]
    dormant = [r for r in with_fx if not r["hit_in_first_clip"]]
    active1 = [r for r in with_fx if r["hit_in_first_clip"]]

    agg_fx = _agg(with_fx)
    summary = {
        "total_worlds": len(rows),
        "clean_worlds": len(clean),
        "mechanism_worlds": len(with_fx),
        "mechanism_dormant_in_clip1": len(dormant),
        "mechanism_active_in_clip1": len(active1),
        "all_worlds": _agg(rows),
        "with_mechanism": agg_fx,
        "clean_only": _agg(clean),
        "mechanism_dormant_clip1_only": _agg(dormant),
        "mechanism_active_clip1_only": _agg(active1),
        "standard_with_mechanism": _agg([r for r in with_fx if r["kind"] == "standard"]),
        "procedural_with_mechanism": _agg([r for r in with_fx if r["kind"] == "procedural"]),
        "passes_15pp_gate_vs_shifted": bool(agg_fx["gain_vs_shifted_pp"] >= 15.0),
        "passes_15pp_gate_vs_base": bool(agg_fx["gain_vs_base_pp"] >= 15.0),
        "wall_s": round(perf_counter() - t_all, 2),
        "rows": rows,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("\nDEV PANEL SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    return summary


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_and_eval_dev_panel(OUT_DIR / "dev_panel_gate_a.json")
