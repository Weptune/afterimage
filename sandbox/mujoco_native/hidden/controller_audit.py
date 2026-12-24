"""Paired Counterfactual Controller Audit & Reliability Engine (engine-extensible core + MuJoCo backend).

Compares three independent synchronized executions from the exact same integration snapshot:
  1. `original`     : unmodified model + original controller recipe
  2. `fixed_replay` : intervened model + exact per-tick commands recorded from `original` (open-loop)
  3. `reactive`     : intervened model + identical controller recipe re-executed closed-loop
                      (or an explicitly labeled open-loop rerun when `recipe.mode == "direct"`)

Reliability features:
  - Native replay verification for every run (reported strictly separately from goal pass/fail).
  - Numerical stability check across 1x / 2x / 4x physics substeps at a FROZEN controller update period.
  - Discrete 4-regime Mass Sweep (both_pass, both_fail, reactive_rescues, reactive_regresses).
  - Deadline & signed-margin analysis (distinguishing late recovery from lasting loss of control).
  - Full-resolution lossless trace export (`qpos`, `qvel`, `ctrl`, `body_xipos`, `initial_state`) so
    every reported divergence metric can be independently recomputed from the exported JSON alone.
"""
from __future__ import annotations

from copy import copy
import hashlib
import json
import math
from time import perf_counter
from typing import Any

import mujoco as mj
import numpy as np

from model import motor_joint, require
from scenario import Monitor, validate
from worker import STATE, controller, frame, state

AUDIT_FORMAT = "afterimage-controller-audit"
AUDIT_VERSION = 2
DEFAULT_TOLERANCE = 1e-10
PHYSICAL_SHIFT_TOL_M = 0.001  # 1 mm interpretable physical shift threshold
DEFAULT_SWEEP_SCALES = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 5.0)
DEFAULT_STABILITY_FACTORS = (1, 2, 4)


def policy_fingerprint(recipe: dict[str, Any]) -> str:
    """Stable SHA-256 fingerprint of a controller recipe and its configuration."""
    canon = json.dumps(recipe, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def _canonical_rule_tuple(rule: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(rule.get("kind", "")),
        int(rule["a"]) if "a" in rule and rule["a"] is not None else -1,
        int(rule["b"]) if "b" in rule and rule["b"] is not None else -1,
        round(float(rule["value"]), 8) if "value" in rule and rule["value"] is not None else None,
        round(float(rule["tolerance"]), 8) if "tolerance" in rule and rule["tolerance"] is not None else None,
        json.dumps(rule, sort_keys=True, separators=(",", ":"), ensure_ascii=True),
    )


def rules_digest(rules: list[dict[str, Any]] | None) -> str:
    """Order-invariant SHA-256 digest of a goal rule list."""
    if not rules:
        return "none"
    ordered = [r[-1] for r in sorted(_canonical_rule_tuple(rule) for rule in rules)]
    return hashlib.sha256("|".join(ordered).encode("utf-8")).hexdigest()[:16]


def build_audit_identity(
    *,
    branch: str,
    model_version: int,
    key: int,
    start_tick: int,
    steps: int,
    recipe: dict[str, Any],
    rules: list[dict[str, Any]] | None,
    body_id: int,
    scale: float,
    noise_seed: int | None = None,
    handover_tick: int | None = None,
) -> dict[str, Any]:
    """Canonical identity binding comparison, handover, stability, and exported artifacts to the exact same audit."""
    pfp = policy_fingerprint(recipe)
    rdig = rules_digest(rules)
    sc_round = round(float(scale), 6)
    payload = dict(
        branch=str(branch),
        model_version=int(model_version),
        key=int(key),
        noise_seed=int(noise_seed) if noise_seed is not None else None,
        start_tick=int(start_tick),
        steps=int(steps),
        policy_fingerprint=pfp,
        rules_digest=rdig,
        body_id=int(body_id),
        scale=sc_round,
        handover_tick=int(handover_tick) if handover_tick is not None else None,
    )
    key_hex = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:20]
    payload["key"] = key_hex
    return payload


def _first_topple_body(rules: list[dict[str, Any]] | None) -> int | None:
    if not rules:
        return None
    for rule in rules:
        if rule.get("kind") == "topple" and "a" in rule:
            return int(rule["a"])
    return None


def _snapshot_to_initial_state_dict(m: mj.MjModel, snapshot: np.ndarray) -> dict[str, Any]:
    d = mj.MjData(m)
    mj.mj_setState(m, d, snapshot, STATE)
    mj.mj_forward(m, d)
    out: dict[str, Any] = dict(
        qpos=d.qpos.tolist(),
        qvel=d.qvel.tolist(),
        act=d.act.tolist(),
    )
    if m.nmocap > 0:
        out["mocap_pos"] = d.mocap_pos.tolist()
        out["mocap_quat"] = d.mocap_quat.tolist()
    if m.neq > 0:
        out["eq_active"] = d.eq_active.astype(int).tolist()
    return out


def describe_controller_spec(m: mj.MjModel, recipe: dict[str, Any], *, substeps: int = 1) -> dict[str, Any]:
    """Explicitly declare action units, gear/gain, limits, and exact state observations used by `recipe`."""
    mode = str(recipe.get("mode", "direct"))
    if mode == "learned":
        from hidden.learned_policy import load_frozen_policy
        return load_frozen_policy(recipe, m, substeps=substeps).describe(m, phase_offset=int(recipe.get("phase_offset", 0)))
    require(mode in ("direct", "pd"), f"Unsupported controller mode for audit: {mode!r}.")

    actuators = []
    observations_used = []
    for i in range(m.nu):
        aname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}"
        limited = bool(m.actuator_ctrllimited[i])
        lo, hi = (float(m.actuator_ctrlrange[i, 0]), float(m.actuator_ctrlrange[i, 1])) if limited else (None, None)
        gear = float(m.actuator_gear[i, 0])
        gain = float(m.actuator_gainprm[i, 0])
        j = motor_joint(m, i)
        force_unit = "ctrl"
        jinfo = None
        if j is not None:
            jkind = "slide" if int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_SLIDE) else "hinge"
            jname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
            force_unit = "N" if jkind == "slide" else "N*m"
            jinfo = dict(
                actuator_idx=i,
                actuator_name=aname,
                joint_idx=int(j),
                joint_name=jname,
                joint_kind=jkind,
                qpos_adr=int(m.jnt_qposadr[j]),
                dof_adr=int(m.jnt_dofadr[j]),
                fields=["qpos", "qvel"],
                target_unit="m" if jkind == "slide" else "rad",
            )
            if mode == "pd":
                observations_used.append(jinfo)
        unit = force_unit if (j is not None and abs(gear * gain - 1.0) < 1e-9) else (
            f"ctrl (gear={gear:g} {force_unit})" if j is not None else "ctrl"
        )
        actuators.append(dict(
            index=i,
            name=aname,
            unit=unit,
            force_unit=force_unit,
            gear=gear,
            gain=gain,
            limited=limited,
            ctrlrange=[lo, hi] if limited else None,
            controlled_mode="pd" if (mode == "pd" and jinfo is not None) else "direct",
        ))

    return dict(
        kind=mode,
        reactive=bool(mode == "pd" and len(observations_used) > 0),
        kp=float(recipe["kp"]) if mode == "pd" and "kp" in recipe else None,
        kd=float(recipe["kd"]) if mode == "pd" and "kd" in recipe else None,
        values=[float(v) for v in recipe.get("values", [])],
        schedule=list(recipe.get("schedule", [])),
        action_units=actuators,
        observations_used=observations_used,
    )


def apply_mass_intervention(m_base: mj.MjModel, body_id: int, scale: float) -> tuple[mj.MjModel, dict[str, Any]]:
    """Return a copy of `m_base` with `body_id`'s mass and inertia consistently scaled at fixed geometry."""
    require(type(body_id) is int and 1 <= body_id < m_base.nbody, f"Choose a valid dynamic body (got {body_id}).")
    require(float(m_base.body_mass[body_id]) > 0.0, "Selected body has zero mass and cannot be scaled.")
    require(isinstance(scale, (int, float)) and np.isfinite(scale) and 0.05 <= float(scale) <= 20.0,
            f"Mass scale must be a finite number in [0.05, 20.0] (got {scale}).")

    sc = float(scale)
    m_int = copy(m_base)
    base_mass = float(m_base.body_mass[body_id])
    base_inertia = m_base.body_inertia[body_id].tolist()
    m_int.body_mass[body_id] = base_mass * sc
    m_int.body_inertia[body_id] = m_base.body_inertia[body_id] * sc
    d_tmp = mj.MjData(m_int)
    mj.mj_resetData(m_int, d_tmp)
    mj.mj_setConst(m_int, d_tmp)

    bname = mj.mj_id2name(m_int, mj.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
    meta = dict(
        kind="body_mass_scale",
        body_id=int(body_id),
        body_name=bname,
        scale=sc,
        base_mass_kg=round(base_mass, 6),
        intervened_mass_kg=round(float(m_int.body_mass[body_id]), 6),
        base_inertia=base_inertia,
        intervened_inertia=m_int.body_inertia[body_id].tolist(),
        geometry_fixed=True,
    )
    return m_int, meta


def _first_diff_index(a: np.ndarray, b: np.ndarray, tol: float) -> int | None:
    if a.shape != b.shape or a.shape[0] == 0:
        return None
    diff = np.max(np.abs(a - b).reshape(a.shape[0], -1), axis=1)
    idx = np.flatnonzero(diff > tol)
    return int(idx[0]) if idx.size else None


def _first_l2_diff_index(a: np.ndarray, b: np.ndarray, tol: float) -> int | None:
    if a.shape != b.shape or a.shape[0] == 0:
        return None
    dist = np.linalg.norm(a - b, axis=-1)
    idx = np.flatnonzero(dist > tol)
    return int(idx[0]) if idx.size else None


def _body_tilt_deg(d: mj.MjData, body_id: int) -> float:
    # Local body Z-axis is column 2 of the 3x3 xmat (indices 2, 5, 8); dot with world +Z is xmat[8].
    z_cos = float(np.clip(d.xmat[body_id, 8], -1.0, 1.0))
    return float(math.degrees(math.acos(z_cos)))


def _execute_and_verify_run(
    m: mj.MjModel,
    snapshot: np.ndarray,
    steps: int,
    apply_fn,
    *,
    start_tick: int = 0,
    stride: int = 1,
    rules: list[dict[str, Any]] | None = None,
    track_body_id: int | None = None,
    move_body_id: int | None = None,
    tilt_body_id: int | None = None,
    ctrl_spec: dict[str, Any] | None = None,
    collect_frames: bool = True,
    substeps: int = 1,
) -> dict[str, Any]:
    """Execute one isolated run from `snapshot`, record full histories, and independently replay-verify it.

    When `substeps > 1`, `m` has `dt = dt_base / substeps` while `apply_fn(d, k)` is called ONCE per
    controller step `k in 0..steps-1` and held fixed for `substeps` physics integration steps.
    """
    d = mj.MjData(m)
    mj.mj_setState(m, d, snapshot, STATE)
    mj.mj_forward(m, d)
    view = mj.MjData(m)

    qpos_hist = np.empty((steps + 1, m.nq), dtype=np.float64)
    qvel_hist = np.empty((steps + 1, m.nv), dtype=np.float64)
    ctrl_hist = np.empty((steps, m.nu), dtype=np.float64)
    xipos_track = np.empty((steps + 1, 3), dtype=np.float64) if track_body_id is not None else None
    xpos_track = np.empty((steps + 1, 3), dtype=np.float64) if track_body_id is not None else None
    move_xpos = np.empty((steps + 1, 3), dtype=np.float64) if (move_body_id is not None and 0 < move_body_id < m.nbody) else None
    tilt_hist = np.empty(steps + 1, dtype=np.float64) if tilt_body_id is not None else None

    qpos_hist[0] = d.qpos
    qvel_hist[0] = d.qvel
    if xipos_track is not None:
        xipos_track[0] = d.xipos[track_body_id]
        xpos_track[0] = d.xpos[track_body_id]
    if move_xpos is not None:
        move_xpos[0] = d.xpos[move_body_id]
    if tilt_hist is not None:
        tilt_hist[0] = _body_tilt_deg(d, tilt_body_id)

    sampled_states: dict[int, np.ndarray] = {0: state(m, d)}
    sampled_frames: dict[int, dict[str, Any]] = {}
    if collect_frames:
        f0 = frame(m, d, view, start_tick)
        f0["rel_tick"] = 0
        f0["abs_tick"] = start_tick
        sampled_frames[0] = f0

    for k in range(steps):
        apply_fn(d, k)
        ctrl_hist[k] = d.ctrl
        for _ in range(substeps):
            mj.mj_step(m, d)
            if np.any(d.warning.number):
                raise ValueError("MuJoCo reported a numerical or capacity warning during counterfactual rollout.")
        qpos_hist[k + 1] = d.qpos
        qvel_hist[k + 1] = d.qvel
        if xipos_track is not None or move_xpos is not None or tilt_hist is not None:
            mj.mj_kinematics(m, d)
            if xipos_track is not None:
                xipos_track[k + 1] = d.xipos[track_body_id]
                xpos_track[k + 1] = d.xpos[track_body_id]
            if move_xpos is not None:
                move_xpos[k + 1] = d.xpos[move_body_id]
            if tilt_hist is not None:
                tilt_hist[k + 1] = _body_tilt_deg(d, tilt_body_id)
        if (k + 1) % stride == 0 or k + 1 == steps:
            t = k + 1
            st_t = state(m, d)
            require(np.isfinite(st_t).all(), "Unstable native state during counterfactual rollout.")
            sampled_states[t] = st_t
            if collect_frames:
                ft = frame(m, d, view, start_tick + t)
                ft["rel_tick"] = t
                ft["abs_tick"] = start_tick + t
                sampled_frames[t] = ft

    # Independent native replay verification from a completely fresh MjData + realized per-tick `ctrl_hist`!
    d_ver = mj.MjData(m)
    mj.mj_setState(m, d_ver, snapshot, STATE)
    mj.mj_forward(m, d_ver)
    scratch = mj.MjData(m)
    peaks = dict(integration=0.0, pose=0.0, sensor=0.0)
    discrepancies = 0
    judge = Monitor(m, rules) if rules else None
    if judge is not None:
        judge.begin(d_ver)

    def _cmp(a, b, key):
        peaks[key] = max(peaks[key], float(np.max(np.abs(np.asarray(a) - b), initial=0.0)))

    total_phys = steps * substeps
    for k in range(steps):
        d_ver.ctrl[:] = ctrl_hist[k]
        for si in range(substeps):
            mj.mj_step(m, d_ver)
            phys_t = k * substeps + si + 1
            if judge is not None:
                judge.observe(d_ver, phys_t, phys_t == total_phys)
        tick = k + 1
        if tick in sampled_states:
            _cmp(state(m, d_ver), sampled_states[tick], "integration")
            if collect_frames:
                mj.mj_copyData(scratch, m, d_ver)
                mj.mj_forward(m, scratch)
                f = sampled_frames[tick]
                _cmp(scratch.xpos, np.asarray(f["poses"])[:, :3], "pose")
                _cmp(scratch.xquat, np.asarray(f["poses"])[:, 3:], "pose")
                _cmp(scratch.sensordata, f["sensors"], "sensor")
                discrepancies += int(scratch.ncon != f["contacts"])

    replay_ok = bool(discrepancies == 0 and max(peaks.values()) <= 1e-9)
    goal_res = judge.result() if judge is not None else None

    # Detailed per-actuator saturation statistics (separating PD drives from resting direct channels!)
    pd_mask = np.zeros(steps, dtype=bool)
    direct_mask = np.zeros(steps, dtype=bool)
    any_mask = np.zeros(steps, dtype=bool)
    per_act_details = []
    per_act_counts = [0] * m.nu
    spec_acts = ctrl_spec["action_units"] if ctrl_spec is not None else None

    for i in range(m.nu):
        aname = spec_acts[i]["name"] if spec_acts else (mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}")
        cmode = spec_acts[i]["controlled_mode"] if spec_acts else "direct"
        limited = bool(m.actuator_ctrllimited[i])
        lo_cnt = hi_cnt = tot_cnt = 0
        rng_pair = None
        if limited:
            lo, hi = float(m.actuator_ctrlrange[i, 0]), float(m.actuator_ctrlrange[i, 1])
            rng_pair = [lo, hi]
            at_lo = np.abs(ctrl_hist[:, i] - lo) <= 1e-9
            at_hi = np.abs(ctrl_hist[:, i] - hi) <= 1e-9
            at_any = at_lo | at_hi
            lo_cnt = int(np.sum(at_lo))
            hi_cnt = int(np.sum(at_hi))
            tot_cnt = int(np.sum(at_any))
            any_mask |= at_any
            if cmode in ("pd", "learned"):
                pd_mask |= at_any
            else:
                direct_mask |= at_any
        per_act_counts[i] = tot_cnt
        per_act_details.append(dict(
            index=i,
            name=aname,
            controlled_mode=cmode,
            limited=limited,
            ctrlrange=rng_pair,
            saturated_ticks=tot_cnt,
            at_lower_ticks=lo_cnt,
            at_upper_ticks=hi_cnt,
            total_ticks=steps,
        ))

    pd_sat = int(np.sum(pd_mask))
    dir_sat = int(np.sum(direct_mask))
    any_sat = int(np.sum(any_mask))

    return dict(
        qpos=qpos_hist,
        qvel=qvel_hist,
        ctrl=ctrl_hist,
        xipos_track=xipos_track,
        xpos_track=xpos_track,
        move_xpos=move_xpos,
        tilt_deg=tilt_hist,
        final_state_vec=state(m, d),
        frames=list(sampled_frames.values()) if collect_frames else None,
        verification=dict(
            ok=replay_ok,
            ticks=steps,
            substeps=substeps,
            samples=len(sampled_states) - 1,
            maxError=peaks,
            contactMismatches=discrepancies,
        ),
        goal=goal_res,
        saturation=dict(
            saturated_ticks=pd_sat if (ctrl_spec and ctrl_spec.get("reactive")) else any_sat,
            pd_motors_saturated_ticks=pd_sat,
            direct_channels_saturated_ticks=dir_sat,
            any_actuator_saturated_ticks=any_sat,
            total_ticks=steps,
            fraction=round(float(pd_sat if (ctrl_spec and ctrl_spec.get("reactive")) else any_sat) / max(1, steps), 4),
            per_actuator=per_act_counts,
            drives=per_act_details,
        ),
    )


def _require_recorded_run(run: dict[str, Any], recorded: dict[str, Any] | None) -> None:
    """Refuse to audit unless the Original just simulated is the run the user recorded."""
    if recorded is None:
        return
    ctrl = np.asarray(recorded["ctrl"], dtype=np.float64).reshape(run["ctrl"].shape)
    d_ctrl = float(np.max(np.abs(run["ctrl"] - ctrl), initial=0.0))
    d_qpos = max((float(np.max(np.abs(run["qpos"][t] - np.asarray(q)), initial=0.0))
                  for t, q in recorded["qpos"].items()), default=0.0)
    require(d_ctrl <= 1e-10 and d_qpos <= 1e-9,
            "The audit could not reproduce the recorded run, so nothing is compared "
            f"(commands differ by up to {d_ctrl:.3g}, positions by up to {d_qpos:.3g}). "
            "Simulate again, then audit.")


def _clause_label(m: mj.MjModel, rule: dict[str, Any], row: dict[str, Any] | None) -> str:
    kind = str(rule.get("kind", ""))
    val = row.get("value") if isinstance(row, dict) else None
    if kind == "joint":
        j0 = int(rule["a"])
        jname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j0) or f"joint_{j0}"
        is_hinge = int(m.jnt_type[j0]) == int(mj.mjtJoint.mjJNT_HINGE)
        sc = (180.0 / math.pi) if is_hinge else 100.0
        u = "deg" if is_hinge else "cm"
        tgt = float(rule["value"]) * sc
        tol = float(rule["tolerance"]) * sc
        vtxt = f"{float(val) * sc:.2f} {u}" if isinstance(val, (int, float)) else "n/a"
        return f"joint {jname} ({vtxt} vs {tgt:.2f} ±{tol:.2f} {u})"
    if kind == "topple":
        b0 = int(rule["a"])
        bname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b0) or f"body_{b0}"
        vtxt = f"{float(val):.1f}°" if isinstance(val, (int, float)) else "n/a"
        return f"topple {bname} ({vtxt} vs ≥{float(rule['value']):.0f}°)"
    if kind == "avoid":
        ba = int(rule["a"])
        bb = int(rule["b"])
        na = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, ba) or f"body_{ba}"
        nb = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, bb) or f"body_{bb}"
        return f"avoid contact {na}/{nb}"
    return f"{kind}(a={rule.get('a')})"


def _analyze_deadline_margin(
    m: mj.MjModel,
    run: dict[str, Any],
    recipe: dict[str, Any],
    rules: list[dict[str, Any]] | None,
    steps: int,
    dt: float,
    *,
    is_reactive_policy: bool,
    run_kind: str,
) -> dict[str, Any] | None:
    """Expose signed margin at deadline, per-clause outcomes, and order-invariant failure classification.

    Read-only grace-window recovery is restricted strictly to single-rule supported goals so a
    compound objective can never report recovery on one clause while another clause fails or an
    earlier `avoid` constraint was violated.
    """
    if not rules:
        return None
    goal = run.get("goal")
    passed_at_deadline = bool(goal and goal.get("ok"))
    goal_rows = goal.get("rows", []) if isinstance(goal, dict) else []

    clause_entries = []
    for idx, rule in enumerate(rules):
        row = goal_rows[idx] if idx < len(goal_rows) else None
        c_ok = bool(row.get("ok")) if isinstance(row, dict) else passed_at_deadline
        c_val = row.get("value") if isinstance(row, dict) else None
        clause_entries.append((
            _canonical_rule_tuple(rule),
            dict(
                kind=str(rule.get("kind", "")),
                ok=c_ok,
                a=int(rule["a"]) if "a" in rule and rule["a"] is not None else None,
                b=int(rule["b"]) if "b" in rule and rule["b"] is not None else None,
                value=round(float(c_val), 5) if isinstance(c_val, (int, float)) else None,
                target=round(float(rule["value"]), 5) if "value" in rule and rule["value"] is not None else None,
                tolerance=round(float(rule["tolerance"]), 5) if "tolerance" in rule and rule["tolerance"] is not None else None,
                label=_clause_label(m, rule, row),
            ),
        ))
    # Sort canonically by rule signature so compound outputs are strictly order-invariant!
    clause_entries.sort(key=lambda pair: pair[0])
    clause_results = [entry for _, entry in clause_entries]
    failing_clauses = [c for c in clause_results if not c["ok"]]

    # Compound goal (> 1 rule): preserve whole-goal deadline verdict, report every failing clause
    # in canonical order, and NEVER claim single-rule grace recovery or erase an avoid violation.
    if len(rules) > 1:
        if passed_at_deadline:
            cls = "passed"
            summary = f"All {len(clause_results)} goal clauses satisfied at deadline ({'; '.join(c['label'] for c in clause_results)})."
        elif (not is_reactive_policy) and run_kind != "original":
            cls = "open_loop_miss"
            summary = f"Open-loop missed {len(failing_clauses)}/{len(clause_results)} clauses: {'; '.join(c['label'] for c in failing_clauses)}."
        else:
            cls = "compound_miss"
            summary = f"Missed {len(failing_clauses)}/{len(clause_results)} goal clauses at deadline: {'; '.join(c['label'] for c in failing_clauses)}."
        return dict(
            rule_kind="compound",
            unit=None,
            target=None,
            tolerance=None,
            passed_at_deadline=passed_at_deadline,
            signed_error_at_deadline=None,
            margin_to_tol=None,
            first_in_tol_tick=None,
            first_in_tol_ms=None,
            grace_steps=0,
            first_return_to_tol_tick=None,
            first_return_to_tol_ms=None,
            late_by_ticks=None,
            late_by_ms=None,
            signed_error_after_grace=None,
            classification=cls,
            clauses=clause_results,
            failing_clauses=failing_clauses,
            summary=summary,
        )

    r0 = rules[0]
    kind = r0.get("kind")

    if kind == "joint":
        j0 = int(r0["a"])
        qa = int(m.jnt_qposadr[j0])
        is_hinge = int(m.jnt_type[j0]) == int(mj.mjtJoint.mjJNT_HINGE)
        target = float(r0["value"])
        tol = float(r0["tolerance"])
        scale_u = (180.0 / math.pi) if is_hinge else 100.0
        unit_lbl = "deg" if is_hinge else "cm"

        errs = (run["qpos"][:, qa] - target) * scale_u
        tol_u = tol * scale_u
        in_tol = np.abs(errs) <= tol_u
        in_idx = np.flatnonzero(in_tol)
        first_in_tick = int(in_idx[0]) if in_idx.size else None
        signed_deadline = float(errs[-1])
        abs_deadline = abs(signed_deadline)
        margin_to_tol = float(abs_deadline - tol_u)  # <= 0 means inside tolerance

        # Read-only post-deadline continuation (single joint rule only; never alters deadline verdict!)
        grace_steps = 0
        first_return_tick: int | None = None
        signed_after_grace: float | None = None
        if not passed_at_deadline and abs_deadline > tol_u:
            grace_steps = min(max(40, steps // 4), 200)
            d_ext = mj.MjData(m)
            mj.mj_setState(m, d_ext, run["final_state_vec"], STATE)
            mj.mj_forward(m, d_ext)
            if run_kind == "fixed_replay":
                last_u = run["ctrl"][-1].copy()
                def _apply_ext(d_cur, _k):
                    d_cur.ctrl[:] = last_u
            elif recipe.get("mode") in ("direct", "pd"):
                final_vals = list(recipe["values"])
                for row in recipe.get("schedule", []):
                    if int(row["tick"]) < steps:
                        final_vals = list(row["values"])
                ext_recipe = dict(
                    mode=recipe["mode"],
                    values=final_vals,
                    schedule=[],
                    **({"kp": recipe["kp"], "kd": recipe["kd"]} if recipe["mode"] == "pd" else {}),
                )
                _apply_ext = controller(m, ext_recipe, grace_steps)
            elif recipe.get("mode") == "learned":
                from hidden.learned_policy import load_frozen_policy
                pol_ext = load_frozen_policy(recipe, m)
                ext_phase = (int(recipe.get("phase_offset", 0)) + steps) % pol_ext.frame_skip
                _apply_ext = pol_ext.make_apply_fn(
                    m, grace_steps,
                    phase_offset=ext_phase,
                    held_ctrl=run["ctrl"][-1].copy(),
                )
            else:
                _apply_ext = controller(m, recipe, grace_steps)
            for ek in range(1, grace_steps + 1):
                _apply_ext(d_ext, ek - 1)
                mj.mj_step(m, d_ext)
                if np.any(d_ext.warning.number) or not np.isfinite(d_ext.qpos).all():
                    break
                err_e = float((d_ext.qpos[qa] - target) * scale_u)
                signed_after_grace = err_e
                if first_return_tick is None and abs(err_e) <= tol_u:
                    first_return_tick = steps + ek

        if passed_at_deadline:
            cls = "passed"
            summary = f"Met goal at deadline (signed error {signed_deadline:+.2f} {unit_lbl}, tol ±{tol_u:.2f} {unit_lbl})."
        elif (not is_reactive_policy) and run_kind != "original":
            cls = "open_loop_miss"
            summary = f"Open-loop missed by {signed_deadline:+.2f} {unit_lbl} (tol ±{tol_u:.2f} {unit_lbl})."
        elif first_return_tick is not None:
            late_ticks = first_return_tick - steps
            late_ms = round(late_ticks * dt * 1000.0, 2)
            cls = "missed_deadline_late_recovery"
            summary = (
                f"Missed deadline by {abs(margin_to_tol):.2f} {unit_lbl} ({signed_deadline:+.2f} {unit_lbl}), "
                f"then entered tolerance +{late_ms:.0f} ms later (tick {first_return_tick}; {signed_after_grace:+.2f} {unit_lbl} at +{grace_steps*dt*1000:.0f} ms)."
            )
        elif first_in_tick is not None:
            cls = "transient_overshoot"
            summary = (
                f"Entered tolerance at tick {first_in_tick} ({first_in_tick*dt*1000:.0f} ms), "
                f"then drifted outside ({signed_deadline:+.2f} {unit_lbl} at deadline)."
            )
        else:
            cls = "persistent_miss"
            summary = (
                f"Remained outside ±{tol_u:.2f} {unit_lbl} through deadline ({signed_deadline:+.2f} {unit_lbl}) "
                f"and +{grace_steps*dt*1000:.0f} ms grace window."
            )

        return dict(
            rule_kind="joint",
            unit=unit_lbl,
            target=round(target * scale_u, 4),
            tolerance=round(tol_u, 4),
            passed_at_deadline=passed_at_deadline,
            signed_error_at_deadline=round(signed_deadline, 4),
            margin_to_tol=round(margin_to_tol, 4),
            first_in_tol_tick=first_in_tick,
            first_in_tol_ms=round(first_in_tick * dt * 1000.0, 2) if first_in_tick is not None else None,
            grace_steps=grace_steps,
            first_return_to_tol_tick=first_return_tick,
            first_return_to_tol_ms=round(first_return_tick * dt * 1000.0, 2) if first_return_tick is not None else None,
            late_by_ticks=(first_return_tick - steps) if first_return_tick is not None else None,
            late_by_ms=round((first_return_tick - steps) * dt * 1000.0, 2) if first_return_tick is not None else None,
            signed_error_after_grace=round(signed_after_grace, 4) if signed_after_grace is not None else None,
            classification=cls,
            clauses=clause_results,
            failing_clauses=failing_clauses,
            summary=summary,
        )

    if kind == "topple":
        val = float(goal["rows"][0]["value"]) if goal and goal.get("rows") else 0.0
        target = float(r0["value"])
        margin = val - target
        cls = "passed" if passed_at_deadline else ("open_loop_miss" if (not is_reactive_policy and run_kind != "original") else "persistent_miss")
        return dict(
            rule_kind="topple",
            unit="deg",
            target=target,
            tolerance=0.0,
            passed_at_deadline=passed_at_deadline,
            signed_error_at_deadline=round(margin, 4),
            margin_to_tol=round(-margin, 4),
            first_in_tol_tick=None,
            first_in_tol_ms=None,
            grace_steps=0,
            first_return_to_tol_tick=None,
            first_return_to_tol_ms=None,
            late_by_ticks=None,
            late_by_ms=None,
            signed_error_after_grace=None,
            classification=cls,
            clauses=clause_results,
            failing_clauses=failing_clauses,
            summary=(
                f"Final tilt {val:.1f}° vs {target:.0f}° goal ({'PASS' if passed_at_deadline else 'FAIL'})."
            ),
        )

    if kind in ("move", "displace"):
        val = float(goal["rows"][0]["value"]) if goal and goal.get("rows") else 0.0
        target = float(r0["value"])
        margin = val - target
        cls = "passed" if passed_at_deadline else ("open_loop_miss" if (not is_reactive_policy and run_kind != "original") else "persistent_miss")
        axis = int(r0.get("axis", 0))
        ax_lbl = f" along {'-' if axis < 0 else '+'}{'XYZ'[abs(axis)-1]}" if axis else " (3D)"
        return dict(
            rule_kind=str(kind),
            unit="m",
            target=round(target, 4),
            tolerance=0.0 if kind == "move" else round(min(0.01, target * 0.1), 4),
            passed_at_deadline=passed_at_deadline,
            signed_error_at_deadline=round(margin, 4),
            margin_to_tol=round(-margin, 4) if kind == "move" else round(abs(margin) - min(0.01, target * 0.1), 4),
            first_in_tol_tick=None,
            first_in_tol_ms=None,
            grace_steps=0,
            first_return_to_tol_tick=None,
            first_return_to_tol_ms=None,
            late_by_ticks=None,
            late_by_ms=None,
            signed_error_after_grace=None,
            classification=cls,
            clauses=clause_results,
            failing_clauses=failing_clauses,
            summary=(
                f"Final displacement {val:.2f} m vs {'≥ ' if kind == 'move' else ''}{target:.2f} m{ax_lbl} ({'PASS' if passed_at_deadline else 'FAIL'})."
            ),
        )

    return dict(
        rule_kind=str(kind),
        passed_at_deadline=passed_at_deadline,
        classification="passed" if passed_at_deadline else "persistent_miss",
        clauses=clause_results,
        failing_clauses=failing_clauses,
        summary="Goal met at deadline." if passed_at_deadline else f"Goal not met at deadline ({clause_results[0]['label']}).",
    )


def validate_policy_provenance(
    m: mj.MjModel,
    snapshot: np.ndarray,
    recipe: dict[str, Any],
    saved_controls: list[np.ndarray] | np.ndarray,
    *,
    start_tick: int = 0,
    steps: int | None = None,
    tol_ctrl: float = 1e-10,
    tol_qpos: float = 1e-9,
    expected_final_qpos: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify a preserved `controller_recipe` by regenerating the unmodified trajectory and comparing per-tick commands."""
    ctrl_arr = np.asarray(saved_controls, dtype=np.float64)
    if ctrl_arr.ndim != 2 or ctrl_arr.shape[1] != m.nu:
        return dict(verified=False, reason="Saved control log shape does not match model actuators.")
    n_steps = int(steps) if steps is not None else int(ctrl_arr.shape[0] - start_tick)
    if start_tick < 0 or n_steps <= 0 or start_tick + n_steps > ctrl_arr.shape[0]:
        return dict(verified=False, reason="Controller recipe span does not fit inside the saved timeline.")

    try:
        apply_fn = controller(m, recipe, n_steps)
    except Exception as exc:
        from hidden.learned_policy import PolicyAssetError
        is_asset = isinstance(exc, PolicyAssetError)
        return dict(
            verified=False,
            asset_error=is_asset,
            reason=(str(exc) if is_asset else f"Controller recipe invalid for this model: {exc}"),
        )

    d = mj.MjData(m)
    mj.mj_setState(m, d, snapshot, STATE)
    mj.mj_forward(m, d)
    regen_ctrl = np.empty((n_steps, m.nu), dtype=np.float64)
    for k in range(n_steps):
        apply_fn(d, k)
        regen_ctrl[k] = d.ctrl
        mj.mj_step(m, d)
        if np.any(d.warning.number) or not np.isfinite(d.qpos).all():
            return dict(verified=False, reason="Regenerating trajectory from saved controller recipe was unstable.")

    target_ctrl = ctrl_arr[start_tick : start_tick + n_steps]
    max_ctrl_err = float(np.max(np.abs(regen_ctrl - target_ctrl))) if regen_ctrl.size else 0.0
    max_qpos_err = 0.0
    if expected_final_qpos is not None:
        max_qpos_err = float(np.max(np.abs(d.qpos - np.asarray(expected_final_qpos, dtype=np.float64))))

    if max_ctrl_err > tol_ctrl:
        return dict(
            verified=False,
            max_ctrl_err=max_ctrl_err,
            max_qpos_err=max_qpos_err,
            reason=f"Saved controller recipe did not reproduce the recorded commands (max ctrl diff {max_ctrl_err:.3e}).",
        )
    if max_qpos_err > tol_qpos:
        return dict(
            verified=False,
            max_ctrl_err=max_ctrl_err,
            max_qpos_err=max_qpos_err,
            reason=f"Saved controller recipe did not reproduce the final state (max qpos diff {max_qpos_err:.3e}).",
        )
    return dict(
        verified=True,
        max_ctrl_err=max_ctrl_err,
        max_qpos_err=max_qpos_err,
        reason=None,
    )


def _extract_observed_matrix(
    m: mj.MjModel,
    recipe: dict[str, Any],
    spec: dict[str, Any],
    qpos: np.ndarray,
    qvel: np.ndarray,
) -> tuple[np.ndarray | None, int]:
    """Build the exact state matrix observed by the controller and its observation cadence (`stride`)."""
    if spec.get("mode") == "learned":
        from hidden.learned_policy import load_frozen_policy
        pol = load_frozen_policy(recipe, m)
        return pol.extract_obs_trajectory(m, qpos, qvel), pol.frame_skip
    obs_list = spec["observations_used"]
    if not obs_list:
        return None, 1
    cols = []
    for item in obs_list:
        cols.append(qpos[:, item["qpos_adr"] : item["qpos_adr"] + 1])
        cols.append(qvel[:, item["dof_adr"] : item["dof_adr"] + 1])
    return np.concatenate(cols, axis=1), 1


def _downsample_indices(n: int, max_pts: int = 240) -> np.ndarray:
    if n <= max_pts:
        return np.arange(n, dtype=np.int64)
    idx = np.rint(np.linspace(0, n - 1, max_pts)).astype(np.int64)
    return np.unique(idx)


def _classify_regime(fixed_ok: bool | None, reactive_ok: bool | None) -> str:
    if fixed_ok is None or reactive_ok is None:
        return "unscored"
    if fixed_ok and reactive_ok:
        return "both_pass"
    if (not fixed_ok) and (not reactive_ok):
        return "both_fail"
    if (not fixed_ok) and reactive_ok:
        return "reactive_rescues"
    return "reactive_regresses"


def _validate_handover_tick(
    handover_tick: int | None,
    steps: int,
    frame_skip: int,
    phase_offset: int,
) -> int | None:
    if handover_tick is None:
        return None
    ht = int(handover_tick)
    require(0 <= ht <= steps, f"Handover tick must be in [0, {steps}] (got {ht}).")
    if frame_skip > 1 and 0 < ht < steps:
        require(
            (phase_offset + ht) % frame_skip == 0,
            f"Handover tick {ht} is not aligned with policy decision period (frame_skip={frame_skip}, phase={phase_offset}).",
        )
    return ht


def _make_handover_apply_fn(
    m: mj.MjModel,
    recipe: dict[str, Any],
    steps: int,
    orig_ctrl: np.ndarray,
    handover_tick: int,
    *,
    substeps: int = 1,
    timing_box: list[float] | None = None,
):
    """Command-substitution handover controller (NOT sensor latency).

    Holds the nominal `orig_ctrl[k]` for every tick `k < handover_tick`, then switches to live
    closed-loop policy execution on the actual intervened state from `k >= handover_tick` onward,
    preserving the exact decision phase.
    """
    if handover_tick >= steps:
        def _apply_fixed_all(d, k):
            d.ctrl[:] = orig_ctrl[k]
        return _apply_fixed_all

    if recipe.get("mode") == "learned":
        from hidden.learned_policy import load_frozen_policy
        pol = load_frozen_policy(recipe, m, substeps=substeps)
        base_phase = int(recipe.get("phase_offset", 0)) % pol.frame_skip
        live_phase = (base_phase + handover_tick) % pol.frame_skip
        live_held = orig_ctrl[handover_tick - 1].copy() if handover_tick > 0 else recipe.get("held_ctrl")
        live_fn = pol.make_apply_fn(
            m, steps - handover_tick,
            phase_offset=live_phase,
            held_ctrl=live_held,
            timing_box=timing_box,
        )
    else:
        full_fn = controller(m, recipe, steps, substeps=substeps)
        def live_fn(d, rel_k):
            full_fn(d, handover_tick + rel_k)

    def _apply_handover(d, k):
        if k < handover_tick:
            d.ctrl[:] = orig_ctrl[k]
        else:
            live_fn(d, k - handover_tick)

    return _apply_handover


def run_counterfactual_audit(
    m_base: mj.MjModel,
    snapshot: np.ndarray,
    start_tick: int,
    steps: int,
    recipe: dict[str, Any],
    intervention: dict[str, Any],
    *,
    stride: int = 1,
    rules: list[dict[str, Any]] | None = None,
    prompt: str | None = None,
    handover_tick: int | None = None,
    tol: float = DEFAULT_TOLERANCE,
    include_full_traces: bool = True,
    collect_frames: bool = True,
    recorded: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run synchronized Original, Fixed Replay (open-loop), Reactive, and optional Feedback Handover rollouts."""
    t0 = perf_counter()
    require(type(steps) is int and 1 <= steps <= 6000, "Audit horizon must be between 1 and 6000 solver steps.")
    require(type(stride) is int and stride >= 1, "Invalid audit frame stride.")
    if rules:
        validate(m_base, rules, steps)

    ctrl_spec = describe_controller_spec(m_base, recipe)
    is_reactive = bool(ctrl_spec["reactive"])
    frame_skip = int(ctrl_spec.get("frame_skip", 1))
    phase_off = int(recipe.get("phase_offset", 0)) % frame_skip
    ht = _validate_handover_tick(handover_tick, steps, frame_skip, phase_off)

    int_kind = str(intervention.get("kind", "body_mass_scale"))
    require(int_kind == "body_mass_scale", f"Unsupported intervention kind: {int_kind!r}.")
    body_id = int(intervention["body_id"])
    scale = float(intervention["scale"])
    m_int, int_meta = apply_mass_intervention(m_base, body_id, scale)

    # Check if any goal clause is a topple or move/displace goal so we record exact monitor coordinates!
    tilt_body_id = _first_topple_body(rules)
    move_rule = next((r for r in (rules or []) if r.get("kind") in ("move", "displace") and 0 < int(r["a"]) < m_base.nbody), None)
    move_body_id = int(move_rule["a"]) if move_rule is not None else None

    # 1. Original run on unmodified `m_base`
    t_orig0 = perf_counter()
    inf_ms_box = [0.0]
    if recipe.get("mode") == "learned":
        from hidden.learned_policy import load_frozen_policy
        _pol_orig = load_frozen_policy(recipe, m_base)
        apply_orig = _pol_orig.make_apply_fn(
            m_base, steps,
            phase_offset=int(recipe.get("phase_offset", 0)),
            held_ctrl=recipe.get("held_ctrl"),
            timing_box=inf_ms_box,
        )
    else:
        apply_orig = controller(m_base, recipe, steps)
    run_orig = _execute_and_verify_run(
        m_base, snapshot, steps, apply_orig,
        start_tick=start_tick, stride=stride, rules=rules,
        track_body_id=body_id, move_body_id=move_body_id, tilt_body_id=tilt_body_id,
        ctrl_spec=ctrl_spec, collect_frames=collect_frames,
    )
    _require_recorded_run(run_orig, recorded)
    orig_ms = (perf_counter() - t_orig0) * 1000.0

    # 2. Open-loop fixed replay on `m_int` using the EXACT per-tick commands recorded from `original`
    t_fix0 = perf_counter()
    orig_ctrl = run_orig["ctrl"]

    def _apply_fixed(d, k):
        d.ctrl[:] = orig_ctrl[k]

    run_fixed = _execute_and_verify_run(
        m_int, snapshot, steps, _apply_fixed,
        start_tick=start_tick, stride=stride, rules=rules,
        track_body_id=body_id, move_body_id=move_body_id, tilt_body_id=tilt_body_id,
        ctrl_spec=ctrl_spec, collect_frames=collect_frames,
    )
    fixed_ms = (perf_counter() - t_fix0) * 1000.0

    # 3. Closed-loop reactive execution (or open-loop direct rerun) on `m_int` using IDENTICAL recipe
    t_react0 = perf_counter()
    if recipe.get("mode") == "learned":
        from hidden.learned_policy import load_frozen_policy
        _pol_react = load_frozen_policy(recipe, m_int)
        apply_react = _pol_react.make_apply_fn(
            m_int, steps,
            phase_offset=int(recipe.get("phase_offset", 0)),
            held_ctrl=recipe.get("held_ctrl"),
            timing_box=inf_ms_box,
        )
    else:
        apply_react = controller(m_int, recipe, steps)
    run_react = _execute_and_verify_run(
        m_int, snapshot, steps, apply_react,
        start_tick=start_tick, stride=stride, rules=rules,
        track_body_id=body_id, move_body_id=move_body_id, tilt_body_id=tilt_body_id,
        ctrl_spec=ctrl_spec, collect_frames=collect_frames,
    )
    react_ms = (perf_counter() - t_react0) * 1000.0

    # 4. Optional Feedback Handover (command-substitution) run on `m_int`
    run_handover = None
    handover_ms_time = 0.0
    if ht is not None:
        t_ho0 = perf_counter()
        apply_ho = _make_handover_apply_fn(
            m_int, recipe, steps, orig_ctrl, ht, timing_box=inf_ms_box,
        )
        run_handover = _execute_and_verify_run(
            m_int, snapshot, steps, apply_ho,
            start_tick=start_tick, stride=stride, rules=rules,
            track_body_id=body_id, move_body_id=move_body_id, tilt_body_id=tilt_body_id,
            ctrl_spec=ctrl_spec, collect_frames=collect_frames,
        )
        handover_ms_time = (perf_counter() - t_ho0) * 1000.0

    dt = float(m_base.opt.timestep)
    obs_orig, obs_stride = _extract_observed_matrix(m_base, recipe, ctrl_spec, run_orig["qpos"], run_orig["qvel"])
    obs_react, _ = _extract_observed_matrix(m_int, recipe, ctrl_spec, run_react["qpos"], run_react["qvel"])

    # Separate policy observations (None for open-loop direct control!) from physical state divergence!
    # For frame_skip > 1 policies, check actual policy decision ticks honoring `phase_offset`.
    if obs_orig is not None and obs_react is not None:
        if obs_stride > 1:
            phase_off = int(recipe.get("phase_offset", 0)) % obs_stride
            first_dec = (obs_stride - phase_off) % obs_stride
            dec_ticks = np.arange(first_dec, steps, obs_stride, dtype=np.int64)
            dec_idx = _first_diff_index(obs_orig[dec_ticks], obs_react[dec_ticks], tol) if dec_ticks.size else None
            first_obs_tick = int(dec_ticks[dec_idx]) if dec_idx is not None else None
        else:
            first_obs_tick = _first_diff_index(obs_orig, obs_react, tol)
    else:
        first_obs_tick = None
    first_ctrl_tick = _first_diff_index(run_orig["ctrl"], run_react["ctrl"], tol) if is_reactive else None
    first_pos_vs_fixed_tick = _first_diff_index(run_fixed["qpos"], run_react["qpos"], tol)
    phys_state_orig = np.concatenate([run_orig["qpos"], run_orig["qvel"]], axis=1)
    phys_state_react = np.concatenate([run_react["qpos"], run_react["qvel"]], axis=1)
    first_state_vs_orig_tick = _first_diff_index(phys_state_orig, phys_state_react, tol)
    first_qpos_vs_orig_tick = _first_diff_index(run_orig["qpos"], run_react["qpos"], tol)

    # Distinct 3D path divergence for the selected intervened body (numerical + interpretable 1 mm threshold)
    first_body_path_vs_orig = _first_l2_diff_index(run_orig["xipos_track"], run_react["xipos_track"], tol)
    first_body_path_vs_fixed = _first_l2_diff_index(run_fixed["xipos_track"], run_react["xipos_track"], tol)
    first_body_1mm_vs_orig = _first_l2_diff_index(run_orig["xipos_track"], run_react["xipos_track"], PHYSICAL_SHIFT_TOL_M)
    first_body_1mm_vs_fixed = _first_l2_diff_index(run_fixed["xipos_track"], run_react["xipos_track"], PHYSICAL_SHIFT_TOL_M)
    max_body_shift_fixed_vs_orig_m = float(np.max(np.linalg.norm(run_fixed["xipos_track"] - run_orig["xipos_track"], axis=-1)))
    max_body_shift_react_vs_fixed_m = float(np.max(np.linalg.norm(run_react["xipos_track"] - run_fixed["xipos_track"], axis=-1)))

    max_qpos_diff_fixed_vs_orig = float(np.max(np.abs(run_fixed["qpos"] - run_orig["qpos"])))
    max_qpos_diff_react_vs_orig = float(np.max(np.abs(run_react["qpos"] - run_orig["qpos"])))
    max_qpos_diff_react_vs_fixed = float(np.max(np.abs(run_react["qpos"] - run_fixed["qpos"])))
    max_ctrl_diff_react_vs_orig = float(np.max(np.abs(run_react["ctrl"] - run_orig["ctrl"]))) if m_base.nu > 0 else 0.0

    # Primary plotted state/metric channel: prioritize visible goal channel (e.g., parcel tilt deg + 60 deg line)!
    plot_q_idx = 0
    plot_q_kind = "qpos"
    plot_q_label = "qpos[0]"
    plot_q_unit = "m"
    plot_coord_frame = "joint_qpos"
    plot_goal_target: float | None = None
    plot_goal_band: list[float] | None = None
    if tilt_body_id is not None and run_orig["tilt_deg"] is not None:
        tb_name = mj.mj_id2name(m_base, mj.mjtObj.mjOBJ_BODY, tilt_body_id) or f"body_{tilt_body_id}"
        plot_q_kind = "tilt_deg"
        plot_q_label = f"{tb_name} tilt"
        plot_q_unit = "deg"
        plot_coord_frame = "body_local_z_tilt"
        topple_rule = next(r for r in (rules or []) if r.get("kind") == "topple")
        plot_goal_target = float(topple_rule["value"])
        orig_series_full = run_orig["tilt_deg"]
        fixed_series_full = run_fixed["tilt_deg"]
        react_series_full = run_react["tilt_deg"]
        handover_series_full = run_handover["tilt_deg"] if run_handover is not None else None
    elif move_rule is not None and run_orig["move_xpos"] is not None:
        ax = int(move_rule.get("axis", 0))
        bname = mj.mj_id2name(m_base, mj.mjtObj.mjOBJ_BODY, move_body_id) or f"body_{move_body_id}"
        ax_lbl = f"{'-' if ax < 0 else '+'}{'XYZ'[abs(ax)-1]}" if ax else "3D"
        plot_q_kind = "move_m"
        plot_q_label = f"{bname} {ax_lbl} disp"
        plot_q_unit = "m"
        plot_coord_frame = "body_xpos"
        plot_goal_target = float(move_rule["value"])
        def _disp_series(xpos_arr):
            d0 = xpos_arr - xpos_arr[0]
            if ax:
                return d0[:, abs(ax) - 1] * (1.0 if ax > 0 else -1.0)
            return np.linalg.norm(d0, axis=-1)
        orig_series_full = _disp_series(run_orig["move_xpos"])
        fixed_series_full = _disp_series(run_fixed["move_xpos"])
        react_series_full = _disp_series(run_react["move_xpos"])
        handover_series_full = _disp_series(run_handover["move_xpos"]) if run_handover is not None else None
    else:
        if rules and rules[0].get("kind") == "joint":
            j0 = int(rules[0]["a"])
            plot_q_idx = int(m_base.jnt_qposadr[j0])
            jname = mj.mj_id2name(m_base, mj.mjtObj.mjOBJ_JOINT, j0) or f"joint_{j0}"
            plot_q_unit = "m" if int(m_base.jnt_type[j0]) == int(mj.mjtJoint.mjJNT_SLIDE) else "rad"
            plot_q_label = jname
            val_t = float(rules[0]["value"])
            tol_t = float(rules[0]["tolerance"])
            plot_goal_target = val_t
            plot_goal_band = [val_t - tol_t, val_t + tol_t]
        elif ctrl_spec["observations_used"] and "qpos_adr" in ctrl_spec["observations_used"][0]:
            o0 = ctrl_spec["observations_used"][0]
            plot_q_idx = int(o0["qpos_adr"])
            plot_q_label = o0["joint_name"]
            plot_q_unit = o0["target_unit"]
        elif m_base.njnt > 0:
            plot_q_idx = int(m_base.jnt_qposadr[0])
            plot_q_label = mj.mj_id2name(m_base, mj.mjtObj.mjOBJ_JOINT, 0) or "joint_0"
            plot_q_unit = "m" if int(m_base.jnt_type[0]) == int(mj.mjtJoint.mjJNT_SLIDE) else "rad"
        orig_series_full = run_orig["qpos"][:, plot_q_idx] if m_base.nq > 0 else np.zeros(steps + 1)
        fixed_series_full = run_fixed["qpos"][:, plot_q_idx] if m_base.nq > 0 else np.zeros(steps + 1)
        react_series_full = run_react["qpos"][:, plot_q_idx] if m_base.nq > 0 else np.zeros(steps + 1)
        handover_series_full = (
            (run_handover["qpos"][:, plot_q_idx] if m_base.nq > 0 else np.zeros(steps + 1))
            if run_handover is not None else None
        )

    # Primary plotted drive channel: choose the actuator with largest reactive difference (or first active drive)
    plot_u_idx = 0
    if m_base.nu > 0:
        u_diffs = np.max(np.abs(run_react["ctrl"] - run_orig["ctrl"]), axis=0)
        if float(np.max(u_diffs)) > tol:
            plot_u_idx = int(np.argmax(u_diffs))
        else:
            pd_idx = next((a.get("index", a.get("actuator_index", 0)) for a in ctrl_spec["action_units"] if a["controlled_mode"] in ("pd", "learned")), 0)
            plot_u_idx = int(pd_idx)
    plot_u_label = ctrl_spec["action_units"][plot_u_idx]["name"] if m_base.nu > 0 else "none"
    plot_u_unit = ctrl_spec["action_units"][plot_u_idx]["unit"] if m_base.nu > 0 else ""
    plot_u_range = ctrl_spec["action_units"][plot_u_idx]["ctrlrange"] if m_base.nu > 0 else None

    g_fixed = run_fixed["goal"]
    g_react = run_react["goal"]
    outcome_flipped = bool(g_fixed["ok"] != g_react["ok"]) if (g_fixed is not None and g_react is not None) else None
    regime = _classify_regime(g_fixed["ok"] if g_fixed else None, g_react["ok"] if g_react else None)

    # Deadline & margin analysis per run
    dl_orig = _analyze_deadline_margin(m_base, run_orig, recipe, rules, steps, dt, is_reactive_policy=is_reactive, run_kind="original")
    dl_fixed = _analyze_deadline_margin(m_int, run_fixed, recipe, rules, steps, dt, is_reactive_policy=False, run_kind="fixed_replay")
    dl_react = _analyze_deadline_margin(m_int, run_react, recipe, rules, steps, dt, is_reactive_policy=is_reactive, run_kind="reactive")
    dl_handover = (
        _analyze_deadline_margin(m_int, run_handover, recipe, rules, steps, dt, is_reactive_policy=is_reactive, run_kind="handover")
        if run_handover is not None else None
    )

    # Downsampled arrays for fast UI drawing; full-resolution arrays for exact export reconstruction!
    p_idx = _downsample_indices(steps + 1, max_pts=240)
    u_idx = _downsample_indices(steps, max_pts=240)
    path_idx = _downsample_indices(steps + 1, max_pts=120)

    def _run_payload(r: dict[str, Any], label: str, dl: dict[str, Any] | None) -> dict[str, Any]:
        payload: dict[str, Any] = dict(
            label=label,
            verification=r["verification"],
            goal=r["goal"],
            deadline=dl,
            saturation=r["saturation"],
            final_qpos=r["qpos"][-1].tolist(),
            final_qvel=r["qvel"][-1].tolist(),
            final_primary=float(r["qpos"][-1, plot_q_idx]) if m_base.nq > 0 else 0.0,
            path_mj=[[round(float(c), 5) for c in pt] for pt in r["xipos_track"][path_idx]] if r["xipos_track"] is not None else [],
        )
        if collect_frames:
            payload["frames"] = r["frames"]
        if include_full_traces:
            payload["ctrl"] = r["ctrl"].tolist()
            payload["qpos_end_to_end"] = r["qpos"].tolist()
            payload["qvel_end_to_end"] = r["qvel"].tolist()
            payload["body_xpos_end_to_end"] = r["xpos_track"].tolist() if r.get("xpos_track") is not None else []
            payload["body_com_xipos_end_to_end"] = r["xipos_track"].tolist() if r["xipos_track"] is not None else []
            payload["body_xipos_end_to_end"] = payload["body_com_xipos_end_to_end"]
        return payload

    def _to_ms(tk: int | None) -> float | None:
        return round(float(tk) * dt * 1000.0, 3) if tk is not None else None

    total_ms = (perf_counter() - t0) * 1000.0
    react_label = "Reactive" if is_reactive else "Direct rerun (open-loop)"

    out: dict[str, Any] = dict(
        format=AUDIT_FORMAT,
        version=AUDIT_VERSION,
        start_tick=int(start_tick),
        steps=int(steps),
        dt=dt,
        duration_s=round(steps * dt, 6),
        prompt=prompt,
        rules=rules or [],
        tolerance=float(tol),
        physical_shift_tol_m=PHYSICAL_SHIFT_TOL_M,
        tick_convention=(
            "State index k (0..steps) is the state after solver step k (t = k*dt; k=0 is initial snapshot at start_tick). "
            "Command index k (0..steps-1) is the control applied at state k to advance to state k+1."
        ),
        controller_spec=ctrl_spec,
        intervention=int_meta,
        regime=regime,
        divergence=dict(
            policy_observation_available=is_reactive,
            first_observation_tick_vs_original=first_obs_tick,
            first_observation_ms_vs_original=_to_ms(first_obs_tick),
            first_physical_state_tick_vs_original=first_state_vs_orig_tick,
            first_physical_state_ms_vs_original=_to_ms(first_state_vs_orig_tick),
            first_state_tick_vs_original=first_qpos_vs_orig_tick,
            first_state_ms_vs_original=_to_ms(first_qpos_vs_orig_tick),
            first_control_tick_vs_original=first_ctrl_tick,
            first_control_ms_vs_original=_to_ms(first_ctrl_tick),
            first_position_tick_vs_fixed=first_pos_vs_fixed_tick,
            first_position_ms_vs_fixed=_to_ms(first_pos_vs_fixed_tick),
            first_body_path_tick_vs_original=first_body_path_vs_orig,
            first_body_path_ms_vs_original=_to_ms(first_body_path_vs_orig),
            first_body_path_tick_vs_fixed=first_body_path_vs_fixed,
            first_body_path_ms_vs_fixed=_to_ms(first_body_path_vs_fixed),
            first_body_1mm_tick_vs_original=first_body_1mm_vs_orig,
            first_body_1mm_ms_vs_original=_to_ms(first_body_1mm_vs_orig),
            first_body_1mm_tick_vs_fixed=first_body_1mm_vs_fixed,
            first_body_1mm_ms_vs_fixed=_to_ms(first_body_1mm_vs_fixed),
            max_body_shift_fixed_vs_original_m=round(max_body_shift_fixed_vs_orig_m, 6),
            max_body_shift_reactive_vs_fixed_m=round(max_body_shift_react_vs_fixed_m, 6),
            outcome_flipped_vs_fixed=outcome_flipped,
            max_qpos_diff_fixed_vs_original=max_qpos_diff_fixed_vs_orig,
            max_qpos_diff_reactive_vs_original=max_qpos_diff_react_vs_orig,
            max_qpos_diff_reactive_vs_fixed=max_qpos_diff_react_vs_fixed,
            max_ctrl_diff_reactive_vs_original=max_ctrl_diff_react_vs_orig,
            endpoint_delta_fixed_vs_original=(
                float(run_fixed["qpos"][-1, plot_q_idx] - run_orig["qpos"][-1, plot_q_idx]) if m_base.nq > 0 else 0.0
            ),
            endpoint_delta_reactive_vs_original=(
                float(run_react["qpos"][-1, plot_q_idx] - run_orig["qpos"][-1, plot_q_idx]) if m_base.nq > 0 else 0.0
            ),
        ),
        plot=dict(
            primary_q_kind=plot_q_kind,
            primary_q_label=plot_q_label,
            primary_q_unit=plot_q_unit,
            coordinate_frame=plot_coord_frame,
            primary_q_idx=plot_q_idx,
            goal_target=plot_goal_target,
            goal_band=plot_goal_band,
            state_ticks=[int(k) for k in p_idx.tolist()],
            state_time_s=[round(float(k) * dt, 5) for k in p_idx.tolist()],
            original_q=[float(v) for v in orig_series_full[p_idx]],
            fixed_q=[float(v) for v in fixed_series_full[p_idx]],
            reactive_q=[float(v) for v in react_series_full[p_idx]],
            **({
                "handover_q": [float(v) for v in handover_series_full[p_idx]],
                "handover_tick": ht,
                "handover_ms": _to_ms(ht),
            } if handover_series_full is not None else {}),
            primary_u_idx=plot_u_idx,
            primary_u_label=plot_u_label,
            primary_u_unit=plot_u_unit,
            primary_u_range=plot_u_range,
            ctrl_ticks=[int(k) for k in u_idx.tolist()],
            ctrl_time_s=[round(float(k) * dt, 5) for k in u_idx.tolist()],
            original_u=[float(v) for v in run_orig["ctrl"][u_idx, plot_u_idx]] if m_base.nu > 0 else [],
            reactive_u=[float(v) for v in run_react["ctrl"][u_idx, plot_u_idx]] if m_base.nu > 0 else [],
            **({
                "handover_u": [float(v) for v in run_handover["ctrl"][u_idx, plot_u_idx]] if m_base.nu > 0 else [],
            } if run_handover is not None else {}),
        ),
        runs=dict(
            original=_run_payload(run_orig, "Original", dl_orig),
            fixed_replay=_run_payload(run_fixed, "Fixed replay", dl_fixed),
            reactive=_run_payload(run_react, react_label, dl_react),
            **({
                "handover": _run_payload(run_handover, f"Handover @ {round(ht * dt * 1000.0):d} ms", dl_handover),
            } if run_handover is not None else {}),
        ),
        handover=(
            dict(
                tick=ht,
                ms=_to_ms(ht),
                decisions=len(range((-phase_off) % frame_skip, ht, frame_skip)),
                frame_skip=frame_skip,
                point_mj=[round(float(c), 5) for c in run_handover["xpos_track"][ht]] if run_handover["xpos_track"] is not None else None,
                first_control_tick_vs_fixed=_first_diff_index(run_fixed["ctrl"], run_handover["ctrl"], tol),
                first_control_ms_vs_fixed=_to_ms(_first_diff_index(run_fixed["ctrl"], run_handover["ctrl"], tol)),
                first_position_tick_vs_fixed=_first_diff_index(run_fixed["qpos"], run_handover["qpos"], tol),
                first_position_ms_vs_fixed=_to_ms(_first_diff_index(run_fixed["qpos"], run_handover["qpos"], tol)),
                goal_ok=run_handover["goal"]["ok"] if run_handover["goal"] else None,
                replay_ok=run_handover["verification"]["ok"],
                regime_vs_fixed=_classify_regime(g_fixed["ok"] if g_fixed else None, run_handover["goal"]["ok"] if run_handover["goal"] else None),
                note="Command substitution experiment (holds nominal commands before handover); does not model sensor latency.",
            )
            if run_handover is not None else None
        ),
        timings_ms=dict(
            original=round(orig_ms, 2),
            fixed_replay=round(fixed_ms, 2),
            reactive=round(react_ms, 2),
            **({"handover": round(handover_ms_time, 2)} if run_handover is not None else {}),
            inference=round(inf_ms_box[0], 3),
            total=round(total_ms, 2),
        ),
    )
    if include_full_traces:
        out["initial_state"] = _snapshot_to_initial_state_dict(m_base, snapshot)
        out["state_ticks_full"] = list(range(steps + 1))
        out["state_time_s_full"] = [round(k * dt, 8) for k in range(steps + 1)]
    return out


def run_counterfactual_sweep(
    m_base: mj.MjModel,
    snapshot: np.ndarray,
    start_tick: int,
    steps: int,
    recipe: dict[str, Any],
    body_id: int,
    scales: list[float] | tuple[float, ...] = DEFAULT_SWEEP_SCALES,
    *,
    rules: list[dict[str, Any]] | None = None,
    tol: float = DEFAULT_TOLERANCE,
    recorded: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Discrete mass sweep reporting all 4 outcome regimes without extrapolation."""
    t0 = perf_counter()
    require(len(scales) >= 1 and len(scales) <= 25, "Sweep accepts between 1 and 25 scale values.")
    rows = []
    counts = dict(both_pass=0, both_fail=0, reactive_rescues=0, reactive_regresses=0, unscored=0)
    for sc in scales:
        res = run_counterfactual_audit(
            m_base, snapshot, start_tick, steps, recipe,
            dict(kind="body_mass_scale", body_id=int(body_id), scale=float(sc)),
            stride=max(1, steps),
            rules=rules,
            tol=tol,
            include_full_traces=False,
            collect_frames=False,
            recorded=recorded,
        )
        rf = res["runs"]["fixed_replay"]
        rr = res["runs"]["reactive"]
        div = res["divergence"]
        reg = res["regime"]
        counts[reg] = counts.get(reg, 0) + 1
        rows.append(dict(
            scale=float(sc),
            mass_kg=res["intervention"]["intervened_mass_kg"],
            fixed_final=rf["final_primary"],
            reactive_final=rr["final_primary"],
            fixed_ok=rf["goal"]["ok"] if rf["goal"] else None,
            reactive_ok=rr["goal"]["ok"] if rr["goal"] else None,
            fixed_loss=rf["goal"]["loss"] if rf["goal"] else None,
            reactive_loss=rr["goal"]["loss"] if rr["goal"] else None,
            fixed_replay_ok=rf["verification"]["ok"],
            reactive_replay_ok=rr["verification"]["ok"],
            first_obs_tick=div["first_observation_tick_vs_original"],
            first_ctrl_tick=div["first_control_tick_vs_original"],
            first_pos_tick=div["first_position_tick_vs_fixed"],
            outcome_flipped=div["outcome_flipped_vs_fixed"],
            regime=reg,
        ))

    # Check whether pass/fail reverses non-monotonically across sorted scales
    def _is_nonmonotonic(seq: list[bool | None]) -> bool:
        clean = [v for v in seq if v is not None]
        transitions = sum(1 for a, b in zip(clean, clean[1:]) if a != b)
        return transitions >= 2

    bname = mj.mj_id2name(m_base, mj.mjtObj.mjOBJ_BODY, int(body_id)) or f"body_{body_id}"
    return dict(
        body_id=int(body_id),
        body_name=bname,
        base_mass_kg=round(float(m_base.body_mass[int(body_id)]), 6),
        steps=int(steps),
        dt=float(m_base.opt.timestep),
        rows=rows,
        regime_counts=counts,
        non_monotonic_fixed=_is_nonmonotonic([r["fixed_ok"] for r in rows]),
        non_monotonic_reactive=_is_nonmonotonic([r["reactive_ok"] for r in rows]),
        elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
    )


def run_handover_sweep(
    m_base: mj.MjModel,
    snapshot: np.ndarray,
    start_tick: int,
    steps: int,
    recipe: dict[str, Any],
    intervention: dict[str, Any],
    handover_ticks: list[int] | tuple[int, ...] | None = None,
    *,
    rules: list[dict[str, Any]] | None = None,
    tol: float = DEFAULT_TOLERANCE,
    recorded: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Sweep feedback handover timestamps (command substitution) without assuming monotonicity."""
    t0 = perf_counter()
    require(type(steps) is int and 1 <= steps <= 6000, "Handover sweep horizon must be in [1, 6000].")
    if rules:
        validate(m_base, rules, steps)
    ctrl_spec = describe_controller_spec(m_base, recipe)
    body_id = int(intervention["body_id"])
    scale = float(intervention["scale"])
    m_int, int_meta = apply_mass_intervention(m_base, body_id, scale)
    dt_base = float(m_base.opt.timestep)
    frame_skip = int(ctrl_spec.get("frame_skip", 1))
    phase_off = int(recipe.get("phase_offset", 0)) % frame_skip
    tilt_body_id = _first_topple_body(rules)
    move_rule = next((r for r in (rules or []) if r.get("kind") in ("move", "displace") and 0 < int(r["a"]) < m_base.nbody), None)
    move_body_id = int(move_rule["a"]) if move_rule is not None else None

    if handover_ticks is None:
        if frame_skip == 5 and steps == 250 and phase_off == 0:
            ticks_use = [0, 5, 35, 40, 45, 50, 60, 75, 100, 125, 250]
        else:
            first_dec = (frame_skip - phase_off) % frame_skip
            cand = [0] + list(range(first_dec, steps, frame_skip)) + [steps]
            cand = sorted(set(cand))
            if len(cand) > 12:
                idx = np.unique(np.rint(np.linspace(0, len(cand) - 1, 12)).astype(int))
                ticks_use = [cand[i] for i in idx]
            else:
                ticks_use = cand
    else:
        ticks_use = [int(_validate_handover_tick(int(t), steps, frame_skip, phase_off)) for t in handover_ticks]

    # Run unmodified baseline once to get the nominal command log
    r_nom = _execute_and_verify_run(
        m_base, snapshot, steps, controller(m_base, recipe, steps),
        start_tick=start_tick, stride=steps, rules=rules,
        track_body_id=body_id, move_body_id=move_body_id, tilt_body_id=tilt_body_id,
        ctrl_spec=ctrl_spec, collect_frames=False,
    )
    _require_recorded_run(r_nom, recorded)
    orig_ctrl = r_nom["ctrl"]
    nom_val = float(r_nom["goal"]["rows"][0]["value"]) if (r_nom["goal"] and r_nom["goal"].get("rows") and r_nom["goal"]["rows"][0].get("value") is not None) else float(r_nom["qpos"][-1, 0])

    rows = []
    for ht in ticks_use:
        apply_ho = _make_handover_apply_fn(m_int, recipe, steps, orig_ctrl, ht)
        r_ho = _execute_and_verify_run(
            m_int, snapshot, steps, apply_ho,
            start_tick=start_tick, stride=steps, rules=rules,
            track_body_id=body_id, move_body_id=move_body_id, tilt_body_id=tilt_body_id,
            ctrl_spec=ctrl_spec, collect_frames=False,
        )
        val = float(r_ho["goal"]["rows"][0]["value"]) if (r_ho["goal"] and r_ho["goal"].get("rows") and r_ho["goal"]["rows"][0].get("value") is not None) else float(r_ho["qpos"][-1, 0])
        first_c = _first_diff_index(orig_ctrl, r_ho["ctrl"], tol)
        rows.append(dict(
            handover_tick=ht,
            handover_ms=round(ht * dt_base * 1000.0, 2),
            decisions=len(range((-phase_off) % frame_skip, ht, frame_skip)),
            goal_ok=r_ho["goal"]["ok"] if r_ho["goal"] else None,
            primary_value=round(val, 4),
            loss=round(float(r_ho["goal"]["loss"]), 5) if r_ho["goal"] else None,
            replay_ok=r_ho["verification"]["ok"],
            first_ctrl_tick_vs_fixed=first_c,
        ))

    clean_oks = [r["goal_ok"] for r in rows if r["goal_ok"] is not None]
    non_monotonic = sum(1 for a, b in zip(clean_oks, clean_oks[1:]) if a != b) >= 2
    return dict(
        intervention=int_meta,
        start_tick=int(start_tick),
        steps=int(steps),
        dt=dt_base,
        frame_skip=frame_skip,
        control_hz=round(1.0 / (dt_base * frame_skip), 2),
        nominal_ok=r_nom["goal"]["ok"] if r_nom["goal"] else None,
        nominal_value=round(nom_val, 4),
        nominal_replay_ok=r_nom["verification"]["ok"],
        rows=rows,
        non_monotonic=non_monotonic,
        note="Command substitution sweep: nominal commands held strictly before handover, then live feedback thereafter. Does not model sensor latency or establish a universal recovery cutoff.",
        elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
    )


def run_counterfactual_stability(
    m_base: mj.MjModel,
    snapshot: np.ndarray,
    start_tick: int,
    steps: int,
    recipe: dict[str, Any],
    intervention: dict[str, Any],
    *,
    factors: tuple[int, ...] = DEFAULT_STABILITY_FACTORS,
    rules: list[dict[str, Any]] | None = None,
    handover_tick: int | None = None,
    recorded: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check sensitivity to MuJoCo integration frequency (1x / 2x / 4x substeps) at a FROZEN control period.

    Holds physical horizon, initial snapshot, physical parameters, goal, and controller update period
    strictly fixed. Reports unmodified baseline, recorded 1x fixed replay, freshly rematched fixed
    replay, reactive execution, and (when requested) handover execution separately at every frequency.
    """
    t0 = perf_counter()
    require(type(steps) is int and 1 <= steps <= 6000, "Stability check horizon must be between 1 and 6000 steps.")
    require(len(factors) >= 2 and all(type(f) is int and 1 <= f <= 8 for f in factors),
            "Substep factors must be integers in [1, 8].")
    require(factors[0] == 1, "Reference substep factor (factors[0]) must be 1.")
    require(len(set(factors)) == len(factors), "Substep factors must be distinct.")
    if rules:
        validate(m_base, rules, steps)

    ctrl_spec = describe_controller_spec(m_base, recipe)
    body_id = int(intervention["body_id"])
    scale = float(intervention["scale"])
    dt_base = float(m_base.opt.timestep)
    frame_skip = int(ctrl_spec.get("frame_skip", 1))
    phase_off = int(recipe.get("phase_offset", 0)) % frame_skip
    ht = _validate_handover_tick(handover_tick, steps, frame_skip, phase_off)
    phys_base_hz = round(1.0 / dt_base, 2)
    ctrl_hz = round(1.0 / (dt_base * frame_skip), 2)
    tilt_body_id = _first_topple_body(rules)

    recorded_1x_ctrl: np.ndarray | None = None
    settings_out = []

    for factor in factors:
        m_nom_f = copy(m_base)
        m_nom_f.opt.timestep = dt_base / factor
        m_int_f, int_meta = apply_mass_intervention(m_base, body_id, scale)
        m_int_f.opt.timestep = dt_base / factor

        # 1. Freshly matched baseline at this integration frequency (1.0x mass)
        r_nom = _execute_and_verify_run(
            m_nom_f, snapshot, steps, controller(m_nom_f, recipe, steps, substeps=factor),
            start_tick=start_tick, stride=steps, rules=rules,
            track_body_id=body_id, tilt_body_id=tilt_body_id,
            ctrl_spec=ctrl_spec, collect_frames=False, substeps=factor,
        )
        nom_ctrl_f = r_nom["ctrl"]
        if factor == factors[0]:
            _require_recorded_run(r_nom, recorded)
            recorded_1x_ctrl = nom_ctrl_f.copy()
        assert recorded_1x_ctrl is not None

        # 2. Intervened model replaying the original 1x recorded command log
        def _apply_rec(d, k, log=recorded_1x_ctrl):
            d.ctrl[:] = log[k]

        r_fix_same = _execute_and_verify_run(
            m_int_f, snapshot, steps, _apply_rec,
            start_tick=start_tick, stride=steps, rules=rules,
            track_body_id=body_id, tilt_body_id=tilt_body_id,
            ctrl_spec=ctrl_spec, collect_frames=False, substeps=factor,
        )

        # 3. Intervened model replaying the freshly matched baseline command log at this frequency
        def _apply_rematch(d, k, log=nom_ctrl_f):
            d.ctrl[:] = log[k]

        r_fix_rematch = _execute_and_verify_run(
            m_int_f, snapshot, steps, _apply_rematch,
            start_tick=start_tick, stride=steps, rules=rules,
            track_body_id=body_id, tilt_body_id=tilt_body_id,
            ctrl_spec=ctrl_spec, collect_frames=False, substeps=factor,
        )

        # 4. Intervened model executing the identical controller reactively at the FROZEN control period
        r_react = _execute_and_verify_run(
            m_int_f, snapshot, steps, controller(m_int_f, recipe, steps, substeps=factor),
            start_tick=start_tick, stride=steps, rules=rules,
            track_body_id=body_id, tilt_body_id=tilt_body_id,
            ctrl_spec=ctrl_spec, collect_frames=False, substeps=factor,
        )

        # 5. Optional Feedback Handover at this rate (both rate-matched nominal log and 1x nominal log)
        r_ho_rem = None
        r_ho_same = None
        if ht is not None:
            r_ho_rem = _execute_and_verify_run(
                m_int_f, snapshot, steps,
                _make_handover_apply_fn(m_int_f, recipe, steps, nom_ctrl_f, ht, substeps=factor),
                start_tick=start_tick, stride=steps, rules=rules,
                track_body_id=body_id, tilt_body_id=tilt_body_id,
                ctrl_spec=ctrl_spec, collect_frames=False, substeps=factor,
            )
            r_ho_same = _execute_and_verify_run(
                m_int_f, snapshot, steps,
                _make_handover_apply_fn(m_int_f, recipe, steps, recorded_1x_ctrl, ht, substeps=factor),
                start_tick=start_tick, stride=steps, rules=rules,
                track_body_id=body_id, tilt_body_id=tilt_body_id,
                ctrl_spec=ctrl_spec, collect_frames=False, substeps=factor,
            )

        def _pack(r: dict[str, Any]) -> dict[str, Any]:
            val = float(r["goal"]["rows"][0]["value"]) if (r["goal"] and r["goal"].get("rows") and r["goal"]["rows"][0].get("value") is not None) else float(r["qpos"][-1, 0])
            return dict(
                ok=r["goal"]["ok"] if r["goal"] else None,
                loss=round(float(r["goal"]["loss"]), 5) if r["goal"] else None,
                primary_value=round(val, 4),
                replay_ok=r["verification"]["ok"],
            )

        row_entry = dict(
            substeps=int(factor),
            physics_hz=round(phys_base_hz * factor, 2),
            control_hz=ctrl_hz,
            frame_skip=frame_skip,
            dt_physics=dt_base / factor,
            dt_control=dt_base * frame_skip,
            baseline=_pack(r_nom),
            fixed_same_log=_pack(r_fix_same),
            fixed_rematched=_pack(r_fix_rematch),
            reactive=_pack(r_react),
            regime_same_log=_classify_regime(
                r_fix_same["goal"]["ok"] if r_fix_same["goal"] else None,
                r_react["goal"]["ok"] if r_react["goal"] else None,
            ),
        )
        if r_ho_rem is not None and r_ho_same is not None:
            row_entry["handover_rematched"] = _pack(r_ho_rem)
            row_entry["handover_same_log"] = _pack(r_ho_same)
        settings_out.append(row_entry)

    all_replays_ok = all(
        s["baseline"]["replay_ok"]
        and s["fixed_same_log"]["replay_ok"]
        and s["fixed_rematched"]["replay_ok"]
        and s["reactive"]["replay_ok"]
        and (ht is None or (s["handover_rematched"]["replay_ok"] and s["handover_same_log"]["replay_ok"]))
        for s in settings_out
    )

    if not rules:
        warnings = []
        if not all_replays_ok:
            warnings.append("One or more stability rollouts failed native replay verification.")
        warnings.append(
            "No goal rules defined — showing raw measurements across integration frequencies; define a goal to evaluate pass/fail stability."
        )
        return dict(
            status="REPLAY_MISMATCH" if not all_replays_ok else "UNSCORED",
            agreement_count=None,
            same_log_agreement_count=None,
            total_settings=len(settings_out),
            all_replays_ok=all_replays_ok,
            baseline_stable=None,
            fixed_same_log_stable=None,
            fixed_rematched_stable=None,
            reactive_stable=None,
            handover_rematched_stable=None,
            handover_same_log_stable=None,
            same_log_stable=None,
            paired_effect_stable=None,
            handover_tick=ht,
            handover_ms=round(ht * dt_base * 1000.0, 2) if ht is not None else None,
            intervention=int_meta,
            control_hz=ctrl_hz,
            horizon_s=round(steps * dt_base, 6),
            settings=settings_out,
            warnings=warnings,
            disclaimer="Numerical agreement checks solver integration sensitivity inside MuJoCo only; it does not establish physical real-world correctness.",
            elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
        )

    base_oks = [s["baseline"]["ok"] for s in settings_out]
    fix_same_oks = [s["fixed_same_log"]["ok"] for s in settings_out]
    fix_rem_oks = [s["fixed_rematched"]["ok"] for s in settings_out]
    react_oks = [s["reactive"]["ok"] for s in settings_out]
    ho_rem_oks = [s["handover_rematched"]["ok"] for s in settings_out] if ht is not None else None
    ho_same_oks = [s["handover_same_log"]["ok"] for s in settings_out] if ht is not None else None

    # Separate explicit same-log metric vs all-displayed-columns metric (including handover when requested)
    same_log_tuples = [(s["baseline"]["ok"], s["fixed_same_log"]["ok"], s["reactive"]["ok"]) for s in settings_out]
    same_log_agree = sum(1 for tup in same_log_tuples if tup == same_log_tuples[0])
    all_col_tuples = [
        (
            s["baseline"]["ok"],
            s["fixed_same_log"]["ok"],
            s["fixed_rematched"]["ok"],
            s["reactive"]["ok"],
            *(((s["handover_rematched"]["ok"], s["handover_same_log"]["ok"]) if ht is not None else ())),
        )
        for s in settings_out
    ]
    all_col_agree = sum(1 for tup in all_col_tuples if tup == all_col_tuples[0])

    baseline_stable = len(set(base_oks)) <= 1
    fixed_same_stable = len(set(fix_same_oks)) <= 1
    fixed_rematched_stable = len(set(fix_rem_oks)) <= 1
    reactive_stable = len(set(react_oks)) <= 1
    handover_rem_stable = (len(set(ho_rem_oks)) <= 1) if ho_rem_oks is not None else None
    handover_same_stable = (len(set(ho_same_oks)) <= 1) if ho_same_oks is not None else None
    same_log_stable = (same_log_agree == len(settings_out)) and all_replays_ok
    paired_effect_stable = (all_col_agree == len(settings_out)) and all_replays_ok

    warnings = []
    if not all_replays_ok:
        warnings.append("One or more stability rollouts failed native replay verification.")
    if not baseline_stable:
        warnings.append(
            "Unmodified baseline outcome changes at higher integration frequency; do not attribute the difference solely to the intervention."
        )
    if not reactive_stable:
        warnings.append("Reactive controller outcome flips across integration frequencies.")
    if not fixed_same_stable and not fixed_rematched_stable:
        warnings.append("Both 1×-log and rate-matched fixed-command replay outcomes change across integration frequencies.")
    elif not fixed_same_stable:
        warnings.append("Fixed-command replay (1× recorded log) outcome changes across integration frequencies.")
    elif not fixed_rematched_stable:
        warnings.append("Rate-matched fixed-command replay outcome changes across integration frequencies.")
    if handover_rem_stable is False:
        warnings.append(f"Handover ({round(ht * dt_base * 1000.0):d} ms, rate-matched nominal log) outcome flips across integration frequencies.")
    if handover_same_stable is False:
        warnings.append(f"Handover ({round(ht * dt_base * 1000.0):d} ms, 1× recorded log) outcome flips across integration frequencies.")

    if not all_replays_ok:
        status = "REPLAY_MISMATCH"
    elif paired_effect_stable:
        status = "STABLE"
    else:
        status = "SENSITIVE"

    return dict(
        status=status,
        agreement_count=int(all_col_agree),
        same_log_agreement_count=int(same_log_agree),
        total_settings=len(settings_out),
        all_replays_ok=all_replays_ok,
        baseline_stable=baseline_stable,
        fixed_same_log_stable=fixed_same_stable,
        fixed_rematched_stable=fixed_rematched_stable,
        reactive_stable=reactive_stable,
        handover_rematched_stable=handover_rem_stable,
        handover_same_log_stable=handover_same_stable,
        same_log_stable=same_log_stable,
        paired_effect_stable=paired_effect_stable,
        handover_tick=ht,
        handover_ms=round(ht * dt_base * 1000.0, 2) if ht is not None else None,
        intervention=int_meta,
        control_hz=ctrl_hz,
        horizon_s=round(steps * dt_base, 6),
        settings=settings_out,
        warnings=warnings,
        disclaimer="Numerical agreement checks solver integration sensitivity inside MuJoCo only; it does not establish physical real-world correctness.",
        elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
    )
