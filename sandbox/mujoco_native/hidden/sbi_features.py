"""Task 2 SBI Feature Extraction, Canonical Term Codec, Held-Out Combination Split, and On-the-Fly Data Generator.

All observation features are computed strictly from PUBLIC quantities:
  - Public/fitted model `m_fit` (geometry, masses, joint axes/limits, actuator scales),
  - Executed command sequence(s) `(ticks, u)`,
  - Observed body COM positions `y_obs` (possibly noisy),
  - Predicted trajectory `(x_pred, q_pred, v_pred)` from `m_fit` and residual `y_obs - x_pred`.
No private state, private mass shift, or private threshold ever enters the feature extractor.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import math
from typing import Any

import mujoco as mj
import mujoco.rollout as mj_rollout
import numpy as np

from blind_panel import path as gym_xml_path
from v2_adapter import moving_bodies
from .effects import (
    EffectSet,
    EffectTerm,
    WHAT_TYPES as WHAT_LIST,
    WHAT_TO_ID,
    WHEN_TYPES as WHEN_LIST,
    WHEN_TO_ID,
    WHERE_TYPES as WHERE_LIST,
    WHERE_TO_ID,
    sample_effect_set,
)
from .fast_sim import apply_initial_state, build_control_array, rollout_tracks_c
from .machine_gen import FAMILIES as PROC_FAMILIES, generate_machine

# ---------------------------------------------------------------------------
# Train / Dev / Held-out Machine & Combination Splits (STRICTLY DISJOINT)
# ---------------------------------------------------------------------------
# Standard machines split: 5 used in training mix, 4 strictly HELD OUT for SBI evaluation!
TRAIN_STD_MACHINES = ("inverted_pendulum", "reacher", "pusher_v5", "swimmer", "ant")
HELDOUT_STD_MACHINES = ("inverted_double_pendulum", "half_cheetah", "hopper", "walker2d_v5")

# Procedural machine seed ranges (strictly disjoint):
TRAIN_PROC_SEED_RANGE = (100000, 149999)
VAL_PROC_SEED_RANGE = (250000, 259999)
HELDOUT_PROC_SEED_RANGE = (260000, 269999)  # Dev-held-out procedural machines for Gate B

# Held-out multi-term combinations NEVER seen together during SBI training!
# Any 2- or 3-term training world containing one of these unordered `what` pairs or `where` pairs is rejected.
HELDOUT_WHAT_PAIRS = frozenset({
    frozenset(("pull", "field")),
    frozenset(("resist", "push")),
    frozenset(("twist", "pull")),
})
HELDOUT_WHERE_PAIRS = frozenset({
    frozenset(("pair", "region")),
})

MAX_SLOTS = 3
NODE_STATIC_DIM = 16
TS_CHAN_DIM = 22
N_TICKS = 18


def is_heldout_combination(terms: tuple[EffectTerm, ...] | list[EffectTerm]) -> bool:
    """Return True if a multi-term sentence contains a withheld training pair."""
    if len(terms) < 2:
        return False
    for i in range(len(terms)):
        for j in range(i + 1, len(terms)):
            if frozenset((terms[i].what, terms[j].what)) in HELDOUT_WHAT_PAIRS:
                return True
            if frozenset((terms[i].where, terms[j].where)) in HELDOUT_WHERE_PAIRS:
                return True
    return False


def canonical_sort_terms(terms: tuple[EffectTerm, ...] | list[EffectTerm]) -> tuple[EffectTerm, ...]:
    """Deterministic ordering of multi-term sentences to remove permutation ambiguity in NLL."""
    return tuple(
        sorted(
            terms,
            key=lambda t: (
                WHERE_TO_ID[t.where],
                int(t.idx),
                int(t.idx2),
                int(t.axis),
                WHEN_TO_ID[t.when],
                WHAT_TO_ID[t.what],
                float(t.threshold),
            ),
        )
    )


def get_machine_parts(m: mj.MjModel) -> tuple[list[int], list[int]]:
    """Return `(hinge_slide_joints, moving_body_ids)` in deterministic public order."""
    joints = [
        j for j in range(m.njnt)
        if int(m.jnt_type[j]) in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE)
    ]
    bodies = [int(b) for b in moving_bodies(m)]
    return joints, bodies


def _simulate_public_baseline(
    m_fit: mj.MjModel,
    ticks: np.ndarray,
    u: np.ndarray,
    body_ids: list[int],
    *,
    initial_state: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Run public/fitted `m_fit` once (no hidden effects) to get `(x_pred, v_pred, q_pred, qv_pred)` at `ticks`."""
    d = mj.MjData(m_fit)
    apply_initial_state(m_fit, d, initial_state)
    c_dense = build_control_array(ticks, u)
    nstep = int(ticks[-1])
    tick_map = {int(tk): idx for idx, tk in enumerate(ticks)}
    T = len(ticks)
    K = len(body_ids)
    x_pred = np.empty((T, K, 3), dtype=np.float64)
    q_pred = np.empty((T, m_fit.nq), dtype=np.float64)
    qv_pred = np.empty((T, m_fit.nv), dtype=np.float64)
    for s in range(1, nstep + 1):
        d.ctrl[:] = c_dense[s - 1]
        mj.mj_step(m_fit, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            return x_pred, np.zeros_like(x_pred), q_pred, qv_pred, False
        if s in tick_map:
            ti = tick_map[s]
            mj.mj_kinematics(m_fit, d)
            x_pred[ti] = d.xipos[body_ids]
            q_pred[ti] = d.qpos
            qv_pred[ti] = d.qvel
    dt_arr = np.maximum(np.diff(np.r_[0, ticks]) * float(m_fit.opt.timestep), 1e-4)
    v_pred = np.zeros_like(x_pred)
    v_pred[1:] = (x_pred[1:] - x_pred[:-1]) / dt_arr[1:, None, None]
    v_pred[0] = v_pred[1] if T > 1 else 0.0
    return x_pred, v_pred, q_pred, qv_pred, True


@dataclass
class ReferenceFrame:
    """Public normalization frame computed ONLY from `m_fit` and the observed clip(s)."""
    joints: list[int]
    bodies: list[int]
    joint_to_local: dict[int, int]
    body_to_local: dict[int, int]
    base_F: float
    clip_duration: float
    # Per-joint public reference ranges (from m_fit rollout across provided clips)
    q_lo: np.ndarray        # (Nj,)
    q_span: np.ndarray      # (Nj,)
    v_max: np.ndarray       # (Nj,)
    # Per-body public reference ranges (from observed + predicted COM positions)
    x_lo: np.ndarray        # (Nb, 3)
    x_span: np.ndarray      # (Nb, 3)
    # Pair distance ranges (Nb, Nb)
    d_lo: np.ndarray        # (Nb, Nb)
    d_span: np.ndarray      # (Nb, Nb)


def build_reference_frame(
    m_fit: mj.MjModel,
    clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    q_preds: list[np.ndarray],
    qv_preds: list[np.ndarray],
    x_preds: list[np.ndarray],
) -> ReferenceFrame:
    joints, bodies = get_machine_parts(m_fit)
    j_map = {j: i for i, j in enumerate(joints)}
    b_map = {b: i for i, b in enumerate(bodies)}
    total_mass = float(sum(m_fit.body_mass[b] for b in bodies)) if bodies else 1.0
    base_F = max(2.0, 0.55 * 9.81 * total_mass)
    clip_dur = max(float(c[0][-1]) * float(m_fit.opt.timestep) for c in clips)

    q_all = np.concatenate(q_preds, axis=0)   # (C*T, nq)
    qv_all = np.concatenate(qv_preds, axis=0) # (C*T, nv)
    # Use both observed and predicted positions to form a clean public spatial box
    x_all = np.concatenate([c[2] for c in clips] + x_preds, axis=0)  # (2*C*T, Nb, 3)

    Nj = len(joints)
    Nb = len(bodies)
    q_lo = np.zeros(Nj, dtype=np.float64)
    q_span = np.ones(Nj, dtype=np.float64)
    v_max = np.ones(Nj, dtype=np.float64)
    for li, j in enumerate(joints):
        qa = int(m_fit.jnt_qposadr[j])
        da = int(m_fit.jnt_dofadr[j])
        lo = float(q_all[:, qa].min())
        hi = float(q_all[:, qa].max())
        q_lo[li] = lo
        q_span[li] = max(0.08, hi - lo)
        v_max[li] = max(0.25, float(np.abs(qv_all[:, da]).max()))

    x_lo = np.zeros((Nb, 3), dtype=np.float64)
    x_span = np.ones((Nb, 3), dtype=np.float64)
    if Nb > 0:
        x_lo = x_all.min(axis=0)
        x_span = np.maximum(0.08, x_all.max(axis=0) - x_lo)

    d_lo = np.zeros((Nb, Nb), dtype=np.float64)
    d_span = np.ones((Nb, Nb), dtype=np.float64)
    if Nb >= 2:
        diff = x_all[:, :, None, :] - x_all[:, None, :, :]
        dist = np.linalg.norm(diff, axis=-1)  # (N, Nb, Nb)
        d_lo = dist.min(axis=0)
        d_span = np.maximum(0.06, dist.max(axis=0) - d_lo)

    return ReferenceFrame(
        joints=joints,
        bodies=bodies,
        joint_to_local=j_map,
        body_to_local=b_map,
        base_F=base_F,
        clip_duration=max(clip_dur, 0.2),
        q_lo=q_lo,
        q_span=q_span,
        v_max=v_max,
        x_lo=x_lo,
        x_span=x_span,
        d_lo=d_lo,
        d_span=d_span,
    )


def encode_term(term: EffectTerm, ref: ReferenceFrame) -> dict[str, Any]:
    """Encode an EffectTerm into discrete local indices + normalized continuous 4-vector."""
    where_id = WHERE_TO_ID[term.where]
    when_id = WHEN_TO_ID[term.when]
    what_id = WHAT_TO_ID[term.what]
    side_id = 1 if term.side >= 0.0 else 0
    axis_id = int(term.axis) if term.where in ("body", "region", "pair") else 0

    if term.where == "joint":
        loc1 = ref.joint_to_local[int(term.idx)]
        loc2 = 0
        if term.when == "pos":
            t_norm = (float(term.threshold) - ref.q_lo[loc1]) / ref.q_span[loc1]
        elif term.when == "speed":
            t_norm = float(term.threshold) / ref.v_max[loc1]
        elif term.when == "time":
            t_norm = float(term.threshold) / ref.clip_duration
        else:
            t_norm = 0.5
        w_ref = max(0.04, 0.35 * (ref.v_max[loc1] if (term.what == "resist" or term.when == "speed") else ref.q_span[loc1]))
    elif term.where in ("body", "region"):
        loc1 = ref.body_to_local[int(term.idx)]
        loc2 = 0
        ax = int(term.axis)
        if term.when == "pos":
            t_norm = (float(term.threshold) - ref.x_lo[loc1, ax]) / ref.x_span[loc1, ax]
        elif term.when == "speed":
            t_norm = float(term.threshold) / 1.0
        elif term.when == "time":
            t_norm = float(term.threshold) / ref.clip_duration
        else:
            t_norm = 0.5
        w_ref = max(0.05, 0.4 * ref.x_span[loc1, ax] if term.what != "resist" else 0.5)
    else:  # pair
        loc1 = ref.body_to_local[int(term.idx)]
        loc2 = ref.body_to_local[int(term.idx2)]
        if term.when == "pos":
            t_norm = (float(term.threshold) - ref.d_lo[loc1, loc2]) / ref.d_span[loc1, loc2]
        elif term.when == "speed":
            t_norm = float(term.threshold) / 1.0
        elif term.when == "time":
            t_norm = float(term.threshold) / ref.clip_duration
        else:
            t_norm = 0.5
        w_ref = max(0.05, 0.4 * ref.d_span[loc1, loc2])

    log_str = math.log(max(float(term.strength), 1e-4) / ref.base_F)
    log_w = math.log(max(float(term.width), 1e-4) / w_ref)
    extra_norm = float(term.extra) / math.pi

    # Masks telling NLL which continuous dims actually matter for this (when, what)
    use_thresh = 1.0 if term.when in ("pos", "speed", "time") else 0.0
    use_width = 1.0 if term.what in ("pull", "resist", "field") else 0.0
    use_extra = 1.0 if term.what == "field" else 0.0
    cont = np.array([
        np.clip(t_norm, -3.0, 4.0),
        np.clip(log_str, -4.0, 3.0),
        np.clip(log_w, -3.0, 3.0),
        np.clip(extra_norm, -1.0, 1.0),
    ], dtype=np.float32)
    cont_mask = np.array([use_thresh, 1.0, use_width, use_extra], dtype=np.float32)
    return {
        "where": where_id,
        "when": when_id,
        "what": what_id,
        "side": side_id,
        "axis": axis_id,
        "loc1": loc1,
        "loc2": loc2,
        "cont": cont,
        "cont_mask": cont_mask,
    }


def decode_term(
    m_fit: mj.MjModel,
    ref: ReferenceFrame,
    where_id: int,
    when_id: int,
    what_id: int,
    side_id: int,
    axis_id: int,
    loc1: int,
    loc2: int,
    cont: np.ndarray,
) -> EffectTerm:
    """Invert `encode_term` back to a physical `EffectTerm` resolved against `m_fit`."""
    where = WHERE_LIST[int(where_id)]
    when = WHEN_LIST[int(when_id)]
    what = WHAT_LIST[int(what_id)]
    side = 1.0 if int(side_id) == 1 else -1.0
    ax = int(np.clip(axis_id, 0, 2))
    t_norm, log_str, log_w, extra_norm = [float(v) for v in cont]
    strength = float(np.clip(ref.base_F * math.exp(np.clip(log_str, -3.5, 2.2)), 0.05, 800.0))
    extra = float(np.clip(extra_norm, -1.0, 1.0) * math.pi)

    if where == "joint":
        l1 = int(np.clip(loc1, 0, len(ref.joints) - 1))
        j = ref.joints[l1]
        if when == "pos":
            thresh = ref.q_lo[l1] + t_norm * ref.q_span[l1]
        elif when == "speed":
            thresh = max(0.02, t_norm * ref.v_max[l1])
        elif when == "time":
            thresh = max(0.02, t_norm * ref.clip_duration)
        else:
            thresh = ref.q_lo[l1] + 0.5 * ref.q_span[l1]
        w_ref = max(0.04, 0.35 * (ref.v_max[l1] if (what == "resist" or when == "speed") else ref.q_span[l1]))
        width = float(np.clip(w_ref * math.exp(np.clip(log_w, -2.5, 2.5)), 0.015, 5.0))
        return EffectTerm("joint", when, what, idx=j, side=side, threshold=thresh, strength=strength, width=width, extra=extra).resolved(m_fit)

    if where in ("body", "region"):
        l1 = int(np.clip(loc1, 0, len(ref.bodies) - 1))
        b = ref.bodies[l1]
        if when == "pos":
            thresh = ref.x_lo[l1, ax] + t_norm * ref.x_span[l1, ax]
        elif when == "speed":
            thresh = max(0.02, t_norm)
        elif when == "time":
            thresh = max(0.02, t_norm * ref.clip_duration)
        else:
            thresh = ref.x_lo[l1, ax] + 0.5 * ref.x_span[l1, ax]
        w_ref = max(0.05, 0.4 * ref.x_span[l1, ax] if what != "resist" else 0.5)
        width = float(np.clip(w_ref * math.exp(np.clip(log_w, -2.5, 2.5)), 0.02, 5.0))
        return EffectTerm(where, when, what, idx=b, axis=ax, side=side, threshold=thresh, strength=strength, width=width, extra=extra).resolved(m_fit)

    # pair
    Nb = len(ref.bodies)
    l1 = int(np.clip(loc1, 0, Nb - 1))
    l2 = int(np.clip(loc2, 0, Nb - 1))
    if l2 == l1 and Nb >= 2:
        l2 = (l1 + 1) % Nb
    ba, bb = ref.bodies[l1], ref.bodies[l2]
    if when == "pos":
        thresh = max(0.01, ref.d_lo[l1, l2] + t_norm * ref.d_span[l1, l2])
    elif when == "speed":
        thresh = max(0.02, t_norm)
    elif when == "time":
        thresh = max(0.02, t_norm * ref.clip_duration)
    else:
        thresh = ref.d_lo[l1, l2] + 0.5 * ref.d_span[l1, l2]
    w_ref = max(0.05, 0.4 * ref.d_span[l1, l2])
    width = float(np.clip(w_ref * math.exp(np.clip(log_w, -2.5, 2.5)), 0.02, 5.0))
    return EffectTerm("pair", when, what, idx=ba, idx2=bb, axis=ax, side=side, threshold=thresh, strength=strength, width=width, extra=extra).resolved(m_fit)


def extract_observation(
    m_fit: mj.MjModel,
    clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    sigma_obs: float = 0.002,
    *,
    initial_state: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], ReferenceFrame]:
    """Extract variable-size part/time tensors for 1 or 2 recordings strictly from public info.

    Returns `(feat_dict, ref_frame)`:
      - `node_static`: (N_parts, 16) float32  [joints first, then moving bodies]
      - `node_ts`:     (N_parts, 2, T, 22) float32  [time-series per recording, 0-padded for clip 2 if absent]
      - `clip_mask`:   (2,) float32  [1.0 if recording present else 0.0]
      - `node_is_joint`: (N_parts,) bool
      - `node_is_body`:  (N_parts,) bool
      - `n_joints`, `n_bodies`: ints
      - `global_feats`: (12,) float32 (dt, total_mass_log, residual rms/max, sigma_obs, clip count, etc.)
      - `x_preds`: list of predicted COM tracks (used downstream for surprise/Rung 3 without re-simulating)
    """
    assert 1 <= len(clips) <= 2, f"Expected 1 or 2 recordings, got {len(clips)}"
    joints, bodies = get_machine_parts(m_fit)
    Nj, Nb = len(joints), len(bodies)
    N = Nj + Nb

    # Simulate public fitted model on each clip from the exact `initial_state`
    x_preds, v_preds, q_preds, qv_preds = [], [], [], []
    for ticks, u, y_obs in clips:
        xp, vp, qp, qvp, ok = _simulate_public_baseline(
            m_fit, ticks, u, bodies, initial_state=initial_state
        )
        if not ok:
            xp = np.zeros_like(y_obs)
            vp = np.zeros_like(y_obs)
            qp = np.zeros((len(ticks), m_fit.nq), dtype=np.float64)
            qvp = np.zeros((len(ticks), m_fit.nv), dtype=np.float64)
        x_preds.append(xp)
        v_preds.append(vp)
        q_preds.append(qp)
        qv_preds.append(qvp)

    ref = build_reference_frame(m_fit, clips, q_preds, qv_preds, x_preds)

    # Map actuators -> joint index for public command features
    jnt_act: dict[int, int] = {}
    for ai in range(m_fit.nu):
        if int(m_fit.actuator_trntype[ai]) == int(mj.mjtTrn.mjTRN_JOINT):
            j_id = int(m_fit.actuator_trnid[ai, 0])
            jnt_act[j_id] = ai

    d0 = mj.MjData(m_fit)
    apply_initial_state(m_fit, d0, initial_state)
    mj.mj_kinematics(m_fit, d0)

    node_static = np.zeros((N, NODE_STATIC_DIM), dtype=np.float32)
    node_is_joint = np.zeros(N, dtype=bool)
    node_is_body = np.zeros(N, dtype=bool)

    # Joint nodes [0 .. Nj-1]
    for li, j in enumerate(joints):
        node_is_joint[li] = True
        jb = int(m_fit.jnt_bodyid[j])
        is_hinge = 1.0 if int(m_fit.jnt_type[j]) == int(mj.mjtJoint.mjJNT_HINGE) else 0.0
        is_slide = 1.0 - is_hinge
        mass_log = math.log(max(float(m_fit.body_mass[jb]), 1e-3))
        iner_log = math.log(max(float(np.mean(m_fit.body_inertia[jb])), 1e-4))
        limited = float(m_fit.jnt_limited[j])
        rlo, rhi = (float(m_fit.jnt_range[j, 0]), float(m_fit.jnt_range[j, 1])) if limited else (-3.14, 3.14)
        ai = jnt_act.get(j, -1)
        ctrl_gear = float(m_fit.actuator_gear[ai, 0]) if ai >= 0 else 0.0
        ctrl_scale = math.log1p(abs(ctrl_gear))
        axis = m_fit.jnt_axis[j]
        pos = d0.xipos[jb]
        node_static[li] = [
            1.0, 0.0, is_hinge, is_slide,
            mass_log, iner_log,
            np.clip(rlo / 3.14, -2.0, 2.0), np.clip(rhi / 3.14, -2.0, 2.0),
            ctrl_scale, float(ai >= 0),
            float(pos[0]), float(pos[1]), float(pos[2]),
            float(axis[0]), float(axis[1]), float(axis[2]),
        ]

    # Body nodes [Nj .. Nj+Nb-1]
    for bi, b in enumerate(bodies):
        idx = Nj + bi
        node_is_body[idx] = True
        mass_log = math.log(max(float(m_fit.body_mass[b]), 1e-3))
        iner_log = math.log(max(float(np.mean(m_fit.body_inertia[b])), 1e-4))
        pos = d0.xipos[b]
        parent_norm = float(m_fit.body_parentid[b]) / max(1.0, float(m_fit.nbody))
        # Normalized span of this body in public clip(s)
        sp = ref.x_span[bi]
        node_static[idx] = [
            0.0, 1.0, 0.0, 0.0,
            mass_log, iner_log,
            parent_norm, float(bi) / max(1.0, float(Nb)),
            math.log(max(ref.base_F, 1.0)), float(m_fit.opt.timestep) * 100.0,
            float(pos[0]), float(pos[1]), float(pos[2]),
            float(sp[0]), float(sp[1]), float(sp[2]),
        ]

    # Build time-series tensor: (N, 2, N_TICKS, 22) including PUBLIC inverse-dynamics residual forces!
    node_ts = np.zeros((N, 2, N_TICKS, TS_CHAN_DIM), dtype=np.float32)
    clip_mask = np.zeros(2, dtype=np.float32)
    all_res_norms = []
    d_jac = mj.MjData(m_fit)
    jacp = np.zeros((3, m_fit.nv), dtype=np.float64)

    for ci, (ticks, u, y_obs) in enumerate(clips):
        clip_mask[ci] = 1.0
        T = min(len(ticks), N_TICKS)
        xp = x_preds[ci][:T]
        vp = v_preds[ci][:T]
        yo = y_obs[:T]
        qp = q_preds[ci][:T]
        qvp = qv_preds[ci][:T]

        dt_arr = np.maximum(np.diff(np.r_[0, ticks[:T]]) * float(m_fit.opt.timestep), 1e-4)
        dt_med = max(float(np.median(dt_arr)), 1e-3)
        vo = np.zeros_like(yo)
        vo[1:] = (yo[1:] - yo[:-1]) / dt_arr[1:, None, None]
        vo[0] = vo[1] if T > 1 else 0.0

        res_p = yo - xp          # (T, Nb, 3)
        res_v = vo - vp          # (T, Nb, 3)
        res_norm = np.linalg.norm(res_p, axis=-1)  # (T, Nb)
        all_res_norms.append(res_norm)

        # Public 2nd-difference residual acceleration & body force `f_res = m_b * a_res`
        a_res = np.zeros_like(res_p)
        if T >= 3:
            a_res[1:-1] = (res_p[2:] - 2.0 * res_p[1:-1] + res_p[:-2]) / (dt_med ** 2)
            a_res[0] = a_res[1]
            a_res[-1] = a_res[-2]
        b_masses = np.array([float(m_fit.body_mass[b]) for b in bodies], dtype=np.float64)
        f_res = a_res * b_masses[None, :, None]  # (T, Nb, 3) in Newtons
        f_res_n = np.clip(f_res / max(ref.base_F, 1.0), -15.0, 15.0)

        # Public inverse-dynamics projection onto joint DOFs: `tau_res[t] = sum_b J_b(q_pred[t])^T f_res[t, b]`
        tau_res = np.zeros((T, m_fit.nv), dtype=np.float64)
        body_in_contact = np.zeros((T, Nb), dtype=np.float32)
        for ti in range(T):
            d_jac.qpos[:] = qp[ti]
            d_jac.qvel[:] = qvp[ti]
            mj.mj_fwdPosition(m_fit, d_jac)
            # Mark which bodies are in ground/self contact at tick ti (helps identify `when == contact`!)
            for c_idx in range(int(d_jac.ncon)):
                con = d_jac.contact[c_idx]
                if con.dist <= 0.005:
                    for gb in (int(m_fit.geom_bodyid[con.geom1]), int(m_fit.geom_bodyid[con.geom2])):
                        if gb in ref.body_to_local:
                            body_in_contact[ti, ref.body_to_local[gb]] = 1.0
            for bi, b in enumerate(bodies):
                mj.mj_jacBodyCom(m_fit, d_jac, jacp, None, int(b))
                tau_res[ti] += jacp.T @ f_res[ti, bi]
        tau_res_n = np.clip(tau_res / max(ref.base_F, 1.0), -15.0, 15.0)

        t_frac = (ticks[:T].astype(np.float64) / max(1.0, float(ticks[-1]))).astype(np.float32)
        # Note: Learned SBI is disabled whenever controls vary inside an observation interval.
        # Compute per-tick feature summaries safely for both interval-held (T, nu) and dense (nstep, nu) inputs.
        u_arr = np.asarray(u, dtype=np.float64)
        if u_arr.shape[0] == len(ticks):
            u_feat = u_arr[:T]
        else:
            u_feat = np.zeros((T, u_arr.shape[1]), dtype=np.float64)
            prev_t = 0
            for ti in range(T):
                t_i = int(ticks[ti])
                if t_i > prev_t and u_arr.shape[1] > 0:
                    u_feat[ti] = u_arr[prev_t:t_i].mean(axis=0)
                prev_t = t_i
        u_rms = (
            np.sqrt(np.mean(u_feat ** 2, axis=-1)).astype(np.float32)
            if u_feat.shape[1] > 0
            else np.zeros(T, dtype=np.float32)
        )

        # Fill body node time series (22 channels!)
        for bi in range(Nb):
            idx = Nj + bi
            yo_n = (yo[:, bi] - ref.x_lo[bi]) / ref.x_span[bi]
            xp_n = (xp[:, bi] - ref.x_lo[bi]) / ref.x_span[bi]
            rp_s = np.clip(res_p[:, bi] / max(sigma_obs * 5.0, 0.005), -20.0, 20.0)
            rv_s = np.clip(res_v[:, bi] / max(sigma_obs * 25.0, 0.05), -20.0, 20.0)
            v_n = np.clip(vo[:, bi] / 3.0, -5.0, 5.0)
            log_r = np.log(res_norm[:, bi] + 1e-4) - math.log(max(sigma_obs, 1e-4))
            fr = f_res_n[:, bi]  # (T, 3)
            fr_mag = np.linalg.norm(fr, axis=-1)
            v_mag = np.linalg.norm(vo[:, bi], axis=-1)
            # Cosine alignment of residual force with velocity (negative = resist!) & centered pos (negative = pull!)
            f_dot_v = np.sum(fr * vo[:, bi], axis=-1) / (fr_mag * v_mag + 0.05)
            x_ctr = yo_n - 0.5
            f_dot_x = np.sum(fr * x_ctr, axis=-1) / (fr_mag * np.linalg.norm(x_ctr, axis=-1) + 0.05)

            node_ts[idx, ci, :T, 0:3] = yo_n
            node_ts[idx, ci, :T, 3:6] = xp_n
            node_ts[idx, ci, :T, 6:9] = rp_s
            node_ts[idx, ci, :T, 9:12] = v_n
            node_ts[idx, ci, :T, 12:15] = rv_s
            node_ts[idx, ci, :T, 15] = np.clip(log_r, -5.0, 10.0)
            node_ts[idx, ci, :T, 16] = t_frac
            node_ts[idx, ci, :T, 17] = body_in_contact[:, bi]
            node_ts[idx, ci, :T, 18:21] = fr
            node_ts[idx, ci, :T, 21] = np.clip(f_dot_v - 0.5 * f_dot_x, -3.0, 3.0)

        # Fill joint node time series (22 channels including exact projected residual torque tau_res!)
        for li, j in enumerate(joints):
            qa = int(m_fit.jnt_qposadr[j])
            da = int(m_fit.jnt_dofadr[j])
            jb = int(m_fit.jnt_bodyid[j])
            bi = ref.body_to_local.get(jb, 0)
            ai = jnt_act.get(j, -1)
            u_j = u_feat[:T, ai] if (ai >= 0 and ai < u_feat.shape[1]) else np.zeros(T, dtype=np.float64)
            q_n = (qp[:, qa] - ref.q_lo[li]) / ref.q_span[li]
            qv_n = np.clip(qvp[:, da] / ref.v_max[li], -5.0, 5.0)
            rp_s = np.clip(res_p[:, bi] / max(sigma_obs * 5.0, 0.005), -20.0, 20.0) if Nb > 0 else np.zeros((T, 3))
            rv_s = np.clip(res_v[:, bi] / max(sigma_obs * 25.0, 0.05), -20.0, 20.0) if Nb > 0 else np.zeros((T, 3))
            log_r = (np.log(res_norm[:, bi] + 1e-4) - math.log(max(sigma_obs, 1e-4))) if Nb > 0 else np.zeros(T)
            tau_j = tau_res_n[:, da]
            tau_pow_v = np.clip(tau_j * qv_n, -10.0, 10.0)         # Negative -> resist/damping!
            tau_pow_q = np.clip(tau_j * (q_n - 0.5), -10.0, 10.0)  # Negative -> pull/tether!
            tau_log = np.log1p(np.abs(tau_j) * 10.0)

            node_ts[li, ci, :T, 0] = q_n
            node_ts[li, ci, :T, 1] = qv_n
            node_ts[li, ci, :T, 2] = np.clip(u_j, -3.0, 3.0)
            node_ts[li, ci, :T, 3:6] = f_res_n[:, bi] if Nb > 0 else 0.0
            node_ts[li, ci, :T, 6:9] = rp_s
            node_ts[li, ci, :T, 9:12] = np.clip(vo[:, bi] / 3.0, -5.0, 5.0) if Nb > 0 else 0.0
            node_ts[li, ci, :T, 12:15] = rv_s
            node_ts[li, ci, :T, 15] = np.clip(log_r, -5.0, 10.0)
            node_ts[li, ci, :T, 16] = t_frac
            node_ts[li, ci, :T, 17] = body_in_contact[:, bi] if Nb > 0 else u_rms
            node_ts[li, ci, :T, 18] = tau_j
            node_ts[li, ci, :T, 19] = tau_log
            node_ts[li, ci, :T, 20] = tau_pow_v
            node_ts[li, ci, :T, 21] = tau_pow_q

    # Global clip summary features (12-dim)
    cat_r = np.concatenate([r.ravel() for r in all_res_norms])
    rms_r = float(np.sqrt(np.mean(cat_r ** 2)))
    max_r = float(np.max(cat_r))
    p90_r = float(np.percentile(cat_r, 90))
    snr_rms = rms_r / max(sigma_obs, 1e-5)
    snr_max = max_r / max(sigma_obs, 1e-5)
    # Time of peak residual (normalized)
    peak_t = float(np.argmax(np.max(all_res_norms[0], axis=-1))) / max(1.0, float(all_res_norms[0].shape[0] - 1))
    # First-half vs second-half residual ratio (helps distinguish delayed/thresholded vs always-on!)
    r0_t = np.mean(all_res_norms[0], axis=-1)
    h1 = float(np.mean(r0_t[: max(1, len(r0_t) // 2)]))
    h2 = float(np.mean(r0_t[max(1, len(r0_t) // 2) :]))
    half_ratio = math.log((h2 + 1e-5) / (h1 + 1e-5))

    global_feats = np.array([
        math.log(max(rms_r, 1e-6)),
        math.log(max(max_r, 1e-6)),
        math.log(max(p90_r, 1e-6)),
        math.log1p(snr_rms),
        math.log1p(snr_max),
        math.log(max(sigma_obs, 1e-5)),
        float(len(clips)) - 1.0,
        math.log(max(ref.base_F, 1.0)),
        float(Nj) / 10.0,
        float(Nb) / 10.0,
        peak_t,
        np.clip(half_ratio, -5.0, 5.0),
    ], dtype=np.float32)

    feats = {
        "node_static": node_static,
        "node_ts": node_ts,
        "clip_mask": clip_mask,
        "node_is_joint": node_is_joint,
        "node_is_body": node_is_body,
        "n_joints": np.int64(Nj),
        "n_bodies": np.int64(Nb),
        "global_feats": global_feats,
    }
    return feats, ref


def sample_clip_commands(
    m: mj.MjModel,
    rng: np.random.Generator,
    *,
    amp: float = 0.45,
    n_ticks: int = N_TICKS,
    duration_s: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a 6-segment piecewise-constant motor command sequence for any MuJoCo machine."""
    lo, hi = m.actuator_ctrlrange.T
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    u_seg = rng.uniform(-amp, amp, size=(6, m.nu)) * half + mid
    total_steps = max(n_ticks, int(round(duration_s / float(m.opt.timestep))))
    # Keep step count reasonable on tiny-dt models during high-throughput SBI generation
    total_steps = min(total_steps, 240)
    ticks = np.rint(np.linspace(max(1, total_steps // n_ticks), total_steps, n_ticks)).astype(np.int64)
    ticks = np.maximum.accumulate(np.maximum(ticks, 1))
    # Ensure strictly increasing ticks
    for k in range(1, len(ticks)):
        if ticks[k] <= ticks[k - 1]:
            ticks[k] = ticks[k - 1] + 1
    u = np.repeat(u_seg, max(1, n_ticks // 6), axis=0)[:n_ticks]
    return ticks, u


def generate_sbi_chunk(
    rng: np.random.Generator,
    n_episodes: int = 128,
    *,
    mode: str = "train",
    nthread: int = 12,
    rollout_pool: mj_rollout.Rollout | None = None,
    std_cache: dict[str, mj.MjModel] | None = None,
) -> list[dict[str, Any]]:
    """Generate `n_episodes` SBI training/val examples on the fly using compiled C `passive_cb.dll + mujoco.rollout`.

    Uses a diverse pool of machines (80% procedural across all 4 families + 20% train standard machines
    in `train` mode; 50% held-out procedural + 50% held-out standard machines in `heldout` mode).
    Strictly rejects `HELDOUT_WHAT_PAIRS` and `HELDOUT_WHERE_PAIRS` during `train` mode so
    compositional generalization to unseen combinations can be measured honestly!
    """
    if std_cache is None:
        std_cache = {}
    std_names = TRAIN_STD_MACHINES if mode == "train" else HELDOUT_STD_MACHINES
    for nm in std_names:
        if nm not in std_cache:
            std_cache[nm] = mj.MjModel.from_xml_path(str(gym_xml_path(nm)))

    proc_lo, proc_hi = (
        TRAIN_PROC_SEED_RANGE if mode == "train"
        else (VAL_PROC_SEED_RANGE if mode == "val" else HELDOUT_PROC_SEED_RANGE)
    )

    # Group episodes by machine archetype (4..8 worlds per machine) so C rollout batches cleanly!
    episodes: list[dict[str, Any]] = []
    n_per_machine = 8
    n_machines = max(1, (n_episodes + n_per_machine - 1) // n_per_machine)

    own_pool = rollout_pool is None
    if own_pool:
        rollout_pool = mj_rollout.Rollout(nthread=nthread)

    try:
        for _ in range(n_machines):
            use_std = (rng.random() < (0.25 if mode == "train" else 0.50))
            if use_std:
                m_name = str(rng.choice(std_names))
                base_m = std_cache[m_name]
            else:
                fam = str(rng.choice(PROC_FAMILIES))
                base_m = None
                p_seed = int(rng.integers(proc_lo, proc_hi + 1))
                for _retry in range(8):
                    try:
                        base_m, _ = generate_machine(p_seed, family=fam)
                        break
                    except AssertionError:
                        p_seed = int(rng.integers(proc_lo, proc_hi + 1))
                if base_m is None:
                    continue
                m_name = f"proc_{fam}_{p_seed}"

            joints, bodies = get_machine_parts(base_m)
            body_ids_arr = np.asarray(bodies, dtype=np.int32)
            B = min(n_per_machine, n_episodes - len(episodes))
            if B <= 0:
                break

            # Build B worlds on this machine: small residual fit mismatch + 0..3 hidden terms
            m_truth_list = []
            m_fit_list = []
            fx_list = []
            ticks_1, _ = sample_clip_commands(base_m, rng, amp=0.35, duration_s=0.9)
            nstep_1 = int(ticks_1[-1])
            ctrl1_batch = np.empty((B, nstep_1, base_m.nu), dtype=np.float64)
            u1_list = []

            # Second clip (stronger excitation, used on ~50% of episodes so 1-clip & 2-clip both train!)
            ticks_2, _ = sample_clip_commands(base_m, rng, amp=0.75, duration_s=0.9)
            nstep_2 = int(ticks_2[-1])
            ctrl2_batch = np.empty((B, nstep_2, base_m.nu), dtype=np.float64)
            u2_list = []
            use_two_clips = [bool(rng.random() < 0.50) for _ in range(B)]

            # Nominal ref trajectory on base_m for realistic free-threshold sampling
            d_ref = mj.MjData(base_m)
            mj.mj_resetData(base_m, d_ref)
            q_ref = np.empty((nstep_1, base_m.nq), dtype=np.float64)
            v_ref = np.empty((nstep_1, base_m.nv), dtype=np.float64)
            x_ref = np.empty((nstep_1, base_m.nbody, 3), dtype=np.float64)
            _, u_ref0 = sample_clip_commands(base_m, rng, amp=0.38, duration_s=0.9)
            c_ref0 = build_control_array(ticks_1, u_ref0)
            for s in range(nstep_1):
                d_ref.ctrl[:] = c_ref0[s]
                mj.mj_step(base_m, d_ref)
                q_ref[s] = d_ref.qpos
                v_ref[s] = d_ref.qvel
                x_ref[s] = d_ref.xipos

            for bi in range(B):
                mt = copy(base_m)
                mf = copy(base_m)
                # Realistic physical shift + slight residual mass/grav/fric fit error (0..3% residual)
                m_shift = np.exp(rng.normal(0.0, 0.22, size=len(bodies)))
                g_shift = float(np.exp(rng.normal(0.0, 0.15)))
                f_shift = float(np.exp(rng.normal(0.0, 0.25)))
                mt.body_mass[body_ids_arr] *= m_shift
                mt.body_inertia[body_ids_arr] *= m_shift[:, None]
                mt.opt.gravity[2] *= g_shift
                mt.geom_friction[:, 0] *= f_shift
                mj.mj_setConst(mt, mj.MjData(mt))

                # Fitted model has realistic small residual fit error around mt (matches fast_fit accuracy)
                fit_err_m = np.exp(rng.normal(0.0, 0.004, size=len(bodies)))
                fit_err_g = float(np.exp(rng.normal(0.0, 0.003)))
                fit_err_f = float(np.exp(rng.normal(0.0, 0.010)))
                mf.body_mass[body_ids_arr] = mt.body_mass[body_ids_arr] * fit_err_m
                mf.body_inertia[body_ids_arr] = mt.body_inertia[body_ids_arr] * fit_err_m[:, None]
                mf.opt.gravity[2] = mt.opt.gravity[2] * fit_err_g
                mf.geom_friction[:, 0] = mt.geom_friction[:, 0] * fit_err_f
                mj.mj_setConst(mf, mj.MjData(mf))

                # Draw `n_terms` ONCE first so rejecting withheld 2/3-term combos NEVER skews frac_clean or mean_n_terms!
                if rng.random() < (1.0 / 3.0):
                    n_t_draw = 0
                else:
                    n_t_draw = int(rng.choice([1, 1, 2, 3]))
                fx = EffectSet()
                if n_t_draw > 0:
                    for _attempt in range(40):
                        fx = sample_effect_set(mt, rng, q_ref=q_ref, v_ref=v_ref, x_ref=x_ref, n_terms=n_t_draw, allow_smooth=False)
                        if mode != "train" or not is_heldout_combination(fx.terms):
                            break
                fx = EffectSet(terms=canonical_sort_terms(fx.terms))

                # Per-world clip commands
                amp1 = float(rng.uniform(0.28, 0.55))
                _, u1 = sample_clip_commands(base_m, rng, amp=amp1, duration_s=0.9)
                amp2 = float(rng.uniform(0.60, 0.92))
                _, u2 = sample_clip_commands(base_m, rng, amp=amp2, duration_s=0.9)
                ctrl1_batch[bi] = build_control_array(ticks_1, u1)
                ctrl2_batch[bi] = build_control_array(ticks_2, u2)
                u1_list.append(u1)
                u2_list.append(u2)
                m_truth_list.append(mt)
                m_fit_list.append(mf)
                fx_list.append(fx)

            # Fast batched C rollout of ALL B worlds for clip 1 & clip 2!
            tr1, v1 = rollout_tracks_c(m_truth_list, fx_list, ticks_1, ctrl1_batch, body_ids_arr, nthread=nthread, rollout_pool=rollout_pool)
            tr2, v2 = rollout_tracks_c(m_truth_list, fx_list, ticks_2, ctrl2_batch, body_ids_arr, nthread=nthread, rollout_pool=rollout_pool)

            for bi in range(B):
                if not v1[bi] or (use_two_clips[bi] and not v2[bi]):
                    continue
                sigma_obs = float(rng.uniform(0.0008, 0.0030))
                y1 = tr1[bi] + rng.normal(0.0, sigma_obs, size=tr1[bi].shape)
                clips_here = [(ticks_1, u1_list[bi], y1)]
                if use_two_clips[bi]:
                    y2 = tr2[bi] + rng.normal(0.0, sigma_obs, size=tr2[bi].shape)
                    clips_here.append((ticks_2, u2_list[bi], y2))

                feats, ref = extract_observation(m_fit_list[bi], clips_here, sigma_obs=sigma_obs)
                enc_terms = [encode_term(t, ref) for t in fx_list[bi].terms[:MAX_SLOTS]]
                episodes.append({
                    "machine": m_name,
                    "feats": feats,
                    "terms": enc_terms,
                    "n_terms": len(enc_terms),
                    "sigma_obs": sigma_obs,
                })
    finally:
        if own_pool:
            rollout_pool.close()

    return episodes
