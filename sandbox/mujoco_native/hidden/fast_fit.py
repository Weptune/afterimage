"""Batched multi-threaded physical parameter fit (Task 1 — faster replacement for second_demo.fit).

Does NOT modify `second_demo.py` (which stays intact for archived evidence reproduction).
Uses a persistent `mujoco.rollout.Rollout(nthread=...)` pool to evaluate:
  - All `body.n` Jacobian finite-difference columns simultaneously in ONE parallel C++ rollout,
  - Multiple Gauss-Newton damping line-search candidates simultaneously in ONE parallel rollout,
  - All `+/-` probes in coarse search simultaneously.

Target (Task 1 Gate A): within +/-2 of 136/180 on the archived panel, worst-case fit < 3.0 s.
"""
from __future__ import annotations

from copy import copy
import os
from time import perf_counter

import mujoco as mj
import mujoco.rollout as mj_rollout
import numpy as np

from .fast_sim import apply_initial_state, build_control_array, pack_rollout_controls

PRIOR = (0.4, 0.4, 0.6)  # Exact same prior as second_demo.py (log mass, log gravity, log friction)


class FastBody:
    """Pre-allocated batch of editable MjModel copies + persistent C++ Rollout thread pool."""

    def __init__(
        self,
        base: mj.MjModel,
        ids: np.ndarray,
        nthread: int | None = None,
        initial_state: dict[str, list[float]] | None = None,
    ):
        self.base = base
        self.ids = np.asarray(ids, dtype=np.int32)
        self.n = len(self.ids) + 2
        self.sd = np.r_[np.full(len(self.ids), PRIOR[0]), PRIOR[1:]]
        self.nthread = int(nthread or min(12, max(2, os.cpu_count() or 6)))
        self.simulations = 0

        # Pool capacity: at least max(self.n, 16) models so full Jacobian fits in 1 batch!
        self._cap = max(self.n + 2, 16)
        self._models = [copy(base) for _ in range(self._cap)]
        self._scratch = mj.MjData(base)
        self._view = mj.MjData(base)
        self._datas = [mj.MjData(base) for _ in range(self.nthread)]
        self._state_spec = mj.mjtState.mjSTATE_FULLPHYSICS
        self._nstate = mj.mj_stateSize(base, self._state_spec)
        self._init_state_base = np.empty(self._nstate, dtype=np.float64)
        self._initial_state = initial_state
        apply_initial_state(base, self._scratch, initial_state)
        apply_initial_state(base, self._view, initial_state)
        mj.mj_getState(base, self._scratch, self._init_state_base, self._state_spec)
        self._init_buf = np.broadcast_to(self._init_state_base[None, :], (self._cap, self._nstate)).copy()
        self._states_buf: np.ndarray | None = None
        self._ctrl_buf: np.ndarray | None = None
        self._pool = mj_rollout.Rollout(nthread=self.nthread)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self) -> "FastBody":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _apply_to_model(self, m: mj.MjModel, x: np.ndarray) -> mj.MjModel:
        b, ids = self.base, self.ids
        mass = np.exp(x[:-2])
        m.body_mass[ids] = b.body_mass[ids] * mass
        m.body_inertia[ids] = b.body_inertia[ids] * mass[:, None]
        m.opt.gravity[2] = b.opt.gravity[2] * np.exp(x[-2])
        m.geom_friction[:, 0] = b.geom_friction[:, 0] * np.exp(x[-1])
        mj.mj_resetData(m, self._scratch)
        mj.mj_setConst(m, self._scratch)
        return m

    def set(self, x: np.ndarray) -> mj.MjModel:
        """Apply parameter vector `x` to a fresh copy of `base` and return it."""
        m = copy(self.base)
        return self._apply_to_model(m, x)

    def run_batch(
        self,
        xs: list[np.ndarray],
        ticks: np.ndarray,
        ctrl_dense: np.ndarray,  # (nstep, nu)
    ) -> list[np.ndarray | None]:
        """Evaluate len(xs) parameter vectors on ONE clip in parallel via C++ mujoco.rollout."""
        B = len(xs)
        if B == 0:
            return []
        self.simulations += B
        # Grow pool if needed
        while len(self._models) < B:
            self._models.append(copy(self.base))
        if self._init_buf.shape[0] < B:
            self._init_buf = np.broadcast_to(self._init_state_base[None, :], (B, self._nstate)).copy()

        sub_models = self._models[:B]
        for i, x in enumerate(xs):
            self._apply_to_model(sub_models[i], x)
        init_states = self._init_buf[:B]

        nstep = int(ctrl_dense.shape[0])
        nu = int(ctrl_dense.shape[1])
        need_c = B * nstep * nu
        if self._ctrl_buf is None or self._ctrl_buf.size < need_c:
            self._ctrl_buf = np.empty(max(need_c, self._cap * 768 * nu), dtype=np.float64)
        ctrl_batch = self._ctrl_buf[:need_c].reshape(B, nstep, nu)
        ctrl_batch[:] = ctrl_dense[None, :, :]
        packed_ctrl, ctrl_spec = pack_rollout_controls(self.base, ctrl_batch, self._initial_state)

        need_s = B * nstep * self._nstate
        if self._states_buf is None or self._states_buf.size < need_s:
            self._states_buf = np.empty(max(need_s, self._cap * 768 * self._nstate), dtype=np.float64)
        states = self._states_buf[:need_s].reshape(B, nstep, self._nstate)
        self._pool.rollout(
            sub_models,
            self._datas,
            init_states,
            packed_ctrl,
            control_spec=ctrl_spec,
            nstep=nstep,
            state=states,
            skip_checks=True,
            chunk_size=1,
        )

        sample_idx = np.asarray(ticks, dtype=np.int64) - 1
        nq = self.base.nq
        T = len(sample_idx)
        K = len(self.ids)
        view = self._view
        if self.base.nmocap > 0 or self.base.neq > 0:
            apply_initial_state(self.base, view, self._initial_state)
        out: list[np.ndarray | None] = []
        for i in range(B):
            st_i = states[i, sample_idx]
            if not np.isfinite(st_i).all():
                out.append(None)
                continue
            m = sub_models[i]
            pos = np.empty((T, K, 3), dtype=np.float64)
            ok = True
            for ti in range(T):
                view.qpos[:] = st_i[ti, 1 : 1 + nq]
                mj.mj_kinematics(m, view)
                p = view.xipos[self.ids]
                if not np.isfinite(p).all():
                    ok = False
                    break
                pos[ti] = p
            out.append(pos if ok else None)
        return out


def _prep_clips(clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Pre-expand dense control arrays once per clip."""
    return [(np.asarray(t, dtype=np.int64), build_control_array(t, u), np.asarray(y, dtype=np.float64)) for t, u, y in clips]


def _eval_batch_multi_clip(
    body: FastBody,
    xs: list[np.ndarray],
    prepped: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    h: int | None = None,
) -> list[list[np.ndarray | None]]:
    """Evaluate `xs` across all clips (optionally truncated to first `h` samples)."""
    B = len(xs)
    per_x: list[list[np.ndarray | None]] = [[] for _ in range(B)]
    for ticks, ctrl_dense, _ in prepped:
        t_sub = ticks if h is None else ticks[:h]
        nstep = int(t_sub[-1])
        ys = body.run_batch(xs, t_sub, ctrl_dense[:nstep])
        for i in range(B):
            per_x[i].append(ys[i])
    return per_x


def _score_from_ys(x: np.ndarray, ys: list[np.ndarray | None], targets: list[np.ndarray], sigma: float, sd: np.ndarray) -> float:
    if any(y is None for y in ys):
        return float(np.inf)
    r = np.concatenate([(y - tgt).ravel() for y, tgt in zip(ys, targets)])
    return float(r @ r / (sigma ** 2) + np.sum((x / sd) ** 2))


def _rms_from_ys(ys: list[np.ndarray | None], targets: list[np.ndarray]) -> float:
    if any(y is None for y in ys):
        return float(np.inf)
    return float(np.sqrt(np.mean([np.mean(np.sum((y - tgt) ** 2, axis=-1)) for y, tgt in zip(ys, targets)])))


def fast_coarse(
    body: FastBody,
    prepped: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    h: int | None = 9,
) -> np.ndarray:
    """Exact coordinate-search coarse estimator matching second_demo.coarse, with batched +/- probes."""
    big = np.argsort(-body.base.body_mass[body.ids])[: min(3, len(body.ids))]
    h_eff = None if h is None else min(int(h), len(prepped[0][0]))
    targets = [y if h_eff is None else y[:h_eff] for _, _, y in prepped]

    def expand(s: np.ndarray) -> np.ndarray:
        x = np.zeros(body.n, dtype=np.float64)
        x[:-2] = s[0]
        x[big] += s[3:]
        x[:-2] = x[:-2].clip(-0.9, 0.9)
        x[-2:] = s[1:3]
        return x

    s = np.zeros(3 + len(big), dtype=np.float64)
    # Fold s=0 with j=0 (+/-0.45) into ONE parallel batch of 3!
    tp0 = s.copy(); tp0[0] += 0.45
    tn0 = s.copy(); tn0[0] -= 0.45
    ys0 = _eval_batch_multi_clip(body, [expand(s), expand(tp0), expand(tn0)], prepped, h=h_eff)
    best = _rms_from_ys(ys0[0], targets)
    for cand_s, ys in ((tp0, ys0[1]), (tn0, ys0[2])):
        e = _rms_from_ys(ys, targets)
        if e < best:
            best, s = e, cand_s

    for r_idx, radius in enumerate((0.45, 0.17)):
        start_j = 1 if r_idx == 0 else 0
        for j in range(start_j, len(s)):
            tp = s.copy(); tp[j] += radius
            tn = s.copy(); tn[j] -= radius
            ys_pair = _eval_batch_multi_clip(body, [expand(tp), expand(tn)], prepped, h=h_eff)
            for cand_s, ys in ((tp, ys_pair[0]), (tn, ys_pair[1])):
                e = _rms_from_ys(ys, targets)
                if e < best:
                    best, s = e, cand_s
    return expand(s)


def fast_refine(
    body: FastBody,
    prepped: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    x: np.ndarray,
    sigma: float,
    *,
    h: int | None = None,
    rounds: int = 12,
    enough: float = 0.0,
    fd_step: float = 0.01,
) -> tuple[np.ndarray, float]:
    """Batched damped Gauss-Newton matching second_demo.refine with parallel Jacobian & 2-tier line search."""
    targets = [y if h is None else y[:h] for _, _, y in prepped]
    damp = 1e-2
    inv_sd2 = body.sd ** -2
    inv_sig2 = 1.0 / (sigma ** 2)

    ys = None
    f = float(np.inf)

    for rd in range(rounds):
        if ys is not None and f < enough:
            break

        # On round 0, fold the baseline eval [x] right into the parallel Jacobian batch!
        x_pert = []
        for j in range(body.n):
            e = x.copy()
            e[j] += fd_step
            x_pert.append(e)

        if ys is None:
            batch_ys = _eval_batch_multi_clip(body, [x] + x_pert, prepped, h=h)
            ys = batch_ys[0]
            f = _score_from_ys(x, ys, targets, sigma, body.sd)
            if not np.isfinite(f) or f < enough:
                return x, f
            ys_pert = batch_ys[1:]
        else:
            ys_pert = _eval_batch_multi_clip(body, x_pert, prepped, h=h)

        r = np.concatenate([(y - tgt).ravel() for y, tgt in zip(ys, targets)])
        cols = []
        for j in range(body.n):
            parts = []
            for y0, yj in zip(ys, ys_pert[j]):
                parts.append(((yj - y0).ravel() / fd_step) if yj is not None else np.zeros(y0.size, dtype=np.float64))
            cols.append(np.concatenate(parts))
        J = np.stack(cols, axis=1)

        H = J.T @ J * inv_sig2 + np.diag(inv_sd2)
        g = J.T @ r * inv_sig2 + x * inv_sd2
        diag_H = np.diag(np.diag(H))

        old_f = f
        accepted = False
        # Evaluate all 6 damping steps simultaneously in ONE parallel batch (fits in 1 wave on 6 cores)!
        damps = [damp * (6.0 ** k) for k in range(6)]
        cands = []
        for dm in damps:
            try:
                step = np.linalg.solve(H + dm * diag_H, -g).clip(-0.5, 0.5)
            except np.linalg.LinAlgError:
                step = np.zeros_like(x)
            cands.append((x + step).clip(-1.5, 1.5))
        ys_cands = _eval_batch_multi_clip(body, cands, prepped, h=h)
        for dm, cand_x, cand_ys in zip(damps, cands, ys_cands):
            q = _score_from_ys(cand_x, cand_ys, targets, sigma, body.sd)
            if q < f:
                x, f, ys = cand_x, q, cand_ys
                damp = max(dm / 5.0, 1e-7)
                accepted = True
                break

        if not accepted:
            break
        if old_f - f < 1e-3 * max(1.0, f):
            break
    return x, f


def fast_fit(
    body: FastBody,
    clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    sigma: float,
    start: np.ndarray | None = None,
    horizons: tuple[int, ...] = (3, 6, 9, 12, 15, 18),
) -> tuple[np.ndarray, dict]:
    """Batched horizon-extension physical parameter fit (drop-in faster equivalent of second_demo.fit)."""
    t0 = perf_counter()
    sim0 = body.simulations
    prepped = _prep_clips(clips)
    targets_full = [y for _, _, y in prepped]
    size = sum(y.size for y in targets_full)

    found: list[tuple[float, np.ndarray]] = []
    starts: list[np.ndarray | None] = [start] if start is not None else []
    starts += [np.zeros(body.n, dtype=np.float64), None]

    for x0 in starts:
        x = fast_coarse(body, prepped, h=8) if x0 is None else x0.copy()
        pending: list[np.ndarray] = [x.copy()]
        f_full = float(np.inf)
        for h in horizons:
            h_eff = min(int(h), len(prepped[0][0]))
            n_pts = sum(y[:h_eff].size for y in targets_full)
            if h < 18:
                x_new, _ = fast_refine(body, prepped, x, sigma, h=h_eff, rounds=3, enough=1.3 * n_pts)
                if not np.array_equal(x_new, x):
                    pending.append(x_new.copy())
                x = x_new
            else:
                x, f_full = fast_refine(body, prepped, x, sigma, h=None, rounds=10, enough=0.0)
                found.append((f_full, x.copy()))
        if f_full < 1.5 * size:
            break
        # Score unique intermediate horizon checkpoints in ONE single parallel batch!
        if pending:
            ys_pend = _eval_batch_multi_clip(body, pending, prepped)
            for cx, cys in zip(pending, ys_pend):
                found.append((_score_from_ys(cx, cys, targets_full, sigma, body.sd), cx))
        best = min(found, key=lambda r: r[0])
        if best[0] < 1.5 * size:
            break

    best_score, best_x = min(found, key=lambda r: r[0])
    info = {
        "fit_s": round(perf_counter() - t0, 4),
        "simulations": int(body.simulations - sim0),
        "score": float(best_score),
    }
    return best_x, info
