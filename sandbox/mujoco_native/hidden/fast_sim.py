"""Compiled C passive-force callback + multithreaded mujoco.rollout fast simulator (Task 1).

Compiles `passive_cb.c` once using MSVC 2022 `cl.exe /O2 /LD` (cached under `hidden/_build/`),
exposes a thread-safe batched rollout API matching Python CPU MuJoCo to IEEE-754 double precision,
and supports both homogeneous (1 model x B clips) and heterogeneous (B models x B clips) batches.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
from typing import Sequence

import mujoco as mj
import mujoco.rollout as mj_rollout
import numpy as np

from .effects import (
    EffectSet,
    MAX_RFF,
    MAX_RFF_DOFS,
    MAX_TERMS,
    WHAT_TO_ID,
    WHEN_TO_ID,
    WHERE_TO_ID,
)

HERE = Path(__file__).resolve().parent
C_SRC = HERE / "passive_cb.c"
BUILD_DIR = HERE / "_build"


class CTerm(ct.Structure):
    _fields_ = [
        ("where_id", ct.c_int32),
        ("when_id", ct.c_int32),
        ("what_id", ct.c_int32),
        ("idx", ct.c_int32),
        ("idx2", ct.c_int32),
        ("axis", ct.c_int32),
        ("qa", ct.c_int32),
        ("da", ct.c_int32),
        ("side", ct.c_double),
        ("threshold", ct.c_double),
        ("strength", ct.c_double),
        ("width", ct.c_double),
        ("extra", ct.c_double),
    ]


class CEffectSet(ct.Structure):
    _fields_ = [
        ("n_terms", ct.c_int32),
        ("n_rff_dofs", ct.c_int32),
        ("n_rff_feat", ct.c_int32),
        ("_pad", ct.c_int32),
        ("terms", CTerm * MAX_TERMS),
        ("rff_dofs", ct.c_int32 * MAX_RFF_DOFS),
        ("rff_qaddrs", ct.c_int32 * MAX_RFF_DOFS),
        ("rff_amp", ct.c_double * (MAX_RFF_DOFS * MAX_RFF)),
        ("rff_wq", ct.c_double * (MAX_RFF_DOFS * MAX_RFF)),
        ("rff_wv", ct.c_double * (MAX_RFF_DOFS * MAX_RFF)),
        ("rff_wt", ct.c_double * (MAX_RFF_DOFS * MAX_RFF)),
        ("rff_phase", ct.c_double * (MAX_RFF_DOFS * MAX_RFF)),
    ]


def pack_effect_set(fx: EffectSet | None, m: mj.MjModel) -> CEffectSet:
    out = CEffectSet()
    if fx is None or fx.is_empty:
        return out
    if fx.sealed is not None:
        raise ValueError("Sealed stateful effects must run on reference CPU Python callback, not stateless C table.")
    res = fx.resolved(m)
    assert len(res.terms) <= MAX_TERMS, f"At most {MAX_TERMS} terms supported in C callback"
    out.n_terms = len(res.terms)
    for i, t in enumerate(res.terms):
        out.terms[i] = CTerm(
            where_id=WHERE_TO_ID[t.where],
            when_id=WHEN_TO_ID[t.when],
            what_id=WHAT_TO_ID[t.what],
            idx=int(t.idx),
            idx2=int(t.idx2),
            axis=int(t.axis),
            qa=int(t.qa),
            da=int(t.da),
            side=float(t.side),
            threshold=float(t.threshold),
            strength=float(t.strength),
            width=float(t.width),
            extra=float(t.extra),
        )
    if res.smooth_field is not None and len(res.smooth_field.dofs) > 0:
        sf = res.smooth_field
        nd = len(sf.dofs)
        kf = sf.amp.shape[1]
        out.n_rff_dofs = nd
        out.n_rff_feat = kf
        for i in range(nd):
            out.rff_dofs[i] = int(sf.dofs[i])
            out.rff_qaddrs[i] = int(sf.qaddrs[i])
            base = i * MAX_RFF
            for f in range(kf):
                out.rff_amp[base + f] = float(sf.amp[i, f])
                out.rff_wq[base + f] = float(sf.wq[i, f])
                out.rff_wv[base + f] = float(sf.wv[i, f])
                out.rff_wt[base + f] = float(sf.wt[i, f])
                out.rff_phase[base + f] = float(sf.phase[i, f])
    return out


def _find_vcvars64() -> Path:
    roots = [
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    ]
    for r in roots:
        if r.exists():
            return r
    raise FileNotFoundError("Could not locate MSVC vcvars64.bat to compile passive_cb.c")


_DLL_CACHE: ct.CDLL | None = None


def load_passive_dll(force_rebuild: bool = False) -> ct.CDLL:
    """Compile (if needed) and load `passive_cb.dll` against MuJoCo's C headers."""
    global _DLL_CACHE
    if _DLL_CACHE is not None and not force_rebuild:
        return _DLL_CACHE

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    src_hash = hashlib.sha256(C_SRC.read_bytes()).hexdigest()[:12]
    dll_path = BUILD_DIR / f"passive_cb_{src_hash}{'.dll' if os.name == 'nt' else '.so'}"
    if os.name != "nt" and (not dll_path.exists() or force_rebuild):
        # Linux: gcc, linked to the libmujoco inside the Python package.
        here = Path(mj.__file__).resolve().parent
        found = sorted(here.glob("libmujoco.so*"))
        if not found:
            raise FileNotFoundError("libmujoco.so not found beside the mujoco package")
        proc = subprocess.run(
            ["gcc", "-O2", "-shared", "-fPIC", "-ffp-contract=off", f"-I{here / 'include'}", str(C_SRC), "-o", str(dll_path),
             f"-L{here}", f"-l:{found[0].name}", f"-Wl,-rpath,{here}", "-lm"], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to compile passive_cb.c:\n{proc.stderr}")
    elif not dll_path.exists() or force_rebuild:
        mj_inc = Path(mj.__file__).resolve().parent / "include"
        vcvars = _find_vcvars64()
        bat_path = BUILD_DIR / "build_passive_cb.bat"
        bat_path.write_text(
            f'@echo off\r\n'
            f'call "{vcvars}" >nul\r\n'
            f'cl /nologo /O2 /LD /I"{mj_inc}" "{C_SRC}" /Fe:"{dll_path}" /Fo:"{BUILD_DIR / "passive_cb.obj"}"\r\n',
            encoding="ascii",
        )
        proc = subprocess.run(["cmd", "/c", str(bat_path)], capture_output=True, text=True)
        if proc.returncode != 0 or not dll_path.exists():
            raise RuntimeError(f"Failed to compile passive_cb.c:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    lib = ct.CDLL(str(dll_path))
    lib.clear_effects.argtypes = []
    lib.clear_effects.restype = None
    lib.register_effect.argtypes = [ct.c_uint64, ct.POINTER(CEffectSet)]
    lib.register_effect.restype = ct.c_int
    lib.set_default_effect.argtypes = [ct.POINTER(CEffectSet)]
    lib.set_default_effect.restype = None
    lib.install_passive_cb.argtypes = []
    lib.install_passive_cb.restype = ct.c_int
    lib.uninstall_passive_cb.argtypes = []
    lib.uninstall_passive_cb.restype = None
    _DLL_CACHE = lib
    return lib


def apply_initial_state(
    m: mj.MjModel,
    d: mj.MjData,
    initial_state: dict[str, object] | None = None,
) -> None:
    """Reset `d` and apply an optional exact starting state (qpos, qvel, act, mocap, eq_active)."""
    mj.mj_resetData(m, d)
    if initial_state is not None:
        d.qpos[:] = np.asarray(initial_state["qpos"], dtype=np.float64)
        d.qvel[:] = np.asarray(initial_state["qvel"], dtype=np.float64)
        if m.na > 0 and "act" in initial_state:
            d.act[:] = np.asarray(initial_state["act"], dtype=np.float64)
        if m.nmocap > 0:
            if "mocap_pos" in initial_state:
                d.mocap_pos[:] = np.asarray(initial_state["mocap_pos"], dtype=np.float64)
            if "mocap_quat" in initial_state:
                d.mocap_quat[:] = np.asarray(initial_state["mocap_quat"], dtype=np.float64)
        if m.neq > 0 and "eq_active" in initial_state:
            d.eq_active[:] = np.asarray(initial_state["eq_active"], dtype=np.uint8)
        mj.mj_forward(m, d)


def is_interval_constant_controls(
    ticks: np.ndarray,
    commands: np.ndarray,
    *,
    atol: float = 1e-9,
) -> bool:
    """Return True if `commands` is constant inside every observation interval defined by `ticks`."""
    ticks_arr = np.asarray(ticks, dtype=np.int64)
    cmd = np.asarray(commands, dtype=np.float64)
    if cmd.ndim != 2:
        raise ValueError(f"Expected 2D control array, got shape {cmd.shape}.")
    total_steps = int(ticks_arr[-1])
    if cmd.shape[0] == len(ticks_arr):
        return True
    if cmd.shape[0] != total_steps:
        raise ValueError(
            f"Control array length ({cmd.shape[0]}) must match either total_steps ({total_steps}) "
            f"or len(ticks) ({len(ticks_arr)})."
        )
    if cmd.shape[1] == 0:
        return True
    prev = 0
    for tk in ticks_arr:
        t_i = int(tk)
        seg = cmd[prev:t_i]
        if len(seg) > 1 and float(np.max(np.abs(seg - seg[0:1]))) > atol:
            return False
        prev = t_i
    return True


def build_control_array(ticks: np.ndarray, commands: np.ndarray) -> np.ndarray:
    """Shared lossless control decoder accepting dense per-step `(nstep, nu)` or v1 interval-held `(T, nu)`."""
    ticks_arr = np.asarray(ticks, dtype=np.int64)
    if ticks_arr.ndim != 1 or len(ticks_arr) == 0:
        raise ValueError("ticks must be a non-empty 1D array of positive integers.")
    total_steps = int(ticks_arr[-1])
    cmd = np.asarray(commands, dtype=np.float64)
    if cmd.ndim != 2:
        raise ValueError(f"Expected 2D control array, got shape {cmd.shape}.")
    if cmd.shape[0] == total_steps:
        return np.ascontiguousarray(cmd, dtype=np.float64)
    if cmd.shape[0] == len(ticks_arr):
        nu = cmd.shape[1]
        ctrl = np.empty((total_steps, nu), dtype=np.float64)
        prev = 0
        for t, u in zip(ticks_arr, cmd):
            t_i = int(t)
            ctrl[prev:t_i] = u
            prev = t_i
        return ctrl
    raise ValueError(
        f"Control array length ({cmd.shape[0]}) must match either total_steps ({total_steps}) "
        f"or len(ticks) ({len(ticks_arr)})."
    )


def pack_rollout_controls(
    m: mj.MjModel,
    controls_batch: np.ndarray,
    initial_state: dict[str, object] | None = None,
) -> tuple[np.ndarray, int]:
    """Pack `(B, nstep, nu)` actuator controls with constant `eq_active`, `mocap_pos`, and `mocap_quat`
    using MuJoCo's native `control_spec` so C++ `mujoco.rollout` preserves keyframes bit-for-bit."""
    spec = int(mj.mjtState.mjSTATE_CTRL)
    extra_spec = 0
    if m.neq > 0:
        extra_spec |= int(mj.mjtState.mjSTATE_EQ_ACTIVE)
    if m.nmocap > 0:
        extra_spec |= int(mj.mjtState.mjSTATE_MOCAP_POS) | int(mj.mjtState.mjSTATE_MOCAP_QUAT)
    if extra_spec == 0:
        return controls_batch, spec

    full_spec = spec | extra_spec
    d_tmp = mj.MjData(m)
    apply_initial_state(m, d_tmp, initial_state)
    n_extra = mj.mj_stateSize(m, extra_spec)
    extra_vec = np.empty(n_extra, dtype=np.float64)
    mj.mj_getState(m, d_tmp, extra_vec, extra_spec)
    B, nstep, nu = controls_batch.shape
    packed = np.empty((B, nstep, nu + n_extra), dtype=np.float64)
    if nu > 0:
        packed[:, :, :nu] = controls_batch
    packed[:, :, nu:] = extra_vec[None, None, :]
    return packed, full_spec


def _rollout_tracks_python(
    models: mj.MjModel | Sequence[mj.MjModel],
    fx_list: list[EffectSet | None],
    ticks: np.ndarray,
    controls_batch: np.ndarray,
    body_ids: np.ndarray,
    *,
    initial_state: dict[str, object] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python `mj.set_mjcb_passive` fallback used ONLY when `passive_cb.dll` cannot be loaded."""
    B, nstep, _ = controls_batch.shape
    is_single_model = isinstance(models, mj.MjModel)
    ticks_arr = np.asarray(ticks, dtype=np.int64)
    tick_map = {int(tk): idx for idx, tk in enumerate(ticks_arr)}
    b_arr = np.asarray(body_ids, dtype=np.int32)
    T = len(ticks_arr)
    K = len(b_arr)
    tracks = np.full((B, T, K, 3), np.nan, dtype=np.float64)
    valid = np.ones(B, dtype=bool)

    for bi in range(B):
        m_cur = models if is_single_model else models[bi]
        fx = fx_list[0] if (is_single_model and len(fx_list) == 1) else fx_list[bi]
        has_fx = fx is not None and not fx.is_empty
        if has_fx:
            fx.reset_state()
            mj.set_mjcb_passive(fx)
        else:
            mj.set_mjcb_passive(None)
        try:
            d = mj.MjData(m_cur)
            apply_initial_state(m_cur, d, initial_state)
            ok = True
            for s in range(1, nstep + 1):
                d.ctrl[:] = controls_batch[bi, s - 1]
                mj.mj_step(m_cur, d)
                if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or float(np.max(np.abs(d.qpos))) > 1e4:
                    ok = False
                    break
                if s in tick_map:
                    mj.mj_fwdPosition(m_cur, d)
                    pos = d.xipos[b_arr]
                    if not np.isfinite(pos).all():
                        ok = False
                        break
                    tracks[bi, tick_map[s]] = pos
            valid[bi] = ok
            if not ok:
                tracks[bi] = np.nan
        finally:
            mj.set_mjcb_passive(None)
    return tracks, valid


def rollout_tracks_c(
    models: mj.MjModel | Sequence[mj.MjModel],
    effects: EffectSet | None | Sequence[EffectSet | None],
    ticks: np.ndarray,
    controls_batch: np.ndarray,  # (B, nstep, nu)
    body_ids: np.ndarray,
    *,
    initial_state: dict[str, object] | None = None,
    nthread: int = 6,
    rollout_pool: mj_rollout.Rollout | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run B clips in parallel using compiled C `passive_cb.dll` + multithreaded `mujoco.rollout`.

    Falls back cleanly to pure-Python `mj.set_mjcb_passive` ONLY when the optional C DLL/compiler
    is unavailable. Simulation and data errors are never masked or retried.

    Returns:
      - `tracks`: (B, len(ticks), len(body_ids), 3) float64 post-step body COM positions (`xipos`)
      - `valid`: (B,) bool mask (True where rollout state is finite)
    """
    B, nstep, nu = controls_batch.shape
    is_single_model = isinstance(models, mj.MjModel)
    m0 = models if is_single_model else models[0]
    state_spec = mj.mjtState.mjSTATE_FULLPHYSICS
    nstate = mj.mj_stateSize(m0, state_spec)

    # Decide whether passive callback is needed
    if is_single_model:
        fx_list = [effects] if isinstance(effects, (EffectSet, type(None))) else list(effects)
        any_fx = any(f is not None and not f.is_empty for f in fx_list)
    else:
        fx_list = [effects] * B if isinstance(effects, (EffectSet, type(None))) else list(effects)
        any_fx = any(f is not None and not f.is_empty for f in fx_list)

    lib = None
    if any_fx:
        if any(f is not None and f.sealed is not None for f in fx_list):
            raise ValueError("Sealed stateful effects must run on reference CPU Python callback, not stateless C table.")
        try:
            lib = load_passive_dll()
        except (FileNotFoundError, OSError, RuntimeError):
            # Missing compiler or missing/unusable passive_cb.dll: run pure-Python callback fallback.
            return _rollout_tracks_python(
                models, fx_list, ticks, controls_batch, body_ids, initial_state=initial_state
            )

    # Initial states (exact `initial_state` or default reset state per model)
    init_states = np.empty((B, nstate), dtype=np.float64)
    if is_single_model:
        d_tmp = mj.MjData(m0)
        apply_initial_state(m0, d_tmp, initial_state)
        mj.mj_getState(m0, d_tmp, init_states[0], state_spec)
        init_states[1:] = init_states[0]
    else:
        for i, m in enumerate(models):
            d_tmp = mj.MjData(m)
            apply_initial_state(m, d_tmp, initial_state)
            mj.mj_getState(m, d_tmp, init_states[i], state_spec)

    if any_fx and lib is not None:
        lib.clear_effects()
        if is_single_model:
            cfx = pack_effect_set(fx_list[0], m0)
            lib.set_default_effect(ct.byref(cfx))
        else:
            lib.set_default_effect(None)
            for m, fx in zip(models, fx_list):
                if fx is not None and not fx.is_empty:
                    cfx = pack_effect_set(fx, m)
                    ok = lib.register_effect(ct.c_uint64(m._address), ct.byref(cfx))
                    if not ok:
                        raise RuntimeError("C passive effect table overflow")
        if not lib.install_passive_cb():
            raise RuntimeError("Failed to install native C mjcb_passive into mujoco.dll")

    packed_ctrl, ctrl_spec = pack_rollout_controls(m0, controls_batch, initial_state)

    try:
        if rollout_pool is not None:
            nt = getattr(rollout_pool, "nthread", nthread)
            datas = [mj.MjData(m0) for _ in range(nt)] if nt and nt > 1 else mj.MjData(m0)
            states, _ = rollout_pool.rollout(models, datas, init_states, packed_ctrl, control_spec=ctrl_spec)
        else:
            datas = [mj.MjData(m0) for _ in range(nthread)] if nthread > 1 else mj.MjData(m0)
            with mj_rollout.Rollout(nthread=nthread) as ro:
                states, _ = ro.rollout(models, datas, init_states, packed_ctrl, control_spec=ctrl_spec)
    finally:
        if lib is not None:
            lib.uninstall_passive_cb()
            lib.clear_effects()

    # Extract body COM positions at `ticks` (note: states[:, t-1] is state AFTER step t, matching track()!)
    sample_idx = np.asarray(ticks, dtype=np.int64) - 1
    T = len(sample_idx)
    K = len(body_ids)
    tracks = np.empty((B, T, K, 3), dtype=np.float64)
    valid = np.ones(B, dtype=bool)
    # Offset of qpos inside mjSTATE_FULLPHYSICS: [time (1), qpos (nq), qvel (nv), act (na), ...]
    qpos_off = 1

    view = mj.MjData(m0)
    apply_initial_state(m0, view, initial_state)
    for bi in range(B):
        m_cur = m0 if is_single_model else models[bi]
        if not is_single_model and bi > 0 and m_cur.nq != view.qpos.shape[0]:
            view = mj.MjData(m_cur)
            apply_initial_state(m_cur, view, initial_state)
        elif m_cur.nmocap > 0 or m_cur.neq > 0:
            apply_initial_state(m_cur, view, initial_state)
        st_b = states[bi, sample_idx]  # (T, nstate)
        if not np.isfinite(st_b).all():
            valid[bi] = False
            tracks[bi] = np.nan
            continue
        for ti in range(T):
            view.qpos[:] = st_b[ti, qpos_off : qpos_off + m_cur.nq]
            mj.mj_fwdPosition(m_cur, view)
            tracks[bi, ti] = view.xipos[body_ids]
        if not np.isfinite(tracks[bi]).all():
            valid[bi] = False
    return tracks, valid
