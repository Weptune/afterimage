"""Documented, strictly validated recording schema for Afterimage Native MuJoCo sessions.

Schema (`format: "afterimage-mujoco-recording"`):
  - version: 1 (interval-held controls `u: (T, nu)`), OR
  - version: 2 (lossless per-step controls `ctrl: (ticks[-1], nu)` with `control_encoding: "dense"`,
    plus optional `controller_recipe` provenance; `version: 2` may also carry `control_encoding: "interval_held"`
    with `u: (T, nu)`).
  - source            : non-empty string ("external_capture", "native_export",
                        "synthetic_demo_shift", "synthetic_demo_tether", etc.)
  - model_name        : string
  - model_fingerprint : sha256 hex digest of (nbody, njnt, nq, nv, na, nu, dt, body_names, actuator_names)
  - frame             : "mujoco.world.z_up"
  - units             : {"length": "m", "time": "s"}
  - dt                : positive float matching m.opt.timestep
  - key               : int (-1 for default pose, or 0 <= key < m.nkey)
  - initial_state     : {"qpos", "qvel", "act", plus optional "mocap_pos", "mocap_quat", "eq_active"}
  - actuators         : list[str] of length m.nu
  - bodies            : list[str] of dynamic body names (matching get_machine_parts(m))
  - ticks             : strictly increasing positive int list, len T (1 <= T <= 200, max tick <= 6000)
  - ctrl (v2 dense)   : (ticks[-1], nu) finite float list (exact executed per-step motor commands)
  - u (v1 interval)   : (T, nu) finite float list (interval-held commands for each tick segment)
  - xipos             : (T, Nb, 3) finite float list (body COM positions in MuJoCo world frame, metres)
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import mujoco as mj
import numpy as np

from .fast_sim import is_interval_constant_controls
from .sbi_features import N_TICKS, get_machine_parts

RECORDING_FORMAT = "afterimage-mujoco-recording"
RECORDING_VERSION_V1 = 1
RECORDING_VERSION = 2
SUPPORTED_RECORDING_VERSIONS = (1, 2)
MAX_RECORDING_STEPS = 6000
MAX_RECORDING_SAMPLES = 200


def model_fingerprint(m: mj.MjModel) -> str:
    """Stable SHA-256 fingerprint of a compiled MuJoCo model's structural interface."""
    _, bodies = get_machine_parts(m)
    body_names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(b)) or f"body_{b}" for b in bodies]
    act_names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}" for i in range(m.nu)]
    payload = {
        "nbody": int(m.nbody),
        "njnt": int(m.njnt),
        "nq": int(m.nq),
        "nv": int(m.nv),
        "na": int(m.na),
        "nu": int(m.nu),
        "dt": round(float(m.opt.timestep), 12),
        "bodies": body_names,
        "actuators": act_names,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def recording_digest(rec: dict[str, Any]) -> str:
    """Stable content digest for provenance binding."""
    return hashlib.sha256(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def get_initial_state_dict(m: mj.MjModel, key: int = -1) -> dict[str, Any]:
    d = mj.MjData(m)
    if key != -1:
        if type(key) is not int or not (0 <= key < m.nkey):
            raise ValueError(f"Invalid keyframe index: {key}")
        mj.mj_resetDataKeyframe(m, d, key)
    else:
        mj.mj_resetData(m, d)
    out: dict[str, Any] = {
        "qpos": d.qpos.tolist(),
        "qvel": d.qvel.tolist(),
        "act": d.act.tolist(),
    }
    if m.nmocap > 0:
        out["mocap_pos"] = d.mocap_pos.tolist()
        out["mocap_quat"] = d.mocap_quat.tolist()
    if m.neq > 0:
        out["eq_active"] = d.eq_active.astype(int).tolist()
    return out


def build_recording(
    m: mj.MjModel,
    ticks: np.ndarray,
    u: np.ndarray | None,
    xipos: np.ndarray,
    *,
    source: str,
    model_name: str,
    key: int = -1,
    initial_state: dict[str, Any] | None = None,
    ctrl: np.ndarray | None = None,
    controller_recipe: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a recording into the documented schema.

    When `ctrl` (per-step `(ticks[-1], nu)`) is supplied, emits `version: 2` with
    `control_encoding: "dense"` and lossless per-step `ctrl` (never averaging across intervals).
    When only interval-held `u` (`(len(ticks), nu)`) is supplied, emits backwards-compatible `version: 1`.
    Enforces `MAX_RECORDING_STEPS` and `MAX_RECORDING_SAMPLES` at export time as well as load time.
    """
    ticks_arr = np.asarray(ticks, dtype=np.int64)
    if ticks_arr.ndim != 1 or len(ticks_arr) == 0:
        raise ValueError("Recording 'ticks' must be a non-empty 1D array of positive integers.")
    if int(ticks_arr[0]) <= 0 or (len(ticks_arr) > 1 and not bool(np.all(np.diff(ticks_arr) > 0))):
        raise ValueError("Recording 'ticks' must be strictly increasing positive integers.")
    n_steps = int(ticks_arr[-1])
    if n_steps > MAX_RECORDING_STEPS:
        raise ValueError(f"Recording duration ({n_steps} steps) exceeds the {MAX_RECORDING_STEPS}-step limit.")
    if len(ticks_arr) > MAX_RECORDING_SAMPLES:
        raise ValueError(f"Recording has {len(ticks_arr)} samples, exceeding the {MAX_RECORDING_SAMPLES}-sample limit.")

    _, bodies = get_machine_parts(m)
    body_names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(b)) or f"body_{b}" for b in bodies]
    act_names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}" for i in range(m.nu)]
    init_st = initial_state if initial_state is not None else get_initial_state_dict(m, key=key)

    use_dense = ctrl is not None
    if not use_dense:
        if u is None:
            raise ValueError("build_recording requires either dense `ctrl` or interval-held `u`.")
        u_arr = np.asarray(u, dtype=np.float64)
        if u_arr.shape == (n_steps, m.nu) and len(ticks_arr) != n_steps:
            use_dense = True
            ctrl = u_arr

    out: dict[str, Any] = {
        "format": RECORDING_FORMAT,
        "version": RECORDING_VERSION if use_dense else RECORDING_VERSION_V1,
        "source": str(source),
        "model_name": str(model_name),
        "model_fingerprint": model_fingerprint(m),
        "frame": "mujoco.world.z_up",
        "units": {"length": "m", "time": "s"},
        "dt": float(m.opt.timestep),
        "key": int(key),
        "initial_state": init_st,
        "actuators": act_names,
        "bodies": body_names,
        "ticks": [int(t) for t in ticks_arr.tolist()],
        "xipos": np.asarray(xipos, dtype=np.float64).tolist(),
    }
    if use_dense:
        ctrl_arr = np.asarray(ctrl, dtype=np.float64)
        if ctrl_arr.shape != (n_steps, m.nu):
            raise ValueError(f"Dense recording 'ctrl' must have shape ({n_steps}, {m.nu}), got {ctrl_arr.shape}.")
        if not np.isfinite(ctrl_arr).all():
            raise ValueError("Dense recording 'ctrl' contains non-finite values.")
        out["control_encoding"] = "dense"
        out["ctrl"] = ctrl_arr.tolist()
        if controller_recipe is not None:
            out["controller_recipe"] = controller_recipe
    else:
        u_arr = np.asarray(u, dtype=np.float64)
        if u_arr.shape != (len(ticks_arr), m.nu):
            raise ValueError(f"Interval-held recording 'u' must have shape ({len(ticks_arr)}, {m.nu}), got {u_arr.shape}.")
        if not np.isfinite(u_arr).all():
            raise ValueError("Recording 'u' contains non-finite values.")
        out["u"] = u_arr.tolist()
    if metadata:
        out["metadata"] = metadata
    return out


def _validate_control_matrix(raw: Any, expected_rows: int, nu: int, field_name: str) -> np.ndarray:
    if not isinstance(raw, list) or len(raw) != expected_rows:
        raise ValueError(f"Recording '{field_name}' must have {expected_rows} rows.")
    for row in raw:
        if not isinstance(row, list) or len(row) != nu or any(type(v) not in (int, float) for v in row):
            raise ValueError(f"Each row of recording '{field_name}' must contain {nu} numeric actuator commands.")
    arr = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"Recording '{field_name}' contains non-finite values.")
    if nu > 0 and float(np.max(np.abs(arr))) > 1e8:
        raise ValueError(f"Recording '{field_name}' contains out-of-range command magnitudes.")
    return arr


def validate_recording(
    rec: Any,
    m: mj.MjModel,
    *,
    expected_key: int | None = None,
    expected_initial_state: dict[str, Any] | None = None,
    require_samples: int | None = None,
    min_samples: int = 3,
    check_initial_match: bool = True,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], dict[str, Any]]:
    """Strictly validate a v1 or v2 recording against `m` and return `((ticks, controls, xipos), meta)`.

    `controls` is `(int(ticks[-1]), nu)` for v2 dense recordings and `(len(ticks), nu)` for v1
    interval-held recordings. Both decode losslessly through `fast_sim.build_control_array`.
    """
    if not isinstance(rec, dict):
        raise ValueError("Recording must be a JSON object.")
    rec_ver = rec.get("version")
    if rec.get("format") != RECORDING_FORMAT or type(rec_ver) is not int or rec_ver not in SUPPORTED_RECORDING_VERSIONS:
        raise ValueError(
            f"Unsupported recording format. Expected format='{RECORDING_FORMAT}' and version in {SUPPORTED_RECORDING_VERSIONS}."
        )

    source = rec.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Recording must include a non-empty 'source' label.")

    if rec.get("frame") != "mujoco.world.z_up":
        raise ValueError("Recording coordinate frame must be 'mujoco.world.z_up'.")
    units = rec.get("units")
    if not isinstance(units, dict) or units.get("length") != "m" or units.get("time") != "s":
        raise ValueError("Recording units must specify {'length': 'm', 'time': 's'}.")

    dt = rec.get("dt")
    if not isinstance(dt, (int, float)) or not np.isfinite(dt) or abs(float(dt) - float(m.opt.timestep)) > 1e-9:
        raise ValueError(f"Recording timestep ({dt}) does not match model timestep ({m.opt.timestep}).")

    fp = model_fingerprint(m)
    rec_fp = rec.get("model_fingerprint")
    if not isinstance(rec_fp, str) or rec_fp != fp:
        raise ValueError(
            f"Recording model_fingerprint ({rec_fp}) does not match the currently loaded model ({fp})."
        )

    _, bodies = get_machine_parts(m)
    exp_bodies = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(b)) or f"body_{b}" for b in bodies]
    exp_acts = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}" for i in range(m.nu)]
    if rec.get("bodies") != exp_bodies:
        raise ValueError(
            f"Partial or mismatched body observations are not supported. Expected {len(exp_bodies)} bodies {exp_bodies}."
        )
    if rec.get("actuators") != exp_acts:
        raise ValueError(f"Recording actuators do not match the loaded model: expected {exp_acts}.")

    rec_key = rec.get("key")
    if type(rec_key) is not int or rec_key < -1 or rec_key >= m.nkey:
        raise ValueError(f"Recording keyframe index ({rec_key}) is invalid for this model (nkey={m.nkey}).")

    init_st = rec.get("initial_state")
    if not isinstance(init_st, dict) or not all(k in init_st for k in ("qpos", "qvel", "act")):
        raise ValueError("Recording must include initial_state with qpos, qvel, and act.")
    try:
        rq = np.asarray(init_st["qpos"], dtype=np.float64)
        rv = np.asarray(init_st["qvel"], dtype=np.float64)
        ra = np.asarray(init_st["act"], dtype=np.float64)
    except Exception as exc:
        raise ValueError(f"Invalid initial_state arrays: {exc}") from exc
    if rq.shape != (m.nq,) or rv.shape != (m.nv,) or ra.shape != (m.na,):
        raise ValueError("Recording initial_state dimensions do not match the loaded model.")
    if not (np.isfinite(rq).all() and np.isfinite(rv).all() and np.isfinite(ra).all()):
        raise ValueError("Recording initial_state contains non-finite values.")
    if m.nmocap > 0:
        if "mocap_pos" in init_st:
            rmp = np.asarray(init_st["mocap_pos"], dtype=np.float64)
            if rmp.shape != (m.nmocap, 3) or not np.isfinite(rmp).all():
                raise ValueError("Recording initial_state.mocap_pos has invalid shape or non-finite values.")
        if "mocap_quat" in init_st:
            rmq = np.asarray(init_st["mocap_quat"], dtype=np.float64)
            if rmq.shape != (m.nmocap, 4) or not np.isfinite(rmq).all():
                raise ValueError("Recording initial_state.mocap_quat has invalid shape or non-finite values.")
    if m.neq > 0 and "eq_active" in init_st:
        req = np.asarray(init_st["eq_active"], dtype=np.int64)
        if req.shape != (m.neq,):
            raise ValueError("Recording initial_state.eq_active has invalid shape.")

    if check_initial_match:
        if expected_initial_state is not None:
            ref_st = expected_initial_state
        else:
            ref_key = expected_key if expected_key is not None else -1
            ref_st = get_initial_state_dict(m, key=ref_key)
        eq = np.asarray(ref_st["qpos"], dtype=np.float64)
        ev = np.asarray(ref_st["qvel"], dtype=np.float64)
        ea = np.asarray(ref_st["act"], dtype=np.float64)
        mismatch = (
            (rq.size and float(np.max(np.abs(rq - eq))) > 1e-6)
            or (rv.size and float(np.max(np.abs(rv - ev))) > 1e-6)
            or (ra.size and float(np.max(np.abs(ra - ea))) > 1e-6)
        )
        if not mismatch and m.nmocap > 0 and "mocap_pos" in init_st and "mocap_pos" in ref_st:
            mismatch = float(np.max(np.abs(np.asarray(init_st["mocap_pos"]) - np.asarray(ref_st["mocap_pos"])))) > 1e-6
        if not mismatch and m.nmocap > 0 and "mocap_quat" in init_st and "mocap_quat" in ref_st:
            mismatch = float(np.max(np.abs(np.asarray(init_st["mocap_quat"]) - np.asarray(ref_st["mocap_quat"])))) > 1e-6
        if not mismatch and m.neq > 0 and "eq_active" in init_st and "eq_active" in ref_st:
            mismatch = not np.array_equal(np.asarray(init_st["eq_active"], dtype=np.int64), np.asarray(ref_st["eq_active"], dtype=np.int64))
        if mismatch:
            raise ValueError(
                f"Recording initial_state (key={rec_key}) does not match the current starting state. "
                "Switch to the matching Start state keyframe before loading this recording."
            )

    # Validate ticks: non-empty strictly increasing positive integers
    raw_ticks = rec.get("ticks")
    if not isinstance(raw_ticks, list) or len(raw_ticks) == 0:
        raise ValueError("Recording 'ticks' must be a non-empty list of positive integers.")
    if any(type(t) is not int or t <= 0 for t in raw_ticks):
        raise ValueError("Every entry in 'ticks' must be a positive integer.")
    ticks = np.asarray(raw_ticks, dtype=np.int64)
    if len(ticks) > 1 and not bool(np.all(np.diff(ticks) > 0)):
        raise ValueError("Recording 'ticks' must be strictly increasing.")
    n_steps = int(ticks[-1])
    if n_steps > MAX_RECORDING_STEPS:
        raise ValueError(f"Recording duration ({n_steps} steps) exceeds the {MAX_RECORDING_STEPS}-step limit.")
    if len(ticks) > MAX_RECORDING_SAMPLES:
        raise ValueError(f"Recording has {len(ticks)} samples, exceeding the {MAX_RECORDING_SAMPLES}-sample limit.")
    if len(ticks) < min_samples:
        raise ValueError(f"Recording needs at least {min_samples} samples, got {len(ticks)}.")
    if require_samples is not None and len(ticks) != require_samples:
        raise ValueError(
            f"This operation requires exactly {require_samples} samples (got {len(ticks)}); silent truncation is disabled."
        )

    # Validate controls: v2 dense `ctrl: (n_steps, nu)` or v1/v2 interval-held `u: (T, nu)`
    if rec_ver == 2:
        encoding = rec.get("control_encoding", "dense" if "ctrl" in rec else "interval_held")
        if encoding == "dense":
            controls = _validate_control_matrix(rec.get("ctrl"), n_steps, m.nu, "ctrl")
        elif encoding == "interval_held":
            controls = _validate_control_matrix(rec.get("u"), len(ticks), m.nu, "u")
        else:
            raise ValueError(f"Unsupported recording control_encoding: {encoding!r}.")
    else:
        encoding = "interval_held"
        controls = _validate_control_matrix(rec.get("u"), len(ticks), m.nu, "u")

    # Validate xipos: (T, Nb, 3) exact XYZ shape, all finite
    raw_x = rec.get("xipos")
    nb = len(bodies)
    if not isinstance(raw_x, list) or len(raw_x) != len(ticks):
        raise ValueError(f"Recording 'xipos' must have {len(ticks)} time frames matching 'ticks'.")
    for tf in raw_x:
        if not isinstance(tf, list) or len(tf) != nb:
            raise ValueError(f"Each frame in 'xipos' must contain {nb} body positions (full observations required).")
        for pt in tf:
            if not isinstance(pt, list) or len(pt) != 3 or any(type(v) not in (int, float) for v in pt):
                raise ValueError("Each body position in 'xipos' must be a 3-element numeric [x, y, z] list.")
    xipos = np.asarray(raw_x, dtype=np.float64)
    if xipos.shape != (len(ticks), nb, 3) or not np.isfinite(xipos).all():
        raise ValueError("Recording 'xipos' must have finite shape (T, Nb, 3).")

    interval_const = is_interval_constant_controls(ticks, controls)
    meta = {
        "version": rec_ver,
        "control_encoding": encoding,
        "is_interval_constant": bool(interval_const),
        "n_control_steps": n_steps,
        "controller_recipe": rec.get("controller_recipe"),
        "source": source.strip(),
        "model_name": str(rec.get("model_name", "")),
        "model_fingerprint": fp,
        "key": rec_key,
        "initial_state": init_st,
        "n_samples": len(ticks),
        "steps": n_steps,
        "duration_s": round(float(n_steps * m.opt.timestep), 4),
        "digest": recording_digest(rec),
        "is_synthetic": source.strip().startswith("synthetic_"),
    }
    return (ticks, controls, xipos), meta
