"""Frozen deterministic learned-policy adapter for native MuJoCo rollouts and counterfactual audits.

Design principles:
  - Strictly isolated from optional ML runtimes (PyTorch/ONNX): executes extracted deterministic
    MLP policies in pure NumPy `float64` (exact upcast of frozen float32/float64 weights) so normal
    replay and learned-policy rollouts work deterministically with zero extra runtime dependencies.
  - Supports both bundled repository policies (`sandbox/examples/*/policy_spec.json`) and
    independently supplied external feedforward policies loaded at runtime without editing the repo
    (paired `policy_spec.json` + `.npz`, or self-contained `.aipolicy.json` bundles embedded in
    saved `.aiworld` files for portable reopen).
  - Supports both contiguous `qpos_qvel` slices and explicit named per-channel observation mappings
    (`observation.kind == "channels"` supporting `qpos` with `identity`/`sin`/`cos`, `qvel`,
    `body_xpos`, and `sensor` channels).
  - Strictly validates SHA-256 weight integrity, ordered joint/DOF names, joint types & axes,
    observation channels, driven actuator joints & control ranges, and exact base control period
    (`control_period_s`, distinguishing base `dt` from internal solver `substeps`).
  - Preserves decision phase (`phase_offset`) and held control (`held_ctrl`) across continuations,
    unaligned branch cuts, grace windows, save/reopen, and physics substeps.
"""
from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"

_JNT_TYPE_NAME = {
    int(mj.mjtJoint.mjJNT_FREE): "free",
    int(mj.mjtJoint.mjJNT_BALL): "ball",
    int(mj.mjtJoint.mjJNT_SLIDE): "slide",
    int(mj.mjtJoint.mjJNT_HINGE): "hinge",
}

_JNT_QPOS_DIM = {
    int(mj.mjtJoint.mjJNT_FREE): 7,
    int(mj.mjtJoint.mjJNT_BALL): 4,
    int(mj.mjtJoint.mjJNT_SLIDE): 1,
    int(mj.mjtJoint.mjJNT_HINGE): 1,
}

_JNT_QVEL_DIM = {
    int(mj.mjtJoint.mjJNT_FREE): 6,
    int(mj.mjtJoint.mjJNT_BALL): 3,
    int(mj.mjtJoint.mjJNT_SLIDE): 1,
    int(mj.mjtJoint.mjJNT_HINGE): 1,
}

# Process-local cache of checked external policies keyed by (policy_id, weights_sha256, spec_sha256).
# The same weights with another scale, input list or activation are another policy.
_EXTERNAL_POLICY_STORE: dict[tuple[str, str, str], dict[str, Any]] = {}


class PolicyAssetError(ValueError):
    """Raised when a frozen policy artifact is missing, corrupted, or incompatible with the model."""


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _spec_sha256(spec: dict[str, Any]) -> str:
    """Digest of everything in a policy file except the weights, which have their own digest."""
    def plain(v: Any) -> Any:
        # A browser saves 1.0 as 1. Both must give the same digest.
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        return [plain(x) for x in v] if isinstance(v, (list, tuple)) else v

    body = {k: v for k, v in spec.items() if k not in ("format", "weights_npz_b64")}
    return _sha256_bytes(json.dumps(plain(body), sort_keys=True, separators=(",", ":")).encode())


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def clear_external_policy_store() -> None:
    """Clear process-local external policy cache (primarily for isolated unit tests)."""
    _EXTERNAL_POLICY_STORE.clear()


def _external_policy_asset(spec: dict[str, Any], weights_npz_b64: str) -> dict[str, Any]:
    """Check the envelope of an external policy file. The caller checks the contents before storing it."""
    if not isinstance(spec, dict):
        raise PolicyAssetError("External policy spec must be a JSON object.")
    fmt = spec.get("format")
    if fmt not in ("afterimage-frozen-policy", "afterimage-frozen-policy-bundle"):
        raise PolicyAssetError(
            f"Unsupported policy format {fmt!r}. Expected 'afterimage-frozen-policy'."
        )
    pid = str(spec.get("policy_id", "")).strip()
    if not pid:
        raise PolicyAssetError("External policy spec is missing a non-empty 'policy_id'.")
    if not isinstance(weights_npz_b64, str) or not weights_npz_b64.strip():
        raise PolicyAssetError(f"External policy '{pid}' is missing base64-encoded .npz weights.")
    try:
        raw = base64.b64decode(weights_npz_b64, validate=True)
    except Exception as exc:
        raise PolicyAssetError(f"External policy '{pid}' weights are not valid base64: {exc}") from exc
    if not raw or len(raw) > 32 * 1024 * 1024:
        raise PolicyAssetError(f"External policy '{pid}' weights size ({len(raw)} bytes) is invalid.")

    actual_sha = _sha256_bytes(raw)
    spec_sha = str(spec.get("weights_sha256", "")).strip()
    if not spec_sha:
        raise PolicyAssetError(
            f"External policy '{pid}' must declare 'weights_sha256' for tamper-evident verification."
        )
    if actual_sha != spec_sha:
        raise PolicyAssetError(
            f"External policy '{pid}' weights SHA-256 mismatch: expected {spec_sha[:12]}…, got {actual_sha[:12]}…."
        )

    clean_spec = deepcopy(spec)
    clean_spec.pop("weights_npz_b64", None)
    clean_spec["format"] = "afterimage-frozen-policy"
    return dict(
        policy_id=pid,
        weights_sha256=actual_sha,
        spec_sha256=_spec_sha256(clean_spec),
        spec=clean_spec,
        weights_npz_b64=weights_npz_b64,
    )


def parse_external_policy_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Extract `(spec, weights_npz_b64)` from either a self-contained bundle or paired upload."""
    if not isinstance(payload, dict):
        raise PolicyAssetError("External policy payload must be a JSON object.")
    if isinstance(payload.get("spec"), dict) and isinstance(payload.get("weights_npz_b64"), str):
        return dict(payload["spec"]), payload["weights_npz_b64"]
    if isinstance(payload.get("policy_spec"), dict) and isinstance(payload.get("weights_npz_b64"), str):
        return dict(payload["policy_spec"]), payload["weights_npz_b64"]
    if payload.get("format") in ("afterimage-frozen-policy", "afterimage-frozen-policy-bundle") and isinstance(payload.get("weights_npz_b64"), str):
        spec = dict(payload)
        b64 = spec.pop("weights_npz_b64")
        return spec, b64
    raise PolicyAssetError(
        "Provide either a self-contained .aipolicy.json bundle (with 'weights_npz_b64') "
        "or both policy_spec.json and its matching .npz weights file."
    )


def discover_bundled_policies() -> dict[str, tuple[Path, dict[str, Any]]]:
    """Scan `sandbox/examples/*/policy_spec.json` for documented bundled frozen policy artifacts."""
    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    if not EXAMPLES_DIR.exists():
        return found
    for spec_path in sorted(EXAMPLES_DIR.glob("*/policy_spec.json")):
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            pid = str(spec.get("policy_id", "")).strip()
            if pid and spec.get("format") == "afterimage-frozen-policy":
                found[pid] = (spec_path.parent, spec)
        except Exception:
            continue
    return found


def _resolve_obs_channels(m: mj.MjModel, obs_spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve and strictly validate every declared channel for `observation.kind == 'channels'`."""
    channels = obs_spec.get("channels")
    if not isinstance(channels, list) or not channels:
        raise PolicyAssetError("Observation kind 'channels' requires a non-empty 'channels' list.")

    resolved: list[dict[str, Any]] = []
    for idx, ch in enumerate(channels):
        if not isinstance(ch, dict):
            raise PolicyAssetError(f"Observation channel {idx} must be an object.")
        src = str(ch.get("source", "")).strip().lower()
        transform = str(ch.get("transform", "identity")).strip().lower()
        if transform not in ("identity", "sin", "cos"):
            raise PolicyAssetError(
                f"Observation channel {idx} has unsupported transform {transform!r} (use identity, sin, or cos)."
            )
        clip = ch.get("clip")
        if clip is not None:
            if not (isinstance(clip, list) and len(clip) == 2 and all(isinstance(v, (int, float)) for v in clip)):
                raise PolicyAssetError(f"Observation channel {idx} clip must be [low, high].")
            clip = [float(clip[0]), float(clip[1])]

        if src in ("qpos", "qvel"):
            jname = ch.get("joint")
            if not isinstance(jname, str) or not jname.strip():
                raise PolicyAssetError(f"Observation channel {idx} ({src}) requires a 'joint' name.")
            jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                avail = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
                raise PolicyAssetError(
                    f"Observation channel {idx} references missing joint '{jname}' (model joints: {avail})."
                )
            jtype = int(m.jnt_type[jid])
            jtype_name = _JNT_TYPE_NAME.get(jtype, str(jtype))
            if ch.get("joint_type") and str(ch["joint_type"]) != jtype_name:
                raise PolicyAssetError(
                    f"Observation channel {idx} joint '{jname}' type mismatch: policy expects '{ch['joint_type']}', "
                    f"model has '{jtype_name}'."
                )
            if "axis" in ch and jtype_name in ("slide", "hinge"):
                exp_ax = np.asarray(ch["axis"], dtype=np.float64)
                act_ax = np.asarray(m.jnt_axis[jid], dtype=np.float64)
                if not np.allclose(act_ax, exp_ax, atol=1e-5):
                    raise PolicyAssetError(
                        f"Observation channel {idx} joint '{jname}' axis mismatch: policy expects {exp_ax.tolist()}, "
                        f"model has {act_ax.round(6).tolist()}."
                    )
            sub_idx = int(ch.get("index", 0))
            dim_avail = _JNT_QPOS_DIM[jtype] if src == "qpos" else _JNT_QVEL_DIM[jtype]
            if not (0 <= sub_idx < dim_avail):
                raise PolicyAssetError(
                    f"Observation channel {idx} ({src} of joint '{jname}') index {sub_idx} out of range [0, {dim_avail})."
                )
            adr = int(m.jnt_qposadr[jid] if src == "qpos" else m.jnt_dofadr[jid]) + sub_idx
            label = str(ch.get("label") or (f"{transform}({jname} {src})" if transform != "identity" else f"{jname} {src}"))
            resolved.append(dict(
                index=idx, source=src, joint=jname, joint_id=jid, adr=adr,
                transform=transform, clip=clip, label=label,
            ))
        elif src == "body_xpos":
            bname = ch.get("body")
            if not isinstance(bname, str) or not bname.strip():
                raise PolicyAssetError(f"Observation channel {idx} (body_xpos) requires a 'body' name.")
            bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, bname)
            if bid < 0:
                avail = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
                raise PolicyAssetError(
                    f"Observation channel {idx} references missing body '{bname}' (model bodies: {avail})."
                )
            axis = int(ch.get("axis", 0))
            if axis not in (0, 1, 2):
                raise PolicyAssetError(f"Observation channel {idx} (body_xpos) axis must be 0, 1, or 2.")
            label = str(ch.get("label") or f"{bname} xpos[{'xyz'[axis]}]")
            resolved.append(dict(
                index=idx, source=src, body=bname, body_id=bid, axis=axis,
                transform=transform, clip=clip, label=label,
            ))
        elif src == "sensor":
            sname = ch.get("sensor")
            if not isinstance(sname, str) or not sname.strip():
                raise PolicyAssetError(f"Observation channel {idx} (sensor) requires a 'sensor' name.")
            sid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SENSOR, sname)
            if sid < 0:
                avail = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_SENSOR, i) for i in range(m.nsensor)]
                raise PolicyAssetError(
                    f"Observation channel {idx} references missing sensor '{sname}' (model sensors: {avail})."
                )
            sub_idx = int(ch.get("index", 0))
            sdim = int(m.sensor_dim[sid])
            if not (0 <= sub_idx < sdim):
                raise PolicyAssetError(
                    f"Observation channel {idx} (sensor '{sname}') index {sub_idx} out of range [0, {sdim})."
                )
            adr = int(m.sensor_adr[sid]) + sub_idx
            label = str(ch.get("label") or f"{sname}[{sub_idx}]")
            resolved.append(dict(
                index=idx, source=src, sensor=sname, sensor_id=sid, adr=adr,
                transform=transform, clip=clip, label=label,
            ))
        else:
            raise PolicyAssetError(
                f"Observation channel {idx} has unsupported source {src!r} (use qpos, qvel, body_xpos, or sensor)."
            )
    return resolved


def _model_obs_dim(m: mj.MjModel, obs_spec: dict[str, Any]) -> int:
    kind = obs_spec.get("kind", "qpos_qvel")
    if kind == "channels":
        return len(_resolve_obs_channels(m, obs_spec))
    if kind != "qpos_qvel":
        raise PolicyAssetError(f"Unsupported observation spec kind: {kind!r}.")
    q_start = int(obs_spec.get("qpos_start", 0))
    q_end = m.nq if obs_spec.get("qpos_end") is None else int(obs_spec["qpos_end"])
    if not (0 <= q_start <= q_end <= m.nq):
        raise PolicyAssetError(f"Observation qpos slice [{q_start}:{q_end}] does not fit model nq={m.nq}.")
    return (q_end - q_start) + int(m.nv)


def resolve_effective_frame_skip(
    m: mj.MjModel,
    spec: dict[str, Any],
    recipe_frame_skip: int | None = None,
    *,
    substeps: int = 1,
) -> tuple[int, float, float]:
    """Resolve and validate the base-step frame skip for `spec`'s intended control period.

    Distinguishes base model timestep (`dt_base = m.opt.timestep * substeps`) from internal solver
    substeps (`substeps`). Rejects any model whose base timestep cannot realize the declared
    `control_period_s`, and rejects any recipe whose explicit `frame_skip` violates `control_period_s`.
    """
    act_spec = spec.get("action") or {}
    sub = int(substeps)
    if sub < 1:
        raise PolicyAssetError(f"Invalid solver substeps={sub}.")
    dt_base = float(m.opt.timestep) * sub
    if dt_base <= 0.0:
        raise PolicyAssetError(f"Invalid model timestep: {dt_base}.")

    target_period = act_spec.get("control_period_s")
    if target_period is not None:
        target_period_f = float(target_period)
        ratio = target_period_f / dt_base
        eff_skip = int(round(ratio))
        if eff_skip < 1 or abs(ratio - eff_skip) > 1e-6:
            raise PolicyAssetError(
                f"Model base timestep ({dt_base:g} s) cannot realize policy control period "
                f"{target_period_f:g} s (ratio {ratio:.4f} is not a positive integer)."
            )
    else:
        eff_skip = int(act_spec.get("frame_skip", 1))
        if eff_skip < 1:
            raise PolicyAssetError(f"Invalid policy frame_skip={eff_skip}.")
        target_period_f = eff_skip * dt_base

    if recipe_frame_skip is not None:
        req_skip = int(recipe_frame_skip)
        if req_skip != eff_skip:
            req_hz = round(1.0 / (dt_base * max(1, req_skip)), 2)
            exp_hz = round(1.0 / target_period_f, 2)
            raise PolicyAssetError(
                f"Requested frame_skip={req_skip} on dt={dt_base:g} s yields {req_hz:g} Hz, "
                f"which does not match the policy's declared {exp_hz:g} Hz ({target_period_f:g} s, expected frame_skip={eff_skip})."
            )

    return eff_skip, dt_base, target_period_f


def is_policy_compatible(
    m: mj.MjModel,
    spec: dict[str, Any],
    *,
    substeps: int = 1,
    recipe_frame_skip: int | None = None,
) -> tuple[bool, str | None]:
    """Strictly validate ordered joints, types, axes, obs channels, driven actuators, ctrl ranges, and clock."""
    obs_spec = spec.get("observation") or {}
    act_spec = spec.get("action") or {}
    contract = spec.get("model_contract") or {}

    try:
        resolve_effective_frame_skip(m, spec, recipe_frame_skip=recipe_frame_skip, substeps=substeps)
    except PolicyAssetError as exc:
        return False, str(exc)

    # Validate ordered joint / DOF contract first so channel-swap mismatches report the exact joint!
    exp_joints = contract.get("joints")
    if isinstance(exp_joints, list):
        if int(m.njnt) != len(exp_joints):
            return False, f"Joint count mismatch: policy expects {len(exp_joints)} joints, model has {m.njnt}."
        for idx, ej in enumerate(exp_joints):
            actual_name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, idx)
            actual_type = _JNT_TYPE_NAME.get(int(m.jnt_type[idx]), str(int(m.jnt_type[idx])))
            if actual_name != ej["name"]:
                return False, (
                    f"Joint channel order mismatch at index {idx}: policy expects '{ej['name']}' "
                    f"({ej['type']}), model has '{actual_name}' ({actual_type})."
                )
            if actual_type != ej["type"]:
                return False, f"Joint '{actual_name}' type mismatch: policy expects '{ej['type']}', model has '{actual_type}'."
            if "axis" in ej and actual_type in ("slide", "hinge"):
                exp_ax = np.asarray(ej["axis"], dtype=np.float64)
                act_ax = np.asarray(m.jnt_axis[idx], dtype=np.float64)
                if not np.allclose(act_ax, exp_ax, atol=1e-5):
                    return False, (
                        f"Joint '{actual_name}' axis mismatch: policy expects {exp_ax.tolist()}, "
                        f"model has {act_ax.round(6).tolist()}."
                    )

    try:
        actual_obs = _model_obs_dim(m, obs_spec)
    except PolicyAssetError as exc:
        return False, str(exc)
    exp_obs = int(obs_spec.get("dim", -1))
    exp_act = int(act_spec.get("dim", -1))
    if actual_obs != exp_obs:
        return False, f"Observation dimension mismatch: policy expects {exp_obs}, model provides {actual_obs}."
    if int(m.nu) != exp_act:
        return False, f"Action dimension mismatch: policy expects {exp_act} actuators, model has {m.nu}."

    # Ordered actuator contract validation (names, driven joints, and control limits)
    exp_acts = contract.get("actuators")
    if isinstance(exp_acts, list):
        if int(m.nu) != len(exp_acts):
            return False, f"Actuator count mismatch: policy expects {len(exp_acts)}, model has {m.nu}."
        for idx, ea in enumerate(exp_acts):
            actual_aname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, idx)
            if actual_aname != ea["name"]:
                return False, f"Actuator order mismatch at index {idx}: policy expects '{ea['name']}', model has '{actual_aname}'."
            if "joint" in ea:
                trntype = int(m.actuator_trntype[idx])
                j_id = int(m.actuator_trnid[idx, 0]) if trntype == int(mj.mjtTrn.mjTRN_JOINT) else -1
                driven_jname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j_id) if j_id >= 0 else None
                if driven_jname != ea["joint"]:
                    return False, (
                        f"Actuator '{actual_aname}' drives joint '{driven_jname}', "
                        f"but policy expects joint '{ea['joint']}'."
                    )
            if "ctrlrange" in ea and ea["ctrlrange"] is not None:
                if not bool(m.actuator_ctrllimited[idx]):
                    return False, f"Actuator '{actual_aname}' must be ctrl-limited to {ea['ctrlrange']}."
                exp_rng = np.asarray(ea["ctrlrange"], dtype=np.float64)
                act_rng = np.asarray(m.actuator_ctrlrange[idx], dtype=np.float64)
                if not np.allclose(act_rng, exp_rng, atol=1e-6):
                    return False, (
                        f"Actuator '{actual_aname}' ctrlrange {act_rng.tolist()} does not match "
                        f"policy action range {exp_rng.tolist()}."
                    )
    else:
        exp_names = act_spec.get("actuator_names")
        if isinstance(exp_names, list) and len(exp_names) == m.nu:
            actual_names = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
            if actual_names != exp_names:
                return False, f"Actuator order/names mismatch: policy expects {exp_names}, model has {actual_names}."

    return True, None


def _channel_mapping_digest(spec: dict[str, Any], eff_skip: int, control_period_s: float) -> str:
    payload = dict(
        model_contract=spec.get("model_contract"),
        observation=spec.get("observation"),
        action=dict(spec.get("action") or {}, effective_frame_skip=int(eff_skip), control_period_s=round(control_period_s, 6)),
        runtime=spec.get("runtime"),
    )
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:16]


def _policy_summary_entry(
    m: mj.MjModel,
    pid: str,
    spec: dict[str, Any],
    *,
    source_kind: str = "bundled",
) -> dict[str, Any]:
    eff_skip, dt_base, ctrl_period = resolve_effective_frame_skip(m, spec)
    actual_hz = round(1.0 / ctrl_period, 2)
    return dict(
        policy_id=pid,
        name=spec.get("name", pid),
        algorithm=spec.get("algorithm", "Frozen MLP"),
        architecture=spec.get("architecture", ""),
        weights_sha256=spec.get("weights_sha256"),
        source=spec.get("source") or {},
        source_kind=source_kind,
        obs_kind=str((spec.get("observation") or {}).get("kind", "qpos_qvel")),
        obs_dim=int(spec["observation"]["dim"]),
        act_dim=int(spec["action"]["dim"]),
        frame_skip=eff_skip,
        base_dt=dt_base,
        control_period_s=round(ctrl_period, 6),
        control_hz=actual_hz,
        channel_digest=_channel_mapping_digest(spec, eff_skip, ctrl_period),
        spec_sha256=_spec_sha256(spec) if source_kind == "external" else None,
        runtime=spec.get("runtime") or {},
    )


def list_available_policies(
    m: mj.MjModel,
    external_policies: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return UI-friendly metadata for bundled and session-loaded external frozen policies compatible with `m`."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    if external_policies:
        for pid, asset in external_policies.items():
            spec = asset.get("spec")
            if not isinstance(spec, dict):
                continue
            ok, _ = is_policy_compatible(m, spec)
            if not ok:
                continue
            out.append(_policy_summary_entry(m, pid, spec, source_kind="external"))
            seen.add(pid)
    for pid, (folder, spec) in discover_bundled_policies().items():
        if pid in seen:
            continue
        ok, _ = is_policy_compatible(m, spec)
        if not ok:
            continue
        wpath = folder / str(spec.get("weights_file", ""))
        if not wpath.exists():
            continue
        out.append(_policy_summary_entry(m, pid, spec, source_kind="bundled"))
        seen.add(pid)
    return out


def _apply_activation(x: np.ndarray, act: str) -> np.ndarray:
    a = act.lower()
    if a == "relu":
        return np.maximum(0.0, x)
    if a == "tanh":
        return np.tanh(x)
    if a == "elu":
        return np.where(x > 0.0, x, np.exp(x) - 1.0)
    if a in ("none", "linear", "identity", ""):
        return x
    raise PolicyAssetError(f"Unsupported layer activation: {act!r}.")


class FrozenMLPPolicy:
    """Deterministic pure-NumPy float64 feedforward MLP policy with verified weights, contract, and clock."""

    def __init__(
        self,
        spec: dict[str, Any],
        layers: list[tuple[np.ndarray, np.ndarray]],
        weights_sha256: str,
        *,
        effective_frame_skip: int,
        dt_base: float,
        control_period_s: float,
        resolved_channels: list[dict[str, Any]] | None = None,
        source_kind: str = "bundled",
    ) -> None:
        self.spec = spec
        self.policy_id = str(spec["policy_id"])
        self._scratch: tuple[mj.MjModel, mj.MjData] | None = None
        self.name = str(spec.get("name", self.policy_id))
        self.weights_sha256 = weights_sha256
        self.source_kind = source_kind
        self.layers = layers  # [(W_T_f64, b_f64), ...]
        obs_spec = spec["observation"]
        act_spec = spec["action"]
        rt = spec.get("runtime") or {}
        self.obs_kind = str(obs_spec.get("kind", "qpos_qvel"))
        self.resolved_channels = resolved_channels
        self.qpos_start = int(obs_spec.get("qpos_start", 0))
        self.qpos_end = None if obs_spec.get("qpos_end") is None else int(obs_spec["qpos_end"])
        self.qvel_clip = obs_spec.get("qvel_clip")
        self.obs_norm = obs_spec.get("normalization")
        self.obs_dim = int(obs_spec["dim"])
        if self.resolved_channels is not None:
            self.obs_labels = [ch["label"] for ch in self.resolved_channels]
        else:
            self.obs_labels = list(obs_spec.get("labels") or [f"obs_{i}" for i in range(self.obs_dim)])
        self.act_dim = int(act_spec["dim"])
        self.squash = str(act_spec.get("squash", "tanh"))
        self.act_low = np.asarray(act_spec.get("low", [-1.0] * self.act_dim), dtype=np.float64)
        self.act_high = np.asarray(act_spec.get("high", [1.0] * self.act_dim), dtype=np.float64)
        self.act_scale = (
            np.asarray(act_spec["scale"], dtype=np.float64) if act_spec.get("scale") is not None else None
        )
        self.act_bias = (
            np.asarray(act_spec["bias"], dtype=np.float64) if act_spec.get("bias") is not None else None
        )
        self.frame_skip = int(effective_frame_skip)
        self.dt_base = float(dt_base)
        self.control_period_s = float(control_period_s)
        self.control_hz = round(1.0 / self.control_period_s, 2)
        self.channel_digest = _channel_mapping_digest(spec, self.frame_skip, self.control_period_s)
        self.hidden_act = str(rt.get("hidden_activation", "relu")).lower()
        raw_layer_acts = rt.get("layer_activations")
        if isinstance(raw_layer_acts, list) and len(raw_layer_acts) == max(0, len(layers) - 1):
            self.layer_acts = [str(a).lower() for a in raw_layer_acts]
        else:
            self.layer_acts = [self.hidden_act] * max(0, len(layers) - 1)

    def _apply_obs_norm(self, obs: np.ndarray) -> np.ndarray:
        if not self.obs_norm:
            return obs
        mean = np.asarray(self.obs_norm["mean"], dtype=np.float64)
        var = np.asarray(self.obs_norm["var"], dtype=np.float64)
        eps = float(self.obs_norm.get("eps", 1e-8))
        obs = (obs - mean) / np.sqrt(var + eps)
        if self.obs_norm.get("clip_obs") is not None:
            c = float(self.obs_norm["clip_obs"])
            obs = np.clip(obs, -c, c)
        return obs

    @staticmethod
    def _apply_channel_transform(val: np.ndarray, transform: str, clip: list[float] | None) -> np.ndarray:
        out = val
        if transform == "sin":
            out = np.sin(out)
        elif transform == "cos":
            out = np.cos(out)
        if clip is not None:
            out = np.clip(out, clip[0], clip[1])
        return out

    def extract_obs_arrays(self, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
        """Vectorized observation extraction on 1D `(nq,)` or 2D `(T, nq)` state trajectories."""
        q = np.asarray(qpos, dtype=np.float64)
        v = np.asarray(qvel, dtype=np.float64)
        if self.obs_kind == "channels" and self.resolved_channels is not None:
            is_1d = q.ndim == 1
            cols = []
            for ch in self.resolved_channels:
                src = ch["source"]
                if src == "qpos":
                    raw = q[ch["adr"]] if is_1d else q[:, ch["adr"]]
                elif src == "qvel":
                    raw = v[ch["adr"]] if is_1d else v[:, ch["adr"]]
                else:
                    raise PolicyAssetError(
                        f"Channel '{ch['label']}' (source={src!r}) requires full MuJoCo MjData extraction."
                    )
                cols.append(self._apply_channel_transform(raw, ch["transform"], ch["clip"]))
            obs = np.asarray(cols, dtype=np.float64) if is_1d else np.column_stack(cols)
            return self._apply_obs_norm(obs)

        if q.ndim == 1:
            qp = q[self.qpos_start:self.qpos_end]
            qv = v
            if self.qvel_clip is not None:
                qv = np.clip(qv, float(self.qvel_clip[0]), float(self.qvel_clip[1]))
            obs = np.concatenate([qp, qv])
        else:
            qp = q[:, self.qpos_start:self.qpos_end]
            qv = v
            if self.qvel_clip is not None:
                qv = np.clip(qv, float(self.qvel_clip[0]), float(self.qvel_clip[1]))
            obs = np.concatenate([qp, qv], axis=1)
        return self._apply_obs_norm(obs)

    @property
    def uses_derived_state(self) -> bool:
        """True when an input is a body position or sensor, which MuJoCo derives from the state."""
        return any(ch["source"] in ("body_xpos", "sensor") for ch in self.resolved_channels or [])

    def _current(self, m: mj.MjModel, d: mj.MjData) -> mj.MjData:
        """Return data whose body positions and sensors match the present state.

        mj_step leaves them one step old, and a fresh MjData has zeros. Every caller goes through
        here, so a live run, an audit and a reopened file see the same inputs. The work happens on
        a copy to leave the caller's warm start alone.
        """
        if self._scratch is None or self._scratch[0] is not m:
            self._scratch = (m, mj.MjData(m))
        now = self._scratch[1]
        mj.mj_copyData(now, m, d)
        if any(ch["source"] == "sensor" for ch in self.resolved_channels or []):
            mj.mj_forward(m, now)
        else:
            mj.mj_kinematics(m, now)
        return now

    def extract_obs(self, m: mj.MjModel, d: mj.MjData) -> np.ndarray:
        if self.obs_kind == "channels" and self.resolved_channels is not None:
            if self.uses_derived_state:
                d = self._current(m, d)
            vals = np.empty(self.obs_dim, dtype=np.float64)
            for i, ch in enumerate(self.resolved_channels):
                src = ch["source"]
                if src == "qpos":
                    raw = float(d.qpos[ch["adr"]])
                elif src == "qvel":
                    raw = float(d.qvel[ch["adr"]])
                elif src == "body_xpos":
                    raw = float(d.xpos[ch["body_id"], ch["axis"]])
                elif src == "sensor":
                    raw = float(d.sensordata[ch["adr"]])
                else:
                    raise PolicyAssetError(f"Unsupported channel source: {src!r}.")
                vals[i] = float(self._apply_channel_transform(np.asarray(raw, dtype=np.float64), ch["transform"], ch["clip"]))
            return self._apply_obs_norm(vals)
        return self.extract_obs_arrays(d.qpos, d.qvel)

    def extract_obs_trajectory(self, m: mj.MjModel, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
        """Extract `(T, obs_dim)` observations across a trajectory, deriving positions and sensors where needed."""
        if self.uses_derived_state:
            q = np.asarray(qpos, dtype=np.float64)
            v = np.asarray(qvel, dtype=np.float64)
            d = mj.MjData(m)
            out = np.empty((q.shape[0], self.obs_dim), dtype=np.float64)
            for t in range(q.shape[0]):
                d.qpos[:] = q[t]
                d.qvel[:] = v[t]
                out[t] = self.extract_obs(m, d)
            return out
        return self.extract_obs_arrays(qpos, qvel)

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        for idx, (wt, b) in enumerate(self.layers):
            x = x @ wt + b
            if idx < len(self.layers) - 1:
                x = _apply_activation(x, self.layer_acts[idx])
        if self.squash == "tanh":
            x = np.tanh(x)
        elif self.squash not in ("none", "linear", ""):
            raise PolicyAssetError(f"Unsupported action squash: {self.squash!r}.")
        if self.act_scale is not None:
            x = x * self.act_scale
        if self.act_bias is not None:
            x = x + self.act_bias
        return np.clip(x, self.act_low, self.act_high)

    def make_apply_fn(
        self,
        m: mj.MjModel,
        steps: int,
        *,
        phase_offset: int = 0,
        held_ctrl: np.ndarray | list[float] | None = None,
        timing_box: list[float] | None = None,
    ):
        """Return a deterministic per-tick MuJoCo control callback preserving decision phase & held control."""
        from time import perf_counter

        skip = self.frame_skip
        phase = int(phase_offset) % skip
        cached_u: np.ndarray | None = None
        if held_ctrl is not None:
            arr = np.asarray(held_ctrl, dtype=np.float64).reshape(-1)
            if arr.shape[0] != m.nu or not np.isfinite(arr).all():
                raise PolicyAssetError(f"Invalid held_ctrl length {arr.shape[0]} (expected {m.nu}).")
            cached_u = arr.copy()

        def _apply(d: mj.MjData, k: int) -> None:
            nonlocal cached_u
            if (phase + k) % skip == 0:
                if timing_box is not None:
                    t0 = perf_counter()
                    obs = self.extract_obs(m, d)
                    cached_u = self.act(obs)
                    timing_box[0] += (perf_counter() - t0) * 1000.0
                else:
                    obs = self.extract_obs(m, d)
                    cached_u = self.act(obs)
            elif cached_u is None:
                cached_u = np.asarray(d.ctrl, dtype=np.float64).copy()
            d.ctrl[:] = cached_u

        return _apply

    def describe(self, m: mj.MjModel, *, phase_offset: int = 0) -> dict[str, Any]:
        """Build full `controller_spec` metadata for counterfactual auditing and UI disclosure."""
        obs_used = []
        if self.resolved_channels is not None:
            q_indices = sorted({ch["adr"] for ch in self.resolved_channels if ch["source"] == "qpos"})
            for i, ch in enumerate(self.resolved_channels):
                obs_used.append(dict(
                    index=i,
                    label=ch["label"],
                    source=ch["source"],
                    joint_name=ch.get("joint") or ch.get("body") or ch.get("sensor") or ch["label"],
                    transform=ch["transform"],
                ))
        else:
            q_end = m.nq if self.qpos_end is None else self.qpos_end
            q_indices = list(range(self.qpos_start, q_end))
            for i, lbl in enumerate(self.obs_labels):
                obs_used.append(dict(index=i, label=lbl, joint_name=lbl.split(" ")[0]))
        act_units = []
        for i in range(m.nu):
            aname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}"
            gear = float(m.actuator_gear[i, 0]) if m.actuator_gear.shape[1] > 0 else 1.0
            unit = f"ctrl (gear={gear:g})" if abs(gear - 1.0) > 1e-9 else "ctrl"
            act_units.append(dict(
                actuator_index=i,
                name=aname,
                controlled_mode="learned",
                unit=unit,
                gear=gear,
                limited=bool(m.actuator_ctrllimited[i]),
                ctrlrange=m.actuator_ctrlrange[i].tolist() if m.actuator_ctrllimited[i] else None,
            ))
        return dict(
            mode="learned",
            reactive=True,
            policy_id=self.policy_id,
            policy_name=self.name,
            source_kind=self.source_kind,
            algorithm=self.spec.get("algorithm", "Frozen MLP"),
            architecture=self.spec.get("architecture", ""),
            source=self.spec.get("source") or {},
            weights_sha256=self.weights_sha256,
            channel_digest=self.channel_digest,
            frame_skip=self.frame_skip,
            phase_offset=int(phase_offset) % self.frame_skip,
            base_dt=self.dt_base,
            control_period_s=round(self.control_period_s, 6),
            control_hz=self.control_hz,
            observation_kind=self.obs_kind,
            observation_dim=self.obs_dim,
            qpos_indices=q_indices,
            observations_used=obs_used,
            action_units=act_units,
            runtime=dict(
                backend="numpy_mlp_float64",
                dtype="float64",
                deterministic=True,
                hidden_activation=self.hidden_act,
                layer_activations=self.layer_acts,
                action_squash=self.squash,
            ),
            summary=(
                f"{'External' if self.source_kind == 'external' else 'Frozen'} neural policy {self.name} "
                f"({self.spec.get('architecture', '')}) observing {self.obs_dim} state channels "
                f"every {self.frame_skip} ticks ({self.control_hz:g} Hz)."
            ),
        )


def _load_layers_from_npz_bytes(raw_bytes: bytes, spec: dict[str, Any], pid: str) -> list[tuple[np.ndarray, np.ndarray]]:
    try:
        bio = io.BytesIO(raw_bytes)
        with np.load(bio, allow_pickle=False) as data:
            layers: list[tuple[np.ndarray, np.ndarray]] = []
            idx = 0
            while f"w{idx}" in data and f"b{idx}" in data:
                w = np.asarray(data[f"w{idx}"], dtype=np.float64)
                b = np.asarray(data[f"b{idx}"], dtype=np.float64)
                if w.ndim != 2 or b.ndim != 1 or w.shape[0] != b.shape[0]:
                    raise PolicyAssetError(f"Malformed layer {idx} shapes in '{pid}' weights.")
                if not (np.isfinite(w).all() and np.isfinite(b).all()):
                    raise PolicyAssetError(f"Non-finite weights in layer {idx} of '{pid}'.")
                layers.append((w.T.copy(), b.copy()))
                idx += 1
    except PolicyAssetError:
        raise
    except Exception as exc:
        raise PolicyAssetError(f"Could not read .npz weights for '{pid}': {exc}") from exc

    if not layers:
        raise PolicyAssetError(f"No valid linear layers (w0/b0, …) found in '{pid}' weights.")
    exp_in = int(spec["observation"]["dim"])
    exp_out = int(spec["action"]["dim"])
    if layers[0][0].shape[0] != exp_in:
        raise PolicyAssetError(
            f"First-layer input width ({layers[0][0].shape[0]}) does not match observation dimension ({exp_in})."
        )
    for li in range(len(layers) - 1):
        out_w = layers[li][1].shape[0]
        next_in = layers[li + 1][0].shape[0]
        if out_w != next_in:
            raise PolicyAssetError(
                f"Layer {li} output width ({out_w}) does not match layer {li + 1} input width ({next_in})."
            )
    if layers[-1][1].shape[0] != exp_out:
        raise PolicyAssetError(
            f"Final-layer output width ({layers[-1][1].shape[0]}) does not match action dimension ({exp_out})."
        )
    return layers


def validate_and_load_external_policy(
    payload: dict[str, Any],
    m: mj.MjModel,
    *,
    substeps: int = 1,
    register: bool = True,
) -> tuple[FrozenMLPPolicy, dict[str, Any]]:
    """Verify SHA-256, model channel contract, clock, and layer shapes for an external policy upload."""
    spec, b64 = parse_external_policy_payload(payload)
    asset = _external_policy_asset(spec, b64)
    pol = _build_policy(asset["spec"], base64.b64decode(b64), m, substeps=substeps, source_kind="external")
    # Store it only now, so a refused file cannot disturb a policy that is already loaded.
    if register:
        _EXTERNAL_POLICY_STORE[(asset["policy_id"], asset["weights_sha256"], asset["spec_sha256"])] = asset
    return pol, asset


def _build_policy(
    spec: dict[str, Any],
    raw_bytes: bytes,
    m: mj.MjModel,
    *,
    substeps: int = 1,
    recipe_frame_skip: int | None = None,
    source_kind: str = "bundled",
) -> FrozenMLPPolicy:
    pid = str(spec.get("policy_id", ""))
    ok_compat, compat_err = is_policy_compatible(m, spec, substeps=substeps, recipe_frame_skip=recipe_frame_skip)
    if not ok_compat:
        raise PolicyAssetError(compat_err or f"Policy '{pid}' is incompatible with this MuJoCo model.")
    eff_skip, dt_base, ctrl_period = resolve_effective_frame_skip(
        m, spec, recipe_frame_skip=recipe_frame_skip, substeps=substeps)
    layers = _load_layers_from_npz_bytes(raw_bytes, spec, pid)
    obs_spec = spec["observation"]
    resolved_ch = _resolve_obs_channels(m, obs_spec) if obs_spec.get("kind") == "channels" else None
    return FrozenMLPPolicy(
        spec, layers, _sha256_bytes(raw_bytes),
        effective_frame_skip=eff_skip,
        dt_base=dt_base,
        control_period_s=ctrl_period,
        resolved_channels=resolved_ch,
        source_kind=source_kind,
    )


def find_external_asset(
    recipe: dict[str, Any],
    m: mj.MjModel,
    external_policies: dict[str, dict[str, Any]] | None = None,
    *,
    substeps: int = 1,
) -> dict[str, Any] | None:
    """Find the external policy file that `recipe` names.

    A recorded recipe carries the digest of the whole file, and older recordings the channel digest.
    A recipe without either means the file loaded last in this session.
    """
    pid = str(recipe.get("policy_id", "")).strip()
    sha = str(recipe.get("weights_sha256") or "").strip()
    spec_sha, digest = recipe.get("spec_sha256"), recipe.get("channel_digest")
    current = (external_policies or {}).get(pid)
    if current is not None and not (spec_sha or digest):
        return current
    pool = ([current] if current is not None else []) + [
        a for (p, w, _), a in reversed(_EXTERNAL_POLICY_STORE.items()) if p == pid and sha in ("", w)]

    def same(a: dict[str, Any]) -> bool:
        if sha and a["weights_sha256"] != sha:
            return False
        if spec_sha:
            return a["spec_sha256"] == spec_sha
        if not digest:
            return True
        try:
            skip, _, period = resolve_effective_frame_skip(m, a["spec"], substeps=substeps)
        except PolicyAssetError:
            return False
        return _channel_mapping_digest(a["spec"], skip, period) == digest

    found = {a["spec_sha256"] + a["weights_sha256"]: a for a in pool if same(a)}
    if found and (digest or spec_sha or len(found) == 1):
        return next(iter(found.values()))
    if pool and recipe.get("source_kind") != "bundled":
        if sha and all(a["weights_sha256"] != sha for a in pool):
            raise PolicyAssetError(
                f"Saved policy SHA-256 ({sha[:12]}…) does not match loaded '{pid}' weights ({pool[0]['weights_sha256'][:12]}…).")
        raise PolicyAssetError(
            f"This run used another version of policy '{pid}': the inputs, outputs or activations in the loaded file differ. "
            "Load the policy file that was used for the run.")
    return None


def load_frozen_policy(
    recipe: dict[str, Any],
    m: mj.MjModel,
    *,
    substeps: int = 1,
    external_policies: dict[str, dict[str, Any]] | None = None,
) -> FrozenMLPPolicy:
    """Resolve, authenticate by SHA-256, validate contract & clock, and load a bundled or external MLP policy."""
    if not isinstance(recipe, dict) or recipe.get("mode") != "learned":
        raise PolicyAssetError("Expected recipe with mode='learned'.")
    pid = str(recipe.get("policy_id", "")).strip()
    if not pid:
        raise PolicyAssetError("Missing policy_id in learned controller recipe.")
    req_sha = str(recipe.get("weights_sha256", "")).strip()

    ext_asset = find_external_asset(recipe, m, external_policies, substeps=substeps)
    if ext_asset is not None:
        spec = ext_asset["spec"]
        try:
            raw_bytes = base64.b64decode(ext_asset["weights_npz_b64"], validate=True)
        except Exception as exc:
            raise PolicyAssetError(f"Corrupted external weights for '{pid}': {exc}") from exc
        actual_sha = _sha256_bytes(raw_bytes)
        source_kind = "external"
    else:
        registry = discover_bundled_policies()
        if pid not in registry:
            raise PolicyAssetError(f"Frozen policy asset '{pid}' is not installed or unavailable locally.")
        folder, spec = registry[pid]
        wpath = folder / str(spec.get("weights_file", ""))
        if not wpath.exists():
            raise PolicyAssetError(f"Frozen policy weights file missing: {wpath.name}.")
        raw_bytes = wpath.read_bytes()
        actual_sha = _sha256_bytes(raw_bytes)
        source_kind = "bundled"

    spec_sha = str(spec.get("weights_sha256", "")).strip()
    if spec_sha and actual_sha != spec_sha:
        raise PolicyAssetError(
            f"Frozen policy weights SHA-256 mismatch for '{pid}': expected {spec_sha[:12]}…, got {actual_sha[:12]}…."
        )
    if req_sha and actual_sha != req_sha:
        raise PolicyAssetError(
            f"Saved policy SHA-256 ({req_sha[:12]}…) does not match loaded '{pid}' weights ({actual_sha[:12]}…)."
        )

    rec_skip = int(recipe["frame_skip"]) if recipe.get("frame_skip") is not None else None
    pol = _build_policy(spec, raw_bytes, m, substeps=substeps, recipe_frame_skip=rec_skip, source_kind=source_kind)
    digest = recipe.get("channel_digest")
    if digest and digest != pol.channel_digest:
        raise PolicyAssetError(
            f"This run used another version of policy '{pid}': its inputs, outputs or activations differ from the installed one.")
    return pol


def canonicalize_learned_recipe(
    recipe: dict[str, Any],
    m: mj.MjModel,
    *,
    substeps: int = 1,
    external_policies: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], FrozenMLPPolicy]:
    """Return canonical learned recipe with explicit defaults, channel mapping digest, and phase state."""
    pol = load_frozen_policy(recipe, m, substeps=substeps, external_policies=external_policies)
    phase = int(recipe.get("phase_offset", 0)) % pol.frame_skip
    held = recipe.get("held_ctrl")
    if phase == 0:
        held_out = None
    elif held is not None:
        held_out = [float(v) for v in np.asarray(held, dtype=np.float64).reshape(-1).tolist()]
    else:
        held_out = None
    canon = dict(
        mode="learned",
        policy_id=pol.policy_id,
        weights_sha256=pol.weights_sha256,
        source_kind=pol.source_kind,
        frame_skip=pol.frame_skip,
        control_period_s=round(pol.control_period_s, 6),
        phase_offset=phase,
        held_ctrl=held_out,
        channel_digest=pol.channel_digest,
        runtime=dict(
            backend="numpy_mlp_float64",
            dtype="float64",
            deterministic=True,
            hidden_activation=pol.hidden_act,
            layer_activations=pol.layer_acts,
            action_squash=pol.squash,
        ),
    )
    if pol.source_kind == "external":
        canon["spec_sha256"] = _spec_sha256(pol.spec)
    if pol.uses_derived_state:
        # Runs saved without this line fed the policy positions from one step earlier.
        canon["derived_inputs"] = "current_state"
    return canon, pol
