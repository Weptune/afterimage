"""Frozen deterministic learned-policy adapter for native MuJoCo rollouts and counterfactual audits.

Design principles:
  - Strictly isolated from optional ML runtimes (PyTorch/ONNX): executes extracted deterministic
    MLP policies in pure NumPy `float64` (exact upcast of frozen float32 weights) so normal replay
    and learned-policy rollouts work deterministically with zero extra runtime dependencies.
  - Strictly validates SHA-256 weight integrity, ordered joint/DOF names, joint types & axes,
    observation slices, driven actuator joints & control ranges, and exact base control period
    (`control_period_s`, distinguishing base `dt` from internal solver `substeps`).
  - Preserves decision phase (`phase_offset`) and held control (`held_ctrl`) across continuations,
    unaligned branch cuts, grace windows, save/reopen, and physics substeps.
"""
from __future__ import annotations

import hashlib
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


class PolicyAssetError(ValueError):
    """Raised when a frozen policy artifact is missing, corrupted, or incompatible with the model."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _model_obs_dim(m: mj.MjModel, obs_spec: dict[str, Any]) -> int:
    kind = obs_spec.get("kind", "qpos_qvel")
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
    """Strictly validate ordered joints, types, axes, obs slices, driven actuators, ctrl ranges, and clock."""
    obs_spec = spec.get("observation") or {}
    act_spec = spec.get("action") or {}
    contract = spec.get("model_contract") or {}

    try:
        resolve_effective_frame_skip(m, spec, recipe_frame_skip=recipe_frame_skip, substeps=substeps)
    except PolicyAssetError as exc:
        return False, str(exc)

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

    # Ordered joint / DOF contract validation (prevents silent observation channel swaps!)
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


def list_available_policies(m: mj.MjModel) -> list[dict[str, Any]]:
    """Return UI-friendly metadata for all bundled frozen policies compatible with `m`."""
    out = []
    for pid, (folder, spec) in discover_bundled_policies().items():
        ok, _ = is_policy_compatible(m, spec)
        if not ok:
            continue
        wpath = folder / str(spec.get("weights_file", ""))
        if not wpath.exists():
            continue
        eff_skip, dt_base, ctrl_period = resolve_effective_frame_skip(m, spec)
        actual_hz = round(1.0 / ctrl_period, 2)
        out.append(dict(
            policy_id=pid,
            name=spec.get("name", pid),
            algorithm=spec.get("algorithm", "Frozen MLP"),
            architecture=spec.get("architecture", ""),
            weights_sha256=spec.get("weights_sha256"),
            source=spec.get("source") or {},
            obs_dim=int(spec["observation"]["dim"]),
            act_dim=int(spec["action"]["dim"]),
            frame_skip=eff_skip,
            base_dt=dt_base,
            control_period_s=round(ctrl_period, 6),
            control_hz=actual_hz,
            channel_digest=_channel_mapping_digest(spec, eff_skip, ctrl_period),
            runtime=spec.get("runtime") or {},
        ))
    return out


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
    ) -> None:
        self.spec = spec
        self.policy_id = str(spec["policy_id"])
        self.name = str(spec.get("name", self.policy_id))
        self.weights_sha256 = weights_sha256
        self.layers = layers  # [(W_T_f64, b_f64), ...]
        obs_spec = spec["observation"]
        act_spec = spec["action"]
        rt = spec.get("runtime") or {}
        self.qpos_start = int(obs_spec.get("qpos_start", 0))
        self.qpos_end = None if obs_spec.get("qpos_end") is None else int(obs_spec["qpos_end"])
        self.qvel_clip = obs_spec.get("qvel_clip")
        self.obs_norm = obs_spec.get("normalization")
        self.obs_dim = int(obs_spec["dim"])
        self.obs_labels = list(obs_spec.get("labels") or [f"obs_{i}" for i in range(self.obs_dim)])
        self.act_dim = int(act_spec["dim"])
        self.squash = str(act_spec.get("squash", "tanh"))
        self.act_low = np.asarray(act_spec.get("low", [-1.0] * self.act_dim), dtype=np.float64)
        self.act_high = np.asarray(act_spec.get("high", [1.0] * self.act_dim), dtype=np.float64)
        self.frame_skip = int(effective_frame_skip)
        self.dt_base = float(dt_base)
        self.control_period_s = float(control_period_s)
        self.control_hz = round(1.0 / self.control_period_s, 2)
        self.channel_digest = _channel_mapping_digest(spec, self.frame_skip, self.control_period_s)
        self.hidden_act = str(rt.get("hidden_activation", "relu")).lower()

    def extract_obs_arrays(self, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
        """Vectorized observation extraction on 1D `(nq,)` or 2D `(T, nq)` state trajectories."""
        q = np.asarray(qpos, dtype=np.float64)
        v = np.asarray(qvel, dtype=np.float64)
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
        if self.obs_norm:
            mean = np.asarray(self.obs_norm["mean"], dtype=np.float64)
            var = np.asarray(self.obs_norm["var"], dtype=np.float64)
            eps = float(self.obs_norm.get("eps", 1e-8))
            obs = (obs - mean) / np.sqrt(var + eps)
            if self.obs_norm.get("clip_obs") is not None:
                c = float(self.obs_norm["clip_obs"])
                obs = np.clip(obs, -c, c)
        return obs

    def extract_obs(self, m: mj.MjModel, d: mj.MjData) -> np.ndarray:
        return self.extract_obs_arrays(d.qpos, d.qvel)

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        for idx, (wt, b) in enumerate(self.layers):
            x = x @ wt + b
            if idx < len(self.layers) - 1:
                if self.hidden_act == "relu":
                    x = np.maximum(0.0, x)
                elif self.hidden_act == "tanh":
                    x = np.tanh(x)
                else:
                    raise PolicyAssetError(f"Unsupported hidden activation: {self.hidden_act!r}.")
        if self.squash == "tanh":
            x = np.tanh(x)
        elif self.squash not in ("none", "linear", ""):
            raise PolicyAssetError(f"Unsupported action squash: {self.squash!r}.")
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
        """Return a deterministic per-tick MuJoCo control callback preserving decision phase & held control.

        When `phase_offset % frame_skip != 0` (e.g., resuming at tick 102 with frame_skip 5 -> phase 2),
        holds `held_ctrl` for ticks until `(phase_offset + k) % frame_skip == 0` instead of resetting
        the decision clock.
        """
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
            observation_dim=self.obs_dim,
            qpos_indices=q_indices,
            observations_used=obs_used,
            action_units=act_units,
            runtime=dict(
                backend="numpy_mlp_float64",
                dtype="float64",
                deterministic=True,
                hidden_activation=self.hidden_act,
                action_squash=self.squash,
            ),
            summary=(
                f"Frozen neural policy {self.name} ({self.spec.get('architecture', '')}) "
                f"observing {self.obs_dim} state channels every {self.frame_skip} ticks ({self.control_hz:g} Hz)."
            ),
        )


def load_frozen_policy(recipe: dict[str, Any], m: mj.MjModel, *, substeps: int = 1) -> FrozenMLPPolicy:
    """Resolve, authenticate by SHA-256, validate contract & clock, and load a frozen MLP policy."""
    if not isinstance(recipe, dict) or recipe.get("mode") != "learned":
        raise PolicyAssetError("Expected recipe with mode='learned'.")
    pid = str(recipe.get("policy_id", "")).strip()
    if not pid:
        raise PolicyAssetError("Missing policy_id in learned controller recipe.")

    registry = discover_bundled_policies()
    if pid not in registry:
        raise PolicyAssetError(f"Frozen policy asset '{pid}' is not installed or unavailable locally.")
    folder, spec = registry[pid]

    wpath = folder / str(spec.get("weights_file", ""))
    if not wpath.exists():
        raise PolicyAssetError(f"Frozen policy weights file missing: {wpath.name}.")

    actual_sha = _sha256_file(wpath)
    spec_sha = str(spec.get("weights_sha256", "")).strip()
    if spec_sha and actual_sha != spec_sha:
        raise PolicyAssetError(
            f"Frozen policy weights SHA-256 mismatch for '{pid}': expected {spec_sha[:12]}…, got {actual_sha[:12]}…."
        )
    req_sha = str(recipe.get("weights_sha256", "")).strip()
    if req_sha and actual_sha != req_sha:
        raise PolicyAssetError(
            f"Saved policy SHA-256 ({req_sha[:12]}…) does not match installed '{pid}' weights ({actual_sha[:12]}…)."
        )

    rec_skip = int(recipe["frame_skip"]) if recipe.get("frame_skip") is not None else None
    ok_compat, compat_err = is_policy_compatible(m, spec, substeps=substeps, recipe_frame_skip=rec_skip)
    if not ok_compat:
        raise PolicyAssetError(compat_err or f"Policy '{pid}' is incompatible with this MuJoCo model.")

    eff_skip, dt_base, ctrl_period = resolve_effective_frame_skip(m, spec, recipe_frame_skip=rec_skip, substeps=substeps)

    with np.load(wpath) as data:
        layers: list[tuple[np.ndarray, np.ndarray]] = []
        idx = 0
        while f"w{idx}" in data and f"b{idx}" in data:
            w = np.asarray(data[f"w{idx}"], dtype=np.float64)
            b = np.asarray(data[f"b{idx}"], dtype=np.float64)
            if w.ndim != 2 or b.ndim != 1 or w.shape[0] != b.shape[0]:
                raise PolicyAssetError(f"Malformed layer {idx} shapes in '{pid}' weights.")
            layers.append((w.T.copy(), b.copy()))
            idx += 1
        if not layers:
            raise PolicyAssetError(f"No valid linear layers found in '{pid}' weights.")
        if layers[0][0].shape[0] != int(spec["observation"]["dim"]):
            raise PolicyAssetError("First-layer input width does not match observation dimension.")
        if layers[-1][1].shape[0] != int(spec["action"]["dim"]):
            raise PolicyAssetError("Final-layer output width does not match action dimension.")

    return FrozenMLPPolicy(
        spec, layers, actual_sha,
        effective_frame_skip=eff_skip,
        dt_base=dt_base,
        control_period_s=ctrl_period,
    )


def canonicalize_learned_recipe(
    recipe: dict[str, Any],
    m: mj.MjModel,
    *,
    substeps: int = 1,
) -> tuple[dict[str, Any], FrozenMLPPolicy]:
    """Return canonical learned recipe with explicit defaults, channel mapping digest, and phase state."""
    pol = load_frozen_policy(recipe, m, substeps=substeps)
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
            action_squash=pol.squash,
        ),
    )
    return canon, pol
