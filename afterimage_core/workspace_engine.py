"""Unified Interactive Rigid-Body Workspace Engine (.aiworld v2 + Frozen v6 dense_small).

Hardened per outputs/workspace-review/NEXT_FOR_NEON.md:
  1. Trustworthy native verification:
     - Workspace-specific native contact adapter attributing collisions by stable entity_id
       (independent of user display labels and duplicate names), distinguishing obstacle,
       permitted rebound_wall (explicit wall_policy), hazard, and floor.
     - Actual native Rapier collision events always outrank approximate sampled clearance.
     - Separate native simulation support gate vs. neural support gate: blocks verification
       claims when native Rapier cannot simulate a declared feature (e.g., 18-deg slope),
       while preserving valid native verification when only ML abstains.
     - Strict canonical bound command verification (exact 1e-9 match), execution-mode-bound
       verification receipts, strict finite strictly-increasing observation clock validation
       with time-aligned resampling for uneven inputs, and reference-anomaly persistence
       with explicit carryover protection.
  2. Instant objective changes & minimal verification work:
     - Bounded, session-isolated LRU cache keyed separately by physics-without-goal,
       observation nominal replay, backend revision, and bound forecast digest.
     - Pure goal move: 0 simulator calls, 0 neural forward passes.
     - Warm verification: executes only the 2 independent 120/240 Hz Rapier checks.
     - Safe automatic rebuild on cold start with exact cold/warm parity.
  3. Honest diagnostics:
     - Explicitly separates active inference evidence (up to 4 latest observations) from
       stored visualization pins (physical_memory).
     - Labels observation fit honestly as an in-sample diagnostic only (never claims to
       certify untried actions or detect OOD mechanisms).
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

import numpy as np

from track_b_v4.model_v4 import HORIZON, extract_candidate_tokens, resample_path
from track_b_v5.fast_tabletop import apply_tabletop_spatial_correction_v5_fast
from track_b_v5.model_v5 import apply_revision_and_eval_v5, extract_history_tokens_v5
from track_b_v6.models_v6 import CrossedRevisionModelV6

from .world_state import (
    BranchRecord,
    EntityState,
    EpistemicValue,
    InterventionSpec,
    ObservationRecord,
    PhysicalMemoryEntry,
    WorldRepresentation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_V6_CHECKPOINT = REPO_ROOT / "artifacts" / "revision" / "dense_small_seed137.pt"
WORKSPACE_RAPIER_WORKER = Path(__file__).resolve().parent / "workspace_rapier_worker.mjs"

SUPPORTED_ACTOR_KINDS = ("Box", "Cylinder", "Ball")
SUPPORTED_BACKENDS = ("nominal", "analytical", "neural_v6")
SUPPORTED_WALL_POLICIES = ("allow_wall_rebound", "forbid_walls")
DEFAULT_WALL_POLICY = "allow_wall_rebound"
SUPPORTED_GOAL_PREDICATES = ("center_near", "center_inside_box", "footprint_inside_box", "contain_in_vessel")
DEFAULT_GOAL_PREDICATE = "center_near"
PARTIAL_CLIP_MIN_COVERAGE = 0.85
ENTITY_TOKEN_PREFIX = "__ent__"


def _sanitize_content_sha256(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip().lower()
    if len(s) == 64 and all(c in "0123456789abcdef" for c in s):
        return s
    return None


def _get_evidence_recording_digests(world: WorldRepresentation) -> list[str]:
    prop = world.global_properties.get("evidence_recording_digests")
    raw = prop.value if (prop is not None and isinstance(prop.value, list)) else []
    out: list[str] = []
    for item in raw:
        s = _sanitize_content_sha256(item)
        if s and s not in out:
            out.append(s)
    return out


def _canon_hash(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _num(x: Any, lo: float = -1e4, hi: float = 1e4, name: str = "number") -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
        raise ValueError(f"Expected finite {name}")
    v = float(x)
    if not (lo <= v <= hi):
        raise ValueError(f"Expected {name} in [{lo}, {hi}], got {v}")
    return v


def _vec(v: Any, n: int, lo: float = -1e4, hi: float = 1e4, name: str = "vector") -> list[float]:
    if not isinstance(v, list) or len(v) != n:
        raise ValueError(f"Expected {name} of length {n}")
    return [_num(t, lo, hi, f"{name}[{i}]") for i, t in enumerate(v)]


def _to_float_tree(obj: Any) -> Any:
    """Normalize JS-parsed integer JSON numbers (1, 0) back to float (1.0, 0.0) for revision parity."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return float(obj)
    if isinstance(obj, list):
        return [_to_float_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_float_tree(v) for k, v in obj.items()}
    return obj


# ---------------------------------------------------------------------------
# Pluggable Backend Protocols (ready for Milestone 3 memory & Milestone 4 CUDA)
# ---------------------------------------------------------------------------

class FutureRolloutBackend(Protocol):
    backend_name: str

    def simulate_batch(
        self,
        rapier_world: dict[str, Any],
        actions: list[list[float]],
        *,
        rate_hz: int = 120,
    ) -> tuple[list[dict[str, Any]], float]: ...


class RevisionBackend(Protocol):
    backend_id: str

    def revise_pool(
        self,
        world: WorldRepresentation,
        rapier_world: dict[str, Any],
        actions: list[list[float]],
        nominal_rows: list[dict[str, Any]],
        obs_dicts: list[dict[str, Any]],
        obs_nominal_rows: list[dict[str, Any]],
        *,
        wall_policy: str = DEFAULT_WALL_POLICY,
    ) -> dict[str, Any]: ...


class WorkspaceRapierBridge:
    """Persistent client for afterimage_core/workspace_rapier_worker.mjs (leaves track_b worker untouched)."""

    def __init__(self, worker_path: Path = WORKSPACE_RAPIER_WORKER) -> None:
        self._proc = subprocess.Popen(
            ["node", str(worker_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._seq = 0
        resp = self._rpc({"op": "ping"})
        if not resp.get("ok"):
            raise RuntimeError(f"Workspace Rapier worker failed to start: {resp}")

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._seq += 1
        payload["id"] = self._seq
        assert self._proc.stdin and self._proc.stdout
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Workspace Rapier worker terminated unexpectedly: {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"Workspace Rapier worker error: {resp.get('error')}")
        return resp

    def simulate_batch(
        self,
        world: dict[str, Any],
        actions: list[list[float]],
        *,
        rate_hz: int = 120,
        seconds: float | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        opts: dict[str, Any] = {"rate_hz": int(rate_hz)}
        if seconds is not None:
            opts["seconds"] = float(seconds)
        resp = self._rpc({"op": "batch", "world": world, "actions": actions, "opts": opts})
        return resp["results"], float(resp.get("elapsed_ms", 0.0))

    def simulate_one(
        self,
        world: dict[str, Any],
        action: list[float],
        *,
        rate_hz: int = 120,
        seconds: float | None = None,
    ) -> dict[str, Any]:
        rows, _ = self.simulate_batch(world, [action], rate_hz=rate_hz, seconds=seconds)
        return rows[0]

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2)
        for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass


class RapierRolloutBackend:
    """Authoritative native Rapier 3D tabletop rollout backend (dedicated workspace worker)."""

    backend_name = "rapier_3d_workspace_native"

    def __init__(self, bridge: Any | None = None) -> None:
        self._bridge = bridge

    def _ensure_bridge(self) -> Any:
        if self._bridge is None:
            self._bridge = WorkspaceRapierBridge()
        return self._bridge

    def simulate_batch(
        self,
        rapier_world: dict[str, Any],
        actions: list[list[float]],
        *,
        rate_hz: int = 120,
    ) -> tuple[list[dict[str, Any]], float]:
        return self._ensure_bridge().simulate_batch(rapier_world, actions, rate_hz=rate_hz)

    def simulate_one(
        self,
        rapier_world: dict[str, Any],
        action: list[float],
        *,
        rate_hz: int = 120,
    ) -> dict[str, Any]:
        rows, _ = self.simulate_batch(rapier_world, [action], rate_hz=rate_hz)
        return rows[0]

    def close(self) -> None:
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None


# ---------------------------------------------------------------------------
# Observation Clock Validation & Time-Aligned Resampling
# ---------------------------------------------------------------------------

def validate_observation_clock(
    actor_path: list[list[float]],
    timestamps: Any,
    *,
    horizon_seconds: float,
) -> tuple[list[list[float]], list[float]]:
    """Strictly require matched, finite, strictly-increasing timestamps for recorded tracks."""
    if not isinstance(actor_path, list) or not (5 <= len(actor_path) <= 601):
        raise ValueError("Observation actor_path must contain 5..601 3D points.")
    clean_path = [_vec(p, 3, -100.0, 100.0, f"actor_path[{i}]") for i, p in enumerate(actor_path)]

    if not isinstance(timestamps, list) or len(timestamps) != len(clean_path):
        raise ValueError(
            f"Observation timestamps must be a list matching actor_path length ({len(clean_path)})."
        )
    clean_ts: list[float] = []
    for i, t in enumerate(timestamps):
        tv = _num(t, 0.0, horizon_seconds + 1.0, f"timestamps[{i}]")
        if i > 0 and tv <= clean_ts[-1]:
            raise ValueError(
                f"Observation timestamps must be strictly increasing (t[{i - 1}]={clean_ts[-1]} >= t[{i}]={tv})."
            )
        clean_ts.append(tv)
    if clean_ts[0] > 0.15:
        raise ValueError(f"Observation must start near t=0 s (got t[0]={clean_ts[0]} s).")
    if clean_ts[-1] - clean_ts[0] < 0.25:
        raise ValueError(f"Observation duration {clean_ts[-1] - clean_ts[0]:.3f} s is too short (minimum 0.25 s).")
    return clean_path, clean_ts


def resample_path_time_aligned(
    path: list[list[float]],
    timestamps: list[float] | None,
    *,
    horizon: int = HORIZON,
    duration_s: float | None = None,
) -> np.ndarray:
    """Resample a [L, 3] path onto a uniform time grid over its actual span (never extrapolates past ts[-1])."""
    arr = np.asarray(path, dtype=np.float32)
    if len(arr) == 0:
        return np.zeros((horizon, 3), dtype=np.float32)
    if len(arr) == 1:
        return np.repeat(arr, horizon, axis=0)
    if timestamps is None or len(timestamps) != len(arr):
        return resample_path(path, horizon)
    ts = np.asarray(timestamps, dtype=np.float64)
    if len(ts) < 2 or not np.all(np.isfinite(ts)) or np.any(np.diff(ts) <= 0.0):
        return resample_path(path, horizon)
    t_end = min(float(ts[-1]), float(duration_s)) if (duration_s is not None and duration_s > ts[0]) else float(ts[-1])
    dst_t = np.linspace(float(ts[0]), t_end, horizon, dtype=np.float64)
    out = np.empty((horizon, 3), dtype=np.float32)
    for j in range(3):
        out[:, j] = np.interp(dst_t, ts, arr[:, j]).astype(np.float32)
    return out


def _apply_analytical_spatial_valid_interval(
    nominal_world: dict[str, Any],
    base_rows: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    obs_base_rows: list[dict[str, Any]],
    *,
    horizon_seconds: float,
) -> dict[str, Any]:
    """Valid-interval tabletop spatial correction: NEVER pads missing tails with zero-residual nominal!

    Computes observation residuals and the activation gate strictly over the valid observed overlap
    [t_start, t_end] of each observation, then applies the same spatial kernel to all candidate
    trajectories across the full requested forecast horizon.
    """
    if "hidden_mechanism" in nominal_world:
        raise ValueError("Planner predictor MUST NOT receive hidden_mechanism!")
    t0 = time.perf_counter()
    if not base_rows:
        return {"rows": [], "uncertainties": [], "effect_detected": False, "max_obs_err_m": 0.0, "update_ms": 0.0}

    p = np.asarray([r["actor_path"] for r in base_rows], dtype=np.float64)
    x = p[:, :, [0, 2]]
    vel = np.diff(x, axis=1, prepend=x[:, :1])
    speed = np.linalg.norm(vel, axis=-1)
    unit = vel / np.maximum(speed, 1e-12)[..., None]

    s = np.zeros_like(vel)
    denom = np.full(speed.shape, 0.18, dtype=np.float64)
    over = np.zeros(len(base_rows), dtype=np.float64)
    max_valid_err = 0.0

    for obs, br in zip(observations, obs_base_rows):
        p_obs = np.asarray(obs.get("actor_path", []), dtype=np.float64)
        p_nom = np.asarray(br.get("actor_path", []), dtype=np.float64)
        if len(p_obs) < 3 or len(p_nom) < 3:
            continue
        obs_ts = obs.get("timestamps")
        nom_ts = br.get("timestamps")
        t_o = np.asarray(obs_ts, dtype=np.float64) if (obs_ts and len(obs_ts) == len(p_obs)) else np.linspace(0.0, horizon_seconds, len(p_obs))
        t_n = np.asarray(nom_ts, dtype=np.float64) if (nom_ts and len(nom_ts) == len(p_nom)) else np.linspace(0.0, horizon_seconds, len(p_nom))
        t_start = max(float(t_o[0]), float(t_n[0]))
        t_end = min(float(t_o[-1]), float(t_n[-1]))
        if t_end <= t_start + 1e-4:
            continue
        # Match step density of base_rows (dt_obs == dt_base) strictly inside [t_start, t_end]
        # so cumsum(d) integrates at the exact same timestep without 2.4x step-count overshoot!
        span_ratio = max(0.0, min(1.0, (t_end - t_start) / max(1e-6, float(horizon_seconds))))
        n_valid = max(3, int(round(p.shape[1] * span_ratio)))
        grid_t = np.linspace(t_start, t_end, n_valid, dtype=np.float64)
        op_v = np.empty((n_valid, 3), dtype=np.float64)
        bn_v = np.empty((n_valid, 3), dtype=np.float64)
        for j in range(3):
            op_v[:, j] = np.interp(grid_t, t_o, p_obs[:, j])
            bn_v[:, j] = np.interp(grid_t, t_n, p_nom[:, j])

        res = op_v - bn_v
        e_valid_end = float(np.linalg.norm(res[-1]))
        e_valid_max = float(np.max(np.linalg.norm(res, axis=1)))
        e = max(e_valid_end, e_valid_max)
        if e > max_valid_err:
            max_valid_err = e

        bxz = bn_v[:, [0, 2]]
        bv = np.diff(bxz, axis=0, prepend=bxz[:1])
        move = np.linalg.norm(bv, axis=1) > 0.01
        if not np.any(move):
            continue
        d = np.diff(res[:, [0, 2]], axis=0, prepend=res[:1, [0, 2]])[move]
        bu = bv[move] / np.linalg.norm(bv[move], axis=1, keepdims=True)
        along = (bu * d).sum(axis=1)
        perp = d - along[:, None] * bu
        xy = bxz[move]

        sq = (x[:, :, 0, None] - xy[:, 0]) ** 2 + (x[:, :, 1, None] - xy[:, 1]) ** 2
        j_idx = sq.argmin(axis=-1)
        w = np.exp(-0.5 * np.take_along_axis(sq, j_idx[..., None], axis=-1)[..., 0] / (0.55 ** 2))
        w[(w < 0.02) | (speed < 1e-4)] = 0.0
        denom += w
        s += w[..., None] * (along[j_idx][..., None] * unit + perp[j_idx])
        if e > 0.045:
            over = np.maximum(over, w.max(axis=1))

    if max_valid_err <= 0.045:
        return {
            "rows": copy.deepcopy(base_rows),
            "uncertainties": [0.06] * len(base_rows),
            "effect_detected": False,
            "max_obs_err_m": round(max_valid_err, 4),
            "update_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    p[:, :, [0, 2]] += np.cumsum(s / denom[..., None], axis=1)
    uncs = [round(float(0.07 + max_valid_err * (0.25 + 0.55 * (1.0 - w)) if w > 0.15 else 0.08), 4) for w in over]
    out_rows = []
    for src, pts in zip(base_rows, np.round(p, 4).tolist()):
        r = copy.deepcopy(src)
        r["actor_path"] = pts
        r["end_pos"] = pts[-1]
        out_rows.append(r)
    return {
        "rows": out_rows,
        "uncertainties": uncs,
        "effect_detected": True,
        "max_obs_err_m": round(max_valid_err, 4),
        "update_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _source_scene_digest(world: WorldRepresentation) -> str:
    """Canonical digest of scene geometry & physical parameters, excluding execution launch start pose & goal."""
    lay = _to_float_tree(world_to_portable_scene(world, lossless=True))
    lay.pop("goal", None)
    lay.pop("reference_anomaly", None)
    lay.pop("simplifications", None)
    lay.pop("source_provenance", None)
    if isinstance(lay.get("actor"), dict):
        lay["actor"] = {k: v for k, v in lay["actor"].items() if k != "pos"}
    return _canon_hash(lay)


def _is_synthetic_kind(kind: str | None) -> bool:
    sk = (kind or "").lower()
    return ("synthetic" in sk) or ("simulator" in sk)


def _is_real_video_kind(kind: str | None) -> bool:
    sk = (kind or "").lower()
    return ("recorded_video" in sk) or ("real_video" in sk)


def _resolve_conservative_source_kind(world: WorldRepresentation, req_source_kind: Any) -> str:
    """Enforce conservative provenance: synthetic observations/scenes can NEVER be labelled real video!"""
    obs_kinds = [str(o.source_kind or "").strip() for o in world.observations if str(o.source_kind or "").strip()]
    prov = world.global_properties.get("source_provenance")
    prov_kind = str(prov.value.get("source_kind", "")).strip() if (prov is not None and isinstance(prov.value, dict)) else ""
    req_kind = str(req_source_kind).strip() if (req_source_kind is not None and str(req_source_kind).strip()) else ""

    world_has_synthetic = any(_is_synthetic_kind(k) for k in obs_kinds) or _is_synthetic_kind(prov_kind)
    if world_has_synthetic and _is_real_video_kind(req_kind):
        raise ValueError(
            f"Provenance conflict: world contains synthetic evidence ({obs_kinds or [prov_kind]}) "
            f"and cannot be labelled as real video ('{req_kind}')."
        )
    if req_kind:
        return req_kind
    if world_has_synthetic:
        for k in obs_kinds:
            if _is_synthetic_kind(k):
                return k
        return prov_kind or "synthetic_video_integration"
    if obs_kinds:
        return obs_kinds[-1]
    if prov_kind:
        return prov_kind
    return "unknown"


def _validation_scope_label(source_kind: str) -> tuple[bool, str]:
    sk = (source_kind or "unknown").lower()
    if "synthetic" in sk or "simulator" in sk:
        return True, "Synthetic video integration test — NOT physical validation"
    if "recorded_video" in sk or "real_video" in sk:
        return False, "Local real-video evaluation (single apparatus)"
    return False, "Unknown / unverified source provenance — NOT physical validation"


def audit_forecast_physical_consistency(
    world: WorldRepresentation,
    nom_row: dict[str, Any],
    pred_path: list[list[float]],
    pred_ts: list[float],
    *,
    backend: str,
    wall_policy: str = DEFAULT_WALL_POLICY,
) -> dict[str, Any]:
    """Audit a committed 3D forecast for physical support & contact consistency.

    - Preserves valid native Rapier exits as genuine predicted falls (never clamps Y or widens table).
    - Flags revised trajectories that inherit a fall while supported over the table, leave the
      supported planar domain without native fall dynamics, or change static obstacle contact sequences.
    - Returns the exact first invalid tick/time and valid prefix slice so invalid tails are never
      drawn as valid predictions or allowed to win.
    """
    n_pts = len(pred_path)
    if n_pts == 0:
        return {
            "physically_valid": False,
            "invalidity_code": "empty_path",
            "invalidity_reason": "Forecast path is empty.",
            "first_invalid_tick": 0,
            "first_invalid_time_s": 0.0,
            "valid_actor_path": [],
            "valid_timestamps": [],
            "predicted_fall": False,
        }

    fb = get_floor_bounds(world)
    actor = get_actor_entity(world)
    hx, hy, hz = float(actor.size[0]) * 0.5, float(actor.size[1]) * 0.5, float(actor.size[2]) * 0.5
    support_y = hy
    nom_floor_exit = bool(nom_row.get("floor_exit", False))

    if backend == "nominal":
        return {
            "physically_valid": True,
            "invalidity_code": None,
            "invalidity_reason": None,
            "first_invalid_tick": None,
            "first_invalid_time_s": None,
            "valid_actor_path": pred_path,
            "valid_timestamps": pred_ts,
            "predicted_fall": nom_floor_exit,
        }

    p_rev = np.asarray(pred_path, dtype=np.float64)
    p_nom = resample_path(nom_row.get("actor_path", []), n_pts)
    max_shift = float(np.max(np.linalg.norm(p_rev - p_nom, axis=1))) if len(p_nom) == n_pts else 0.0
    if max_shift < 1e-4:
        return {
            "physically_valid": True,
            "invalidity_code": None,
            "invalidity_reason": None,
            "first_invalid_tick": None,
            "first_invalid_time_s": None,
            "valid_actor_path": pred_path,
            "valid_timestamps": pred_ts,
            "predicted_fall": nom_floor_exit,
        }

    first_tick: int | None = None
    inv_code: str | None = None
    inv_reason: str | None = None

    for i in range(n_pts):
        px, py, pz = float(p_rev[i, 0]), float(p_rev[i, 1]), float(p_rev[i, 2])
        on_table_interior = (fb["min_x"] <= px <= fb["max_x"]) and (fb["min_z"] <= pz <= fb["max_z"])
        outside_slab = (
            px < fb["min_x"] - hx * 0.25
            or px > fb["max_x"] + hx * 0.25
            or pz < fb["min_z"] - hz * 0.25
            or pz > fb["max_z"] + hz * 0.25
        )
        # 1. Inherited fall sinking through the solid supported tabletop (or center sinking to/below table surface y<=0.02)!
        nom_falling_here = (len(p_nom) == n_pts and float(p_nom[i, 1]) < support_y - 0.04)
        inherited_fall = on_table_interior and nom_floor_exit and nom_falling_here and (py < support_y - 0.04)
        severe_sinking = on_table_interior and (py < min(0.02, support_y - 0.10))
        if inherited_fall or severe_sinking:
            first_tick = i
            inv_code = "inherited_fall_while_supported"
            inv_reason = (
                f"Invalidated at tick {i} (t={pred_ts[i]:.2f} s): revised footprint ({px:.2f}, {pz:.2f}) m "
                f"remains supported on the table, but inherits vertical fall y={py:.3f} m (< support {support_y:.3f} m; "
                f"ends at y={float(p_rev[-1, 1]):.2f} m)."
            )
            break
        # 2. Revised trajectory leaves the supported planar slab (support exit invalidated)!
        if outside_slab:
            first_tick = i
            inv_code = "left_supported_domain"
            inv_reason = (
                f"Invalidated at tick {i} (t={pred_ts[i]:.2f} s): revised footprint ({px:.2f}, {pz:.2f}) m "
                f"leaves the supported tabletop slab [{fb['min_x']:.2f}..{fb['max_x']:.2f}] x "
                f"[{fb['min_z']:.2f}..{fb['max_z']:.2f}] m where residual revision cannot model fall dynamics."
            )
            break

    # 3. Changed static obstacle contact sequence (when static obstacles are present)!
    statics = [e for e in world.entities.values() if not e.dynamic and e.kind not in ("goal_zone", "hazard_zone")]
    if statics:
        chk_row = {"actor_path": pred_path, "end_pos": pred_path[-1]}
        classify_revised_contacts(world, chk_row, nom_row, wall_policy=wall_policy)
        nom_obs_ids = [c["entity_id"] for c in nom_row.get("contact_events", []) if c["category"] in ("obstacle", "rebound_wall")]
        rev_obs_evs = [c for c in chk_row.get("contact_events", []) if c["category"] in ("obstacle", "rebound_wall")]
        rev_obs_ids = [c["entity_id"] for c in rev_obs_evs]
        if nom_obs_ids != rev_obs_ids:
            # Find earliest changed contact time
            c_times = [float(c["time_s"]) for c in rev_obs_evs] + [
                float(c["time_s"]) for c in nom_row.get("contact_events", []) if c["category"] in ("obstacle", "rebound_wall")
            ]
            t_ch = min(c_times) if c_times else 0.0
            c_tick = next((k for k, tv in enumerate(pred_ts) if tv >= t_ch - 1e-4), 0)
            if first_tick is None or c_tick < first_tick:
                first_tick = c_tick
                inv_code = "changed_obstacle_contact_sequence"
                inv_reason = (
                    f"Invalidated at tick {c_tick} (t={pred_ts[c_tick]:.2f} s): revised path changed static contact "
                    f"sequence ({nom_obs_ids} -> {rev_obs_ids}); post-contact residual is unverified."
                )

    if first_tick is not None:
        return {
            "physically_valid": False,
            "invalidity_code": inv_code,
            "invalidity_reason": inv_reason,
            "first_invalid_tick": int(first_tick),
            "first_invalid_time_s": round(float(pred_ts[first_tick]), 4),
            "valid_actor_path": pred_path[:max(1, first_tick)],
            "valid_timestamps": pred_ts[:max(1, first_tick)],
            "predicted_fall": False,
        }

    return {
        "physically_valid": True,
        "invalidity_code": None,
        "invalidity_reason": None,
        "first_invalid_tick": None,
        "first_invalid_time_s": None,
        "valid_actor_path": pred_path,
        "valid_timestamps": pred_ts,
        "predicted_fall": False,
    }


def _infer_clip1_drag_strip_from_obs(
    obs_dicts: list[dict[str, Any]],
    obs_nom_rows: list[dict[str, Any]],
    horizon_seconds: float,
) -> dict[str, Any] | None:
    """Infer a localized extra-deceleration assumption strictly from Clip 1's observed slowdown vs nominal.

    Uses ZERO hidden-mechanism info and ZERO Clip 2 outcome info. Keeps the un-tuned 0.65 m padding
    explicit and returns the observed slowdown span separately from the assumed padded extent so
    users can inspect, edit, or disable the unvisited boundary.
    """
    if not obs_dicts or not obs_nom_rows:
        return None
    obs = obs_dicts[-1]
    nom = obs_nom_rows[-1]
    p_o = np.asarray(obs.get("actor_path", []), dtype=np.float64)
    p_n = np.asarray(nom.get("actor_path", []), dtype=np.float64)
    if len(p_o) < 6 or len(p_n) < 6:
        return None
    t_o = np.asarray(obs.get("timestamps") or np.linspace(0.0, horizon_seconds, len(p_o)), dtype=np.float64)
    t_n = np.asarray(nom.get("timestamps") or np.linspace(0.0, horizon_seconds, len(p_n)), dtype=np.float64)
    t_end = min(float(t_o[-1]), float(t_n[-1]))
    if t_end < 0.4:
        return None
    grid = np.linspace(max(float(t_o[0]), float(t_n[0])), t_end, 40)
    xo = np.interp(grid, t_o, p_o[:, 0])
    zo = np.interp(grid, t_o, p_o[:, 2])
    xn = np.interp(grid, t_n, p_n[:, 0])
    zn = np.interp(grid, t_n, p_n[:, 2])
    dt = float(grid[1] - grid[0])
    vo = np.hypot(np.diff(xo), np.diff(zo)) / max(1e-6, dt)
    vn = np.hypot(np.diff(xn), np.diff(zn)) / max(1e-6, dt)
    # Identify decelerating region where observed speed lags nominal while still moving
    slow_mask = (vn - vo > 0.25) & (vo > 0.20)
    if int(np.sum(slow_mask)) < 3:
        return None
    idxs = np.where(slow_mask)[0]
    d_extra = float(np.median(np.maximum(0.0, (vn[idxs] - vo[idxs]) / max(0.15, (grid[idxs[-1]] - grid[idxs[0]])))))
    # Direct acceleration difference: a_obs - a_nom during slow_mask
    ao = np.diff(vo) / max(1e-6, dt)
    an = np.diff(vn) / max(1e-6, dt)
    m2 = slow_mask[:-1] & slow_mask[1:]
    if int(np.sum(m2)) >= 2:
        d_extra = float(np.median(np.maximum(0.0, an[m2] - ao[m2])))
    extra_decel = float(max(0.5, min(10.0, d_extra)))
    pad = 0.65
    xs = xo[idxs]
    zs = zo[idxs]
    obs_box = [
        round(float(np.min(xs)), 3),
        round(float(np.max(xs)), 3),
        round(float(np.min(zs)), 3),
        round(float(np.max(zs)), 3),
    ]
    obs_pts = [[round(float(xo[i]), 3), round(float(zo[i]), 3)] for i in idxs]
    return {
        "kind": "localized_rough_strip",
        "enabled": True,
        "box": [
            round(float(np.min(xs) - pad), 3),
            round(float(np.max(xs) + pad), 3),
            round(float(np.min(zs) - pad), 3),
            round(float(np.max(zs) + pad), 3),
        ],
        "extra_decel": round(extra_decel, 3),
        "observed_slowdown_box": obs_box,
        "observed_slowdown_points_xz": obs_pts,
        "assumed_padding_m": pad,
        "source": "clip1_inferred",
    }


def _sanitize_assumption_spec(raw: Any) -> dict[str, Any] | None:
    """Validate an editable localized rough-surface assumption in calibrated world coordinates."""
    if not isinstance(raw, dict):
        return None
    enabled = bool(raw.get("enabled", True))
    box = raw.get("box")
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError("Assumption 'box' must be a 4-element list [x_min, x_max, z_min, z_max] in metres.")
    x0, x1, z0, z1 = [float(v) for v in box]
    if not all(math.isfinite(v) for v in (x0, x1, z0, z1)):
        raise ValueError("Assumption box coordinates must be finite metres.")
    if x1 <= x0 + 0.02 or z1 <= z0 + 0.02:
        raise ValueError("Assumption box must have x_max > x_min + 0.02 and z_max > z_min + 0.02.")
    if any(abs(v) > 50.0 for v in (x0, x1, z0, z1)):
        raise ValueError("Assumption box coordinates out of valid range [-50, 50] m.")
    extra_decel = _num(raw.get("extra_decel", 0.0), 0.0, 20.0, "assumption.extra_decel")
    return {
        "kind": "localized_rough_strip",
        "enabled": enabled,
        "box": [round(x0, 3), round(x1, 3), round(z0, 3), round(z1, 3)],
        "extra_decel": round(extra_decel, 3),
        "edited_after_reveal": bool(raw.get("edited_after_reveal", False)),
        "source": str(raw.get("source") or "user_edited")[:32],
    }


def _assumptions_equal(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if bool(a.get("enabled", True)) != bool(b.get("enabled", True)):
        return False
    if abs(float(a.get("extra_decel", 0.0)) - float(b.get("extra_decel", 0.0))) > 1e-3:
        return False
    ba, bb = a.get("box") or [], b.get("box") or []
    if len(ba) != 4 or len(bb) != 4:
        return False
    return all(abs(float(x) - float(y)) <= 1e-3 for x, y in zip(ba, bb))


def analyze_observation_overlap(
    obs_path: list[list[float]],
    obs_ts: list[float] | None,
    nom_path: list[list[float]],
    nom_ts: list[float] | None,
    *,
    horizon_seconds: float,
) -> dict[str, Any]:
    """Compare observed & nominal paths STRICTLY over overlapping timestamps (never fabricates tail motion)."""
    p_obs = np.asarray(obs_path, dtype=np.float64)
    p_nom = np.asarray(nom_path, dtype=np.float64)
    if len(p_obs) < 2 or len(p_nom) < 2:
        return {
            "t_start": 0.0,
            "t_end": 0.0,
            "coverage_s": 0.0,
            "coverage_ratio": 0.0,
            "is_partial": True,
            "max_err_m": 0.0,
            "end_err_m": 0.0,
            "trigger_pos": [0.0, 0.0, 0.0],
            "mean_residual_xyz": [0.0, 0.0, 0.0],
            "overlap_samples": 0,
        }
    t_o = np.asarray(obs_ts, dtype=np.float64) if (obs_ts and len(obs_ts) == len(p_obs)) else np.linspace(0.0, horizon_seconds, len(p_obs))
    t_n = np.asarray(nom_ts, dtype=np.float64) if (nom_ts and len(nom_ts) == len(p_nom)) else np.linspace(0.0, horizon_seconds, len(p_nom))
    t_start = max(float(t_o[0]), float(t_n[0]))
    t_end = min(float(t_o[-1]), float(t_n[-1]))
    if t_end <= t_start + 1e-6:
        return {
            "t_start": t_start,
            "t_end": t_end,
            "coverage_s": 0.0,
            "coverage_ratio": 0.0,
            "is_partial": True,
            "max_err_m": 0.0,
            "end_err_m": 0.0,
            "trigger_pos": [round(float(x), 3) for x in p_nom[0]],
            "mean_residual_xyz": [0.0, 0.0, 0.0],
            "overlap_samples": 0,
        }
    mask = (t_o >= t_start - 1e-6) & (t_o <= t_end + 1e-6)
    t_ov = t_o[mask]
    po_ov = p_obs[mask]
    pn_ov = np.empty_like(po_ov)
    for j in range(3):
        pn_ov[:, j] = np.interp(t_ov, t_n, p_nom[:, j])
    diffs = po_ov - pn_ov
    norms = np.linalg.norm(diffs, axis=1)
    max_idx = int(np.argmax(norms))
    max_err = float(norms[max_idx])
    end_err = float(norms[-1])
    trig_indices = np.where(norms > 0.03)[0]
    trig_idx = int(trig_indices[0]) if len(trig_indices) else max_idx
    trig_pos = [round(float(x), 3) for x in pn_ov[trig_idx]]
    mean_res = [round(float(x), 3) for x in np.mean(diffs[trig_idx:], axis=0)]
    cov_s = max(0.0, t_end - t_start)
    cov_ratio = cov_s / max(1e-6, float(horizon_seconds))
    return {
        "t_start": round(t_start, 4),
        "t_end": round(t_end, 4),
        "coverage_s": round(cov_s, 4),
        "coverage_ratio": round(cov_ratio, 4),
        "is_partial": bool(cov_ratio < PARTIAL_CLIP_MIN_COVERAGE),
        "max_err_m": max_err,
        "end_err_m": end_err,
        "trigger_pos": trig_pos,
        "mean_residual_xyz": mean_res,
        "overlap_samples": int(len(t_ov)),
    }


def align_obs_no_tail_extrapolation(
    obs_path: list[list[float]],
    obs_ts: list[float] | None,
    nom_path: list[list[float]],
    nom_ts: list[float] | None,
    *,
    horizon: int = HORIZON,
    duration_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Align obs & nominal onto [0..duration_s] with ZERO residual (not stationary hold!) past obs_ts[-1]."""
    p_nom_u = resample_path_time_aligned(nom_path, nom_ts, horizon=horizon, duration_s=duration_s)
    p_obs_arr = np.asarray(obs_path, dtype=np.float64)
    t_o = np.asarray(obs_ts, dtype=np.float64) if (obs_ts and len(obs_ts) == len(p_obs_arr)) else np.linspace(0.0, duration_s, len(p_obs_arr))
    dst_t = np.linspace(0.0, float(duration_s), horizon, dtype=np.float64)
    p_obs_u = p_nom_u.astype(np.float64).copy()
    valid = (dst_t >= float(t_o[0]) - 1e-6) & (dst_t <= float(t_o[-1]) + 1e-6)
    if np.any(valid):
        for j in range(3):
            p_obs_u[valid, j] = np.interp(dst_t[valid], t_o, p_obs_arr[:, j])
    return p_obs_u.astype(np.float32), p_nom_u.astype(np.float32)


# ---------------------------------------------------------------------------
# Canonical Actor-Frame Adapter & SEPARATE Native vs. Neural Support Gates
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CanonicalTabletopFrame:
    """Rigid 2D SE(2) transform mapping arbitrary world coordinates <-> canonical v6 actor frame."""

    origin_x: float
    origin_z: float
    yaw_rad: float

    def to_local_pt(self, p: list[float]) -> list[float]:
        dx = float(p[0]) - self.origin_x
        dz = float(p[2]) - self.origin_z
        c, s = math.cos(-self.yaw_rad), math.sin(-self.yaw_rad)
        return [c * dx - s * dz, float(p[1]), s * dx + c * dz]

    def to_local_vec(self, v: list[float]) -> list[float]:
        c, s = math.cos(-self.yaw_rad), math.sin(-self.yaw_rad)
        vx, vz = float(v[0]), float(v[2])
        return [c * vx - s * vz, float(v[1]), s * vx + c * vz]

    def to_world_vec(self, v: list[float]) -> list[float]:
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        vx, vz = float(v[0]), float(v[2])
        return [c * vx - s * vz, float(v[1]), s * vx + c * vz]

    def to_world_pt(self, p: list[float]) -> list[float]:
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        lx, lz = float(p[0]), float(p[2])
        return [self.origin_x + c * lx - s * lz, float(p[1]), self.origin_z + s * lx + c * lz]

    def to_local_path(self, path: list[list[float]]) -> list[list[float]]:
        return [self.to_local_pt(p) for p in path]

    def to_world_delta_array(self, delta_local: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        out = delta_local.copy()
        lx = delta_local[..., 0]
        lz = delta_local[..., 2]
        out[..., 0] = c * lx - s * lz
        out[..., 2] = s * lx + c * lz
        return out


def get_actor_entity(world: WorldRepresentation) -> EntityState:
    actors = [e for e in world.entities.values() if e.dynamic]
    if not actors:
        raise ValueError("Scene must contain at least one dynamic actor entity.")
    for e in actors:
        if "primary_actor" in e.tags:
            return e
    return actors[0]


def get_goal_entity(world: WorldRepresentation) -> EntityState:
    for e in world.entities.values():
        if e.kind == "goal_zone":
            return e
    raise ValueError("Scene must contain a goal_zone entity.")


def get_floor_bounds(world: WorldRepresentation) -> dict[str, Any]:
    fsize = world.global_properties.get("floor_size_xz")
    fcenter = world.global_properties.get("floor_center_xz")
    sx, sz = (float(fsize.value[0]), float(fsize.value[1])) if (fsize is not None and isinstance(fsize.value, list) and len(fsize.value) == 2) else (10.0, 6.8)
    cx, cz = (float(fcenter.value[0]), float(fcenter.value[1])) if (fcenter is not None and isinstance(fcenter.value, list) and len(fcenter.value) == 2) else (3.0, 0.0)
    return {
        "center_xz": [cx, cz],
        "size_xz": [sx, sz],
        "min_x": round(cx - sx * 0.5, 4),
        "max_x": round(cx + sx * 0.5, 4),
        "min_z": round(cz - sz * 0.5, 4),
        "max_z": round(cz + sz * 0.5, 4),
        "edge_policy": "physical_finite_slab",
        "description": f"Physical finite floor slab {sx:.2f} x {sz:.2f} m (X in [{cx - sx * 0.5:.2f}, {cx + sx * 0.5:.2f}], Z in [{cz - sz * 0.5:.2f}, {cz + sz * 0.5:.2f}]). Actors leaving the slab fall off and fail verification.",
    }


def get_goal_spec(world: WorldRepresentation) -> dict[str, Any]:
    goal_e = get_goal_entity(world)
    gx, gz = float(goal_e.pose[0]), float(goal_e.pose[2])
    grad = float(goal_e.properties.get("radius_m", EpistemicValue(0.55)).value)
    he_prop = goal_e.properties.get("half_extents_xz")
    if he_prop is not None and isinstance(he_prop.value, list) and len(he_prop.value) == 2:
        hx, hz = float(he_prop.value[0]), float(he_prop.value[1])
    else:
        hx, hz = float(goal_e.size[0]) * 0.5, float(goal_e.size[2]) * 0.5
    pred_prop = goal_e.properties.get("predicate")
    pred = str(pred_prop.value) if pred_prop is not None else DEFAULT_GOAL_PREDICATE
    if pred not in SUPPORTED_GOAL_PREDICATES:
        pred = DEFAULT_GOAL_PREDICATE
    vessel_prop = goal_e.properties.get("is_vessel")
    is_vessel = bool(vessel_prop.value) if vessel_prop is not None else False
    prox_acc_prop = goal_e.properties.get("proximity_override_accepted")
    proximity_override_accepted = bool(prox_acc_prop.value) if prox_acc_prop is not None else False

    if pred == "center_near":
        desc = f"Center proximity: actor center within {grad:.3f} m of {goal_e.name}"
        if is_vessel:
            desc += " (proximity only — NOT 3D vessel containment)"
    elif pred == "center_inside_box":
        desc = f"Center inside box: actor center inside {goal_e.name} ({hx * 2:.2f} x {hz * 2:.2f} m)"
    elif pred == "footprint_inside_box":
        desc = f"Full footprint inside box: entire actor footprint inside {goal_e.name} ({hx * 2:.2f} x {hz * 2:.2f} m)"
    else:
        desc = f"Vessel containment inside {goal_e.name} (DECLINED in planar solver — lacks 3D rim/walls & settling)"

    return {
        "target_xz": [round(gx, 4), round(gz, 4)],
        "target_xz_exact": [gx, gz],
        "radius_m": grad,
        "half_extents_xz": [round(hx, 4), round(hz, 4)],
        "half_extents_xz_exact": [hx, hz],
        "predicate": pred,
        "predicate_description": desc,
        "label": goal_e.name,
        "is_vessel": is_vessel,
        "proximity_override_accepted": proximity_override_accepted,
    }


def projected_half_extents_xz(
    kind: str,
    size: list[float],
    end_rot: list[float] | None,
) -> tuple[float, float, float]:
    """Exact horizontal XZ half-extents and tilt angle (deg) from 3D shape + quaternion [x, y, z, w]."""
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    if kind == "Ball":
        r = sx * 0.5
        return r, r, 0.0
    if not end_rot or len(end_rot) != 4:
        if kind == "Cylinder":
            r = max(sx, sz) * 0.5
            return r, r, 0.0
        return sx * 0.5, sz * 0.5, 0.0
    qx, qy, qz, qw = [float(v) for v in end_rot]
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r11 = 1.0 - 2.0 * (xx + zz)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    if kind == "Cylinder":
        r = max(sx, sz) * 0.5
        hy = sy * 0.5
        ux, uy, uz = r01, r11, r21
        hx = abs(ux) * hy + r * math.sqrt(max(0.0, 1.0 - ux * ux))
        hz = abs(uz) * hy + r * math.sqrt(max(0.0, 1.0 - uz * uz))
        tilt_deg = math.degrees(math.acos(min(1.0, abs(uy))))
        return hx, hz, tilt_deg
    bhx, bhy, bhz = sx * 0.5, sy * 0.5, sz * 0.5
    hx = abs(r00) * bhx + abs(r01) * bhy + abs(r02) * bhz
    hz = abs(r20) * bhx + abs(r21) * bhy + abs(r22) * bhz
    tilt_deg = math.degrees(math.acos(min(1.0, abs(r11))))
    return hx, hz, tilt_deg


def evaluate_goal_predicate(
    world: WorldRepresentation,
    end_pos: list[float],
    *,
    end_rot: list[float] | None = None,
    orientation_known: bool = True,
) -> dict[str, Any]:
    """Evaluate explicit goal predicate using exact oriented 3D pose projection when available.

    For shifted forecasts without predicted orientation (orientation_known=False), never claims
    exact footprint containment; uses a conservative orientation-free bound and sets footprint_exact=False.
    """
    gs = get_goal_spec(world)
    actor = get_actor_entity(world)
    gx, gz = gs["target_xz_exact"]
    hx, hz = gs["half_extents_xz_exact"]
    grad = float(gs["radius_m"])
    pred = gs["predicate"]

    ex, ez = float(end_pos[0]), float(end_pos[2])
    dx = abs(ex - gx)
    dz = abs(ez - gz)
    dist_m = math.hypot(dx, dz)

    if actor.kind == "Ball":
        arx = arz = float(actor.size[0]) * 0.5
        tilt_deg = 0.0
        footprint_exact = True
        footprint_note = None
    elif orientation_known and end_rot is not None and len(end_rot) == 4:
        arx, arz, tilt_deg = projected_half_extents_xz(actor.kind, actor.size, end_rot)
        footprint_exact = True
        footprint_note = None
    else:
        # Orientation unpredicted (e.g., neural/analytical translation residual): use conservative bound!
        if actor.kind == "Cylinder":
            cons_r = max(float(actor.size[0]), float(actor.size[2]), float(actor.size[1])) * 0.5
        else:
            cons_r = math.hypot(float(actor.size[0]) * 0.5, float(actor.size[2]) * 0.5)
        arx = arz = cons_r
        tilt_deg = 0.0
        footprint_exact = False
        footprint_note = (
            "Forecast predicts center translation only (final orientation unknown); "
            "using conservative circumscribed bound — verify in native Rapier for exact oriented footprint."
        )

    center_near = dist_m <= grad
    center_in_box = (dx <= hx) and (dz <= hz)
    footprint_in_box = (dx + arx <= hx) and (dz + arz <= hz)
    overhang_m = max(0.0, dx + arx - hx, dz + arz - hz)

    if pred == "center_near":
        satisfied = center_near
        unsupported = False
    elif pred == "center_inside_box":
        satisfied = center_in_box
        unsupported = False
    elif pred == "footprint_inside_box":
        satisfied = footprint_in_box
        unsupported = False
    else:  # contain_in_vessel
        satisfied = False
        unsupported = True

    return {
        "predicate": pred,
        "satisfied": satisfied,
        "unsupported": unsupported,
        "dist_m": dist_m,
        "center_near": center_near,
        "center_inside_box": center_in_box,
        "footprint_inside_box": footprint_in_box,
        "footprint_exact": footprint_exact,
        "footprint_note": footprint_note,
        "projected_half_xz": [round(arx, 4), round(arz, 4)],
        "end_tilt_deg": round(tilt_deg, 2),
        "overhang_m": round(overhang_m, 4),
    }


def preflight_world_scene(world: WorldRepresentation) -> dict[str, Any]:
    """Preflight physical scene validity before planning/verification.

    Detects:
      - Actor embedded/overlapping inside a static obstacle or wall collider at t=0
      - Actor outside finite floor bounds or floating/sunk
      - Empty physics scenes (0 retained solid obstacles and 0 hazards)
    """
    fb = get_floor_bounds(world)
    blocking: list[str] = []
    warnings: list[str] = []
    overlapping_entities: list[dict[str, Any]] = []

    dynamic_entities = [e for e in world.entities.values() if e.dynamic]
    statics = [e for e in world.entities.values() if not e.dynamic and e.kind not in ("goal_zone", "hazard_zone")]
    hazards = [e for e in world.entities.values() if e.kind == "hazard_zone"]

    if len(dynamic_entities) == 1:
        actor = dynamic_entities[0]
        ax, ay, az = float(actor.pose[0]), float(actor.pose[1]), float(actor.pose[2])
        ahx, ahy, ahz = float(actor.size[0]) * 0.5, float(actor.size[1]) * 0.5, float(actor.size[2]) * 0.5
        if not (fb["min_x"] <= ax <= fb["max_x"] and fb["min_z"] <= az <= fb["max_z"]):
            blocking.append(
                f"Actor '{actor.name}' at ({ax:.2f}, {az:.2f}) lies outside physical floor slab "
                f"X=[{fb['min_x']:.2f}, {fb['max_x']:.2f}], Z=[{fb['min_z']:.2f}, {fb['max_z']:.2f}]."
            )
        if ay - ahy < -0.08:
            blocking.append(f"Actor '{actor.name}' bottom (y={ay - ahy:.2f} m) penetrates below floor y=0.")

        for st in statics:
            sx, sy, sz = float(st.pose[0]), float(st.pose[1]), float(st.pose[2])
            shx, shy, shz = float(st.size[0]) * 0.5, float(st.size[1]) * 0.5, float(st.size[2]) * 0.5
            # Check vertical overlap first
            y_ov = (ay - ahy < sy + shy - 1e-3) and (ay + ahy > sy - shy + 1e-3)
            if not y_ov:
                continue
            # Check horizontal XZ overlap (transform actor center into static OBB local frame)
            yaw = float(st.pose[4]) if len(st.pose) >= 5 else 0.0
            dx_w, dz_w = ax - sx, az - sz
            if abs(yaw) > 1e-4:
                rad = math.radians(yaw)
                c, s = math.cos(rad), math.sin(rad)
                lx = dx_w * c - dz_w * s
                lz = dx_w * s + dz_w * c
                ar_x = abs(c) * ahx + abs(s) * ahz
                ar_z = abs(s) * ahx + abs(c) * ahz
            else:
                lx, lz = dx_w, dz_w
                ar_x, ar_z = ahx, ahz
            pen_x = (shx + ar_x) - abs(lx)
            pen_z = (shz + ar_z) - abs(lz)
            if pen_x > 1e-3 and pen_z > 1e-3:
                overlapping_entities.append({
                    "entity_id": st.entity_id,
                    "name": st.name,
                    "size": [round(float(v), 3) for v in st.size],
                    "penetration_xz_m": [round(pen_x, 4), round(pen_z, 4)],
                })
                blocking.append(
                    f"Actor '{actor.name}' starts overlapping static solid '{st.name}' ({st.entity_id}, "
                    f"{st.size[0]:.2f}x{st.size[1]:.2f}x{st.size[2]:.2f} m) by ({pen_x:.2f}, {pen_z:.2f}) m. "
                    f"Fix by switching up-axis, excluding the shell as visual-only, or moving the actor."
                )

    empty_physics = (len(statics) == 0 and len(hazards) == 0)
    if empty_physics:
        warnings.append(
            "Empty physics scene: 0 solid obstacles and 0 hazards retained in Rapier (open flat surface only)."
        )

    simpls = list(world.global_properties.get("scene_simplifications", EpistemicValue([])).value or [])
    omitted_shells = [s for s in simpls if "omitted from solid box collider" in str(s).lower()]
    prov = dict(world.global_properties.get("source_provenance", EpistemicValue({})).value or {})

    return {
        "ok": len(blocking) == 0,
        "blocking_issues": blocking,
        "warnings": warnings,
        "overlapping_entities": overlapping_entities,
        "retained_solids_count": len(statics),
        "hazards_count": len(hazards),
        "omitted_shells_count": len(omitted_shells),
        "empty_physics_scene": empty_physics,
        "manual_changes": list(prov.get("manual_changes", [])) if isinstance(prov, dict) else [],
    }


def compute_canonical_frame(world: WorldRepresentation) -> CanonicalTabletopFrame:
    actor = get_actor_entity(world)
    yaw_prop = world.global_properties.get("canonical_yaw_rad")
    yaw_rad = float(yaw_prop.value) if yaw_prop is not None else 0.0
    return CanonicalTabletopFrame(
        origin_x=float(actor.pose[0]),
        origin_z=float(actor.pose[2]),
        yaw_rad=yaw_rad,
    )


def check_native_sim_support(world: WorldRepresentation) -> dict[str, Any]:
    """Gate native Rapier verification independently of neural support.

    Blocks verification whenever the scene declares unsupported physics, an unsupported goal
    predicate (3D vessel containment), or fails physical preflight (actor embedded in collider).
    """
    reasons: list[str] = []
    can_accept_proximity = False
    if world.domain != "rigid_tabletop":
        reasons.append(f"Native tabletop Rapier worker does not simulate domain '{world.domain}'.")

    unsupported_feats = world.global_properties.get("unsupported_features")
    if unsupported_feats and unsupported_feats.value:
        feats = unsupported_feats.value if isinstance(unsupported_feats.value, list) else [str(unsupported_feats.value)]
        if feats:
            reasons.append("Declared feature(s) not simulated by native tabletop engine: " + ", ".join(str(f) for f in feats) + ".")

    slope = world.global_properties.get("floor_slope_deg")
    if slope is not None and abs(float(slope.value)) > 0.05:
        reasons.append(
            f"Floor slope ({float(slope.value):.1f} deg) is not modeled by the flat-floor native Rapier worker."
        )

    fb = get_floor_bounds(world)
    pf = preflight_world_scene(world)
    dynamic_entities = [e for e in world.entities.values() if e.dynamic]
    if len(dynamic_entities) != 1:
        reasons.append(f"Native workspace expects 1 dynamic actor, found {len(dynamic_entities)}.")
    else:
        actor = dynamic_entities[0]
        if actor.kind not in SUPPORTED_ACTOR_KINDS:
            reasons.append(f"Unsupported actor shape '{actor.kind}' for native Rapier worker.")

    if pf["blocking_issues"]:
        reasons.extend(pf["blocking_issues"])

    for e in world.entities.values():
        if not e.dynamic and e.kind not in ("goal_zone", "hazard_zone") and e.kind not in SUPPORTED_ACTOR_KINDS:
            reasons.append(f"Obstacle '{e.entity_id}' uses unsupported collider kind '{e.kind}'.")

    gs = get_goal_spec(world)
    if gs["predicate"] == "contain_in_vessel":
        can_accept_proximity = True
        reasons.append(
            f"Containment inside hollow vessel '{gs['label']}' is declined: planar tabletop Rapier removes the target mesh "
            f"from collision geometry and does not model 3D bowl walls, rim clearance, or vertical settling. "
            f"Accept a clearly labelled center-proximity objective ({gs['radius_m']:.3f} m) only if proximity is acceptable."
        )

    supported = len(reasons) == 0
    if supported:
        status = "supported_native_rapier"
    elif pf["blocking_issues"]:
        status = "blocked_preflight_overlap"
    elif can_accept_proximity and len(reasons) == 1:
        status = "blocked_unsupported_predicate"
    else:
        status = "blocked_unsupported_physics"

    return {
        "supported": supported,
        "status": status,
        "reasons": reasons,
        "can_accept_proximity": can_accept_proximity,
        "preflight": pf,
        "floor_bounds": fb,
        "preview_note": None if supported else (
            "Preflight detected actor overlapping a static collider or outside floor support; repair the scene before verifying."
            if pf["blocking_issues"]
            else (
                "Vessel containment is declined in planar simulation; accept proximity explicitly to verify center distance only."
                if can_accept_proximity and len(reasons) == 1
                else "Displayed paths are a planar surrogate preview only; native verification is blocked."
            )
        ),
    }


def check_command_compatibility(action: list[float]) -> dict[str, Any]:
    """Check whether a single launch velocity [vx, vy, vz] is within frozen v6 tabletop speed envelope."""
    vx, vy, vz = float(action[0]), float(action[1]), float(action[2])
    spd_xz = math.hypot(vx, vz)
    reasons: list[str] = []
    if abs(vy) > 0.35:
        reasons.append(f"Vertical launch velocity vy={vy:.2f} m/s is outside planar tabletop envelope (|vy| <= 0.35 m/s).")
    if spd_xz < 0.8 or spd_xz > 9.5:
        reasons.append(f"Horizontal launch speed {spd_xz:.2f} m/s is outside v6 tabletop envelope [0.8, 9.5] m/s.")
    return {
        "compatible": len(reasons) == 0,
        "speed_xz_mps": round(spd_xz, 4),
        "reasons": reasons,
    }


def check_v6_neural_support(world: WorldRepresentation) -> dict[str, Any]:
    """Explicit support-envelope audit for the frozen v6 dense_small tabletop checkpoint."""
    reasons: list[str] = []
    warnings: list[str] = []

    native = check_native_sim_support(world)
    if not native["supported"]:
        reasons.extend(native["reasons"])

    dynamic_entities = [e for e in world.entities.values() if e.dynamic]
    if len(dynamic_entities) == 1:
        actor = dynamic_entities[0]
        if actor.kind == "Ball":
            warnings.append("Ball actor was not in v6 tabletop training (trained on Box/Cylinder); verify in Rapier.")
        mass = float(actor.properties.get("mass_kg", EpistemicValue(1.0)).value)
        if not (0.25 <= mass <= 5.0):
            reasons.append(f"Actor mass {mass:.2f} kg outside v6 neural envelope [0.25, 5.0] kg.")
        sy = float(actor.size[1])
        if abs(float(actor.pose[1]) - sy * 0.5) > 0.22:
            reasons.append(f"Actor start height y={actor.pose[1]:.2f} m is not resting on horizontal tabletop floor.")
        if max(actor.size) > 1.5 or min(actor.size) < 0.05:
            reasons.append(f"Actor size {actor.size} outside v6 rigid-tabletop scale [0.05, 1.5] m.")

    grav = float(world.global_properties.get("gravity", EpistemicValue(9.81)).value)
    if not (6.5 <= grav <= 13.5):
        reasons.append(f"Gravity {grav:.2f} m/s^2 outside v6 neural envelope [6.5, 13.5].")

    secs = float(world.global_properties.get("seconds", EpistemicValue(2.4)).value)
    if not (1.5 <= secs <= 3.4):
        reasons.append(f"Rollout horizon {secs:.2f} s outside v6 neural envelope [1.5, 3.4] s.")

    fric = float(world.global_properties.get("floor_friction", EpistemicValue(0.22)).value)
    if not (0.04 <= fric <= 0.65):
        reasons.append(f"Floor friction {fric:.2f} outside v6 neural envelope [0.04, 0.65].")

    if dynamic_entities:
        actor = get_actor_entity(world)
        goal = get_goal_entity(world)
        d_goal = math.hypot(goal.pose[0] - actor.pose[0], goal.pose[2] - actor.pose[2])
        if d_goal > 12.0:
            reasons.append(f"Goal distance {d_goal:.1f} m exceeds v6 neural reach envelope (12 m).")

    supported = len(reasons) == 0
    return {
        "supported": supported,
        "status": "in_envelope" if supported else "abstained_out_of_envelope",
        "reasons": reasons,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Workspace-Specific Native Contact Adapter (Entity-ID Attributed!)
# ---------------------------------------------------------------------------

def _entity_token(entity_id: str) -> str:
    return f"{ENTITY_TOKEN_PREFIX}{entity_id}"


def _decode_entity_token(token: str) -> str | None:
    if isinstance(token, str) and token.startswith(ENTITY_TOKEN_PREFIX):
        return token[len(ENTITY_TOKEN_PREFIX):]
    return None


def _entity_contact_category(entity: EntityState) -> str:
    if entity.kind == "hazard_zone":
        return "hazard"
    if "wall" in (entity.tags or []):
        return "rebound_wall"
    return "obstacle"


def _dist_point_to_obb_xz(px: float, pz: float, cx: float, cz: float, hx: float, hz: float, yaw_deg: float) -> float:
    """Exact 2D distance from point (px, pz) to an oriented box (matching Rapier Y-Euler rotation)."""
    dx = px - cx
    dz = pz - cz
    if abs(yaw_deg) > 1e-4:
        # Rapier eulerDegToQuat([0, ry, 0]): local->world is x' = x*c + z*s, z' = -x*s + z*c
        # Inverse (world->local): lx = dx*c - dz*s, lz = dx*s + dz*c
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        lx = dx * c - dz * s
        lz = dx * s + dz * c
    else:
        lx, lz = dx, dz
    ox = max(0.0, abs(lx) - hx)
    oz = max(0.0, abs(lz) - hz)
    return math.hypot(ox, oz)


def _sweep_segment_to_obb_xz(
    x0: float, z0: float, x1: float, z1: float,
    cx: float, cz: float, hx: float, hz: float, yaw_deg: float, actor_r: float,
) -> tuple[bool, float, float | None]:
    """Exact continuous distance & earliest entry t in [0, 1] between 2D segment and OBB expanded by actor_r."""
    if abs(yaw_deg) > 1e-4:
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        ax0, az0 = (x0 - cx) * c - (z0 - cz) * s, (x0 - cx) * s + (z0 - cz) * c
        ax1, az1 = (x1 - cx) * c - (z1 - cz) * s, (x1 - cx) * s + (z1 - cz) * c
    else:
        ax0, az0 = x0 - cx, z0 - cz
        ax1, az1 = x1 - cx, z1 - cz

    dx, dz = ax1 - ax0, az1 - az0
    len2 = dx * dx + dz * dz
    cand_t = [0.0, 1.0]
    if abs(dx) > 1e-12:
        for edge in (-hx, hx):
            t = (edge - ax0) / dx
            if 0.0 < t < 1.0:
                cand_t.append(t)
    if abs(dz) > 1e-12:
        for edge in (-hz, hz):
            t = (edge - az0) / dz
            if 0.0 < t < 1.0:
                cand_t.append(t)
    if len2 > 1e-12:
        for qx, qz in ((-hx, -hz), (-hx, hz), (hx, -hz), (hx, hz)):
            tc = ((qx - ax0) * dx + (qz - az0) * dz) / len2
            if 0.0 < tc < 1.0:
                cand_t.append(tc)

    def _d(t: float) -> float:
        px = ax0 + dx * t
        pz = az0 + dz * t
        return math.hypot(max(0.0, abs(px) - hx), max(0.0, abs(pz) - hz)) - actor_r

    best_d = 1e9
    best_t = 0.0
    for t in cand_t:
        d = _d(t)
        if d < best_d:
            best_d = d
            best_t = t
    if best_d > 0.0:
        return False, best_d, None
    if _d(0.0) <= 0.0:
        return True, best_d, 0.0
    lo, hi = 0.0, best_t
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if _d(mid) <= 0.0:
            hi = mid
        else:
            lo = mid
    return True, best_d, hi


def _sweep_hazard_events(
    world: WorldRepresentation,
    path: list[list[float]],
    timestamps: list[float] | None,
    *,
    source: str = "continuous_segment_sweep",
) -> tuple[list[dict[str, Any]], float]:
    actor = get_actor_entity(world)
    actor_r = max(float(actor.size[0]), float(actor.size[2])) * 0.5
    hazards = [e for e in world.entities.values() if e.kind == "hazard_zone"]
    if not hazards or not path:
        return [], 99.0
    secs = float(world.global_properties.get("seconds", EpistemicValue(2.4)).value)
    min_cl = 99.0
    first_hit: dict[str, dict[str, Any]] = {}
    n_pts = len(path)
    ts_list = [
        float(timestamps[i]) if (timestamps and i < len(timestamps)) else (secs * i / max(1, n_pts - 1))
        for i in range(n_pts)
    ]
    for hz in hazards:
        cx, cz = float(hz.pose[0]), float(hz.pose[2])
        hx, hzd = float(hz.size[0]) * 0.5, float(hz.size[2]) * 0.5
        if n_pts == 1:
            cl = _dist_point_to_obb_xz(float(path[0][0]), float(path[0][2]), cx, cz, hx, hzd, 0.0) - actor_r
            min_cl = min(min_cl, cl)
            if cl <= 0.0:
                first_hit[hz.entity_id] = {
                    "entity_id": hz.entity_id,
                    "label": hz.name,
                    "category": "hazard",
                    "time_s": round(ts_list[0], 4),
                    "tick": None,
                    "speed_mps": None,
                    "source": source,
                }
            continue
        for idx in range(1, n_pts):
            x0, z0 = float(path[idx - 1][0]), float(path[idx - 1][2])
            x1, z1 = float(path[idx][0]), float(path[idx][2])
            hit, seg_cl, t_hit = _sweep_segment_to_obb_xz(x0, z0, x1, z1, cx, cz, hx, hzd, 0.0, actor_r)
            if seg_cl < min_cl:
                min_cl = seg_cl
            if hit and hz.entity_id not in first_hit:
                t_s = ts_list[idx - 1] + (ts_list[idx] - ts_list[idx - 1]) * (t_hit if t_hit is not None else 1.0)
                first_hit[hz.entity_id] = {
                    "entity_id": hz.entity_id,
                    "label": hz.name,
                    "category": "hazard",
                    "time_s": round(t_s, 4),
                    "tick": None,
                    "speed_mps": None,
                    "source": source,
                }
    events = sorted(first_hit.values(), key=lambda ev: (ev["time_s"], ev["entity_id"]))
    return events, round(min_cl, 4)


def classify_native_contacts(
    world: WorldRepresentation,
    row: dict[str, Any],
    *,
    wall_policy: str = DEFAULT_WALL_POLICY,
) -> dict[str, Any]:
    """Translate raw Rapier contact events into entity-ID-attributed, category-typed contact diagnostics.

    Actual native Rapier contact events and equal-resolution substep hazard crossings ALWAYS
    outrank approximate sampled clearances!
    """
    actor = get_actor_entity(world)
    actor_tok = _entity_token(actor.entity_id)
    events: list[dict[str, Any]] = []

    for raw in row.get("contacts", []):
        a_tok, b_tok = raw.get("a", ""), raw.get("b", "")
        if a_tok == "Floor" or b_tok == "Floor":
            continue
        other_tok = b_tok if a_tok == actor_tok else (a_tok if b_tok == actor_tok else b_tok)
        other_eid = _decode_entity_token(other_tok)
        ent = world.entities.get(other_eid) if other_eid is not None else None
        if ent is not None:
            cat = _entity_contact_category(ent)
            label = ent.name
            eid_out = ent.entity_id
        else:
            cat = "obstacle"
            label = str(other_tok)
            eid_out = str(other_tok)
        events.append({
            "entity_id": eid_out,
            "label": label,
            "category": cat,
            "time_s": round(float(raw.get("time_s", 0.0)), 4),
            "tick": int(raw["tick"]) if "tick" in raw and raw["tick"] is not None else None,
            "speed_mps": round(float(raw.get("speed", 0.0)), 3),
            "source": "native_rapier_event",
        })

    # Prefer worker's equal-resolution per-substep continuous segment hazard events when present!
    if "hazard_events" in row and isinstance(row["hazard_events"], list):
        haz_events = []
        for he in row["hazard_events"]:
            eid = str(he.get("entity_id", ""))
            ent = world.entities.get(eid)
            haz_events.append({
                "entity_id": eid,
                "label": ent.name if ent is not None else str(he.get("label", eid)),
                "category": "hazard",
                "time_s": round(float(he.get("time_s", 0.0)), 4),
                "tick": int(he["tick"]) if he.get("tick") is not None else None,
                "speed_mps": round(float(he.get("speed_mps", 0.0)), 3) if he.get("speed_mps") is not None else None,
                "source": str(he.get("source", "native_substep_segment")),
            })
        min_haz_cl = float(row.get("min_forbidden_clearance_m", 99.0))
    else:
        haz_events, min_haz_cl = _sweep_hazard_events(world, row.get("actor_path", []), row.get("timestamps"))
    events.extend(haz_events)

    floor_exit = bool(row.get("floor_exit", False))
    floor_exit_time = row.get("floor_exit_time_s")
    if floor_exit:
        events.append({
            "entity_id": "floor_slab",
            "label": "Floor edge",
            "category": "floor_exit",
            "time_s": round(float(floor_exit_time), 4) if floor_exit_time is not None else 0.0,
            "tick": None,
            "speed_mps": None,
            "source": "native_physical_floor",
        })

    events.sort(key=lambda ev: (ev["time_s"], ev["entity_id"]))

    obs_events = [c for c in events if c["category"] == "obstacle"]
    wall_events = [c for c in events if c["category"] == "rebound_wall"]
    haz_only = [c for c in events if c["category"] == "hazard"]

    wall_hit = len(wall_events) > 0
    obstacle_hit = len(obs_events) > 0 or (wall_policy == "forbid_walls" and wall_hit)
    forbidden_hit = bool(row.get("forbidden_hit", False)) or len(haz_only) > 0

    row["contact_events"] = events
    row["obstacle_hit"] = obstacle_hit
    row["wall_hit"] = wall_hit
    row["forbidden_hit"] = forbidden_hit
    row["floor_exit"] = floor_exit
    row["min_forbidden_clearance_m"] = min(float(row.get("min_forbidden_clearance_m", 99.0)), min_haz_cl)
    row["contact_check_source"] = "native_rapier_event"
    return row


def classify_revised_contacts(
    world: WorldRepresentation,
    row: dict[str, Any],
    orig_nom_row: dict[str, Any],
    *,
    wall_policy: str = DEFAULT_WALL_POLICY,
) -> dict[str, Any]:
    """Apply identical entity-ID contact semantics to revised trajectories.

    Preserves native Rapier events bit-for-bit when the path is unshifted; otherwise uses
    continuous swept segment-to-OBB clearance and physical floor bounds check.
    """
    p_rev = np.asarray(row.get("actor_path", []), dtype=np.float64)
    p_nom = resample_path(orig_nom_row.get("actor_path", []), len(p_rev)) if len(p_rev) > 0 else np.zeros((0, 3))
    max_shift = float(np.max(np.linalg.norm(p_rev - p_nom, axis=1))) if len(p_rev) > 0 else 0.0

    if max_shift < 1e-6:
        row["contact_events"] = copy.deepcopy(orig_nom_row.get("contact_events", []))
        row["obstacle_hit"] = bool(orig_nom_row.get("obstacle_hit", False))
        row["wall_hit"] = bool(orig_nom_row.get("wall_hit", False))
        row["forbidden_hit"] = bool(orig_nom_row.get("forbidden_hit", False))
        row["floor_exit"] = bool(orig_nom_row.get("floor_exit", False))
        row["min_forbidden_clearance_m"] = float(orig_nom_row.get("min_forbidden_clearance_m", 99.0))
        row["contact_check_source"] = orig_nom_row.get("contact_check_source", "native_rapier_event")
        row["end_rot"] = orig_nom_row.get("end_rot")
        row["orientation_known"] = orig_nom_row.get("end_rot") is not None
        return row

    row["end_rot"] = None
    row["orientation_known"] = False

    actor = get_actor_entity(world)
    actor_r = max(float(actor.size[0]), float(actor.size[2])) * 0.5
    secs = float(world.global_properties.get("seconds", EpistemicValue(2.4)).value)
    statics = [e for e in world.entities.values() if not e.dynamic and e.kind not in ("goal_zone", "hazard_zone")]
    fb = get_floor_bounds(world)

    first_hit: dict[str, dict[str, Any]] = {}
    n_pts = len(p_rev)
    floor_exit = False
    floor_exit_time = None
    for idx in range(n_pts):
        px, py, pz = float(p_rev[idx, 0]), float(p_rev[idx, 1]), float(p_rev[idx, 2])
        t_s = secs * idx / max(1, n_pts - 1)
        if not floor_exit:
            if (
                py < -0.12
                or px < fb["min_x"] - actor_r * 0.25
                or px > fb["max_x"] + actor_r * 0.25
                or pz < fb["min_z"] - actor_r * 0.25
                or pz > fb["max_z"] + actor_r * 0.25
            ):
                floor_exit = True
                floor_exit_time = round(t_s, 4)
        if idx == 0:
            continue
        x0, z0 = float(p_rev[idx - 1, 0]), float(p_rev[idx - 1, 2])
        t_prev = secs * (idx - 1) / max(1, n_pts - 1)
        for st in statics:
            if st.entity_id in first_hit:
                continue
            hit, _, t_hit = _sweep_segment_to_obb_xz(
                x0, z0, px, pz,
                float(st.pose[0]), float(st.pose[2]),
                float(st.size[0]) * 0.5, float(st.size[2]) * 0.5,
                float(st.pose[4]), actor_r,
            )
            if hit:
                t_ev = t_prev + (t_s - t_prev) * (t_hit if t_hit is not None else 1.0)
                first_hit[st.entity_id] = {
                    "entity_id": st.entity_id,
                    "label": st.name,
                    "category": _entity_contact_category(st),
                    "time_s": round(t_ev, 4),
                    "tick": None,
                    "speed_mps": None,
                    "source": "approx_shifted_obb",
                }

    events = sorted(first_hit.values(), key=lambda ev: (ev["time_s"], ev["entity_id"]))
    haz_events, min_haz_cl = _sweep_hazard_events(world, row.get("actor_path", []), None, source="approx_shifted_segment")
    events.extend(haz_events)
    if floor_exit:
        events.append({
            "entity_id": "floor_slab",
            "label": "Floor edge",
            "category": "floor_exit",
            "time_s": floor_exit_time or 0.0,
            "tick": None,
            "speed_mps": None,
            "source": "approx_shifted_floor",
        })
    events.sort(key=lambda ev: (ev["time_s"], ev["entity_id"]))

    obs_events = [c for c in events if c["category"] == "obstacle"]
    wall_events = [c for c in events if c["category"] == "rebound_wall"]
    haz_only = [c for c in events if c["category"] == "hazard"]

    wall_hit = len(wall_events) > 0
    obstacle_hit = len(obs_events) > 0 or (wall_policy == "forbid_walls" and wall_hit)
    forbidden_hit = len(haz_only) > 0

    row["contact_events"] = events
    row["obstacle_hit"] = obstacle_hit
    row["wall_hit"] = wall_hit
    row["forbidden_hit"] = forbidden_hit
    row["floor_exit"] = floor_exit
    row["min_forbidden_clearance_m"] = min_haz_cl
    row["contact_check_source"] = "approx_shifted_obb"
    return row


# ---------------------------------------------------------------------------
# Portable Rigid-Body Scene Import / Validation / WorldRepresentation Bridge
# ---------------------------------------------------------------------------

def _normalize_aiworld_from_js(data: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(data)
    for e in out.get("entities", []):
        for _, ev in e.get("properties", {}).items():
            ev["value"] = _to_float_tree(ev.get("value"))
            ev["uncertainty"] = float(ev.get("uncertainty", 0.0))
    for _, ev in out.get("global_properties", {}).items():
        ev["value"] = _to_float_tree(ev.get("value"))
        ev["uncertainty"] = float(ev.get("uncertainty", 0.0))
    for m in out.get("physical_memory", []):
        m["inferred_params"] = _to_float_tree(m.get("inferred_params", {}))
        m["latent_context"] = _to_float_tree(m.get("latent_context", []))
        m["confidence"] = float(m.get("confidence", 0.0))
    for o in out.get("observations", []):
        o["action"] = _to_float_tree(o.get("action", []))
        o["timestamps"] = _to_float_tree(o.get("timestamps", []))
        o["actor_path"] = _to_float_tree(o.get("actor_path", []))
        o["end_pos"] = _to_float_tree(o.get("end_pos", []))
        o["noise_std_m"] = float(o.get("noise_std_m", 0.004))
        if o.get("obs_layout") is not None:
            o["obs_layout"] = _to_float_tree(o["obs_layout"])
    return out


def scene_dict_to_world(data: dict[str, Any]) -> WorldRepresentation:
    """Validate and construct a canonical WorldRepresentation from portable rigid-body scene JSON."""
    if not isinstance(data, dict):
        raise ValueError("Scene JSON must be an object.")
    schema = data.get("schema_version")
    if schema == WorldRepresentation.SCHEMA_VERSION:
        w = WorldRepresentation.from_dict(_normalize_aiworld_from_js(data))
        get_actor_entity(w)
        get_goal_entity(w)
        secs = float(w.global_properties.get("seconds", EpistemicValue(2.4)).value)
        # Validate every reopened observation clock & action identically to live uploads!
        for obs in w.observations:
            _vec(obs.action, 3, -25.0, 25.0, f"observations[{obs.obs_id}].action")
            clean_path, clean_ts = validate_observation_clock(obs.actor_path, obs.timestamps, horizon_seconds=secs)
            obs.actor_path = clean_path
            obs.timestamps = clean_ts
        for b in w.branches.values():
            b.verification_status = "unverified"
            b.cached_futures_digest = None
            b.selected_action_id = None
        return w

    if schema != "afterimage_rigid_scene_v1":
        raise ValueError(
            "Unsupported file format. Import an 'afterimage_rigid_scene_v1' JSON scene or saved 'afterimage_aiworld_v2' (.aiworld) file."
        )

    title = str(data.get("title", "Imported Rigid-Body Scene"))[:96]
    domain = str(data.get("domain", "rigid_tabletop"))
    gravity = _num(data.get("gravity", 9.81), 0.5, 40.0, "gravity")
    seconds = _num(data.get("seconds", 2.4), 0.5, 8.0, "seconds")
    floor = data.get("floor", {})
    floor_fric = _num(floor.get("friction", 0.22), 0.01, 1.5, "floor.friction")
    floor_bounce = _num(floor.get("bounce", 0.15), 0.0, 0.98, "floor.bounce")
    floor_slope = _num(floor.get("slope_deg", 0.0), -45.0, 45.0, "floor.slope_deg")
    floor_size = _vec(floor.get("size_xz", [12.0, 8.0]), 2, 1.0, 60.0, "floor.size_xz")
    floor_center = _vec(floor.get("center_xz", [3.0, 0.0]), 2, -50.0, 50.0, "floor.center_xz")

    actor_raw = data.get("actor")
    if not isinstance(actor_raw, dict):
        raise ValueError("Scene requires an 'actor' object with pos, size, kind, mass.")
    a_kind = str(actor_raw.get("kind", "Box"))
    a_pos = _vec(actor_raw.get("pos", [0.0, 0.16, 0.0]), 3, -50.0, 50.0, "actor.pos")
    a_size = _vec(actor_raw.get("size", [0.36, 0.30, 0.36]), 3, 0.02, 5.0, "actor.size")
    a_mass = _num(actor_raw.get("mass", 1.0), 0.05, 50.0, "actor.mass")
    a_fric = _num(actor_raw.get("friction", floor_fric), 0.01, 1.5, "actor.friction")
    a_bounce = _num(actor_raw.get("bounce", 0.38), 0.0, 0.98, "actor.bounce")
    a_drag = _num(actor_raw.get("drag", 0.04), 0.0, 2.0, "actor.drag")

    goal_raw = data.get("goal")
    if not isinstance(goal_raw, dict):
        raise ValueError("Scene requires a 'goal' object with target_xz and radius_m.")
    g_xz = _vec(goal_raw.get("target_xz", [4.8, 0.0]), 2, -50.0, 50.0, "goal.target_xz")
    g_rad = _num(goal_raw.get("radius_m", 0.55), 0.08, 3.0, "goal.radius_m")
    g_he = _vec(goal_raw.get("half_extents_xz", [g_rad, g_rad]), 2, 0.06, 5.0, "goal.half_extents_xz")
    g_pred = str(goal_raw.get("predicate", DEFAULT_GOAL_PREDICATE))
    if g_pred not in SUPPORTED_GOAL_PREDICATES:
        raise ValueError(f"Unsupported goal.predicate '{g_pred}'; expected one of {SUPPORTED_GOAL_PREDICATES}.")
    g_is_vessel = bool(goal_raw.get("is_vessel", g_pred == "contain_in_vessel"))
    g_prox_acc = bool(goal_raw.get("proximity_override_accepted", False))
    g_label = str(goal_raw.get("label", "Target Zone"))[:64]

    if "launch_yaw_deg" in data:
        yaw_rad = math.radians(_num(data["launch_yaw_deg"], -180.0, 180.0, "launch_yaw_deg"))
    else:
        dx, dz = g_xz[0] - a_pos[0], g_xz[1] - a_pos[2]
        yaw_rad = math.atan2(dz, dx) if math.hypot(dx, dz) > 0.25 else 0.0

    entities: list[EntityState] = [
        EntityState(
            entity_id="actor_01",
            name=str(actor_raw.get("name", "Actor"))[:48],
            kind=a_kind,
            dynamic=True,
            pose=[a_pos[0], a_pos[1], a_pos[2], 0.0, 0.0, 0.0],
            size=a_size,
            properties={
                "mass_kg": EpistemicValue(a_mass, "known", 0.0, "imported_scene"),
                "friction": EpistemicValue(a_fric, "assumed", 0.08, "imported_scene"),
                "bounce": EpistemicValue(a_bounce, "assumed", 0.08, "imported_scene"),
                "drag": EpistemicValue(a_drag, "assumed", 0.03, "imported_scene"),
            },
            tags=["primary_actor", a_kind.lower()],
        ),
        EntityState(
            entity_id="goal_01",
            name=g_label,
            kind="goal_zone",
            dynamic=False,
            pose=[g_xz[0], 0.02, g_xz[1], 0.0, 0.0, 0.0],
            size=[g_he[0] * 2.0, 0.04, g_he[1] * 2.0],
            properties={
                "radius_m": EpistemicValue(g_rad, "known", 0.0, "user_objective"),
                "half_extents_xz": EpistemicValue(g_he, "known", 0.0, "user_objective"),
                "predicate": EpistemicValue(g_pred, "known", 0.0, "user_objective"),
                "is_vessel": EpistemicValue(g_is_vessel, "known", 0.0, "imported_scene"),
                "proximity_override_accepted": EpistemicValue(g_prox_acc, "known", 0.0, "user_objective"),
            },
            tags=["goal", "target"],
        ),
    ]

    obstacles = data.get("obstacles", [])
    if not isinstance(obstacles, list) or len(obstacles) > 256:
        raise ValueError("obstacles must be a list of at most 256 static bodies.")
    seen_ids = {"actor_01", "goal_01"}
    for idx, obs in enumerate(obstacles):
        o_pos = _vec(obs["pos"], 3, -50.0, 50.0, f"obstacles[{idx}].pos")
        o_size = _vec(obs["size"], 3, 0.02, 40.0, f"obstacles[{idx}].size")
        o_rot = _vec(obs.get("rot", [0.0, 0.0, 0.0]), 3, -180.0, 180.0, f"obstacles[{idx}].rot")
        role = str(obs.get("role", "obstacle"))
        eid = str(obs.get("id", f"obs_{idx + 1:02d}"))[:32]
        if eid in seen_ids:
            raise ValueError(f"Duplicate entity id '{eid}' in imported scene.")
        seen_ids.add(eid)
        entities.append(
            EntityState(
                entity_id=eid,
                name=str(obs.get("name", f"Obstacle {idx + 1}"))[:48],
                kind=str(obs.get("kind", "Box")),
                dynamic=False,
                pose=[o_pos[0], o_pos[1], o_pos[2], o_rot[0], o_rot[1], o_rot[2]],
                size=o_size,
                properties={
                    "friction": EpistemicValue(_num(obs.get("friction", 0.25), 0.01, 1.5), "assumed", 0.1, "imported_scene"),
                    "bounce": EpistemicValue(_num(obs.get("bounce", 0.60), 0.0, 0.98), "assumed", 0.1, "imported_scene"),
                },
                tags=["static", role],
            )
        )

    hazards = data.get("hazards", [])
    if not isinstance(hazards, list) or len(hazards) > 64:
        raise ValueError("hazards must be a list of at most 64 forbidden/fragile zones.")
    for idx, hz in enumerate(hazards):
        cx = _num(hz["cx"], -50.0, 50.0, f"hazards[{idx}].cx")
        cz = _num(hz["cz"], -50.0, 50.0, f"hazards[{idx}].cz")
        hx = _num(hz.get("hx", 0.34), 0.04, 10.0, f"hazards[{idx}].hx")
        hz_dim = _num(hz.get("hz", 0.34), 0.04, 10.0, f"hazards[{idx}].hz")
        eid = str(hz.get("id", f"haz_{idx + 1:02d}"))[:32]
        if eid in seen_ids:
            raise ValueError(f"Duplicate entity id '{eid}' in imported scene.")
        seen_ids.add(eid)
        entities.append(
            EntityState(
                entity_id=eid,
                name=str(hz.get("name", f"Hazard {idx + 1}"))[:48],
                kind="hazard_zone",
                dynamic=False,
                pose=[cx, 0.22, cz, 0.0, 0.0, 0.0],
                size=[hx * 2.0, 0.44, hz_dim * 2.0],
                properties={"hx": EpistemicValue(hx, "known", 0.0), "hz": EpistemicValue(hz_dim, "known", 0.0)},
                tags=["hazard", "forbidden"],
            )
        )

    unsupported = data.get("unsupported_features", [])
    simplifications = data.get("simplifications", [])
    if not isinstance(simplifications, list):
        simplifications = [str(simplifications)]
    provenance = data.get("source_provenance")
    ref_anom = str(data.get("reference_anomaly", data.get("default_anomaly", "none")))
    global_props = {
        "gravity": EpistemicValue(gravity, "known", 0.0, "imported_scene"),
        "seconds": EpistemicValue(seconds, "known", 0.0, "imported_scene"),
        "floor_friction": EpistemicValue(floor_fric, "assumed", 0.12, "imported_scene"),
        "floor_bounce": EpistemicValue(floor_bounce, "assumed", 0.08, "imported_scene"),
        "floor_slope_deg": EpistemicValue(floor_slope, "known", 0.0, "imported_scene"),
        "floor_size_xz": EpistemicValue(floor_size, "known", 0.0, "imported_scene"),
        "floor_center_xz": EpistemicValue(floor_center, "known", 0.0, "imported_scene"),
        "canonical_yaw_rad": EpistemicValue(float(yaw_rad), "known", 0.0, "canonical_frame"),
        "unsupported_features": EpistemicValue(list(unsupported), "known", 0.0, "imported_scene"),
        "scene_simplifications": EpistemicValue([str(s) for s in simplifications], "known", 0.0, "imported_scene"),
        "source_provenance": EpistemicValue(_to_float_tree(copy.deepcopy(provenance)) if isinstance(provenance, dict) else {}, "known", 0.0, "imported_scene"),
        "reference_anomaly": EpistemicValue(ref_anom, "known", 0.0, "reference_harness"),
    }

    return WorldRepresentation(
        world_id=str(data.get("scene_id", f"scene_{uuid4().hex[:8]}")),
        title=title,
        domain=domain,
        entities=entities,
        global_properties=global_props,
    )


def world_to_portable_scene(
    world: WorldRepresentation,
    *,
    include_goal: bool = True,
    lossless: bool = False,
) -> dict[str, Any]:
    """Export portable rigid-body scene JSON. When lossless=True, preserves exact unrounded floats for cache keys."""
    actor = get_actor_entity(world)
    gs = get_goal_spec(world)

    def _f(v: float, nd: int) -> float:
        return float(v) if lossless else round(float(v), nd)

    obstacles = []
    hazards = []
    for eid in sorted(world.entities):
        e = world.entities[eid]
        if e.dynamic or e.kind == "goal_zone":
            continue
        if e.kind == "hazard_zone":
            hazards.append({
                "id": e.entity_id,
                "name": e.name,
                "cx": _f(e.pose[0], 4),
                "cz": _f(e.pose[2], 4),
                "hx": _f(e.size[0] * 0.5, 4),
                "hz": _f(e.size[2] * 0.5, 4),
            })
        else:
            role = "wall" if "wall" in e.tags else "obstacle"
            obstacles.append({
                "id": e.entity_id,
                "name": e.name,
                "kind": e.kind,
                "role": role,
                "pos": [_f(x, 4) for x in e.pose[:3]],
                "size": [_f(x, 4) for x in e.size],
                "rot": [_f(x, 3) for x in e.pose[3:]],
                "friction": _f(e.properties.get("friction", EpistemicValue(0.25)).value, 3),
                "bounce": _f(e.properties.get("bounce", EpistemicValue(0.60)).value, 3),
            })
    yaw_rad = float(world.global_properties.get("canonical_yaw_rad", EpistemicValue(0.0)).value)
    ref_anom = str(world.global_properties.get("reference_anomaly", EpistemicValue("none")).value)
    simpls = list(world.global_properties.get("scene_simplifications", EpistemicValue([])).value or [])
    prov = dict(world.global_properties.get("source_provenance", EpistemicValue({})).value or {})
    out: dict[str, Any] = {
        "schema_version": "afterimage_rigid_scene_v1",
        "scene_id": world.world_id,
        "title": world.title,
        "domain": world.domain,
        "gravity": float(world.global_properties["gravity"].value),
        "seconds": float(world.global_properties["seconds"].value),
        "launch_yaw_deg": float(math.degrees(yaw_rad)) if lossless else round(math.degrees(yaw_rad), 3),
        "floor": {
            "friction": float(world.global_properties["floor_friction"].value),
            "bounce": float(world.global_properties["floor_bounce"].value),
            "slope_deg": float(world.global_properties.get("floor_slope_deg", EpistemicValue(0.0)).value),
            "size_xz": [float(x) for x in world.global_properties["floor_size_xz"].value],
            "center_xz": [float(x) for x in world.global_properties["floor_center_xz"].value],
        },
        "actor": {
            "name": actor.name,
            "kind": actor.kind,
            "pos": [_f(x, 4) for x in actor.pose[:3]],
            "size": [_f(x, 4) for x in actor.size],
            "mass": float(actor.properties["mass_kg"].value),
            "friction": float(actor.properties["friction"].value),
            "bounce": float(actor.properties["bounce"].value),
            "drag": float(actor.properties["drag"].value),
        },
        "obstacles": obstacles,
        "hazards": hazards,
        "unsupported_features": list(world.global_properties.get("unsupported_features", EpistemicValue([])).value),
        "simplifications": simpls,
        "source_provenance": prov,
        "reference_anomaly": ref_anom,
    }
    if include_goal:
        out["goal"] = {
            "target_xz": list(gs["target_xz_exact"]) if lossless else list(gs["target_xz"]),
            "radius_m": float(gs["radius_m"]),
            "half_extents_xz": list(gs["half_extents_xz_exact"]) if lossless else list(gs["half_extents_xz"]),
            "predicate": gs["predicate"],
            "is_vessel": gs["is_vessel"],
            "proximity_override_accepted": gs["proximity_override_accepted"],
            "label": gs["label"],
        }
    return out


def world_to_rapier_spec(
    world: WorldRepresentation,
    *,
    hidden_mechanism: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build native Rapier spec with physical floor slab & equal-resolution all_hazards."""
    actor = get_actor_entity(world)
    items: list[dict[str, Any]] = [
        {
            "name": _entity_token(actor.entity_id),
            "kind": actor.kind if actor.kind in SUPPORTED_ACTOR_KINDS else "Box",
            "pos": [float(x) for x in actor.pose[:3]],
            "size": [float(x) for x in actor.size],
            "rot": [float(x) for x in actor.pose[3:]],
            "dynamic": True,
            "mass": float(actor.properties.get("mass_kg", EpistemicValue(1.0)).value),
            "friction": float(actor.properties.get("friction", EpistemicValue(0.22)).value),
            "bounce": float(actor.properties.get("bounce", EpistemicValue(0.38)).value),
            "drag": float(actor.properties.get("drag", EpistemicValue(0.04)).value),
        }
    ]
    hazards: list[dict[str, Any]] = []
    for eid in sorted(world.entities):
        e = world.entities[eid]
        if e.entity_id == actor.entity_id or e.kind == "goal_zone":
            continue
        if e.kind == "hazard_zone":
            hazards.append({
                "entity_id": e.entity_id,
                "label": e.name,
                "cx": float(e.pose[0]),
                "cz": float(e.pose[2]),
                "hx": float(e.size[0] * 0.5),
                "hz": float(e.size[2] * 0.5),
            })
        else:
            items.append({
                "name": _entity_token(e.entity_id),
                "kind": e.kind if e.kind in SUPPORTED_ACTOR_KINDS else "Box",
                "pos": [float(x) for x in e.pose[:3]],
                "size": [float(x) for x in e.size],
                "rot": [float(x) for x in e.pose[3:]],
                "dynamic": False,
                "friction": float(e.properties.get("friction", EpistemicValue(0.25)).value),
                "bounce": float(e.properties.get("bounce", EpistemicValue(0.60)).value),
            })
    fb = get_floor_bounds(world)
    spec: dict[str, Any] = {
        "domain": "tabletop",
        "gravity": float(world.global_properties["gravity"].value),
        "floor_friction": float(world.global_properties["floor_friction"].value),
        "floor_bounce": float(world.global_properties["floor_bounce"].value),
        "floor_size_xz": list(fb["size_xz"]),
        "floor_center_xz": list(fb["center_xz"]),
        "friction_scale": 1.0,
        "bounce_scale": 1.0,
        "drag_add": 0.0,
        "mass_scale": 1.0,
        "global_accel": [0.0, 0.0, 0.0],
        "seconds": float(world.global_properties["seconds"].value),
        "actor_index": 0,
        "items": items,
        "forbidden_zone": hazards[0] if hazards else None,
        "all_hazards": hazards,
    }
    if hidden_mechanism:
        spec["hidden_mechanism"] = copy.deepcopy(hidden_mechanism)
    return spec


def world_to_canonical_public_spec(world: WorldRepresentation, frame: CanonicalTabletopFrame) -> dict[str, Any]:
    """Build strictly public-only tabletop spec transformed into the canonical v6 actor frame."""
    actor = get_actor_entity(world)
    items: list[dict[str, Any]] = [
        {
            "name": "ActorObj",
            "kind": actor.kind if actor.kind in ("Box", "Cylinder") else "Box",
            "pos": frame.to_local_pt(actor.pose[:3]),
            "size": [float(x) for x in actor.size],
            "dynamic": True,
            "mass": float(actor.properties.get("mass_kg", EpistemicValue(1.0)).value),
            "friction": float(actor.properties.get("friction", EpistemicValue(0.22)).value),
            "bounce": float(actor.properties.get("bounce", EpistemicValue(0.38)).value),
            "drag": float(actor.properties.get("drag", EpistemicValue(0.04)).value),
        }
    ]
    obs_list = []
    wall_list = []
    haz_list = []
    for eid in sorted(world.entities):
        e = world.entities[eid]
        if e.entity_id == actor.entity_id or e.kind == "goal_zone":
            continue
        if e.kind == "hazard_zone":
            lp = frame.to_local_pt(e.pose[:3])
            haz_list.append({"cx": lp[0], "cz": lp[2], "hx": float(e.size[0] * 0.5), "hz": float(e.size[2] * 0.5)})
        else:
            lp = frame.to_local_pt(e.pose[:3])
            entry = {
                "name": e.name,
                "kind": e.kind,
                "pos": lp,
                "size": [float(x) for x in e.size],
                "dynamic": False,
                "friction": float(e.properties.get("friction", EpistemicValue(0.25)).value),
                "bounce": float(e.properties.get("bounce", EpistemicValue(0.60)).value),
            }
            if "wall" in e.tags:
                wall_list.append(entry)
            else:
                obs_list.append(entry)
    obs_list.sort(key=lambda it: math.hypot(it["pos"][0], it["pos"][2]))
    items.extend(obs_list)
    items.extend(wall_list)
    return {
        "domain": "tabletop",
        "gravity": float(world.global_properties["gravity"].value),
        "floor_friction": float(world.global_properties["floor_friction"].value),
        "floor_bounce": float(world.global_properties["floor_bounce"].value),
        "seconds": float(world.global_properties["seconds"].value),
        "actor_index": 0,
        "items": items,
        "forbidden_zone": haz_list[0] if haz_list else None,
    }


def _workspace_speed_scale(world: WorldRepresentation) -> float:
    """Scale launch velocity fan smoothly for compact imported tabletops (<10 m) without changing 10 m scenes."""
    fsize = world.global_properties.get("floor_size_xz")
    floor_x = float(fsize.value[0]) if (fsize is not None and isinstance(fsize.value, list) and len(fsize.value) >= 1) else 10.0
    if floor_x >= 9.5:
        return 1.0
    return math.sqrt(max(2.0, min(10.0, floor_x)) / 10.0)


def generate_workspace_candidates(world: WorldRepresentation, n: int = 128) -> tuple[list[str], list[list[float]]]:
    """Generate 128 diverse horizontal launch commands in WORLD frame without peeking at goal/truth."""
    frame = compute_canonical_frame(world)
    scale_v = _workspace_speed_scale(world)
    seed = int(_canon_hash({"id": world.world_id, "yaw": round(frame.yaw_rad, 3)})[:8], 16)
    rng = np.random.default_rng(seed)
    local_cmds: list[list[float]] = []
    vxs = np.linspace(2.2 * scale_v, 6.8 * scale_v, 16)
    vzs = np.linspace(-2.6 * scale_v, 2.6 * scale_v, 8)
    for vx in vxs:
        for vz in vzs:
            jx = float(rng.uniform(-0.05, 0.05)) * scale_v
            jz = float(rng.uniform(-0.05, 0.05)) * scale_v
            local_cmds.append([round(float(vx + jx), 3), 0.0, round(float(vz + jz), 3)])
    local_cmds = local_cmds[:n]
    world_cmds = [[round(c, 3) for c in frame.to_world_vec(v)] for v in local_cmds]
    ids = [f"A{i:03d}" for i in range(len(world_cmds))]
    return ids, world_cmds


# ---------------------------------------------------------------------------
# Built-in Starter Compatible Scenes (Zero Hardcoded Solutions!)
# ---------------------------------------------------------------------------

def get_starter_scenes() -> dict[str, dict[str, Any]]:
    return {
        "corridor_split": {
            "schema_version": "afterimage_rigid_scene_v1",
            "scene_id": "corridor_split",
            "title": "Corridor Tabletop (Split-Lane)",
            "domain": "rigid_tabletop",
            "gravity": 9.81,
            "seconds": 2.4,
            "launch_yaw_deg": 0.0,
            "floor": {"friction": 0.21, "bounce": 0.15, "slope_deg": 0.0, "size_xz": [10.0, 6.8], "center_xz": [3.0, 0.0]},
            "actor": {"name": "Slider Box", "kind": "Box", "pos": [0.0, 0.16, 0.0], "size": [0.36, 0.30, 0.36], "mass": 1.0, "friction": 0.21, "bounce": 0.38, "drag": 0.04},
            "goal": {"target_xz": [4.35, 1.45], "radius_m": 0.55, "label": "Upper Dock"},
            "obstacles": [
                {"id": "obs_01", "name": "Center Pillar", "kind": "Box", "role": "obstacle", "pos": [2.10, 0.35, 0.05], "size": [0.42, 0.70, 0.64], "friction": 0.25, "bounce": 0.55},
                {"id": "wall_01", "name": "South Bank Wall", "kind": "Box", "role": "wall", "pos": [2.75, 0.40, -2.25], "size": [5.4, 0.80, 0.25], "friction": 0.22, "bounce": 0.70},
                {"id": "wall_02", "name": "North Bank Wall", "kind": "Box", "role": "wall", "pos": [2.75, 0.40, 2.65], "size": [5.4, 0.80, 0.25], "friction": 0.22, "bounce": 0.70},
            ],
            "hazards": [
                {"id": "haz_01", "name": "Fragile Sensor", "cx": 3.05, "cz": -1.52, "hx": 0.34, "hz": 0.34},
            ],
            "default_anomaly": "rough_patch",
        },
        "rotated_workshop": {
            "schema_version": "afterimage_rigid_scene_v1",
            "scene_id": "rotated_workshop",
            "title": "Rotated Workshop Bay (+32° Offset Frame)",
            "domain": "rigid_tabletop",
            "gravity": 9.81,
            "seconds": 2.4,
            "launch_yaw_deg": 32.0,
            "floor": {"friction": 0.22, "bounce": 0.15, "slope_deg": 0.0, "size_xz": [11.0, 9.0], "center_xz": [7.5, -1.2]},
            "actor": {"name": "Alloy Puck", "kind": "Cylinder", "pos": [5.2, 0.16, -2.6], "size": [0.36, 0.30, 0.36], "mass": 1.05, "friction": 0.22, "bounce": 0.38, "drag": 0.04},
            "goal": {"target_xz": [8.15, 0.85], "radius_m": 0.58, "label": "Inspection Pad"},
            "obstacles": [
                {"id": "obs_01", "name": "Tool Column", "kind": "Box", "role": "obstacle", "pos": [7.0, 0.35, -1.42], "size": [0.42, 0.70, 0.62], "rot": [0.0, 32.0, 0.0], "friction": 0.25, "bounce": 0.55},
                {"id": "wall_01", "name": "Guide Rail", "kind": "Box", "role": "wall", "pos": [8.65, 0.40, -3.12], "size": [5.2, 0.80, 0.25], "rot": [0.0, 32.0, 0.0], "friction": 0.22, "bounce": 0.70},
            ],
            "hazards": [
                {"id": "haz_01", "name": "Glass Rack", "cx": 8.55, "cz": -2.25, "hx": 0.34, "hz": 0.34},
            ],
            "default_anomaly": "crosswind_pos",
        },
        "open_gallery": {
            "schema_version": "afterimage_rigid_scene_v1",
            "scene_id": "open_gallery",
            "title": "Open Multi-Obstacle Floor",
            "domain": "rigid_tabletop",
            "gravity": 9.81,
            "seconds": 2.4,
            "launch_yaw_deg": 0.0,
            "floor": {"friction": 0.20, "bounce": 0.15, "slope_deg": 0.0, "size_xz": [10.0, 7.0], "center_xz": [3.0, 0.0]},
            "actor": {"name": "Cargo Crate", "kind": "Box", "pos": [0.0, 0.16, 0.0], "size": [0.36, 0.30, 0.36], "mass": 0.95, "friction": 0.20, "bounce": 0.38, "drag": 0.04},
            "goal": {"target_xz": [4.40, 1.35], "radius_m": 0.55, "label": "Drop Zone"},
            "obstacles": [
                {"id": "obs_01", "name": "Mid Bollard", "kind": "Box", "role": "obstacle", "pos": [2.05, 0.35, -0.10], "size": [0.40, 0.70, 0.58], "friction": 0.25, "bounce": 0.55},
                {"id": "obs_02", "name": "Far Divider", "kind": "Box", "role": "obstacle", "pos": [3.45, 0.35, -0.55], "size": [0.38, 0.70, 0.55], "friction": 0.25, "bounce": 0.55},
                {"id": "wall_01", "name": "Lower Bumper", "kind": "Box", "role": "wall", "pos": [2.70, 0.40, -2.25], "size": [5.2, 0.80, 0.25], "friction": 0.22, "bounce": 0.70},
            ],
            "hazards": [
                {"id": "haz_01", "name": "Keep-Out Pad", "cx": 2.95, "cz": -1.55, "hx": 0.34, "hz": 0.34},
            ],
            "default_anomaly": "crosswind_neg",
        },
        "unsupported_slope": {
            "schema_version": "afterimage_rigid_scene_v1",
            "scene_id": "unsupported_slope",
            "title": "Unsupported Sloped / Heavy Ramp (Abstention Demo)",
            "domain": "rigid_tabletop",
            "gravity": 9.81,
            "seconds": 2.4,
            "launch_yaw_deg": 0.0,
            "floor": {"friction": 0.22, "bounce": 0.15, "slope_deg": 18.0, "size_xz": [10.0, 6.8], "center_xz": [3.0, 0.0]},
            "actor": {"name": "Heavy Block", "kind": "Box", "pos": [0.0, 0.16, 0.0], "size": [0.36, 0.30, 0.36], "mass": 12.0, "friction": 0.22, "bounce": 0.38, "drag": 0.04},
            "goal": {"target_xz": [4.2, 0.8], "radius_m": 0.55, "label": "Lower Pad"},
            "obstacles": [
                {"id": "obs_01", "name": "Ramp Post", "kind": "Box", "role": "obstacle", "pos": [2.0, 0.35, 0.0], "size": [0.40, 0.70, 0.60], "friction": 0.25, "bounce": 0.55},
            ],
            "hazards": [],
            "unsupported_features": ["sloped_floor_18deg"],
            "default_anomaly": "none",
        },
    }


def build_hidden_reference_mechanism(world: WorldRepresentation, anomaly_kind: str) -> dict[str, Any] | None:
    """Construct optional synthetic hidden physics anomaly in WORLD coordinates for testing the learning loop."""
    if not anomaly_kind or anomaly_kind == "none":
        return None
    frame = compute_canonical_frame(world)
    fsize = world.global_properties.get("floor_size_xz")
    floor_x = float(fsize.value[0]) if (fsize is not None and isinstance(fsize.value, list) and len(fsize.value) >= 1) else 10.0
    span_s = 1.0 if floor_x >= 6.0 else max(0.30, floor_x / 8.0)
    if abs(frame.yaw_rad) < 1e-3:
        box = [
            round(frame.origin_x + 1.05 * span_s, 3),
            round(frame.origin_x + 3.45 * span_s, 3),
            round(frame.origin_z + 0.45 * span_s, 3),
            round(frame.origin_z + 2.50 * span_s, 3),
        ]
    else:
        center_w = frame.to_world_pt([2.25 * span_s, 0.0, 1.45 * span_s])
        box = [
            round(center_w[0] - 1.15 * span_s, 3),
            round(center_w[0] + 1.15 * span_s, 3),
            round(center_w[2] - 1.05 * span_s, 3),
            round(center_w[2] + 1.05 * span_s, 3),
        ]
    if anomaly_kind == "rough_patch":
        return {"kind": "localized_rough_strip", "box": box, "extra_decel": 3.15}
    if anomaly_kind == "crosswind_pos":
        acc_w = frame.to_world_vec([0.0, 0.0, 2.65])
        return {"kind": "localized_crosswind_zone", "box": box, "accel": [round(a, 3) for a in acc_w]}
    if anomaly_kind == "crosswind_neg":
        acc_w = frame.to_world_vec([0.0, 0.0, -2.65])
        return {"kind": "localized_crosswind_zone", "box": box, "accel": [round(a, 3) for a in acc_w]}
    if anomaly_kind in ("unseen_bumper", "extreme_drag"):
        # High-magnitude drag strip (OOD failure test; does NOT pretend to be a discrete obstacle!)
        return {"kind": "localized_rough_strip", "box": box, "extra_decel": 14.0}
    raise ValueError(f"Unknown anomaly_kind '{anomaly_kind}'")


# ---------------------------------------------------------------------------
# Frozen v6 dense_small Revision Backend (Warm Singleton + Canonical Adapter)
# ---------------------------------------------------------------------------

class V6DenseSmallRevisionBackend:
    """Frozen v6 dense_small (0.47M) neural revision backend with canonical frame adapter."""

    backend_id = "neural_v6"

    def __init__(self, checkpoint_path: Path = DEFAULT_V6_CHECKPOINT) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self._model: CrossedRevisionModelV6 | None = None
        self._device_name = "cpu"
        self._checkpoint_sha256 = "MISSING"
        self._status = "unloaded"
        self.forward_calls = 0

    def checkpoint_sha256(self) -> str:
        if self._model is not None:
            return self._checkpoint_sha256
        if not self.checkpoint_path.exists():
            return "MISSING"
        return hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()[:16]

    def inspect(self) -> dict[str, Any]:
        if self._model is not None:
            return {
                "status": self._status,
                "device": self._device_name,
                "checkpoint_sha256": self._checkpoint_sha256,
                "checkpoint_name": self.checkpoint_path.name,
                "arch": "CrossedRevisionModelV6(dense_small, 0.47M, domain_norm=True)",
            }
        if not self.checkpoint_path.exists():
            return {
                "status": "missing_weights",
                "device": "none",
                "checkpoint_sha256": "MISSING",
                "checkpoint_name": self.checkpoint_path.name,
                "arch": "CrossedRevisionModelV6(dense_small, 0.47M, domain_norm=True)",
            }
        return {
            "status": "ready_on_disk",
            "device": "pending",
            "checkpoint_sha256": self.checkpoint_sha256(),
            "checkpoint_name": self.checkpoint_path.name,
            "arch": "CrossedRevisionModelV6(dense_small, 0.47M, domain_norm=True)",
        }

    def _ensure_loaded(self) -> tuple[CrossedRevisionModelV6 | None, Any]:
        if self._model is not None:
            import torch
            return self._model, torch.device(self._device_name)
        if not self.checkpoint_path.exists():
            self._status = "missing_weights"
            return None, None
        import torch
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        mod = CrossedRevisionModelV6(encoder_kind="dense", size_tier="small", domain_norm=True).to(dev).eval()
        blob = torch.load(self.checkpoint_path, map_location=dev, weights_only=True)
        mod.load_state_dict(blob["state_dict"])
        mod.is_trained = bool(blob["is_trained"])
        mod.optimizer_steps_run = int(blob["optimizer_steps_run"])
        self._model = mod
        self._device_name = str(dev)
        self._checkpoint_sha256 = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()[:16]
        self._status = "trained_v6_dense_small"
        return self._model, dev

    def revise_pool(
        self,
        world: WorldRepresentation,
        rapier_world: dict[str, Any],
        actions: list[list[float]],
        nominal_rows: list[dict[str, Any]],
        obs_dicts: list[dict[str, Any]],
        obs_nominal_rows: list[dict[str, Any]],
        *,
        wall_policy: str = DEFAULT_WALL_POLICY,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        support = check_v6_neural_support(world)
        if not support["supported"]:
            return {
                "rows": copy.deepcopy(nominal_rows),
                "uncertainties": [0.12] * len(nominal_rows),
                "invalid_probs": [0.0] * len(nominal_rows),
                "abstained": True,
                "abstention_reason": "; ".join(support["reasons"]),
                "support": support,
                "neural_calls": 0,
                "neural_meta": {
                    **self.inspect(),
                    "status": "abstained_out_of_envelope",
                    "revision_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            }

        mod, dev = self._ensure_loaded()
        if mod is None:
            return {
                "rows": copy.deepcopy(nominal_rows),
                "uncertainties": [0.12] * len(nominal_rows),
                "invalid_probs": [0.0] * len(nominal_rows),
                "abstained": True,
                "abstention_reason": f"Frozen v6 checkpoint missing at {self.checkpoint_path}",
                "support": support,
                "neural_calls": 0,
                "neural_meta": {
                    **self.inspect(),
                    "revision_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            }

        # Check observed action speed compatibility for frozen v6 (never auto-scale to force support!)
        for o in obs_dicts:
            cmd_chk = check_command_compatibility(o["action"])
            if not cmd_chk["compatible"]:
                reason = "Observed clip command incompatible with v6: " + "; ".join(cmd_chk["reasons"])
                return {
                    "rows": copy.deepcopy(nominal_rows),
                    "uncertainties": [0.12] * len(nominal_rows),
                    "invalid_probs": [0.0] * len(nominal_rows),
                    "abstained": True,
                    "abstention_reason": reason,
                    "support": support,
                    "neural_calls": 0,
                    "in_sample_obs_fit_ratio": None,
                    "neural_meta": {
                        **self.inspect(),
                        "status": "abstained_incompatible_command",
                        "revision_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    },
                }

        secs = float(world.global_properties["seconds"].value)
        max_obs_err = 0.0
        partial_clips: list[dict[str, Any]] = []
        full_obs_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for o, onom in zip(obs_dicts, obs_nominal_rows):
            ov = analyze_observation_overlap(
                o["actor_path"], o.get("timestamps"),
                onom["actor_path"], onom.get("timestamps"),
                horizon_seconds=secs,
            )
            max_obs_err = max(max_obs_err, float(ov["max_err_m"]), float(ov["end_err_m"]))
            if ov["is_partial"]:
                partial_clips.append(ov)
            else:
                full_obs_pairs.append((o, onom))

        if not obs_dicts or max_obs_err < 0.035:
            return {
                "rows": copy.deepcopy(nominal_rows),
                "uncertainties": [0.06] * len(nominal_rows),
                "invalid_probs": [0.0] * len(nominal_rows),
                "abstained": False,
                "abstention_reason": None,
                "support": support,
                "neural_calls": 0,
                "in_sample_obs_fit_ratio": None,
                "neural_meta": {
                    **self.inspect(),
                    "revision_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "zero_evidence_passthrough": True,
                    "partial_clips_count": len(partial_clips),
                    "in_sample_obs_fit_ratio": None,
                    "in_sample_obs_fit_note": None,
                },
            }

        # Frozen v6 expects full-horizon rollout tokens; never fabricate stationary tail motion for partial clips!
        if not full_obs_pairs:
            best_cov = max(c["coverage_s"] for c in partial_clips)
            best_pct = int(round(max(c["coverage_ratio"] for c in partial_clips) * 100))
            reason = (
                f"Observation clip covers {best_cov:.2f} s of {secs:.2f} s ({best_pct}% < {int(PARTIAL_CLIP_MIN_COVERAGE * 100)}%); "
                f"frozen v6 requires full rollout coverage and refuses to extrapolate stationary tail motion."
            )
            return {
                "rows": copy.deepcopy(nominal_rows),
                "uncertainties": [0.12] * len(nominal_rows),
                "invalid_probs": [0.0] * len(nominal_rows),
                "abstained": True,
                "abstention_reason": reason,
                "support": support,
                "neural_calls": 0,
                "in_sample_obs_fit_ratio": None,
                "neural_meta": {
                    **self.inspect(),
                    "status": "abstained_partial_clip",
                    "revision_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "partial_clips_count": len(partial_clips),
                },
            }

        import torch

        frame = compute_canonical_frame(world)
        canon_nom_world = world_to_canonical_public_spec(world, frame)

        local_actions = [frame.to_local_vec(a) for a in actions]
        local_nom_rows = []
        for r in nominal_rows:
            lr = dict(r)
            lr["actor_path"] = frame.to_local_path(r["actor_path"])
            lr["end_pos"] = lr["actor_path"][-1]
            local_nom_rows.append(lr)

        recent_pairs = full_obs_pairs[-4:]
        local_obs = []
        local_obs_nom = []
        for o, onom in recent_pairs:
            po_aligned, pn_aligned = align_obs_no_tail_extrapolation(
                o["actor_path"], o.get("timestamps"),
                onom["actor_path"], onom.get("timestamps"),
                horizon=HORIZON, duration_s=secs,
            )
            local_obs.append({
                "action": frame.to_local_vec(o["action"]),
                "actor_path": frame.to_local_path(po_aligned.tolist()),
            })
            local_obs_nom.append({
                "actor_path": frame.to_local_path(pn_aligned.tolist()),
                "min_obstacle_clearance_m": onom.get("min_obstacle_clearance_m", 1.0),
                "min_forbidden_clearance_m": onom.get("min_forbidden_clearance_m", 1.0),
                "obstacle_hit": onom.get("obstacle_hit", False),
                "forbidden_hit": onom.get("forbidden_hit", False),
            })

        real_local_obs = list(local_obs)
        real_local_obs_nom = list(local_obs_nom)
        padded_prior_slots = 0
        if len(local_obs) < 4:
            prior_cands = [
                (la, lr) for la, lr in zip(local_actions, local_nom_rows)
                if la[2] < -0.8 and not lr.get("obstacle_hit") and not lr.get("forbidden_hit")
            ] or list(zip(local_actions, local_nom_rows))
            step = max(1, len(prior_cands) // 4)
            p_idx = 0
            while len(local_obs) < 4:
                la, lr = prior_cands[(p_idx * step) % len(prior_cands)]
                p_idx += 1
                padded_prior_slots += 1
                local_obs.append({"action": list(la), "actor_path": lr["actor_path"]})
                local_obs_nom.append({
                    "actor_path": lr["actor_path"],
                    "min_obstacle_clearance_m": lr.get("min_obstacle_clearance_m", 1.0),
                    "min_forbidden_clearance_m": lr.get("min_forbidden_clearance_m", 1.0),
                    "obstacle_hit": lr.get("obstacle_hit", False),
                    "forbidden_hit": lr.get("forbidden_hit", False),
                })

        with torch.inference_mode():
            ct, pn = extract_candidate_tokens(canon_nom_world, local_actions, local_nom_rows)
            ht, hm = extract_history_tokens_v5(canon_nom_world, local_obs, local_obs_nom)
            h_cache = mod.encode_nominal_cache(torch.from_numpy(ct).to(dev))
            e_ctx = mod.encode_evidence(torch.from_numpy(ht).to(dev), torch.from_numpy(hm).to(dev), domain="tabletop")
            out = mod.revise_from_cache(h_cache, e_ctx, torch.from_numpy(pn).to(dev), domain="tabletop")
            d_local = out["delta_p"].detach().cpu().numpy()
            sigma = out["sigma_m"].detach().cpu().numpy()
            inv_p = out["invalid_prob"].detach().cpu().numpy()

            # In-sample diagnostic on observed actions only (explicitly labeled as in-sample, NOT an OOD guarantee!)
            ct_obs, pn_obs = extract_candidate_tokens(
                canon_nom_world, [o["action"] for o in real_local_obs], real_local_obs_nom
            )
            out_obs = mod.revise_from_cache(
                mod.encode_nominal_cache(torch.from_numpy(ct_obs).to(dev)),
                e_ctx,
                torch.from_numpy(pn_obs).to(dev),
                domain="tabletop",
            )
            pred_obs_paths = pn_obs + out_obs["delta_p"].detach().cpu().numpy()
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

        self.forward_calls += 1

        nom_errs = []
        post_errs = []
        for idx_o, o in enumerate(real_local_obs):
            true_p = resample_path(o["actor_path"], HORIZON)
            nom_errs.append(float(np.linalg.norm(true_p[-1] - pn_obs[idx_o, -1])))
            post_errs.append(float(np.linalg.norm(true_p[-1] - pred_obs_paths[idx_o, -1])))
        sum_nom = sum(nom_errs)
        in_sample_fit_ratio = round(sum(post_errs) / max(1e-6, sum_nom), 3) if sum_nom > 0.04 else 0.0

        d_world = frame.to_world_delta_array(d_local)
        rev_rows, unc_list, inv_list, _ = apply_revision_and_eval_v5(
            "tabletop", rapier_world, nominal_rows, d_world, sigma, inv_p
        )
        for rev_r, nom_r in zip(rev_rows, nominal_rows):
            classify_revised_contacts(world, rev_r, nom_r, wall_policy=wall_policy)

        rev_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "rows": rev_rows,
            "uncertainties": unc_list,
            "invalid_probs": inv_list,
            "abstained": False,
            "abstention_reason": None,
            "support": support,
            "neural_calls": 1,
            "in_sample_obs_fit_ratio": in_sample_fit_ratio,
            "neural_meta": {
                **self.inspect(),
                "revision_ms": rev_ms,
                "canonical_yaw_deg": round(math.degrees(frame.yaw_rad), 1),
                "in_sample_obs_fit_ratio": in_sample_fit_ratio,
                "obs_self_fit_ratio": in_sample_fit_ratio,
                "in_sample_obs_fit_note": (
                    "In-sample diagnostic on observed clip(s) only; does not detect out-of-distribution physics or certify untried actions."
                ),
                "real_observations_used": len(real_local_obs),
                "padded_nominal_prior_slots": padded_prior_slots,
            },
        }


def score_and_rank_routes(
    world: WorldRepresentation,
    action_ids: list[str],
    actions: list[list[float]],
    rows: list[dict[str, Any]],
    uncertainties: list[float],
    invalid_probs: list[float],
    *,
    include_paths: bool = True,
) -> list[dict[str, Any]]:
    """Score & rank all candidate futures on the explicit goal predicate (zero physics/neural work)."""
    native_ok = check_native_sim_support(world)["supported"]
    scored: list[dict[str, Any]] = []
    for aid, act, row, unc, inv in zip(action_ids, actions, rows, uncertainties, invalid_probs):
        end = row.get("_end_r")
        if end is None:
            end = [round(float(c), 4) for c in row["end_pos"]]
            row["_end_r"] = end
        pe = evaluate_goal_predicate(
            world,
            end,
            end_rot=row.get("end_rot"),
            orientation_known=bool(row.get("orientation_known", row.get("end_rot") is not None)),
        )
        dist = float(pe["dist_m"])
        haz = bool(row.get("forbidden_hit", False))
        obs = bool(row.get("obstacle_hit", False))
        wall_hit = bool(row.get("wall_hit", False))
        floor_exit = bool(row.get("floor_exit", False))
        pred_pass = bool(native_ok and pe["satisfied"] and (not haz) and (not obs) and (not floor_exit))
        cost = (
            dist
            + (0.35 * float(unc))
            + (0.25 * float(inv))
            + (5.0 if haz else 0.0)
            + (3.5 if obs else 0.0)
            + (6.0 if floor_exit else 0.0)
            + (0.8 * float(pe["overhang_m"]) if pe["predicate"] == "footprint_inside_box" else 0.0)
        )
        path_r = None
        if include_paths:
            path_r = row.get("_path_r")
            if path_r is None:
                path_r = [[round(float(c), 4) for c in p] for p in row["actor_path"]]
                row["_path_r"] = path_r
        rec = {
            "id": aid,
            "action": [round(float(x), 3) for x in act],
            "end_pos": end,
            "dist_m": round(dist, 4),
            "pred_pass": pred_pass,
            "predicate": pe["predicate"],
            "predicate_satisfied": bool(pe["satisfied"]),
            "center_near": bool(pe["center_near"]),
            "center_inside_box": bool(pe["center_inside_box"]),
            "footprint_inside_box": bool(pe["footprint_inside_box"]),
            "footprint_exact": bool(pe["footprint_exact"]),
            "footprint_note": pe["footprint_note"],
            "projected_half_xz": pe["projected_half_xz"],
            "end_tilt_deg": pe["end_tilt_deg"],
            "overhang_m": float(pe["overhang_m"]),
            "hazard": haz,
            "obstacle": obs,
            "wall_hit": wall_hit,
            "floor_exit": floor_exit,
            "contact_events": row.get("contact_events", []),
            "contact_check_source": row.get("contact_check_source", "native_rapier_event"),
            "uncertainty_m": round(float(unc), 4),
            "invalid_prob": round(float(inv), 4),
            "rank_cost": round(cost, 4),
        }
        if include_paths:
            rec["path"] = path_r
        scored.append(rec)
    scored.sort(key=lambda r: (0 if r["pred_pass"] else 1, r["rank_cost"], r["id"]))
    return scored


# ---------------------------------------------------------------------------
# Bounded Session-Isolated Cache (Separate Physics / Obs / Revision / Bound Keys)
# ---------------------------------------------------------------------------

class _BoundedLRU:
    def __init__(self, max_items: int) -> None:
        self._max = max_items
        self._d: collections.OrderedDict[str, Any] = collections.OrderedDict()

    def get(self, key: str) -> Any | None:
        if key not in self._d:
            return None
        self._d.move_to_end(key)
        return self._d[key]

    def put(self, key: str, value: Any) -> None:
        self._d[key] = value
        self._d.move_to_end(key)
        while len(self._d) > self._max:
            self._d.popitem(last=False)

    def clear(self) -> None:
        self._d.clear()


class _SessionBucket:
    def __init__(self) -> None:
        self.nominal_banks = _BoundedLRU(16)
        self.obs_nominals = _BoundedLRU(32)
        self.revised_banks = _BoundedLRU(48)
        self.bound_banks = _BoundedLRU(48)


class WorkspaceSessionCache:
    """Bounded per-session cache isolating validated server artifacts between browser tabs/sessions."""

    def __init__(self, max_sessions: int = 32) -> None:
        self._sessions = _BoundedLRU(max_sessions)

    def bucket(self, session_id: str) -> _SessionBucket:
        sid = str(session_id or "default")[:64]
        b = self._sessions.get(sid)
        if b is None:
            b = _SessionBucket()
            self._sessions.put(sid, b)
        return b


# ---------------------------------------------------------------------------
# Unified Workspace Orchestrator
# ---------------------------------------------------------------------------

def _integrate_planar_slide_2d(
    start_xz: list[float],
    vel_xz: list[float],
    *,
    a_base: float,
    horizon_s: float | None = None,
    auto_finish: bool = True,
    max_sim_s: float = 12.0,
    plane_mode: str,
    width_u: float,
    depth_u: float,
    patch_box: list[float] | None = None,
    a_extra: float = 0.0,
    dt: float = 1.0 / 120.0,
) -> dict[str, Any]:
    """Scale-invariant 2D planar sliding integrator (metres OR normalized table units).

    When auto_finish=True, continues integrating automatically up to max_sim_s until the
    object genuinely comes to rest (terminal_state='rest') or crosses a visible surface edge
    (terminal_state='edge_exit'). If still moving when max_sim_s is reached, reports
    terminal_state='still_moving' and NEVER falsely claims rest.
    """
    x, z = float(start_xz[0]), float(start_xz[1])
    vx, vz = float(vel_xz[0]), float(vel_xz[1])
    cap_s = float(horizon_s) if (horizon_s is not None and not auto_finish) else float(max_sim_s)
    cap_s = max(0.2, min(30.0, cap_s))
    steps = max(10, int(round(cap_s / dt)))
    path_xz: list[list[float]] = [[round(x, 5), round(z, 5)]]
    ts: list[float] = [0.0]
    predicted_fall = False
    fall_time_s: float | None = None
    terminal_state = "still_moving"
    in_patch_ticks = 0
    check_edges = plane_mode in ("plane_relative", "calibrated_metric")
    edge_pad = 0.04 * max(1e-3, width_u)
    stop_eps = max(1e-4 * max(1e-3, width_u), 1e-5)
    t_last = 0.0

    for k in range(1, steps + 1):
        t_cur = k * dt
        t_last = t_cur
        spd = math.hypot(vx, vz)
        if spd <= stop_eps:
            terminal_state = "rest"
            vx = 0.0
            vz = 0.0
            if auto_finish:
                if ts[-1] < round(t_cur, 4) - 1e-6:
                    path_xz.append([round(x, 5), round(z, 5)])
                    ts.append(round(t_cur, 4))
                break
        else:
            a_tot = max(0.0, float(a_base))
            if patch_box is not None and a_extra > 0.0:
                if patch_box[0] <= x <= patch_box[1] and patch_box[2] <= z <= patch_box[3]:
                    a_tot += float(a_extra)
                    in_patch_ticks += 1
            new_spd = max(0.0, spd - a_tot * dt)
            scale = new_spd / spd
            vx *= scale
            vz *= scale
            x += vx * dt
            z += vz * dt
            spd = new_spd

        if check_edges and not predicted_fall:
            if x < 0.0 or x > width_u or z < 0.0 or z > depth_u:
                predicted_fall = True
                fall_time_s = round(t_cur, 4)
                terminal_state = "edge_exit"
                cx = max(-edge_pad, min(width_u + edge_pad, x))
                cz = max(-edge_pad, min(depth_u + edge_pad, z))
                path_xz.append([round(cx, 5), round(cz, 5)])
                ts.append(round(t_cur, 4))
                break

        if auto_finish and spd <= stop_eps:
            terminal_state = "rest"
            vx = 0.0
            vz = 0.0
            path_xz.append([round(x, 5), round(z, 5)])
            ts.append(round(t_cur, 4))
            break

        stride = 4 if t_cur <= 4.0 else 8
        if k % stride == 0 or k == steps:
            path_xz.append([round(x, 5), round(z, 5)])
            ts.append(round(t_cur, 4))

    final_spd = float(math.hypot(vx, vz))
    if not predicted_fall:
        terminal_state = "rest" if final_spd <= stop_eps else "still_moving"

    return {
        "path_xz": path_xz,
        "timestamps": ts,
        "end_xz": path_xz[-1],
        "predicted_fall": predicted_fall,
        "fall_time_s": fall_time_s,
        "terminal_state": terminal_state,
        "final_speed_units_s": round(final_spd, 5),
        "sim_duration_s": round(t_last, 4),
        "in_patch_ticks": in_patch_ticks,
    }


def _auto_explore_video_impl(req: dict[str, Any], *, t_req_start: float) -> dict[str, Any]:
    """Zero-configuration multi-explanation inference & counterfactual preview from one video.

    Fits multiple plausible physical explanations strictly from the observed motion in normalized
    table units (or calibrated metres when explicitly supplied). Replays EVERY candidate surface
    on the original Clip 1 launch first so Clip-1-falsified hypotheses are NEVER shown as
    competing explanations. Continues motion automatically to rest or edge exit (bounded by
    max_sim_s) and explicitly distinguishes rest, edge_exit, and still_moving.
    """
    obs_raw = req.get("obs_path_xz")
    ts_raw = req.get("obs_timestamps")
    if not isinstance(obs_raw, list) or not isinstance(ts_raw, list) or len(obs_raw) != len(ts_raw) or len(obs_raw) < 8:
        raise ValueError("auto_explore_video requires matched obs_path_xz and obs_timestamps with >= 8 samples.")

    pts = np.asarray([[float(p[0]), float(p[1])] for p in obs_raw], dtype=np.float64)
    ts_abs = np.asarray([float(t) for t in ts_raw], dtype=np.float64)
    if not (np.all(np.isfinite(pts)) and np.all(np.isfinite(ts_abs))):
        raise ValueError("Observation path and timestamps must be finite.")
    if np.any(np.diff(ts_abs) <= 0.0):
        raise ValueError("Observation timestamps must be strictly increasing.")

    # Normalize timestamps strictly to elapsed time from 0.0 so nonzero recording clocks
    # NEVER corrupt fit interpolation, split-track diagnostics, or within-recording checks!
    ts = ts_abs - float(ts_abs[0])

    plane_mode = str(req.get("plane_mode") or "plane_relative").strip()
    if plane_mode not in ("plane_relative", "image_relative", "calibrated_metric"):
        plane_mode = "plane_relative"
    scale_known = bool(req.get("scale_known", False)) and plane_mode == "calibrated_metric"
    pb = req.get("plane_bounds") or [1.0, 0.7]
    width_u = float(max(0.1, float(pb[0])))
    depth_u = float(max(0.1, float(pb[1])))
    units = "meters" if scale_known else ("table_width_fraction" if plane_mode == "plane_relative" else "frame_fraction")

    dur_obs = float(ts[-1])
    req_max_sim = req.get("max_sim_s")
    if req_max_sim is not None:
        max_sim_s = float(max(0.5, min(20.0, float(req_max_sim))))
    elif req.get("horizon_s") is not None:
        # Caller-supplied horizon acts as an upper cap, while auto-finish still integrates to rest/exit.
        max_sim_s = float(max(0.5, min(20.0, float(req["horizon_s"]))))
    else:
        max_sim_s = 12.0

    # Uniform time resampling over the ACTIVE motion span (so 5-12 s clips with long stationary tails
    # keep crisp ~30 Hz temporal resolution during the actual slide!)
    dist_to_end = np.hypot(pts[:, 0] - pts[-1, 0], pts[:, 1] - pts[-1, 1])
    active_tail_idx = np.where(dist_to_end > 0.005 * width_u)[0]
    t_active_end = float(min(dur_obs, ts[int(active_tail_idx[-1])] + 0.25)) if len(active_tail_idx) else dur_obs
    t_active_end = max(min(dur_obs, 0.4), t_active_end)
    n_grid = max(24, min(96, int(round(t_active_end / 0.033)) + 1))
    g_t = np.linspace(0.0, t_active_end, n_grid)
    gx = np.interp(g_t, ts, pts[:, 0])
    gz = np.interp(g_t, ts, pts[:, 1])
    if n_grid >= 5:
        gx_s = gx.copy()
        gz_s = gz.copy()
        gx_s[1:-1] = 0.25 * gx[:-2] + 0.5 * gx[1:-1] + 0.25 * gx[2:]
        gz_s[1:-1] = 0.25 * gz[:-2] + 0.5 * gz[1:-1] + 0.25 * gz[2:]
    else:
        gx_s, gz_s = gx, gz

    dt_g = float(g_t[1] - g_t[0])
    vx_g = np.diff(gx_s) / max(1e-6, dt_g)
    vz_g = np.diff(gz_s) / max(1e-6, dt_g)
    spd_g = np.hypot(vx_g, vz_g)
    t_mid = 0.5 * (g_t[:-1] + g_t[1:])
    x_mid = 0.5 * (gx_s[:-1] + gx_s[1:])
    z_mid = 0.5 * (gz_s[:-1] + gz_s[1:])

    v_max = float(np.max(spd_g)) if len(spd_g) else 0.0
    if v_max < 1e-4:
        raise ValueError("Observed object speed is nearly zero; cannot infer sliding motion.")

    moving_mask = spd_g > max(0.08 * v_max, 0.02 * width_u)
    mov_idx = np.where(moving_mask)[0]
    if len(mov_idx) < 5:
        mov_idx = np.arange(min(len(spd_g), max(5, len(spd_g) // 2)))

    # Instantaneous tangential deceleration a_t = -dv/dt
    a_t = -np.diff(spd_g) / max(1e-6, dt_g)
    mov_a_idx = mov_idx[mov_idx < len(a_t)]
    if len(mov_a_idx) < 4:
        mov_a_idx = np.arange(len(a_t))

    # Overall uniform deceleration (linear slope of speed vs time across active motion)
    tm_m = t_mid[mov_idx]
    sp_m = spd_g[mov_idx]
    if len(tm_m) >= 3 and float(np.var(tm_m)) > 1e-9:
        slope_u = float(np.cov(tm_m, sp_m, bias=True)[0, 1] / np.var(tm_m))
        a_uniform = max(0.005 * width_u, min(6.0 * width_u, -slope_u))
    else:
        a_uniform = max(0.005 * width_u, float(np.median(np.maximum(0.0, a_t[mov_a_idx]))))

    # Early baseline deceleration (first ~30% of active moving frames — BEFORE any mid-table rough patch!)
    n_early = max(3, min(len(mov_a_idx) // 3, 10))
    early_idx = mov_a_idx[:n_early]
    a_early_vals = a_t[early_idx]
    a_base = float(np.median(a_early_vals))
    a_base = max(0.005 * width_u, min(a_uniform * 1.15, a_base)) if a_base > 0.004 * width_u else max(0.005 * width_u, a_uniform * 0.65)

    # Detect contiguous localized slowdown region where deceleration clearly exceeds early baseline!
    a_thresh = a_base + max(0.45 * a_base, 0.14 * v_max / max(0.4, dur_obs))
    slow_flags = np.zeros(len(a_t), dtype=bool)
    for ii in mov_a_idx[n_early:]:
        if a_t[ii] > a_thresh and spd_g[ii] > 0.10 * v_max:
            slow_flags[ii] = True

    best_seg: list[int] = []
    cur_seg: list[int] = []
    gap = 0
    for ii in range(len(slow_flags)):
        if slow_flags[ii]:
            cur_seg.append(ii)
            gap = 0
        else:
            gap += 1
            if gap > 1:
                if len(cur_seg) > len(best_seg):
                    best_seg = cur_seg
                cur_seg = []
    if len(cur_seg) > len(best_seg):
        best_seg = cur_seg

    has_local_slowdown = False
    a_extra = 0.0
    slow_pts_xz: list[list[float]] = []
    obs_slow_box: list[float] | None = None
    if len(best_seg) >= 3:
        a_slow_med = float(np.median(a_t[best_seg]))
        cand_extra = max(0.0, a_slow_med - a_base)
        if cand_extra > max(0.40 * a_base, 0.14 * v_max / max(0.4, dur_obs)):
            has_local_slowdown = True
            a_extra = min(8.0 * width_u, cand_extra)
            slow_pts_xz = [[round(float(x_mid[i]), 5), round(float(z_mid[i]), 5)] for i in best_seg]
            sxs = [p[0] for p in slow_pts_xz]
            szs = [p[1] for p in slow_pts_xz]
            obs_slow_box = [round(min(sxs), 4), round(max(sxs), 4), round(min(szs), 4), round(max(szs), 4)]

    # Launch state strictly from fixed <= 0.25 s prefix, compensated by early deceleration a_base
    raw_start = req.get("obs_start_xz") or [float(pts[0, 0]), float(pts[0, 1])]
    raw_vel = req.get("obs_raw_prefix_vel_xz")
    if raw_vel is not None and len(raw_vel) == 2:
        rvx, rvz = float(raw_vel[0]), float(raw_vel[1])
        # Midpoint of 0.25 s prefix is ~0.12 s; compensate early deceleration ONLY (zero suffix peeking)
        rspd = math.hypot(rvx, rvz)
        if rspd > 1e-6:
            dv0 = a_base * 0.12
            v0_obs = [rvx + (rvx / rspd) * dv0, rvz + (rvz / rspd) * dv0]
        else:
            v0_obs = [rvx, rvz]
    else:
        # When raw_vel is not supplied, vx_g[0] is centered at t_mid[0] = 0.5 * dt_g
        rvx, rvz = float(vx_g[0]), float(vz_g[0])
        rspd = math.hypot(rvx, rvz)
        if rspd > 1e-6:
            dv0 = a_base * (0.5 * dt_g)
            v0_obs = [rvx + (rvx / rspd) * dv0, rvz + (rvz / rspd) * dv0]
        else:
            v0_obs = [rvx, rvz]

    # Internal split-track forward-prediction check (fit strictly on earlier portion, score on later portion!)
    split_idx = max(4, min(len(mov_idx) - 3, int(round(len(mov_idx) * 0.45))))
    t_split = float(t_mid[mov_idx[split_idx]])
    early_tm = t_mid[mov_idx[:split_idx]]
    early_sp = spd_g[mov_idx[:split_idx]]
    if len(early_tm) >= 3 and float(np.var(early_tm)) > 1e-9:
        a_fit_early = max(0.005 * width_u, min(6.0 * width_u, -float(np.cov(early_tm, early_sp, bias=True)[0, 1] / np.var(early_tm))))
    else:
        a_fit_early = a_base
    split_x = float(np.interp(t_split, ts, pts[:, 0]))
    split_z = float(np.interp(t_split, ts, pts[:, 1]))
    split_vx = float(vx_g[mov_idx[split_idx]])
    split_vz = float(vz_g[mov_idx[split_idx]])
    fwd_unif = _integrate_planar_slide_2d(
        [split_x, split_z], [split_vx, split_vz],
        a_base=a_fit_early, horizon_s=max(0.25, float(ts[-1]) - t_split), auto_finish=False,
        plane_mode="image_relative", width_u=width_u, depth_u=depth_u,
    )
    later_mask = ts >= t_split - 1e-6
    later_t = ts[later_mask] - t_split
    later_pts = pts[later_mask]
    fwd_ts = np.asarray(fwd_unif["timestamps"], dtype=np.float64)
    fwd_p = np.asarray(fwd_unif["path_xz"], dtype=np.float64)
    fx_i = np.interp(later_t, fwd_ts, fwd_p[:, 0])
    fz_i = np.interp(later_t, fwd_ts, fwd_p[:, 1])
    internal_early_uniform_err = float(np.mean(np.hypot(later_pts[:, 0] - fx_i, later_pts[:, 1] - fz_i)))

    # Full-track uniform reconstruction error vs piecewise local-slowdown error on Clip 1
    rec_unif = _integrate_planar_slide_2d(
        raw_start, v0_obs, a_base=a_uniform, horizon_s=dur_obs, auto_finish=False,
        plane_mode="image_relative", width_u=width_u, depth_u=depth_u,
    )
    ru_t = np.asarray(rec_unif["timestamps"], dtype=np.float64)
    ru_p = np.asarray(rec_unif["path_xz"], dtype=np.float64)
    err_rec_unif = float(np.mean(np.hypot(
        pts[:, 0] - np.interp(ts, ru_t, ru_p[:, 0]),
        pts[:, 1] - np.interp(ts, ru_t, ru_p[:, 1]),
    )))
    err_rec_local = err_rec_unif
    if has_local_slowdown and obs_slow_box is not None:
        pad_fit = 0.03 * width_u
        fit_box = [obs_slow_box[0] - pad_fit, obs_slow_box[1] + pad_fit, obs_slow_box[2] - pad_fit, obs_slow_box[3] + pad_fit]
        rec_loc = _integrate_planar_slide_2d(
            raw_start, v0_obs, a_base=a_base, horizon_s=dur_obs, auto_finish=False,
            plane_mode="image_relative", width_u=width_u, depth_u=depth_u,
            patch_box=fit_box, a_extra=a_extra,
        )
        rl_t = np.asarray(rec_loc["timestamps"], dtype=np.float64)
        rl_p = np.asarray(rec_loc["path_xz"], dtype=np.float64)
        err_rec_local = float(np.mean(np.hypot(
            pts[:, 0] - np.interp(ts, rl_t, rl_p[:, 0]),
            pts[:, 1] - np.interp(ts, rl_t, rl_p[:, 1]),
        )))
        if err_rec_unif < 0.028 * width_u or err_rec_local > err_rec_unif * 0.72:
            has_local_slowdown = False
            a_extra = 0.0
            slow_pts_xz = []
            obs_slow_box = None

    # Construct intervened query start & launch velocity (or direct Clip 2 prefix query!)
    inter = req.get("intervention") or {}
    speed_scale = float(max(0.25, min(3.0, float(inter.get("speed_scale", 1.0)))))
    angle_deg = float(max(-60.0, min(60.0, float(inter.get("angle_delta_deg", 0.0)))))
    fric_scale = float(max(0.0, min(5.0, float(inter.get("friction_scale", 1.0)))))
    asks_metric = bool(inter.get("asks_metric_units", False))
    inter_label = str(inter.get("label") or f"{round((speed_scale - 1) * 100)}% faster")[:64]

    if req.get("query_start_xz") is not None and req.get("query_vel_xz") is not None:
        q_start = [float(req["query_start_xz"][0]), float(req["query_start_xz"][1])]
        q_raw_v = [float(req["query_vel_xz"][0]), float(req["query_vel_xz"][1])]
        q_rspd = math.hypot(q_raw_v[0], q_raw_v[1])
        if q_rspd > 1e-6:
            dvq = a_base * 0.12
            q_vel = [q_raw_v[0] + (q_raw_v[0] / q_rspd) * dvq, q_raw_v[1] + (q_raw_v[1] / q_rspd) * dvq]
        else:
            q_vel = q_raw_v
        is_clip2_query = True
    else:
        q_start = [float(raw_start[0]), float(raw_start[1])]
        rad = math.radians(angle_deg)
        c_a, s_a = math.cos(rad), math.sin(rad)
        q_vel = [
            (v0_obs[0] * c_a - v0_obs[1] * s_a) * speed_scale,
            (v0_obs[0] * s_a + v0_obs[1] * c_a) * speed_scale,
        ]
        is_clip2_query = False

    # Build candidate physical explanations (un-intervened base params + intervened query params)
    # CRITICAL: When extending a localized rough patch into unvisited space, NEVER expand backward
    # into the smooth approach region already observed in Clip 1! Only vary unknown forward/lateral extent.
    raw_specs: list[tuple[str, str, str, str, bool, float, list[float] | None, float]] = []
    if has_local_slowdown and obs_slow_box is not None:
        dx_obs = float(pts[-1, 0] - pts[0, 0])
        dz_obs = float(pts[-1, 1] - pts[0, 1])
        tight_pad = 0.025 * width_u
        fwd_ext = 0.36 * width_u
        lat_ext = 0.16 * max(width_u, depth_u)
        narrow_box = [
            round(obs_slow_box[0] - tight_pad, 4),
            round(obs_slow_box[1] + tight_pad, 4),
            round(obs_slow_box[2] - tight_pad, 4),
            round(obs_slow_box[3] + tight_pad, 4),
        ]
        if abs(dx_obs) >= abs(dz_obs):
            # Primary motion along X: keep entry X tight, extend forward X and lateral Z
            x0_w = obs_slow_box[0] - (tight_pad if dx_obs >= 0 else fwd_ext)
            x1_w = obs_slow_box[1] + (fwd_ext if dx_obs >= 0 else tight_pad)
            z0_w = obs_slow_box[2] - lat_ext
            z1_w = obs_slow_box[3] + lat_ext
        else:
            # Primary motion along Z: keep entry Z tight, extend forward Z and lateral X
            x0_w = obs_slow_box[0] - lat_ext
            x1_w = obs_slow_box[1] + lat_ext
            z0_w = obs_slow_box[2] - (tight_pad if dz_obs >= 0 else fwd_ext)
            z1_w = obs_slow_box[3] + (fwd_ext if dz_obs >= 0 else tight_pad)
        wide_box = [round(x0_w, 4), round(x1_w, 4), round(z0_w, 4), round(z1_w, 4)]

        raw_specs = [
            (
                "local_slowdown_ends",
                "Rough patch ends where observed",
                "Retains the observed slowdown spot; surface returns to smooth beyond it",
                "#2563eb",
                False,
                a_base,
                narrow_box,
                a_extra,
            ),
            (
                "local_slowdown_continues",
                "Rough surface continues ahead",
                "Retains the observed slowdown and assumes the rough region extends ahead and sideways",
                "#059669",
                True,
                a_base,
                wide_box,
                a_extra,
            ),
            (
                "smooth_baseline",
                "Uniform smooth surface (diagnostic only)",
                "Diagnostic counterfactual removing the observed rough patch",
                "#94a3b8",
                True,
                a_base,
                None,
                0.0,
            ),
        ]
    else:
        raw_specs = [
            (
                "uniform_surface",
                "Uniform surface (best fit)",
                "Steady sliding resistance inferred from the video",
                "#00a88f",
                False,
                a_uniform,
                None,
                0.0,
            ),
            (
                "uniform_low",
                "Slightly smoother (−8% drag)",
                "Plausible lower-friction bound consistent with the video",
                "#2563eb",
                True,
                a_uniform * 0.92,
                None,
                0.0,
            ),
            (
                "uniform_high",
                "Slightly rougher (+8% drag)",
                "Plausible higher-friction bound consistent with the video",
                "#d97706",
                True,
                a_uniform * 1.08,
                None,
                0.0,
            ),
        ]

    # Step 1: Replay EVERY candidate on the original un-intervened Clip 1 launch ONLY over the
    # observed recording interval [0 .. dur_obs]! Never reject a model for an edge exit predicted
    # AFTER the recording ended — only reject if a predicted early exit genuinely contradicts
    # later tracked in-bounds observations inside [0 .. dur_obs].
    obs_margin = 0.04 * min(width_u, depth_u)
    obs_in_bounds_mask = (
        (pts[:, 0] >= obs_margin)
        & (pts[:, 0] <= width_u - obs_margin)
        & (pts[:, 1] >= obs_margin)
        & (pts[:, 1] <= depth_u - obs_margin)
    ) if plane_mode in ("plane_relative", "calibrated_metric") else np.zeros(len(pts), dtype=bool)

    obs_evals: list[dict[str, Any]] = []
    for eid, title, assumption_text, color, dashed, ab_obs, pbox, ae_obs in raw_specs:
        sim_obs = _integrate_planar_slide_2d(
            raw_start, v0_obs,
            a_base=ab_obs, horizon_s=max(0.2, dur_obs), auto_finish=False,
            plane_mode=plane_mode, width_u=width_u, depth_u=depth_u,
            patch_box=pbox, a_extra=ae_obs,
        )
        so_t = np.asarray(sim_obs["timestamps"], dtype=np.float64)
        so_p = np.asarray(sim_obs["path_xz"], dtype=np.float64)
        err_vec = np.hypot(
            pts[:, 0] - np.interp(ts, so_t, so_p[:, 0]),
            pts[:, 1] - np.interp(ts, so_t, so_p[:, 1]),
        )
        obs_mean_err = float(np.mean(err_vec))
        obs_end_err = float(err_vec[-1])
        obs_mean_frac = obs_mean_err / max(1e-4, width_u)
        obs_end_frac = obs_end_err / max(1e-4, width_u)
        fall_t = sim_obs["fall_time_s"]
        later_in_bounds = bool(
            sim_obs["predicted_fall"]
            and fall_t is not None
            and fall_t <= dur_obs - 0.03
            and np.any((ts > fall_t + 0.03) & obs_in_bounds_mask)
        )
        obs_evals.append({
            "spec": (eid, title, assumption_text, color, dashed, ab_obs, pbox, ae_obs),
            "obs_mean_err_frac": round(obs_mean_frac, 4),
            "obs_end_err_frac": round(obs_end_frac, 4),
            "obs_terminal_state": sim_obs["terminal_state"],
            "obs_fall_time_s": fall_t,
            "obs_in_patch_ticks": sim_obs["in_patch_ticks"],
            "obs_fall_contradiction": later_in_bounds,
        })

    best_mean_frac = min(e["obs_mean_err_frac"] for e in obs_evals)
    best_end_frac = min(e["obs_end_err_frac"] for e in obs_evals)
    mean_compat_cap = max(0.06, best_mean_frac * 2.2 + 0.015)
    end_compat_cap = max(0.10, best_end_frac * 2.2 + 0.025)
    poor_fit_limitation = bool(best_mean_frac > 0.10 or best_end_frac > 0.16)

    def _verdict_for(sim: dict[str, Any]) -> str:
        tst = sim["terminal_state"]
        if tst == "edge_exit":
            return "Goes over the edge"
        if tst == "still_moving":
            return (
                "Still moving at simulation limit"
                if plane_mode != "image_relative"
                else "Still moving at simulation limit (edges not visible)"
            )
        return "Stops on the table" if plane_mode != "image_relative" else "Stops here (relative frame)"

    def _short_label_for(sim: dict[str, Any], title: str) -> str:
        tst = sim["terminal_state"]
        if tst == "edge_exit":
            return "Goes over edge"
        if tst == "still_moving":
            return "Still moving →"
        return f"Stops ({title.split(' ')[0]})"

    compatible_explanations: list[dict[str, Any]] = []
    diagnostic_explanations: list[dict[str, Any]] = []

    for ev in obs_evals:
        eid, title, assumption_text, color, dashed, ab_obs, pbox, ae_obs = ev["spec"]
        reasons: list[str] = []
        if ev["obs_fall_contradiction"]:
            reasons.append(f"predicts an edge exit at {ev['obs_fall_time_s']:.2f} s while later recorded frames stayed inside the surface")
        if ev["obs_mean_err_frac"] > mean_compat_cap or ev["obs_mean_err_frac"] > 0.10:
            reasons.append(f"Clip 1 mean error {ev['obs_mean_err_frac']*100:.1f}% exceeds {min(mean_compat_cap, 0.10)*100:.1f}%")
        if ev["obs_end_err_frac"] > end_compat_cap or ev["obs_end_err_frac"] > 0.16:
            reasons.append(f"Clip 1 end error {ev['obs_end_err_frac']*100:.1f}% exceeds {min(end_compat_cap, 0.16)*100:.1f}%")
        is_compat = len(reasons) == 0

        sim = _integrate_planar_slide_2d(
            q_start, q_vel,
            a_base=ab_obs * fric_scale,
            auto_finish=True,
            max_sim_s=max_sim_s,
            plane_mode=plane_mode, width_u=width_u, depth_u=depth_u,
            patch_box=pbox, a_extra=ae_obs * fric_scale,
        )
        entry = {
            "id": eid,
            "title": title,
            "assumption": assumption_text,
            "verdict": _verdict_for(sim),
            "shortLabel": _short_label_for(sim, title),
            "color": color,
            "dashed": dashed,
            "predicted_fall": sim["predicted_fall"],
            "fall_time_s": sim["fall_time_s"],
            "terminal_state": sim["terminal_state"],
            "final_speed_units_s": sim["final_speed_units_s"],
            "sim_duration_s": sim["sim_duration_s"],
            "end_xz": sim["end_xz"],
            "path_xz": sim["path_xz"],
            "timestamps": sim["timestamps"],
            "in_patch_ticks": sim["in_patch_ticks"],
            "patch_box": pbox,
            "evidence_compatible": is_compat,
            "obs_mean_err_frac": ev["obs_mean_err_frac"],
            "obs_end_err_frac": ev["obs_end_err_frac"],
            "obs_in_patch_ticks": ev["obs_in_patch_ticks"],
            "rejection_reason": "; ".join(reasons) if reasons else None,
        }
        if is_compat:
            compatible_explanations.append(entry)
        else:
            diagnostic_explanations.append(entry)

    diagnostic_explanations.sort(key=lambda e: (e["obs_mean_err_frac"], e["obs_end_err_frac"], e["id"]))
    compatible_explanations.sort(key=lambda e: (e["obs_mean_err_frac"], e["obs_end_err_frac"], e["id"]))

    # If ZERO models fit Clip 1, say so honestly! NEVER promote a rejected model into compatible_explanations!
    if not compatible_explanations:
        poor_fit_limitation = True
        best_supported_id = None
        decision_mode = "no_compatible_model"
        displayed: list[dict[str, Any]] = []
        max_spread = None
        spread_frac = None
        headline = "No flat-surface sliding model matched this clip closely enough to make a reliable forecast."
        explanation_note = (
            f"Even the closest simple sliding model missed the recording by {best_mean_frac*100:.1f}% mean / "
            f"{best_end_frac*100:.1f}% final position. The motion may involve collisions, spin, tilt, or a changing push."
        )
        needs_extra_obs = False
        extra_obs_hint = None
        horizon_s = round(max(0.5, dur_obs), 3)
    else:
        best_supported = compatible_explanations[0]
        best_supported_id = best_supported["id"]
        n_compat = len(compatible_explanations)

        # Determine Consensus vs. Material Disagreement STRICTLY across evidence-compatible explanations!
        falls = [e for e in compatible_explanations if e["terminal_state"] == "edge_exit"]
        rests = [e for e in compatible_explanations if e["terminal_state"] == "rest"]
        moving = [e for e in compatible_explanations if e["terminal_state"] == "still_moving"]

        if n_compat >= 2:
            max_spread = 0.0
            for i in range(n_compat):
                for j in range(i + 1, n_compat):
                    d = math.hypot(
                        compatible_explanations[i]["end_xz"][0] - compatible_explanations[j]["end_xz"][0],
                        compatible_explanations[i]["end_xz"][1] - compatible_explanations[j]["end_xz"][1],
                    )
                    if d > max_spread:
                        max_spread = d
            spread_frac = max_spread / max(1e-4, width_u)
        else:
            max_spread = None
            spread_frac = None

        if falls and (rests or moving):
            decision_mode = "material_disagreement_fall_vs_stop"
            prim = dict(best_supported)
            other_pool = (rests + moving) if prim["terminal_state"] == "edge_exit" else falls
            alt = dict(other_pool[0])
            prim["primary"] = True
            alt["primary"] = False
            for item in (prim, alt):
                if item["terminal_state"] == "edge_exit":
                    item["color"] = "#dc2626"
                    item["shortLabel"] = "Goes over edge"
                elif item["terminal_state"] == "still_moving":
                    item["color"] = "#d97706"
                    item["shortLabel"] = "Still moving →"
                else:
                    item["color"] = "#059669"
                    item["shortLabel"] = "Stops on table"
                item["dashed"] = not item["primary"]
            displayed = [prim, alt]
            if has_local_slowdown:
                headline = "It stops on the table if the rough patch continues ahead, or goes over the edge if it ends here."
                explanation_note = "Whether it goes over the edge depends on how far the rough area extends beyond where the first clip stopped."
            else:
                headline = "Borderline near the edge — it could stop near the edge or go over."
                explanation_note = "The push is close to the edge threshold, so small surface-friction uncertainty changes whether it stops or exits."
            needs_extra_obs = True
            extra_obs_hint = "Optional: a 2nd launch pushed faster or across that area will settle which happens."
        elif falls and not rests and not moving:
            decision_mode = "consensus_fall"
            prim = dict(best_supported)
            prim["primary"] = True
            prim["color"] = "#dc2626"
            prim["dashed"] = False
            prim["shortLabel"] = "Goes over edge"
            displayed = [prim]
            headline = f"Goes over the table edge (in about {prim['fall_time_s']:.2f} s)."
            explanation_note = (
                "Based on the single flat-surface fit for this clip, it carries enough speed to exit the visible edge."
                if n_compat == 1
                else "Every surface fit matching your video carries enough speed to exit the visible edge."
            )
            needs_extra_obs = False
            extra_obs_hint = None
        elif moving and not falls and not rests:
            decision_mode = "consensus_still_moving"
            prim = dict(best_supported)
            prim["primary"] = True
            prim["color"] = "#d97706"
            prim["dashed"] = False
            prim["shortLabel"] = "Still moving →"
            displayed = [prim]
            headline = (
                f"Still moving after {prim['sim_duration_s']:.1f} s (edges are not visible in this video)."
                if plane_mode == "image_relative"
                else f"Still moving on the table after {prim['sim_duration_s']:.1f} s — it has not stopped yet."
            )
            explanation_note = (
                "Surface edges were not visible and resistance is low enough that it has not come to rest within the simulation limit."
                if plane_mode == "image_relative"
                else "Resistance is low enough that it has not come to rest within the simulation limit."
            )
            needs_extra_obs = False
            extra_obs_hint = None
        elif n_compat >= 2 and ((rests and moving) or (spread_frac is not None and spread_frac >= 0.10)):
            decision_mode = "material_disagreement_distance"
            prim = dict(best_supported)
            alt = dict(max(
                compatible_explanations[1:],
                key=lambda e: (
                    1 if e["terminal_state"] != prim["terminal_state"] else 0,
                    math.hypot(e["end_xz"][0] - prim["end_xz"][0], e["end_xz"][1] - prim["end_xz"][1]),
                ),
            ))
            prim["primary"] = True
            prim["color"] = "#059669" if prim["terminal_state"] == "rest" else "#d97706"
            prim["dashed"] = False
            prim["shortLabel"] = "If rough continues" if prim["id"] == "local_slowdown_continues" else ("Stops" if prim["terminal_state"] == "rest" else "Still moving →")
            alt["primary"] = False
            alt["color"] = "#2563eb" if alt["terminal_state"] == "rest" else "#d97706"
            alt["dashed"] = True
            alt["shortLabel"] = (
                "If rough continues" if alt["id"] == "local_slowdown_continues"
                else ("If rough ends here" if alt["id"] == "local_slowdown_ends" else alt["title"].split(" ")[0])
            )
            displayed = [prim, alt]
            spread_str = f"{max_spread * 100:.0f} cm" if scale_known else f"{round(spread_frac * 100)}% of table width"
            if has_local_slowdown and not (rests and moving):
                headline = "Both paths stop on the table. If the rough patch ends here, it slides farther."
                explanation_note = f"The two stopping spots are about {spread_str} apart because the first clip does not show where the rough area ends."
                extra_obs_hint = "Only needed if exact distance matters: a 2nd launch across that area will show where the rough patch ends."
            elif has_local_slowdown:
                headline = "It slows down inside the rough area, or keeps sliding farther if the rough patch ends here."
                explanation_note = "The first clip does not show how far the rough patch extends past where it stopped."
                extra_obs_hint = "Optional: a 2nd launch across that area will show how far the rough patch extends."
            else:
                headline = f"Stops on the table, with a {spread_str} range depending on surface drag."
                explanation_note = "A single slide leaves mild uncertainty in steady sliding resistance over longer distances."
                extra_obs_hint = "Optional: a 2nd slide at a different speed will tighten the distance estimate."
            needs_extra_obs = True
        else:
            decision_mode = "consensus"
            prim = dict(best_supported)
            prim["primary"] = True
            prim["color"] = "#00a88f"
            prim["dashed"] = False
            prim["shortLabel"] = "Predicted stop"
            displayed = [prim]
            if n_compat == 1:
                headline = (
                    "Stops on the table near this spot."
                    if plane_mode != "image_relative"
                    else "Stops near this spot (table edges not visible)."
                )
                explanation_note = (
                    "Only one flat-surface fit matched this clip, so no spread range is estimated."
                    if plane_mode != "image_relative"
                    else "Surface edges were not visible, and only one fit matched this clip (no spread range estimated)."
                )
            else:
                half_pct = round(spread_frac * 50)
                if scale_known:
                    range_txt = f" (±{max_spread * 50:.1f} cm)" if max_spread * 50 >= 0.5 else ""
                else:
                    range_txt = f" (±{half_pct}% of table width)" if half_pct >= 1 else ""
                headline = (
                    f"Stops on the table near this spot{range_txt}."
                    if plane_mode != "image_relative"
                    else f"Stops near this spot{range_txt} (table edges not visible)."
                )
                explanation_note = (
                    "Surface edges were not visible in the video, so this is an image-space preview without edge-fall checks."
                    if plane_mode == "image_relative"
                    else "All surface fits matching your video come to rest near the same spot."
                )
            needs_extra_obs = False
            extra_obs_hint = None

        horizon_s = round(max([0.5] + [float(e["sim_duration_s"]) for e in displayed]), 3)

    poor_fit_note = None
    if poor_fit_limitation:
        poor_fit_note = (
            f"Fit limitation: even the closest planar sliding model missed Clip 1 by "
            f"{best_mean_frac*100:.1f}% mean / {best_end_frac*100:.1f}% end of surface width. "
            "Motion may involve non-planar effects, spin, or variable push force — treat this preview cautiously."
        )

    metric_scale_prompt = None
    if asks_metric and not scale_known:
        metric_scale_prompt = (
            "Exact distances in metres require physical scale — this video is currently in relative surface units "
            "(never guessed as 6 × 4 m). Enter your table width & depth under Advanced inspector if you need metres."
        )

    return {
        "plane_mode": plane_mode,
        "scale_known": scale_known,
        "units": units,
        "horizon_s": horizon_s,
        "max_sim_s": round(max_sim_s, 3),
        "intervention_label": inter_label,
        "intervention_applied": {
            "speed_scale": round(speed_scale, 4),
            "angle_delta_deg": round(angle_deg, 2),
            "friction_scale": round(fric_scale, 4),
        },
        "forecasting_method": (
            "planar_2d_relative_kinematics"
            if not scale_known
            else "planar_2d_calibrated_kinematics"
        ),
        "is_clip2_query": is_clip2_query,
        "decision_mode": decision_mode,
        "best_supported_id": best_supported_id,
        "poor_fit_limitation": poor_fit_limitation,
        "poor_fit_note": poor_fit_note,
        "headline": headline,
        "explanation_note": explanation_note,
        "needs_extra_observation": needs_extra_obs,
        "extra_observation_hint": extra_obs_hint,
        "metric_scale_prompt": metric_scale_prompt,
        "endpoint_spread_units": round(max_spread, 4) if max_spread is not None else None,
        "endpoint_spread_fraction": round(spread_frac, 4) if spread_frac is not None else None,
        "displayed_forecasts": displayed,
        "all_explanations": compatible_explanations,
        "diagnostic_explanations": diagnostic_explanations,
        "inferred_summary": {
            "has_local_slowdown": has_local_slowdown,
            "a_uniform": round(a_uniform, 4),
            "a_base": round(a_base, 4),
            "a_extra": round(a_extra, 4),
            "observed_slowdown_box": obs_slow_box,
            "observed_slowdown_points_xz": slow_pts_xz,
            "best_clip1_mean_err_frac": best_mean_frac,
            "best_clip1_end_err_frac": best_end_frac,
            "evidence_compatible_ids": [e["id"] for e in compatible_explanations],
            "rejected_diagnostic_ids": [e["id"] for e in diagnostic_explanations],
            "internal_split_track_check": {
                "split_time_s": round(t_split, 3),
                "early_uniform_forward_err": round(internal_early_uniform_err, 4),
                "full_uniform_fit_err": round(err_rec_unif, 4),
                "piecewise_local_fit_err": round(err_rec_local, 4),
                "note": "Internal split-track fit check only — not proof of transfer to a different launch.",
            },
            "neural_v6_status": (
                "not_used_in_relative_mode_scale_unknown"
                if not scale_known
                else "available_in_calibrated_inspector"
            ),
        },
        "telemetry": {
            "server_total_ms": round((time.perf_counter() - t_req_start) * 1000.0, 2),
            "sim_calls": 0,
            "neural_calls": 0,
        },
    }


class UnifiedWorkspaceService:
    """Workspace service owning warm Rapier + v6 dense_small backends and bounded session caches."""

    def __init__(
        self,
        *,
        rollout_backend: RapierRolloutBackend | None = None,
        neural_backend: V6DenseSmallRevisionBackend | None = None,
    ) -> None:
        self.rollout = rollout_backend or RapierRolloutBackend()
        self.neural = neural_backend or V6DenseSmallRevisionBackend()
        self.cache = WorkspaceSessionCache(max_sessions=32)

    def close(self) -> None:
        self.rollout.close()

    def _physics_key(self, world: WorldRepresentation, actions: list[list[float]], wall_policy: str) -> str:
        # Lossless simulator-input hash excluding goal & reference_anomaly so pure goal edits hit 100%,
        # while even tiny material changes (0.55001 vs 0.55049) get distinct cache keys!
        scene_no_goal = world_to_portable_scene(world, include_goal=False, lossless=True)
        scene_no_goal.pop("reference_anomaly", None)
        scene_no_goal.pop("simplifications", None)
        scene_no_goal.pop("source_provenance", None)
        return _canon_hash({
            "worker": "workspace_rapier_v3_oriented",
            "scene": scene_no_goal,
            "actions": [[float(c) for c in a] for a in actions],
            "wall_policy": wall_policy,
        })

    def _obs_digest_no_goal(self, world: WorldRepresentation) -> str:
        compact = []
        for o in world.observations:
            lay = copy.deepcopy(o.obs_layout) if isinstance(o.obs_layout, dict) else None
            if isinstance(lay, dict):
                lay.pop("goal", None)
                lay.pop("reference_anomaly", None)
                lay.pop("simplifications", None)
                lay.pop("source_provenance", None)
            compact.append({
                "obs_id": o.obs_id,
                "action": [float(x) for x in o.action],
                "timestamps": [float(t) for t in o.timestamps],
                "actor_path": [[float(c) for c in p] for p in o.actor_path],
                "obs_layout": lay,
            })
        return _canon_hash(compact)

    def _get_nominal_bank(
        self,
        bucket: _SessionBucket,
        world: WorldRepresentation,
        rapier_spec: dict[str, Any],
        actions: list[list[float]],
        wall_policy: str,
        sim_log: list[int],
    ) -> tuple[list[dict[str, Any]], float, bool, str]:
        nkey = self._physics_key(world, actions, wall_policy)
        cached = bucket.nominal_banks.get(nkey)
        if cached is not None:
            return cached["rows"], 0.0, True, nkey
        sim_log.append(len(actions))
        nom_rows, rollout_ms = self.rollout.simulate_batch(rapier_spec, actions, rate_hz=120)
        for r in nom_rows:
            classify_native_contacts(world, r, wall_policy=wall_policy)
        bucket.nominal_banks.put(nkey, {"rows": nom_rows, "rollout_ms": rollout_ms})
        return nom_rows, rollout_ms, False, nkey

    def _get_obs_nominals(
        self,
        bucket: _SessionBucket,
        world: WorldRepresentation,
        wall_policy: str,
        sim_log: list[int],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        obs_dicts: list[dict[str, Any]] = []
        obs_nom_rows: list[dict[str, Any]] = []
        for o in world.observations:
            lay = copy.deepcopy(o.obs_layout) if isinstance(o.obs_layout, dict) else None
            lay_key = copy.deepcopy(lay) if isinstance(lay, dict) else None
            if isinstance(lay_key, dict):
                lay_key.pop("goal", None)
                lay_key.pop("reference_anomaly", None)
            okey = _canon_hash({"obs_id": o.obs_id, "action": o.action, "lay": lay_key, "wall_policy": wall_policy})
            nom_row = bucket.obs_nominals.get(okey)
            if nom_row is None:
                w_snap = scene_dict_to_world(o.obs_layout) if o.obs_layout is not None else world
                spec = world_to_rapier_spec(w_snap, hidden_mechanism=None)
                sim_log.append(1)
                nom_row = self.rollout.simulate_one(spec, o.action, rate_hz=120)
                classify_native_contacts(w_snap, nom_row, wall_policy=wall_policy)
                bucket.obs_nominals.put(okey, nom_row)
            obs_dicts.append({
                "obs_id": o.obs_id,
                "label": o.label,
                "action": list(o.action),
                "timestamps": list(o.timestamps),
                "actor_path": o.actor_path,
                "end_pos": o.end_pos,
                "source_kind": o.source_kind,
            })
            obs_nom_rows.append(nom_row)
        return obs_dicts, obs_nom_rows

    def _get_revised_bank(
        self,
        bucket: _SessionBucket,
        world: WorldRepresentation,
        backend: str,
        actions: list[list[float]],
        rapier_spec: dict[str, Any],
        nom_rows: list[dict[str, Any]],
        obs_dicts: list[dict[str, Any]],
        obs_nom_rows: list[dict[str, Any]],
        *,
        nominal_key: str,
        obs_digest: str,
        wall_policy: str,
    ) -> tuple[dict[str, Any], bool, int]:
        ckpt_sha = self.neural.checkpoint_sha256() if backend == "neural_v6" else "NONE"
        # Include neural_support status in key so edits crossing neural envelope never hit stale entry!
        nsup_key = check_v6_neural_support(world)["status"] if backend == "neural_v6" else "na"
        rkey = _canon_hash({
            "nominal_key": nominal_key,
            "obs_digest": obs_digest,
            "backend": backend,
            "checkpoint_sha256": ckpt_sha,
            "wall_policy": wall_policy,
            "nsup_key": nsup_key,
        })
        cached = bucket.revised_banks.get(rkey)
        if cached is not None:
            return cached, True, 0

        t0 = time.perf_counter()
        neural_calls = 0
        if backend == "nominal":
            rev_rows = copy.deepcopy(nom_rows)
            unc = [0.06] * len(actions)
            inv = [0.0] * len(actions)
            meta = {
                "backend": "nominal",
                "checkpoint_sha256": "NONE",
                "revision_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "status": "native_rapier_nominal",
                "abstained": False,
            }
        elif backend == "analytical":
            if obs_dicts:
                secs = float(world.global_properties["seconds"].value)
                bg = _apply_analytical_spatial_valid_interval(
                    rapier_spec, nom_rows, obs_dicts, obs_nom_rows, horizon_seconds=secs
                )
                rev_rows = bg["rows"]
                unc = bg["uncertainties"]
                inv = [0.0] * len(actions)
                if bg["effect_detected"]:
                    for rr, nr in zip(rev_rows, nom_rows):
                        classify_revised_contacts(world, rr, nr, wall_policy=wall_policy)
            else:
                rev_rows = copy.deepcopy(nom_rows)
                unc = [0.06] * len(actions)
                inv = [0.0] * len(actions)
            meta = {
                "backend": "analytical",
                "checkpoint_sha256": "NONE",
                "revision_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "status": "spatial_residual_analytical",
                "abstained": False,
            }
        elif backend == "neural_v6":
            res = self.neural.revise_pool(
                world, rapier_spec, actions, nom_rows, obs_dicts, obs_nom_rows, wall_policy=wall_policy
            )
            rev_rows = res["rows"]
            unc = res["uncertainties"]
            inv = res["invalid_probs"]
            neural_calls = int(res.get("neural_calls", 0))
            meta = {
                "backend": "neural_v6",
                **res["neural_meta"],
                "abstained": res["abstained"],
                "abstention_reason": res["abstention_reason"],
                "support": res["support"],
            }
        else:
            raise ValueError(f"Unknown backend '{backend}'; expected one of {SUPPORTED_BACKENDS}")

        entry = {"rows": rev_rows, "unc": unc, "inv": inv, "meta": meta}
        bucket.revised_banks.put(rkey, entry)
        return entry, False, neural_calls

    def _update_visualization_pin(
        self,
        world: WorldRepresentation,
        obs: ObservationRecord,
        nom_row: dict[str, Any],
    ) -> dict[str, Any]:
        secs = float(world.global_properties["seconds"].value)
        ov = analyze_observation_overlap(
            obs.actor_path, obs.timestamps,
            nom_row["actor_path"], nom_row.get("timestamps"),
            horizon_seconds=secs,
        )
        max_err = float(ov["max_err_m"])
        end_err = float(ov["end_err_m"])
        trig_pos = ov["trigger_pos"]
        mean_res = ov["mean_residual_xyz"]

        actor = get_actor_entity(world)
        surprise = end_err > 0.05 or max_err > 0.06
        if surprise:
            mem_id = f"pin_obs_{obs.obs_id[:8]}"
            world.physical_memory.upsert(
                PhysicalMemoryEntry(
                    memory_id=mem_id,
                    entity_id=actor.entity_id,
                    entity_kind=actor.kind,
                    tags=["visualization_pin", "workspace_discrepancy", world.domain],
                    mechanism_signature="observed_discrepancy_pin_v2",
                    inferred_params={
                        "end_error_m": round(end_err, 4),
                        "max_error_m": round(max_err, 4),
                        "trigger_x": trig_pos[0],
                        "trigger_y": trig_pos[1],
                        "trigger_z": trig_pos[2],
                        "mean_res_x": mean_res[0],
                        "mean_res_z": mean_res[2],
                    },
                    latent_context=[trig_pos[0], trig_pos[2], mean_res[0], mean_res[2], round(end_err, 4)],
                    confidence=round(min(0.95, max(0.35, end_err / (end_err + 0.15))), 3),
                    evidence_obs_ids=[obs.obs_id],
                    learned_at_revision=world.revision,
                    epistemic_label="visualization_pin_only_not_model_input",
                )
            )
        return {
            "surprise_detected": surprise,
            "end_error_m": round(end_err, 4),
            "max_error_m": round(max_err, 4),
            "coverage_s": ov["coverage_s"],
            "coverage_ratio": ov["coverage_ratio"],
            "is_partial_clip": ov["is_partial"],
            "trigger_pos": trig_pos,
            "mean_residual_xz": [mean_res[0], mean_res[2]],
        }

    def _reconcile_reference_anomaly(self, world: WorldRepresentation, requested_anomaly: str) -> str | None:
        """Prevent silent carryover of synthetic probe observations across incompatible reference anomalies."""
        cur_prop = world.global_properties.get("reference_anomaly")
        prev_anomaly = str(cur_prop.value) if cur_prop is not None else "none"
        if prev_anomaly == requested_anomaly:
            return None

        # Clear ONLY synthetic simulator_probe observations from the prior incompatible reference mechanism!
        kept_obs = [o for o in world.observations if o.source_kind != "simulator_probe"]
        cleared_ids = {o.obs_id for o in world.observations if o.source_kind == "simulator_probe"}
        notice = None
        if cleared_ids:
            world.observations = kept_obs
            for mid in list(world.physical_memory.entries.keys()):
                entry = world.physical_memory.entries[mid]
                if any(oid in cleared_ids for oid in entry.evidence_obs_ids):
                    del world.physical_memory.entries[mid]
            notice = (
                f"Reference anomaly changed ({prev_anomaly} -> {requested_anomaly}); "
                f"cleared {len(cleared_ids)} probe observation(s) from the previous reference mechanism."
            )
        world.global_properties["reference_anomaly"] = EpistemicValue(
            requested_anomaly, "known", 0.0, "reference_harness"
        )
        world.refresh_revision()
        return notice

    def _build_response(
        self,
        world: WorldRepresentation,
        *,
        session_id: str,
        backend: str,
        anomaly: str,
        wall_policy: str,
        t_req_start: float,
        sim_log: list[int],
        inference: dict[str, Any] | None = None,
        observed: dict[str, Any] | None = None,
        probe_prior: list[list[float]] | None = None,
        prior_routes: list[dict[str, Any]] | None = None,
        evidence_cleared_notice: str | None = None,
    ) -> dict[str, Any]:
        bucket = self.cache.bucket(session_id)
        action_ids, actions = generate_workspace_candidates(world, n=128)
        rapier_spec = world_to_rapier_spec(world, hidden_mechanism=None)
        nom_rows, rollout_ms, nom_hit, nominal_key = self._get_nominal_bank(
            bucket, world, rapier_spec, actions, wall_policy, sim_log
        )
        obs_dicts, obs_nom_rows = self._get_obs_nominals(bucket, world, wall_policy, sim_log)
        obs_digest = self._obs_digest_no_goal(world)

        plans: dict[str, dict[str, Any]] = {}
        total_neural_calls = 0
        rev_hits: dict[str, bool] = {}
        for bk in SUPPORTED_BACKENDS:
            rev_entry, r_hit, n_calls = self._get_revised_bank(
                bucket, world, bk, actions, rapier_spec, nom_rows, obs_dicts, obs_nom_rows,
                nominal_key=nominal_key, obs_digest=obs_digest, wall_policy=wall_policy,
            )
            rev_hits[bk] = r_hit
            total_neural_calls += n_calls
            routes = score_and_rank_routes(
                world, action_ids, actions, rev_entry["rows"], rev_entry["unc"], rev_entry["inv"],
                include_paths=(bk == backend),
            )
            f_digest = _canon_hash([
                {"id": r["id"], "end": r["end_pos"], "pass": r["pred_pass"], "obs": r["obstacle"], "haz": r["hazard"]}
                for r in routes
            ])
            meta_copy = dict(rev_entry["meta"])
            meta_copy["revision_cache_hit"] = r_hit
            meta_copy["revision_ms_this_request"] = 0.0 if r_hit else meta_copy["revision_ms"]
            plans[bk] = {"routes": routes, "forecast_digest": f_digest, "meta": meta_copy}

        active = plans[backend]
        gs = get_goal_spec(world)
        goal_obj = {
            "target_xz": list(gs["target_xz"]),
            "radius_m": float(gs["radius_m"]),
            "half_extents_xz": list(gs["half_extents_xz"]),
            "predicate": gs["predicate"],
            "predicate_description": gs["predicate_description"],
            "is_vessel": bool(gs["is_vessel"]),
            "proximity_override_accepted": bool(gs["proximity_override_accepted"]),
            "label": gs["label"],
        }
        ckpt_sha = str(active["meta"].get("checkpoint_sha256", "NONE"))
        bound_digest = _canon_hash({
            "world_revision": world.revision,
            "observations_digest": _canon_hash([o.to_dict() for o in world.observations]),
            "backend": backend,
            "checkpoint_sha256": ckpt_sha,
            "anomaly": anomaly,
            "wall_policy": wall_policy,
            "goal": goal_obj,
            "forecast_digest": active["forecast_digest"],
        })

        # Store session-isolated validated forecast bank for instant warm verification!
        bucket.bound_banks.put(bound_digest, {
            "world_revision": world.revision,
            "backend": backend,
            "anomaly": anomaly,
            "wall_policy": wall_policy,
            "goal": goal_obj,
            "routes_by_id": {r["id"]: r for r in active["routes"]},
        })

        changes = None
        if prior_routes is not None:
            old_pass = {r["id"] for r in prior_routes if r["pred_pass"]}
            new_pass = {r["id"] for r in active["routes"] if r["pred_pass"]}
            changes = {
                "newly_invalidated_ids": sorted(old_pass - new_pass),
                "newly_rescued_ids": sorted(new_pass - old_pass),
                "top_changed": (prior_routes[0]["id"] != active["routes"][0]["id"]) if (prior_routes and active["routes"]) else False,
                "prior_top_id": prior_routes[0]["id"] if prior_routes else None,
                "new_top_id": active["routes"][0]["id"] if active["routes"] else None,
            }

        contenders = {}
        for bk in SUPPORTED_BACKENDS:
            top = plans[bk]["routes"][0]
            contenders[bk] = {
                "id": top["id"],
                "action": list(top["action"]),
                "dist_m": top["dist_m"],
                "pred_pass": top["pred_pass"],
                "predicate_satisfied": top["predicate_satisfied"],
                "overhang_m": top["overhang_m"],
                "obstacle": top["obstacle"],
                "hazard": top["hazard"],
                "wall_hit": top["wall_hit"],
                "floor_exit": top["floor_exit"],
                "contact_events": top["contact_events"],
                "pass_count": sum(1 for r in plans[bk]["routes"] if r["pred_pass"]),
                "ms": plans[bk]["meta"]["revision_ms_this_request"],
                "cold_revision_ms": plans[bk]["meta"]["revision_ms"],
                "status": plans[bk]["meta"].get("status", bk),
                "abstained": bool(plans[bk]["meta"].get("abstained", False)),
                "abstention_reason": plans[bk]["meta"].get("abstention_reason"),
            }

        native_support = check_native_sim_support(world)
        neural_support = check_v6_neural_support(world)
        server_total_ms = round((time.perf_counter() - t_req_start) * 1000.0, 2)
        fb = get_floor_bounds(world)
        simpls = list(world.global_properties.get("scene_simplifications", EpistemicValue([])).value or [])
        if fb["description"] not in simpls:
            simpls = [fb["description"]] + simpls
        provenance = dict(world.global_properties.get("source_provenance", EpistemicValue({})).value or {})

        active_obs_used = [
            {"obs_id": o.obs_id, "label": o.label, "source_kind": o.source_kind, "action": o.action}
            for o in world.observations[-4:]
        ]
        evidence_summary = {
            "active_observations_used_for_inference": active_obs_used,
            "total_observations_stored": len(world.observations),
            "stored_visualization_pins_count": len(world.physical_memory.entries),
            "pins_role": "visualization_only_not_model_input",
            "model_inference_note": (
                "Analytical and Neural v6 consume up to the 4 latest raw observations directly; "
                "stored 3D pins visualize where trajectories diverged and are not read by the model."
            ),
        }

        inferred_assumption = (
            _infer_clip1_drag_strip_from_obs(obs_dicts, obs_nom_rows, float(world.global_properties["seconds"].value))
            if obs_dicts else None
        )

        return {
            "world": world.to_dict(),
            "portable_scene": world_to_portable_scene(world),
            "goal": goal_obj,
            "floor_bounds": fb,
            "preflight": native_support["preflight"],
            "simplifications": simpls,
            "source_provenance": provenance,
            "backend": backend,
            "anomaly": anomaly,
            "wall_policy": wall_policy,
            "native_support": native_support,
            "support": neural_support,
            "backend_meta": {
                **active["meta"],
                "nominal_rollout_ms": round(rollout_ms, 2),
                "server_total_ms": server_total_ms,
            },
            "telemetry": {
                "server_total_ms": server_total_ms,
                "rollout_ms": round(rollout_ms, 2),
                "active_revision_ms": active["meta"]["revision_ms_this_request"],
                "sim_batch_sizes": list(sim_log),
                "sim_calls": int(sum(sim_log)),
                "neural_calls": total_neural_calls,
                "nominal_cache_hit": nom_hit,
                "revision_cache_hit": rev_hits[backend],
                "all_revision_cache_hits": rev_hits,
            },
            "evidence_summary": evidence_summary,
            "evidence_cleared_notice": evidence_cleared_notice,
            "inferred_assumption": inferred_assumption,
            "contenders": contenders,
            "routes": active["routes"],
            "forecast_digest": active["forecast_digest"],
            "bound_digest": bound_digest,
            "inference": inference,
            "observed": observed,
            "probe_prior": probe_prior,
            "changes": changes,
            "starter_scenes": [
                {"id": k, "title": v["title"], "default_anomaly": v.get("default_anomaly", "none")}
                for k, v in get_starter_scenes().items()
            ],
        }

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        t_req_start = time.perf_counter()
        sim_log: list[int] = []
        session_id = str(req.get("session_id", "default"))[:64]
        op = str(req.get("op", "start"))
        backend = str(req.get("backend", "neural_v6"))
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported backend '{backend}'")
        wall_policy = str(req.get("wall_policy", DEFAULT_WALL_POLICY))
        if wall_policy not in SUPPORTED_WALL_POLICIES:
            raise ValueError(f"Unsupported wall_policy '{wall_policy}'")

        if op == "start":
            starters = get_starter_scenes()
            scene_id = str(req.get("scene_id", "corridor_split"))
            if scene_id not in starters:
                raise ValueError(f"Unknown starter scene '{scene_id}'")
            scene_raw = copy.deepcopy(starters[scene_id])
            anomaly = str(req.get("anomaly", scene_raw.get("default_anomaly", "rough_patch")))
            scene_raw["reference_anomaly"] = anomaly
            world = scene_dict_to_world(scene_raw)
            return self._build_response(
                world, session_id=session_id, backend=backend, anomaly=anomaly,
                wall_policy=wall_policy, t_req_start=t_req_start, sim_log=sim_log,
            )

        if op == "auto_explore_video":
            return _auto_explore_video_impl(req, t_req_start=t_req_start)

        if op == "import_scene":
            raw = req.get("data")
            if isinstance(raw, str):
                raw = json.loads(raw)
            world = scene_dict_to_world(raw)
            saved_anom = str(world.global_properties.get("reference_anomaly", EpistemicValue("none")).value)
            # Preserve saved nondefault reference selection unless caller explicitly forces a different anomaly
            anomaly = str(req["anomaly"]) if ("anomaly" in req and req["anomaly"] is not None) else saved_anom
            notice = self._reconcile_reference_anomaly(world, anomaly)
            return self._build_response(
                world, session_id=session_id, backend=backend, anomaly=anomaly,
                wall_policy=wall_policy, t_req_start=t_req_start, sim_log=sim_log,
                evidence_cleared_notice=notice,
            )

        world = scene_dict_to_world(req["world"])
        saved_anom = str(world.global_properties.get("reference_anomaly", EpistemicValue("none")).value)
        anomaly = str(req.get("anomaly", saved_anom))

        if op == "replan":
            notice = self._reconcile_reference_anomaly(world, anomaly)
            return self._build_response(
                world, session_id=session_id, backend=backend, anomaly=anomaly,
                wall_policy=wall_policy, t_req_start=t_req_start, sim_log=sim_log,
                evidence_cleared_notice=notice,
            )

        if op == "edit":
            notice = self._reconcile_reference_anomaly(world, anomaly)
            edits = req.get("edits", {})
            # Use warm session cache for prior_routes if available (never force extra rollout on goal-only edit!)
            bucket = self.cache.bucket(session_id)
            before_plan = self._build_response(
                world, session_id=session_id, backend=backend, anomaly=anomaly,
                wall_policy=wall_policy, t_req_start=t_req_start, sim_log=sim_log,
            )
            entity_edits: list[dict[str, Any]] = []
            actor = get_actor_entity(world)
            goal_e = get_goal_entity(world)

            if "goal_xz" in edits and edits["goal_xz"] is not None:
                gx, gz = _vec(edits["goal_xz"], 2, -50.0, 50.0, "goal_xz")
                goal_e.pose[0], goal_e.pose[2] = gx, gz
                entity_edits.append({"entity_id": goal_e.entity_id, "pose_xz": [gx, gz]})
            if "goal_radius_m" in edits and edits["goal_radius_m"] is not None:
                gr = _num(edits["goal_radius_m"], 0.08, 3.0, "goal_radius_m")
                goal_e.properties["radius_m"] = EpistemicValue(gr, "known", 0.0, "user_objective")
                if "goal_half_extents_xz" not in edits or edits["goal_half_extents_xz"] is None:
                    goal_e.size = [gr * 2.0, 0.04, gr * 2.0]
                    goal_e.properties["half_extents_xz"] = EpistemicValue([gr, gr], "known", 0.0, "user_objective")
                entity_edits.append({"entity_id": goal_e.entity_id, "radius_m": gr})
            if "goal_half_extents_xz" in edits and edits["goal_half_extents_xz"] is not None:
                ghe = _vec(edits["goal_half_extents_xz"], 2, 0.06, 5.0, "goal_half_extents_xz")
                goal_e.properties["half_extents_xz"] = EpistemicValue(ghe, "known", 0.0, "user_objective")
                goal_e.size = [ghe[0] * 2.0, 0.04, ghe[1] * 2.0]
                entity_edits.append({"entity_id": goal_e.entity_id, "half_extents_xz": ghe})
            if "goal_predicate" in edits and edits["goal_predicate"] is not None:
                gp_val = str(edits["goal_predicate"])
                if gp_val not in SUPPORTED_GOAL_PREDICATES:
                    raise ValueError(f"Unsupported goal_predicate '{gp_val}'; expected one of {SUPPORTED_GOAL_PREDICATES}.")
                goal_e.properties["predicate"] = EpistemicValue(gp_val, "known", 0.0, "user_objective")
                entity_edits.append({"entity_id": goal_e.entity_id, "predicate": gp_val})
            if "goal_is_vessel" in edits and edits["goal_is_vessel"] is not None:
                goal_e.properties["is_vessel"] = EpistemicValue(bool(edits["goal_is_vessel"]), "known", 0.0, "user_objective")
            if edits.get("accept_proximity_override"):
                goal_e.properties["predicate"] = EpistemicValue("center_near", "known", 0.0, "user_accepted_proximity")
                goal_e.properties["proximity_override_accepted"] = EpistemicValue(True, "known", 0.0, "user_accepted_proximity")
                entity_edits.append({"entity_id": goal_e.entity_id, "predicate": "center_near", "proximity_override_accepted": True})
            if "goal_label" in edits and edits["goal_label"]:
                goal_e.name = str(edits["goal_label"])[:64]
                entity_edits.append({"entity_id": goal_e.entity_id, "label": goal_e.name})
            if "set_entity_role" in edits and edits["set_entity_role"] is not None:
                for sr in (edits["set_entity_role"] if isinstance(edits["set_entity_role"], list) else [edits["set_entity_role"]]):
                    eid = str(sr["entity_id"])
                    new_role = str(sr["role"])
                    if eid not in world.entities or world.entities[eid].dynamic or world.entities[eid].kind == "goal_zone":
                        raise ValueError(f"Cannot change role of '{eid}'")
                    ent = world.entities[eid]
                    if new_role == "hazard":
                        ent.kind = "hazard_zone"
                        ent.tags = ["hazard", "forbidden"]
                        ent.properties["hx"] = EpistemicValue(round(ent.size[0] * 0.5, 4), "known", 0.0, "user_edit")
                        ent.properties["hz"] = EpistemicValue(round(ent.size[2] * 0.5, 4), "known", 0.0, "user_edit")
                    elif new_role == "wall":
                        if ent.kind == "hazard_zone":
                            ent.kind = "Box"
                        ent.tags = ["static", "wall"]
                    elif new_role == "obstacle":
                        if ent.kind == "hazard_zone":
                            ent.kind = "Box"
                        ent.tags = ["static", "obstacle"]
                    else:
                        raise ValueError(f"Unsupported entity role '{new_role}'")
                    entity_edits.append({"entity_id": eid, "role": new_role})
            if "mass_kg" in edits and edits["mass_kg"] is not None:
                m = _num(edits["mass_kg"], 0.1, 30.0, "mass_kg")
                actor.properties["mass_kg"].value = m
                actor.properties["mass_kg"].provenance = "user_edit"
                entity_edits.append({"entity_id": actor.entity_id, "mass_kg": m})
            if "floor_friction" in edits and edits["floor_friction"] is not None:
                ff = _num(edits["floor_friction"], 0.02, 1.2, "floor_friction")
                world.global_properties["floor_friction"].value = ff
                actor.properties["friction"].value = ff
            if "move_actor" in edits and edits["move_actor"] is not None:
                ax, az = _vec(edits["move_actor"], 2, -50.0, 50.0, "move_actor")
                actor.pose[0] = ax
                actor.pose[2] = az
                entity_edits.append({"entity_id": actor.entity_id, "pose_xz": [ax, az]})
            if "remove_entity" in edits and edits["remove_entity"] is not None:
                rem_id = str(edits["remove_entity"])
                if rem_id in world.entities and not world.entities[rem_id].dynamic and world.entities[rem_id].kind != "goal_zone":
                    rem_name = world.entities[rem_id].name
                    del world.entities[rem_id]
                    entity_edits.append({"entity_id": rem_id, "removed_visual_only": True})
                    simpl_prop = world.global_properties.get("scene_simplifications")
                    cur_s = list(simpl_prop.value) if (simpl_prop and isinstance(simpl_prop.value, list)) else []
                    cur_s.append(f"User excluded '{rem_name}' ({rem_id}) from solid collision geometry (visual only).")
                    world.global_properties["scene_simplifications"] = EpistemicValue(cur_s, "known", 0.0, "user_edit")
            if "move_obstacle" in edits and edits["move_obstacle"] is not None:
                mo = edits["move_obstacle"]
                oid = str(mo["entity_id"])
                if oid not in world.entities or world.entities[oid].dynamic or world.entities[oid].kind in ("goal_zone", "hazard_zone"):
                    raise ValueError(f"Unknown static obstacle '{oid}'")
                ox, oz = _vec(mo["pos_xz"], 2, -50.0, 50.0, "pos_xz")
                world.entities[oid].pose[0] = ox
                world.entities[oid].pose[2] = oz
                entity_edits.append({"entity_id": oid, "pos_xz": [ox, oz]})
            if "add_obstacle" in edits and edits["add_obstacle"] is not None:
                ao = edits["add_obstacle"]
                ox, oz = _vec(ao["pos_xz"], 2, -50.0, 50.0, "add_obstacle.pos_xz")
                sz = _vec(ao.get("size", [0.45, 0.70, 0.55]), 3, 0.1, 6.0, "add_obstacle.size")
                new_id = f"obs_user_{len(world.entities) + 1:02d}"
                world.entities[new_id] = EntityState(
                    entity_id=new_id,
                    name=str(ao.get("name", "Added Block"))[:40],
                    kind="Box",
                    dynamic=False,
                    pose=[ox, sz[1] * 0.5, oz, 0.0, 0.0, 0.0],
                    size=sz,
                    properties={
                        "friction": EpistemicValue(0.25, "assumed", 0.1, "user_edit"),
                        "bounce": EpistemicValue(0.55, "assumed", 0.1, "user_edit"),
                    },
                    tags=["static", "obstacle", "user_added"],
                )
                entity_edits.append({"entity_id": new_id, "added_at": [ox, oz]})

            world.refresh_revision()
            br_id = f"br_{uuid4().hex[:6]}"
            world.branches[br_id] = BranchRecord(
                branch_id=br_id,
                label=str(edits.get("label", "Edited branch"))[:48],
                parent_branch_id=world.active_branch_id,
                world_revision=world.revision,
                intervention=InterventionSpec(f"int_{uuid4().hex[:6]}", "Interactive workspace edit", entity_edits=entity_edits),
            )
            world.active_branch_id = br_id
            return self._build_response(
                world, session_id=session_id, backend=backend, anomaly=anomaly,
                wall_policy=wall_policy, t_req_start=t_req_start, sim_log=sim_log,
                prior_routes=before_plan["routes"], evidence_cleared_notice=notice,
            )

        if op == "verify":
            # Gate native simulation support FIRST: block verification if native engine cannot simulate the scene!
            native_sup = check_native_sim_support(world)
            ticket = req.get("ticket", {})
            action_id = str(ticket.get("action_id", ""))
            action_req = _vec(ticket.get("action"), 3, -25.0, 25.0, "ticket.action")
            expected_bound = str(ticket.get("bound_digest", ""))
            use_ref = bool(req.get("reference", True))
            execution_mode = "reference_simulation" if use_ref else "nominal_simulation"
            anomaly_executed = anomaly if use_ref else "none"

            if not native_sup["supported"]:
                return {
                    "verification_blocked": True,
                    "status": native_sup["status"],
                    "verified_pass": False,
                    "rate_agreed": False,
                    "reasons": native_sup["reasons"],
                    "can_accept_proximity": bool(native_sup.get("can_accept_proximity", False)),
                    "preview_note": native_sup["preview_note"],
                    "rates": [],
                    "ticket": {
                        "action_id": action_id,
                        "action": action_req,
                        "world_revision": world.revision,
                        "bound_digest": expected_bound,
                        "backend": backend,
                        "execution_mode": execution_mode,
                        "anomaly_executed": anomaly_executed,
                        "wall_policy": wall_policy,
                    },
                    "telemetry": {
                        "server_total_ms": round((time.perf_counter() - t_req_start) * 1000.0, 2),
                        "sim_batch_sizes": [],
                        "sim_calls": 0,
                        "neural_calls": 0,
                        "verify_cache_hit": False,
                    },
                }

            # Check session-isolated bound cache first -> warm verify runs ONLY the 2 native checks!
            bucket = self.cache.bucket(session_id)
            cached_bound = bucket.bound_banks.get(expected_bound)
            verify_cache_hit = False
            matched_route = None
            gs = get_goal_spec(world)
            cur_goal = {
                "target_xz": list(gs["target_xz"]),
                "radius_m": float(gs["radius_m"]),
                "half_extents_xz": list(gs["half_extents_xz"]),
                "predicate": gs["predicate"],
                "predicate_description": gs["predicate_description"],
                "is_vessel": bool(gs["is_vessel"]),
                "proximity_override_accepted": bool(gs["proximity_override_accepted"]),
                "label": gs["label"],
            }
            if (
                cached_bound is not None
                and cached_bound["world_revision"] == world.revision
                and cached_bound["backend"] == backend
                and cached_bound["anomaly"] == anomaly
                and cached_bound["wall_policy"] == wall_policy
                and cached_bound["goal"] == cur_goal
            ):
                verify_cache_hit = True
                matched_route = cached_bound["routes_by_id"].get(action_id)
            else:
                # Cold start / cache miss: rebuild safely and verify exact bound_digest!
                current = self._build_response(
                    world, session_id=session_id, backend=backend, anomaly=anomaly,
                    wall_policy=wall_policy, t_req_start=t_req_start, sim_log=sim_log,
                )
                if current["bound_digest"] != expected_bound:
                    raise ValueError(
                        "Stale or mismatched verification ticket (world, evidence, goal, backend, wall policy, or anomaly changed)."
                    )
                matched_route = next((r for r in current["routes"] if r["id"] == action_id), None)

            if matched_route is None:
                raise ValueError(f"Action '{action_id}' not found in current bound forecast bank.")
            canonical_action = [float(x) for x in matched_route["action"]]
            # Strict exact canonical command check (1e-9, rejects +0.0009 tampering!)
            if any(abs(a - b) > 1e-9 for a, b in zip(canonical_action, action_req)):
                raise ValueError(
                    f"Ticket action {action_req} does not match canonical bound command {canonical_action}."
                )

            hidden = build_hidden_reference_mechanism(world, anomaly) if use_ref else None
            spec = world_to_rapier_spec(world, hidden_mechanism=hidden)

            rates_out = []
            sim_120 = None
            for hz in (120, 240):
                sim_log.append(1)
                row = self.rollout.simulate_one(spec, canonical_action, rate_hz=hz)
                classify_native_contacts(world, row, wall_policy=wall_policy)
                if hz == 120:
                    sim_120 = row
                pe = evaluate_goal_predicate(
                    world,
                    row["end_pos"],
                    end_rot=row.get("end_rot"),
                    orientation_known=True,
                )
                dist = float(pe["dist_m"])
                haz = bool(row["forbidden_hit"])
                obs = bool(row["obstacle_hit"])
                wall_hit = bool(row["wall_hit"])
                floor_exit = bool(row.get("floor_exit", False))
                passed = bool(pe["satisfied"] and (not haz) and (not obs) and (not floor_exit))
                rates_out.append({
                    "hz": hz,
                    "distance_m": round(dist, 4),
                    "predicate": pe["predicate"],
                    "predicate_satisfied": bool(pe["satisfied"]),
                    "center_near": bool(pe["center_near"]),
                    "center_inside_box": bool(pe["center_inside_box"]),
                    "footprint_inside_box": bool(pe["footprint_inside_box"]),
                    "footprint_exact": bool(pe["footprint_exact"]),
                    "projected_half_xz": pe["projected_half_xz"],
                    "end_tilt_deg": pe["end_tilt_deg"],
                    "end_rot": row.get("end_rot"),
                    "overhang_m": float(pe["overhang_m"]),
                    "hazard": haz,
                    "obstacle": obs,
                    "wall_hit": wall_hit,
                    "floor_exit": floor_exit,
                    "contact_events": row["contact_events"],
                    "passed": passed,
                })
            verified_pass = all(r["passed"] for r in rates_out)
            rate_agreed = rates_out[0]["passed"] == rates_out[1]["passed"]
            receipt_body = {
                "action_id": action_id,
                "action": canonical_action,
                "world_revision": world.revision,
                "bound_digest": expected_bound,
                "backend": backend,
                "execution_mode": execution_mode,
                "anomaly_executed": anomaly_executed,
                "wall_policy": wall_policy,
                "goal_predicate": gs["predicate"],
            }
            receipt_body["receipt_sha256"] = _canon_hash(receipt_body)
            return {
                "verification_blocked": False,
                "status": "verified_pass" if verified_pass else ("rate_sensitive" if not rate_agreed else "verified_fail"),
                "ticket": receipt_body,
                "goal_predicate": gs["predicate"],
                "goal_predicate_description": gs["predicate_description"],
                "reference": use_ref,
                "execution_mode": execution_mode,
                "anomaly": anomaly_executed,
                "wall_policy": wall_policy,
                "predicted_pass_before_verify": matched_route["pred_pass"],
                "verified_pass": verified_pass,
                "rate_agreed": rate_agreed,
                "rates": rates_out,
                "actual_path": [[round(float(c), 4) for c in p] for p in sim_120["actor_path"]],
                "actual_timestamps": [float(t) for t in sim_120["timestamps"]],
                "actual_end_pos": [round(float(c), 4) for c in sim_120["end_pos"]],
                "telemetry": {
                    "server_total_ms": round((time.perf_counter() - t_req_start) * 1000.0, 2),
                    "sim_batch_sizes": list(sim_log),
                    "sim_calls": int(sum(sim_log)),
                    "neural_calls": 0,
                    "verify_cache_hit": verify_cache_hit,
                },
            }

        if op == "compare_planners":
            # Evaluate nominal, analytical, and neural_v6 on the SAME observations & 128-action bank,
            # deduplicate identical recommended actions, and replay each unique choice at 120 & 240 Hz!
            notice = self._reconcile_reference_anomaly(world, anomaly)
            native_sup = check_native_sim_support(world)
            use_ref = bool(req.get("reference", True))
            anomaly_executed = anomaly if use_ref else "none"
            plan_resp = self._build_response(
                world, session_id=session_id, backend=backend, anomaly=anomaly,
                wall_policy=wall_policy, t_req_start=t_req_start, sim_log=sim_log,
                evidence_cleared_notice=notice,
            )
            contenders = plan_resp["contenders"]
            gs = plan_resp["goal"]

            # Group identical action_ids so ties are deduplicated and explicitly shown!
            action_to_backends: dict[str, list[str]] = {}
            for bk in SUPPORTED_BACKENDS:
                aid = contenders[bk]["id"]
                action_to_backends.setdefault(aid, []).append(bk)

            replays_by_action: dict[str, dict[str, Any]] = {}
            if native_sup["supported"]:
                hidden = build_hidden_reference_mechanism(world, anomaly) if use_ref else None
                spec = world_to_rapier_spec(world, hidden_mechanism=hidden)
                for aid, bks in action_to_backends.items():
                    canonical_action = [float(x) for x in contenders[bks[0]]["action"]]
                    rates_out = []
                    for hz in (120, 240):
                        sim_log.append(1)
                        row = self.rollout.simulate_one(spec, canonical_action, rate_hz=hz)
                        classify_native_contacts(world, row, wall_policy=wall_policy)
                        pe = evaluate_goal_predicate(
                            world,
                            row["end_pos"],
                            end_rot=row.get("end_rot"),
                            orientation_known=True,
                        )
                        haz = bool(row["forbidden_hit"])
                        obs = bool(row["obstacle_hit"])
                        wall_hit = bool(row["wall_hit"])
                        floor_exit = bool(row.get("floor_exit", False))
                        passed = bool(pe["satisfied"] and (not haz) and (not obs) and (not floor_exit))
                        rates_out.append({
                            "hz": hz,
                            "distance_m": round(float(pe["dist_m"]), 4),
                            "predicate": pe["predicate"],
                            "predicate_satisfied": bool(pe["satisfied"]),
                            "footprint_exact": bool(pe["footprint_exact"]),
                            "projected_half_xz": pe["projected_half_xz"],
                            "end_tilt_deg": pe["end_tilt_deg"],
                            "overhang_m": float(pe["overhang_m"]),
                            "hazard": haz,
                            "obstacle": obs,
                            "wall_hit": wall_hit,
                            "floor_exit": floor_exit,
                            "contact_events": row["contact_events"],
                            "passed": passed,
                        })
                    replays_by_action[aid] = {
                        "verified_pass": all(r["passed"] for r in rates_out),
                        "rate_agreed": rates_out[0]["passed"] == rates_out[1]["passed"],
                        "rates": rates_out,
                    }

            rows_out = []
            for bk in SUPPORTED_BACKENDS:
                c = contenders[bk]
                aid = c["id"]
                tied = [other for other in action_to_backends[aid] if other != bk]
                meas = replays_by_action.get(aid)
                abstained = bool(c["abstained"])
                if not native_sup["supported"]:
                    summary = "BLOCKED"
                elif abstained:
                    # NEVER conflate model abstention with a neural pass!
                    summary = "ABSTAINED"
                elif meas and meas["verified_pass"]:
                    summary = "TIE_PASS" if tied else "PASS"
                elif meas and not meas["rate_agreed"]:
                    summary = "RATE_SENSITIVE"
                else:
                    summary = "TIE_FAIL" if tied else "FAIL"
                rows_out.append({
                    "backend": bk,
                    "action_id": aid,
                    "action": c["action"],
                    "tied_with": tied,
                    "abstained": abstained,
                    "fallback_only": abstained,
                    "fallback_nominal_verified_pass": (bool(meas["verified_pass"]) if (abstained and meas) else None),
                    "abstention_reason": c.get("abstention_reason"),
                    "predicted": {
                        "dist_m": c["dist_m"],
                        "pred_pass": c["pred_pass"],
                        "predicate_satisfied": c["predicate_satisfied"],
                        "overhang_m": c["overhang_m"],
                        "obstacle": c["obstacle"],
                        "hazard": c["hazard"],
                        "wall_hit": c["wall_hit"],
                        "floor_exit": c["floor_exit"],
                        "contact_events": c["contact_events"],
                    },
                    "measured": meas,
                    "verdict_summary": summary,
                })

            return {
                "world_revision": world.revision,
                "bound_digest": plan_resp["bound_digest"],
                "goal": gs,
                "anomaly": anomaly_executed,
                "wall_policy": wall_policy,
                "observation_count": len(world.observations),
                "verification_blocked": not native_sup["supported"],
                "block_reasons": native_sup["reasons"],
                "unique_actions_replayed": sorted(action_to_backends.keys()),
                "comparisons": rows_out,
                "telemetry": {
                    "server_total_ms": round((time.perf_counter() - t_req_start) * 1000.0, 2),
                    "sim_batch_sizes": list(sim_log),
                    "sim_calls": int(sum(sim_log)),
                    "neural_calls": plan_resp["telemetry"]["neural_calls"],
                },
            }

        if op == "predict_single_action":
            # Predict a single held-out launch across nominal, analytical, and neural_v6 BEFORE reading outcome!
            notice = self._reconcile_reference_anomaly(world, anomaly)
            source_world_rev = world.revision
            source_scene_dig = _source_scene_digest(world)
            obs_dig = _canon_hash([o.to_dict() for o in world.observations])
            action_req = _vec(req.get("action"), 3, -25.0, 25.0, "action")
            start_xz = req.get("start_pos_xz")
            prefix_cutoff_s = _num(req.get("prefix_cutoff_s", 0.0), 0.0, 10.0, "prefix_cutoff_s")
            source_kind = _resolve_conservative_source_kind(world, req.get("source_kind"))
            calib_payload = req.get("calibration")
            calibration_required = calib_payload is not None
            if calib_payload is not None:
                calibration_digest = _canon_hash(_to_float_tree(calib_payload))
            else:
                prov_val = world.global_properties.get("source_provenance")
                calibration_digest = _canon_hash(_to_float_tree(prov_val.value if prov_val is not None else {}))

            w_eval = copy.deepcopy(world)
            actor = get_actor_entity(w_eval)
            if start_xz is not None:
                sx, sz = _vec(start_xz, 2, -50.0, 50.0, "start_pos_xz")
                actor.pose[0] = sx
                actor.pose[2] = sz
                w_eval.refresh_revision()

            bucket = self.cache.bucket(session_id)
            spec_nom = world_to_rapier_spec(w_eval, hidden_mechanism=None)
            sim_log.append(1)
            nom_row = self.rollout.simulate_one(spec_nom, action_req, rate_hz=120)
            classify_native_contacts(w_eval, nom_row, wall_policy=wall_policy)

            obs_dicts, obs_nom_rows = self._get_obs_nominals(bucket, w_eval, wall_policy, sim_log)
            cmd_compat = check_command_compatibility(action_req)
            neural_sup = check_v6_neural_support(w_eval)
            native_sup = check_native_sim_support(w_eval)
            secs = float(w_eval.global_properties["seconds"].value)

            preds: dict[str, dict[str, Any]] = {}
            # 1. Nominal Rapier
            preds["nominal"] = {
                "backend": "nominal",
                "abstained": False,
                "abstention_reason": None,
                "fallback_only": False,
                "actor_path": [[round(float(c), 4) for c in p] for p in nom_row["actor_path"]],
                "timestamps": [float(t) for t in nom_row["timestamps"]],
                "end_pos": [round(float(c), 4) for c in nom_row["end_pos"]],
            }

            # 2. Analytical spatial residual (strictly over valid observation interval — NEVER padded tail!)
            if obs_dicts:
                bg = _apply_analytical_spatial_valid_interval(
                    spec_nom, [nom_row], obs_dicts, obs_nom_rows, horizon_seconds=secs
                )
                ana_row = bg["rows"][0]
                ana_ts = [round(secs * i / max(1, len(ana_row["actor_path"]) - 1), 4) for i in range(len(ana_row["actor_path"]))]
                preds["analytical"] = {
                    "backend": "analytical",
                    "abstained": False,
                    "abstention_reason": None,
                    "fallback_only": False,
                    "actor_path": [[round(float(c), 4) for c in p] for p in ana_row["actor_path"]],
                    "timestamps": ana_ts,
                    "end_pos": [round(float(c), 4) for c in ana_row["end_pos"]],
                }
            else:
                preds["analytical"] = {**preds["nominal"], "backend": "analytical"}

            # 3. Frozen Neural v6 (strict shape/mass/size/speed/coverage gating — NEVER auto-rescales!)
            neural_calls = 0
            if not cmd_compat["compatible"]:
                preds["neural_v6"] = {
                    **preds["nominal"],
                    "backend": "neural_v6",
                    "abstained": True,
                    "fallback_only": True,
                    "abstention_reason": "Held-out launch velocity outside v6 envelope: " + "; ".join(cmd_compat["reasons"]),
                }
            else:
                n_res = self.neural.revise_pool(
                    w_eval, spec_nom, [action_req], [nom_row], obs_dicts, obs_nom_rows, wall_policy=wall_policy
                )
                neural_calls = int(n_res.get("neural_calls", 0))
                n_row = n_res["rows"][0]
                n_ts = [round(secs * i / max(1, len(n_row["actor_path"]) - 1), 4) for i in range(len(n_row["actor_path"]))]
                preds["neural_v6"] = {
                    "backend": "neural_v6",
                    "abstained": bool(n_res["abstained"]),
                    "abstention_reason": n_res.get("abstention_reason"),
                    "fallback_only": bool(n_res["abstained"]),
                    "actor_path": [[round(float(c), 4) for c in p] for p in n_row["actor_path"]],
                    "timestamps": n_ts,
                    "end_pos": [round(float(c), 4) for c in n_row["end_pos"]],
                }

            # Audit physical support/contact consistency for every backend (NEVER clamp Y or widen table!)
            for bk in SUPPORTED_BACKENDS:
                pr = preds[bk]
                aud = audit_forecast_physical_consistency(
                    w_eval, nom_row, pr["actor_path"], pr["timestamps"], backend=bk, wall_policy=wall_policy
                )
                pr.update(aud)

            # Simple Clip 1 displacement replay baseline (shifted from Clip 1 start to Clip 2 execution start; ZERO Clip 2 future!)
            baseline_clip1_replay = None
            if obs_dicts:
                o_last = obs_dicts[-1]
                o_path = o_last.get("actor_path") or []
                o_ts = o_last.get("timestamps") or []
                if len(o_path) >= 2 and len(o_ts) == len(o_path):
                    ox0, _, oz0 = float(o_path[0][0]), float(o_path[0][1]), float(o_path[0][2])
                    ax0, ay0, az0 = float(actor.pose[0]), float(actor.pose[1]), float(actor.pose[2])
                    rep_path = [
                        [round(ax0 + (float(p[0]) - ox0), 4), round(ay0, 4), round(az0 + (float(p[2]) - oz0), 4)]
                        for p in o_path
                    ]
                    baseline_clip1_replay = {
                        "label": "Clip 1 replay (shifted displacement)",
                        "actor_path": rep_path,
                        "timestamps": [round(float(t), 4) for t in o_ts],
                        "end_pos": rep_path[-1],
                    }

            # Separate native Rapier replay under Clip-1-inferred drag assumption (always computed when Clip 1
            # reveals localized slowdown, keeping +1 sim cost explicit and separate from 0-extra-sim primaries!)
            inferred_strip = _infer_clip1_drag_strip_from_obs(obs_dicts, obs_nom_rows, secs) if obs_dicts else None
            any_invalid = any(not preds[bk]["physically_valid"] for bk in ("analytical", "neural_v6"))
            native_revised_replay = None
            if inferred_strip is not None:
                t_rep0 = time.perf_counter()
                spec_rep = world_to_rapier_spec(w_eval, hidden_mechanism=inferred_strip)
                sim_log.append(1)
                rep_row = self.rollout.simulate_one(spec_rep, action_req, rate_hz=120)
                classify_native_contacts(w_eval, rep_row, wall_policy=wall_policy)
                rep_ms = round((time.perf_counter() - t_rep0) * 1000.0, 2)
                native_revised_replay = {
                    "label": "Inferred patch replay (Clip 1 assumption)",
                    "actor_path": [[round(float(c), 4) for c in p] for p in rep_row["actor_path"]],
                    "timestamps": [float(t) for t in rep_row["timestamps"]],
                    "end_pos": [round(float(c), 4) for c in rep_row["end_pos"]],
                    "predicted_fall": bool(rep_row.get("floor_exit", False)),
                    "inferred_strip": inferred_strip,
                    "triggered_by_invalidation": any_invalid,
                    "extra_sim_calls": 1,
                    "replay_ms": rep_ms,
                }

            # Optional separate what-if replay using a user-edited assumption (kept strictly separate from inferred!)
            edited_assumption = _sanitize_assumption_spec(req.get("edited_assumption"))
            rec_sha256 = _sanitize_content_sha256(req.get("recording_content_sha256"))
            evidence_digests = _get_evidence_recording_digests(world)
            is_in_evidence = bool(rec_sha256 and rec_sha256 in evidence_digests)

            previewed_before_commit = bool(req.get("previewed_before_commit", False)) or is_in_evidence
            exploratory_reason = str(req.get("exploratory_reason") or "").strip() or None
            req_attempt_kind = str(req.get("attempt_kind") or "blind_first_attempt").strip()
            if is_in_evidence:
                attempt_kind = "evidence_reconstruction"
                exploratory_reason = "recording_already_in_evidence"
            elif previewed_before_commit or exploratory_reason or req_attempt_kind != "blind_first_attempt":
                attempt_kind = "exploratory_rerun"
            else:
                attempt_kind = "blind_first_attempt"
            launch_vel_src = str(req.get("launch_velocity_source") or "unknown").strip()
            if launch_vel_src not in ("measured_prefix", "manual_override", "unknown"):
                launch_vel_src = "unknown"

            edited_assumption_replay = None
            if edited_assumption is not None and not _assumptions_equal(edited_assumption, inferred_strip):
                edited_after_rev = (
                    bool(edited_assumption.get("edited_after_reveal", False))
                    or previewed_before_commit
                    or (attempt_kind != "blind_first_attempt")
                )
                edited_assumption["edited_after_reveal"] = edited_after_rev
                mech_edit = edited_assumption if (edited_assumption["enabled"] and edited_assumption["extra_decel"] > 0.0) else None
                t_ed0 = time.perf_counter()
                spec_ed = world_to_rapier_spec(w_eval, hidden_mechanism=mech_edit)
                sim_log.append(1)
                ed_row = self.rollout.simulate_one(spec_ed, action_req, rate_hz=120)
                classify_native_contacts(w_eval, ed_row, wall_policy=wall_policy)
                ed_ms = round((time.perf_counter() - t_ed0) * 1000.0, 2)
                edited_assumption_replay = {
                    "label": (
                        "Edited assumption what-if (POST-REVEAL — NOT BLIND)"
                        if edited_after_rev
                        else "Frozen user-edited assumption (pre-reveal)"
                    ),
                    "actor_path": [[round(float(c), 4) for c in p] for p in ed_row["actor_path"]],
                    "timestamps": [float(t) for t in ed_row["timestamps"]],
                    "end_pos": [round(float(c), 4) for c in ed_row["end_pos"]],
                    "predicted_fall": bool(ed_row.get("floor_exit", False)),
                    "assumption": edited_assumption,
                    "edited_after_reveal": edited_after_rev,
                    "extra_sim_calls": 1,
                    "replay_ms": ed_ms,
                }

            # Explicit pre-reveal selection (committed BEFORE seeing Clip 2 outcome!)
            if (not preds["neural_v6"]["abstained"]) and preds["neural_v6"]["physically_valid"]:
                pre_primary = "neural_v6"
                pre_note = "Neural v6 (0.47M) is in-envelope and physically valid."
            elif preds["analytical"]["physically_valid"]:
                pre_primary = "analytical"
                pre_note = "Neural v6 abstained or invalidated; primary selection falls back to Analytical spatial."
            else:
                pre_primary = "nominal"
                if any_invalid and native_revised_replay is not None:
                    pre_note = (
                        "Both revised primaries invalidated (inherited fall over solid table); "
                        "primary falls back to Nominal (native fall), with separate Clip-1 inferred native replay (+1 sim) available."
                    )
                else:
                    pre_note = "Revised primaries unavailable; primary selection falls back to Nominal Rapier."

            pre_reveal_rec = {
                "primary_backend": pre_primary,
                "primary_predicted_fall": bool(preds[pre_primary].get("predicted_fall", False)),
                "inferred_replay_available": native_revised_replay is not None,
                "inferred_replay_triggered_by_invalidation": bool(any_invalid and native_revised_replay is not None),
                "note": pre_note,
            }

            # Build plain-English pre-reveal consequential disagreement summary (never invents a selection rule!)
            floor_mu = float(w_eval.global_properties.get("floor_friction", EpistemicValue(0.21)).value)
            nom_fall = bool(preds["nominal"].get("predicted_fall", False))
            nom_end = preds["nominal"]["end_pos"]
            consequential_disagreement: dict[str, Any] = {"has_disagreement": False, "kind": None, "outcomes": []}
            if native_revised_replay is not None and inferred_strip is not None:
                rep_fall = bool(native_revised_replay.get("predicted_fall", False))
                rep_end = native_revised_replay["end_pos"]
                sep_m = math.hypot(float(nom_end[0]) - float(rep_end[0]), float(nom_end[2]) - float(rep_end[2]))
                ib = inferred_strip["box"]
                if nom_fall != rep_fall:
                    consequential_disagreement = {
                        "has_disagreement": True,
                        "kind": "fall_vs_stop",
                        "headline": (
                            "Nominal surface predicts a fall off the table; Clip-1 rough patch predicts a stop on the table."
                            if nom_fall and not rep_fall
                            else "Nominal surface predicts a stop on the table; Clip-1 rough patch predicts a fall."
                        ),
                        "outcomes": [
                            {
                                "id": "nominal",
                                "title": "Nominal flat surface",
                                "verdict": "Falls off the table edge" if nom_fall else "Stops on the table",
                                "assumption": f"Uniform surface friction (μ = {floor_mu:.2f}), no extra rough region.",
                                "end_xz": [round(float(nom_end[0]), 2), round(float(nom_end[2]), 2)],
                                "predicted_fall": nom_fall,
                            },
                            {
                                "id": "native_revised_replay",
                                "title": f"Inferred rough patch (+{inferred_strip['extra_decel']:.1f} m/s²)",
                                "verdict": "Falls off the table edge" if rep_fall else "Stops on the table",
                                "assumption": f"Clip-1 slowdown extends over X=[{ib[0]:.2f}..{ib[1]:.2f}], Z=[{ib[2]:.2f}..{ib[3]:.2f}] m.",
                                "end_xz": [round(float(rep_end[0]), 2), round(float(rep_end[2]), 2)],
                                "predicted_fall": rep_fall,
                            },
                        ],
                        "depends_on": "Whether this launch crosses the assumed rough region inferred from Clip 1.",
                        "endpoint_gap_m": round(sep_m, 3),
                    }
                elif sep_m >= 0.50:
                    consequential_disagreement = {
                        "has_disagreement": True,
                        "kind": "large_endpoint_divergence",
                        "headline": f"Forecasts diverge by {sep_m * 100:.0f} cm depending on whether this slide hits the rough patch.",
                        "outcomes": [
                            {
                                "id": "nominal",
                                "title": "Nominal flat surface",
                                "verdict": f"Slides farther to ({nom_end[0]:.2f}, {nom_end[2]:.2f}) m",
                                "assumption": f"Uniform surface friction (μ = {floor_mu:.2f}), no extra rough region.",
                                "end_xz": [round(float(nom_end[0]), 2), round(float(nom_end[2]), 2)],
                                "predicted_fall": nom_fall,
                            },
                            {
                                "id": "native_revised_replay",
                                "title": f"Inferred rough patch (+{inferred_strip['extra_decel']:.1f} m/s²)",
                                "verdict": f"Stops shorter at ({rep_end[0]:.2f}, {rep_end[2]:.2f}) m",
                                "assumption": f"Clip-1 slowdown extends over X=[{ib[0]:.2f}..{ib[1]:.2f}], Z=[{ib[2]:.2f}..{ib[3]:.2f}] m.",
                                "end_xz": [round(float(rep_end[0]), 2), round(float(rep_end[2]), 2)],
                                "predicted_fall": rep_fall,
                            },
                        ],
                        "depends_on": "Whether the Clip-1 rough patch covers this path (the unvisited boundary is an assumption).",
                        "endpoint_gap_m": round(sep_m, 3),
                    }

            commit_body = _to_float_tree({
                "source_world_revision": source_world_rev,
                "world_revision": w_eval.revision,
                "source_scene_digest": source_scene_dig,
                "observations_digest": obs_dig,
                "observation_count": len(world.observations),
                "model_version": self.neural.checkpoint_sha256(),
                "calibration_digest": calibration_digest,
                "calibration_required": calibration_required,
                "prefix_cutoff_s": round(float(prefix_cutoff_s), 4),
                "source_kind": source_kind,
                "recording_content_sha256": rec_sha256,
                "evidence_recording_digests": evidence_digests,
                "is_in_evidence": is_in_evidence,
                "attempt_kind": attempt_kind,
                "exploratory_reason": exploratory_reason,
                "launch_velocity_source": launch_vel_src,
                "previewed_before_commit": previewed_before_commit,
                "pre_reveal_recommendation": pre_reveal_rec,
                "consequential_disagreement": consequential_disagreement,
                "inferred_assumption": inferred_strip,
                "edited_assumption": edited_assumption,
                "action": [round(float(x), 4) for x in action_req],
                "start_pos": [round(float(c), 4) for c in actor.pose[:3]],
                "predictions": preds,
                "baseline_clip1_replay": baseline_clip1_replay,
                "native_revised_replay": native_revised_replay,
                "edited_assumption_replay": edited_assumption_replay,
            })
            prediction_digest = _canon_hash(commit_body)
            return {
                "prediction_digest": prediction_digest,
                "committed": commit_body,
                "command_compatibility": cmd_compat,
                "native_support": native_sup,
                "neural_support": neural_sup,
                "evidence_cleared_notice": notice,
                "telemetry": {
                    "server_total_ms": round((time.perf_counter() - t_req_start) * 1000.0, 2),
                    "sim_batch_sizes": list(sim_log),
                    "sim_calls": int(sum(sim_log)),
                    "neural_calls": neural_calls,
                },
            }

        if op == "score_heldout_clip":
            # Score previously committed pre-outcome predictions against measured Clip 2 trajectory!
            committed = req.get("committed")
            expected_digest = str(req.get("prediction_digest", ""))
            if not isinstance(committed, dict) or _canon_hash(_to_float_tree(committed)) != expected_digest:
                raise ValueError("Committed prediction digest mismatch; predictions must be frozen before scoring Clip 2.")

            # Enforce strict world, scene, evidence, model, calibration, and provenance binding!
            cur_scene_dig = _source_scene_digest(world)
            cur_obs_dig = _canon_hash([o.to_dict() for o in world.observations])
            if committed.get("source_scene_digest") != cur_scene_dig:
                raise ValueError(
                    "Cross-world receipt rejected: committed prediction belongs to a different scene or physical configuration."
                )
            if committed.get("observations_digest") != cur_obs_dig:
                raise ValueError(
                    "Stale receipt rejected: observations changed since this prediction was frozen."
                )
            if committed.get("source_world_revision") and committed.get("source_world_revision") != world.revision:
                # Allow legitimate execution-start move on the same scene/evidence, reject other stale revisions!
                if committed.get("world_revision") != world.revision:
                    raise ValueError(
                        "Stale receipt rejected: world revision does not match the frozen source world."
                    )
            if committed.get("model_version") and committed.get("model_version") != self.neural.checkpoint_sha256():
                raise ValueError("Model version mismatch between committed prediction and loaded checkpoint.")
            if committed.get("calibration_required") and req.get("calibration") is None:
                raise ValueError("Calibration payload is required to score this committed prediction receipt.")
            if req.get("calibration") is not None:
                req_cal_dig = _canon_hash(_to_float_tree(req.get("calibration")))
                if committed.get("calibration_digest") != req_cal_dig:
                    raise ValueError("Calibration mismatch between frozen prediction receipt and Clip 2 evaluation.")

            committed_sk = str(committed.get("source_kind") or "unknown").strip() or "unknown"
            # Double-check conservative provenance against world observations too
            _resolve_conservative_source_kind(world, committed_sk)
            req_sk = str(req.get("source_kind") or "").strip()
            if req_sk and req_sk != committed_sk:
                raise ValueError(
                    f"Source provenance mismatch: prediction was committed as '{committed_sk}', cannot rescore as '{req_sk}'."
                )
            source_kind = committed_sk
            is_synthetic, scope_label = _validation_scope_label(source_kind)

            secs = float(world.global_properties["seconds"].value)
            meas_path, meas_ts = validate_observation_clock(
                req.get("measured_path"), req.get("measured_timestamps"), horizon_seconds=secs
            )

            prefix_cutoff_s = float(committed.get("prefix_cutoff_s", 0.0) or 0.0)
            meas_arr = np.asarray(meas_path, dtype=np.float64)
            meas_t = np.asarray(meas_ts, dtype=np.float64)

            def _score_on_mask(
                path_pts: list[list[float]],
                path_ts: list[float],
                mask: np.ndarray,
            ) -> dict[str, Any] | None:
                p_arr = np.asarray(path_pts, dtype=np.float64)
                p_t = np.asarray(path_ts, dtype=np.float64)
                if len(p_arr) < 2 or len(p_t) < 2 or not np.any(mask):
                    return None
                t_ov = meas_t[mask]
                m_ov = meas_arr[mask]
                p_ov = np.empty_like(m_ov)
                for j in range(3):
                    p_ov[:, j] = np.interp(t_ov, p_t, p_arr[:, j])
                errs_xz = np.hypot(m_ov[:, 0] - p_ov[:, 0], m_ov[:, 2] - p_ov[:, 2])
                return {
                    "t_min": float(t_ov[0]),
                    "t_max": float(t_ov[-1]),
                    "endpoint_err_m": round(float(errs_xz[-1]), 4),
                    "mean_traj_err_m": round(float(np.mean(errs_xz)), 4),
                    "max_traj_err_m": round(float(np.max(errs_xz)), 4),
                    "overlap_s": round(max(0.0, float(t_ov[-1]) - (prefix_cutoff_s if prefix_cutoff_s > 0.0 else float(t_ov[0]))), 4),
                    "overlap_samples": int(len(t_ov)),
                }

            def _score_path_against_meas(path_pts: list[list[float]], path_ts: list[float]) -> dict[str, Any] | None:
                p_arr = np.asarray(path_pts, dtype=np.float64)
                p_t = np.asarray(path_ts, dtype=np.float64)
                if len(p_arr) < 2 or len(p_t) < 2:
                    return None
                t_hi = min(float(meas_t[-1]), float(p_t[-1]))
                if prefix_cutoff_s > 0.0:
                    mask = (meas_t > prefix_cutoff_s + 1e-6) & (meas_t >= float(p_t[0]) - 1e-6) & (meas_t <= t_hi + 1e-6)
                else:
                    t_lo = max(float(meas_t[0]), float(p_t[0]))
                    mask = (meas_t >= t_lo - 1e-6) & (meas_t <= t_hi + 1e-6)
                return _score_on_mask(path_pts, path_ts, mask)

            # Build ONE shared post-prefix time mask across ALL comparable forecasts & replays!
            comparable_ts_spans: list[tuple[float, float]] = []
            for bk in SUPPORTED_BACKENDS:
                ts_b = committed["predictions"][bk].get("timestamps") or []
                if len(ts_b) >= 2:
                    comparable_ts_spans.append((float(ts_b[0]), float(ts_b[-1])))
            clip1_rep = committed.get("baseline_clip1_replay")
            if isinstance(clip1_rep, dict) and len(clip1_rep.get("timestamps") or []) >= 2:
                ts_r = clip1_rep["timestamps"]
                comparable_ts_spans.append((float(ts_r[0]), float(ts_r[-1])))
            nat_rep = committed.get("native_revised_replay")
            if isinstance(nat_rep, dict) and len(nat_rep.get("timestamps") or []) >= 2:
                ts_n = nat_rep["timestamps"]
                comparable_ts_spans.append((float(ts_n[0]), float(ts_n[-1])))
            ed_rep = committed.get("edited_assumption_replay")
            if isinstance(ed_rep, dict) and len(ed_rep.get("timestamps") or []) >= 2:
                ts_e = ed_rep["timestamps"]
                comparable_ts_spans.append((float(ts_e[0]), float(ts_e[-1])))

            if comparable_ts_spans:
                t_common_lo = max(float(meas_t[0]), max(s[0] for s in comparable_ts_spans))
                t_common_hi = min(float(meas_t[-1]), min(s[1] for s in comparable_ts_spans))
                if prefix_cutoff_s > 0.0:
                    common_mask = (meas_t > prefix_cutoff_s + 1e-6) & (meas_t >= t_common_lo - 1e-6) & (meas_t <= t_common_hi + 1e-6)
                else:
                    common_mask = (meas_t >= t_common_lo - 1e-6) & (meas_t <= t_common_hi + 1e-6)
            else:
                common_mask = np.zeros(len(meas_t), dtype=bool)

            common_t_ov = meas_t[common_mask]
            common_samples = int(len(common_t_ov))
            common_interval_s = [round(float(common_t_ov[0]), 4), round(float(common_t_ov[-1]), 4)] if common_samples > 0 else None
            common_final_time_s = round(float(common_t_ov[-1]), 4) if common_samples > 0 else None
            no_future_samples = common_samples == 0

            results: list[dict[str, Any]] = []
            for bk in SUPPORTED_BACKENDS:
                pred = committed["predictions"][bk]
                phys_valid = bool(pred.get("physically_valid", True))
                sc_common = _score_on_mask(pred["actor_path"], pred["timestamps"], common_mask)
                sc_full = _score_path_against_meas(pred["actor_path"], pred["timestamps"])
                if sc_common is None:
                    no_future_samples = True
                    results.append({
                        "backend": bk,
                        "abstained": bool(pred.get("abstained", False)),
                        "fallback_only": bool(pred.get("fallback_only", False)),
                        "abstention_reason": pred.get("abstention_reason"),
                        "physically_valid": phys_valid,
                        "excluded_from_winner": bool(pred.get("abstained", False)) or (not phys_valid),
                        "invalidity_code": pred.get("invalidity_code"),
                        "invalidity_reason": pred.get("invalidity_reason"),
                        "first_invalid_tick": pred.get("first_invalid_tick"),
                        "first_invalid_time_s": pred.get("first_invalid_time_s"),
                        "predicted_fall": bool(pred.get("predicted_fall", False)),
                        "endpoint_err_m": None,
                        "mean_traj_err_m": None,
                        "max_traj_err_m": None,
                        "raw_endpoint_err_m": None,
                        "raw_mean_traj_err_m": None,
                        "overlap_s": 0.0,
                        "overlap_samples": 0,
                        "full_overlap_samples": sc_full["overlap_samples"] if sc_full else 0,
                        "full_overlap_t_max": round(sc_full["t_max"], 4) if sc_full else None,
                        "full_overlap_endpoint_err_m": sc_full["endpoint_err_m"] if sc_full else None,
                        "full_overlap_mean_traj_err_m": sc_full["mean_traj_err_m"] if sc_full else None,
                    })
                    continue
                results.append({
                    "backend": bk,
                    "abstained": bool(pred.get("abstained", False)),
                    "fallback_only": bool(pred.get("fallback_only", False)),
                    "abstention_reason": pred.get("abstention_reason"),
                    "physically_valid": phys_valid,
                    "excluded_from_winner": bool(pred.get("abstained", False)) or (not phys_valid),
                    "invalidity_code": pred.get("invalidity_code"),
                    "invalidity_reason": pred.get("invalidity_reason"),
                    "first_invalid_tick": pred.get("first_invalid_tick"),
                    "first_invalid_time_s": pred.get("first_invalid_time_s"),
                    "predicted_fall": bool(pred.get("predicted_fall", False)),
                    # Preserve raw XZ score for diagnostics; exclude invalid paths from rankings!
                    "endpoint_err_m": sc_common["endpoint_err_m"] if phys_valid else None,
                    "mean_traj_err_m": sc_common["mean_traj_err_m"] if phys_valid else None,
                    "max_traj_err_m": sc_common["max_traj_err_m"] if phys_valid else None,
                    "raw_endpoint_err_m": sc_common["endpoint_err_m"],
                    "raw_mean_traj_err_m": sc_common["mean_traj_err_m"],
                    "raw_max_traj_err_m": sc_common["max_traj_err_m"],
                    "overlap_s": sc_common["overlap_s"],
                    "overlap_samples": sc_common["overlap_samples"],
                    "full_overlap_samples": sc_full["overlap_samples"] if sc_full else sc_common["overlap_samples"],
                    "full_overlap_t_max": round(sc_full["t_max"], 4) if sc_full else round(sc_common["t_max"], 4),
                    "full_overlap_endpoint_err_m": sc_full["endpoint_err_m"] if (sc_full and sc_full["overlap_samples"] != sc_common["overlap_samples"]) else None,
                    "full_overlap_mean_traj_err_m": sc_full["mean_traj_err_m"] if (sc_full and sc_full["overlap_samples"] != sc_common["overlap_samples"]) else None,
                })

            eligible_primaries = [
                r for r in results
                if (not r["abstained"]) and r["physically_valid"] and (r["endpoint_err_m"] is not None)
            ]
            eligible_primaries.sort(key=lambda r: (r["endpoint_err_m"], r["mean_traj_err_m"]))
            winner_primary = eligible_primaries[0]["backend"] if eligible_primaries else None

            # Score simple Clip 1 displacement replay baseline on the EXACT SAME shared time mask!
            clip1_rep_score = None
            if isinstance(clip1_rep, dict):
                sc_rep = _score_on_mask(clip1_rep["actor_path"], clip1_rep["timestamps"], common_mask)
                sc_rep_full = _score_path_against_meas(clip1_rep["actor_path"], clip1_rep["timestamps"])
                if sc_rep is not None:
                    clip1_rep_score = {
                        "id": "baseline_clip1_replay",
                        "label": clip1_rep.get("label", "Clip 1 replay (shifted)"),
                        "endpoint_err_m": sc_rep["endpoint_err_m"],
                        "mean_traj_err_m": sc_rep["mean_traj_err_m"],
                        "max_traj_err_m": sc_rep["max_traj_err_m"],
                        "overlap_s": sc_rep["overlap_s"],
                        "overlap_samples": sc_rep["overlap_samples"],
                        "full_overlap_samples": sc_rep_full["overlap_samples"] if sc_rep_full else sc_rep["overlap_samples"],
                        "full_overlap_t_max": round(sc_rep_full["t_max"], 4) if sc_rep_full else round(sc_rep["t_max"], 4),
                        "full_overlap_endpoint_err_m": sc_rep_full["endpoint_err_m"] if (sc_rep_full and sc_rep_full["overlap_samples"] != sc_rep["overlap_samples"]) else None,
                    }

            # Score separate native Rapier replay (Clip-1 inferred assumption) on the EXACT SAME shared time mask!
            nat_rep_score = None
            if isinstance(nat_rep, dict):
                sc_nat = _score_on_mask(nat_rep["actor_path"], nat_rep["timestamps"], common_mask)
                sc_nat_full = _score_path_against_meas(nat_rep["actor_path"], nat_rep["timestamps"])
                if sc_nat is not None:
                    nat_rep_score = {
                        "id": "native_revised_replay",
                        "label": nat_rep.get("label", "Inferred patch replay (Clip 1 assumption)"),
                        "endpoint_err_m": sc_nat["endpoint_err_m"],
                        "mean_traj_err_m": sc_nat["mean_traj_err_m"],
                        "max_traj_err_m": sc_nat["max_traj_err_m"],
                        "overlap_s": sc_nat["overlap_s"],
                        "overlap_samples": sc_nat["overlap_samples"],
                        "full_overlap_samples": sc_nat_full["overlap_samples"] if sc_nat_full else sc_nat["overlap_samples"],
                        "full_overlap_t_max": round(sc_nat_full["t_max"], 4) if sc_nat_full else round(sc_nat["t_max"], 4),
                        "full_overlap_endpoint_err_m": sc_nat_full["endpoint_err_m"] if (sc_nat_full and sc_nat_full["overlap_samples"] != sc_nat["overlap_samples"]) else None,
                        "predicted_fall": bool(nat_rep.get("predicted_fall", False)),
                        "triggered_by_invalidation": bool(nat_rep.get("triggered_by_invalidation", False)),
                        "extra_sim_calls": int(nat_rep.get("extra_sim_calls", 1)),
                        "replay_ms": float(nat_rep.get("replay_ms", 0.0)),
                    }

            # Score optional separate user-edited assumption replay on the EXACT SAME shared time mask!
            ed_rep_score = None
            if isinstance(ed_rep, dict):
                sc_ed = _score_on_mask(ed_rep["actor_path"], ed_rep["timestamps"], common_mask)
                if sc_ed is not None:
                    ed_rep_score = {
                        "id": "edited_assumption_replay",
                        "label": ed_rep.get("label", "Edited assumption what-if"),
                        "endpoint_err_m": sc_ed["endpoint_err_m"],
                        "mean_traj_err_m": sc_ed["mean_traj_err_m"],
                        "max_traj_err_m": sc_ed["max_traj_err_m"],
                        "overlap_s": sc_ed["overlap_s"],
                        "overlap_samples": sc_ed["overlap_samples"],
                        "predicted_fall": bool(ed_rep.get("predicted_fall", False)),
                        "edited_after_reveal": bool(ed_rep.get("edited_after_reveal", False)),
                        "assumption": ed_rep.get("assumption"),
                        "extra_sim_calls": int(ed_rep.get("extra_sim_calls", 1)),
                        "replay_ms": float(ed_rep.get("replay_ms", 0.0)),
                    }

            # Overall retrospective lowest observed error across ALL displayed valid pre-reveal methods!
            overall_pool: list[dict[str, Any]] = []
            primary_labels = {"nominal": "Nominal Rapier", "analytical": "Analytical spatial", "neural_v6": "Neural v6 (0.47M)"}
            for r in eligible_primaries:
                overall_pool.append({
                    "id": r["backend"],
                    "label": primary_labels.get(r["backend"], r["backend"]),
                    "category": "primary",
                    "endpoint_err_m": r["endpoint_err_m"],
                    "mean_traj_err_m": r["mean_traj_err_m"],
                })
            if clip1_rep_score is not None:
                overall_pool.append({
                    "id": "baseline_clip1_replay",
                    "label": clip1_rep_score["label"],
                    "category": "baseline",
                    "endpoint_err_m": clip1_rep_score["endpoint_err_m"],
                    "mean_traj_err_m": clip1_rep_score["mean_traj_err_m"],
                })
            if nat_rep_score is not None:
                overall_pool.append({
                    "id": "native_revised_replay",
                    "label": nat_rep_score["label"],
                    "category": "inferred_replay",
                    "endpoint_err_m": nat_rep_score["endpoint_err_m"],
                    "mean_traj_err_m": nat_rep_score["mean_traj_err_m"],
                })
            if ed_rep_score is not None and not ed_rep_score["edited_after_reveal"]:
                overall_pool.append({
                    "id": "edited_assumption_replay",
                    "label": ed_rep_score["label"],
                    "category": "edited_whatif_prereveal",
                    "endpoint_err_m": ed_rep_score["endpoint_err_m"],
                    "mean_traj_err_m": ed_rep_score["mean_traj_err_m"],
                })
            overall_pool.sort(key=lambda item: (item["endpoint_err_m"], item["mean_traj_err_m"]))
            lowest_overall = overall_pool[0] if overall_pool else None

            return {
                "prediction_digest": expected_digest,
                "source_kind": source_kind,
                "is_synthetic": is_synthetic,
                "validation_scope_label": scope_label,
                "recording_content_sha256": committed.get("recording_content_sha256"),
                "is_in_evidence": bool(committed.get("is_in_evidence", False)),
                "attempt_kind": str(committed.get("attempt_kind") or ("exploratory_rerun" if committed.get("previewed_before_commit") else "blind_first_attempt")),
                "exploratory_reason": committed.get("exploratory_reason"),
                "launch_velocity_source": str(committed.get("launch_velocity_source") or "unknown"),
                "previewed_before_commit": bool(committed.get("previewed_before_commit", False)),
                "pre_reveal_recommendation": committed.get("pre_reveal_recommendation"),
                "consequential_disagreement": committed.get("consequential_disagreement"),
                "inferred_assumption": committed.get("inferred_assumption"),
                "edited_assumption": committed.get("edited_assumption"),
                "observation_count_when_frozen": int(committed.get("observation_count", 0)),
                "prefix_cutoff_s": round(prefix_cutoff_s, 4),
                "scored_interval_s": common_interval_s,
                "common_interval_s": common_interval_s,
                "common_samples": common_samples,
                "common_final_time_s": common_final_time_s,
                "no_future_samples": no_future_samples,
                "no_future_samples_note": (
                    f"No unseen future samples remain after release cutoff t={prefix_cutoff_s:.3f} s."
                    if no_future_samples else None
                ),
                "action": committed.get("action"),
                "best_non_abstained_backend": winner_primary,
                "best_primary_backend": winner_primary,
                "valid_primary_count": len(eligible_primaries),
                "lowest_overall_observed": lowest_overall,
                "scores": results,
                "baseline_clip1_replay_score": clip1_rep_score,
                "native_revised_replay_score": nat_rep_score,
                "edited_assumption_replay_score": ed_rep_score,
                "telemetry": {
                    "server_total_ms": round((time.perf_counter() - t_req_start) * 1000.0, 2),
                    "sim_calls": 0,
                    "neural_calls": 0,
                },
            }

        if op == "replay_assumption_whatif":
            # Separate +1 sim native Rapier replay for a user-edited surface assumption (never alters frozen blind receipt!)
            action_req = _vec(req.get("action"), 3, -25.0, 25.0, "action")
            start_xz = req.get("start_pos_xz")
            assumption = _sanitize_assumption_spec(req.get("assumption"))
            if assumption is None:
                raise ValueError("replay_assumption_whatif requires a valid 'assumption' object.")
            edited_after_rev = bool(req.get("edited_after_reveal", assumption.get("edited_after_reveal", True)))
            assumption["edited_after_reveal"] = edited_after_rev

            w_eval = copy.deepcopy(world)
            actor = get_actor_entity(w_eval)
            if start_xz is not None:
                sx, sz = _vec(start_xz, 2, -50.0, 50.0, "start_pos_xz")
                actor.pose[0] = sx
                actor.pose[2] = sz
                w_eval.refresh_revision()

            mech = assumption if (assumption["enabled"] and assumption["extra_decel"] > 0.0) else None
            t_ed0 = time.perf_counter()
            spec_ed = world_to_rapier_spec(w_eval, hidden_mechanism=mech)
            sim_log.append(1)
            ed_row = self.rollout.simulate_one(spec_ed, action_req, rate_hz=120)
            classify_native_contacts(w_eval, ed_row, wall_policy=wall_policy)
            ed_ms = round((time.perf_counter() - t_ed0) * 1000.0, 2)
            ed_path = [[round(float(c), 4) for c in p] for p in ed_row["actor_path"]]
            ed_ts = [float(t) for t in ed_row["timestamps"]]

            whatif_score = None
            meas_raw = req.get("measured_path")
            meas_ts_raw = req.get("measured_timestamps")
            if meas_raw is not None and meas_ts_raw is not None:
                secs = float(w_eval.global_properties["seconds"].value)
                meas_path, meas_ts = validate_observation_clock(meas_raw, meas_ts_raw, horizon_seconds=secs)
                meas_arr = np.asarray(meas_path, dtype=np.float64)
                meas_t = np.asarray(meas_ts, dtype=np.float64)
                p_arr = np.asarray(ed_path, dtype=np.float64)
                p_t = np.asarray(ed_ts, dtype=np.float64)
                prefix_cutoff_s = _num(req.get("prefix_cutoff_s", 0.0), 0.0, 10.0, "prefix_cutoff_s")
                ci = req.get("common_interval_s")
                if isinstance(ci, list) and len(ci) == 2:
                    t_lo_c, t_hi_c = float(ci[0]), min(float(ci[1]), float(p_t[-1]))
                    mask = (meas_t >= t_lo_c - 1e-6) & (meas_t <= t_hi_c + 1e-6)
                elif prefix_cutoff_s > 0.0:
                    mask = (meas_t > prefix_cutoff_s + 1e-6) & (meas_t >= float(p_t[0]) - 1e-6) & (meas_t <= min(float(meas_t[-1]), float(p_t[-1])) + 1e-6)
                else:
                    mask = (meas_t >= max(float(meas_t[0]), float(p_t[0])) - 1e-6) & (meas_t <= min(float(meas_t[-1]), float(p_t[-1])) + 1e-6)
                if np.any(mask):
                    t_ov = meas_t[mask]
                    m_ov = meas_arr[mask]
                    p_ov = np.empty_like(m_ov)
                    for j in range(3):
                        p_ov[:, j] = np.interp(t_ov, p_t, p_arr[:, j])
                    errs_xz = np.hypot(m_ov[:, 0] - p_ov[:, 0], m_ov[:, 2] - p_ov[:, 2])
                    whatif_score = {
                        "endpoint_err_m": round(float(errs_xz[-1]), 4),
                        "mean_traj_err_m": round(float(np.mean(errs_xz)), 4),
                        "max_traj_err_m": round(float(np.max(errs_xz)), 4),
                        "overlap_samples": int(len(t_ov)),
                        "interval_s": [round(float(t_ov[0]), 4), round(float(t_ov[-1]), 4)],
                    }

            return {
                "label": (
                    "Edited assumption what-if (POST-REVEAL — NOT BLIND)"
                    if edited_after_rev
                    else "Edited assumption what-if (pre-reveal)"
                ),
                "is_blind_forecast": False,
                "edited_after_reveal": edited_after_rev,
                "assumption": assumption,
                "actor_path": ed_path,
                "timestamps": ed_ts,
                "end_pos": [round(float(c), 4) for c in ed_row["end_pos"]],
                "predicted_fall": bool(ed_row.get("floor_exit", False)),
                "extra_sim_calls": 1,
                "replay_ms": ed_ms,
                "score": whatif_score,
                "telemetry": {
                    "server_total_ms": round((time.perf_counter() - t_req_start) * 1000.0, 2),
                    "sim_batch_sizes": list(sim_log),
                    "sim_calls": int(sum(sim_log)),
                    "neural_calls": 0,
                },
            }

        if op == "observe":
            notice = self._reconcile_reference_anomaly(world, anomaly)
            before_plan = self._build_response(
                world, session_id=session_id, backend=backend, anomaly=anomaly,
                wall_policy=wall_policy, t_req_start=t_req_start, sim_log=sim_log,
            )
            raw_obs = req.get("observation")
            secs = float(world.global_properties["seconds"].value)
            if raw_obs is None:
                frame = compute_canonical_frame(world)
                sv = _workspace_speed_scale(world)
                probe_act = [round(c, 3) for c in frame.to_world_vec([5.15 * sv, 0.0, 1.85 * sv])]
                label = f"Reference probe ({anomaly})"
                spec_ref = world_to_rapier_spec(world, hidden_mechanism=build_hidden_reference_mechanism(world, anomaly))
                sim_log.append(1)
                sim_ref = self.rollout.simulate_one(spec_ref, probe_act, rate_hz=120)
                obs_path = [[float(c) for c in p] for p in sim_ref["actor_path"]]
                obs_ts = [float(t) for t in sim_ref["timestamps"]]
                source_kind = "simulator_probe"
            else:
                probe_act = _vec(raw_obs.get("action"), 3, -25.0, 25.0, "observation.action")
                obs_path, obs_ts = validate_observation_clock(
                    raw_obs.get("actor_path"), raw_obs.get("timestamps"), horizon_seconds=secs
                )
                label = str(raw_obs.get("label", "Recorded observation"))[:64]
                source_kind = str(raw_obs.get("source_kind", "recorded_clip"))
                obs_rec_sha256 = _sanitize_content_sha256(raw_obs.get("recording_content_sha256"))
                if obs_rec_sha256:
                    cur_digs = _get_evidence_recording_digests(world)
                    if obs_rec_sha256 not in cur_digs:
                        cur_digs.append(obs_rec_sha256)
                    world.global_properties["evidence_recording_digests"] = EpistemicValue(
                        cur_digs, "known", 0.0, "evidence_bookkeeping"
                    )

            spec_nom = world_to_rapier_spec(world, hidden_mechanism=None)
            sim_log.append(1)
            nom_row = self.rollout.simulate_one(spec_nom, probe_act, rate_hz=120)
            classify_native_contacts(world, nom_row, wall_policy=wall_policy)

            obs_layout_snap = _to_float_tree(world_to_portable_scene(world, lossless=True))
            obs_rec = ObservationRecord(
                obs_id=uuid4().hex[:12],
                label=label,
                action=[float(x) for x in probe_act],
                timestamps=obs_ts,
                actor_path=obs_path,
                end_pos=list(obs_path[-1]),
                source_kind=source_kind,
                world_revision_when_observed=world.revision,
                obs_layout=obs_layout_snap,
            )
            # Pre-populate obs nominal cache so _build_response avoids re-simulating this observation!
            lay_key = copy.deepcopy(obs_layout_snap)
            lay_key.pop("goal", None)
            lay_key.pop("reference_anomaly", None)
            lay_key.pop("simplifications", None)
            lay_key.pop("source_provenance", None)
            okey = _canon_hash({"obs_id": obs_rec.obs_id, "action": obs_rec.action, "lay": lay_key, "wall_policy": wall_policy})
            self.cache.bucket(session_id).obs_nominals.put(okey, nom_row)
            world.observations.append(obs_rec)
            inf = self._update_visualization_pin(world, obs_rec, nom_row)
            world.refresh_revision()
            return self._build_response(
                world, session_id=session_id, backend=backend, anomaly=anomaly,
                wall_policy=wall_policy, t_req_start=t_req_start, sim_log=sim_log,
                inference=inf, observed=obs_rec.to_dict(), probe_prior=nom_row["actor_path"],
                prior_routes=before_plan["routes"], evidence_cleared_notice=notice,
            )

        raise ValueError(f"Unsupported workspace operation '{op}'")
