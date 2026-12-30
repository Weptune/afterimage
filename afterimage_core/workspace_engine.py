"""Unified Interactive Rigid-Body Workspace Engine (.aiworld v2 + Frozen v6 dense_small).

Connects arbitrary compatible imported 3D rigid-body tabletop scenes to:
  - Authoritative native Rapier 3D simulation & dual-rate (120 / 240 Hz) verification
  - Pluggable FutureRolloutBackend & RevisionBackend interfaces (ready for state-indexed memory & CUDA branching)
  - Canonical actor-frame adapter + honest support-envelope & OOD abstention guardrail for frozen v6 dense_small
  - Persistent PhysicalMemoryStore that retains observed evidence across scene edits, goal changes, and save/reopen
  - Strict composite digest binding (world_revision + observations + backend + checkpoint + anomaly + goal + forecast)

Zero hardcoded solutions, zero canned replays, zero silent fallbacks on unsupported scenes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

import numpy as np

from track_b.rapier_client import RapierTabletopBridge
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

SUPPORTED_ACTOR_KINDS = ("Box", "Cylinder", "Ball")
SUPPORTED_BACKENDS = ("nominal", "analytical", "neural_v6")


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
    ) -> dict[str, Any]: ...


class RapierRolloutBackend:
    """Authoritative native Rapier 3D tabletop rollout backend (persistent worker)."""

    backend_name = "rapier_3d_native"

    def __init__(self, bridge: RapierTabletopBridge | None = None) -> None:
        self._bridge = bridge

    def _ensure_bridge(self) -> RapierTabletopBridge:
        if self._bridge is None:
            self._bridge = RapierTabletopBridge()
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
# Canonical Actor-Frame Adapter & Honest Support-Envelope Checker
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CanonicalTabletopFrame:
    """Rigid 2D SE(2) transform mapping arbitrary world coordinates <-> canonical v6 actor frame."""

    origin_x: float
    origin_z: float
    yaw_rad: float  # world launch axis angle relative to +X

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
        """Rotate [N, T, 3] or [T, 3] residual vectors from canonical frame back to world frame."""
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


def compute_canonical_frame(world: WorldRepresentation) -> CanonicalTabletopFrame:
    actor = get_actor_entity(world)
    yaw_prop = world.global_properties.get("canonical_yaw_rad")
    yaw_rad = float(yaw_prop.value) if yaw_prop is not None else 0.0
    return CanonicalTabletopFrame(
        origin_x=float(actor.pose[0]),
        origin_z=float(actor.pose[2]),
        yaw_rad=yaw_rad,
    )


def check_v6_neural_support(world: WorldRepresentation) -> dict[str, Any]:
    """Explicit, honest support-envelope audit for the frozen v6 dense_small tabletop checkpoint."""
    reasons: list[str] = []
    warnings: list[str] = []

    if world.domain != "rigid_tabletop":
        reasons.append(f"Unsupported domain '{world.domain}'; frozen v6 checkpoint supports rigid_tabletop only.")

    unsupported_feats = world.global_properties.get("unsupported_features")
    if unsupported_feats and unsupported_feats.value:
        feats = unsupported_feats.value if isinstance(unsupported_feats.value, list) else [str(unsupported_feats.value)]
        reasons.append("Unsupported physical features declared: " + ", ".join(str(f) for f in feats))

    dynamic_entities = [e for e in world.entities.values() if e.dynamic]
    if len(dynamic_entities) != 1:
        reasons.append(f"Frozen v6 tabletop checkpoint expects 1 primary dynamic actor, found {len(dynamic_entities)}.")

    if dynamic_entities:
        actor = get_actor_entity(world)
        if actor.kind not in SUPPORTED_ACTOR_KINDS:
            reasons.append(f"Unsupported actor shape '{actor.kind}'; supported: {', '.join(SUPPORTED_ACTOR_KINDS)}.")
        if actor.kind == "Ball":
            warnings.append("Ball actor was not in v6 tabletop training (trained on Box/Cylinder); check Rapier verification.")
        mass = float(actor.properties.get("mass_kg", EpistemicValue(1.0)).value)
        if not (0.25 <= mass <= 5.0):
            reasons.append(f"Actor mass {mass:.2f} kg outside v6 support envelope [0.25, 5.0] kg.")
        sy = float(actor.size[1])
        if abs(float(actor.pose[1]) - sy * 0.5) > 0.22:
            reasons.append(f"Actor start height y={actor.pose[1]:.2f} m is not resting on horizontal tabletop floor.")
        if max(actor.size) > 1.5 or min(actor.size) < 0.05:
            reasons.append(f"Actor size {actor.size} outside v6 rigid-tabletop scale [0.05, 1.5] m.")

    grav = float(world.global_properties.get("gravity", EpistemicValue(9.81)).value)
    if not (6.5 <= grav <= 13.5):
        reasons.append(f"Gravity {grav:.2f} m/s^2 outside v6 support envelope [6.5, 13.5].")

    secs = float(world.global_properties.get("seconds", EpistemicValue(2.4)).value)
    if not (1.5 <= secs <= 3.4):
        reasons.append(f"Rollout horizon {secs:.2f} s outside v6 support envelope [1.5, 3.4] s.")

    fric = float(world.global_properties.get("floor_friction", EpistemicValue(0.22)).value)
    if not (0.04 <= fric <= 0.65):
        reasons.append(f"Floor friction {fric:.2f} outside v6 support envelope [0.04, 0.65].")

    slope = world.global_properties.get("floor_slope_deg")
    if slope is not None and abs(float(slope.value)) > 1.0:
        reasons.append(f"Sloped floor ({slope.value} deg) is outside v6 horizontal-tabletop support envelope.")

    # Check workspace extent around actor
    if dynamic_entities:
        actor = get_actor_entity(world)
        goal = get_goal_entity(world)
        d_goal = math.hypot(goal.pose[0] - actor.pose[0], goal.pose[2] - actor.pose[2])
        if d_goal > 12.0:
            reasons.append(f"Goal distance {d_goal:.1f} m exceeds v6 tabletop reach envelope (12 m).")

    supported = len(reasons) == 0
    return {
        "supported": supported,
        "status": "in_envelope" if supported else "abstained_out_of_envelope",
        "reasons": reasons,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Portable Rigid-Body Scene Import / Validation / WorldRepresentation Bridge
# ---------------------------------------------------------------------------

def _to_float_tree(obj: Any) -> Any:
    """Normalize JS-parsed integer JSON numbers (e.g. 1, 0) back to float (1.0, 0.0) for canonical revision parity."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return float(obj)
    if isinstance(obj, list):
        return [_to_float_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_float_tree(v) for k, v in obj.items()}
    return obj


def _normalize_aiworld_from_js(data: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(data)
    for e in out.get("entities", []):
        for k, ev in e.get("properties", {}).items():
            ev["value"] = _to_float_tree(ev.get("value"))
            ev["uncertainty"] = float(ev.get("uncertainty", 0.0))
    for k, ev in out.get("global_properties", {}).items():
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
        # Validate essential invariants on reopened .aiworld v2
        get_actor_entity(w)
        get_goal_entity(w)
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
    floor_size = _vec(floor.get("size_xz", [12.0, 8.0]), 2, 2.0, 40.0, "floor.size_xz")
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
    g_rad = _num(goal_raw.get("radius_m", 0.55), 0.12, 3.0, "goal.radius_m")
    g_label = str(goal_raw.get("label", "Target Zone"))[:64]

    # Canonical launch axis yaw: explicit if supplied, else inferred once from initial actor->goal direction at import time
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
            size=[g_rad * 2.0, 0.04, g_rad * 2.0],
            properties={"radius_m": EpistemicValue(g_rad, "known", 0.0, "user_objective")},
            tags=["goal", "target"],
        ),
    ]

    obstacles = data.get("obstacles", [])
    if not isinstance(obstacles, list) or len(obstacles) > 24:
        raise ValueError("obstacles must be a list of at most 24 static bodies.")
    for idx, obs in enumerate(obstacles):
        o_pos = _vec(obs["pos"], 3, -50.0, 50.0, f"obstacles[{idx}].pos")
        o_size = _vec(obs["size"], 3, 0.04, 20.0, f"obstacles[{idx}].size")
        o_rot = _vec(obs.get("rot", [0.0, 0.0, 0.0]), 3, -180.0, 180.0, f"obstacles[{idx}].rot")
        role = str(obs.get("role", "obstacle"))
        eid = str(obs.get("id", f"obs_{idx + 1:02d}"))[:32]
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
    if not isinstance(hazards, list) or len(hazards) > 8:
        raise ValueError("hazards must be a list of at most 8 forbidden/fragile zones.")
    for idx, hz in enumerate(hazards):
        cx = _num(hz["cx"], -50.0, 50.0, f"hazards[{idx}].cx")
        cz = _num(hz["cz"], -50.0, 50.0, f"hazards[{idx}].cz")
        hx = _num(hz.get("hx", 0.34), 0.08, 4.0, f"hazards[{idx}].hx")
        hz_dim = _num(hz.get("hz", 0.34), 0.08, 4.0, f"hazards[{idx}].hz")
        eid = str(hz.get("id", f"haz_{idx + 1:02d}"))[:32]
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
    global_props = {
        "gravity": EpistemicValue(gravity, "known", 0.0, "imported_scene"),
        "seconds": EpistemicValue(seconds, "known", 0.0, "imported_scene"),
        "floor_friction": EpistemicValue(floor_fric, "assumed", 0.12, "imported_scene"),
        "floor_bounce": EpistemicValue(floor_bounce, "assumed", 0.08, "imported_scene"),
        "floor_slope_deg": EpistemicValue(floor_slope, "known", 0.0, "imported_scene"),
        "floor_size_xz": EpistemicValue(floor_size, "known", 0.0, "imported_scene"),
        "floor_center_xz": EpistemicValue(floor_center, "known", 0.0, "imported_scene"),
        "canonical_yaw_rad": EpistemicValue(round(yaw_rad, 6), "known", 0.0, "canonical_frame"),
        "unsupported_features": EpistemicValue(list(unsupported), "known", 0.0, "imported_scene"),
    }

    w = WorldRepresentation(
        world_id=str(data.get("scene_id", f"scene_{uuid4().hex[:8]}")),
        title=title,
        domain=domain,
        entities=entities,
        global_properties=global_props,
    )
    return w


def world_to_portable_scene(world: WorldRepresentation) -> dict[str, Any]:
    """Export clean portable rigid-body scene JSON (strips observations/memory/private state)."""
    actor = get_actor_entity(world)
    goal = get_goal_entity(world)
    obstacles = []
    hazards = []
    for e in world.entities.values():
        if e.dynamic or e.kind == "goal_zone":
            continue
        if e.kind == "hazard_zone":
            hazards.append({
                "id": e.entity_id,
                "name": e.name,
                "cx": round(float(e.pose[0]), 4),
                "cz": round(float(e.pose[2]), 4),
                "hx": round(float(e.size[0] * 0.5), 4),
                "hz": round(float(e.size[2] * 0.5), 4),
            })
        else:
            role = "wall" if "wall" in e.tags else "obstacle"
            obstacles.append({
                "id": e.entity_id,
                "name": e.name,
                "kind": e.kind,
                "role": role,
                "pos": [round(float(x), 4) for x in e.pose[:3]],
                "size": [round(float(x), 4) for x in e.size],
                "rot": [round(float(x), 3) for x in e.pose[3:]],
                "friction": round(float(e.properties.get("friction", EpistemicValue(0.25)).value), 3),
                "bounce": round(float(e.properties.get("bounce", EpistemicValue(0.60)).value), 3),
            })
    yaw_rad = float(world.global_properties.get("canonical_yaw_rad", EpistemicValue(0.0)).value)
    return {
        "schema_version": "afterimage_rigid_scene_v1",
        "scene_id": world.world_id,
        "title": world.title,
        "domain": world.domain,
        "gravity": float(world.global_properties["gravity"].value),
        "seconds": float(world.global_properties["seconds"].value),
        "launch_yaw_deg": round(math.degrees(yaw_rad), 3),
        "floor": {
            "friction": float(world.global_properties["floor_friction"].value),
            "bounce": float(world.global_properties["floor_bounce"].value),
            "slope_deg": float(world.global_properties.get("floor_slope_deg", EpistemicValue(0.0)).value),
            "size_xz": list(world.global_properties["floor_size_xz"].value),
            "center_xz": list(world.global_properties["floor_center_xz"].value),
        },
        "actor": {
            "name": actor.name,
            "kind": actor.kind,
            "pos": [round(float(x), 4) for x in actor.pose[:3]],
            "size": [round(float(x), 4) for x in actor.size],
            "mass": float(actor.properties["mass_kg"].value),
            "friction": float(actor.properties["friction"].value),
            "bounce": float(actor.properties["bounce"].value),
            "drag": float(actor.properties["drag"].value),
        },
        "goal": {
            "target_xz": [round(float(goal.pose[0]), 4), round(float(goal.pose[2]), 4)],
            "radius_m": float(goal.properties["radius_m"].value),
            "label": goal.name,
        },
        "obstacles": obstacles,
        "hazards": hazards,
    }


def world_to_rapier_spec(
    world: WorldRepresentation,
    *,
    hidden_mechanism: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build native Rapier tabletop specification from WorldRepresentation (in WORLD coordinates)."""
    actor = get_actor_entity(world)
    items: list[dict[str, Any]] = [
        {
            "name": actor.name,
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
    hazards: list[dict[str, float]] = []
    for e in world.entities.values():
        if e.entity_id == actor.entity_id or e.kind == "goal_zone":
            continue
        if e.kind == "hazard_zone":
            hazards.append({
                "cx": float(e.pose[0]),
                "cz": float(e.pose[2]),
                "hx": float(e.size[0] * 0.5),
                "hz": float(e.size[2] * 0.5),
            })
        else:
            items.append({
                "name": e.name,
                "kind": e.kind if e.kind in SUPPORTED_ACTOR_KINDS else "Box",
                "pos": [float(x) for x in e.pose[:3]],
                "size": [float(x) for x in e.size],
                "rot": [float(x) for x in e.pose[3:]],
                "dynamic": False,
                "friction": float(e.properties.get("friction", EpistemicValue(0.25)).value),
                "bounce": float(e.properties.get("bounce", EpistemicValue(0.60)).value),
            })
    spec: dict[str, Any] = {
        "revision": world.revision,
        "domain": "tabletop",
        "gravity": float(world.global_properties["gravity"].value),
        "floor_friction": float(world.global_properties["floor_friction"].value),
        "floor_bounce": float(world.global_properties["floor_bounce"].value),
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
    # Order non-wall obstacles first (closest to actor), then walls, matching v6 extract_public_geometry expectations
    obs_list = []
    wall_list = []
    haz_list = []
    for e in world.entities.values():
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
        "revision": world.revision,
        "domain": "tabletop",
        "gravity": float(world.global_properties["gravity"].value),
        "floor_friction": float(world.global_properties["floor_friction"].value),
        "floor_bounce": float(world.global_properties["floor_bounce"].value),
        "seconds": float(world.global_properties["seconds"].value),
        "actor_index": 0,
        "items": items,
        "forbidden_zone": haz_list[0] if haz_list else None,
    }


def generate_workspace_candidates(world: WorldRepresentation, n: int = 128) -> tuple[list[str], list[list[float]]]:
    """Generate 128 diverse horizontal launch commands in WORLD frame without peeking at hidden truth."""
    frame = compute_canonical_frame(world)
    # Deterministic dense speed/angle fan spanning left, center, and right corridors (public geometry only!)
    seed = int(_canon_hash({"id": world.world_id, "yaw": round(frame.yaw_rad, 3)})[:8], 16)
    rng = np.random.default_rng(seed)
    local_cmds: list[list[float]] = []
    vxs = np.linspace(2.2, 6.8, 16)
    vzs = np.linspace(-2.6, 2.6, 8)
    for vx in vxs:
        for vz in vzs:
            jx = float(rng.uniform(-0.05, 0.05))
            jz = float(rng.uniform(-0.05, 0.05))
            local_cmds.append([round(float(vx + jx), 3), 0.0, round(float(vz + jz), 3)])
    local_cmds = local_cmds[:n]
    world_cmds = [[round(c, 3) for c in frame.to_world_vec(v)] for v in local_cmds]
    ids = [f"A{i:03d}" for i in range(len(world_cmds))]
    return ids, world_cmds


# ---------------------------------------------------------------------------
# Built-in Starter Compatible Scenes (Zero Hardcoded Solutions!)
# ---------------------------------------------------------------------------

def get_starter_scenes() -> dict[str, dict[str, Any]]:
    """Three diverse compatible rigid-body scenes — including a rotated, offset-origin workshop!"""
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
    """Construct optional synthetic hidden physics anomaly in WORLD coordinates for testing the learning loop.

    NEVER passed to any planner or neural model! Only used inside authoritative reference simulation.
    """
    if not anomaly_kind or anomaly_kind == "none":
        return None
    frame = compute_canonical_frame(world)
    if abs(frame.yaw_rad) < 1e-3:
        box = [
            round(frame.origin_x + 1.05, 3),
            round(frame.origin_x + 3.45, 3),
            round(frame.origin_z + 0.45, 3),
            round(frame.origin_z + 2.50, 3),
        ]
    else:
        # Center a compact world-axis patch inside the rotated upper lane so it doesn't spill into the lower lane!
        center_w = frame.to_world_pt([2.25, 0.0, 1.45])
        box = [
            round(center_w[0] - 1.15, 3),
            round(center_w[0] + 1.15, 3),
            round(center_w[2] - 1.05, 3),
            round(center_w[2] + 1.05, 3),
        ]
    if anomaly_kind == "rough_patch":
        return {"kind": "localized_rough_strip", "box": box, "extra_decel": 3.15}
    if anomaly_kind == "crosswind_pos":
        acc_w = frame.to_world_vec([0.0, 0.0, 2.65])
        return {"kind": "localized_crosswind_zone", "box": box, "accel": [round(a, 3) for a in acc_w]}
    if anomaly_kind == "crosswind_neg":
        acc_w = frame.to_world_vec([0.0, 0.0, -2.65])
        return {"kind": "localized_crosswind_zone", "box": box, "accel": [round(a, 3) for a in acc_w]}
    if anomaly_kind == "unseen_bumper":
        # Genuine unseen OOD extreme drag/barrier inside the upper lane (to test honest OOD warning!)
        return {"kind": "localized_rough_strip", "box": box, "extra_decel": 14.0}
    raise ValueError(f"Unknown anomaly_kind '{anomaly_kind}'")


# ---------------------------------------------------------------------------
# Frozen v6 dense_small Revision Backend (Warm Singleton + Canonical Adapter)
# ---------------------------------------------------------------------------

class V6DenseSmallRevisionBackend:
    """Frozen v6 dense_small (0.47M) neural revision backend with canonical frame adapter & OOD guard."""

    backend_id = "neural_v6"

    def __init__(self, checkpoint_path: Path = DEFAULT_V6_CHECKPOINT) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self._model: CrossedRevisionModelV6 | None = None
        self._device_name = "cpu"
        self._checkpoint_sha256 = "MISSING"
        self._status = "unloaded"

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
            "checkpoint_sha256": hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()[:16],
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
                "neural_meta": {
                    **self.inspect(),
                    "revision_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            }

        # Zero observations or zero observed discrepancy -> preserve exact nominal trajectories!
        max_obs_err = 0.0
        for o, onom in zip(obs_dicts, obs_nominal_rows):
            po = resample_path(o["actor_path"], HORIZON)
            pn = resample_path(onom["actor_path"], HORIZON)
            max_obs_err = max(max_obs_err, float(np.linalg.norm(po[-1] - pn[-1])))

        if not obs_dicts or max_obs_err < 0.035:
            return {
                "rows": copy.deepcopy(nominal_rows),
                "uncertainties": [0.06] * len(nominal_rows),
                "invalid_probs": [0.0] * len(nominal_rows),
                "abstained": False,
                "abstention_reason": None,
                "support": support,
                "obs_self_fit_ratio": 0.0,
                "ood_warning": None,
                "neural_meta": {
                    **self.inspect(),
                    "revision_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "zero_evidence_passthrough": True,
                },
            }

        import torch

        frame = compute_canonical_frame(world)
        canon_nom_world = world_to_canonical_public_spec(world, frame)

        # Transform candidates and nominal rows into canonical actor frame
        local_actions = [frame.to_local_vec(a) for a in actions]
        local_nom_rows = []
        for r in nominal_rows:
            lr = dict(r)
            lr["actor_path"] = frame.to_local_path(r["actor_path"])
            lr["end_pos"] = lr["actor_path"][-1]
            local_nom_rows.append(lr)

        # Transform up to 4 most recent observations into canonical frame
        recent_obs = obs_dicts[-4:]
        recent_obs_nom = obs_nominal_rows[-4:]
        local_obs = []
        local_obs_nom = []
        for o, onom in zip(recent_obs, recent_obs_nom):
            local_obs.append({
                "action": frame.to_local_vec(o["action"]),
                "actor_path": frame.to_local_path(o["actor_path"]),
            })
            local_obs_nom.append({
                "actor_path": frame.to_local_path(onom["actor_path"]),
                "min_obstacle_clearance_m": onom.get("min_obstacle_clearance_m", 1.0),
                "min_forbidden_clearance_m": onom.get("min_forbidden_clearance_m", 1.0),
                "obstacle_hit": onom.get("obstacle_hit", False),
                "forbidden_hit": onom.get("forbidden_hit", False),
            })

        # Keep real observations separate for self-fit check; pad remaining slots (< 4) with
        # strictly public zero-residual nominal priors so FlattenedHistoryEncoder's 4-slot mean+max
        # pooling stays inside its trained distribution when the user supplies 1-3 clips!
        real_local_obs = list(local_obs)
        real_local_obs_nom = list(local_obs_nom)
        if len(local_obs) < 4:
            # Pick public nominal candidates from the opposite-z half-plane (zero residual, zero truth)
            prior_cands = [
                (la, lr) for la, lr in zip(local_actions, local_nom_rows)
                if la[2] < -0.8 and not lr.get("obstacle_hit") and not lr.get("forbidden_hit")
            ] or list(zip(local_actions, local_nom_rows))
            step = max(1, len(prior_cands) // 4)
            p_idx = 0
            while len(local_obs) < 4:
                la, lr = prior_cands[(p_idx * step) % len(prior_cands)]
                p_idx += 1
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

            # OOD self-consistency check on REAL observed actions only!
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

        # Measure how well neural revision explained the REAL observed trajectories (catches OOD mechanisms!)
        nom_errs = []
        post_errs = []
        for idx_o, o in enumerate(real_local_obs):
            true_p = resample_path(o["actor_path"], HORIZON)
            nom_errs.append(float(np.linalg.norm(true_p[-1] - pn_obs[idx_o, -1])))
            post_errs.append(float(np.linalg.norm(true_p[-1] - pred_obs_paths[idx_o, -1])))
        sum_nom = sum(nom_errs)
        obs_fit_ratio = round(sum(post_errs) / max(1e-6, sum_nom), 3) if sum_nom > 0.04 else 0.0
        ood_warning = None
        if obs_fit_ratio > 0.70:
            ood_warning = (
                f"Observation appears out-of-distribution for v6 tabletop model "
                f"(residual reduced only {max(0.0, (1.0 - obs_fit_ratio) * 100.0):.0f}%); "
                f"damping neural revisions to prevent harmful over-correction."
            )
            # Conservative damping when self-consistency fails (prevents 4/5 -> 0/5 unseen-bumper regressions!)
            damp = max(0.0, min(1.0, (1.0 - obs_fit_ratio) / 0.30))
            d_local = d_local * damp
            sigma = np.maximum(sigma, 0.45)

        # Rotate predicted residuals back into WORLD coordinates and apply strict v5 forecast contract
        d_world = frame.to_world_delta_array(d_local)
        rev_rows, unc_list, inv_list, _ = apply_revision_and_eval_v5(
            "tabletop", rapier_world, nominal_rows, d_world, sigma, inv_p
        )
        # Re-check all hazard zones cleanly in world coordinates
        _apply_all_hazards_clearance(rev_rows, world)
        rev_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "rows": rev_rows,
            "uncertainties": unc_list,
            "invalid_probs": inv_list,
            "abstained": False,
            "abstention_reason": None,
            "support": support,
            "obs_self_fit_ratio": obs_fit_ratio,
            "ood_warning": ood_warning,
            "neural_meta": {
                **self.inspect(),
                "revision_ms": rev_ms,
                "canonical_yaw_deg": round(math.degrees(frame.yaw_rad), 1),
                "obs_self_fit_ratio": obs_fit_ratio,
                "ood_warning": ood_warning,
            },
        }


def _apply_all_hazards_clearance(rows: list[dict[str, Any]], world: WorldRepresentation) -> None:
    actor = get_actor_entity(world)
    actor_r = max(float(actor.size[0]), float(actor.size[2])) * 0.5
    hazards = [e for e in world.entities.values() if e.kind == "hazard_zone"]
    if not hazards:
        return
    for r in rows:
        path = r["actor_path"]
        min_cl = float(r.get("min_forbidden_clearance_m", 99.0))
        hit = bool(r.get("forbidden_hit", False))
        for p in path:
            px, pz = float(p[0]), float(p[2])
            for hz in hazards:
                dx = max(0.0, abs(px - float(hz.pose[0])) - float(hz.size[0] * 0.5))
                dz = max(0.0, abs(pz - float(hz.pose[2])) - float(hz.size[2] * 0.5))
                cl = math.hypot(dx, dz) - actor_r
                if cl < min_cl:
                    min_cl = cl
                if cl <= 0.0:
                    hit = True
        r["min_forbidden_clearance_m"] = round(min_cl, 4)
        r["forbidden_hit"] = hit


def score_and_rank_routes(
    world: WorldRepresentation,
    action_ids: list[str],
    actions: list[list[float]],
    rows: list[dict[str, Any]],
    uncertainties: list[float],
    invalid_probs: list[float],
) -> list[dict[str, Any]]:
    """Score & rank all candidate futures on the current user goal (goal never leaked into revision!)."""
    goal_e = get_goal_entity(world)
    gx, gz = float(goal_e.pose[0]), float(goal_e.pose[2])
    grad = float(goal_e.properties["radius_m"].value)
    scored: list[dict[str, Any]] = []
    for aid, act, row, unc, inv in zip(action_ids, actions, rows, uncertainties, invalid_probs):
        end = row["end_pos"]
        dist = math.hypot(float(end[0]) - gx, float(end[2]) - gz)
        haz = bool(row.get("forbidden_hit", False))
        obs = bool(row.get("obstacle_hit", False))
        pred_pass = (dist <= grad) and (not haz) and (not obs)
        # Conservative risk-aware ranking score (lower is better)
        cost = dist + (0.35 * float(unc)) + (0.25 * float(inv)) + (5.0 if haz else 0.0) + (3.5 if obs else 0.0)
        scored.append({
            "id": aid,
            "action": [round(float(x), 3) for x in act],
            "path": [[round(float(c), 4) for c in p] for p in row["actor_path"]],
            "end_pos": [round(float(c), 4) for c in end],
            "dist_m": round(dist, 4),
            "pred_pass": pred_pass,
            "hazard": haz,
            "obstacle": obs,
            "uncertainty_m": round(float(unc), 4),
            "invalid_prob": round(float(inv), 4),
            "rank_cost": round(cost, 4),
        })
    scored.sort(key=lambda r: (0 if r["pred_pass"] else 1, r["rank_cost"], r["id"]))
    return scored


# ---------------------------------------------------------------------------
# Stateful-Per-Request Unified Workspace Orchestrator
# ---------------------------------------------------------------------------

class UnifiedWorkspaceService:
    """Stateless-per-request service owning persistent warm Rapier + v6 dense_small backends."""

    def __init__(
        self,
        *,
        rollout_backend: RapierRolloutBackend | None = None,
        neural_backend: V6DenseSmallRevisionBackend | None = None,
    ) -> None:
        self.rollout = rollout_backend or RapierRolloutBackend()
        self.neural = neural_backend or V6DenseSmallRevisionBackend()

    def close(self) -> None:
        self.rollout.close()

    def _replay_observations_nominal(
        self,
        world: WorldRepresentation,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Replay each stored observation under its observation-time nominal scene layout."""
        obs_dicts: list[dict[str, Any]] = []
        obs_nom_rows: list[dict[str, Any]] = []
        for o in world.observations:
            if o.obs_layout is not None:
                w_snap = scene_dict_to_world(o.obs_layout)
            else:
                w_snap = world
            spec = world_to_rapier_spec(w_snap, hidden_mechanism=None)
            nom_row = self.rollout.simulate_one(spec, o.action, rate_hz=120)
            obs_dicts.append({"obs_id": o.obs_id, "label": o.label, "action": list(o.action), "actor_path": o.actor_path, "end_pos": o.end_pos})
            obs_nom_rows.append(nom_row)
        return obs_dicts, obs_nom_rows

    def _update_physical_memory(
        self,
        world: WorldRepresentation,
        obs: ObservationRecord,
        nom_row: dict[str, Any],
    ) -> dict[str, Any]:
        p_obs = resample_path(obs.actor_path, HORIZON)
        p_nom = resample_path(nom_row["actor_path"], HORIZON)
        diffs = p_obs - p_nom
        norms = np.linalg.norm(diffs, axis=1)
        max_idx = int(np.argmax(norms))
        max_err = float(norms[max_idx])
        end_err = float(norms[-1])
        # Find earliest step where discrepancy exceeds 3 cm (localized trigger region!)
        trig_indices = np.where(norms > 0.03)[0]
        trig_idx = int(trig_indices[0]) if len(trig_indices) else max_idx
        trig_pos = [round(float(x), 3) for x in p_nom[trig_idx]]
        mean_res = [round(float(x), 3) for x in np.mean(diffs[trig_idx:], axis=0)]

        actor = get_actor_entity(world)
        surprise = end_err > 0.05 or max_err > 0.06
        if surprise:
            mem_id = f"mem_obs_{obs.obs_id[:8]}"
            world.physical_memory.upsert(
                PhysicalMemoryEntry(
                    memory_id=mem_id,
                    entity_id=actor.entity_id,
                    entity_kind=actor.kind,
                    tags=["workspace_discrepancy", world.domain],
                    mechanism_signature="observed_trajectory_discrepancy_v1",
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
                    epistemic_label="observed_physical_discrepancy",
                )
            )
        return {
            "surprise_detected": surprise,
            "end_error_m": round(end_err, 4),
            "max_error_m": round(max_err, 4),
            "trigger_pos": trig_pos,
            "mean_residual_xz": [mean_res[0], mean_res[2]],
        }

    def _plan_for_backend(
        self,
        world: WorldRepresentation,
        backend: str,
        action_ids: list[str],
        actions: list[list[float]],
        rapier_spec: dict[str, Any],
        nom_rows: list[dict[str, Any]],
        obs_dicts: list[dict[str, Any]],
        obs_nom_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if backend == "nominal":
            rev_rows = copy.deepcopy(nom_rows)
            _apply_all_hazards_clearance(rev_rows, world)
            unc = [0.06] * len(actions)
            inv = [0.0] * len(actions)
            meta = {"backend": "nominal", "checkpoint_sha256": "NONE", "revision_ms": round((time.perf_counter() - t0) * 1000.0, 2), "status": "native_rapier_nominal"}
        elif backend == "analytical":
            if obs_dicts:
                bg = apply_tabletop_spatial_correction_v5_fast(rapier_spec, nom_rows, actions, obs_dicts, obs_nom_rows)
                rev_rows = bg["rows"]
                unc = bg["uncertainties"]
                inv = [0.0] * len(actions)
                _apply_all_hazards_clearance(rev_rows, world)
            else:
                rev_rows = copy.deepcopy(nom_rows)
                _apply_all_hazards_clearance(rev_rows, world)
                unc = [0.06] * len(actions)
                inv = [0.0] * len(actions)
            meta = {"backend": "analytical", "checkpoint_sha256": "NONE", "revision_ms": round((time.perf_counter() - t0) * 1000.0, 2), "status": "spatial_residual_analytical"}
        elif backend == "neural_v6":
            res = self.neural.revise_pool(world, rapier_spec, actions, nom_rows, obs_dicts, obs_nom_rows)
            rev_rows = res["rows"]
            unc = res["uncertainties"]
            inv = res["invalid_probs"]
            meta = {
                "backend": "neural_v6",
                **res["neural_meta"],
                "abstained": res["abstained"],
                "abstention_reason": res["abstention_reason"],
                "support": res["support"],
            }
        else:
            raise ValueError(f"Unknown backend '{backend}'; expected one of {SUPPORTED_BACKENDS}")

        routes = score_and_rank_routes(world, action_ids, actions, rev_rows, unc, inv)
        forecast_digest = _canon_hash([{"id": r["id"], "end": r["end_pos"], "pass": r["pred_pass"]} for r in routes])
        return {"routes": routes, "forecast_digest": forecast_digest, "meta": meta}

    def _build_response(
        self,
        world: WorldRepresentation,
        *,
        backend: str,
        anomaly: str,
        inference: dict[str, Any] | None = None,
        observed: dict[str, Any] | None = None,
        probe_prior: list[list[float]] | None = None,
        prior_routes: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        action_ids, actions = generate_workspace_candidates(world, n=128)
        rapier_spec = world_to_rapier_spec(world, hidden_mechanism=None)
        nom_rows, rollout_ms = self.rollout.simulate_batch(rapier_spec, actions, rate_hz=120)
        obs_dicts, obs_nom_rows = self._replay_observations_nominal(world)

        # Compute active backend AND lightweight contender comparison on the exact same evidence!
        plans: dict[str, dict[str, Any]] = {}
        for bk in SUPPORTED_BACKENDS:
            plans[bk] = self._plan_for_backend(
                world, bk, action_ids, actions, rapier_spec, nom_rows, obs_dicts, obs_nom_rows
            )

        active = plans[backend]
        goal_e = get_goal_entity(world)
        goal_obj = {
            "target_xz": [round(float(goal_e.pose[0]), 4), round(float(goal_e.pose[2]), 4)],
            "radius_m": float(goal_e.properties["radius_m"].value),
            "label": goal_e.name,
        }
        ckpt_sha = str(active["meta"].get("checkpoint_sha256", "NONE"))
        bound_digest = _canon_hash({
            "world_revision": world.revision,
            "observations_digest": _canon_hash([o.to_dict() for o in world.observations]),
            "backend": backend,
            "checkpoint_sha256": ckpt_sha,
            "anomaly": anomaly,
            "goal": goal_obj,
            "forecast_digest": active["forecast_digest"],
        })

        # Track route changes if prior_routes supplied
        changes = None
        if prior_routes is not None:
            old_pass = {r["id"] for r in prior_routes if r["pred_pass"]}
            new_pass = {r["id"] for r in active["routes"] if r["pred_pass"]}
            changes = {
                "newly_invalidated_ids": sorted(old_pass - new_pass),
                "newly_rescued_ids": sorted(new_pass - old_pass),
                "top_changed": (prior_routes[0]["id"] != active["routes"][0]["id"]) if (prior_routes and active["routes"]) else False,
            }

        contenders = {}
        for bk in SUPPORTED_BACKENDS:
            top = plans[bk]["routes"][0]
            contenders[bk] = {
                "id": top["id"],
                "dist_m": top["dist_m"],
                "pred_pass": top["pred_pass"],
                "pass_count": sum(1 for r in plans[bk]["routes"] if r["pred_pass"]),
                "ms": plans[bk]["meta"]["revision_ms"],
                "status": plans[bk]["meta"].get("status", bk),
                "abstained": bool(plans[bk]["meta"].get("abstained", False)),
            }

        return {
            "world": world.to_dict(),
            "portable_scene": world_to_portable_scene(world),
            "goal": goal_obj,
            "backend": backend,
            "anomaly": anomaly,
            "support": check_v6_neural_support(world),
            "backend_meta": {**active["meta"], "nominal_rollout_ms": round(rollout_ms, 2)},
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
        op = req.get("op", "start")
        backend = str(req.get("backend", "neural_v6"))
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported backend '{backend}'")
        anomaly = str(req.get("anomaly", "rough_patch"))

        if op == "start":
            starters = get_starter_scenes()
            scene_id = str(req.get("scene_id", "corridor_split"))
            if scene_id not in starters:
                raise ValueError(f"Unknown starter scene '{scene_id}'")
            scene_raw = copy.deepcopy(starters[scene_id])
            anomaly = str(req.get("anomaly", scene_raw.get("default_anomaly", "rough_patch")))
            world = scene_dict_to_world(scene_raw)
            return self._build_response(world, backend=backend, anomaly=anomaly)

        if op == "import_scene":
            raw = req.get("data")
            if isinstance(raw, str):
                raw = json.loads(raw)
            world = scene_dict_to_world(raw)
            return self._build_response(world, backend=backend, anomaly=anomaly)

        # All other operations require a valid world snapshot
        world = scene_dict_to_world(req["world"])

        if op == "replan":
            return self._build_response(world, backend=backend, anomaly=anomaly)

        if op == "edit":
            edits = req.get("edits", {})
            before_plan = self._build_response(world, backend=backend, anomaly=anomaly)
            entity_edits: list[dict[str, Any]] = []
            actor = get_actor_entity(world)
            goal_e = get_goal_entity(world)

            if "goal_xz" in edits and edits["goal_xz"] is not None:
                gx, gz = _vec(edits["goal_xz"], 2, -50.0, 50.0, "goal_xz")
                goal_e.pose[0], goal_e.pose[2] = gx, gz
                entity_edits.append({"entity_id": goal_e.entity_id, "pose_xz": [gx, gz]})
            if "goal_radius_m" in edits and edits["goal_radius_m"] is not None:
                gr = _num(edits["goal_radius_m"], 0.15, 3.0, "goal_radius_m")
                goal_e.properties["radius_m"].value = gr
                goal_e.size = [gr * 2.0, 0.04, gr * 2.0]
                entity_edits.append({"entity_id": goal_e.entity_id, "radius_m": gr})
            if "mass_kg" in edits and edits["mass_kg"] is not None:
                m = _num(edits["mass_kg"], 0.1, 30.0, "mass_kg")
                actor.properties["mass_kg"].value = m
                actor.properties["mass_kg"].provenance = "user_edit"
                entity_edits.append({"entity_id": actor.entity_id, "mass_kg": m})
            if "floor_friction" in edits and edits["floor_friction"] is not None:
                ff = _num(edits["floor_friction"], 0.02, 1.2, "floor_friction")
                world.global_properties["floor_friction"].value = ff
                actor.properties["friction"].value = ff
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
                world, backend=backend, anomaly=anomaly, prior_routes=before_plan["routes"]
            )

        if op == "verify":
            ticket = req.get("ticket", {})
            action_id = str(ticket.get("action_id", ""))
            action = _vec(ticket.get("action"), 3, -25.0, 25.0, "ticket.action")
            expected_bound = str(ticket.get("bound_digest", ""))
            # Re-verify current bound digest strictly before grading!
            current = self._build_response(world, backend=backend, anomaly=anomaly)
            if current["bound_digest"] != expected_bound:
                raise ValueError("Stale or mismatched verification ticket (world, evidence, goal, backend, or anomaly changed).")
            matched_route = next((r for r in current["routes"] if r["id"] == action_id), None)
            if matched_route is None:
                raise ValueError(f"Action '{action_id}' not found in current bound forecast bank.")
            if any(abs(a - b) > 1e-3 for a, b in zip(matched_route["action"], action)):
                raise ValueError("Ticket action vector does not match bound forecast bank.")

            use_ref = bool(req.get("reference", True))
            hidden = build_hidden_reference_mechanism(world, anomaly) if use_ref else None
            spec = world_to_rapier_spec(world, hidden_mechanism=hidden)
            goal_e = get_goal_entity(world)
            gx, gz = float(goal_e.pose[0]), float(goal_e.pose[2])
            grad = float(goal_e.properties["radius_m"].value)

            rates_out = []
            sim_120 = None
            for hz in (120, 240):
                row = self.rollout.simulate_one(spec, action, rate_hz=hz)
                _apply_all_hazards_clearance([row], world)
                if hz == 120:
                    sim_120 = row
                dist = math.hypot(float(row["end_pos"][0]) - gx, float(row["end_pos"][2]) - gz)
                haz = bool(row.get("forbidden_hit", False))
                obs = bool(row.get("obstacle_hit", False))
                passed = (dist <= grad) and (not haz) and (not obs)
                rates_out.append({
                    "hz": hz,
                    "distance_m": round(dist, 4),
                    "hazard": haz,
                    "obstacle": obs,
                    "passed": passed,
                })
            verified_pass = all(r["passed"] for r in rates_out)
            rate_agreed = rates_out[0]["passed"] == rates_out[1]["passed"]
            return {
                "ticket": {
                    "action_id": action_id,
                    "action": action,
                    "world_revision": world.revision,
                    "bound_digest": expected_bound,
                    "backend": backend,
                },
                "reference": use_ref,
                "anomaly": anomaly if use_ref else "nominal",
                "predicted_pass_before_verify": matched_route["pred_pass"],
                "verified_pass": verified_pass,
                "rate_agreed": rate_agreed,
                "rates": rates_out,
                "actual_path": [[round(float(c), 4) for c in p] for p in sim_120["actor_path"]],
                "actual_timestamps": sim_120["timestamps"],
                "actual_end_pos": [round(float(c), 4) for c in sim_120["end_pos"]],
            }

        if op == "observe":
            before_plan = self._build_response(world, backend=backend, anomaly=anomaly)
            raw_obs = req.get("observation")
            if raw_obs is None:
                # Run a canonical upper-lane probe in reference simulation
                frame = compute_canonical_frame(world)
                probe_act = [round(c, 3) for c in frame.to_world_vec([5.15, 0.0, 1.85])]
                label = f"Reference probe ({anomaly})"
                spec_ref = world_to_rapier_spec(world, hidden_mechanism=build_hidden_reference_mechanism(world, anomaly))
                sim_ref = self.rollout.simulate_one(spec_ref, probe_act, rate_hz=120)
                obs_path = sim_ref["actor_path"]
                obs_ts = sim_ref["timestamps"]
                source_kind = "simulator_probe"
            else:
                probe_act = _vec(raw_obs["action"], 3, -25.0, 25.0, "observation.action")
                obs_path = [_vec(p, 3, -100.0, 100.0, "observation.path_pt") for p in raw_obs["actor_path"]]
                if len(obs_path) < 5 or len(obs_path) > 601:
                    raise ValueError("Observation track must contain 5..601 3D points.")
                obs_ts = raw_obs.get("timestamps") or [round(i * 0.0333, 4) for i in range(len(obs_path))]
                label = str(raw_obs.get("label", "Recorded observation"))[:64]
                source_kind = str(raw_obs.get("source_kind", "recorded_clip"))

            # Nominal replay of this exact observation under current layout
            spec_nom = world_to_rapier_spec(world, hidden_mechanism=None)
            nom_row = self.rollout.simulate_one(spec_nom, probe_act, rate_hz=120)

            # Store portable scene geometry snapshot at observation time (flat, non-recursive, always reloadable!)
            obs_ts_f = [float(t) for t in obs_ts]
            obs_path_f = [[float(c) for c in p] for p in obs_path]
            obs_rec = ObservationRecord(
                obs_id=uuid4().hex[:12],
                label=label,
                action=[float(x) for x in probe_act],
                timestamps=obs_ts_f,
                actor_path=obs_path_f,
                end_pos=list(obs_path_f[-1]),
                source_kind=source_kind,
                world_revision_when_observed=world.revision,
                obs_layout=_to_float_tree(world_to_portable_scene(world)),
            )
            world.observations.append(obs_rec)
            inf = self._update_physical_memory(world, obs_rec, nom_row)
            world.refresh_revision()
            return self._build_response(
                world,
                backend=backend,
                anomaly=anomaly,
                inference=inf,
                observed=obs_rec.to_dict(),
                probe_prior=nom_row["actor_path"],
                prior_routes=before_plan["routes"],
            )

        raise ValueError(f"Unsupported workspace operation '{op}'")
