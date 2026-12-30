"""System 2: Unified Multi-Mode World Model (Physics-Dominant | Hybrid Revision | Learning-Dominant).

Separates world dynamics intelligence cleanly from any single simulator or UI:
  - OperatingMode.PHYSICS_DOMINANT: fast native physics rollouts for known rigid/articulated scenes
  - OperatingMode.HYBRID_REVISION : cached nominal physics + learned/evidence-conditioned revision
                                    + persistent physical memory + uncertainty-gated selective resim
  - OperatingMode.LEARNING_DOMINANT: pluggable neural/latent dynamics rollout interface for
                                     unmodeled machinery or video-only environments
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol

import numpy as np

from .world_state import ObservationRecord, PhysicalMemoryEntry, WorldRepresentation


class OperatingMode(str, Enum):
    PHYSICS_DOMINANT = "physics_dominant"
    HYBRID_REVISION = "hybrid_revision"
    LEARNING_DOMINANT = "learning_dominant"


@dataclass
class TrajectoryForecast:
    """Canonical forecasted future shared across all backends, planners, and UIs."""
    action_id: str
    action: list[float]
    timestamps: list[float]
    path: list[list[float]]
    end_pos: list[float]
    hazard_hit: bool
    obstacle_hit: bool
    min_hazard_clearance_m: float
    min_obstacle_clearance_m: float
    contact_status: str              # simulated_nominal | revised_cached | uncertain_post_correction | learned_rollout
    uncertainty_m: float
    invalid_prob: float
    mode_used: str
    source_revision: str
    epistemic_label: str = "model_forecast_not_verified"
    revision_status: str = "fresh"   # fresh | reused | revised | newly_invalidated | newly_rescued
    touched_conveyor: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DynamicsBackend(Protocol):
    mode: OperatingMode

    def forecast_batch(
        self,
        world: WorldRepresentation,
        action_ids: list[str],
        actions: list[list[float]],
        *,
        cached_nominal: list[TrajectoryForecast] | None = None,
    ) -> list[TrajectoryForecast]: ...


class LearningDominantBackend:
    """Pluggable learning-dominant dynamics backend for mechanisms without closed-form equations."""

    mode = OperatingMode.LEARNING_DOMINANT

    def __init__(self, rollout_fn: Callable[[WorldRepresentation, list[float]], dict[str, Any]] | None = None) -> None:
        self._rollout_fn = rollout_fn

    def forecast_batch(
        self,
        world: WorldRepresentation,
        action_ids: list[str],
        actions: list[list[float]],
        *,
        cached_nominal: list[TrajectoryForecast] | None = None,
    ) -> list[TrajectoryForecast]:
        out: list[TrajectoryForecast] = []
        # Gather any learned latent context from persistent physical memory
        mem_entries = list(world.physical_memory.entries.values())
        latent_drift = np.zeros(3, dtype=np.float64)
        if mem_entries:
            ctx = np.asarray(mem_entries[0].latent_context, dtype=np.float64)
            latent_drift[: min(3, len(ctx))] = ctx[:3]

        for aid, act in zip(action_ids, actions):
            if self._rollout_fn is not None:
                res = self._rollout_fn(world, act)
                path = res["path"]
                ts = res["timestamps"]
                haz = bool(res.get("hazard_hit", False))
                obs = bool(res.get("obstacle_hit", False))
                mh = float(res.get("min_hazard_clearance_m", 9.0))
                mo = float(res.get("min_obstacle_clearance_m", 9.0))
                unc = float(res.get("uncertainty_m", 0.12))
            else:
                # Minimal self-contained latent rollout fallback when no external learned checkpoint is mounted
                ts = [round(i * 0.1, 3) for i in range(21)]
                vx, vy, vz = float(act[0]), float(act[1]) if len(act) > 1 else 0.0, float(act[2]) if len(act) > 2 else 0.0
                path = [
                    [round(vx * t * 0.45 + latent_drift[0] * t * t, 4),
                     round(vy * t * 0.45 + latent_drift[1] * t * t, 4),
                     round(vz * t * 0.45 + latent_drift[2] * t * t, 4)]
                    for t in ts
                ]
                haz, obs, mh, mo, unc = False, False, 9.0, 9.0, 0.18
            out.append(TrajectoryForecast(
                action_id=aid, action=[float(x) for x in act], timestamps=ts, path=path, end_pos=path[-1],
                hazard_hit=haz, obstacle_hit=obs, min_hazard_clearance_m=mh, min_obstacle_clearance_m=mo,
                contact_status="learned_rollout", uncertainty_m=unc, invalid_prob=0.15,
                mode_used=self.mode.value, source_revision=world.revision,
                epistemic_label="learning_dominant_forecast_unverified",
            ))
        return out


class UnifiedWorldModel:
    """Routes between Physics-Dominant, Hybrid Revision, and Learning-Dominant backends automatically."""

    def __init__(
        self,
        *,
        physics_backend: DynamicsBackend,
        hybrid_backend: DynamicsBackend | None = None,
        learning_backend: DynamicsBackend | None = None,
        inference_fn: Callable[[WorldRepresentation, ObservationRecord, list[TrajectoryForecast]], dict[str, Any]] | None = None,
    ) -> None:
        self.physics_backend = physics_backend
        self.hybrid_backend = hybrid_backend
        self.learning_backend = learning_backend or LearningDominantBackend()
        self._inference_fn = inference_fn

    def select_mode(self, world: WorldRepresentation, requested_mode: OperatingMode | None = None) -> OperatingMode:
        """Select operating mode based on explicit request, learned memory presence, or unmodeled machinery."""
        if requested_mode is not None:
            return requested_mode
        if any(e.machinery_params.get("unmodeled_dynamics_only", False) for e in world.entities.values()):
            return OperatingMode.LEARNING_DOMINANT
        if (world.observations or world.physical_memory.entries) and self.hybrid_backend is not None:
            return OperatingMode.HYBRID_REVISION
        return OperatingMode.PHYSICS_DOMINANT

    def forecast(
        self,
        world: WorldRepresentation,
        action_ids: list[str],
        actions: list[list[float]],
        *,
        mode: OperatingMode | None = None,
        cached_nominal: list[TrajectoryForecast] | None = None,
    ) -> tuple[OperatingMode, list[TrajectoryForecast]]:
        chosen = self.select_mode(world, requested_mode=mode)
        if chosen == OperatingMode.PHYSICS_DOMINANT:
            return chosen, self.physics_backend.forecast_batch(world, action_ids, actions, cached_nominal=cached_nominal)
        if chosen == OperatingMode.HYBRID_REVISION:
            backend = self.hybrid_backend or self.physics_backend
            return chosen, backend.forecast_batch(world, action_ids, actions, cached_nominal=cached_nominal)
        return chosen, self.learning_backend.forecast_batch(world, action_ids, actions, cached_nominal=cached_nominal)

    def infer_from_observation(
        self,
        world: WorldRepresentation,
        observation: ObservationRecord,
        cached_nominal: list[TrajectoryForecast],
    ) -> dict[str, Any]:
        """Compare observation against nominal prediction, localize surprise, and update persistent memory."""
        if self._inference_fn is not None:
            return self._inference_fn(world, observation, cached_nominal)
        # Default residual summary when no domain-specific inference function is attached
        nom_fc = self.physics_backend.forecast_batch(world, ["obs_probe"], [observation.action])[0]
        p_obs = np.asarray(observation.actor_path, dtype=np.float64)
        p_nom = np.asarray(nom_fc.path, dtype=np.float64)
        n = min(len(p_obs), len(p_nom))
        end_err = float(np.linalg.norm(p_obs[n - 1] - p_nom[n - 1])) if n > 0 else 0.0
        return {
            "surprise_detected": end_err > 0.05,
            "end_error_m": round(end_err, 4),
            "localized_entity_id": None,
            "memory_entries_added": [],
        }
