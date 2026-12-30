"""Afterimage Core — Unified Persistent World Representation, Multi-Mode World Model,
Counterfactual Engine, and Flagship Warehouse Scenario (Milestone 1 + Milestone 4 Foundation)."""
from .world_state import (
    BranchRecord,
    EntityState,
    EpistemicValue,
    InterventionSpec,
    ObservationRecord,
    PhysicalMemoryEntry,
    PhysicalMemoryStore,
    WorldRepresentation,
    load_aiworld_v2,
    save_aiworld_v2,
)
from .world_model import OperatingMode, TrajectoryForecast, UnifiedWorldModel
from .counterfactual_engine import CounterfactualEngine, VerificationTicket
from .warehouse_scene import run_six_scene_warehouse_demo

__all__ = [
    "BranchRecord",
    "CounterfactualEngine",
    "EntityState",
    "EpistemicValue",
    "InterventionSpec",
    "ObservationRecord",
    "OperatingMode",
    "PhysicalMemoryEntry",
    "PhysicalMemoryStore",
    "TrajectoryForecast",
    "UnifiedWorldModel",
    "VerificationTicket",
    "WorldRepresentation",
    "load_aiworld_v2",
    "run_six_scene_warehouse_demo",
    "save_aiworld_v2",
]
