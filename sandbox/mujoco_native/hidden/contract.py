"""Engine-agnostic World contract (Task 0).

Everything above this module (planners, belief updaters, active test selectors) may import ONLY
this contract and pure math/ML libraries. No physics engine (MuJoCo, Rapier, Gymnasium) may ever
be imported here.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class Capabilities:
    """Declares what structure a world offers so Afterimage can choose its highest valid rung."""

    save_restore: bool = False
    public_geometry: bool = False
    editable_model: bool = False
    native_rollout: bool = False

    def highest_rung(self, model_matches: bool = False, law_fits: bool = False) -> int:
        """Return the highest operating rung (1..4) justified by available capabilities and fit."""
        if self.editable_model and model_matches:
            return 1
        if self.editable_model and law_fits:
            return 2
        if self.editable_model or self.public_geometry:
            return 3
        return 4


@dataclass(frozen=True)
class Observation:
    """Engine-neutral state snapshot returned by reset(), act(), and observe()."""

    step: int
    t: float
    vec: np.ndarray
    positions: np.ndarray | None = None
    qpos: np.ndarray | None = None
    qvel: np.ndarray | None = None
    contacts: tuple[tuple[int, int], ...] = ()
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GoalResult:
    """Engine-neutral outcome of evaluating a goal on an episode trace."""

    ok: bool
    loss: float
    details: dict[str, Any] = field(default_factory=dict)


GoalFn = Callable[[list[Observation]], GoalResult]


class World(ABC):
    """Minimal contract any world must implement: reset, act, observe, action_limits, capabilities."""

    name: str
    capabilities: Capabilities

    @abstractmethod
    def action_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (low, high) float64 arrays of shape (action_dim,)."""

    @abstractmethod
    def reset(self, seed: int | None = None) -> Observation:
        """Reset world to its initial state and return the initial Observation."""

    @abstractmethod
    def act(self, action: np.ndarray, steps: int = 1) -> Observation:
        """Apply continuous action clipped to action_limits for `steps` ticks and return Observation."""

    @abstractmethod
    def observe(self) -> Observation:
        """Return the current Observation without advancing time."""

    def evaluate_goal(self, trace: list[Observation]) -> GoalResult:
        """Evaluate the world's attached goal on an episode trace (override or pass custom goal_fn)."""
        raise NotImplementedError(f"{type(self).__name__} has no default goal; pass goal_fn.")

    def save(self) -> Any:
        """Save an exact restorable snapshot (only valid when capabilities.save_restore is True)."""
        raise NotImplementedError(f"{type(self).__name__} does not support save/restore.")

    def restore(self, snapshot: Any) -> Observation:
        """Restore a snapshot returned by save() (only valid when capabilities.save_restore is True)."""
        raise NotImplementedError(f"{type(self).__name__} does not support save/restore.")

    def run_sequence(
        self,
        stage_actions: np.ndarray,
        total_steps: int,
        sample_every: int = 1,
        seed: int | None = None,
    ) -> list[Observation]:
        """Reset and execute a piecewise-constant action sequence through the contract only."""
        stage_actions = np.asarray(stage_actions, dtype=np.float64)
        if stage_actions.ndim == 1:
            stage_actions = stage_actions[None, :]
        n_stages = len(stage_actions)
        obs = self.reset(seed=seed)
        trace = [obs]
        if total_steps <= 0:
            return trace
        # Distribute total_steps evenly across stages
        bounds = [int(round(i * total_steps / n_stages)) for i in range(n_stages + 1)]
        step_done = 0
        for s_idx in range(n_stages):
            u = stage_actions[s_idx]
            target_step = bounds[s_idx + 1]
            rem = target_step - step_done
            while rem > 0:
                chunk = min(sample_every, rem)
                obs = self.act(u, steps=chunk)
                trace.append(obs)
                rem -= chunk
                step_done += chunk
        return trace

    def close(self) -> None:
        """Release any external worker resources."""
        return None

    def __enter__(self) -> "World":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
