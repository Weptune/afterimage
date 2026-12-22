"""Rung 4 engine-agnostic sampling/CEM planner (Task 0).

Uses ONLY the World contract (reset, act, observe, action_limits, capabilities) and numpy.
Must NEVER import any physics engine or simulation backend. This is the Rung 4 floor that
higher-rung model-based methods must beat.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .contract import GoalFn, GoalResult, Observation, World


@dataclass(frozen=True)
class PlanResult:
    solved: bool
    verified: bool
    rung: int
    trials: int
    best_actions: np.ndarray
    best_loss: float
    best_goal: GoalResult
    elapsed_s: float
    best_trace: list[Observation]


class Rung4Planner:
    """Plain sampling + elite-mutation search through the World contract only."""

    def __init__(self, elite_frac: float = 0.25, mutate_prob: float = 0.65):
        self.elite_frac = float(elite_frac)
        self.mutate_prob = float(mutate_prob)

    def solve(
        self,
        world: World,
        total_steps: int,
        *,
        stages: int = 3,
        budget: int = 64,
        sample_every: int = 1,
        seed: int = 3181,
        goal_fn: GoalFn | None = None,
        stop_on_first: bool = True,
        reset_seed: int | None = None,
    ) -> PlanResult:
        t0 = perf_counter()
        low, high = world.action_limits()
        low = np.asarray(low, dtype=np.float64)
        high = np.asarray(high, dtype=np.float64)
        mid = 0.5 * (low + high)
        span = np.maximum(high - low, 1e-9)
        dim = len(low)

        rng = np.random.default_rng(seed)
        eval_fn = goal_fn if goal_fn is not None else world.evaluate_goal

        # Build deterministic opening probes (zero/mid, then multi-scale axis sweeps)
        opening: list[np.ndarray] = [np.tile(mid, (stages, 1))]
        for power in (1.0, 0.4, 0.1):
            for d in range(min(dim, 8)):
                for sign in (1.0, -1.0):
                    u = mid.copy()
                    u[d] = np.clip(mid[d] + sign * power * 0.5 * span[d], low[d], high[d])
                    opening.append(np.tile(u, (stages, 1)))
            if dim > 4:
                break

        elite: list[tuple[float, np.ndarray]] = []
        best_loss = float("inf")
        best_actions = opening[0].copy()
        best_goal = GoalResult(ok=False, loss=float("inf"))
        best_trace: list[Observation] = []

        trials = 0
        for idx in range(budget):
            if idx < len(opening):
                seq = opening[idx]
            elif elite and rng.random() < self.mutate_prob:
                if len(elite) >= 3 and rng.random() < 0.5:
                    # Adaptive CEM draw from current top elites (automatically shrinks scale near solutions!)
                    arr = np.stack([e[1] for e in elite], axis=0)
                    mu = arr.mean(axis=0)
                    sd = np.maximum(arr.std(axis=0), 0.005 * span)
                    seq = np.clip(mu + rng.normal(size=mu.shape) * sd, low, high)
                else:
                    parent = elite[int(rng.integers(len(elite)))][1]
                    seq = parent.copy()
                    mask = rng.random(seq.shape) < rng.uniform(0.25, 1.0)
                    if not mask.any():
                        mask[int(rng.integers(stages)), int(rng.integers(dim))] = True
                    scale = float(rng.choice([0.006, 0.025, 0.08, 0.22]))
                    seq = np.clip(seq + mask * rng.normal(size=seq.shape) * span * scale, low, high)
            else:
                # Fresh multi-scale random sequence around mid (covers both gentle and full-range commands)
                amp = float(rng.choice([0.15, 0.45, 1.0]))
                if stages > 1 and rng.random() < 0.75:
                    seq = mid + (rng.uniform(low, high, size=(stages, dim)) - mid) * amp
                else:
                    seq = mid + (np.tile(rng.uniform(low, high, size=(1, dim)), (stages, 1)) - mid) * amp
                seq = np.clip(seq, low, high)

            trace = world.run_sequence(seq, total_steps=total_steps, sample_every=sample_every, seed=reset_seed)
            trials += 1
            res = eval_fn(trace)
            loss = float(res.loss) if np.isfinite(res.loss) else float("inf")

            if res.ok or loss < best_loss:
                if (res.ok and not best_goal.ok) or (res.ok == best_goal.ok and loss < best_loss):
                    best_loss = loss
                    best_actions = seq.copy()
                    best_goal = res
                    best_trace = trace

            if np.isfinite(loss):
                elite.append((loss, seq.copy()))
                elite.sort(key=lambda item: item[0])
                max_elite = min(4, max(2, int(round(budget * self.elite_frac))))
                if len(elite) > max_elite:
                    del elite[max_elite:]

            if stop_on_first and best_goal.ok:
                break

        # Independent replay verification from a clean reset before claiming solved
        verified = False
        if best_goal.ok:
            replay_trace = world.run_sequence(
                best_actions, total_steps=total_steps, sample_every=sample_every, seed=reset_seed
            )
            replay_res = eval_fn(replay_trace)
            verified = bool(replay_res.ok)
            if verified:
                best_goal = replay_res
                best_trace = replay_trace

        return PlanResult(
            solved=bool(best_goal.ok and verified),
            verified=verified,
            rung=4,
            trials=trials,
            best_actions=best_actions,
            best_loss=float(best_loss),
            best_goal=best_goal,
            elapsed_s=float(perf_counter() - t0),
            best_trace=best_trace,
        )
