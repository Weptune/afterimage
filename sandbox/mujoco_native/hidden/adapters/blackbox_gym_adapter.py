"""Black-box non-MuJoCo Gymnasium adapter implementing World contract (Task 0).

Hides everything except reset, act, observe, and action_limits (all capabilities False -> Rung 4).
Runs Gymnasium in the separate `.venv-gym` subprocess so neither core nor planner ever imports gym.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from subprocess import PIPE, Popen
from typing import Any

import numpy as np

from ..contract import Capabilities, GoalResult, Observation, World

WORKER_PY = Path(__file__).with_name("gym_worker.py")


def _find_gym_python() -> str:
    env_py = os.environ.get("AFTERIMAGE_GYM_PYTHON")
    if env_py and Path(env_py).exists():
        return env_py
    root = Path(__file__).resolve().parents[4]
    for base in (root, root.parent / "afterimage-hidden"):
        for rel in ("Scripts/python.exe", "bin/python"):
            cand = base / ".venv-gym" / rel
            if cand.exists():
                return str(cand)
    raise FileNotFoundError(f"Expected isolated Gymnasium venv under {root / '.venv-gym'} or AFTERIMAGE_GYM_PYTHON")


class BlackBoxGymAdapter(World):
    """Non-MuJoCo Gymnasium environment exposed strictly as a black box (reset/act/observe only)."""

    def __init__(self, env_id: str = "MountainCarContinuous-v0", *, seed: int = 0):
        self.env_id = env_id
        self.name = f"blackbox:{env_id}"
        self.default_seed = int(seed)
        # Strictly black box: NO save/restore, NO public geometry, NO editable model!
        self.capabilities = Capabilities(
            save_restore=False,
            public_geometry=False,
            editable_model=False,
            native_rollout=False,
        )
        self._proc = Popen(
            [_find_gym_python(), "-u", str(WORKER_PY)],
            stdin=PIPE,
            stdout=PIPE,
            stderr=PIPE,
            text=True,
            encoding="utf-8",
        )
        rep = self._rpc({"op": "make", "env_id": env_id, "seed": self.default_seed})
        self._low = np.asarray(rep["low"], dtype=np.float64)
        self._high = np.asarray(rep["high"], dtype=np.float64)
        self._dt = float(rep["dt"])
        self._last_obs = self._to_obs(rep["obs"], rep["step"], False)

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Gym black-box worker exited unexpectedly: {err}")
        rep = json.loads(line)
        if "error" in rep:
            raise RuntimeError(f"Gym black-box worker error: {rep['error']}")
        return rep

    def _to_obs(self, vec: list[float], step: int, terminated: bool) -> Observation:
        arr = np.asarray(vec, dtype=np.float64)
        return Observation(
            step=int(step),
            t=float(step) * self._dt,
            vec=arr,
            info={"terminated": bool(terminated)},
        )

    def action_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self._low.copy(), self._high.copy()

    def reset(self, seed: int | None = None) -> Observation:
        rep = self._rpc({"op": "reset", "seed": self.default_seed if seed is None else int(seed)})
        self._last_obs = self._to_obs(rep["obs"], rep["step"], rep.get("terminated", False))
        return self._last_obs

    def act(self, action: np.ndarray, steps: int = 1) -> Observation:
        u = np.clip(np.asarray(action, dtype=np.float64).reshape(self._low.shape), self._low, self._high)
        rep = self._rpc({"op": "act", "action": u.tolist(), "steps": int(steps)})
        self._last_obs = self._to_obs(rep["obs"], rep["step"], rep.get("terminated", False))
        return self._last_obs

    def observe(self) -> Observation:
        return self._last_obs

    def evaluate_goal(self, trace: list[Observation]) -> GoalResult:
        if self.env_id == "MountainCarContinuous-v0":
            # Reach the mountain top flag (x >= 0.45)
            xs = [float(o.vec[0]) for o in trace]
            best_x = max(xs)
            ok = best_x >= 0.45
            loss = max(0.0, 0.45 - best_x)
            return GoalResult(ok=ok, loss=loss, details={"max_x": round(best_x, 4), "goal_x": 0.45})
        if self.env_id == "Pendulum-v1":
            # Swing up and hold upright (mean cos(theta) >= 0.85 over final 15 steps)
            tail = trace[-15:] if len(trace) >= 15 else trace
            mean_cos = float(np.mean([o.vec[0] for o in tail]))
            ok = mean_cos >= 0.85
            loss = max(0.0, 0.85 - mean_cos)
            return GoalResult(ok=ok, loss=loss, details={"tail_mean_cos": round(mean_cos, 4)})
        raise NotImplementedError(f"No default goal for {self.env_id}; pass goal_fn.")

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
