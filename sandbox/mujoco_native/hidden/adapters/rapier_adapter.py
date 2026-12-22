"""Rapier editor scene adapter implementing the engine-agnostic World contract (Task 0)."""
from __future__ import annotations

import json
from pathlib import Path
from subprocess import PIPE, Popen
from typing import Any

import numpy as np

from ..contract import Capabilities, GoalResult, Observation, World

WORKER_JS = Path(__file__).with_name("rapier_worker.mjs")


class RapierAdapter(World):
    """Wraps a real sandbox .afterimage scene simulated by @dimforge/rapier3d-compat in Node."""

    def __init__(
        self,
        scene_path: str | Path,
        *,
        name: str | None = None,
        action_low: tuple[float, float, float] = (-10.0, 0.0, -10.0),
        action_high: tuple[float, float, float] = (10.0, 4.0, 10.0),
        must_hit: list[str] | None = None,
        avoid: list[str] | None = None,
        ordered: bool = False,
    ):
        self.scene_path = Path(scene_path).resolve()
        self.name = name or f"rapier:{self.scene_path.stem}"
        self._low = np.asarray(action_low, dtype=np.float64)
        self._high = np.asarray(action_high, dtype=np.float64)
        self.must_hit = list(must_hit or [])
        self.avoid = list(avoid or [])
        self.ordered = bool(ordered)
        self.capabilities = Capabilities(
            save_restore=True,
            public_geometry=True,
            editable_model=False,
            native_rollout=False,
        )
        self._proc = Popen(
            ["node", str(WORKER_JS)],
            stdin=PIPE,
            stdout=PIPE,
            stderr=PIPE,
            text=True,
            encoding="utf-8",
        )
        rep = self._rpc({"op": "load", "path": str(self.scene_path)})
        self.launch_idx = int(rep["launch_idx"])
        self.names: list[str] = list(rep["obs"]["names"])
        self._last_obs = self._to_obs(rep["obs"])

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Rapier worker exited unexpectedly: {err}")
        rep = json.loads(line)
        if "error" in rep:
            raise RuntimeError(f"Rapier worker error: {rep['error']}")
        return rep

    def _to_obs(self, raw: dict[str, Any]) -> Observation:
        pos = np.asarray(raw["positions"], dtype=np.float64)
        vel = np.asarray(raw["velocities"], dtype=np.float64)
        contacts = tuple((int(a), int(b)) for a, b in raw.get("contacts", []))
        vec = np.concatenate([pos.ravel(), vel.ravel()])
        return Observation(
            step=int(raw["step"]),
            t=float(raw["t"]),
            vec=vec,
            positions=pos,
            contacts=contacts,
            info={"names": raw["names"], "launch_idx": self.launch_idx},
        )

    def action_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self._low.copy(), self._high.copy()

    def reset(self, seed: int | None = None) -> Observation:
        rep = self._rpc({"op": "reset"})
        self._last_obs = self._to_obs(rep["obs"])
        return self._last_obs

    def act(self, action: np.ndarray, steps: int = 1) -> Observation:
        u = np.clip(np.asarray(action, dtype=np.float64).reshape(3), self._low, self._high)
        rep = self._rpc({"op": "act", "action": u.tolist(), "steps": int(steps)})
        self._last_obs = self._to_obs(rep["obs"])
        return self._last_obs

    def observe(self) -> Observation:
        return self._last_obs

    def save(self) -> dict[str, Any]:
        rep = self._rpc({"op": "save"})
        return {"snap": rep["snap"], "step": rep["step"]}

    def restore(self, snapshot: dict[str, Any]) -> Observation:
        rep = self._rpc({"op": "restore", "snap": snapshot["snap"], "step": snapshot["step"]})
        self._last_obs = self._to_obs(rep["obs"])
        return self._last_obs

    def evaluate_goal(self, trace: list[Observation]) -> GoalResult:
        """Check hit/avoid/ordered contact predicates + smooth closest-approach shaping loss."""
        name_to_idx = {nm: i for i, nm in enumerate(self.names)}
        first_hit_step: dict[int, int] = {}
        for obs in trace:
            for a, b in obs.contacts:
                if a == self.launch_idx and b not in first_hit_step:
                    first_hit_step[b] = obs.step
                elif b == self.launch_idx and a not in first_hit_step:
                    first_hit_step[a] = obs.step

        ok = True
        loss = 0.0
        # Avoid penalties
        for av_name in self.avoid:
            av_i = name_to_idx[av_name]
            if av_i in first_hit_step:
                ok = False
                loss += 5.0

        # Must-hit checks (with optional strict ordering)
        prev_step = -1
        for tgt_name in self.must_hit:
            ti = name_to_idx[tgt_name]
            hit_s = first_hit_step.get(ti, None)
            if hit_s is None:
                ok = False
                # Smooth closest approach distance from launch body to target body
                dists = [float(np.linalg.norm(o.positions[self.launch_idx] - o.positions[ti])) for o in trace]
                loss += 1.0 + min(dists)
            elif self.ordered and hit_s < prev_step:
                ok = False
                loss += 2.0 + 0.01 * (prev_step - hit_s)
            if hit_s is not None:
                prev_step = hit_s

        return GoalResult(
            ok=ok,
            loss=0.0 if ok else float(loss),
            details={"first_hit_step": {self.names[k]: v for k, v in first_hit_step.items()}},
        )

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
