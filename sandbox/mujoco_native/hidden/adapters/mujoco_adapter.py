"""MuJoCo adapter implementing the engine-agnostic World contract (Task 0)."""
from __future__ import annotations

from copy import copy
from typing import Any, Callable

import mujoco as mj
import numpy as np

from ..contract import Capabilities, GoalResult, Observation, World

STATE_SPEC = mj.mjtState.mjSTATE_INTEGRATION


class MuJoCoAdapter(World):
    """Wraps a MuJoCo MjModel (+ optional hidden passive-force callback & scenario rules) behind World."""

    def __init__(
        self,
        model: mj.MjModel,
        *,
        name: str = "mujoco",
        body_ids: np.ndarray | list[int] | None = None,
        rules: list[dict[str, Any]] | None = None,
        passive_cb: Callable[[mj.MjModel, mj.MjData], None] | None = None,
        keyframe: int = -1,
    ):
        self.name = name
        self.model = copy(model)
        self.data = mj.MjData(self.model)
        self.keyframe = int(keyframe)
        self.passive_cb = passive_cb
        self.rules = rules
        if body_ids is None:
            # Default: all non-world bodies with nonzero mass or moving joints
            self.body_ids = np.array([b for b in range(1, self.model.nbody)], dtype=np.int32)
        else:
            self.body_ids = np.asarray(body_ids, dtype=np.int32)

        self.capabilities = Capabilities(
            save_restore=True,
            public_geometry=True,
            editable_model=True,
            native_rollout=True,
        )
        self._step = 0
        self._monitor = None
        if self.rules is not None:
            from scenario import Monitor
            self._monitor = Monitor(self.model, self.rules)

        self._low, self._high = self._compute_limits()
        self.reset()

    def _compute_limits(self) -> tuple[np.ndarray, np.ndarray]:
        m = self.model
        low = np.full(m.nu, -1.0, dtype=np.float64)
        high = np.ones(m.nu, dtype=np.float64)
        for i in range(m.nu):
            if m.actuator_ctrllimited[i]:
                low[i], high[i] = float(m.actuator_ctrlrange[i, 0]), float(m.actuator_ctrlrange[i, 1])
        return low, high

    def action_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self._low.copy(), self._high.copy()

    def _make_obs(self) -> Observation:
        m, d = self.model, self.data
        pos = d.xipos[self.body_ids].copy() if len(self.body_ids) else np.zeros((0, 3), dtype=np.float64)
        contacts = tuple((int(c.geom1), int(c.geom2)) for c in d.contact[: d.ncon] if c.dist <= 0.0)
        vec = np.concatenate([d.qpos.copy(), d.qvel.copy()])
        return Observation(
            step=self._step,
            t=float(d.time),
            vec=vec,
            positions=pos,
            qpos=d.qpos.copy(),
            qvel=d.qvel.copy(),
            contacts=contacts,
            info={"unstable": bool(np.any(d.warning.number) or not np.isfinite(d.qpos).all())},
        )

    def reset(self, seed: int | None = None) -> Observation:
        if self.keyframe >= 0 and self.keyframe < self.model.nkey:
            mj.mj_resetDataKeyframe(self.model, self.data, self.keyframe)
        else:
            mj.mj_resetData(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        self._step = 0
        if self._monitor is not None:
            self._monitor.begin(self.data)
        return self._make_obs()

    def act(self, action: np.ndarray, steps: int = 1) -> Observation:
        u = np.clip(np.asarray(action, dtype=np.float64).reshape(self.model.nu), self._low, self._high)
        self.data.ctrl[:] = u
        if self.passive_cb is not None:
            mj.set_mjcb_passive(self.passive_cb)
        try:
            for k in range(int(steps)):
                mj.mj_step(self.model, self.data)
                self._step += 1
                if self._monitor is not None:
                    self._monitor.observe(self.data, self._step, False)
                if np.any(self.data.warning.number):
                    break
            mj.mj_fwdPosition(self.model, self.data)
        finally:
            if self.passive_cb is not None:
                mj.set_mjcb_passive(None)
        return self._make_obs()

    def observe(self) -> Observation:
        return self._make_obs()

    def save(self) -> dict[str, Any]:
        buf = np.empty(mj.mj_stateSize(self.model, STATE_SPEC), dtype=np.float64)
        mj.mj_getState(self.model, self.data, buf, STATE_SPEC)
        return {"state": buf, "step": self._step}

    def restore(self, snapshot: dict[str, Any]) -> Observation:
        mj.mj_setState(self.model, self.data, snapshot["state"], STATE_SPEC)
        mj.mj_forward(self.model, self.data)
        self._step = int(snapshot["step"])
        return self._make_obs()

    def evaluate_goal(self, trace: list[Observation]) -> GoalResult:
        if self._monitor is None:
            raise NotImplementedError("MuJoCoAdapter has no scenario rules attached; supply rules or goal_fn.")
        if any(obs.info.get("unstable", False) for obs in trace):
            return GoalResult(ok=False, loss=1e6, details={"unstable": True})
        # Final observation check on Monitor
        self._monitor.observe(self.data, self._step, True)
        res = self._monitor.result(margins=True)
        return GoalResult(ok=bool(res["ok"]), loss=float(res["loss"]), details=res)
