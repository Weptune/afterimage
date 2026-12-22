"""Sealed out-of-language physical effects (Task 1 — NEVER TRAIN ON THESE!).

These mechanisms intentionally cannot be expressed by the stateless `(where, when, what)` grammar:
  1. ContactMemoryLatch: stateful memory of past contact that permanently alters damping/stiffness.
  2. DelayedResponseEffect: stateful time-delayed force proportional to velocity `delay_steps` ago.
  3. GhostMovingObjectEffect: an unseen moving obstacle oscillating in workspace that repels bodies.

Training scripts MUST assert that this module is never imported during training data generation.
"""
from __future__ import annotations

from collections import deque
import math

import mujoco as mj
import numpy as np

SEALED_EVAL_ONLY = True


class ContactMemoryLatch:
    """Remembers whether a body has ever experienced contact; latches strong resistance permanently."""

    def __init__(self, body_idx: int, dof_addr: int, strength: float = 4.0):
        self.body_idx = int(body_idx)
        self.dof_addr = int(dof_addr)
        self.strength = float(strength)
        self.latched = False

    def reset(self) -> None:
        self.latched = False

    def __call__(self, m: mj.MjModel, d: mj.MjData) -> bool:
        if not self.latched:
            for ci in range(int(d.ncon)):
                c = d.contact[ci]
                if c.dist <= 0.0 and (
                    m.geom_bodyid[c.geom1] == self.body_idx or m.geom_bodyid[c.geom2] == self.body_idx
                ):
                    self.latched = True
                    break
        if self.latched:
            d.qfrc_passive[self.dof_addr] -= self.strength * float(d.qvel[self.dof_addr])
            return True
        return False


class DelayedResponseEffect:
    """Applies generalized force proportional to joint velocity `delay_steps` steps earlier."""

    def __init__(self, dof_addr: int, delay_steps: int = 12, strength: float = 3.5):
        self.dof_addr = int(dof_addr)
        self.delay_steps = max(1, int(delay_steps))
        self.strength = float(strength)
        self._buf: deque[float] = deque(maxlen=self.delay_steps + 1)

    def reset(self) -> None:
        self._buf.clear()

    def __call__(self, m: mj.MjModel, d: mj.MjData) -> bool:
        v_now = float(d.qvel[self.dof_addr])
        self._buf.append(v_now)
        if len(self._buf) <= self.delay_steps:
            return False
        v_old = self._buf[0]
        d.qfrc_passive[self.dof_addr] -= self.strength * v_old
        return abs(v_old) > 1e-6


class GhostMovingObjectEffect:
    """An unseen moving spherical obstacle orbiting/oscillating in workspace, repelling a target body."""

    def __init__(
        self,
        body_idx: int,
        center: tuple[float, float, float],
        amp: tuple[float, float, float] = (0.18, 0.0, 0.0),
        omega: float = 4.5,
        radius: float = 0.14,
        stiffness: float = 120.0,
    ):
        self.body_idx = int(body_idx)
        self.center = np.asarray(center, dtype=np.float64)
        self.amp = np.asarray(amp, dtype=np.float64)
        self.omega = float(omega)
        self.radius = float(radius)
        self.stiffness = float(stiffness)

    def reset(self) -> None:
        return None

    def ghost_pos(self, t: float) -> np.ndarray:
        return self.center + self.amp * math.sin(self.omega * t)

    def __call__(self, m: mj.MjModel, d: mj.MjData) -> bool:
        p_body = d.xipos[self.body_idx]
        p_ghost = self.ghost_pos(float(d.time))
        diff = p_body - p_ghost
        dist = float(np.linalg.norm(diff))
        if dist < self.radius and dist > 1e-9:
            pen = self.radius - dist
            f = (self.stiffness * pen) * (diff / dist)
            mj.mj_applyFT(m, d, f, np.zeros(3), p_body, self.body_idx, d.qfrc_passive)
            return True
        return False
