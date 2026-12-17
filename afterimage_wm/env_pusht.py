"""Standard PushT rigid-body environment (pymunk + headless pygame) with exact deterministic state cloning.

Matches the canonical PushT physics (512x512 arena, T-shaped rigid block mass=1.0, circular pusher r=15,
PD controller kp=100 kv=20, 10 substeps of dt=0.01 per control step, green target T-pose overlay),
rendering crisp RGB frames at configurable resolution (default 196x196 -> exact 14x14 = 196 DINOv2-Small patches!).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pymunk
from PIL import Image


@dataclass(frozen=True)
class PushTState:
    agent_pos: tuple[float, float]
    agent_vel: tuple[float, float]
    block_pos: tuple[float, float]
    block_vel: tuple[float, float]
    block_angle: float
    block_angvel: float
    goal_pos: tuple[float, float]
    goal_angle: float


class CloneablePushT:
    """Deterministic PushT environment with bit-exact state save/restore for counterfactual sibling rollouts."""

    ARENA = 512.0
    CONTROL_DT = 0.1
    SUBSTEPS = 10
    KP = 100.0
    KV = 20.0
    SCALE = 30.0
    AGENT_R = 15.0

    def __init__(self, render_size: int = 196, draw_goal: bool = True):
        self.render_size = int(render_size)
        self.draw_goal = bool(draw_goal)
        pygame.init()
        self._surface = pygame.Surface((512, 512))
        self.goal_pos = (256.0, 256.0)
        self.goal_angle = 0.0
        self._build_space()

    def _build_space(self) -> None:
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = 0.0

        # Four arena boundary walls (inset 5px)
        b = self.space.static_body
        pts = [(5, 5), (507, 5), (507, 507), (5, 507)]
        for i in range(4):
            seg = pymunk.Segment(b, pts[i], pts[(i + 1) % 4], 2.0)
            seg.elasticity = 0.0
            seg.friction = 0.5
            self.space.add(seg)

        # Agent (circular pusher)
        self.agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.agent.position = (128.0, 256.0)
        c = pymunk.Circle(self.agent, self.AGENT_R)
        c.friction = 1.0
        c.elasticity = 0.0
        self.space.add(self.agent, c)

        # T-shaped rigid block (two welded rectangular boxes, canonical PushT proportions)
        s = self.SCALE
        length = 4.0 * s  # 120 px crossbar & stem
        v1 = [(-length / 2, s), (length / 2, s), (length / 2, 0.0), (-length / 2, 0.0)]
        v2 = [(-s / 2, 0.0), (s / 2, 0.0), (s / 2, -length + s), (-s / 2, -length + s)]
        mass = 1.0
        moment = pymunk.moment_for_poly(mass * 0.5, v1) + pymunk.moment_for_poly(mass * 0.5, v2)
        self.block = pymunk.Body(mass, moment)
        self.block.position = (256.0, 256.0)
        self.block.angle = 0.0
        sh1 = pymunk.Poly(self.block, v1)
        sh2 = pymunk.Poly(self.block, v2)
        for sh in (sh1, sh2):
            sh.friction = 1.0
            sh.elasticity = 0.0
        self.space.add(self.block, sh1, sh2)
        self._v1_local = np.array(v1, dtype=np.float64)
        self._v2_local = np.array(v2, dtype=np.float64)

    def get_state(self) -> PushTState:
        return PushTState(
            agent_pos=(float(self.agent.position.x), float(self.agent.position.y)),
            agent_vel=(float(self.agent.velocity.x), float(self.agent.velocity.y)),
            block_pos=(float(self.block.position.x), float(self.block.position.y)),
            block_vel=(float(self.block.velocity.x), float(self.block.velocity.y)),
            block_angle=float(self.block.angle),
            block_angvel=float(self.block.angular_velocity),
            goal_pos=(float(self.goal_pos[0]), float(self.goal_pos[1])),
            goal_angle=float(self.goal_angle),
        )

    def set_state(self, st: PushTState) -> None:
        # Rebuild clean pymunk space to guarantee zero residual solver/arbiter history across clones!
        self._build_space()
        self.agent.position = st.agent_pos
        self.agent.velocity = st.agent_vel
        self.block.position = st.block_pos
        self.block.velocity = st.block_vel
        self.block.angle = st.block_angle
        self.block.angular_velocity = st.block_angvel
        self.goal_pos = st.goal_pos
        self.goal_angle = st.goal_angle

    def step(self, action_delta_xy: np.ndarray | tuple[float, float]) -> None:
        """Apply relative target displacement `(dx, dy)` in pixels (clamped inside arena) with PushT PD control."""
        dx, dy = float(action_delta_xy[0]), float(action_delta_xy[1])
        tx = float(np.clip(self.agent.position.x + dx, 25.0, 487.0))
        ty = float(np.clip(self.agent.position.y + dy, 25.0, 487.0))
        target = pymunk.Vec2d(tx, ty)
        dt = self.CONTROL_DT / self.SUBSTEPS
        for _ in range(self.SUBSTEPS):
            # PD velocity command for kinematic pusher + mild tabletop friction on T-block
            acc = self.KP * (target - self.agent.position) - self.KV * self.agent.velocity
            self.agent.velocity = self.agent.velocity + acc * dt
            # Tabletop Coulomb/viscous damping on block so pushed blocks come cleanly to rest!
            self.block.velocity = self.block.velocity * 0.90
            self.block.angular_velocity = self.block.angular_velocity * 0.88
            self.space.step(dt)
            # Clamp pusher strictly inside arena
            ax = float(np.clip(self.agent.position.x, 20.0, 492.0))
            ay = float(np.clip(self.agent.position.y, 20.0, 492.0))
            self.agent.position = (ax, ay)

    def _transform_poly(self, verts: np.ndarray, pos: tuple[float, float], angle: float) -> list[tuple[int, int]]:
        c, s = math.cos(angle), math.sin(angle)
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        pts = verts @ R.T + np.array(pos, dtype=np.float64)
        return [(int(round(p[0])), int(round(p[1]))) for p in pts]

    def render(self) -> np.ndarray:
        """Render clean RGB uint8 frame of shape `(render_size, render_size, 3)`."""
        surf = self._surface
        surf.fill((250, 250, 250))
        # Subtle arena border
        pygame.draw.rect(surf, (215, 220, 226), pygame.Rect(4, 4, 504, 504), width=3)

        # Target green T-zone
        if self.draw_goal:
            g1 = self._transform_poly(self._v1_local, self.goal_pos, self.goal_angle)
            g2 = self._transform_poly(self._v2_local, self.goal_pos, self.goal_angle)
            pygame.draw.polygon(surf, (195, 238, 198), g1)
            pygame.draw.polygon(surf, (195, 238, 198), g2)
            pygame.draw.polygon(surf, (130, 195, 138), g1, width=2)
            pygame.draw.polygon(surf, (130, 195, 138), g2, width=2)

        # Rigid T-block (distinctive slate-blue fill + crisp border, canonical PushT palette)
        b1 = self._transform_poly(self._v1_local, (self.block.position.x, self.block.position.y), self.block.angle)
        b2 = self._transform_poly(self._v2_local, (self.block.position.x, self.block.position.y), self.block.angle)
        pygame.draw.polygon(surf, (118, 134, 154), b1)
        pygame.draw.polygon(surf, (118, 134, 154), b2)
        pygame.draw.polygon(surf, (70, 82, 98), b1, width=2)
        pygame.draw.polygon(surf, (70, 82, 98), b2, width=2)

        # Circular royal-blue pusher
        ax, ay = int(round(self.agent.position.x)), int(round(self.agent.position.y))
        pygame.draw.circle(surf, (66, 133, 244), (ax, ay), int(self.AGENT_R))
        pygame.draw.circle(surf, (30, 78, 175), (ax, ay), int(self.AGENT_R), width=2)

        raw = np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2))  # (512, 512, 3) RGB
        if self.render_size != 512:
            raw = np.asarray(Image.fromarray(raw).resize((self.render_size, self.render_size), Image.BILINEAR), dtype=np.uint8)
        return raw

    def block_patch_mask(self, grid: int = 14) -> np.ndarray:
        """Return boolean `(grid*grid,)` mask of patches overlapping the T-block (for compact-cue diagnostics)."""
        s_tmp = pygame.Surface((512, 512))
        s_tmp.fill((0, 0, 0))
        b1 = self._transform_poly(self._v1_local, (self.block.position.x, self.block.position.y), self.block.angle)
        b2 = self._transform_poly(self._v2_local, (self.block.position.x, self.block.position.y), self.block.angle)
        pygame.draw.polygon(s_tmp, (255, 255, 255), b1)
        pygame.draw.polygon(s_tmp, (255, 255, 255), b2)
        m = np.transpose(pygame.surfarray.array3d(s_tmp), (1, 0, 2))[:, :, 0]
        m_small = np.asarray(Image.fromarray(m).resize((self.render_size, self.render_size), Image.NEAREST))
        ps = self.render_size // grid
        patches = m_small.reshape(grid, ps, grid, ps).max(axis=(1, 3))
        return (patches.reshape(-1) > 0)
