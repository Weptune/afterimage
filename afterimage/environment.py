"""Deterministic simulator state and low-resolution RGB rendering."""

from enum import IntEnum
from hashlib import sha256
import math

import numpy as np
from PIL import Image

from ._vendor import world_gen


class Action(IntEnum):
    FORWARD = 0
    BACKWARD = 1
    LEFT = 2
    RIGHT = 3
    WAIT = 4


DEFAULT_SHAPE = (48, 64)
REVEAL = (Action.RIGHT,) * 6
RETURN = (Action.LEFT,) * 6
LOOK_RETURN_ACTIONS = (Action.WAIT,) * 2 + REVEAL + RETURN + REVEAL
VARIANTS = ("standard", "layout", "palette")


def build_map(seed, variant="standard"):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown world variant {variant!r}")
    rng = np.random.default_rng(seed)
    size = world_gen.MAP_SIZE
    center = size // 2
    for _ in range(1_000):
        grid = (rng.random((size, size)) < world_gen.WALL_DENSITY).astype(np.uint8)
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
        grid[center - 1:center + 2, center - 1:center + 2] = 0
        if world_gen._is_connected(grid):
            break
    else:
        raise RuntimeError(f"Cannot generate connected map {seed}")
    color = int(rng.integers(len(world_gen.WALL_COLORS)))
    if variant == "layout":
        cells = [(y, x) for y, x in zip(*np.where(grid == 0))
                 if max(abs(x - center), abs(y - center)) > 1]
        for index in rng.permutation(len(cells)):
            cell = cells[index]
            grid[cell] = 1
            if world_gen._is_connected(grid):
                break
            grid[cell] = 0
        else:
            raise RuntimeError(f"Cannot modify map {seed} while preserving connectivity")
    grid.flags.writeable = False
    return grid, color


def fingerprint(grid):
    return sha256(grid.tobytes()).hexdigest()


class World:
    def __init__(self, seed, *, shape=DEFAULT_SHAPE, angle=0.0, variant="standard"):
        self.seed = seed
        self.shape = tuple(shape)
        self.variant = variant
        self.grid, self.color = build_map(seed, variant)
        self.pose = (world_gen.MAP_SIZE / 2 + 0.5, world_gen.MAP_SIZE / 2 + 0.5, angle % math.tau)

    def native_observation(self):
        frame = world_gen.render(self.grid, self.color, *self.pose)
        if self.variant == "palette":
            # The channel transform also changes the ceiling and floor colors.
            frame = (frame[:, :, [2, 0, 1]].astype(np.uint16) * 3 // 4 + 30).astype(np.uint8)
        return frame

    def observe(self):
        return resize(self.native_observation(), self.shape)

    def advance(self, action):
        action = Action(action)
        if action != Action.WAIT:
            self.pose = world_gen.apply_action(self.grid, *self.pose, action)

    def step(self, action):
        self.advance(action)
        return self.observe()


def resize(frame, shape):
    if frame.shape[:2] == tuple(shape):
        return frame
    height, width = shape
    return np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.BOX))


def action_script(rng, length, *, allow_wait=True):
    """Draw short bursts to include continuous turns and forward motion."""
    actions = []
    choices = len(Action) if allow_wait else len(Action) - 1
    while len(actions) < length:
        action = int(rng.integers(choices))
        actions.extend([action] * int(rng.integers(1, 6)))
    return np.asarray(actions[:length], dtype=np.uint8)
