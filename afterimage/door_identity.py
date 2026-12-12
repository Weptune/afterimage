"""Development task for updating the right memory when door identities move."""

from dataclasses import dataclass
import math

import numpy as np

from ._vendor import world_gen


BAYS = (4.5, 7.5)
DOOR_X = 6
SIGN_X = 5.0
SIGN_LOW = 216


@dataclass(frozen=True)
class DoorScene:
    seed: int
    palette: int
    signs: tuple[tuple[int, int, int], tuple[int, int, int]]
    prior_x: float
    return_x: float

    @classmethod
    def from_seed(cls, seed):
        rng = np.random.default_rng(seed)
        # One bright channel separates signs from the stock maze palette.
        # The remaining values and channel assignment vary across scenes.
        signs = []
        for channel in rng.choice(3, 2, replace=False):
            rgb = rng.integers(55, 156, size=3)
            rgb[channel] = rng.integers(SIGN_LOW, 256)
            signs.append(tuple(int(value) for value in rgb))
        return cls(seed, int(rng.integers(len(world_gen.WALL_COLORS))), tuple(signs),
                   float(rng.uniform(3.32, 3.55)), float(rng.uniform(3.8, 4.0)))

    def view(self, bay, identity, wall, *, returning=False, covered_wall=0):
        """Render one centered bay with a world-space sign above its entrance."""
        grid = np.ones((world_gen.MAP_SIZE, world_gen.MAP_SIZE), dtype=np.uint8)
        grid[2:10, 1:5] = 0
        for lane in BAYS:
            grid[int(lane), 5:11] = 0
        grid[int(BAYS[1 - bay]), 5] = 1  # opaque screen over the neighboring entrance
        grid[int(BAYS[1 - bay]), DOOR_X] = covered_wall
        grid[int(BAYS[bay]), DOOR_X] = wall
        x = self.return_x if returning else self.prior_x
        y = BAYS[bay]
        frame = world_gen.render(grid, self.palette, x, y, 0.0)
        depth = SIGN_X - x
        half_h = world_gen.IMG_H // 2
        # The sign is a small billboard at x=5. Project its world-space bounds
        # into image columns and rows and draw only when no wall blocks the ray.
        low = math.ceil(half_h - world_gen.IMG_H * 0.45 / depth)
        high = math.ceil(half_h - world_gen.IMG_H * 0.30 / depth)
        for col in range(world_gen.IMG_W):
            angle = -world_gen.HALF_FOV + col * world_gen.FOV / world_gen.IMG_W
            if abs(depth * math.tan(angle)) <= 0.24:
                distance, _ = world_gen.cast_ray(grid, x, y, angle)
                if distance * math.cos(angle) >= depth:
                    frame[max(0, low):high, col] = self.signs[identity]
        return frame


def read_status(frame):
    """Read whether the centered entrance is blocked using the floor line."""
    return int(not np.array_equal(frame[29, world_gen.IMG_W // 2], world_gen.FLOOR_COLOR))


def sign_mask(frame):
    return frame.max(axis=-1) >= SIGN_LOW


def read_sign(frame):
    """Return the mean RGB of the bright painted sign."""
    pixels = frame[sign_mask(frame)]
    if not len(pixels):
        raise ValueError("Door sign is missing from the camera frame")
    return pixels.mean(axis=0)


def write_answer(history, slot, wall):
    answer = list(history)
    answer[slot] = wall
    return tuple(answer)


def match_sign(history_views, glimpse):
    target = read_sign(glimpse)
    return int(np.argmin([np.linalg.norm(read_sign(view) - target) for view in history_views]))
