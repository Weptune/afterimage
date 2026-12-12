"""Appearance changes for the door task and a two-junction simulator readout."""

from functools import lru_cache
from itertools import combinations
import math

import numpy as np

from ._vendor import world_gen
from .door_identity import sign_mask


def glyph_sets():
    glyphs = np.zeros((126, 9), dtype=np.float32)
    for row, bars in enumerate(combinations(range(9), 4)):
        glyphs[row, list(bars)] = 1
    order = np.random.default_rng(814).permutation(len(glyphs))
    return glyphs[order[:84]], glyphs[order[84:]]


def paint(frame, bars, color, phase, cover):
    """Paint an episode-specific striped sign within the projected billboard."""
    result = frame.copy()
    ys, xs = np.where(sign_mask(frame))
    left, right = xs.min(), xs.max() + 1
    u = (xs - left + 0.5) / (right - left)
    ink = bars[np.clip(np.floor((u + phase) * len(bars)).astype(int), 0, len(bars) - 1)]
    colors = np.tile(color, (len(xs), 1))
    dim_channels = np.arange(3) != np.argmax(color)
    colors[:, dim_channels] = colors[:, dim_channels] * 0.28 + 139 * ink[:, None]
    if cover is not None:
        colors[(u >= cover) & (u < cover + 0.32)] = [224, 224, 224]
    result[ys, xs] = colors
    return result


def descriptor(frame):
    """RGB-sign segmentation, normalized stripe intensity and visible mask."""
    yy, xx = np.where(sign_mask(frame))
    row = frame[(yy.min() + yy.max()) // 2, xx.min():xx.max() + 1]
    visible = row.max(axis=-1).astype(float) - row.min(axis=-1) > 10
    tone = row.min(axis=-1).astype(float)
    tone = np.clip((tone - 12) / 166, 0, 1)
    idx = np.minimum(((np.arange(36) + 0.5) * len(row) / 36).astype(int), len(row)-1)
    return np.stack((tone[idx] * visible[idx], visible[idx])).astype(np.float32)


def template_scores(refs, query):
    """Compare visible stripes at seven lateral offsets without wrapping edges."""
    scores = []
    for ref in refs:
        errors = []
        for shift in range(-3, 4):
            start, end = max(0, -shift), min(36, 36 - shift)
            obs = query[:, start:end]
            old = ref[:, start + shift:end + shift]
            valid = (obs[1] * old[1]).astype(bool)
            errors.append(np.abs(obs[0, valid] - old[0, valid]).mean())
        scores.append(-min(errors))
    return np.array(scores)


@lru_cache(maxsize=128)
def drive(truth, answer, cue, blind=False):
    """Execute both junctions from one pose. The second turn reads the arrived-at view."""
    first, second = truth
    end_y = 8 if first else 2
    end_x = 8 if second ^ cue else 2
    grid = np.ones((12, 12), dtype=np.uint8)
    grid[min(5, end_y):max(5, end_y)+1, 5] = 0
    grid[end_y, min(5, end_x):max(5, end_x)+1] = 0
    pose = (5.5, 5.5, 0.0)
    path = [pose[:2]]

    def act(action, count):
        nonlocal pose
        for _ in range(count):
            old = pose
            pose = world_gen.apply_action(grid, *pose, action)
            path.append(pose[:2])
            if action == 0 and math.dist(old[:2], pose[:2]) < 0.01:
                return False
        return True

    act(3 if answer[0] else 2, 6)
    if not act(0, 20):
        return False, 1, path, None
    view = world_gen.render(grid, 3 if cue else 0, *pose)
    red, _, blue = view[24, 32]
    seen = 0 if blind else int(blue > red)
    east = bool(answer[1] ^ seen)
    act(2 if east == bool(answer[0]) else 3, 6)
    passed = act(0, 20)
    arrived = math.dist(pose[:2], (end_x + 0.5, end_y + 0.5)) < 0.05
    return passed and arrived, int(not passed), path, view
