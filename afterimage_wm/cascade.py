"""Continuous, equal-mass air hockey. Units are mm and seconds.

With dv/dt = -K v, s=(1-exp(-K*t))/K makes motion piecewise linear.
Elastic impacts commute with the common velocity scale ds/dt.
"""
from __future__ import annotations

import numpy as np

D = 52.
K = 2.
DELAY = .09
SPEED = 1000.
CUE_X = -220.
GATE_DX = 75.
HALF = 15.
AIMS = np.arange(-32, 33, 2)
OFFSETS = np.array([-1, 0, 1])
GRID = np.arange(-33, 34)
TRIPLES = AIMS[:, None] + OFFSETS - GRID[0]
# s after the launch, with near-uniform spatial rather than temporal resolution
SAMPLES = np.linspace(0, .45, 16)
TIMES = -np.log1p(-K*SAMPLES)/K
MAX_EVENTS = 16


def family(rng, depth):
    """Two initial configurations crossed with opposite setup kicks."""
    if depth not in range(1, 5):
        raise ValueError(depth)
    x = rng.uniform(-144, -124) + np.r_[0., np.cumsum(rng.uniform(84, 106, depth-1))]
    center = rng.uniform(-5, 5)
    y = center + rng.uniform(-9, 9, depth)
    y[0] = center + rng.uniform(-5, 5)
    variants = np.stack([np.column_stack([x, y])]*2)
    i = min(1, depth-1)
    shift = rng.uniform(5, 8) if depth == 1 else rng.uniform(7.5, 12)
    variants[:, i, 1] = center + rng.permutation([-1, 1])*shift
    kicks = rng.permutation([-1, 1])*rng.uniform(48, 80)
    goals = np.full((2, 2), x[-1]+GATE_DX)
    goals[:, 1] = center + rng.permutation([-1, 1])*rng.uniform(16, 19, 2)
    return variants, kicks, goals


def setup(xy, kick, delay=DELAY):
    p = np.array(xy, dtype=float)
    v = np.zeros_like(p)
    v[..., 0, 1] = kick
    decay = np.exp(-K*delay)
    return p + v*((1-decay)/K), v*decay


def simulate(xy, kick, gate_x, aims=GRID):
    """Independent worlds batched on axis zero. Body 0 is the cue, last is target.

    Save exact first forward crossing and event times separately from sampled
    trajectories. A missed gate never truncates an episode.
    """
    pos, vel = setup(xy, kick)
    n, b = len(aims), len(pos)+1
    p = np.empty((n, b, 2))
    p[:, 0, 0], p[:, 0, 1], p[:, 1:] = CUE_X, aims, pos
    v = np.zeros_like(p)
    v[:, 0, 0], v[:, 1:] = SPEED, vel
    a, c = np.triu_indices(b, 1)
    s = np.zeros(n)
    end = SAMPLES[-1]
    path = np.empty((n, len(SAMPLES), b, 2), dtype=np.float32)
    edges = np.full((n, MAX_EVENTS, 2), -1, dtype=np.int8)
    when = np.full((n, MAX_EVENTS), np.nan, dtype=np.float32)
    crossing = np.full(n, np.nan)
    dot = lambda x, y: np.einsum("...i,...i->...", x, y)
    for step in range(MAX_EVENTS+1):
        r, w = p[:, c]-p[:, a], v[:, c]-v[:, a]
        gap = dot(r, r)-D*D
        if gap.min() < -1e-5:
            raise ValueError("Overlapping disks or unresolved simultaneous collision")
        approach = -dot(r, w)
        disc = approach**2-dot(w, w)*gap
        dt = np.full_like(disc, np.inf)
        np.divide(np.maximum(gap, 0), approach+np.sqrt(disc.clip(min=0)),
                  out=dt, where=(approach > 1e-9) & (disc > 1e-9))
        pair = dt.argmin(1)
        stop = np.minimum(end, s+dt.min(1))
        rows, frames = np.nonzero((s[:, None] <= SAMPLES) & (SAMPLES <= stop[:, None]))
        path[rows, frames] = p[rows] + (SAMPLES[frames]-s[rows])[:, None, None]*v[rows]
        q = p + (stop-s)[:, None, None]*v
        hit = np.isnan(crossing) & (p[:, -1, 0] < gate_x) & (q[:, -1, 0] >= gate_x)
        u = v[hit, -1]
        crossing[hit] = p[hit, -1, 1]+(gate_x-p[hit, -1, 0])*u[:, 1]/u[:, 0]
        # Keep completed worlds inactive in subsequent passes.
        rows = np.flatnonzero(stop < end)
        if not len(rows):
            break
        if step == MAX_EVENTS:
            raise RuntimeError("Event budget exhausted")
        p, s = q, stop
        i, j = a[pair[rows]], c[pair[rows]]
        normal = (p[rows, j]-p[rows, i])/D
        impulse = dot(v[rows, i]-v[rows, j], normal)[:, None]*normal
        v[rows, i] -= impulse
        v[rows, j] += impulse
        edges[rows, step] = np.column_stack([i, j])
        when[rows, step] = -np.log1p(-K*s[rows])/K
    return dict(path=path, edges=edges, time=when, cross_y=crossing)


def outcomes(cross_y, goals):
    """All goal labels from one physical replay. Missing crossings are failures."""
    return np.abs(cross_y[..., None, :] - goals[..., :, 1, None]) <= HALF
