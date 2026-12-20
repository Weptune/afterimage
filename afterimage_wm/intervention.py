"""Timed intervention in the Cascade equal-mass air hockey environment.

The cue has an unobserved launch error. A scheduled lateral velocity impulse
is applied to disk 2 at a fixed clock time, whether or not it has been hit.
Positions use mm. Velocities in the public API are physical mm/s.
"""
import numpy as np

from .cascade import CUE_X, D, K, SPEED, GATE_DX

AIMS = np.array([-10., -3., 3., 10.])
CLOCK = np.array([.067, .083, .096, .116])
ERRORS = np.array([-.6, 0., .6])
PULSES = np.arange(-660., 661., 20.)
END = -np.log(.1)/K
SIGMA = 4.
# Both the familiar and held-out bipartite graphs are connected cycles.
COMBOS = np.array([(i, j) for i in range(4) for j in range(4)])
NOVEL = np.array([j in ((0, 2), (1, 3), (0, 3), (1, 2))[i] for i, j in COMBOS])
MAX = 8


def layout(rng):
    x = np.cumsum([rng.uniform(-145, -126), rng.uniform(84, 105), rng.uniform(115, 145)])
    y = rng.uniform(-7, 7, 3)
    goals = np.array([x[-1]+GATE_DX, 0.]) + np.column_stack(
        [np.zeros(2), rng.permutation([-1, 1])*rng.uniform(14, 23, 2)])
    return np.stack([x, y], -1), goals


def advance(p, v, duration, gate_x):
    """Batched continuous collisions over one interval, including its right endpoint."""
    p, v = p.copy(), v.copy()
    n = len(p)
    s = np.zeros(n)
    end = -np.expm1(-K*np.broadcast_to(duration, (n,)))/K
    a, b = np.triu_indices(4, 1)
    events = np.full((n, MAX), -1, np.int8)
    times = np.full((n, MAX), np.nan)
    cross = np.full(n, np.nan)

    def dot(x, y):
        return np.einsum("...i,...i->...", x, y)

    for step in range(MAX+1):
        r, w = p[:, b]-p[:, a], v[:, a]-v[:, b]
        gap, approach = dot(r, r)-D**2, dot(r, w)
        if gap.min() < -1e-5:
            raise ValueError("Disk penetration")
        disc = approach**2-dot(w, w)*gap
        dt = np.full_like(gap, np.inf)
        np.divide(gap.clip(min=0), approach+np.sqrt(disc.clip(min=0)),
                  out=dt, where=(approach > 1e-9) & (disc > 1e-9))
        pair = dt.argmin(1)
        collision = s+dt.min(1)
        stop = np.minimum(end, collision)
        q = p+(stop-s)[:, None, None]*v
        hit = np.isnan(cross) & (p[:, -1, 0] < gate_x) & (q[:, -1, 0] >= gate_x)
        u = v[hit, -1]
        cross[hit] = p[hit, -1, 1]+(gate_x-p[hit, -1, 0])*u[:, 1]/u[:, 0]
        rows = np.flatnonzero((s < end) & (collision <= end))
        p, s = q, stop
        if not len(rows):
            break
        if step == MAX:
            raise RuntimeError("Event budget exceeded")
        i, j = a[pair[rows]], b[pair[rows]]
        axis = (p[rows, j]-p[rows, i])/D
        impulse = dot(v[rows, i]-v[rows, j], axis)[:, None]*axis
        v[rows, i] -= impulse
        v[rows, j] += impulse
        events[rows, step] = pair[rows]
        times[rows, step] = -np.log1p(-K*s[rows])/K
    return p, v*(1-K*end)[:, None, None], events, times, cross


def prefix(xy, combos):
    n = len(combos)*len(ERRORS)
    p = np.empty((n, 4, 2))
    p[:, 1:] = xy
    p[:, 0, 0] = CUE_X
    p[:, 0, 1] = (AIMS[combos[:, 0], None]+ERRORS).ravel()
    v = np.zeros_like(p)
    v[:, 0, 0] = SPEED
    clock = np.repeat(CLOCK[combos[:, 1]], len(ERRORS))
    return advance(p, v, clock, xy[-1, 0]+GATE_DX)


def branch(p, v, clock, gate_x, pulses=PULSES):
    n = len(pulses)
    post = np.repeat(v, n, axis=0)
    post[:, 2, 1] += np.tile(pulses, len(v))
    return advance(np.repeat(p, n, axis=0), post, END-np.repeat(clock, n), gate_x)


def simulate(xy, combos=COMBOS):
    px, pv, before, t0, crossed = prefix(xy, combos)
    if np.isfinite(crossed).any():
        raise ValueError("Goal reached before the second action")
    clock = np.repeat(CLOCK[combos[:, 1]], len(ERRORS))
    end, _, after, t1, cross = branch(px, pv, clock, xy[-1, 0]+GATE_DX)
    head = (len(combos), len(ERRORS))
    fields = {k: arr.reshape(*head, *arr.shape[1:]) for k, arr in
              dict(position=px, velocity=pv, before=before, before_time=t0).items()}
    for k, arr in dict(final=end, after=after, after_time=t1, crossing=cross).items():
        fields[k] = arr.reshape(*head, len(PULSES), *arr.shape[1:])
    return fields


def scores(cross, goals):
    """Average over launch errors before choosing. Missing crossings get zero."""
    error = cross[..., None, :, :]-goals[..., None, :, 1, None, None]
    precision = np.nan_to_num(np.exp(-.5*(error/SIGMA)**2))
    return precision.mean(-2), (np.abs(error) <= SIGMA).mean(-2)
