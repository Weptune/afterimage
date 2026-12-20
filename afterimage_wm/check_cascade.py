"""Independent scalar spot check in physical time, using ray projections."""
import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from .build_cascade import ROOT
from .cascade import CUE_X, D, DELAY, GRID, HALF, K, SPEED, TIMES


def replay(xy, kick, aim, gate_x):
    # Complex numbers for planar geometry. Evolve velocities in real seconds.
    p = [complex(CUE_X, aim)] + [complex(x, y) for x, y in xy]
    v = [complex(SPEED)] + [0j]*len(xy)
    p[1] += 1j*kick*(1-math.exp(-K*DELAY))/K
    v[1] = 1j*kick*math.exp(-K*DELAY)
    remaining = float(TIMES[-1])
    edges, cross = [], math.nan
    while remaining > 0:
        wait, pair = remaining, None
        for i, j in combinations(range(len(p)), 2):
            delta, speed = p[j]-p[i], v[i]-v[j]
            if abs(speed) < 1e-9:
                continue
            along = delta*(speed/abs(speed)).conjugate()
            if along.real <= 0 or abs(along.imag) >= D:
                continue
            travel = along.real-math.sqrt(D*D-along.imag**2)
            frac = K*max(0., travel)/abs(speed)
            if frac < 1:
                time = -math.log1p(-frac)/K
                if time < wait:
                    wait, pair = time, (i, j)
        decay = math.exp(-K*wait)
        q = [a+b*(1-decay)/K for a, b in zip(p, v)]
        if p[-1].real < gate_x <= q[-1].real and math.isnan(cross):
            cross = p[-1].imag + (gate_x-p[-1].real)*v[-1].imag/v[-1].real
        p, v = q, [z*decay for z in v]
        remaining -= wait
        if pair:
            edges.append(pair)
            if len(edges) > 50:
                raise ValueError("Unresolved impact")
            i, j = pair
            axis = (p[j]-p[i])/abs(p[j]-p[i])
            u, w = v[i]/axis, v[j]/axis
            v[i], v[j] = axis*complex(w.real, u.imag), axis*complex(u.real, w.imag)
    return edges, cross, [[z.real, z.imag] for z in p]


def check(root):
    summary = {}
    for name in json.loads((root/"manifest.json").read_text())["groups"]:
        folder = root/name
        with (np.load(folder/"geometry.npz") as g, np.load(folder/"public.npz") as m,
              np.load(folder/"truth.npz") as t):
            xy, kicks, targets = g["xy"], m["kick"], m["goal"]
            events, crossing, end, hits = t["edges"], t["cross_y"], t["path"][..., -1, :, :], t["success"]
        ids = np.linspace(0, len(xy)-1, 8, dtype=int)
        count = 0
        for f in ids:
            for i, j, a in np.ndindex(2, 2, len(GRID)):
                idx = (f, i, j, a)
                e, y, p = replay(xy[f, i], kicks[f, j], GRID[a], targets[f, 0, 0])
                if (e != [tuple(z) for z in events[idx] if z[0] >= 0]
                        or not np.isclose(y, crossing[idx], equal_nan=True, atol=1e-7, rtol=1e-9)
                        or not np.allclose(p, end[idx], atol=5e-5, rtol=0)
                        or not np.array_equal(abs(targets[f, :, 1]-y) <= HALF, hits[f, i, j, :, a])):
                    raise ValueError(f"Replay disagreement in {name} {idx}")
                count += 1
        summary[name] = count
    print("Verified", sum(summary.values()), "shots", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    check(parser.parse_args().root)
