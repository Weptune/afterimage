"""Spot-check split rollouts with a scalar physical-time solver."""
import argparse
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from .build_intervention import ROOT, verify
from .intervention import CUE_X, D, END, ERRORS, K, PULSES, SPEED


def replay(xy, aim, clock, pulse, gate):
    # Use the perpendicular distance of the ray and integrate in physical seconds.
    p = [complex(CUE_X, aim)] + [complex(*q) for q in xy]
    v = [complex(SPEED), 0j, 0j, 0j]
    history = []
    crossing = math.nan
    for duration in (clock, END-clock):
        remaining, edges, times = duration, [], []
        while remaining > 0:
            wait, pair = remaining, None
            for edge, (i, j) in enumerate(combinations(range(4), 2)):
                speed = v[i]-v[j]
                if abs(speed) < 1e-8:
                    continue
                along = (p[j]-p[i])*(speed/abs(speed)).conjugate()
                if along.real <= 0 or abs(along.imag) >= D:
                    continue
                dist = along.real-math.sqrt(D**2-along.imag**2)
                frac = K*max(0, dist)/abs(speed)
                if frac < 1:
                    delta = -math.log1p(-frac)/K
                    if delta <= wait:
                        wait, pair = delta, (edge, i, j)
            decay = math.exp(-K*wait)
            q = [a+b*(1-decay)/K for a, b in zip(p, v)]
            if math.isnan(crossing) and p[-1].real < gate <= q[-1].real:
                crossing = p[-1].imag+(gate-p[-1].real)*v[-1].imag/v[-1].real
            p, v = q, [z*decay for z in v]
            remaining -= wait
            if pair is not None:
                edge, i, j = pair
                edges.append(edge)
                times.append(duration-remaining)
                if len(edges) > 20:
                    raise RuntimeError("Too many events")
                n = (p[j]-p[i])/abs(p[j]-p[i])
                a, b = v[i]/n, v[j]/n
                v[i], v[j] = n*complex(b.real, a.imag), n*complex(a.real, b.imag)
        history.append((np.array([[z.real, z.imag] for z in p]),
                        np.array([[z.real, z.imag] for z in v]), edges, times))
        if len(history) == 1:
            v[2] += pulse*1j
    return history, crossing


def check(folder):
    with np.load(verify(folder, "public")) as p, np.load(verify(folder, "truth")) as t:
        inputs, truth = dict(p), dict(t)
    checked = 0
    for f in np.linspace(0, len(inputs["xy"])-1, 8, dtype=int):
        for c, e in np.ndindex(len(inputs["launch"]), len(ERRORS)):
            # Include extremes, zero and the best pulses for both goals.
            ids = {0, len(PULSES)//2, len(PULSES)-1, *truth["utility"][f, c].argmax(-1)}
            for j in ids:
                a, b = (f, c, e), (f, c, e, j)
                (pre, post), cross = replay(inputs["xy"][f], inputs["launch"][c]+ERRORS[e],
                                            inputs["clock"][c], PULSES[j], inputs["goals"][f, 0, 0])
                for key, idx, state in (("before", a, pre), ("after", b, post)):
                    edges, times = truth[key][idx], truth[key+"_time"][idx]
                    np.testing.assert_array_equal(edges[edges >= 0], state[2])
                    np.testing.assert_allclose(times[edges >= 0], state[3], atol=1e-7)
                np.testing.assert_allclose(pre[0], truth["position"][a], atol=1e-7)
                np.testing.assert_allclose(pre[1], truth["velocity"][a], atol=1e-7)
                np.testing.assert_allclose(post[0], truth["final"][b], atol=1e-4)
                np.testing.assert_allclose(cross, truth["crossing"][b], atol=1e-7)
                checked += 1
    print(folder.name, checked, "verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    for split in ("train", "dev"):
        if (args.root/split).exists():
            check(args.root/split)
