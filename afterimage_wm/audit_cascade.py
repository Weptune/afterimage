"""No-fit controls, pair bounds and physical checks on Cascade v1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .build_cascade import ROOT, digest
from .cascade import (AIMS, CUE_X, D, GRID, SAMPLES, SPEED, TRIPLES,
                      outcomes, setup)
from .score_cascade import FACTORS, choose, disjoint, take


def inverse_aim(p, v, to):
    # Solve for the required collision normal. If the outgoing first disk
    # velocity is h*m, then (h*m - v) is parallel to the normal. At impact
    # the normal component of h*m equals the incoming cue's component.
    m = to-p
    m = m/np.linalg.norm(m, axis=-1, keepdims=True)
    cue = np.array([SPEED, 0])
    a = np.sum((v+cue)*m, axis=-1, keepdims=True)
    h = .5*(a+np.sqrt(np.maximum(0., a*a-4*(v*cue).sum(-1, keepdims=True))))
    n = h*m-v
    return (p-D*n/np.linalg.norm(n, axis=-1, keepdims=True))[..., 1]


def shortcuts(xy, kick, goal):
    """Privileged initial XY. No simulator queries or data-dependent fitting."""
    # Approximate first disk location at the earliest possible contact.
    p, v = setup(np.broadcast_to(xy[:, :, None], (*xy.shape[:2], 2, *xy.shape[2:])),
                 kick[:, None])
    p[..., 0, :] += v[..., 0, :]*((p[..., 0, :1]-CUE_X-D)/SPEED)
    gates = goal[:, None, None, :, :]

    def behind(center, to):
        delta = to-center
        return center-D*delta/np.linalg.norm(delta, axis=-1, keepdims=True)

    first = p[..., None, 0, :]
    aim = gates
    for i in reversed(range(xy.shape[-2])):
        rest = aim
        aim = behind(p[..., None, i, :], aim)
    destinations = dict(center=np.array(0.), first_center=first[..., 1],
                        ignore_relays=behind(first, gates)[..., 1],
                        inverse=inverse_aim(first, v[..., None, 0, :], rest),
                        reverse_normals=aim[..., 1])
    if xy.shape[-2] > 1:
        destinations["toward_second"] = behind(first, p[..., None, 1, :])[..., 1]
    return {name: choose(-abs(y[..., None]-AIMS)) for name, y in destinations.items()}


def check_paths(xy, kick, path, time, edges):
    depth = xy.shape[-2]
    if not np.all(np.isfinite(path)):
        raise ValueError("Missing path samples")
    np.testing.assert_allclose(path[..., 0, 0, 1], np.broadcast_to(GRID, path.shape[:4]))
    np.testing.assert_allclose(path[..., 0, 0, 0], CUE_X)
    start, vel = setup(np.broadcast_to(xy[:, :, None], (*xy.shape[:2], 2, depth, 2)),
                       kick[:, None])
    np.testing.assert_allclose(path[..., 0, 1:, :],
                               np.broadcast_to(start[..., None, :, :], path[..., 0, 1:, :].shape),
                               atol=1e-5)
    # Under equal drag, summed displacement must equal the free path from
    # total initial momentum, through every collision and at every sample.
    total_v = vel.sum(-2) + [SPEED, 0.]
    actual = path.sum(-2, dtype=float)
    expected = actual[..., :1, :] + total_v[..., None, None, :]*SAMPLES[:, None]
    np.testing.assert_allclose(actual, expected, atol=1e-4)
    for i in range(depth):
        for j in range(i+1, depth+1):
            if np.min(np.linalg.norm(path[..., i, :]-path[..., j, :], axis=-1)) < D-.001:
                raise ValueError("Disk penetration")
    if (np.any(np.diff(np.nan_to_num(time, nan=2.), axis=-1) < 0)
            or not np.array_equal(np.isfinite(time), (edges >= 0).all(-1))):
        raise ValueError("Invalid event history")
    chain = np.column_stack([np.arange(depth), np.arange(1, depth+1)])
    return (edges[..., :depth, :] == chain).all((-2, -1))


def audit(folder):
    with (np.load(folder/"public.npz") as menu, np.load(folder/"geometry.npz") as geo,
          np.load(folder/"truth.npz") as truth):
        xy, kick, goals = geo["xy"], menu["kick"], menu["goal"]
        success = truth["success"]
        np.testing.assert_array_equal(success, outcomes(truth["cross_y"], goals[:, None, None]))
        chain = check_paths(xy, kick, truth["path"], truth["time"], truth["edges"])
    u = success[..., TRIPLES].mean(-1)
    best = u.max(-1)
    controls = {k: float(take(u, np.broadcast_to(idx, best.shape)).mean())
                for k, idx in shortcuts(xy, kick, goals).items()}
    pairs = {}
    for axis, factor in enumerate(FACTORS, 1):
        # A policy blind to the factor must commit to one aim for both siblings.
        common = u.mean(axis).max(-1)
        pairs[factor] = dict(total=common.size,
                             both_solvable=int((best > 0).all(axis).sum()),
                             disjoint_optimum=int(disjoint(u, axis).sum()),
                             disjoint_any=int((disjoint(u, axis) &
                                               ~(u > 0).all(axis).any(-1)).sum()),
                             blind_ceiling=float(common.mean()))
    via_chain = success & chain[..., None, :]
    return dict(families=len(xy), decisions=best.size, shots=chain.size,
                unsolvable=int((best == 0).sum()), perfect=int((best == 1).sum()),
                oracle=float(best.mean()), random=float(u.mean()), shortcuts=controls,
                hits=int(success.sum()), ordered_hits=int(via_chain.sum()),
                chain_only_oracle=float(via_chain[..., TRIPLES].mean(-1).max(-1).mean()),
                pairs=pairs)


def run(root):
    manifest = json.loads((root/"manifest.json").read_text())
    for file, expected in manifest["files"].items():
        if digest(root/file) != expected:
            raise ValueError(f"Checksum failure in {file}")
    for name, sha in manifest["source"].items():
        if digest(Path(__file__).with_name(name+".py")) != sha:
            raise ValueError(f"Generator source changed: {name}")
    summary = {}
    for group in manifest["groups"]:
        s = summary[group] = audit(root/group)
        print(group, s["unsolvable"], "impossible", s["hits"]-s["ordered_hits"],
              "bypasses", *[round(x, 3) for x in (s["random"], s["shortcuts"]["reverse_normals"],
                                                  s["oracle"], *(p["blind_ceiling"] for p in s["pairs"].values()))])
    (root/"audit.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
