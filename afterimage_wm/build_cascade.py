"""Build Cascade v1. Data generation and checks only, without torch."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .cascade import (AIMS, D, DELAY, GRID, OFFSETS, TIMES, family, outcomes,
                      setup, simulate)

ROOT = Path("runs/cascade-v1-locked")
# name, chain length, families. Depth three with BOTH long gaps is unseen.
PLAN = [("train1", 1, 64), ("train2", 2, 96), ("train3", 3, 192),
        ("dev1", 1, 64), ("dev2", 2, 64), ("dev3", 3, 128),
        ("transfer3", 3, 128), ("stress4", 4, 128)]
SEED = 18122632
SIZE, SCALE = 196, 3.  # mm per pixel
BG, COVER = (18, 38, 51), (66, 84, 102)
COLORS = [(55, 210, 176), (245, 202, 78), (155, 137, 248), (250, 108, 65)]
AXIS = (np.arange(SIZE)-(SIZE-1)/2)*SCALE


def render(xy, covered=False, omit_hidden=False):
    """Orthographic RGB. Composite the opaque shutter last, without shadows."""
    frame = np.empty((SIZE, SIZE, 3), np.uint8)
    frame[:] = BG
    for i, (x, y) in enumerate(xy):
        if i < 2 and omit_hidden:
            continue
        col = np.flatnonzero(abs(AXIS-x) < D/2+SCALE)
        row = np.flatnonzero(abs(-AXIS-y) < D/2+SCALE)
        distance = np.hypot(AXIS[col]-x, -AXIS[row, None]-y)
        a = np.clip(.5 + (D/2-distance)/SCALE, 0, 1)[..., None]
        color = COLORS[-1 if i == len(xy)-1 else i]
        frame[np.ix_(row, col)] = np.rint((1-a)*BG + a*color)
    if covered:
        right = xy[min(1, len(xy)-1), 0]+40
        frame[:, (AXIS >= -185) & (AXIS <= right)] = COVER
    return frame


def generate(rng, depth, transfer=False):
    while True:
        positions, kicks, goals = family(rng, depth)
        if depth != 3 or bool((np.diff(positions[0, :, 0]) >= 95).all()) == transfer:
            break
    before = np.stack([render(p) for p in positions])
    covered = render(positions[0], True, omit_hidden=True)
    if np.array_equal(*before):
        raise ValueError("Indistinguishable starts")
    replays, reveal = [], []
    for p in positions:
        for k in kicks:
            for t in (0., DELAY/2, DELAY):
                q, _ = setup(p, k, t)
                if not np.array_equal(render(q, True), covered):
                    raise ValueError("Pixel leakage under shutter")
            reveal.append(render(q))
            replays.append(simulate(p, k, goals[0, 0]))
    truth = {}
    for key in replays[0]:
        batch = np.stack([r[key] for r in replays])
        truth[key] = batch.reshape(2, 2, *batch.shape[1:])
    truth["success"] = outcomes(truth["cross_y"], goals)
    return dict(public=dict(rgb=before, covered=covered, kick=kicks, goal=goals),
                geometry=dict(xy=positions),
                uncovered=dict(rgb=np.stack(reveal).reshape(2, 2, SIZE, SIZE, 3)),
                truth=truth)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root, plan=PLAN, seed=SEED):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Use an empty output directory to avoid mixing builds: {root}")
    seen = set()
    manifest = dict(version=1, seed=seed, files={}, groups={},
                    source={name: digest(Path(__file__).with_name(name+".py"))
                            for name in ("cascade", "build_cascade")})
    for index, (name, depth, count) in enumerate(plan):
        rng = np.random.default_rng([seed, index])
        rows = []
        for _ in range(count):
            row = generate(rng, depth, name == "transfer3")
            for frame in row["public"]["rgb"]:
                fingerprint = hashlib.sha256(frame).digest()
                if fingerprint in seen:
                    raise ValueError("Repeated initial image")
                seen.add(fingerprint)
            rows.append(row)
        folder = root/name
        folder.mkdir()
        for group in rows[0]:
            data = {k: np.stack([r[group][k] for r in rows]) for k in rows[0][group]}
            if group == "public":
                data.update(aims=AIMS, offsets=OFFSETS, executions=GRID, seconds=TIMES)
            path = folder/(group+".npz")
            np.savez_compressed(path, **data)
            manifest["files"][path.relative_to(root).as_posix()] = digest(path)
        manifest["groups"][name] = dict(families=count, depth=depth, stream=index)
        print(name, count, "families", flush=True)
    (root/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    build(parser.parse_args().out)
