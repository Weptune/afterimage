"""Render the shared training stream and development set for the latch (which-door-jammed) task.

Training layouts start at 7,000,000 and use the 84 training stripe patterns. Development
layouts are 7,100,000 onward with the 42 held-out patterns. 7,200,000 onward is reserved for
tuning and 7,900,000 onward for a later confirmatory cohort; neither is touched here.
Each training update holds 4 episodes x 3 query forks (send left, send right, lamp query)
sharing one timing, so the sensor schedule is common to the batch.
"""

import argparse
from hashlib import sha256
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from afterimage.latch_doors import CASES, LENGTH, QUERIES, TIMINGS, Layout, build, libraries

TRAIN_START, DEV_START, SEED, EPISODES = 7_000_000, 7_100_000, 1729, 4


def train_batch(step):
    rng = np.random.default_rng([SEED, step, 77])
    library, _ = libraries()
    timing = TIMINGS[int(rng.integers(len(TIMINGS)))]
    frames, actions, ids, visible = [], [], [], None
    for i in range(EPISODES):
        layout = Layout.from_seed(TRAIN_START + step * EPISODES + i, library, timing=timing)
        case = CASES[int(rng.integers(len(CASES)))]
        for q in QUERIES:
            ep = build(layout, case, q)
            frames.append(ep.targets)
            actions.append(ep.actions)
            visible = ep.visible
            ids.append(f"{ep.id}-{q}")
    order = rng.permutation(len(frames))       # clip order carries no case information
    return step, np.stack(frames)[order], np.stack(actions)[order], visible, [ids[i] for i in order]


def digest(path):
    h = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=6000)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    train = args.out / "train"
    train.mkdir(parents=True, exist_ok=True)
    clips = EPISODES * len(QUERIES)
    fr = np.lib.format.open_memmap(train / "frames.npy", "w+", np.uint8, (args.updates, clips, LENGTH + 1, 48, 64, 3))
    ac = np.lib.format.open_memmap(train / "actions.npy", "w+", np.uint8, (args.updates, clips, LENGTH))
    vis = np.lib.format.open_memmap(train / "visible.npy", "w+", bool, (args.updates, LENGTH + 1))
    ids = [None] * args.updates
    with Pool(args.workers) as pool:
        for step, f, a, v, i in pool.imap_unordered(train_batch, range(args.updates), chunksize=16):
            fr[step], ac[step], vis[step], ids[step] = f, a, v, i
    fr.flush(); ac.flush(); vis.flush()
    (train / "ids.json").write_text(json.dumps(ids))
    (args.out / "data.json").write_text(json.dumps(dict(task="latch", updates=args.updates, clips_per_update=clips,
        train_start=TRAIN_START, dev_start=DEV_START, seed=SEED, length=LENGTH,
        digests={"train_actions": digest(train / "actions.npy"), "train_visible": digest(train / "visible.npy")}), indent=2))


if __name__ == "__main__":
    main()
