"""Three event frames and the two actual cart outcomes from the latch simulator."""
from dataclasses import replace
from functools import lru_cache
from multiprocessing import Pool
import hashlib
from pathlib import Path
import numpy as np

from afterimage import latch_doors as ld
from afterimage.splits import allocate_range

CACHE = Path("runs/visual-scale")
OUT = Path("docs/evidence/visual-scale")


@lru_cache(None)
def poses():
    l = ld.Layout.from_seed(allocate_range("latch/train", 1, stream=9, offset=200000)[0], ld.libraries()[0])
    episodes = [ld.build(l, ld.CASES[0], q) for q in ld.QUERIES[:2]]
    return episodes[0].poses[l.event], [e.poses[l.outcome] for e in episodes]


def layout(seed, mode):
    l = ld.Layout.from_seed(seed, ld.libraries()[int(mode != "train")])
    if mode == "paint":
        l = replace(l, colors=tuple(tuple(np.roll(c, 1)) for c in l.colors))
    return l


def sample(pair):
    seed, mode = pair
    l = layout(seed, mode)
    front, turns = poses()
    rows, targets = [], []
    cache = {}
    for c in ld.CASES:
        frames = []
        for t, factor in zip((l.event, l.clue, l.reveal),
                             (c.fault_bay, c.left_at_fault, c.occupant(0, True))):
            key = (t, factor, c.lamp)
            if key not in cache:
                scene = ld.scene_at(l, c, "send_left", t)
                a = ld.render(l, c, scene, front)
                cache[key] = a.reshape(12, 4, 16, 4, 3).sum(axis=(1, 3), dtype=np.uint16)
            frames.append(cache[key])
        target = []
        for j, query in enumerate(ld.QUERIES[:2]):
            key = (l.outcome, j, c.occupant(0, True), c.safe_bay, c.lamp)
            if key not in cache:
                scene = ld.scene_at(l, c, query, l.outcome)
                cache[key] = ld.render(l, c, scene, turns[j])[30, 32]
            target.append(cache[key])
        assert np.array_equal(target[c.safe_bay], ld.LATCH_OFF)
        assert np.array_equal(target[1-c.safe_bay], ld.LATCH_RED)
        rows.append(frames)
        targets.append(target)
    return np.array(rows), np.array(targets)


def run():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    train = allocate_range("latch/train", 1600, 9, 200000)
    dev = allocate_range("latch/dev2", 128, offset=70000)
    with Pool(4) as pool:
        for mode, seeds in (("train", train), ("dev", dev), ("paint", dev)):
            x, y = map(np.stack, zip(*pool.imap(sample, [(s, mode) for s in seeds], chunksize=8)))
            print(mode, x.shape, hashlib.sha256(x.tobytes()).hexdigest(), flush=True)
            np.savez(CACHE/f"{mode}.npz", x=x, y=y, seeds=seeds)


if __name__ == "__main__":
    run()
