"""Extend the event images to all observations and the two full outcome images."""
from functools import lru_cache
from multiprocessing import Pool
import numpy as np
from scripts.visual_scale_data import CACHE, ld, layout, poses


def pool(frame):
    return frame.reshape(12, 4, 16, 4, 3).sum((1, 3), dtype=np.uint16)


@lru_cache(None)
def neutral(palette, lamp):
    # No signs in these views. The same four camera angles recur across layouts.
    from dataclasses import replace
    base = replace(layout(49_200_000, "train"), palette=palette, pre_wait=0)
    ep = ld.build(base, ld.CASES[lamp], "send_left")
    return np.stack([pool(f) for f in ep.inputs[:4]])


def sample(pair):
    seed, mode = pair
    l = layout(seed, mode)
    turns = poses()[1]
    future = {}
    inputs, outcomes = [], []
    for c in ld.CASES:
        # Frame IDs 0..2 denote fault, panel and reveal. 3..6 are neutral views.
        # ID 7 denotes a black frame or padding after the final observation.
        t = np.arange(17)
        refs = np.clip(t-l.pre_wait, 0, 3)+3
        refs[l.event:l.event+2] = 0
        refs[l.dark_start:l.clue] = 7
        refs[l.clue:l.clue+2] = 1
        refs[l.reveal] = 2
        refs[l.reveal+1:] = 7
        inputs.append(refs)
        frames = []
        for j, q in enumerate(ld.QUERIES[:2]):
            key = j, c.occupant(0, True), c.safe_bay, c.lamp
            if key not in future:
                s = ld.scene_at(l, c, q, l.outcome)
                future[key] = pool(ld.render(l, c, s, turns[j]))
            frames.append(future[key])
        outcomes.append(frames)
    return np.array(inputs, np.uint8), np.stack(outcomes), l.palette, l.reveal


def run():
    neutrals = np.stack([[neutral(p, b) for b in range(2)] for p in range(5)])
    with Pool(4) as workers:
        for mode in ("train","dev","paint"):
            with np.load(CACHE/f"{mode}.npz") as data:
                seeds = data["seeds"]
                actual = data["y"]
            batch = workers.imap(sample, [(int(s),mode) for s in seeds], chunksize=8)
            refs, y, palette, length = map(np.stack, zip(*batch))
            assert np.array_equal(y[:,:,[0,1],7,[7,8],0].argmin(-1), actual[...,0].argmin(-1))
            np.savez(CACHE/f"movie-{mode}.npz", refs=refs, y=y, palette=palette,
                     length=length, neutrals=neutrals)
            print(mode, y.shape, flush=True)


if __name__ == "__main__":
    run()
