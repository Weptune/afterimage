"""Render a fixed pool of carousel training episodes once, for every learner to share.

Rendering dominated training time (0.29 s of 0.47 s per update of 16 episodes), so each
learner previously drew a different on-the-fly stream. A pool fixes the training data across
methods, folds and seeds (the principal comparison), while separate pools from other data
streams serve the robustness check.

Each episode has its own layout seed, allocated from `carousel/train` stream S (never the
development, tuning or reserved ranges). Cases cycle through all 54 elementary (s, f, j, k)
combinations in a seeded random order with a random starting anchor and final arrangement.
Episodes are grouped by timing (4 schedules) because a batch shares its sensor schedule; only
the frames the sensor sees up to the reveal are stored.

Files per timing group g: frames_g.npy (N, V, 48, 64, 3) uint8 memmap, and a JSON index with
layout seeds, cases and the shared actions and visibility. A fold filters the index; nothing
is re-rendered.

    python -m scripts.carousel_pool --stream 0 --per-timing 6000 --identity fixed --out runs/carousel/pools/fixed-s0
"""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
import time

import numpy as np

from afterimage.carousel_doors import ORDERS, Layout, build, libraries
from afterimage.carousel_pairs import PERMUTATIONS, case_with
from afterimage.splits import allocate

TIMINGS = [(w, d) for w in range(2) for d in (1, 2)]
ELEMENTARY = list(product(ORDERS, range(3), range(3), range(3)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stream", type=int, default=0)
    p.add_argument("--per-timing", type=int, default=6000)
    p.add_argument("--identity", choices=("matched", "fixed"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", type=int, default=0, help="render only timing group PART when --parts > 1")
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    train_lib, _ = libraries()
    for g, timing in enumerate(TIMINGS):
        if a.parts > 1 and g % a.parts != a.part:
            continue
        rng = np.random.default_rng([a.stream, g, 91])
        order = np.concatenate([rng.permutation(len(ELEMENTARY)) for _ in range(a.per_timing // len(ELEMENTARY) + 1)])
        frames, index, began = None, [], time.perf_counter()
        for i in range(a.per_timing):
            seed = allocate("carousel/train", g * a.per_timing + i, stream=a.stream)
            layout = Layout.from_seed(seed, train_lib, timing=timing, identity=a.identity)
            s, f, j, k = ELEMENTARY[order[i]]
            case = case_with(s, int(rng.integers(3)), f, j, k, PERMUTATIONS[int(rng.integers(6))])
            ep = build(layout, case, "repair_0")
            vis = np.nonzero(ep.visible[:layout.reveal + 1])[0]
            if frames is None:
                frames = np.lib.format.open_memmap(a.out / f"frames_{g}.npy", mode="w+", dtype=np.uint8,
                                                   shape=(a.per_timing, len(vis), *ep.inputs.shape[1:]))
                meta = dict(timing=timing, reveal=layout.reveal, visible=ep.visible[:layout.reveal + 1].astype(int).tolist(),
                            visible_steps=vis.tolist(), actions=ep.actions[:layout.reveal].astype(int).tolist())
            assert ep.actions[:layout.reveal].tolist() == meta["actions"]
            frames[i] = ep.inputs[vis]
            index.append(dict(layout=seed, order=s, fault_bay=f, clue_bay=j, clue_id=k, start=case.start, turn=case.turn,
                              now="".join(map(str, case.now)), jammed=case.jammed, repair_bay=case.repair_bay))
        frames.flush()
        h = hashlib.sha256(np.asarray(frames).tobytes()).hexdigest()
        (a.out / f"index_{g}.json").write_text(json.dumps(dict(meta=meta, stream=a.stream, identity=a.identity,
                                                               frames_sha256=h, episodes=index)))
        print(f"timing group {g}: {a.per_timing} episodes in {time.perf_counter() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
