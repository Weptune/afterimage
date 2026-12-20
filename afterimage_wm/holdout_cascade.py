"""Generate a new independent long-long test after the comparator is locked."""
import argparse
import json
from pathlib import Path
import secrets

import numpy as np

from .build_cascade import ROOT, build, digest
from .cascade_models import KINDS, OUT, SEEDS, coordinates
from .train_cascade import source


def frozen(out):
    lock = json.loads((out/"locked.json").read_text())
    config = lock["config"]
    if config["dataset"] != digest(ROOT/"manifest.json") or config["files"] != source():
        raise ValueError("Experiment or data changed")
    for k in KINDS:
        for i, seed in enumerate(SEEDS):
            if digest(out/f"{k}_{seed}.pt") != lock["runs"][k][i]["sha256"]:
                raise ValueError("Weights changed")
    return lock


def fresh(out, seed=None):
    config = frozen(out)["config"]
    root = out/"test"
    # Save the draw before generation, so an interrupted build can't silently redraw.
    stamp = out/"holdout.json"
    spec = dict(seed=secrets.randbits(32) if seed is None else seed,
                lock=digest(out/"locked.json"), families=config["families"])
    with stamp.open("x") as f:
        json.dump(spec, f, indent=2)
    print("Committed holdout", spec, flush=True)
    build(root, [("transfer3", 3, config["families"])], spec["seed"])
    xy, _, _ = coordinates(root/"transfer3", True)
    previously_used = set()
    for group in json.loads((ROOT/"manifest.json").read_text())["groups"]:
        with np.load(ROOT/group/"geometry.npz") as f:
            previously_used.update(f["xy"][:, 0, 0, 0])
    if previously_used.intersection(xy[:, 0, 0, 0]):
        raise ValueError("Reused first object X")
    print("Verified fresh first coordinates and two long gaps for", len(xy), "families")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    fresh(args.out, args.seed)
