"""Commit a single fresh draw after weights and evaluation protocol are locked."""
import argparse
import json
from pathlib import Path
import secrets

import numpy as np

from .build_suite import ROOT, Observations, generate
from .suite_worlds import WORLDS
from .train_transfer import digest, sources
from .transfer_models import KINDS, OUT, SEEDS


def frozen(out):
    lock = json.loads((out/"locked.json").read_text())
    config = lock["protocol"]
    if config["sources"] != sources() or config["data"] != digest(ROOT/"manifest.json"):
        raise ValueError("Code or data changed")
    for k in KINDS:
        for i, seed in enumerate(SEEDS):
            if digest(out/f"{k}_{seed}.pt") != lock["results"][k][i]["sha256"]:
                raise ValueError("Checkpoint changed")
    return config


def draw(out, seed=None):
    config = frozen(out)
    stamp = out/"holdout.json"
    if stamp.exists():
        spec = json.loads(stamp.read_text())
        if seed is not None and seed != spec["seed"]:
            raise ValueError("Refusing to redraw")
    else:
        spec = dict(seed=secrets.randbits(32) if seed is None else seed,
                    lock=digest(out/"locked.json"), count=config["test_per_world"])
        with stamp.open("x") as f:
            json.dump(spec, f, indent=2)
    if spec["lock"] != digest(out/"locked.json"):
        raise ValueError("Holdout committed for another lock")
    root = out/"evaluation"
    print("Committed", spec, flush=True)
    if not (root/"manifest.json").exists():
        generate(root, {"test":spec["count"]}, spec["seed"])
    meta = json.loads((root/"manifest.json").read_text())
    if meta["seed"] != spec["seed"] or meta["counts"] != {"test":spec["count"]}:
        raise ValueError("Wrong test draw")
    seen = set()
    for split in ("train", "dev", "probe"):
        for folder in (ROOT/split).iterdir():
            for b in Observations(folder).data["bodies"]:
                seen.add(b.tobytes())
    for w in WORLDS:
        for b in Observations(root/"test"/w).data["bodies"]:
            if b.tobytes() in seen:
                raise ValueError("Reused layout")
            seen.add(b.tobytes())
    print("All layouts distinct:", len(seen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    draw(args.out, args.seed)
