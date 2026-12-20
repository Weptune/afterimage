"""New layouts for Experiment A. Run on the same renderer for generation and replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_gate_b16 import build_split, digest, write_json
from .replay_gate_b16 import HiddenCollisionEnv, verify_family

SEED = 18121602
OUT = Path("runs/gate-b16-position-head")


def build(root):
    build_split(root, "val", 64, SEED)
    base = root / "val"
    meta = json.loads((base/"manifest.json").read_text())
    env = HiddenCollisionEnv(196)
    rows = []
    try:
        for i, family in enumerate(meta["families"]):
            rows.append(verify_family(env, base, i, family))
            if (i+1)%16 == 0:
                print(i+1, "replayed", flush=True)
    finally:
        env.close()
    path = base/"planning_check.npz"
    np.savez_compressed(path, truth=rows)
    write_json(base/"replay.json", dict(families=len(rows), dataset=digest(base/"manifest.json"),
                                       planning_sha256=digest(path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=OUT/"holdout")
    build(p.parse_args().root)
