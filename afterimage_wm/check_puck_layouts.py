"""Generate an independent B1.6 evaluation and replay it from physical resets."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_gate_b16 import build_split, digest, write_json
from .replay_gate_b16 import HiddenCollisionEnv, verify_family

# Importing torch can switch OpenGL devices on hybrid laptops. Keep this
# generation and replay process independent of the training process.
OUT = Path("runs/gate-b16-position-v1")
FRESH_SEED = 18121601


def replay(root):
    base = root / "val"
    manifest = base / "manifest.json"
    meta = json.loads(manifest.read_text())
    assert meta["seed"] == FRESH_SEED and len(meta["families"]) == 64
    if (base / "replay.json").exists():
        raise FileExistsError("Already replayed")
    env = HiddenCollisionEnv(196)
    results = []
    try:
        for i, family in enumerate(meta["families"]):
            results.append(verify_family(env, base, i, family))
            if (i + 1) % 16 == 0:
                print(i + 1, "independently replayed", flush=True)
    finally:
        env.close()
    path = base / "planning_check.npz"
    np.savez_compressed(path, truth=results)
    write_json(base / "replay.json", dict(dataset=digest(manifest), planning_sha256=digest(path),
                                         families=len(results)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT / "fresh")
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    if not args.replay_only:
        build_split(args.root, "val", 64, FRESH_SEED)
    replay(args.root)
