"""Create compact, simulator-only data for the two-action Cascade task."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_cascade import digest
from .intervention import (AIMS, CLOCK, COMBOS, ERRORS, NOVEL, PULSES, SIGMA,
                           layout, simulate, scores)

ROOT = Path("runs/intervention-v1")
SEED = 18122645


def build(root, train=192, dev=128, seed=SEED):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty directory")
    manifest = dict(seed=seed, train=train, dev=dev, files={}, source={})
    for key in ("intervention", "build_intervention", "cascade"):
        manifest["source"][key] = digest(Path(__file__).with_name(key+".py"))
    seen = set()
    for name, count, combos in (("train", train, COMBOS[~NOVEL]), ("dev", dev, COMBOS)):
        if count == 0:
            continue
        rng = np.random.default_rng([seed, int(name == "dev")])
        rows = []
        for _ in range(count):
            xy, goals = layout(rng)
            if xy[0, 0] in seen:
                raise ValueError("Repeated layout")
            seen.add(xy[0, 0])
            rows.append((xy, goals, simulate(xy, combos)))
        xy, goals = (np.stack([row[i] for row in rows]) for i in range(2))
        private = {}
        for k in rows[0][2]:
            values = np.stack([row[2][k] for row in rows])
            private[k] = values.astype(np.float32) if k in {"final", "after_time"} else values
        u, h = scores(private["crossing"], goals)
        private.update(utility=u, hits=h)
        public = dict(xy=xy, goals=goals, launch=AIMS[combos[:, 0]], clock=CLOCK[combos[:, 1]],
                      errors=ERRORS, pulses=PULSES, sigma=SIGMA)
        folder = root/name
        folder.mkdir()
        for kind, values in (("public", public), ("truth", private)):
            path = folder/(kind+".npz")
            np.savez_compressed(path, **values)
            manifest["files"][path.relative_to(root).as_posix()] = digest(path)
        print(name, count, "families,", u.size//len(PULSES), "decisions,", private["crossing"].size,
              "simulated branches", flush=True)
        del rows, private
    (root/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


def verify(folder, kind):
    manifest = json.loads((folder.parent/"manifest.json").read_text())
    path = folder/(kind+".npz")
    if digest(path) != manifest["files"][folder.name+"/"+path.name]:
        raise ValueError(f"Archive checksum mismatch in {path}")
    return path


class Decisions:
    """One hidden decision at a time. Only public input arrays are opened."""
    def __init__(self, folder):
        path = verify(folder, "public")
        self.fingerprint = digest(path)
        with np.load(path) as f:
            self.data = dict(f)
        self.shape = (len(self.data["xy"]), len(self.data["launch"]), 2)

    def __len__(self):
        return int(np.prod(self.shape))

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i, j, k = np.unravel_index(index, self.shape)
        d = self.data
        return dict(xy=d["xy"][i].copy(), goal=d["goals"][i, k].copy(),
                    launch=d["launch"][j], clock=d["clock"][j], sigma=d["sigma"].item(),
                    errors=d["errors"].copy(), pulses=d["pulses"].copy())

    def save(self, path, forecasts):
        x = np.asarray(forecasts)
        if (x.ndim != 3 or x.shape[1:] != (len(self), len(PULSES)) or not len(x)
                or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1):
            raise ValueError("Expected [seeds, decisions, pulses] finite utility predictions in [0,1]")
        np.savez_compressed(path, public_sha256=self.fingerprint,
                            utility=x.reshape(len(x), *self.shape, len(PULSES)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--train", type=int, default=192)
    parser.add_argument("--dev", type=int, default=128)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    build(args.out, args.train, args.dev, args.seed)
