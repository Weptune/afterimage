"""Generate transfer data and provide physically separate observation/label readers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pymunk as pm

from .build_cascade import digest
from .suite_tasks import ACTIONS, KNOWN, TASKS, queries, utilities
from .suite_worlds import DT, SUB, STEPS, SLOTS, SOURCE, WORLDS, rollout, sample

ROOT = Path("runs/transfer-suite-locked")
SEED = 18122663
COUNTS = {"train": 128, "dev": 32, "probe": 64}
ALLOWED = {"train": SOURCE, "dev": SOURCE, "probe": WORLDS, "test": WORLDS}


def make_row(rng, world):
    bodies, scene, actions, refs = sample(rng, world)
    paths, events = map(np.stack, zip(*(rollout(bodies, scene, a) for a in actions)))
    reference = np.stack([rollout(bodies, scene, a)[0] for a in refs])
    goal = queries(reference, scene, rng)
    # Last observation at the decision. The initial frame is always available.
    # Delayed shots hide the moving bodies. Only stationary geometry and
    # the stationary cue of the interception task remain visible.
    visible = bodies[:, 6] > 0
    if scene[3]:
        visible &= bodies[:, 8] == 0
        if world == "intercept":
            visible[1] = True
    current = np.where(visible[:, None], bodies[:, :6], 0.)
    public = dict(bodies=bodies, scene=scene, actions=actions, current=current, visible=visible)
    return public, goal, dict(paths=paths, contacts=events)


def generate(root, counts=COUNTS, seed=SEED):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty suite directory")
    if not counts or not set(counts) <= ALLOWED.keys() or ("test" in counts and len(counts) != 1):
        raise ValueError("Test draws are separate from development builds")
    meta = dict(version=1, seed=seed, counts=counts, pymunk=pm.version, numpy=np.__version__,
                files={}, source={key:digest(Path(__file__).with_name(key+".py"))
                                  for key in ("build_suite", "suite_worlds", "suite_tasks")})
    seen = set()
    for split, n in counts.items():
        if n < 1:
            raise ValueError("Nonpositive family count")
        for world in ALLOWED[split]:
            folder = root/split/world
            folder.mkdir(parents=True)
            stream = [seed, list(ALLOWED).index(split), WORLDS.index(world)]
            rng = np.random.default_rng(stream)
            rows = [make_row(rng, world) for _ in range(n)]
            public, truth = ({k: np.stack([r[i][k] for r in rows]) for k in rows[0][i]}
                             for i in (0, 2))
            goals = np.stack([r[1] for r in rows])
            for b in public["bodies"]:
                if b.tobytes() in seen:
                    raise ValueError("Repeated physical scene")
                seen.add(b.tobytes())
            tasks = KNOWN if split in ("train", "dev") else TASKS
            if tasks == KNOWN:
                goals[..., 4] = 0.  # terminal speed is only requested in the held-out task
            truth["utility"] = utilities(truth["paths"], public["scene"], public["actions"], goals, tasks)
            if not all(np.isfinite(v).all() for v in truth.values()):
                raise ValueError("Non-finite simulation")
            for name, data in (("inputs", public), ("goals", dict(goals=goals, tasks=tasks)),
                               ("truth", truth)):
                path = folder/(name+".npz")
                np.savez_compressed(path, **data)
                meta["files"][path.relative_to(root).as_posix()] = digest(path)
            print(split, world, n, flush=True)
    (root/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n")


def archive(folder, name):
    manifest = json.loads((folder.parents[1]/"manifest.json").read_text())
    path = folder/(name+".npz")
    expected = manifest["files"][path.relative_to(folder.parents[1]).as_posix()]
    if digest(path) != expected:
        raise ValueError(f"Archive mismatch in {path}")
    return path


class Observations:
    """One initial scene and menu per call. No world names, goals or truth in items."""
    def __init__(self, folder):
        path = archive(folder, "inputs")
        self.fingerprint = digest(path)
        with np.load(path) as f:
            self.data = dict(f)

    def __len__(self):
        return len(self.data["bodies"])

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        return dict(**{k: v[i].copy() for k, v in self.data.items()},
                    seconds=(np.arange(STEPS)+1)*DT*SUB)

    def save(self, file, paths, seeds):
        # Forecast all candidates once, without access to objectives.
        paths = np.asarray(paths)
        shape = (len(seeds), len(self), ACTIONS, STEPS, SLOTS, 6)
        if (paths.shape != shape or not len(seeds) or len(set(seeds)) != len(seeds)
                or not np.isfinite(paths).all()):
            raise ValueError(f"Expected finite physical predictions {shape} and unique seeds")
        np.savez_compressed(file, paths=paths, seeds=seeds, inputs=self.fingerprint)


def training_rows(root, worlds=SOURCE):
    """Read only training families and known objective labels."""
    if not worlds or not set(worlds) <= set(SOURCE) or len(set(worlds)) != len(worlds):
        raise ValueError("Unknown, held-out or repeated training environment")
    for world in worlds:
        folder = root/"train"/world
        public = Observations(folder)
        with np.load(archive(folder, "goals")) as g, np.load(archive(folder, "truth")) as f:
            if tuple(g["tasks"]) != KNOWN:
                raise ValueError("Unexpected training goals")
            goals, paths, labels, contacts = g["goals"], f["paths"], f["utility"], f["contacts"]
        for i, obs in enumerate(public):
            yield obs, dict(goals=goals[i], paths=paths[i], contacts=contacts[i], utility=labels[i])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--test-seed", type=int, help="Independent test only, after locking models")
    args = parser.parse_args()
    if args.test_seed is None:
        generate(args.out)
    elif args.test_seed == SEED:
        parser.error("Supply a fresh test seed")
    else:
        generate(args.out, {"test": 256}, args.test_seed)
