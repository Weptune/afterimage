"""Collect contiguous, disk-backed episode shards, isolated by world layout."""

import json
from copy import copy
from pathlib import Path
import shutil
from tempfile import mkdtemp
from time import sleep

import numpy as np

from .environment import Action, LOOK_RETURN_ACTIONS, World, action_script, fingerprint


def collect(directory, config):
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"Dataset already exists: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
    dataset = config["data"]
    shape = config["model"]["shape"]
    entries, layouts = [], {}
    try:
        for split in ("train", "validation"):
            for seed in dataset[f"{split}_seeds"]:
                for episode in range(dataset["episodes_per_world"]):
                    rng = np.random.default_rng([config["seed"], seed, episode])
                    angle = float(rng.uniform(0, 2 * np.pi))
                    world = World(seed, shape=shape, angle=angle)
                    layout = fingerprint(world.grid)
                    if layouts.setdefault(layout, split) != split:
                        raise ValueError(f"Duplicate grid across train and validation at world seed {seed}")
                    prefix = f"{split}-{seed}-{episode}"
                    steps = dataset["steps"]
                    actions = action_script(rng, steps)
                    frames = np.lib.format.open_memmap(
                        staging / f"{prefix}-frames.npy", mode="w+", dtype=np.uint8,
                        shape=(steps + 1, *shape, 3),
                    )
                    frames[0] = world.observe()
                    for i, action in enumerate(actions, 1):
                        frames[i] = world.step(action)
                    frames.flush()
                    del frames
                    np.save(staging / f"{prefix}-actions.npy", actions, allow_pickle=False)
                    entries.append(dict(prefix=prefix, split=split, seed=seed, angle=angle,
                                        steps=steps, layout=layout, episode=episode))
        manifest = dict(schema=1, seed=config["seed"], shape=shape, data=dataset, episodes=entries)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for attempt in range(6):
            try:
                staging.rename(directory)
                break
            except PermissionError:
                if attempt == 5 or directory.exists():
                    raise
                # Windows can briefly lock freshly written files while scanning them.
                sleep(0.05 * 2 ** attempt)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


class Windows:
    """A window has T+1 frames and T actions, with no boundary crossing."""

    def __init__(self, directory, split, length):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        self.length = length
        if length < 1 or self.manifest["schema"] != 1:
            raise ValueError("Unsupported dataset schema or window length")
        self.episodes = []
        self.windows = []
        for entry in self.manifest["episodes"]:
            if entry["split"] != split:
                continue
            prefix, steps = entry["prefix"], entry["steps"]
            frames = np.load(self.directory / f"{prefix}-frames.npy", mmap_mode="r", allow_pickle=False)
            actions = np.load(self.directory / f"{prefix}-actions.npy", mmap_mode="r", allow_pickle=False)
            if (frames.shape != (steps + 1, *self.manifest["shape"], 3) or frames.dtype != np.uint8
                    or actions.shape != (steps,) or actions.dtype != np.uint8
                    or np.any(actions >= len(Action))):
                raise ValueError(f"Corrupt episode {prefix}")
            episode = len(self.episodes)
            self.episodes.append((frames, actions))
            self.windows.extend((episode, start) for start in range(steps - length + 1))
        if not self.windows:
            raise ValueError(f"No {split} windows of length {length}")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        episode, start = self.windows[index]
        frames, actions = self.episodes[episode]
        return frames[start:start + self.length + 1], actions[start:start + self.length]

    def batch(self, indices):
        frames, actions = zip(*(self[index] for index in indices))
        return np.stack(frames), np.stack(actions)


class LookReturnWindows(Windows):
    """Branch from real dataset poses into a scripted look, return and second look."""

    def __init__(self, directory, split, length):
        if length != len(LOOK_RETURN_ACTIONS):
            raise ValueError("Look-return clips require the full 20-action script")
        # Each source transition supplies one eligible pre-action pose.
        super().__init__(directory, split, 1)
        self.length = length
        self.starts = []
        entries = [entry for entry in self.manifest["episodes"] if entry["split"] == split]
        for entry, (_, actions) in zip(entries, self.episodes):
            world = World(entry["seed"], shape=self.manifest["shape"], angle=entry["angle"])
            poses = []
            for action in actions:
                poses.append(world.pose)
                world.advance(action)
            self.starts.append((world, poses))

    def __getitem__(self, index):
        episode, offset = self.windows[index]
        source, poses = self.starts[episode]
        world = copy(source)  # Grid is read-only; each clip advances its own pose.
        world.pose = poses[offset]
        frames = [world.observe()] + [world.step(action) for action in LOOK_RETURN_ACTIONS]
        return np.stack(frames), np.asarray(LOOK_RETURN_ACTIONS, dtype=np.uint8)


class MixedSelectiveWindows(Windows):
    """50/50 mix of standard trajectory windows and self-supervised turn-recontact-return clips.

    Branches strictly from the saved dataset's own world poses (zero new worlds, zero wall labels).
    Even indices return the unmodified saved trajectory slice (length=16); odd indices branch into
    a 16-action clip: 6 turns (90 deg, L/R balanced) -> 4 WAITs (covering blind + recontact) ->
    either 6 WAITs (staying at recontact heading) or 6 reverse turns back to the initial heading.
    """

    def __init__(self, directory, split, length):
        if length != 16:
            raise ValueError("MixedSelectiveWindows requires sequence length 16")
        super().__init__(directory, split, length)
        self.starts = []
        entries = [entry for entry in self.manifest["episodes"] if entry["split"] == split]
        for entry, (_, actions) in zip(entries, self.episodes):
            world = World(entry["seed"], shape=self.manifest["shape"], angle=entry["angle"])
            poses = []
            for action in actions:
                poses.append(world.pose)
                world.advance(action)
            self.starts.append((world, poses))

    def __getitem__(self, index):
        if index % 2 == 0:
            return super().__getitem__(index)
        episode, offset = self.windows[index]
        source, poses = self.starts[episode]
        world = copy(source)
        world.pose = poses[offset]
        turn_fwd = Action.RIGHT if (index // 2) % 2 == 0 else Action.LEFT
        turn_back = Action.LEFT if turn_fwd == Action.RIGHT else Action.RIGHT
        stay = ((index // 4) % 2 == 0)
        tail = (Action.WAIT,) * 6 if stay else (turn_back,) * 6
        script = (turn_fwd,) * 6 + (Action.WAIT,) * 4 + tail
        frames = [world.observe()] + [world.step(a) for a in script]
        return np.stack(frames), np.asarray(script, dtype=np.uint8)
