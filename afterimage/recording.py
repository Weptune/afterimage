"""Coordinate the simulator and frozen predictor, then persist synchronized frames."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .environment import Action, World
from .imagination import Dream
from .metrics import error_image, measure, pixels

MODES = ("reality", "prediction", "dream")


class Session:
    def __init__(self, predictor, shape, seed, *, angle=0.0, variant="standard", mode="prediction", checkpoint=None):
        self.predictor = predictor
        self.checkpoint = checkpoint
        self.world = World(seed, shape=shape, angle=angle, variant=variant)
        self.real = self.world.observe()
        self.initial_real = self.real
        self.start_angle = angle
        self.records = []
        self.started = perf_counter()
        self.segment = 0
        self.mode = self.state = self.dream = None
        self.set_mode(mode)

    def set_mode(self, mode, *, restart=False):
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode}")
        if mode == self.mode and not restart:
            return
        self.segment += 1
        retain_views = (mode == "dream" and self.mode == "prediction" and not restart
                        and self.state is not None and self.state.views is not None)
        self.dream = Dream(self.predictor, self.state) if retain_views else (
            self.predictor.dream(self.real) if mode == "dream" else None)
        self.mode = mode
        self.state = self.predictor.observe(self.real) if mode == "prediction" else None

    def step(self, action):
        action = Action(action)
        predicted = None
        if self.mode == "dream":
            predicted = self.dream.step(action)
        elif self.mode == "prediction":
            self.state, predicted = self.predictor.predict(self.state, action)

        # The parallel simulator is advanced only after inference completes.
        self.real = self.world.step(action)
        if self.mode == "prediction":
            self.state = self.predictor.observe(self.real, self.state)
        target = self.real.astype(np.float32) / 255
        horizon = self.dream.horizon if self.dream else int(predicted is not None)
        status = dict(step=len(self.records) + 1, seconds=perf_counter() - self.started, segment=self.segment,
                      mode=self.mode, observation_input=self.mode == "prediction", online_learning=False,
                      action=int(action), horizon=horizon, latency_ms=predicted.milliseconds if predicted else None,
                      metrics=measure(target, predicted.pixels) if predicted else None)
        blank = np.zeros_like(self.real)
        row = dict(real=self.real, predicted=pixels(predicted.pixels) if predicted else blank,
                   error=error_image(target, predicted.pixels) if predicted else blank,
                   latent=predicted.latent if predicted else np.asarray([], dtype=np.float32),
                   memory=predicted.memory if predicted else np.asarray([], dtype=np.float32),
                   status=status)
        self.records.append(row)
        return row

    def save(self, path):
        if not self.records:
            raise ValueError("Collect at least one step before saving")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        meta = dict(schema=1, seed=self.world.seed, angle=self.start_angle, shape=list(self.world.shape),
                    variant=self.world.variant, checkpoint=self.checkpoint,
                    frames=[row["status"] for row in self.records])
        frames = {key: np.stack([row[key] for row in self.records]) for key in ("real", "predicted", "error")}
        for key in ("latent", "memory"):
            for row in self.records:
                if row[key].size:
                    width = row[key].size
                    break
            else:
                width = 0
            frames[key] = np.stack([row[key] if row[key].size else np.zeros(width, np.float32)
                                    for row in self.records])
        with path.with_suffix(".npz.tmp").open("wb") as output:
            np.savez_compressed(output, metadata=json.dumps(meta, allow_nan=False), **frames)
        path.with_suffix(".npz.tmp").replace(path)
        return path


def replay(predictor, source, destination, checkpoint=None):
    with np.load(source, allow_pickle=False) as source_data:
        meta = json.loads(str(source_data["metadata"]))
    initial = meta["frames"][0]
    session = Session(predictor, meta["shape"], meta["seed"], angle=meta["angle"], variant=meta["variant"],
                      mode=initial["mode"], checkpoint=checkpoint)
    previous_segment = initial.get("segment")
    for frame in meta["frames"]:
        segment = frame.get("segment")
        session.set_mode(frame["mode"], restart=segment != previous_segment and frame["mode"] == session.mode)
        session.step(frame["action"])
        previous_segment = segment
    return session.save(destination)
