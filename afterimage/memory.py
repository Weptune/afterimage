"""Measure the effect of transplanting recurrent state between pixel-matched worlds."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .environment import Action, REVEAL, RETURN, World, build_map, fingerprint
from .experiments import identity
from .imagination import Dream, FrozenPredictor
from .metrics import measure, pixels
from .model import observation_tensor
from .training import atomic_json, checkpoint

VARIANTS = ("standard", "layout")
MIN_REVEAL_MSE = 0.004
SEED_RANGE = range(901, 1157)


@dataclass(frozen=True)
class Pair:
    seed: int
    angle: float
    shape: tuple
    observed_layouts: tuple[str, str]

    def worlds(self):
        return [World(self.seed, shape=self.shape, angle=self.angle, variant=variant) for variant in VARIANTS]


def _unit(frame):
    return frame.astype(np.float32) / 255.0


def _mse(first, second):
    return float(np.mean((first.astype(np.float64) - second) ** 2))


def matched_pairs(shape, excluded, seed_range=SEED_RANGE):
    """Select by independent simulator geometry, without loading model weights."""
    visited = set(excluded)
    for seed in seed_range:
        layouts = tuple(fingerprint(build_map(seed, variant)[0]) for variant in VARIANTS)
        if len(set(layouts)) < 2 or visited.intersection(layouts):
            continue
        for yaw in range(8):
            angle = math.tau * yaw / 8
            trial = Pair(seed, angle, tuple(shape), layouts)
            left, right = trial.worlds()
            anchor = left.native_observation()
            if not np.array_equal(anchor, right.native_observation()):
                continue
            for action in REVEAL:
                left.advance(action)
                right.advance(action)
            if _mse(_unit(left.observe()), _unit(right.observe())) >= MIN_REVEAL_MSE:
                for action in RETURN:
                    left.advance(action)
                    right.advance(action)
                if not all(np.array_equal(anchor, world.native_observation()) for world in (left, right)):
                    continue
                visited.update(layouts)
                yield trial
                break


def transplant(recipient, donor):
    views = recipient.views
    if views is not None:
        views = views._replace(images=donor.views.images, seen=donor.views.seen)
    return recipient._replace(memory=donor.memory, views=views)


def execute_pair(predictor, pair, delays):
    worlds = pair.worlds()
    anchor = worlds[0].observe()
    assert np.array_equal(anchor, worlds[1].observe())
    truth = []
    for world in pair.worlds():
        for action in REVEAL:
            world.advance(action)
        truth.append(_unit(world.observe()))

    states = [predictor.observe(world.observe()) for world in worlds]

    def read_history(actions):
        trace = []
        for action in actions:
            for i, world in enumerate(worlds):
                prior, _ = predictor.predict(states[i], action)
                states[i] = predictor.observe(world.step(action), prior)
            trace.append(dict(
                memory_rms=float((states[0].memory - states[1].memory).square().mean().sqrt().cpu()),
                latent_rms=float((states[0].latent - states[1].latent).square().mean().sqrt().cpu()),
            ))
        return trace

    history_trace = read_history(REVEAL + RETURN)
    assert all(np.array_equal(anchor, world.observe()) for world in worlds)
    erased = predictor.observe(anchor)
    outcomes = []
    examples = []
    previous = 0
    for delay in delays:
        # Waiting extends the identical observed interval before disconnection.
        read_history((Action.WAIT,) * (delay - previous))
        previous = delay
        initial = [predictor.observe(anchor, state) for state in states]
        transplants = [
            predictor.observe(anchor, transplant(state, states[1 - i]))
            for i, state in enumerate(states)
        ]
        rollouts = [Dream(predictor, state) for state in (*initial, *transplants, erased)]
        for action in REVEAL:
            outputs = [dream.step(action).pixels for dream in rollouts]
        forecasts, swapped, blank = outputs[:2], outputs[2:4], outputs[4]
        errors = []
        for recipient, own in enumerate(forecasts):
            donor = swapped[recipient]
            actual = truth[recipient]
            errors.append(dict(
                recipient=VARIANTS[recipient],
                intact=measure(actual, own),
                swapped=measure(actual, donor),
                erased=measure(actual, blank),
                preference_margin=_mse(actual, donor) - _mse(actual, own),
                intact_closer_to_own=_mse(actual, own) < _mse(truth[1 - recipient], own),
            ))
        actual_pair = _mse(*truth)
        predicted_pair = _mse(*forecasts)
        hidden_rms = float((states[0].memory - states[1].memory).square().mean().sqrt().cpu())
        outcomes.append(dict(
            delay=delay, reveal_mse=actual_pair, forecast_separation_mse=predicted_pair,
            separation_ratio=predicted_pair / actual_pair, hidden_rms=hidden_rms, errors=errors,
            memory_advantage=float(np.mean([r["erased"]["mse"] - r["intact"]["mse"] for r in errors])),
            transplant_preference=float(np.mean([r["preference_margin"] for r in errors])),
        ))
        examples.append([[anchor, pixels(truth[i]), pixels(forecasts[i]), pixels(swapped[i]), pixels(blank)]
                         for i in range(2)])
    return outcomes, np.asarray(examples), history_trace


@torch.inference_mode()
def posterior_probe(model, pair, device):
    """Compare reveal encodings with the same zero memory on both lanes."""
    worlds = pair.worlds()
    for world in worlds:
        for action in REVEAL:
            world.advance(action)
    observation = observation_tensor(np.stack([world.observe() for world in worlds]), device)
    features = model.encoder(observation)
    joined = torch.cat((features, model.initial(observation).memory), dim=-1)
    preactivation = model.posterior[:-1](joined)
    latent = model.posterior[-1](preactivation)
    return dict(
        feature_rms=float((features[0] - features[1]).square().mean().sqrt()),
        latent_rms=float((latent[0] - latent[1]).square().mean().sqrt()),
        absolute_logit_min=float(preactivation.abs().min()),
        absolute_logit_max=float(preactivation.abs().max()),
        saturated_components=int((latent.abs() == 1).sum()),
        total_components=latent.numel(),
    )


def run_memory(path, device, output, count, delays, seed_range=SEED_RANGE):
    if (not 1 <= count <= 32 or not delays or sorted(set(delays)) != delays
            or not 0 <= delays[0] <= delays[-1] <= 500):
        raise ValueError("Choose 1–32 pairs and sorted unique delays from 0 to 500")
    model, saved = checkpoint(path, device)
    config = saved["config"]
    excluded_seeds = set(config["data"]["train_seeds"] + config["data"]["validation_seeds"])
    excluded = {fingerprint(build_map(seed)[0]) for seed in excluded_seeds}
    candidates = (seed for seed in seed_range if seed not in excluded_seeds)
    pairs = matched_pairs(config["model"]["shape"], excluded, candidates)
    predictor = FrozenPredictor(model)
    rows, examples = [], []
    for pair in islice(pairs, count):
        values, sample, trace = execute_pair(predictor, pair, delays)
        rows.append(dict(seed=pair.seed, angle=pair.angle, layout_hashes=pair.observed_layouts,
                         anchor_sha256=sha256(sample[0, 0, 0].tobytes()).hexdigest(),
                         conditions=values, observed_history=trace, posterior_probe=posterior_probe(model, pair, device)))
        examples.append(sample)
    if len(rows) != count:
        raise RuntimeError(f"Selection found {len(rows)} eligible pairs for a budget of {count}")
    fields = ("separation_ratio", "memory_advantage", "transplant_preference", "hidden_rms")
    summary = [
        dict(delay=delay, **{key: float(np.mean([pair["conditions"][i][key] for pair in rows]))
                              for key in fields})
        for i, delay in enumerate(delays)
    ]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    archive = np.asarray(examples)
    np.savez_compressed(output / "memory-frames.npz", frames=archive, delays=delays)
    height, width = archive.shape[-3:-1]
    sheet = Image.new("RGB", (width * 5, height * 2))
    for lane, images in enumerate(archive[0, 0]):
        for column, frame in enumerate(images):
            sheet.paste(Image.fromarray(frame), (column * width, lane * height))
    sheet.save(output / "memory-pair.png", optimize=True)
    report = dict(
        schema=1, device=str(device), checkpoint=identity(path, saved["step"]), shape=config["model"]["shape"],
        selection=dict(seed_start=seed_range.start, seed_stop=seed_range.stop, reveal_mse_min=MIN_REVEAL_MSE,
                       max_pairs=count, candidate_headings=8),
        actions=dict(reveal=[int(a) for a in REVEAL], return_to_anchor=[int(a) for a in RETURN],
                     delay_action=int(Action.WAIT)),
        delays=delays, pairs=rows, summary=summary,
        media=dict(sprite="memory-pair.png", width=width, height=height),
    )
    atomic_json(output / "memory.json", report)
    preview = dict(**report["media"], seed=rows[0]["seed"], delay=delays[0],
                   pair=rows[0]["conditions"][0], summary=summary[0], pair_count=len(rows))
    (output / "memory-data.js").write_text("window.AFTERIMAGE_MEMORY = " +
                                           json.dumps(preview, allow_nan=False) + ";\n", encoding="utf-8")
    print(f"Memory transplantation: {len(rows)} matched pairs, {len(delays)} delays. {output / 'memory.json'}")
