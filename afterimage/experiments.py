"""Held-out rollouts, spatial loops and controlled baseline comparisons."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import importlib
from itertools import combinations
import math
from pathlib import Path
import sys

import numpy as np
import torch

from .environment import Action, World, action_script, fingerprint, resize
from .imagination import FrozenPredictor
from .metrics import measure
from .recording import Session
from .training import atomic_json, checkpoint


@dataclass(frozen=True)
class Trial:
    seed: int
    episode: int
    angle: float
    actions: np.ndarray


def trials(seeds, settings, *, matched=False):
    for seed in seeds:
        for i in range(settings["episodes_per_world"]):
            rng = np.random.default_rng([settings["seed"], seed, i])
            angle = float(rng.uniform(0, math.tau))
            actions = action_script(rng, max(settings["horizons"]), allow_wait=not matched)
            yield Trial(seed, i, angle, actions)


def score(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    result = []
    for group, items in grouped.items():
        stats = {}
        for metric in ("mse", "mae", "ssim", "psnr", "closure_mse"):
            values = [item[metric] for item in items if item.get(metric) is not None]
            if values:
                stats[metric] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)) if len(values) > 1 else 0,
                                     n=len(values))
        result.append(dict(zip(keys, group), count=len(items), exact_matches=sum(item["mse"] == 0 for item in items),
                           **stats))
    return result


def closure_actions():
    excursion = [Action.FORWARD, Action.FORWARD, Action.LEFT, Action.RIGHT, Action.BACKWARD, Action.BACKWARD]
    return {
        "translation": [Action.FORWARD, Action.FORWARD, Action.BACKWARD, Action.BACKWARD],
        "excursion": excursion * 2,
        "full_turn": [Action.RIGHT] * 24,
        "double_turn": [Action.LEFT] * 48,
    }


def _truth(trial, shape, variant):
    world = World(trial.seed, angle=trial.angle, shape=shape, variant=variant)
    initial = world.native_observation()
    frames = [world.step(action).astype(np.float32) / 255 for action in trial.actions]
    return initial, frames


class Upstream:
    """Original weights and model, evaluated with aligned actions and frozen pixel feedback."""

    def __init__(self, path, device):
        source = Path(__file__).resolve().parents[1] / "upstream" / "mini-dreamer"
        if not (source / "train.py").is_file():
            raise FileNotFoundError("Run scripts/setup.ps1 to retrieve the pinned Mini Dreamer checkout")
        sys.path.insert(0, str(source))
        bytecode = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = True
            code = importlib.import_module("train")
        finally:
            sys.dont_write_bytecode = bytecode
            sys.path.pop(0)
        self.model = code.WorldModel()
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        self.model.to(device).eval().requires_grad_(False)
        self.device = device

    @torch.inference_mode()
    def rollout(self, initial, actions, shape):
        tensor = torch.from_numpy(np.array(initial, copy=True)).to(self.device)
        obs = tensor.permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1
        state = self.model.rssm.init_hidden(1, self.device)
        for action in actions:
            pred, state, *_ = self.model(obs, torch.tensor([int(action)], device=self.device), state)
            native = ((pred[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
            obs = torch.from_numpy(native).to(self.device).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1
            yield resize(native, shape).astype(np.float32) / 255


def identity(path, step=None):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return dict(name=Path(path).name, step=step, sha256=digest.hexdigest())


def _evaluate(trial, shape, horizons, predictors, *, variant="standard", group="unseen"):
    initial, truth = _truth(trial, shape, variant)
    start = resize(initial, shape)
    for name, predictor in predictors.items():
        if name == "persistence":
            frames = (start.astype(np.float32) / 255 for _ in trial.actions)
        elif isinstance(predictor, Upstream):
            frames = predictor.rollout(initial, trial.actions, shape)
        else:
            dream = predictor.dream(start)
            frames = (dream.step(action).pixels for action in trial.actions)
        for h, (real, imagined) in enumerate(zip(truth, frames), 1):
            if h in horizons:
                yield dict(model=name, group=group, seed=trial.seed, episode=trial.episode, horizon=h,
                           **measure(real, imagined))


def _record(predictor, shape, trial, path, metadata, *, mode="dream"):
    session = Session(predictor, shape, trial.seed, angle=trial.angle, mode=mode, checkpoint=metadata)
    for action in trial.actions:
        session.step(action)
    return session.save(path)


def run(main, device, output, *, reset=None, feedforward=None, upstream=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    models, identities = {}, {}
    model, snapshot = checkpoint(main, device)
    config = snapshot["config"]
    shape, settings = config["model"]["shape"], config["evaluation"]
    models["sequence"] = FrozenPredictor(model)
    identities["sequence"] = identity(main, snapshot["step"])
    for name, path in (("reset", reset), ("feedforward", feedforward)):
        if path is not None:
            comparison, comparison_run = checkpoint(path, device)
            other = comparison_run["config"]
            if (comparison_run["regime"] != name or comparison_run["step"] != snapshot["step"]
                    or comparison_run["manifest_sha256"] != snapshot["manifest_sha256"]
                    or any(other[key] != config[key] for key in ("seed", "data", "training", "evaluation"))
                    or {k: v for k, v in other["model"].items() if k != "kind"} !=
                       {k: v for k, v in config["model"].items() if k != "kind"}):
                raise ValueError(f"{name} must match the dataset and budget of the sequence checkpoint")
            models[name] = FrozenPredictor(comparison)
            identities[name] = identity(path, comparison_run["step"])
    models["persistence"] = None
    matched = dict(models)
    if upstream:
        matched["mini_dreamer"] = Upstream(upstream, device)
        identities["mini_dreamer"] = identity(upstream)

    primary = models["sequence"]
    heldout = settings["test_seeds"]
    train_seeds = config["data"]["train_seeds"]
    seen_grid = {fingerprint(World(seed).grid) for seed in train_seeds + config["data"]["validation_seeds"]}
    if any(fingerprint(World(seed, variant=variant).grid) in seen_grid
           for seed in heldout for variant in ("standard", "layout")):
        raise ValueError("An evaluation layout is identical to a training or validation layout")

    horizons = settings["horizons"]
    trial_list = list(trials(heldout, settings))
    rows, generalization, spatial, comparisons = [], [], [], []
    for trial in trial_list:
        rows.extend(_evaluate(trial, shape, horizons, models))
        for group, variant in (("altered layout", "layout"), ("shifted palette", "palette")):
            generalization.extend(_evaluate(trial, shape, horizons, {"sequence": primary}, variant=variant,
                                            group=group))
    generalization.extend(row for row in rows if row["model"] == "sequence")
    for trial in trials(train_seeds[:len(heldout)], settings):
        generalization.extend(_evaluate(trial, shape, horizons, {"sequence": primary}, group="familiar"))
    for trial in trials(heldout, settings, matched=True):
        comparisons.extend(_evaluate(trial, shape, horizons, matched, group="four actions"))
    print(f"Horizon, generalization and baseline rollouts complete across {len(trial_list)} held-out episodes.",
          flush=True)

    for seed in heldout:
        for name, actions in closure_actions().items():
            world = World(seed, shape=shape, angle=0.37)
            initial = world.observe()
            pose = world.pose
            for action in actions:
                previous = world.pose
                world.advance(action)
                if action in (Action.FORWARD, Action.BACKWARD) and math.dist(previous[:2], world.pose[:2]) < 0.149:
                    raise AssertionError(f"Unexpected collision in loop {name} for seed {seed}")
            if math.dist(pose[:2], world.pose[:2]) > 1e-9 or abs(math.remainder(pose[2] - world.pose[2], math.tau)) > 1e-9:
                raise AssertionError(f"Loop {name} did not return to its start pose")
            final = world.observe().astype(np.float32) / 255
            start = initial.astype(np.float32) / 255
            actual_closure = measure(final, start)["mse"]
            spatial.append(dict(seed=seed, loop=name, length=len(actions), model="actual",
                                closure_mse=actual_closure, **measure(final, start)))
            for model_name, predictor in models.items():
                imagined = start
                if predictor:
                    dream = predictor.dream(initial)
                    for action in actions:
                        imagined = dream.step(action).pixels
                spatial.append(dict(seed=seed, loop=name, length=len(actions), model=model_name,
                                    closure_mse=measure(start, imagined)["mse"], **measure(final, imagined)))
    counterfactual, counterfactual_frames = [], []
    first = trial_list[0]
    world = World(first.seed, shape=shape, angle=first.angle)
    origin = primary.dream(world.observe())
    for action in (Action.FORWARD, Action.LEFT, Action.RIGHT, Action.WAIT):
        branch = origin.fork()
        truth = World(first.seed, shape=shape, angle=first.angle)
        for index in range(1, 13):
            generated = branch.step(action).pixels
            actual = truth.step(action).astype(np.float32) / 255
            counterfactual.append(dict(action=action.name.lower(), horizon=index, **measure(actual, generated)))
        branch_trial = Trial(first.seed, 0, first.angle, np.repeat(int(action), 12))
        _record(primary, shape, branch_trial, output / f"counterfactual-{action.name.lower()}.npz",
                identities["sequence"])
        counterfactual_frames.append((actual, generated))
    branch_pairs = list(combinations(counterfactual_frames, 2))
    diversity = {key: float(np.mean([np.mean((left[index] - right[index]) ** 2)
                                     for left, right in branch_pairs]))
                 for index, key in enumerate(("actual_mse", "predicted_mse"))}
    diversity.update(horizon=12, pairs=len(branch_pairs))

    terminal = [r for r in rows if r["model"] == "sequence" and r["horizon"] == max(horizons)]
    for label, case in (("best", min(terminal, key=lambda r: r["mse"])), ("worst", max(terminal, key=lambda r: r["mse"]))):
        trial = next(t for t in trial_list if (t.seed, t.episode) == (case["seed"], case["episode"]))
        _record(primary, shape, trial, output / f"{label}.npz", identities["sequence"])
    # The demonstration uses the first registered held-out trial, independent of its score.
    _record(primary, shape, first, output / "demo.npz", identities["sequence"])
    report = dict(schema=1, config=config, device=str(device), checkpoints=identities,
                  initial_states=len(trial_list), horizon=rows, generalization=generalization,
                  spatial=spatial, counterfactual=counterfactual, counterfactual_diversity=diversity,
                  comparison=comparisons,
                  summary=dict(
                      horizon=score(rows, ("model", "horizon")),
                      generalization=score(generalization, ("group", "horizon")),
                      spatial=score(spatial, ("model", "loop", "length")),
                      comparison=score(comparisons, ("model", "horizon")),
                  ))
    atomic_json(output / "study.json", report)
    print(output / "study.json", flush=True)
    return report
