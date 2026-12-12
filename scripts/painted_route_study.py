"""Train five supervised sign matchers and compare them on identical development scenes."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from afterimage.door_identity import DoorScene, read_sign, read_status, write_answer
from afterimage.painted_route import descriptor, drive, glyph_sets, paint, template_scores


ARMS = ("stable", "repainted", "partly_covered")
SEEDS = (1729, 1730, 1731, 1732, 1733)
TRAIN_START, EVAL_START = 4_020_000, 4_030_000
TRAIN_N, EVAL_N, STEPS = 512, 192, 600


def observations(seed, library):
    scene = DoorScene.from_seed(seed)
    rng = np.random.default_rng(seed)
    shapes = library[rng.choice(len(library), 2, replace=False)]
    earlier = [paint(scene.view(i, i, 0), shapes[i], scene.signs[i], 0, None) for i in range(2)]
    phase = rng.uniform(-0.08, 0.08)
    cover = rng.uniform(0, 0.68)
    # Both return signs receive the same new paint. Neither nearest nor
    # farthest hue can recover identity from a deterministic color swap.
    repaint = rng.integers(55, 156, size=3)
    repaint[rng.integers(3)] = rng.integers(216, 256)
    for bay in range(2):
        alt = paint(scene.view(bay, bay, 1), shapes[bay], scene.signs[bay], 0, None)
        if read_status(alt) != 1 or not np.array_equal(descriptor(alt), descriptor(earlier[bay])):
            raise ValueError("Prior sign descriptor depends on wall state")
    for arm in ARMS:
        for slot in range(2):
            frame = scene.view(0, slot, 1, returning=True)
            style = (shapes[slot], scene.signs[slot] if arm == "stable" else repaint,
                     0 if arm == "stable" else phase, cover if arm == "partly_covered" else None)
            query = paint(frame, *style)
            alternate = paint(scene.view(0, slot, 0, returning=True, covered_wall=1), *style)
            if (read_status(alternate) != 0 or not np.array_equal(descriptor(query), descriptor(alternate))
                    or not np.array_equal(read_sign(query), read_sign(alternate))):
                raise ValueError("Return sign descriptor depends on door state")
            if read_status(query) != 1 or any(read_status(x) for x in earlier):
                raise ValueError("Door state reader failed")
            yield arm, slot, earlier, query


def dataset(start, size, library):
    images, targets, baselines = [], [], []
    for seed in range(start, start + size):
        for _, slot, refs, query in observations(seed, library):
            values = np.stack([descriptor(view) for view in [*refs, query]])
            colors = [np.linalg.norm(read_sign(query) - read_sign(view)) for view in refs]
            predictions = [0, np.argmin(colors), template_scores(values[:2], values[2]).argmax()]
            images.append(values)
            targets.append(slot)
            baselines.append(predictions)
    return torch.from_numpy(np.stack(images)), torch.tensor(targets), np.array(baselines)


class Matcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv1d(2, 16, 5, padding=2), nn.ReLU(),
                                     nn.Conv1d(16, 16, 5, padding=2), nn.ReLU(), nn.AvgPool1d(3))
        self.compare = nn.Sequential(nn.Flatten(), nn.Linear(192, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, images):
        embeddings = self.encoder(images.flatten(0, 1)).reshape(len(images), 3, 16, 12)
        differences = (embeddings[:, :2] - embeddings[:, 2:]).abs()
        return self.compare(differences.flatten(0, 1)).reshape(-1, 2)


def fit(seed, train, targets):
    torch.manual_seed(seed)
    model = Matcher()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    for _ in range(STEPS):
        idx = torch.randint(len(train), (64,))
        loss = nn.functional.cross_entropy(model(train[idx]), targets[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def outcome(slot, pred):
    totals = np.zeros(6)
    for a, b, wall, cue in itertools.product(range(2), repeat=4):
        history = (a, b)
        truth = write_answer(history, slot, wall)
        answer = write_answer(history, pred, wall)
        passed, hits, _, _ = drive(truth, answer, cue)
        blind_passed = drive(truth, answer, cue, blind=True)[0]
        totals += [slot == pred, truth == answer, passed, hits, blind_passed,
                   truth[1-slot] != answer[1-slot]]
    return totals / 16


def summarize(predictions):
    # All observations occur as scene x arm x true slot. Reuse the exact
    # executed paths for trips sharing maze, answers and cue.
    lookup = np.array([[outcome(slot, pred) for pred in range(2)] for slot in range(2)])
    slots = np.arange(2)
    return lookup[slots, predictions.reshape(-1, 3, 2)].mean(axis=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, help="Keep the five trained matching networks")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lib_train, lib_eval = glyph_sets()
    train, y, _ = dataset(TRAIN_START, TRAIN_N, lib_train)
    test, _, controls = dataset(EVAL_START, EVAL_N, lib_eval)
    preds = {name: controls[:, i] for i, name in enumerate(("first", "color", "template"))}
    for seed in SEEDS:
        model = fit(seed, train, y)
        if args.checkpoints:
            args.checkpoints.mkdir(parents=True, exist_ok=True)
            torch.save({"seed": seed, "steps": STEPS, "state_dict": model.state_dict()},
                       args.checkpoints / f"matcher-{seed}.pt")
        with torch.no_grad():
            preds[str(seed)] = torch.cat([model(batch).argmax(1) for batch in test.split(128)]).numpy()
        print(f"Completed training seed {seed}", flush=True)
    columns = ("identity", "joint", "route", "collision", "route_without_cue", "hidden_lost")
    scores = {name: summarize(arr) for name, arr in preds.items()}
    scores["learned"] = np.stack([scores[str(seed)] for seed in SEEDS]).mean(axis=0)
    result = {"train_scenes": TRAIN_N, "eval_scenes": EVAL_N, "optimizer_updates": STEPS,
              "parameters": sum(v.numel() for v in model.parameters()), "arms": {}}
    rng = np.random.default_rng(736)
    sampled = rng.integers(EVAL_N, size=(4000, EVAL_N))
    for i, arm in enumerate(ARMS):
        arm_result = {name: dict(zip(columns, values[:, i].mean(axis=0))) for name, values in scores.items()}
        diff = scores["learned"][:, i, 0] - scores["template"][:, i, 0]
        arm_result["learned_minus_template_identity"] = [diff.mean(), *np.quantile(diff[sampled].mean(axis=1), [0.025, 0.975])]
        result["arms"][arm] = arm_result
    (args.out/"summary.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(args.out/"predictions.npz", **preds)
    print("Wrote scores and per-scene choices", flush=True)


if __name__ == "__main__":
    main()
