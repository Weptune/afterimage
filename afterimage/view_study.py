"""Score an unobserved heading using the same model-independent transplant cohort."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from .environment import Action, REVEAL, RETURN, World
from ._vendor.world_gen import FOV, TURN_SPEED
from .experiments import identity
from .imagination import Dream, FrozenPredictor
from .memory import transplant
from .metrics import measure, pixels
from .training import atomic_json, checkpoint


def sparse_pair(predictor, seed, angle, shape):
    worlds = [World(seed, angle=angle, shape=shape, variant=v) for v in ("standard", "layout")]
    states = [predictor.observe(w.observe()) for w in worlds]
    earlier = {}
    heading = 0
    for action in REVEAL + RETURN:
        heading += 1 if action == Action.RIGHT else -1
        frames = []
        for i, world in enumerate(worlds):
            states[i], _ = predictor.predict(states[i], action)
            world.advance(action)
            if heading % 2 == 0:
                frame = world.observe()
                states[i] = predictor.observe(frame, states[i])
                frames.append(frame)
        if frames:
            earlier[heading] = np.asarray(frames, dtype=np.float32) / 255
    anchor = worlds[0].observe()
    assert np.array_equal(anchor, worlds[1].observe()) and set(earlier) == {0, 2, 4, 6}
    assert all(not state.views.seen[0, 5].item() for state in states)
    outputs = {}
    for name, memories in (("intact", states), ("swapped", [transplant(states[i], states[1-i]) for i in (0, 1)]),
                           ("erased", [predictor.observe(anchor) for _ in worlds])):
        dreams = [Dream(predictor, predictor.observe(anchor, state)) for state in memories]
        for action in REVEAL[:5]:
            pair = [dream.step(action).pixels for dream in dreams]
        outputs[name] = np.stack(pair)
    for world in worlds:
        for action in REVEAL[:5]:
            world.advance(action)
    truth = np.stack([w.observe() for w in worlds]).astype(np.float32) / 255
    outputs.update(last_reveal=earlier[6], neighbor_mean=(earlier[4]+earlier[6])/2)
    return truth, outputs


def view_study(path, cohort, output, device):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model, saved = checkpoint(path, device)
    untrained = deepcopy(model)
    geometric = deepcopy(model)
    with torch.no_grad():
        untrained.view_memory.pixels_per_turn.fill_(saved["calibration"]["history"][0]["pixels_per_turn"])
        geometric.view_memory.pixels_per_turn.fill_(saved["config"]["model"]["shape"][1] * TURN_SPEED / FOV)
    trained, initial, analytic = FrozenPredictor(model), FrozenPredictor(untrained), FrozenPredictor(geometric)
    source = json.loads(Path(cohort).read_text(encoding="utf-8"))
    stamp = identity(path, saved["step"])
    if source["checkpoint"] != stamp:
        raise ValueError("Cohort and study must use the same calibrated checkpoint")
    rows, gallery = [], []
    for pair in source["pairs"]:
        args = pair["seed"], pair["angle"], source["shape"]
        truth, forecasts = sparse_pair(trained, *args)
        _, before = sparse_pair(initial, *args)
        _, geometry = sparse_pair(analytic, *args)
        forecasts["before_calibration"] = before["intact"]
        forecasts["known_camera_shift"] = geometry["intact"]
        scores = {}
        for key, frames in forecasts.items():
            own = [measure(truth[i], frames[i])["mse"] for i in (0, 1)]
            other = [measure(truth[1-i], frames[i])["mse"] for i in (0, 1)]
            scores[key] = dict(mse=own, correct=[a < b for a, b in zip(own, other)])
        rows.append(dict(seed=args[0], angle=args[1], reveal_mse=measure(*truth)["mse"], scores=scores))
        gallery.append(np.stack([pixels(f) for f in (truth, *forecasts.values())]))
    summary = {key: dict(mse=float(np.mean([p["scores"][key]["mse"] for p in rows])),
                         correct=int(np.sum([p["scores"][key]["correct"] for p in rows])))
               for key in forecasts}
    atomic_json(output / "sparse.json", dict(checkpoint=stamp, observed_headings=[0, 2, 4, 6],
                blind_query_heading=5, recipients=2*len(rows), summary=summary, pairs=rows))
    np.savez_compressed(output / "sparse-frames.npz", frames=np.stack(gallery),
                        columns=["truth", *forecasts.keys()])
    print(summary)
