"""Overfit check: score a checkpoint trained on the first N stream batches on those same clips.

This only catches broken targets, action indexing or readouts. It says nothing about
generalization.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from afterimage.door_sequences import CASES, QUERIES, SceneSpec, TIMINGS, build, libraries, query_candidates
from afterimage.door_world_model import build_model, door_losses
from scripts.door_sequence_pilot import EPISODES_PER_BATCH, SEED, TRAIN_START, readout


def batch_episodes(step):
    rng = np.random.default_rng([SEED, step])
    library, _ = libraries()
    timing = TIMINGS[int(rng.integers(len(TIMINGS)))]
    eps = []
    for i in range(EPISODES_PER_BATCH):
        scene = SceneSpec.from_seed(TRAIN_START + step * EPISODES_PER_BATCH + i, library, timing=timing)
        case = CASES[int(rng.integers(len(CASES)))]
        eps += [build(scene, case, q) for q in QUERIES]
    return eps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batches", type=int, required=True)
    args = parser.parse_args()
    snap = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(snap["variant"])
    model.load_state_dict(snap["model"])
    model.eval()
    scores = {"visible": [], "hidden": [], "assign_hidden": []}
    for step in range(args.batches):
        eps = batch_episodes(step)
        q = eps[0].scene.query_index
        with torch.inference_mode():
            _, _, kept = door_losses(model, torch.from_numpy(np.stack([e.targets for e in eps])),
                                     torch.from_numpy(np.stack([e.actions for e in eps])).long(),
                                     list(eps[0].visible), train_conf_loss=False, keep_predictions={q})
        pred = (kept[q].clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()
        for e, p in zip(eps, pred):
            c = query_candidates(e)
            r = readout(p, np.stack([c["status"][0], c["status"][1], c["correct"], c["wrong"]]))
            scores[e.query].append(float(r["status"] == e.answer))
            if e.query == "hidden" and r["assign"] is not None:
                scores["assign_hidden"].append(float(r["assign"] == 0))
    print(json.dumps({k: (float(np.mean(v)), len(v)) for k, v in scores.items()}, indent=1))


if __name__ == "__main__":
    main()
