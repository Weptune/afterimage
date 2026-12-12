"""Measure which door identity is accessible from the original frozen image encoders."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image

from afterimage.door_identity import sign_mask
from afterimage.model import observation_tensor
from afterimage.painted_route import glyph_sets
from afterimage.training import checkpoint
from scripts.painted_route_study import ARMS, EVAL_N, EVAL_START, SEEDS, STEPS, TRAIN_N, TRAIN_START, observations


def frame_bank(start, count, glyphs):
    # The same two open references serve all six identity queries in a scene.
    frames = []
    for seed in range(start, start + count):
        trials = list(observations(seed, glyphs))
        frames.extend(trials[0][2])
        frames.extend(row[3] for row in trials)
    return np.stack(frames)


def features(model, frames):
    with torch.no_grad():
        code = torch.cat([model.encoder(observation_tensor(frames[i:i+128], "cpu"))
                          for i in range(0, len(frames), 128)]).reshape(-1, 8, model.latent)
        old = code[:, None, :2, :]
        new = code[:, 2:, None, :]
        distances = (old - new).abs().reshape(-1, 2, model.latent)
        nearest = nn.functional.cosine_similarity(old, new, dim=-1).argmax(-1)
        return distances, nearest.numpy().reshape(-1, 3, 2)


def enlarge(frames):
    bank = np.empty_like(frames)
    for i, frame in enumerate(frames):
        ys, xs = np.where(sign_mask(frame))
        chip = frame[ys.min():ys.max()+1, xs.min():xs.max()+1]
        bank[i] = np.asarray(Image.fromarray(chip).resize((64, 48), Image.Resampling.NEAREST))
    return bank


def compare_codes(model, train, test, seed):
    x, _ = features(model, train)
    xt, nearest = features(model, test)
    scale = x.std(dim=(0, 1)).clamp_min(1e-6)
    x, xt = x / scale, xt / scale
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(model.latent, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(head.parameters(), lr=0.002)
    for _ in range(STEPS):
        ids = torch.randint(len(x), (64,))
        loss = nn.functional.cross_entropy(head(x[ids]).squeeze(-1), ids % 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        adapted = head(xt).squeeze(-1).argmax(1).numpy().reshape(-1, 3, 2)
    return {"cosine": nearest, "probe": adapted}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train_glyphs, eval_glyphs = glyph_sets()
    train = frame_bank(TRAIN_START, TRAIN_N, train_glyphs)
    test = frame_bank(EVAL_START, EVAL_N, eval_glyphs)
    inputs = {"full": (train, test), "crop": (enlarge(train), enlarge(test))}
    snapshots = json.loads(Path("docs/confirmatory_r3_cd_manifest.json").read_text())["checkpoint_sha256"]["r3-selective"]
    results, predictions = {}, {}
    for seed in SEEDS:
        snap = snapshots[str(seed)]
        if hashlib.sha256(Path(snap["path"]).read_bytes()).hexdigest() != snap["sha256"]:
            raise ValueError(f"Checkpoint digest differs for seed {seed}")
        model, _ = checkpoint(Path(snap["path"]), "cpu")
        model.eval()
        for initialization in ("original", "random"):
            if initialization == "random":
                torch.manual_seed(seed)
                for layer in model.encoder:
                    if hasattr(layer, "reset_parameters"):
                        layer.reset_parameters()
            for aperture, banks in inputs.items():
                for readout, array in compare_codes(model, *banks, seed).items():
                    key = f"{initialization}_{aperture}_{readout}_{seed}"
                    predictions[key] = array
                    results[key] = dict(zip(ARMS, (array == np.arange(2)).mean(axis=(0, 2))))
        print(f"Finished frozen encoder {seed}", flush=True)
    np.savez_compressed(args.out/"encoder_predictions.npz", **predictions)
    (args.out/"encoder_summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
