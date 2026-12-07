"""Fit the visual memory's horizontal displacement using observed RGB triplets."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .environment import Action, World
from .experiments import identity
from .model import WorldModel, observation_tensor
from .training import atomic_json, checkpoint


def triplets(seeds, count, shape, rng, device):
    samples = []
    for i in range(count):
        world = World(seeds[i % len(seeds)], shape=shape, angle=rng.uniform(0, 2 * np.pi))
        for _ in range(int(rng.integers(9))):
            world.advance(Action.FORWARD)
        left = world.step(Action.LEFT)
        middle = world.step(Action.RIGHT)
        right = world.step(Action.RIGHT)
        samples.append((left, right, middle))
    return observation_tensor(np.stack(samples).reshape(-1, *shape, 3), device).unflatten(0, (count, 3))


def calibrate(base, output, device):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _, saved = checkpoint(base, "cpu")
    config = saved["config"]
    if config["model"].get("view_memory"):
        raise ValueError("Choose a GRU checkpoint without visual memory as the base")
    config["model"]["view_memory"] = True
    model = WorldModel(**config["model"]).to(device)
    missing, unexpected = model.load_state_dict(saved["model"], strict=False)
    assert missing == ["view_memory.pixels_per_turn"] and not unexpected
    model.requires_grad_(False).view_memory.requires_grad_(True)
    seed = config["seed"]
    rng = np.random.default_rng(seed)
    shape = config["model"]["shape"]
    train = triplets(config["data"]["train_seeds"], 256, shape, rng, device)
    valid = triplets(config["data"]["validation_seeds"], 64, shape, np.random.default_rng(seed + 1), device)
    optimizer = torch.optim.Adam(model.view_memory.parameters(), lr=0.16)

    def loss(samples):
        offsets = samples.new_tensor([1, -1]).expand(len(samples), 2)
        pred = model.view_memory.warp(samples[:, :2], offsets, torch.ones_like(offsets, dtype=torch.bool),
                                      torch.zeros_like(samples[:, 2]))
        return F.mse_loss(pred, samples[:, 2])

    history = []
    for step in range(161):
        if step % 20 == 0:
            with torch.no_grad():
                history.append(dict(step=step, pixels_per_turn=float(model.view_memory.pixels_per_turn),
                                    validation_mse=float(loss(valid))))
        if step < 160:
            optimizer.zero_grad()
            loss(train[rng.integers(len(train), size=16)]).backward()
            optimizer.step()
    report = dict(seed=seed, device=str(device), source=identity(base, saved["step"]), history=history,
                  train_triplets=len(train), validation_triplets=len(valid), calibration_updates=160)
    path = output / "step-000160.pt"
    torch.save(dict(schema=1, config=config, regime="view-calibration", model=model.state_dict(),
                    step=160, calibration=report), path)
    atomic_json(output / "calibration.json", report)
    print(history[0], history[-1], path, flush=True)


def fit_codes(base, output, device, init_seed=None):
    """Learn compact column codes from training RGB. Freeze the GRU and turn calibration."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _, saved = checkpoint(base, "cpu")
    config = saved["config"]
    if not config["model"].get("view_memory") or config["model"].get("view_code_width"):
        raise ValueError("Choose a calibrated RGB view memory")
    init_seed = config["seed"] if init_seed is None else init_seed
    torch.manual_seed(init_seed)
    rng = np.random.default_rng(config["seed"])
    config["model"]["view_code_width"] = 8
    model = WorldModel(**config["model"]).to(device)
    missing, extra = model.load_state_dict(saved["model"], strict=False)
    assert not extra and all(k.startswith(("view_memory.encoder.", "view_memory.decoder.")) for k in missing)
    memory = model.requires_grad_(False).view_memory
    memory.encoder.requires_grad_(True)
    memory.decoder.requires_grad_(True)
    # Include all maps that affected either the inherited weights or the codec in exclusions.
    train_seeds = list(range(50, 114))
    valid_seeds = list(range(501, 509))
    config["data"]["train_seeds"] = sorted(set(config["data"]["train_seeds"] + train_seeds))
    config["data"]["validation_seeds"] = sorted(set(config["data"]["validation_seeds"] + valid_seeds))
    shape = config["model"]["shape"]
    train = triplets(train_seeds, 512, shape, rng, device).flatten(0, 1)
    valid = triplets(valid_seeds, 64, shape, np.random.default_rng(config["seed"]+1), device).flatten(0, 1)
    optimizer = torch.optim.Adam([p for p in memory.parameters() if p.requires_grad], lr=0.003)

    def loss(images):
        return F.mse_loss(memory.decode_view(memory.encode_view(images)), images)

    history = []
    for step in range(1601):
        if step % 200 == 0:
            with torch.no_grad():
                history.append(dict(step=step, validation_mse=float(torch.stack([loss(x) for x in valid.split(32)]).mean())))
            print(history[-1], flush=True)
        if step < 1600:
            optimizer.zero_grad()
            loss(train[rng.integers(len(train), size=32)]).backward()
            optimizer.step()
    report = dict(seed=config["seed"], init_seed=init_seed, source=identity(base, saved["step"]), history=history,
                  training_maps=train_seeds, validation_maps=valid_seeds, train_images=len(train),
                  validation_images=len(valid), updates=1600, batch=32, device=str(device))
    torch.save(dict(schema=1, config=config, regime="view-codec", model=model.state_dict(), step=1600,
                    calibration=saved["calibration"], codec=report), output / "step-001600.pt")
    atomic_json(output / "codec.json", report)
