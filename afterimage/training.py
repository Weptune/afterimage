"""Reproducible update schedules, validation and checkpoint resume."""

from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from .data import LookReturnWindows, MixedSelectiveWindows, Windows
from .environment import REVEAL
from .model import WorldModel, sequence_losses


def read_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    groups = [config["data"][f"{split}_seeds"] for split in ("train", "validation")]
    groups.append(config["evaluation"]["test_seeds"])
    seeds = [seed for group in groups for seed in group]
    if not all(groups) or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Training, validation and test seed lists must be nonempty, unique and disjoint")
    t = config["training"]
    if any(t[key] < 1 for key in ("batch", "updates", "sequence", "checkpoint_every",
                                   "validate_every", "validation_batches")):
        raise ValueError("Batch, sequence, update and frequency settings must be positive")
    if config["data"]["steps"] < t["sequence"] or config["data"]["episodes_per_world"] < 1:
        raise ValueError("Episodes must contain at least one complete sequence")
    horizons = config["evaluation"]["horizons"]
    if horizons != sorted(set(horizons)) or not horizons or horizons[0] < 1:
        raise ValueError("Horizons must be positive, unique and sorted")
    return config


def select_device(name):
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use cpu, cuda or cuda:N")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Check setup or explicitly use --device cpu for smoke runs.")
        free, total = torch.cuda.mem_get_info(device)
        print(f"{torch.cuda.get_device_name(device)}: {free / 2**20:.0f} of {total / 2**20:.0f} MiB free")
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return device


def atomic_json(path, contents):
    path = Path(path)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(contents, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def checkpoint(path, device):
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    if snapshot["schema"] != 1:
        raise ValueError("Unsupported checkpoint format")
    model = WorldModel(**snapshot["config"]["model"])
    model.load_state_dict(snapshot["model"])
    return model.to(device).eval(), snapshot


def fit(config, directory, output, device, *, regime="sequence", resume=None, stop_after=None):
    if regime not in ("sequence", "reset", "feedforward"):
        raise ValueError(f"Unknown training regime {regime!r}")
    config = json.loads(json.dumps(config))
    if regime == "feedforward":
        config["model"]["kind"] = "feedforward"
    output = Path(output)
    marker = output / "training.json"
    if marker.exists() and resume is None:
        raise FileExistsError(f"Training directory exists. Use --resume or another directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if resume is not None and marker.exists() and Path(resume).resolve().parent != output.resolve():
        raise ValueError("Choose a new output directory when resuming a checkpoint from another run")
    settings = config["training"]
    protocol = settings.get("clip_protocol", "trajectory")
    if protocol not in ("trajectory", "look_return", "mixed_selective"):
        raise ValueError(f"Unknown clip protocol {protocol!r}")
    if protocol in ("look_return", "mixed_selective") and regime != "sequence":
        raise ValueError("Look-return / mixed-selective training requires the recurrent sequence regime")
    if protocol == "look_return":
        dataset_type = LookReturnWindows
    elif protocol == "mixed_selective":
        dataset_type = MixedSelectiveWindows
    else:
        dataset_type = Windows
    blind_steps = len(REVEAL) if protocol == "look_return" else int(settings.get("blind_steps", 0))
    recontact_steps = 0 if protocol == "look_return" else int(settings.get("recontact_steps", 0))
    redark_steps = 0 if protocol == "look_return" else int(settings.get("redark_steps", 0))
    corrupt_recontact_prob = float(settings.get("corrupt_recontact_prob", 0.0))
    partial_mismatch_prob = float(settings.get("partial_mismatch_prob", 0.0))
    train = dataset_type(directory, "train", settings["sequence"])
    validation = dataset_type(directory, "validation", settings["sequence"])
    if (train.manifest["shape"] != config["model"]["shape"] or train.manifest["data"] != config["data"]
            or train.manifest["seed"] != config["seed"]):
        raise ValueError("Dataset manifest does not match experiment configuration")
    manifest_hash = sha256((Path(directory) / "manifest.json").read_bytes()).hexdigest()
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    model = WorldModel(**config["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    amp = settings["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if amp else None
    sampling = np.random.default_rng(config["seed"] + 13)
    valid_rng = np.random.default_rng(config["seed"] + 17)
    valid_indices = [
        valid_rng.integers(len(validation), size=settings["batch"])
        for _ in range(settings["validation_batches"])
    ]
    training_steps = settings["updates"]
    finish = training_steps if stop_after is None else min(training_steps, stop_after)
    start, elapsed, history = 0, 0.0, []
    if resume is not None:
        _, snapshot = checkpoint(resume, "cpu")
        if (snapshot["config"] != config or snapshot["regime"] != regime
                or snapshot["manifest_sha256"] != manifest_hash or snapshot["runtime"]["amp"] != amp):
            raise ValueError("Resume requires matching data, configuration, regime and precision")
        model.load_state_dict(snapshot["model"])
        optimizer.load_state_dict(snapshot["optimizer"])
        if scaler is not None:
            scaler.load_state_dict(snapshot["scaler"])
        sampling.bit_generator.state = json.loads(snapshot["sampling"])
        torch.set_rng_state(snapshot["rng"])
        if device.type == "cuda" and snapshot["cuda_rng"] is not None:
            torch.cuda.set_rng_state(snapshot["cuda_rng"], device)
        start, elapsed, history = snapshot["step"], snapshot["elapsed_seconds"], snapshot["history"]
    if finish <= start and (resume is not None or finish < 1):
        raise ValueError(f"Run must advance beyond checkpoint step {start}")
    runtime = dict(torch=str(torch.__version__), python=platform.python_version(),
                   cuda=torch.version.cuda, device=str(device), amp=amp,
                   gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                   parameters=sum(p.numel() for p in model.parameters()))
    reset = regime == "reset"
    begun = perf_counter()

    def losses(dataset, indices, *, train_mode=False):
        frames, actions = dataset.batch(indices)
        frames = torch.as_tensor(frames, device=device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, enabled=amp, dtype=torch.float16):
            reconstruction, prediction = sequence_losses(
                model, frames, actions, reset=reset,
                blind_steps=blind_steps, recontact_steps=recontact_steps, redark_steps=redark_steps,
                corrupt_recontact_prob=(corrupt_recontact_prob if train_mode else 0.0),
                partial_mismatch_prob=(partial_mismatch_prob if train_mode else 0.0),
                train_conf_loss=train_mode,
            )
            total = settings["reconstruction"] * reconstruction + prediction
        return total, reconstruction, prediction

    @torch.inference_mode()
    def validate():
        model.eval()
        values = [tuple(float(value) for value in losses(validation, indices, train_mode=False)) for indices in valid_indices]
        model.train()
        return dict(zip(("loss", "reconstruction", "prediction"), np.mean(values, axis=0).tolist()))

    def save(step):
        path = output / f"step-{step:06d}.pt"
        snapshot = dict(
            schema=1, step=step, config=config, regime=regime, model=model.state_dict(),
            optimizer=optimizer.state_dict(), scaler=scaler.state_dict() if scaler is not None else None,
            sampling=json.dumps(sampling.bit_generator.state), rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            manifest_sha256=manifest_hash, runtime=runtime, history=history,
            elapsed_seconds=elapsed + perf_counter() - begun,
        )
        tmp = path.with_suffix(".pt.tmp")
        torch.save(snapshot, tmp)
        tmp.replace(path)
        atomic_json(marker, dict(config=config, regime=regime, latest=path.name, runtime=runtime,
                                manifest_sha256=manifest_hash, history=history))
        return path

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        if resume is None:
            history.append(dict(step=0, validation=validate()))
            save(0)
        for step in range(start + 1, finish + 1):
            tick = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            total, reconstruction, prediction = losses(train, sampling.integers(len(train), size=settings["batch"]), train_mode=True)
            if not torch.isfinite(total):
                raise RuntimeError(f"Non-finite loss at step {step}")
            if scaler is None:
                total.backward()
            else:
                scaler.scale(total).backward()
                scaler.unscale_(optimizer)
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip"])
            if scaler is None:
                optimizer.step()
            else:
                scaler.step(optimizer)
                scaler.update()
            values = (float(total.detach()), float(reconstruction.detach()), float(prediction.detach()))
            duration = perf_counter() - tick
            row = dict(step=step, loss=values[0], reconstruction=values[1], prediction=values[2],
                       gradient=float(gradient) if torch.isfinite(gradient) else None,
                       step_seconds=duration, transitions_per_second=settings["batch"] * settings["sequence"] / duration,
                       elapsed_seconds=elapsed + perf_counter() - begun,
                       peak_vram_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None)
            if step % settings["validate_every"] == 0 or step == finish:
                row["validation"] = validate()
                print(f"{regime} {step}/{finish} loss={values[0]:.4f} val={row['validation']['loss']:.4f}"
                      f" at {row['transitions_per_second']:.0f} transitions/s", flush=True)
            history.append(row)
            if step % settings["checkpoint_every"] == 0 or step == finish:
                latest = save(step)
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError("CUDA out of memory. Try a smaller batch, sequence length, model width, "
                           "or frame size in a new run. Resume from the last completed checkpoint "
                           "only with its original settings.") from exc
    return latest
