"""Inference only. Load cached weights locally and forecast every shot before scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .build_gate_b15 import DEFAULT_ROOT, PROTOCOL, digest, write_json
from .models_gate_b1 import (ALL_MODEL_SPECS, ActionOnlyBaseline, AfterimageWorldModel,
                             FrozenDINOVisualProbe)

MODES = ("imagined", "observed")
CHECKPOINTS = Path("runs/gate-b1/ckpts")
MODELS = ("action_only_gru", "persistent_mem", "dense_mem", "strict_mem", "active_only_mem",
          "persistent_nomem", "dense_nomem")
FIELDS = ("exit", "contact", "x", "y", "probe_exit", "probe_contact")


def read_inputs(root):
    manifest = json.loads((root / "dataset.json").read_text())
    if manifest["protocol"] != PROTOCOL:
        raise ValueError("Wrong data version")
    inputs = []
    for filename, expected in sorted(manifest["files"].items()):
        if not filename.startswith("family_"):
            continue
        if digest(root / filename) != expected:
            raise ValueError(filename)
        with np.load(root / filename) as data:
            inputs.append(dict(data))
    return inputs


def encode(inputs, device, paths):
    hub = Path(torch.hub.get_dir())
    weights = hub / "checkpoints/dinov2_vits14_pretrain.pth"
    paths[weights.name] = digest(weights)
    encoder = torch.hub.load(str(hub / "facebookresearch_dinov2_main"), "dinov2_vits14",
                             source="local", pretrained=False)
    encoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    encoder.eval().to(device)
    mean = torch.tensor([.485, .456, .406], device=device)
    std = torch.tensor([.229, .224, .225], device=device)
    images = np.concatenate([f["rgb"].reshape(-1, 196, 196, 3) for f in inputs])
    # Independent per-frame features. The imagined model receives only frame zero.
    encoded = []
    for block in torch.from_numpy(images).split(64):
        batch = ((block.to(device).float()/255 - mean)/std).permute(0, 3, 1, 2)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            encoded.append(encoder.forward_features(batch)["x_norm_patchtokens"].half().cpu())
    return torch.cat(encoded).view(len(inputs), 4, 7, 196, 384)


def load_frozen(module, filename, device, hashes):
    path = CHECKPOINTS / filename
    hashes[filename] = digest(path)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    module.load_state_dict(weights.get("state_dict", weights))
    return module.to(device).eval()


def evaluate_family(model, probe, family, features, mode, device, intervention="none"):
    """Each of the four contexts owns a reference. Never mix two observation histories."""
    n = len(family["menu"])
    home = torch.as_tensor(family["home"], device=device).expand(4, -1)
    first = torch.as_tensor(family["first"], device=device).repeat(2, 1, 1)
    menu = torch.as_tensor(family["menu"], device=device).repeat(4, 1, 1)
    h = home.repeat_interleave(n, 0)
    if isinstance(model, ActionOnlyBaseline):
        actions = torch.cat([first.repeat_interleave(n, 0), menu], dim=1)
        pred = model(actions, h)
        p = None
    else:
        t = 0 if mode == "imagined" else 6
        z = features[:, :t+1].to(device).float()
        history = torch.cat((home[:, None], first[:, :t]), dim=1)
        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            mem = model.observe_prefix(z, history)
            actions = torch.cat([first[:, t:].repeat_interleave(n, 0), menu], dim=1)
            result = model.rollout_counterfactual(
                z[:, -1].repeat_interleave(n, 0),
                None if mem is None else mem.repeat_interleave(n, 0),
                actions, history[:, -1].repeat_interleave(n, 0),
                ref_actions=home[:, None].expand(4, actions.shape[1], 2), n_groups=4,
                cut_step=actions.shape[1]-7, intervention=intervention)
            pred = result["outcomes"]
            p = probe(result["z_final"].float())

    def scores(d):
        return [torch.sigmoid(d[key].float()) for key in ("exit_logit", "collision_logit")]

    values = scores(pred) + list(pred["exit_rel_xy"].float().unbind(-1))
    if p is not None:
        values.extend(scores(p))
    out = torch.stack(values, dim=-1).cpu().numpy().reshape(4, n, -1)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite prediction")
    return out


@torch.inference_mode()
def run(root, names, device, erase):
    torch.set_num_threads(3)
    torch.manual_seed(1729)
    inputs = read_inputs(root)
    hashes = {}
    directory = root / "predictions"
    directory.mkdir(exist_ok=True)
    start = time.perf_counter()
    z = encode(inputs, device, hashes)
    probe = load_frozen(FrozenDINOVisualProbe(), "frozen_visual_probe.pt", device, hashes)
    print("Encoder and probe ready", round(time.perf_counter()-start, 2), flush=True)
    for name in names:
        model_hashes = hashes.copy()
        if name == "action_only_gru":
            m = load_frozen(ActionOnlyBaseline(), name+".pt", device, model_hashes)
        else:
            m = load_frozen(AfterimageWorldModel(ALL_MODEL_SPECS[name]), name+"_s1729.pt",
                            device, model_hashes)
        interventions = ["none"]
        if erase and name == "persistent_mem":
            interventions.append("erase_mem")
        for iv in interventions:
            tag = name if iv == "none" else name+"_erased"
            output = directory / (tag + ".npz")
            if output.exists():
                raise FileExistsError(output)
            results, durations = {}, {}
            for mode in MODES:
                if name == "action_only_gru" and mode == "observed":
                    results[mode] = results["imagined"]
                    continue
                start = time.perf_counter()
                results[mode] = np.stack([evaluate_family(m, probe, f, zz, mode, device, iv)
                                          for f, zz in zip(inputs, z)])
                durations[mode] = round(time.perf_counter()-start, 3)
                print(tag, mode, durations[mode], flush=True)
            np.savez_compressed(output, **results)
            write_json(output.with_suffix(".json"), dict(
                fields=FIELDS[:results["imagined"].shape[-1]], weights=model_hashes,
                dataset=digest(root/"dataset.json"), sha256=digest(output), seconds=durations,
                device=torch.cuda.get_device_name() if device.type == "cuda" else str(device),
                torch_version=torch.__version__, intervention=iv))
        del m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--erase", action="store_true", help="Additionally erase private slots before the second shot")
    args = parser.parse_args()
    run(args.root, args.models, torch.device("cuda" if torch.cuda.is_available() else "cpu"), args.erase)
