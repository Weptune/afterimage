"""Paired suite training. Does not read goals or the transfer probe."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .build_cascade import digest
from .build_suite import ROOT, Observations, archive
from .suite_worlds import SOURCE
from .transfer_models import KINDS, OUT, SEEDS, TransferNet, loss_for, predict, training_data

UPDATES = 3200
PER_WORLD = 32
LR = .0025


def sources():
    return {k: digest(Path(__file__).with_name(k+".py")) for k in
            ("train_transfer", "transfer_models", "build_suite", "suite_worlds", "suite_tasks", "score_suite")}


def fit(kind, seed, data):
    torch.manual_seed(seed)
    model = TransferNet(kind).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=True)
    per_world = len(data[0])*data[4].size(1)//len(SOURCE)
    rng = torch.Generator(device="cuda").manual_seed(10000+seed)
    samples = torch.randint(per_world, (UPDATES, len(SOURCE), PER_WORLD), device="cuda", generator=rng)
    samples += torch.arange(len(SOURCE), device="cuda")[None, :, None]*per_world
    samples = samples.flatten(1)
    ids = samples[0].clone()

    def backward():
        opt.zero_grad(set_to_none=True)
        loss = loss_for(model, data, ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        return loss

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = backward()
    record = []
    for step in range(UPDATES):
        ids.copy_(samples[step])
        graph.replay()
        opt.param_groups[0]["lr"] = .0001+(LR-.0001)*(.5+.5*math.cos(math.pi*step/UPDATES))
        opt.step()
        if step == 0 or (step+1) % 400 == 0:
            record.append([step+1, loss.item()])
            if not math.isfinite(record[-1][1]):
                raise RuntimeError("Nonfinite loss")
    return model.eval(), record


def load(out, kind, seed, device="cuda"):
    model = TransferNet(kind).to(device)
    model.load_state_dict(torch.load(out/f"{kind}_{seed}.pt", weights_only=True, map_location=device))
    return model.eval()


def train(out):
    if (out/"locked.json").exists():
        raise FileExistsError("Use a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads((ROOT/"manifest.json").read_text())
    for name, sha in manifest["source"].items():
        if digest(Path(__file__).with_name(name+".py")) != sha:
            raise ValueError("Source data generator changed")
    protocol = dict(seeds=list(SEEDS), train=list(SOURCE), steps=UPDATES, per_world=PER_WORLD,
                    lr=LR, sources=sources(), data=digest(ROOT/"manifest.json"),
                    model_selection="fixed last step", test_per_world=256,
                    primary="new_world/new_goal", endpoint="macro utility difference, rollout minus direct",
                    device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    plan = out/"protocol.json"
    if plan.exists() and json.loads(plan.read_text()) != protocol:
        raise ValueError("Different protocol in output directory")
    plan.write_text(json.dumps(protocol, indent=2))
    data = training_data("cuda")
    print("Training families", len(data[0]), "paths", data[4].shape[:2], flush=True)
    dev = []
    for w in SOURCE:
        with np.load(archive(ROOT/"dev"/w, "truth")) as f:
            dev.append((Observations(ROOT/"dev"/w), f["paths"][:, :, :, 0, :2]))
    results = {k: [] for k in KINDS}
    for seed in SEEDS:
        for k in KINDS:
            start = time.perf_counter()
            path = out/f"{k}_{seed}.pt"
            log = path.with_suffix(".json")
            if not log.exists():
                model, history = fit(k, seed, data)
                torch.save(model.state_dict(), path)
                reloaded = load(out, k, seed)
                dev_err = {}
                for w, (obs, truth) in zip(SOURCE, dev):
                    pred = predict(model, obs)
                    np.testing.assert_array_equal(pred, predict(reloaded, obs))
                    dev_err[w] = float(np.linalg.norm(pred[:, :, :, 0, :2]-truth, axis=-1).mean())
                stats = dict(loss=history, seconds=time.perf_counter()-start, sha256=digest(path),
                             params=sum(p.numel() for p in model.parameters()), dev_center_m=dev_err)
                log.write_text(json.dumps(stats, indent=2))
            stats = json.loads(log.read_text())
            if digest(path) != stats["sha256"]:
                raise ValueError("Checkpoint changed")
            results[k].append(stats)
            print(seed, k, "loss", stats["loss"][0][1], "->", stats["loss"][-1][1],
                  "dev center m", round(np.mean(list(stats["dev_center_m"].values())),5),
                  "sec", round(stats["seconds"], 1), flush=True)
    if sources() != protocol["sources"]:
        raise ValueError("Sources changed during the run")
    (out/"locked.json").write_text(json.dumps(dict(protocol=protocol, results=results), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    train(parser.parse_args().out)
