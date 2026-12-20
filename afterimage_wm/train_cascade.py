"""Fit paired models on train3 only. Freeze selection using dev3 before testing."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .build_cascade import ROOT, digest
from .cascade_models import (KINDS, OUT, SEEDS, Predictor, coordinates, dataset,
                             features, loss_for, predict, tensor, verify)
from .score_cascade import evaluate

STEPS = 2400
BATCH = 1024
LR = .003


def source():
    return {k: digest(Path(__file__).with_name(k+".py")) for k in
            ("cascade_models", "train_cascade", "score_cascade", "cascade", "build_cascade")}


def fit(kind, seed, data, device):
    torch.manual_seed(seed)
    model = Predictor(kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=True)
    rng = torch.Generator(device=device).manual_seed(seed+10000)
    rows = torch.randint(len(data[0]), (STEPS, BATCH), device=device, generator=rng)
    idx = rows[0].clone()

    def backward():
        opt.zero_grad(set_to_none=True)
        loss = loss_for(model, tuple(a.index_select(0, idx) for a in data))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        return loss

    # Only capture the forward/backward pass. The optimizer and sampler stay eager.
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            backward()
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        loss = backward()
    record = []
    for step in range(STEPS):
        idx.copy_(rows[step])
        graph.replay()
        opt.param_groups[0]["lr"] = .00015 + (LR-.00015)*(.5+.5*math.cos(math.pi*step/STEPS))
        opt.step()
        if step in (0, 99, 599, 1199, STEPS-1):
            record.append([step+1, loss.item()])
            if not math.isfinite(record[-1][1]):
                raise RuntimeError("Non-finite loss")
    return model.eval(), record


def train(out):
    if (out/"locked.json").exists():
        raise FileExistsError("Use a new output directory for another experiment")
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = dataset(ROOT/"train3", device)
    dev = ROOT/"dev3"
    x, g = [tensor(arr, device) for arr in features(*coordinates(dev))]
    verify(dev, ["truth.npz"])
    with np.load(dev/"truth.npz") as f:
        truth = f["success"]
    config = dict(seeds=SEEDS, steps=STEPS, batch=BATCH, lr=LR, train="train3",
                  select="dev3", seed_metric="mean robust success", families=512,
                  gate=dict(gain=.03, positive_seeds=4, lower_ci_above=0),
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  files=source(), dataset=digest(ROOT/"manifest.json"))
    config_path = out/"protocol.json"
    if config_path.exists() and json.loads(config_path.read_text()) != json.loads(json.dumps(config)):
        raise ValueError("Protocol changed")
    config_path.write_text(json.dumps(config, indent=2))
    print("Training", len(data[0]), "executions with two goals each", flush=True)
    records = {k: [] for k in KINDS}
    for seed in SEEDS:
        for k in KINDS:
            stamp = time.perf_counter()
            path = out/f"{k}_{seed}.pt"
            log = path.with_suffix(".json")
            if not log.exists():
                model, history = fit(k, seed, data, device)
                prediction = predict(model, x, g)
                torch.save(model.state_dict(), path)
                reload = Predictor(k).to(device)
                reload.load_state_dict(torch.load(path, weights_only=True, map_location=device))
                np.testing.assert_array_equal(prediction, predict(reload.eval(), x, g))
                stats = dict(loss=history, dev=evaluate(truth, prediction)[0],
                             params=sum(p.numel() for p in model.parameters()), sha256=digest(path),
                             seconds=time.perf_counter()-stamp)
                log.write_text(json.dumps(stats, indent=2))
            info = json.loads(log.read_text())
            if digest(path) != info["sha256"]:
                raise ValueError("Changed checkpoint")
            records[k].append(info)
            print(seed, k, "loss", info["loss"][0][1], "->", info["loss"][-1][1],
                  "dev", round(info["dev"]["success"], 5), "sec", round(info["seconds"], 2),
                  flush=True)
    means = {k: float(np.mean([s["dev"]["success"] for s in records[k]])) for k in KINDS}
    comparator = max(("utility", "parallel"), key=means.get)
    if config["files"] != source():
        raise ValueError("Sources changed during training")
    print("Dev means", means, "direct comparator", comparator)
    (out/"locked.json").write_text(json.dumps(dict(config=config, runs=records,
        dev_means=means, comparator=comparator), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT, type=Path)
    train(parser.parse_args().out)
