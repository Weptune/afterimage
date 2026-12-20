"""B1.6 eight-layout fit test. Train on the chosen layouts only, including warmup."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import train_gate_b16 as b
from .eval_gate_b15 import MODES, evaluate_family, load_frozen, FrozenDINOVisualProbe
from .score_gate_b16 import binary
from .build_gate_b16 import ROOT, digest, write_json


OUT = Path("runs/gate-b16-eight")
# First by index within each preassigned delay and reach cell. Two per delay.
IDS = [8, 3, 1, 4, 7, 12, 9, 0]
CHECKS = (5, 10, 15, 20, 25, 30, 35, 40)


def batches(data, rng, epoch, queues):
    """Preserve the pilot's step and mode counts. Cycle through every aim."""
    result = []
    for imagined in (True, False):
        for i, delay in enumerate((4, 6, 8, 10)):
            j = (i+epoch) % 4
            count = 6 if imagined else (4 if j < 2 else 3)
            families = [k for k, d in enumerate(data) if d["delay"] == delay]
            assert len(families) == 2
            blocks = []
            # Rotate the odd observed allocation across the two families.
            for t in range(count):
                k = families[(t + epoch) % 2]
                queue = queues.setdefault((imagined, k), [])
                if len(queue) < 2:
                    order = rng.permutation(11).tolist()
                    if queue and queue[0] == order[0]:
                        order[0], order[1] = order[1], order[0]
                    queue.extend(order)
                shots = np.asarray(queue[:2])
                del queue[:2]
                blocks.extend((k, push, shots) for push in (0, 1))
            rng.shuffle(blocks)
            n = (5 if j < 2 else 4) if imagined else (3 if j < 3 else 2)
            for idx in np.array_split(np.arange(len(blocks)), n):
                result.append((imagined, [blocks[t] for t in idx]))
    rng.shuffle(result)
    assert len(result) == 29
    return result


@torch.inference_mode()
def exact(model, probe, data, device):
    """Use the unmodified home-reference planner on all training commands."""
    model.eval()
    values, report = {}, {}
    labels = np.stack([d["labels"] for d in data])
    hit, exited = labels[..., 0].astype(bool), labels[..., 1].astype(bool)
    for mode in MODES:
        predictions = []
        for d in data:
            z = d["z"][d["ids"][:, 0, :7]]
            inputs = {k: d[k] for k in ("home", "first", "menu")}
            predictions.append(evaluate_family(model, probe, inputs, z, mode, device))
        p = values[mode] = np.stack(predictions)
        picks = np.argmax(p[..., 0], axis=-1)
        success = np.take_along_axis(exited, picks[..., None], axis=-1).mean()
        report[mode] = dict(contact=binary(p[..., 1], hit)["balanced"],
                            exit=binary(p[..., 0], exited)["balanced"],
                            solved_fraction=float(success / exited.any(-1).mean()))
    model.train()
    return values, report


def train(out):
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(b.SEED)
    rng = np.random.default_rng(b.SEED)
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    prior = json.loads((b.PILOT/"train.json").read_text())
    for name, h in prior["files"].items():
        if digest(Path(__file__).with_name(name)) != h:
            raise ValueError(name)
    base = ROOT/"train"
    assert prior["training"] == digest(base/"manifest.json")
    out.mkdir(parents=True, exist_ok=False)
    # The original cache reader verifies the full training split. Restrict
    # before any optimizer, transition, reference or batch sampling.
    bank = b.read_training(base)
    data = [bank[k] for k in IDS]
    del bank
    model = b.AfterimageWorldModel(b.ALL_MODEL_SPECS[b.NAME]).to(dev)
    hashes = {}
    probe = load_frozen(FrozenDINOVisualProbe(), "frozen_visual_probe.pt", dev, hashes)
    assert hashes["frozen_visual_probe.pt"] == prior["probe"]
    model.outcome_head.load_state_dict(probe.head.state_dict())
    main = [p for n, p in model.named_parameters() if not n.startswith("outcome_head.")]
    opt = torch.optim.AdamW([dict(params=main, lr=5e-4, weight_decay=1e-2),
                             dict(params=model.outcome_head.parameters(), lr=5e-5, weight_decay=1e-3)])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=3e-5)
    log = {k:prior[k] for k in ("training","seed","name","probe","files","warmup_transitions")}
    log.update(ids=IDS, history=[], device=torch.cuda.get_device_name(), dtype=str(dtype),
               params=sum(p.numel() for p in model.parameters()), code=digest(Path(__file__)))
    assert log["params"] == prior["params"] and log["dtype"] == prior["dtype"]
    write_json(out/"train.json", log)
    print(log, flush=True)
    model.train()
    b.warmup(model, main, data, rng, dev, dtype)
    queues = {}
    counts = np.zeros((2, len(data), 2, 11), dtype=int)
    for epoch in range(1, 41):
        if epoch == 21:
            # Retain Adam state. Give the trunk a smaller second cosine cycle,
            # keeping the head at the end-of-pilot learning rate.
            for group, lr in zip(opt.param_groups, (1e-4, 3e-5)):
                group["initial_lr"] = group["lr"] = lr
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)
        rec = dict(epoch=epoch, updates=epoch*29, lr=[p["lr"] for p in opt.param_groups])
        loss_sum = z_sum = correct = 0
        for i, (imagined, blocks) in enumerate(batches(data, rng, epoch, queues)):
            for k, p, shots in blocks:
                counts[int(not imagined), k, p, shots] += 1
            batch = b.collate(data, imagined, blocks, dev)
            opt.zero_grad(set_to_none=True)
            loss, metrics = b.compute_group_step(model, batch, (i+epoch)%2 == 1, dtype)
            loss.backward()
            if i%2 == 0:
                ref = b.reference_loss(model, data[rng.integers(len(data))], rng.integers(2), dev, dtype)
                ref.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            loss_sum += metrics["loss"]
            z_sum += metrics["z_mse"]
            correct += metrics["col_ok"]
        schedule.step()
        assert counts.sum()*2 == epoch*304
        rec.update(loss=loss_sum/152, z_mse=z_sum/152, online_contact=correct/304,
                   exposure=[[int(x.min()), int(x.max())] for x in counts])
        stop = False
        if epoch in CHECKS:
            values, rec["exact"] = exact(model, probe, data, dev)
            path = out/f"epoch_{epoch:02d}.pt"
            torch.save(dict(model_name=b.NAME, seed=b.SEED, epoch=epoch, state_dict=model.state_dict()), path)
            np.savez_compressed(path.with_suffix(".npz"), **values, counts=counts)
            rec.update(sha256=digest(path), predictions=digest(path.with_suffix(".npz")))
            # Decide on extension using only training scores at the fixed boundary.
            stop = epoch == 20 and all(min(row.values()) >= .90 for row in rec["exact"].values())
        rec["seconds"] = round(time.monotonic()-start, 2)
        log["history"].append(rec)
        write_json(out/"train.json", log)
        print(rec, flush=True)
        if stop:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    train(parser.parse_args().out)
