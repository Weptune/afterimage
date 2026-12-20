"""Matched B1.6 eight-layout repeat with one auxiliary exit-ranking loss."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import train_gate_b16 as b
from . import overfit_gate_b16 as original
from .build_gate_b16 import ROOT, digest, write_json
from .eval_gate_b15 import load_frozen, FrozenDINOVisualProbe

OUT = Path("runs/gate-b16-eight-ranked")
WEIGHT = 1.0


def exit_ranking(logits, targets):
    """Within each [geometry, shot] block compare equal commands, across rows."""
    if logits.numel() != targets.numel() or logits.numel() % 4:
        raise ValueError("Expected complete 2 x 2 blocks")
    score = logits.float().reshape(-1, 2, 2)
    y = targets.float().reshape_as(score)
    sign = y[:, 0] - y[:, 1]
    valid = sign.abs()
    margin = (score[:, 0] - score[:, 1]) * sign
    n = valid.sum()
    # Keep a connected, identically zero gradient on all-tie batches.
    return (valid * F.softplus(-margin)).sum() / n.clamp_min(1), n


def ranked_step(model, batch, mean_ref, dtype):
    # Keep the hash-locked original loss implementation. Capture its existing
    # head output, retaining gradients, with no second rollout or new params.
    outputs = []
    def capture(module, inputs, output):
        outputs.append(output["exit_logit"])
    handle = model.outcome_head.register_forward_hook(capture)
    try:
        loss, metrics = b.compute_group_step(model, batch, mean_ref, dtype)
    finally:
        handle.remove()
    if len(outputs) != 1:
        raise RuntimeError("Expected one outcome head call per batch")
    extra, count = exit_ranking(outputs[0], batch["y_exit"])
    return loss + WEIGHT * extra, metrics, extra.detach(), count


def run(out):
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(b.SEED)
    rng = np.random.default_rng(b.SEED)
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    control = original.OUT/"train.json"
    prior = json.loads(control.read_text())
    assert prior["code"] == digest(original.__file__)
    for name, h in prior["files"].items():
        if digest(Path(__file__).with_name(name)) != h:
            raise ValueError(name)
    assert prior["training"] == digest(ROOT/"train/manifest.json")
    assert prior["ids"] == original.IDS and prior["seed"] == b.SEED
    assert len(prior["history"]) == 40 and prior["history"][-1]["updates"] == 1160
    out.mkdir(parents=True, exist_ok=False)
    bank = b.read_training(ROOT/"train")
    data = [bank[k] for k in original.IDS]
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
    log = {k:prior[k] for k in ("training","seed","name","probe","files","warmup_transitions","ids","code")}
    log.update(history=[], device=torch.cuda.get_device_name(), dtype=str(dtype),
               params=sum(p.numel() for p in model.parameters()), control=digest(control),
               rank_code=digest(Path(__file__)), rank_weight=WEIGHT)
    for key in ("device", "params", "dtype"):
        assert log[key] == prior[key]
    write_json(out/"train.json", log)
    print(log, flush=True)
    model.train()
    b.warmup(model, main, data, rng, dev, dtype)
    queues = {}
    counts = np.zeros((2, len(data), 2, 11), dtype=int)
    for epoch, expected in enumerate(prior["history"], 1):
        if epoch == 21:
            for group, lr in zip(opt.param_groups, (1e-4, 3e-5)):
                group["initial_lr"] = group["lr"] = lr
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-5)
        rec = dict(epoch=epoch, updates=epoch*29, lr=[p["lr"] for p in opt.param_groups])
        assert all(expected[k] == v for k,v in rec.items())
        loss_sum = z_sum = correct = 0
        rank_sum = pairs = active = 0
        for i, (imagined, blocks) in enumerate(original.batches(data, rng, epoch, queues)):
            for k, p, shots in blocks:
                counts[int(not imagined), k, p, shots] += 1
            batch = b.collate(data, imagined, blocks, dev)
            opt.zero_grad(set_to_none=True)
            loss, metrics, extra, n = ranked_step(model, batch, (i+epoch)%2 == 1, dtype)
            loss.backward()
            if i%2 == 0:
                ref = b.reference_loss(model, data[rng.integers(len(data))], rng.integers(2), dev, dtype)
                ref.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            loss_sum += metrics["loss"]
            z_sum += metrics["z_mse"]
            correct += metrics["col_ok"]
            count = int(n.item())
            rank_sum += extra.item() * count
            pairs += count
            active += int(count > 0)
        schedule.step()
        assert counts.sum()*2 == epoch*304
        rec.update(loss=loss_sum/152, z_mse=z_sum/152, online_contact=correct/304,
                   exposure=[[int(x.min()), int(x.max())] for x in counts],
                   rank_loss_per_pair=rank_sum/max(pairs,1), comparisons=pairs, active_batches=active)
        assert rec["exposure"] == expected["exposure"]
        if epoch in original.CHECKS:
            control_path = original.OUT/f"epoch_{epoch:02d}.npz"
            assert digest(control_path) == expected["predictions"]
            with np.load(control_path) as f:
                np.testing.assert_array_equal(f["counts"], counts)
            values, rec["exact"] = original.exact(model, probe, data, dev)
            path = out/f"epoch_{epoch:02d}.pt"
            torch.save(dict(model_name=b.NAME, seed=b.SEED, epoch=epoch, state_dict=model.state_dict()), path)
            np.savez_compressed(path.with_suffix(".npz"), **values, counts=counts)
            rec.update(sha256=digest(path), predictions=digest(path.with_suffix(".npz")))
        rec["seconds"] = round(time.monotonic()-start, 2)
        log["history"].append(rec)
        write_json(out/"train.json", log)
        print(epoch, rec["seconds"], "s", "rank", round(rec["rank_loss_per_pair"],4),
              "pairs", pairs, rec.get("exact",""), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    run(p.parse_args().out)
