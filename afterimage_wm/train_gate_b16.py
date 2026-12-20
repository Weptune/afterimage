"""B1.6 data-only pilot. Reuse B1 model, initial probe, loss and update budget."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .build_gate_b16 import ROOT, digest, write_json
from .data_gate_b16 import manifest_at
from .train_gate_b1 import ALL_MODEL_SPECS, CKPT_DIR, AfterimageWorldModel, compute_group_step

PILOT = Path("runs/gate-b16-pilot")
NAME = "persistent_mem"
SEED = 1729
EPOCHS = 20
WARM_STEPS = 5772  # number of transitions in the original 304 training trajectories


def read_training(base):
    meta = manifest_at(base)
    if base.name != "train" or len(meta["families"]) != 64:
        raise ValueError("Expected B1.6 training set")
    cache = json.loads((base/"features/index.json").read_text())
    if cache["dataset_sha256"] != digest(base/"manifest.json"):
        raise ValueError("Stale feature cache")
    data = []
    for i, family in enumerate(meta["families"]):
        frames = base/f"frames_{i:03d}.npz"
        truth = base/f"truth_{i:03d}.npz"
        z = base/f"features/z_{i:03d}.npy"
        for p, hashes in ((frames, meta["sha256"]), (truth, meta["sha256"]), (z, cache["hashes"])):
            if digest(p) != hashes[p.name]:
                raise ValueError(p)
        with np.load(frames) as f, np.load(truth) as g:
            data.append(dict(delay=family["delay"], z=torch.from_numpy(np.load(z, mmap_mode="c")),
                             labels=g["labels"].astype(np.float32), ids=f["frame_ids"],
                             refs=f["ref_ids"], home=f["home"], first=f["first"], menu=f["menu"]))
    return data


def schedule(data, rng, epoch):
    """One block = two starts x same push x same two shots. Never split a block."""
    batches = []
    for imagined in (True, False):
        for i, delay in enumerate((4, 6, 8, 10)):
            # Rotate the uneven allocation over delays. Both pushes of every
            # sampled layout participate, possibly in separate optimizer steps.
            j = (i + epoch) % 4
            count = 6 if imagined else (4 if j < 2 else 3)
            families = [k for k, d in enumerate(data) if d["delay"] == delay]
            blocks = []
            for k in rng.choice(families, count, replace=False):
                y = data[k]["labels"][..., 1]
                shots = rng.choice(y.shape[1], 2, replace=False)
                # Prefer informative comparisons half the time. Never drop
                # all-negative families and never choose by validation labels.
                if rng.random() < .5 and y.any():
                    shots[0] = rng.choice(np.flatnonzero(y.any(axis=0)))
                    shots[1] = rng.choice(np.delete(np.arange(y.shape[1]), shots[0]))
                blocks.extend([(int(k), p, shots) for p in (0, 1)])
            rng.shuffle(blocks)
            n = (5 if j < 2 else 4) if imagined else (3 if j < 3 else 2)
            for idx in np.array_split(np.arange(len(blocks)), n):
                batches.append((imagined, [blocks[t] for t in idx]))
    rng.shuffle(batches)
    assert len(batches) == 29 and sum(len(b) for _, b in batches) == 76
    return batches


def collate(data, imagined, blocks, device):
    zs, actions, homes, labels = [], [], [], []
    delay = data[blocks[0][0]]["delay"]
    for k, push, shots in blocks:
        d = data[k]
        assert d["delay"] == delay
        for root in (push, push+2):
            ids = d["ids"][root, shots]
            assert np.array_equal(ids[0, :7+delay], ids[1, :7+delay])
            zs.append(d["z"][ids])
            actions.append(np.concatenate((np.tile(d["first"][push], (2, 1, 1)), d["menu"][shots]), 1))
            homes.extend([d["home"]]*2)
            labels.append(d["labels"][root, shots])
    y = torch.as_tensor(np.concatenate(labels), device=device)
    return dict(n_groups=len(zs), delay=delay, kind="t2_fork" if imagined else "t1_matched_action",
                z=torch.cat(zs).to(device).float(), homes=torch.as_tensor(np.array(homes), device=device),
                acts=torch.as_tensor(np.concatenate(actions), device=device), arch_mask=None,
                y_col=y[:, 0], y_exit=y[:, 1], y_xy=y[:, 2:4])


def warmup(model, params, data, rng, device, dtype):
    opt = torch.optim.AdamW(params, lr=8e-4, weight_decay=1e-2)
    transitions = []
    for k, d in enumerate(data):
        for r, rows in enumerate(d["ids"]):
            for shot, ids in enumerate(rows):
                a = np.vstack((d["home"], d["first"][r % 2], d["menu"][shot]))
                transitions.extend((k, ids[t], ids[t+1], a[t], a[t+1]) for t in range(len(ids)-1))
    for ep in range(4):
        order = rng.choice(len(transitions), WARM_STEPS, replace=False)
        losses = []
        for i in range(0, len(order), 64):
            items = [transitions[j] for j in order[i:i+64]]
            x = torch.stack([data[k]["z"][s] for k, s, *_ in items]).to(device).float()
            y = torch.stack([data[k]["z"][e] for k, _, e, *_ in items]).to(device).float()
            a = torch.as_tensor(np.array([row[3:] for row in items]), device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                m = model.init_obs_memory(len(items), device)
                pred, *_ = model._dense_step(x, a[:, 1], a[:, 0], m, save_kv=False, return_telemetry=False)
                motion = (y-x).square().mean(-1)
                weights = 1 + 3*(motion/(motion.mean(-1, keepdim=True)+1e-4)).clamp(max=5)
                loss = ((pred-y).square().mean(-1)*weights).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        print("warmup", ep+1, np.mean(losses), flush=True)


def reference_loss(model, d, root, device, dtype):
    z = d["z"][d["refs"][root]].to(device).float()[None]
    home = torch.as_tensor(d["home"], device=device)[None]
    with torch.autocast("cuda", dtype=dtype):
        m = model.observe_prefix(z[:, :1], home[:, None])
        x = z[:, 0]
        preds = []
        for _ in range(z.shape[1]-1):
            x, m, *_ = model._dense_step(x, home, home, m, save_kv=False, return_telemetry=False)
            preds.append(x)
        return .5*F.mse_loss(torch.stack(preds, 1), z[:, 1:])


def run(out):
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    out.mkdir(parents=True, exist_ok=False)
    data = read_training(ROOT/"train")
    model = AfterimageWorldModel(ALL_MODEL_SPECS[NAME]).to(device)
    probe = CKPT_DIR/"frozen_visual_probe.pt"
    head = torch.load(probe, map_location=device, weights_only=True)
    model.outcome_head.load_state_dict({k[5:]: v for k, v in head.items() if k.startswith("head.")})
    main = [p for k, p in model.named_parameters() if not k.startswith("outcome_head.")]
    opt = torch.optim.AdamW([dict(params=main, lr=5e-4, weight_decay=1e-2),
                             dict(params=model.outcome_head.parameters(), lr=5e-5, weight_decay=1e-3)])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=3e-5)
    history = []
    log = dict(seed=SEED, name=NAME, dtype=str(dtype), device=torch.cuda.get_device_name(),
               params=sum(p.numel() for p in model.parameters()), warmup_transitions=4*WARM_STEPS,
               probe=digest(probe), training=digest(ROOT/"train/manifest.json"),
               files={p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("models_gate_b1.py"),
                      Path(__file__).with_name("train_gate_b1.py"))}, history=history)
    print(log, flush=True)
    model.train()
    warmup(model, main, data, rng, device, dtype)
    seen = set()
    for ep in range(1, EPOCHS+1):
        totals = dict(loss=0., col_ok=0, n_pairs=0, pair_both=0, z_mse=0.)
        positives = 0
        for i, (imagined, blocks) in enumerate(schedule(data, rng, ep)):
            batch = collate(data, imagined, blocks, device)
            seen.update((k, r, int(s)) for k, p, shots in blocks for r in (p, p+2) for s in shots)
            positives += int(batch["y_exit"].sum())
            opt.zero_grad(set_to_none=True)
            loss, metrics = compute_group_step(model, batch, (i+ep)%2 == 1, dtype)
            loss.backward()
            if i % 2 == 0:
                ref = reference_loss(model, data[rng.integers(len(data))], rng.integers(2), device, dtype)
                ref.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            for key in totals:
                totals[key] += metrics[key]
            if i == 0 and ep == 1:
                print("First update", metrics, flush=True)
        sched.step()
        assert totals["n_pairs"] == 152
        rec = dict(epoch=ep, updates=ep*29, examples=ep*304, unique_trajectories=len(seen),
                   exits=positives, loss=totals["loss"]/152, z_mse=totals["z_mse"]/152,
                   contact_accuracy=totals["col_ok"]/304, elapsed_s=round(time.monotonic()-start, 2))
        if ep % 2 == 0 or ep == 1:
            path = out/f"epoch_{ep:02d}.pt"
            torch.save(dict(model_name=NAME, seed=SEED, epoch=ep, state_dict=model.state_dict()), path)
            rec["sha256"] = digest(path)
        history.append(rec)
        write_json(out/"train.json", log)
        print(rec, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PILOT)
    run(parser.parse_args().out)
