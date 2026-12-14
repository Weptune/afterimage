"""Reconcile two reports about random networks on the latch task.

The independent review found that one randomly initialized world model exposes the fault side
and recorder colour to ridge probes on single-frame latents (about 90%). latch_access.py found
near chance with learned MLP readers on three other random initializations. This script puts the
two readouts on the same features: the review's probe code (ridge on the event and clue latents,
train layouts 7,500,000+96, test 7,100,000+48) for the review's own random initialization
(torch seed 1729 before construction) and for the three latch_access initializations
(torch seeds 10,000-10,002), plus the trained checkpoint, and adds an MLP fitted with the
latch_access recipe on the same features.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from afterimage.door_world_model import build_model
from afterimage.latch_doors import CASES, Case, build, layout_range, libraries
from scripts.latch_forks import to_tensor


def state_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def make_batch(layout):
    examples = [build(layout, Case(i, i, 0, i), "send_left") for i in (0, 1)]
    parts, labels = [], []
    for case in CASES:
        after = case.occupant(0, True)
        source = np.full(layout.reveal + 1, case.lamp)
        source[layout.event:layout.event + 2] = case.fault_bay
        source[layout.clue:layout.clue + 2] = case.left_at_fault
        source[layout.reveal] = after
        parts.append(np.stack([examples[i].inputs[t] for t, i in enumerate(source)]))
        labels.append([case.fault_bay, int(np.argmax(layout.colors[case.left_at_fault])), int(np.argmax(layout.colors[after]))])
    return examples[0], np.stack(parts), np.array(labels)


@torch.inference_mode()
def features(model, ep, batch):
    layout, out = ep.layout, {}
    state = model.initial(to_tensor(batch[:, 0]))
    for t in range(layout.reveal + 1):
        if ep.visible[t]:
            state = model.condition(to_tensor(batch[:, t]), state)
            for name, when in (("event", layout.event), ("clue", layout.clue), ("final", layout.reveal)):
                if t == when:
                    out[name] = state.latent.numpy().astype(float)
        if t == layout.reveal:
            break
        state = model.transition(state, torch.full((len(batch),), int(ep.actions[t]), dtype=torch.long))
    return out


def ridge(x, y, n):
    z = (x - x[:n].mean(0)) / (x[:n].std(0) + 1e-8)
    t = np.eye(y.max() + 1)[y[:n]]
    coef = np.linalg.solve(z[:n].T @ z[:n] + np.eye(x.shape[1]), z[:n].T @ (t - t.mean(0)))
    return float(((z[n:] @ coef + t.mean(0)).argmax(1) == y[n:]).mean())


def mlp(x, y, n, seed=0, steps=3000):
    torch.manual_seed(seed)
    z = torch.tensor((x - x[:n].mean(0)) / (x[:n].std(0) + 1e-6), dtype=torch.float32)
    yy = torch.tensor(y)
    net = nn.Sequential(nn.Linear(x.shape[1], 128), nn.ReLU(), nn.Linear(128, int(y.max()) + 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(steps):
        idx = torch.randint(n, (128,))
        loss = nn.functional.cross_entropy(net(z[idx]), yy[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float((net(z[n:]).argmax(1) == yy[n:]).float().mean())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    train, test = libraries()
    nets = {}
    # The review's probe seeds 1729 and then builds TWO models, the trained one first; its random
    # network is the second construction. The first construction (used in this script's first
    # version and labelled "review_random_seed1729" there) is a different network.
    torch.manual_seed(1729)
    nets["seed1729_first_construction"] = build_model("tagged", 24).eval()
    nets["review_random_second_construction"] = build_model("tagged", 24).eval()
    for s in range(3):
        torch.manual_seed(10_000 + s)
        nets[f"access_random_{s}"] = build_model("tagged", 24).eval()
    trained = build_model("tagged", 24).eval()
    trained.load_state_dict(torch.load("runs/latch/s1729-tagged-c24/step-006000.pt", map_location="cpu", weights_only=True)["model"])
    nets["trained"] = trained
    layouts = layout_range(7_500_000, 96, train) + layout_range(7_100_000, 48, test)
    n = 96 * 16
    batches = [make_batch(l) for l in layouts]
    y = np.concatenate([b[2] for b in batches])
    res = {}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    hashes = {name: state_hash(m) for name, m in nets.items()}
    print(json.dumps(hashes), flush=True)
    for name, model in nets.items():
        if name != "trained":
            torch.save(model.state_dict(), a.out.parent / f"random_net_{name}.pt")
        feats = [features(model, ep, batch) for ep, batch, _ in batches]
        r = {}
        for key, col, label in (("event", 0, "fault"), ("clue", 1, "recorder"), ("final", 2, "left_colour")):
            x = np.concatenate([f[key] for f in feats])
            r[f"{label}/ridge"] = ridge(x, y[:, col], n)
            r[f"{label}/mlp"] = mlp(x, y[:, col], n)
            r[f"{label}/latent_scale"] = float(np.abs(x).mean())
        r["state_sha256_16"] = hashes[name]
        res[name] = r
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
