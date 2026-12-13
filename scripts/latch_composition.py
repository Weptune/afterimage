"""Is the latch failure about retrieval, composition, or the training signal?

The safe bay is fault side XOR [recorder sign == current left sign]. Every component is balanced
and independent, so no single fact, and no pair of them, predicts the label. A learner that must
find the relevant moments in its history from the decision label alone receives no first-order
signal about which moment matters. This script tests that explanation on the frozen trained
latch model's cached state (same layouts, splits and reader family as latch_access.py):

  history            attention pooling over all stored tokens, trained on the safe bay only
  history_long       the same, ten times as many updates
  history_aux        the same reader, trained jointly on the safe bay and the three component
                     facts (fault side, recorder colour, current left colour): decomposed
                     supervision gives each moment its own gradient
  aligned            MLP on the three correct latents (privileged timing), safe bay only
  symbolic           MLP on perfect one-hot events (fault side, recorder colour, left colour)
  symbolic_noisy     the same one-hots plus 200 dimensions of Gaussian noise

The prediction under the "missing low-order signal" explanation: history fails, history_aux
succeeds, symbolic succeeds, aligned is intermediate.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from afterimage.door_world_model import build_model
from afterimage.latch_doors import layout_range, libraries
from scripts.latch_access import Pooling, cache_layout, concat, mlp, rule


def standardize(train, *others):
    mu = train.reshape(-1, train.shape[-1]).mean(0)
    sd = train.reshape(-1, train.shape[-1]).std(0) + 1e-6
    return [(x - mu) / sd for x in (train, *others)]


def run(kind, tr, va, te, seed, steps):
    torch.manual_seed(seed)
    if kind.startswith("history"):
        xs = [torch.tensor(d["tokens"]) for d in (tr, va, te)]
        ms = [torch.tensor(np.abs(d["tokens"]).sum(-1) > 0) for d in (tr, va, te)]
        xs = standardize(*xs)
        heads = {"safe": 2, "fault": 2, "rec": 3, "left": 3} if kind == "history_aux" else {"safe": 2}
        body = Pooling(tr["tokens"].shape[-1], outputs=128)
        net = nn.ModuleDict(dict(body=body, **{k: nn.Linear(128, n) for k, n in heads.items()}))
        forward = lambda i, idx=None: {k: net[k](torch.relu(net["body"](xs[i] if idx is None else xs[i][idx],
                                                                       ms[i] if idx is None else ms[i][idx]))) for k in heads}
    else:
        key = "aligned" if kind == "aligned" else kind
        xs = [torch.tensor(d[key]) for d in (tr, va, te)]
        xs = standardize(*xs)
        heads = {"safe": 2}
        net = nn.ModuleDict(dict(body=mlp(xs[0].shape[1], 128), safe=nn.Linear(128, 2)))
        forward = lambda i, idx=None: {"safe": net["safe"](torch.relu(net["body"](xs[i] if idx is None else xs[i][idx])))}
    ys = [torch.tensor(d["y"]) for d in (tr, va, te)]
    cols = {"safe": 0, "fault": 2, "rec": 3, "left": 4}
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    best, state, curve = -1, None, []
    for step in range(steps):
        idx = torch.randint(len(ys[0]), (128,))
        out = forward(0, idx)
        loss = sum(nn.functional.cross_entropy(out[k], ys[0][idx, cols[k]]) for k in heads)
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 250 == 0:
            with torch.no_grad():
                acc = float((forward(1)["safe"].argmax(1) == ys[1][:, 0]).float().mean())
            curve.append([step + 1, acc])
            if acc > best:
                best, state = acc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        acc = [float((forward(i)["safe"].argmax(1) == ys[i][:, 0]).float().mean()) for i in range(3)]
    return dict(train=acc[0], val=acc[1], test=acc[2], val_curve=curve)


def symbolic(d, noise=0, rng=None):
    y = d["y"]
    one = lambda v, n: np.eye(n)[v]
    x = np.concatenate([one(y[:, 2], 2), one(y[:, 3], 3), one(y[:, 4], 3)], 1).astype(np.float32)
    if noise:
        x = np.concatenate([x, rng.normal(size=(len(x), noise)).astype(np.float32)], 1)
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/latch/s1729-tagged-c24/step-006000.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train_lib, dev_lib = libraries()
    snap = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model("tagged", 24).eval()
    model.load_state_dict(snap["model"])
    tr_all = [cache_layout(model, l) for l in layout_range(7_500_000, 96, train_lib)]
    te = concat([cache_layout(model, l) for l in layout_range(7_100_000, 48, dev_lib)])
    tr, va = concat(tr_all[:-16]), concat(tr_all[-16:])
    rng = np.random.default_rng(0)
    for d in (tr, va, te):
        d["symbolic"] = symbolic(d)
        d["symbolic_noisy"] = symbolic(d, 200, rng)
    results = {}
    plan = [("history", args.steps), ("history_long", 10 * args.steps), ("history_aux", args.steps),
            ("aligned", args.steps), ("symbolic", args.steps), ("symbolic_noisy", args.steps)]
    for kind, steps in plan:
        name = "history" if kind == "history_long" else kind
        runs = [run(name, tr, va, te, s, steps) for s in range(args.seeds)]
        results[kind] = runs
        print(kind, [round(r["test"], 3) for r in runs], flush=True)
    results["rule_on_true_components"] = float((rule(te["y"][:, 2], te["y"][:, 3], te["y"][:, 4]) == te["y"][:, 0]).mean())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
