"""Where does use of the evidence fail? Information-access comparison on the frozen latch model.

For each episode the frozen network runs natively up to and including conditioning on the
reveal frame, the moment before the policy turns toward a bay. Nothing after that moment is
cached: no outcome frame, no future action, no target-derived metadata. From the cached state
several supervised readers, trained on the same examples with the same validation policy,
try to recover the safe bay, the lamp and the component facts:

  summary    the current memory and latent (what the decoder sees when it predicts)
  history    every stored token plus the current latent, read by learned attention pooling
             with no positional or event-time information (tokens carry action and sensor flag)
  marked     the same history with one-hot marks on the fault, recorder and reveal steps
  aligned    the three correct latents concatenated (privileged timing)
  rule       three component readers on the aligned latents, combined by the hand-written rule

Backbones: the trained checkpoint, three independently initialized random networks, and a
prefix-removed control in which the trained network starts fresh after the fault frames
(the fault cannot be known). Readers are fitted on layouts 7,500,000+ (training glyphs),
selected on a held-out slice of those layouts, and tested on the 48 development layouts that
the native policy was scored on (7,100,000+). Three reader seeds each.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from afterimage.door_world_model import build_model
from afterimage.latch_doors import CASES, build, layout_range, libraries
from scripts.latch_forks import to_tensor

STEPS = 3000
TARGETS = ("safe_bay", "lamp", "fault_bay", "recorder_color", "final_left_color")


def labels(layout, case):
    final_left = case.occupant(0, True)
    return [case.safe_bay, case.lamp, case.fault_bay, int(np.argmax(layout.colors[case.left_at_fault])),
            int(np.argmax(layout.colors[final_left]))]


@torch.inference_mode()
def cache_layout(model, layout, *, drop_prefix=False):
    eps = [build(layout, c, "send_left") for c in CASES]
    inputs = np.stack([e.inputs for e in eps])
    actions = np.stack([e.actions for e in eps])
    visible = eps[0].visible
    start = layout.dark_start if drop_prefix else 0
    state = model.initial(to_tensor(inputs[:, start]))
    for t in range(start, layout.reveal + 1):
        if visible[t]:
            state = model.condition(to_tensor(inputs[:, t]), state)
        if t == layout.reveal:
            break
        state = model.transition(state, torch.from_numpy(actions[:, t].astype(np.int64)))
    ctx = state.context.numpy()                                       # (16, T, latent+action+flag)
    cur = np.concatenate([state.latent.numpy(), np.zeros((16, ctx.shape[2] - 48), np.float32)], 1)[:, None]
    tokens = np.concatenate([ctx, cur], 1)                            # current latent appended as last token
    marks = np.zeros((16, tokens.shape[1], 3), np.float32)
    off = start
    for k, t in enumerate((layout.event, layout.clue, layout.reveal)):
        idx = t - off
        if 0 <= idx < tokens.shape[1]:
            marks[:, idx, k] = 1.0
    summary = np.concatenate([state.memory.numpy(), state.latent.numpy()], 1)
    def tok(t):
        idx = t - off
        return tokens[:, idx, :48] if 0 <= idx < tokens.shape[1] else np.zeros((16, 48), np.float32)
    aligned = np.concatenate([tok(layout.event), tok(layout.clue), state.latent.numpy()], 1)
    y = np.array([labels(layout, c) for c in CASES])
    return dict(tokens=tokens, marks=marks, summary=summary, aligned=aligned, y=y,
                layout=np.full(16, layout.seed), ids=[e.id for e in eps])


def pad_stack(items, key):
    width = max(x[key].shape[1] for x in items)
    out = []
    for x in items:
        a = x[key]
        pad = np.zeros((a.shape[0], width - a.shape[1], a.shape[2]), np.float32)
        out.append(np.concatenate([pad, a], 1))       # left-pad so the last token is aligned
    return np.concatenate(out)


class Pooling(nn.Module):
    """Learned attention pooling over tokens: content only, no positions."""

    def __init__(self, dim, width=64, outputs=2, marks=0):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(dim + marks, width), nn.ReLU())
        self.heads = nn.Parameter(torch.randn(4, width) * 0.1)
        self.out = nn.Sequential(nn.Linear(4 * width, 128), nn.ReLU(), nn.Linear(128, outputs))

    def forward(self, x, mask):
        h = self.proj(x)                                               # (B, T, W)
        scores = torch.einsum("btw,kw->bkt", h, self.heads).masked_fill(~mask[:, None], -1e9)
        pooled = torch.einsum("bkt,btw->bkw", scores.softmax(-1), h).flatten(1)
        return self.out(pooled)


def mlp(dim, outputs=2):
    return nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, outputs))


def fit(kind, train, val, test, target, seed, steps=None):
    steps = STEPS if steps is None else steps
    torch.manual_seed(seed)
    def prep(d):
        if kind in ("history", "marked"):
            x = d["tokens"] if kind == "history" else np.concatenate([d["tokens"], d["marks"]], -1)
            return torch.tensor(x), torch.tensor(np.abs(d["tokens"]).sum(-1) > 0)
        return torch.tensor(d[kind]), None
    (xtr, mtr), (xva, mva), (xte, mte) = prep(train), prep(val), prep(test)
    mu = xtr.reshape(-1, xtr.shape[-1]).mean(0)
    sd = xtr.reshape(-1, xtr.shape[-1]).std(0) + 1e-6
    xtr, xva, xte = (xtr - mu) / sd, (xva - mu) / sd, (xte - mu) / sd
    ytr, yva, yte = (torch.tensor(d["y"][:, target]) for d in (train, val, test))
    outputs = int(max(ytr.max(), yva.max(), yte.max())) + 1
    if kind in ("history", "marked"):
        net = Pooling(train["tokens"].shape[-1], outputs=outputs, marks=3 if kind == "marked" else 0)
        run = lambda x, m: net(x, m)
    else:
        net = mlp(xtr.shape[1], outputs)
        run = lambda x, m: net(x)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    best, best_state = -1, None
    for step in range(steps):
        idx = torch.randint(len(xtr), (128,))
        loss = nn.functional.cross_entropy(run(xtr[idx], None if mtr is None else mtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 250 == 0:
            with torch.no_grad():
                acc = float((run(xva, mva).argmax(1) == yva).float().mean())
            if acc > best:
                best, best_state = acc, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    with torch.no_grad():
        res = [float((run(x, m).argmax(1) == y).float().mean()) for x, m, y in
               ((xtr, mtr, ytr), (xva, mva, yva), (xte, mte, yte))]
        pred = run(xte, mte).argmax(1).numpy()
    return dict(train=res[0], val=res[1], test=res[2], params=sum(p.numel() for p in net.parameters())), pred


def rule(fault, recorder, final_left):
    """Go to the bay whose sign matches the recorder exactly when the fault was on the right."""
    matched = (recorder == final_left).astype(int)          # 1 if the matching door is in the left bay
    match_bay = 1 - matched
    return np.where(fault == 1, match_bay, 1 - match_bay)


def subset(d, rows):
    return {k: (v[rows] if isinstance(v, np.ndarray) else [v[i] for i in rows]) for k, v in d.items()}


def concat(items):
    out = {"tokens": pad_stack(items, "tokens"), "marks": pad_stack(items, "marks")}
    for k in ("summary", "aligned", "y", "layout"):
        out[k] = np.concatenate([x[k] for x in items])
    out["ids"] = [i for x in items for i in x["ids"]]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/latch/s1729-tagged-c24/step-006000.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-layouts", type=int, default=96)
    parser.add_argument("--dev-layouts", type=int, default=48)
    parser.add_argument("--reader-seeds", type=int, default=3)
    parser.add_argument("--random-backbones", type=int, default=3)
    parser.add_argument("--curve", default="12,24,48,96")
    args = parser.parse_args()
    torch.set_num_threads(1)
    began = time.perf_counter()
    train_lib, dev_lib = libraries()
    tr_layouts = layout_range(7_500_000, args.train_layouts, train_lib)
    te_layouts = layout_range(7_100_000, args.dev_layouts, dev_lib)
    snap = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    backbones = {}
    trained = build_model("tagged", 24).eval()
    trained.load_state_dict(snap["model"])
    backbones["trained"] = (trained, False)
    backbones["trained_prefix_removed"] = (trained, True)
    for s in range(args.random_backbones):
        torch.manual_seed(10_000 + s)
        backbones[f"random_{s}"] = (build_model("tagged", 24).eval(), False)
    n_val = max(2, args.train_layouts // 6)
    results = {"meta": dict(checkpoint=str(args.checkpoint), train_layouts=f"7500000..+{args.train_layouts - 1}",
                            validation_layouts=f"last {n_val} of the training layouts",
                            test_layouts=f"7100000..+{args.dev_layouts - 1}", reader_steps=3000, reader_seeds=args.reader_seeds,
                            targets=list(TARGETS), note="Tokens are latent(48)+action one-hot(5)+sensor flag(1).")}
    predictions = {}
    for name, (model, drop) in backbones.items():
        tr = [cache_layout(model, l, drop_prefix=drop) for l in tr_layouts]
        te = concat([cache_layout(model, l, drop_prefix=drop) for l in te_layouts])
        train, val = concat(tr[:-n_val]), concat(tr[-n_val:])
        entry = {}
        for kind in ("summary", "history", "marked", "aligned"):
            for target, tname in enumerate(TARGETS):
                runs = []
                for seed in range(args.reader_seeds):
                    r, pred = fit(kind, train, val, te, target, seed)
                    runs.append(r)
                    if tname == "safe_bay" and seed == 0:
                        predictions[f"{name}/{kind}"] = pred.tolist()
                entry[f"{kind}/{tname}"] = runs
            print(name, kind, {t: [round(r["test"], 3) for r in entry[f"{kind}/{t}"]] for t in TARGETS}, flush=True)
        comps = []
        for seed in range(args.reader_seeds):
            preds = [fit("aligned", train, val, te, t, seed)[1] for t in (2, 3, 4)]
            comps.append(float((rule(*preds) == te["y"][:, 0]).mean()))
        entry["rule_from_aligned_components"] = comps
        if name == "trained":
            curve = {}
            for n in [int(x) for x in args.curve.split(",")]:
                sub = concat(tr[:min(n, len(tr) - n_val)])
                curve[n] = {k: [fit(k, sub, val, te, 0, s)[0]["test"] for s in range(args.reader_seeds)]
                            for k in ("history", "aligned")}
            entry["supervision_curve_safe_bay"] = curve
        results[name] = entry
    # Optimizer sanity checks: a tiny balanced overfit and an XOR parity task with the same readers.
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, size=(2048, 2))
    toy = dict(summary=np.concatenate([bits, rng.normal(size=(2048, 30))], 1).astype(np.float32),
               y=np.stack([bits[:, 0] ^ bits[:, 1]] * 5, 1))
    toy_res = fit("summary", subset(toy, np.arange(1536)), subset(toy, np.arange(1536, 1792)),
                  subset(toy, np.arange(1792, 2048)), 0, 0)[0]
    results["parity_diagnostic"] = toy_res
    results["meta"]["wall_seconds"] = time.perf_counter() - began
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    (args.out.with_suffix(".predictions.json")).write_text(json.dumps(dict(ids=te["ids"], y=te["y"].tolist(), **predictions)))
    print(json.dumps({"parity": toy_res}, indent=1))


if __name__ == "__main__":
    main()
