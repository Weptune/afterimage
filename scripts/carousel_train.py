"""Train an RGB carousel classifier on a shared episode pool, with a declared fold and targets.

Separation of randomness:
  --init-seed    model initialization only
  pool stream    which episodes exist (fixed when the pool was rendered)
  --order-seed   the sequence of batches (timing group and episodes); shared by every method in
                 the principal comparison, so learners differ only in what they are told to predict
Held-out elementary cases of the fold are removed from the pool before batches are drawn.

Targets (all are training labels; the inputs are always RGB frames, actions and sensor flags):
  decision     repair bay only (the action the task asks for)
  identity     repair bay + jammed identity
  components   repair bay + jammed identity + order, flash bay, photo bay, photographed door

Checkpoints every --save-every updates carry the model, the optimizer, both random states and
the next update index; --resume continues exactly. At the end the model is scored on matched
development pairs (carousel/dev namespace) and rows, summary and a manifest are written. The
manifest records --predictions-commit, the git commit that registered the run's predictions.

    python -m scripts.carousel_train --pool runs/carousel/pools/fixed-s0 --fold 0 --targets decision \\
        --init-seed 1 --updates 6000 --out runs/carousel/folds/...
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from afterimage.carousel_doors import layout_range, libraries
from afterimage.carousel_folds import held_out
from afterimage.sequence_models import SequenceClassifier
from afterimage.splits import allocate
from scripts.carousel_matched_eval import evaluate_models, git_commit, sha256, write_csv

TARGETS = {
    "decision": ("repair_bay",),
    "identity": ("repair_bay", "jammed"),
    "components": ("repair_bay", "jammed", "order", "flash_bay", "photo_bay", "photo_door"),
}
SIZES = dict(repair_bay=3, jammed=3, order=2, flash_bay=3, photo_bay=3, photo_door=3)


class Pool:
    def __init__(self, root, fold):
        self.groups = []
        for g in range(4):
            index = json.loads((Path(root) / f"index_{g}.json").read_text())
            frames = np.load(Path(root) / f"frames_{g}.npy", mmap_mode="r")
            eps = index["episodes"]
            keep = np.array([i for i, e in enumerate(eps)
                             if not held_out(fold, e["order"], e["fault_bay"], e["clue_bay"])])
            labels = {k: np.array([lab(e, k) for e in eps]) for k in SIZES}
            self.groups.append(dict(meta=index["meta"], frames=frames, keep=keep, labels=labels, episodes=eps,
                                    sha=index["frames_sha256"], identity=index["identity"], stream=index["stream"]))

    def batch(self, rng, size):
        g = self.groups[int(rng.integers(4))]
        idx = np.sort(rng.choice(g["keep"], size, replace=False))
        meta = g["meta"]
        steps = meta["reveal"] + 1
        frames = np.zeros((size, steps, *g["frames"].shape[2:]), np.uint8)
        frames[:, meta["visible_steps"]] = g["frames"][idx]
        actions = np.zeros((size, steps), np.int64)
        actions[:, :steps - 1] = meta["actions"]
        y = {k: torch.from_numpy(v[idx]) for k, v in g["labels"].items()}
        return torch.from_numpy(frames), torch.from_numpy(actions), [bool(x) for x in meta["visible"]], meta["reveal"], y


def lab(e, k):
    return dict(repair_bay=e["repair_bay"], jammed=e["jammed"], order=(e["order"] + 1) // 2, flash_bay=e["fault_bay"],
                photo_bay=e["clue_bay"], photo_door=e["clue_id"])[k]


def rng_state(rng):
    return json.dumps(rng.bit_generator.state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--fold", required=True, help="0, 1, 2, legacy or none")
    p.add_argument("--targets", choices=sorted(TARGETS), required=True)
    p.add_argument("--init-seed", type=int, required=True)
    p.add_argument("--order-seed", type=int, default=0)
    p.add_argument("--updates", type=int, default=6000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--dev-layouts", type=int, default=24)
    p.add_argument("--predictions-commit", default="")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    fold = None if a.fold == "none" else ("legacy" if a.fold == "legacy" else int(a.fold))
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    pool = Pool(a.pool, fold)
    heads = TARGETS[a.targets]
    torch.manual_seed(a.init_seed)
    model = SequenceClassifier({k: SIZES[k] for k in heads}, context=32)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    rng = np.random.default_rng([a.order_seed, 2026])
    start, history = 1, []
    ckpts = sorted(a.out.glob("step-*.pt"))
    if a.resume and ckpts:
        snap = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
        model.load_state_dict(snap["model"]); opt.load_state_dict(snap["optimizer"])
        rng.bit_generator.state = json.loads(snap["order_rng"]); torch.set_rng_state(snap["torch_rng"])
        start, history = snap["next_update"], snap["history"]
        print(f"resumed at update {start}", flush=True)
    began = time.perf_counter()
    for step in range(start, a.updates + 1):
        f, act, vis, stop, y = pool.batch(rng, a.batch)
        out = model(f, act, vis, stop)
        losses = {k: F.cross_entropy(out[k], y[k]) for k in heads}
        loss = sum(losses.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history.append(dict(step=step, loss=float(loss), **{f"{k}_acc": float((out[k].argmax(1) == y[k]).float().mean())
                                                             for k in heads}))
        if step % 100 == 0:
            r = history[-100:]
            print(step, " ".join(f"{k}={np.mean([x[k + '_acc'] for x in r]):.2f}" for k in heads), flush=True)
        if step % a.save_every == 0 or step == a.updates:
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), order_rng=rng_state(rng),
                            torch_rng=torch.get_rng_state(), next_update=step + 1, history=history,
                            config=vars(a) | dict(out=str(a.out), pool=str(a.pool))), a.out / f"step-{step:06d}.pt")
    wall = time.perf_counter() - began
    final = a.out / f"step-{a.updates:06d}.pt"
    model.eval()
    _, dev = libraries()
    identity = pool.groups[0]["identity"]
    layouts = [layout_range(allocate("carousel/dev", i), 1, dev, identity)[0] for i in range(a.dev_layouts)]
    rows, audits = evaluate_models({str(final): (model, sorted(heads))}, layouts)
    write_csv(rows, a.out / "rows.csv")
    from scripts.carousel_score import score
    summary = score(a.out / "rows.csv")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    manifest = dict(code_commit=git_commit(), predictions_commit=a.predictions_commit, config=vars(a) | dict(out=str(a.out), pool=str(a.pool)),
                    fold=a.fold, targets=list(heads), pool_frames_sha256=[g["sha"] for g in pool.groups],
                    pool_stream=pool.groups[0]["stream"], identity=identity,
                    training_episodes_available=int(sum(len(g["keep"]) for g in pool.groups)),
                    parameters=sum(x.numel() for x in model.parameters()), wall_seconds_this_session=wall,
                    final_checkpoint=str(final), checkpoint_sha256=sha256(final),
                    dev_layouts=[l.seed for l in layouts], rows_sha256=sha256(a.out / "rows.csv"))
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    (a.out / "history.json").write_text(json.dumps(history))
    all_ = summary[str(final)]
    print(json.dumps({k: all_[k]["opposite_decisive_both_repair"] for k in ("all", f"fold{fold}_held" if isinstance(fold, int) else "all")}, indent=1))


if __name__ == "__main__":
    main()
