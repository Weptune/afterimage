"""Can an RGB sequence Transformer learn the latch decision from the decision label alone if the
training episodes start easy?  No component labels are used: the only target is the safe bay.

Stages restrict which cases are sampled (each batch is 8 cases of one training layout; layouts
7,000,000+ with the training sign patterns, rendered on the fly):

  easy_fault     no swap: the recorder always shows the door now on the left, so the safe bay
                 is simply the bay opposite the fault (one fact)
  easy_compare   fault always on the left: the safe bay depends only on whether the recorder's
                 door is the one now on the left (a same/different comparison)
  full           all 16 cases

Schedules (--schedule):
  full           full from the start (control)
  staged         easy_fault, then easy_compare, then full (--stage-updates each for the first two)
  easy_compare   only easy_compare episodes from the start (is the comparison learnable alone?)
  mixed          every batch drawn from easy_fault, easy_compare or full with probabilities
                 0.4, 0.3, 0.3 for the whole run (no ordering)

Scoring: development layouts 7,100,000+, all 16 cases, the same summary as latch_supervised.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from afterimage.latch_doors import CASES, Layout, build, layout_range, libraries
from afterimage.sequence_models import SequenceClassifier
from afterimage.splits import AllocationError, allocate, legacy_seed
from scripts.latch_supervised import summarize

STAGES = {
    "easy_fault": [c for c in CASES if c.swap == 0],
    "easy_compare": [c for c in CASES if c.fault_bay == 0],
    "full": list(CASES),
}


def stage_for(schedule, step, stage_updates, rng):
    if schedule in ("full", "easy_compare", "easy_fault"):
        return schedule
    if schedule == "staged":
        return "easy_fault" if step <= stage_updates else "easy_compare" if step <= 2 * stage_updates else "full"
    return str(rng.choice(["easy_fault", "easy_compare", "full"], p=[0.4, 0.3, 0.3]))


def batch(step, seed, stage, rng, library, size=8, stream=None):
    """stream=None reproduces the historical runs (legacy seeding, valid only for seed 1729);
    otherwise layouts come from the protected latch/train namespace, independent of the model seed."""
    if stream is None:
        layout_seed, home = legacy_seed("latch_curriculum", seed=seed, step=step)
        if home != "latch/train_stream":
            raise AllocationError(f"legacy seeding for seed {seed} lands in {home}; use --data-stream")
    else:
        layout_seed = allocate("latch/train", step, stream=stream)
    layout = Layout.from_seed(layout_seed, library)
    pool = STAGES[stage]
    cases = [pool[i] for i in rng.choice(len(pool), size, replace=len(pool) < size)]
    eps = [build(layout, c, "send_left") for c in cases]
    f = torch.from_numpy(np.stack([e.inputs for e in eps]))
    a = torch.from_numpy(np.stack([e.actions for e in eps])).long()
    y = dict(safe_bay=torch.tensor([c.safe_bay for c in cases]),
             lamp=torch.tensor([c.lamp for c in cases]),
             fault=torch.tensor([c.fault_bay for c in cases]),
             recorder=torch.tensor([int(np.argmax(layout.colors[c.left_at_fault])) for c in cases]),
             final_left=torch.tensor([int(np.argmax(layout.colors[c.occupant(0, True)])) for c in cases]))
    return f, a, [bool(x) for x in eps[0].visible], layout.reveal, y


@torch.inference_mode()
def evaluate(model, layouts):
    rows = []
    for layout in layouts:
        eps = [build(layout, c, "send_left") for c in CASES]
        f = torch.from_numpy(np.stack([e.inputs for e in eps]))
        a = torch.from_numpy(np.stack([e.actions for e in eps])).long()
        p = model(f, a, [bool(x) for x in eps[0].visible], layout.reveal)["safe_bay"].softmax(1)
        for e, q in zip(eps, p):
            c = e.case
            rows.append(dict(id=e.id, layout=layout.seed, case=c.name, fault_bay=c.fault_bay, left_at_fault=c.left_at_fault,
                             swap=c.swap, lamp=c.lamp, safe_bay=c.safe_bay, p_right=float(q[1]), chosen_bay=int(q[1] > 0.5),
                             correct=int(int(q[1] > 0.5) == c.safe_bay), lamp_pred=-1, lamp_correct=0))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schedule", choices=("full", "staged", "mixed", "easy_compare", "easy_fault"), required=True)
    p.add_argument("--updates", type=int, default=6000)
    p.add_argument("--stage-updates", type=int, default=1500)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--dev-layouts", type=int, default=48)
    p.add_argument("--data-stream", type=int, default=None,
                   help="protected latch/train data stream; omit only to reproduce the historical seed-1729 runs")
    p.add_argument("--predictions-commit", default="")
    p.add_argument("--extra-heads", nargs="*", default=[], choices=("lamp", "fault", "recorder", "final_left"),
                   help="additional training targets (recorder and final_left are dominant colour channels)")
    p.add_argument("--compare", type=int, default=0, help="Learned comparison features (0 = none)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    # Case sampling and the schedule follow the data stream, not the model seed (legacy: the seed).
    rng = np.random.default_rng([a.seed, 77] if a.data_stream is None else [a.data_stream, 77, 2026])
    train_lib, dev_lib = libraries()
    sizes = dict(safe_bay=2, lamp=2, fault=2, recorder=3, final_left=3)
    model = SequenceClassifier({k: sizes[k] for k in ["safe_bay", *a.extra_heads]}, context=24, compare=a.compare)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    history, began = [], time.perf_counter()
    for step in range(1, a.updates + 1):
        stage = stage_for(a.schedule, step, a.stage_updates, rng)
        f, act, v, stop, y = batch(step, a.seed, stage, rng, train_lib, stream=a.data_stream)
        out = model(f, act, v, stop)
        loss = sum(F.cross_entropy(out[k], y[k]) for k in ["safe_bay", *a.extra_heads])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history.append(dict(step=step, stage=stage, loss=float(loss), acc=float((out["safe_bay"].argmax(1) == y["safe_bay"]).float().mean())))
        if step % 100 == 0:
            r = history[-100:]
            by = {s: np.mean([x["acc"] for x in r if x["stage"] == s]) for s in STAGES if any(x["stage"] == s for x in r)}
            print(step, " ".join(f"{s}={v:.2f}" for s, v in by.items()), flush=True)
        if step % 2000 == 0 or step == a.updates:
            torch.save(dict(model=model.state_dict(), step=step, seed=a.seed, schedule=a.schedule, compare=a.compare), a.out / f"step-{step:06d}.pt")
    model.eval()
    rows = evaluate(model, layout_range(7_100_000, a.dev_layouts, dev_lib))
    summary = summarize(rows)
    for name, pool in STAGES.items():
        keys = {(c.fault_bay, c.left_at_fault, c.swap, c.lamp) for c in pool}
        sel = [r for r in rows if (r["fault_bay"], r["left_at_fault"], r["swap"], r["lamp"]) in keys]
        summary[f"dev_{name}"] = [float(np.mean([r["correct"] for r in sel])), len(sel)]
    meta = dict(schedule=a.schedule, compare=a.compare, extra_heads=a.extra_heads, data_stream=a.data_stream, predictions_commit=a.predictions_commit, updates=a.updates, stage_updates=a.stage_updates, seed=a.seed, batch=8,
                parameters=sum(p.numel() for p in model.parameters()), wall_seconds=time.perf_counter() - began)
    (a.out / "training.json").write_text(json.dumps(dict(meta=meta, history=history)))
    (a.out / "eval.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
