"""An action-conditioned image world model on the carousel, scored by imagined repair outcomes.

data   Renders a training stream of carousel clips for the existing pixel world model
       (afterimage.door_world_model, the latch and door-sequence model family). Each batch holds 4
       episodes of one timing group and one repair branch (all 31 clean frames, the branch's
       actions and the shared sensor flags). Layouts come from carousel/train stream 3; cases
       exclude the fold's held-out elementary cases. Only pixels are targets: no labels.
train  The existing trainer (scripts.door_sequence_pilot.train) with context 32.
eval   For every branch of the matched opposite pairs (development layouts, carousel/dev), the model
       conditions on the frames it sees up to the reveal, then imagines each of the three repair
       branches by applying that branch's actions in darkness. The imagined outcome frame is
       compared with simulator renders of the repaired and unrepaired latch at that bay, on the
       pixels where those renders differ (as in the latch decision audit). The chosen bay is the
       one whose imagined latch looks most repaired. Rows use the carousel_score format.

    python -m scripts.carousel_world_model data --fold 0 --batches 2000 --out runs/carousel/wm/data-f0
    python -m scripts.carousel_world_model train --data runs/carousel/wm/data-f0 --out runs/carousel/wm/f0 --updates 6000
    python -m scripts.carousel_world_model eval --checkpoint runs/carousel/wm/f0/step-006000.pt --out runs/carousel/wm/f0/eval
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from afterimage.carousel_doors import (LATCH_OFF, ORDERS, REPAIRED, Layout, Scene, build, layout_range, libraries,
                                       render, scene_at)
from afterimage.carousel_folds import displacement, held_out
from afterimage.carousel_pairs import PERMUTATIONS, case_with, opposite_pairs
from afterimage.door_world_model import build_model
from afterimage.model import observation_tensor
from afterimage.splits import allocate
from scripts.carousel_matched_eval import git_commit, sha256, write_csv

TIMINGS = [(w, d) for w in range(2) for d in (1, 2)]
QUERIES = ("repair_0", "repair_1", "repair_2")


def make_data(a):
    train_lib, _ = libraries()
    fold = None if a.fold == "none" else int(a.fold)
    cases = [c for c in product(ORDERS, range(3), range(3), range(3)) if not held_out(fold, c[0], c[1], c[2])]
    rng = np.random.default_rng([a.stream, 5150])
    a.out.mkdir(parents=True, exist_ok=True)
    first = build(Layout.from_seed(allocate("carousel/train", 0, stream=a.stream), train_lib, timing=TIMINGS[0], identity=a.identity),
                  case_with(1, 0, 0, 1, 0, (0, 1, 2)), "repair_0")
    T = first.targets.shape[0]
    frames = np.lib.format.open_memmap(a.out / "frames.npy", "w+", np.uint8, (a.batches, 4, T, *first.targets.shape[1:]))
    actions = np.zeros((a.batches, 4, T - 1), np.int64)
    visible = np.zeros((a.batches, T), bool)
    ids, k = [], 0
    for b in range(a.batches):
        timing = TIMINGS[int(rng.integers(4))]
        query = QUERIES[int(rng.integers(3))]
        row = []
        for i in range(4):
            layout = Layout.from_seed(allocate("carousel/train", k, stream=a.stream), train_lib, timing=timing, identity=a.identity)
            k += 1
            s, f, j, kk = cases[int(rng.integers(len(cases)))]
            case = case_with(s, int(rng.integers(3)), f, j, kk, PERMUTATIONS[int(rng.integers(6))])
            ep = build(layout, case, query)
            frames[b, i] = ep.targets
            actions[b, i] = ep.actions
            visible[b] = ep.visible
            row.append(f"{layout.seed}-{case.id}-{query}")
        ids.append(row)
    frames.flush()
    (a.out / "train").mkdir(exist_ok=True)
    for name, arr in (("actions", actions), ("visible", visible)):
        np.save(a.out / "train" / f"{name}.npy", arr)
    (a.out / "train" / "frames.npy").unlink(missing_ok=True)
    (a.out / "train" / "frames.npy").symlink_to((a.out / "frames.npy").resolve())
    (a.out / "train" / "ids.json").write_text(json.dumps(ids))
    (a.out / "data.json").write_text(json.dumps(dict(fold=a.fold, stream=a.stream, identity=a.identity, batches=a.batches,
                                                     batch=4, layouts=f"carousel/train stream {a.stream}, 0..{k - 1}")))
    print("wrote", a.batches, "batches", flush=True)


@torch.inference_mode()
def imagine(model, ep, query):
    """Condition on the seen frames up to the reveal, then roll out `query`'s actions in darkness."""
    from afterimage.carousel_doors import schedule
    layout = ep.layout
    acts, _ = schedule(layout, query)
    obs = observation_tensor(torch.from_numpy(ep.inputs[None, 0]), "cpu")
    state = model.initial(obs)
    for t in range(layout.reveal + 1):
        if ep.visible[t]:
            state = model.condition(observation_tensor(torch.from_numpy(ep.inputs[None, t]), "cpu"), state)
        if t < layout.reveal:
            state = model.transition(state, torch.tensor([int(ep.actions[t])]))
    frames = {}
    for t in range(layout.reveal, layout.outcome):
        state = model.transition(state, torch.tensor([int(acts[t])]))
        frames[t + 1] = model.decode(state)[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0
    return frames[layout.outcome]


def repaired_margin(pred, layout, case, bay, pose):
    """> 0 when the imagined frame is closer to a repaired latch at `bay` than to an unrepaired one."""
    base = scene_at(layout, case, f"repair_{bay}", layout.outcome)
    latch_on = list(base.latch); latch_on[bay] = REPAIRED
    latch_off = list(base.latch); latch_off[bay] = LATCH_OFF
    on = render(layout, Scene(base.facing, base.doors, base.shutters, tuple(latch_on), board=base.board, cart=base.cart), pose)
    off = render(layout, Scene(base.facing, base.doors, base.shutters, tuple(latch_off), board=base.board, cart=base.cart), pose)
    mask = np.any(on != off, -1)
    if not mask.any():
        return 0.0
    return float(np.abs(pred[mask] - off[mask]).mean() - np.abs(pred[mask] - on[mask]).mean())


def evaluate(a):
    torch.set_num_threads(1)
    snap = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(snap["variant"], snap.get("context", 32))
    model.load_state_dict(snap["model"])
    model.eval()
    _, dev = libraries()
    rows = []
    for i in range(a.dev_layouts):
        layout = layout_range(allocate("carousel/dev", i), 1, dev, a.identity)[0]
        for pair in opposite_pairs(layout.seed):
            if not pair.decisive and not a.include_easy:
                continue
            for which, case in (("a", pair.a), ("b", pair.b)):
                margins = []
                for q in range(3):
                    ep = build(layout, case, QUERIES[q])
                    pred = imagine(model, ep, QUERIES[q])
                    margins.append(repaired_margin(pred, layout, case, q, ep.poses[layout.outcome]))
                m = np.array(margins)
                p = np.exp(m - m.max()); p = p / p.sum()
                c = case
                row = dict(checkpoint=str(a.checkpoint), branch=pair.branch_id(which), pair=pair.id, family="opposite", which=which,
                           layout=layout.seed, order=c.order, start=c.start, turn=c.turn, fault_bay=c.fault_bay, clue_bay=c.clue_bay,
                           clue_id=c.clue[1], displacement=displacement(c.fault_bay, c.clue_bay), now="".join(map(str, c.now)),
                           decisive=int(c.fault_bay != c.clue_bay), jammed=c.jammed, repair_bay=c.repair_bay,
                           held_legacy=int(held_out("legacy", c.order, c.fault_bay, c.clue_bay)),
                           **{f"held_fold{k}": int(held_out(k, c.order, c.fault_bay, c.clue_bay)) for k in range(3)},
                           p_repair=json.dumps(p.tolist()), repair_choice=int(p.argmax()), p_jammed="", jammed_choice="",
                           identity_correct="", margins=json.dumps(margins))
                row["repair_correct"] = int(row["repair_choice"] == c.repair_bay)
                rows.append(row)
        print(layout.seed, len(rows), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, a.out / "rows.csv")
    from scripts.carousel_score import score
    summary = score(a.out / "rows.csv")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    (a.out / "manifest.json").write_text(json.dumps(dict(code_commit=git_commit(), checkpoint=str(a.checkpoint),
                                                         checkpoint_sha256=sha256(a.checkpoint), rows_sha256=sha256(a.out / "rows.csv"),
                                                         predictions_commit=a.predictions_commit), indent=1))
    print(json.dumps({k: v["opposite_decisive_both_repair"] for k, v in summary[str(a.checkpoint)].items()}, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--fold", default="0"); d.add_argument("--batches", type=int, default=2000)
    d.add_argument("--stream", type=int, default=3); d.add_argument("--identity", default="fixed")
    d.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True); t.add_argument("--out", type=Path, required=True)
    t.add_argument("--updates", type=int, default=6000); t.add_argument("--variant", default="tagged")
    t.add_argument("--resume", type=Path)
    e = sub.add_parser("eval")
    e.add_argument("--checkpoint", type=Path, required=True); e.add_argument("--out", type=Path, required=True)
    e.add_argument("--identity", default="fixed"); e.add_argument("--dev-layouts", type=int, default=24)
    e.add_argument("--include-easy", action="store_true"); e.add_argument("--predictions-commit", default="")
    a = p.parse_args()
    if a.cmd == "data":
        make_data(a)
    elif a.cmd == "train":
        from scripts.door_sequence_pilot import train
        train(a.data, a.out, a.variant, a.updates, threads=1, cycle=True, resume=a.resume, context=32)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
