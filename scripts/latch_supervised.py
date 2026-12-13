"""Train matched comparators on the latch training stream and score them on development layouts.

  classifier     supervised RGB sequence Transformer (same encoder and Transformer sizes as the
                 world model, no decoder), trained on the safe bay, the lamp and the fault side
  wm_decision    the full-history Transformer world model (pixel losses unchanged) with a linear
                 decision head on its memory at the decision step, loss weight --decision-weight

Labels are derived from the stream's episode IDs (layout-case-swap-lamp-query). The stream and
its order are the same as for the original world model. Development scoring uses layouts
7,100,000+ (held-out sign patterns), all 16 cases each, with fork pairs scored by paired rows.
"""

import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

from afterimage.door_world_model import build_model, door_losses
from afterimage.latch_doors import CASES, Case, build, layout_range, libraries
from afterimage.sequence_models import SequenceClassifier
from afterimage.model import observation_tensor

PATTERN = re.compile(r"(\d+)-fault_(left|right)_([AB])-swap(\d)-lamp(\d)-(\w+)")


def parse(identifier):
    m = PATTERN.fullmatch(identifier)
    case = Case(0 if m.group(2) == "left" else 1, "AB".index(m.group(3)), int(m.group(4)), int(m.group(5)))
    return case, m.group(6)


def label_vector(case, layout_colors=None):
    return [case.safe_bay, case.lamp, case.fault_bay]


_TRAIN_LIBRARY = None


def component_labels(identifier):
    """Recorder colour channel and final-left colour channel, recomputed from the layout seed."""
    global _TRAIN_LIBRARY
    from afterimage.latch_doors import Layout
    if _TRAIN_LIBRARY is None:
        _TRAIN_LIBRARY = libraries()[0]
    case, _ = parse(identifier)
    seed = int(identifier.split("-")[0])
    layout = Layout.from_seed(seed, _TRAIN_LIBRARY)
    return [int(np.argmax(layout.colors[case.left_at_fault])), int(np.argmax(layout.colors[case.occupant(0, True)]))]


def aux_names(args):
    """Privileged component heads to add (recorder colour, final-left colour, both or none)."""
    if args.aux_components:
        return ("recorder", "final_left")
    return tuple(args.aux_only or ())


def reveal_index(visible):
    """Last visible frame of a send clip is the reveal (the decision follows it)."""
    return int(np.nonzero(visible)[0].max())


class DecisionHead(torch.nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.safe = torch.nn.Linear(hidden, 2)


def wm_losses(model, head, frames, actions, visible, labels, weight):
    """Pixel losses plus a decision loss read from the memory right after the reveal transition."""
    reveal = reveal_index(visible)
    store = {}
    original = model.transition

    def transition(state, action):
        out = original(state, action)
        store.setdefault("count", 0)
        if store["count"] == reveal:
            store["memory"] = out.memory
        store["count"] += 1
        return out
    model.transition = transition
    try:
        rec, pred, _ = door_losses(model, frames, actions, visible)
    finally:
        model.transition = original
    logits = head.safe(store["memory"])
    dec = F.cross_entropy(logits, labels[:, 0])
    return rec, pred, dec, logits


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    frames = np.load(args.data / "train" / "frames.npy", mmap_mode="r")
    actions = np.load(args.data / "train" / "actions.npy", mmap_mode="r")
    visible = np.load(args.data / "train" / "visible.npy", mmap_mode="r")
    ids = json.loads((args.data / "train" / "ids.json").read_text())
    if args.model == "classifier":
        heads = {"safe_bay": 2, "lamp": 2} if args.no_fault_head else {"safe_bay": 2, "lamp": 2, "fault": 2}
        heads.update({k: 3 for k in aux_names(args)})
        model = SequenceClassifier(heads, context=24)
        if args.recall_weight > 0:
            model.enable_recall(24)
        params = list(model.parameters())
        head = None
    else:
        model = build_model("tagged", 24)
        head = DecisionHead()
        params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=5e-4)
    history, began = [], time.perf_counter()
    for step in range(1, args.updates + 1):
        i = (step - 1) % len(frames)
        f = torch.from_numpy(np.ascontiguousarray(frames[i]))
        a = torch.from_numpy(np.ascontiguousarray(actions[i])).long()
        v = [bool(x) for x in visible[i]]
        y = torch.tensor([label_vector(parse(x)[0]) for x in ids[i]])
        if args.model == "classifier":
            stop = reveal_index(visible[i])
            out = model(f, a, v, stop, return_state=True)
            loss = sum(F.cross_entropy(out[k], y[:, j]) for j, k in enumerate(("safe_bay", "lamp", "fault")) if k in out)
            if aux_names(args):
                comp = torch.tensor([component_labels(x) for x in ids[i]])
                for k in aux_names(args):
                    loss = loss + F.cross_entropy(out[k], comp[:, ("recorder", "final_left").index(k)])
            recall = model.recall_loss(out["_state"], f, v, stop) if args.recall_weight > 0 else torch.zeros(())
            loss = loss + args.recall_weight * recall
            row = dict(step=step, loss=float(loss), recall=float(recall),
                       safe_acc=float((out["safe_bay"].argmax(1) == y[:, 0]).float().mean()))
        else:
            rec, pred, dec, logits = wm_losses(model, head, f, a, v, y, args.decision_weight)
            loss = 0.5 * rec + pred + args.decision_weight * dec
            row = dict(step=step, loss=float(loss), prediction=float(pred), decision=float(dec),
                       safe_acc=float((logits.argmax(1) == y[:, 0]).float().mean()))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        history.append(row)
        if step % 100 == 0:
            recent = history[-100:]
            print(f"{args.model} {step}/{args.updates} loss={np.mean([r['loss'] for r in recent]):.4f} "
                  f"safe_acc={np.mean([r['safe_acc'] for r in recent]):.3f}", flush=True)
        if step % 1000 == 0 or step == args.updates:
            torch.save(dict(model=model.state_dict(), head=None if head is None else head.state_dict(),
                            kind=args.model, step=step, decision_weight=args.decision_weight, seed=args.seed),
                       args.out / f"step-{step:06d}.pt")
    meta = dict(model=args.model, updates=args.updates, seed=args.seed, decision_weight=args.decision_weight,
                aux=list(aux_names(args)) if args.model == "classifier" else [], recall_weight=args.recall_weight,
                fault_head=not args.no_fault_head,
                parameters=sum(p.numel() for p in params), wall_seconds=time.perf_counter() - began, threads=args.threads)
    (args.out / "training.json").write_text(json.dumps(dict(meta=meta, history=history)))
    return model, head


@torch.inference_mode()
def evaluate(model, head, kind, layouts):
    rows = []
    for layout in layouts:
        eps = [build(layout, c, "send_left") for c in CASES]
        f = torch.from_numpy(np.stack([e.inputs for e in eps]))
        a = torch.from_numpy(np.stack([e.actions for e in eps])).long()
        v = [bool(x) for x in eps[0].visible]
        if kind == "classifier":
            out = model(f, a, v, layout.reveal)
            safe, lamp = out["safe_bay"].softmax(1), out["lamp"].argmax(1)
        else:
            y = torch.zeros(len(eps), 3, dtype=torch.long)
            _, _, _, logits = wm_losses(model, head, f, a, v, y, 1.0)
            safe, lamp = logits.softmax(1), torch.full((len(eps),), -1)
        for e, p, l in zip(eps, safe, lamp):
            c = e.case
            rows.append(dict(id=e.id, layout=layout.seed, case=c.name, fault_bay=c.fault_bay, left_at_fault=c.left_at_fault,
                             swap=c.swap, lamp=c.lamp, safe_bay=c.safe_bay, p_right=float(p[1]),
                             chosen_bay=int(p[1] > 0.5), correct=int(int(p[1] > 0.5) == c.safe_bay),
                             lamp_pred=int(l), lamp_correct=int(int(l) == c.lamp)))
    return rows


def summarize(rows):
    idx = {(r["layout"], r["fault_bay"], r["left_at_fault"], r["swap"], r["lamp"]): r for r in rows}
    out = dict(episodes=len(rows), safe_choice=float(np.mean([r["correct"] for r in rows])),
               chose_left=float(np.mean([r["chosen_bay"] == 0 for r in rows])),
               lamp=float(np.mean([r["lamp_correct"] for r in rows])))
    groups = {}
    for r in rows:
        groups.setdefault((r["layout"], r["swap"] ^ r["left_at_fault"], r["lamp"]), []).append(r["correct"])
    out["all_four"] = [sum(all(g) for g in groups.values()), len(groups)]
    for fam in ("fixed_early", "fixed_late"):
        both = rev = n = 0
        for (L, f, l, s, m), r in idx.items():
            if fam == "fixed_early" and l == 0:
                o = idx[(L, f, 1, 1 - s, m)]          # same fault, other clue, same final arrangement
            elif fam == "fixed_late" and f == 0:
                o = idx[(L, 1, l, s, m)]              # same clue and arrangement, other fault
            else:
                continue
            n += 1
            rev += r["chosen_bay"] != o["chosen_bay"]
            both += r["correct"] and o["correct"]
        out[fam] = dict(pairs=n, reversed=rev, both_correct=both)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/latch/data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=("classifier", "wm_decision"), required=True)
    parser.add_argument("--decision-weight", type=float, default=0.1)
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--dev-layouts", type=int, default=48)
    parser.add_argument("--eval-only", type=Path)
    parser.add_argument("--aux-components", action="store_true",
                        help="Also supervise recorder and final-left colour channels (decomposed supervision)")
    parser.add_argument("--aux-only", nargs="+", choices=("recorder", "final_left"),
                        help="Supervise only the named component(s) (ablation of --aux-components)")
    parser.add_argument("--no-fault-head", action="store_true",
                        help="Drop the fault-side head (tests which supervised facts make the label learnable)")
    parser.add_argument("--recall-weight", type=float, default=0.0,
                        help="Weight of the non-privileged retrospective frame-recall loss")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        snap = torch.load(args.eval_only, map_location="cpu", weights_only=True)
        if snap["kind"] == "classifier":
            heads = {"safe_bay": 2, "lamp": 2}
            for k in ("fault", "recorder", "final_left"):
                if f"heads.{k}.weight" in snap["model"]:
                    heads[k] = 2 if k == "fault" else 3
            model = SequenceClassifier(heads, context=24); head = None
            if any(k.startswith("recall.") for k in snap["model"]):
                model.enable_recall(24)
        else:
            model = build_model("tagged", 24); head = DecisionHead(); head.load_state_dict(snap["head"])
        model.load_state_dict(snap["model"])
    else:
        model, head = train(args)
    model.eval()
    _, library = libraries()
    rows = evaluate(model, head, args.model, layout_range(7_100_000, args.dev_layouts, library))
    summary = summarize(rows)
    (args.out / "eval.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
