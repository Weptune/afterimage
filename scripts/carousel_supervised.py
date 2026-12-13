"""Carousel task: an RGB visual tracker and a supervised RGB sequence Transformer.

Episodes are rendered on the fly from a seeded stream (training layouts 7,400,000+ with the 84
training sign patterns). Development scoring uses layouts 7,300,000+ with the 42 held-out
patterns and enumerates, per layout, all 54 (order, flash bay, photo bay, photographed door)
combinations with a random carousel start and final arrangement chosen by a fixed seed.

Held-out compositions (--holdout): (order, flash bay, photo bay) triples never shown in
training. A model that memorises a lookup from those triples cannot answer them; the cyclic
rule (k + s (f - j)) mod 3 still can.
"""

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from afterimage.carousel_doors import (LANES, NAMES, ORDERS, PERMUTATIONS, Case, arrangement, build, cyclic_rule,
                                       layout_range, libraries, Layout)
from afterimage.sequence_models import SequenceClassifier

TRAIN_START, DEV_START = 7_400_000, 7_300_000
AUX = {"order": 2, "flash_bay": 3, "photo_bay": 3, "photo_door": 3}   # privileged component labels
HOLDOUTS = {"none": set(), "two_triples": {(-1, 2, 1), (+1, 0, 2)}}


def make_case(rng, order, f, j, k):
    r = (k - order * j) % 3
    start = int(rng.integers(3))
    turn = [d for d in range(3) if arrangement(start, order)[d] == arrangement(r, order)[0]][0]
    final = PERMUTATIONS[int(rng.integers(6))]
    return Case(order, start, turn, f, j, final)


def sample(rng, holdout):
    while True:
        s, f, j, k = ORDERS[int(rng.integers(2))], *(int(x) for x in rng.integers(3, size=3))
        if (s, f, j) not in holdout:
            return make_case(rng, s, f, j, k)


def batch(step, size, holdout, library, identity="matched"):
    rng = np.random.default_rng([1729, step, 5])
    timing = [(w, d) for w in range(2) for d in (1, 2)][int(rng.integers(4))]
    eps = []
    for i in range(size):
        layout = Layout.from_seed(TRAIN_START + step * size + i, library, timing=timing, identity=identity)
        eps.append(build(layout, sample(rng, holdout), "repair_0"))
    return eps


def tensors(eps):
    f = torch.from_numpy(np.stack([e.inputs for e in eps]))
    a = torch.from_numpy(np.stack([e.actions for e in eps])).long()
    y = torch.tensor([[e.case.repair_bay, e.case.jammed, (e.case.order + 1) // 2, e.case.fault_bay, e.case.clue_bay,
                       e.case.clue[1]] for e in eps])
    return f, a, [bool(x) for x in eps[0].visible], y


def dev_episodes(layout):
    rng = np.random.default_rng([layout.seed, 99])
    out = []
    for s, f, j, k in product(ORDERS, range(3), range(3), range(3)):
        out.append(build(layout, make_case(rng, s, f, j, k), "repair_0"))
    return out


# ----------------------------------------------------------------------------- visual tracker

def regions(layout):
    """Pixel regions at the canonical poses, found by rendering with and without each element."""
    from afterimage.carousel_doors import Scene, render
    ep = build(layout, Case(1, 0, 0, 0, 0, (0, 1, 2)), "repair_0")
    pose_bays, pose_board = ep.poses[layout.view], ep.poses[0]
    base = render(layout, Scene("bays", (0, 1, 2), True), pose_bays)
    bays = []
    for b in range(3):
        latch = [(60, 60, 64)] * 3
        latch[b] = (235, 30, 30)
        lit = render(layout, Scene("bays", (0, 1, 2), True, tuple(latch)), pose_bays)
        sign = render(layout, Scene("bays", (0, 1, 2), False), pose_bays)
        bays.append(dict(latch=np.any(lit != base, -1)))
    open_signs = render(layout, Scene("bays", (0, 1, 2), False), pose_bays)
    sign_mask = np.any(open_signs != base, -1)
    cols = np.where(sign_mask.any(0))[0]
    thirds = np.array_split(cols, 3)
    for b, c in enumerate(thirds):
        m = np.zeros_like(sign_mask)
        m[:, c] = sign_mask[:, c]
        bays[b]["sign"] = m
    ref = render(layout, Scene("board", None, True, board="reference"), pose_board)
    off = render(layout, Scene("board", None, True, board="off"), pose_board)
    board = np.any(ref != off, -1)
    bcols = np.where(board.any(0))[0]
    ref_slots = []
    for c in np.array_split(bcols, 3):
        m = np.zeros_like(board); m[:, c] = board[:, c]; ref_slots.append(m)
    photos = [render(layout, Scene("board", None, True, board="photo", photo=(j, 0)), pose_board) for j in range(3)]
    marks = []
    for j in range(3):
        others = [photos[i] for i in range(3) if i != j]
        marks.append(np.any(photos[j] != others[0], -1) & np.any(photos[j] != others[1], -1))
    sign_area = np.any(render(layout, Scene("board", None, True, board="photo", photo=(0, 1)), pose_board) != photos[0], -1)
    return dict(bays=bays, ref_slots=ref_slots, board=board, marks=marks, photo_sign=sign_area)


def profile(pixels):
    return (pixels >= 216).mean(0) if len(pixels) else np.zeros(3)


def tracker(ep, R):
    """Read order, flash bay, photo and final arrangement from RGB at known regions; apply the cyclic rule."""
    L = ep.layout
    refs = [profile(ep.inputs[1][m]) for m in R["ref_slots"]]

    def ident(p):
        return int(np.argmin([np.abs(p - q).sum() for q in refs]))
    before = [ident(profile(ep.inputs[L.view][b["sign"]])) for b in R["bays"]]
    if len(set(before)) != 3:
        return None, None
    s = +1 if (before[1] - before[0]) % 3 == 1 else -1
    red = np.array([235, 30, 30])
    f = int(np.argmax([(np.abs(ep.inputs[L.flash][b["latch"]].astype(int) - red).sum(-1) < 60).sum() for b in R["bays"]]))
    photo = ep.inputs[L.photo]
    # The marked slot is the brightest of the three slot regions; the sign is matched to the board.
    j = int(np.argmax([photo[m].astype(int).sum(-1).mean() for m in R["marks"]]))
    k = ident(profile(photo[R["photo_sign"]]))
    now = [ident(profile(ep.inputs[L.reveal][b["sign"]])) for b in R["bays"]]
    jam = cyclic_rule(s, f, (j, k))
    return (now.index(jam) if jam in now else None), jam


# ----------------------------------------------------------------------------- training

def train(args, library):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    heads = {"repair_bay": 3, "jammed": 3}
    if args.aux_components:
        heads.update(AUX)
    model = SequenceClassifier(heads, context=32)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    hold = HOLDOUTS[args.holdout]
    history, began = [], time.perf_counter()
    for step in range(1, args.updates + 1):
        eps = batch(step + 100_000 * (args.seed - 1729), args.batch, hold, library, args.identity)
        f, a, v, y = tensors(eps)
        out = model(f, a, v, eps[0].layout.reveal)
        loss = F.cross_entropy(out["repair_bay"], y[:, 0]) + F.cross_entropy(out["jammed"], y[:, 1])
        if args.aux_components:
            loss = loss + sum(F.cross_entropy(out[k], y[:, 2 + i]) for i, k in enumerate(AUX))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        row = dict(step=step, loss=float(loss), repair_acc=float((out["repair_bay"].argmax(1) == y[:, 0]).float().mean()))
        for i, k in enumerate(AUX):
            if k in out:
                row[f"{k}_acc"] = float((out[k].argmax(1) == y[:, 2 + i]).float().mean())
        history.append(row)
        if step % 100 == 0:
            r = history[-100:]
            extra = " ".join(f"{k}={np.mean([x[k + '_acc'] for x in r]):.2f}" for k in AUX if k + "_acc" in r[-1])
            print(f"{step} loss={np.mean([x['loss'] for x in r]):.3f} repair={np.mean([x['repair_acc'] for x in r]):.3f} {extra}", flush=True)
        if step % 1000 == 0 or step == args.updates:
            torch.save(dict(model=model.state_dict(), step=step, seed=args.seed, holdout=args.holdout, aux=args.aux_components), args.out / f"step-{step:06d}.pt")
    (args.out / "training.json").write_text(json.dumps(dict(meta=dict(updates=args.updates, batch=args.batch, seed=args.seed,
        holdout=args.holdout, aux_components=args.aux_components, identity=args.identity, parameters=sum(p.numel() for p in model.parameters()), wall_seconds=time.perf_counter() - began),
        history=history)))
    return model


@torch.inference_mode()
def evaluate(model, layouts, holdout):
    rows = []
    for layout in layouts:
        eps = dev_episodes(layout)
        R = regions(layout)
        out = None
        if model is not None:
            f, a, v, y = tensors(eps)
            out = model(f, a, v, layout.reveal)
        for i, e in enumerate(eps):
            c = e.case
            tb, tj = tracker(e, R)
            row = dict(id=e.id, layout=layout.seed, order=c.order, fault_bay=c.fault_bay, clue_bay=c.clue_bay,
                       clue_id=NAMES[c.clue[1]], decisive=int(c.fault_bay != c.clue_bay),
                       held_out=int((c.order, c.fault_bay, c.clue_bay) in holdout), jammed=NAMES[c.jammed],
                       repair_bay=c.repair_bay, tracker_bay=-1 if tb is None else tb, tracker_correct=int(tb == c.repair_bay))
            if out is not None:
                pb, pj = out["repair_bay"][i].softmax(0), out["jammed"][i].softmax(0)
                row.update(model_bay=int(pb.argmax()), model_jammed=NAMES[int(pj.argmax())],
                           model_correct=int(int(pb.argmax()) == c.repair_bay), model_identity_correct=int(int(pj.argmax()) == c.jammed),
                           p_jammed=[round(float(x), 4) for x in pj])
            rows.append(row)
    return rows


def summarize(rows):
    out = {}
    for key in ("tracker_correct", "model_correct", "model_identity_correct"):
        if key not in rows[0]:
            continue
        for name, sel in (("all", lambda r: True), ("decisive", lambda r: r["decisive"]), ("easy", lambda r: not r["decisive"]),
                          ("held_out_triples", lambda r: r["held_out"]), ("seen_triples_decisive", lambda r: r["decisive"] and not r["held_out"])):
            xs = [r[key] for r in rows if sel(r)]
            if xs:
                out[f"{key}/{name}"] = [float(np.mean(xs)), len(xs)]
    if "model_correct" in rows[0]:
        # Opposite-order pairs share flash bay, photo and (by construction of dev episodes) not the final view;
        # pair on (layout, flash, photo bay, photo identity) and count both right.
        idx = {}
        for r in rows:
            idx.setdefault((r["layout"], r["fault_bay"], r["clue_bay"], r["clue_id"]), {})[r["order"]] = r
        both = [int(v[1]["model_identity_correct"] and v[-1]["model_identity_correct"]) for v in idx.values()
                if v[1]["decisive"]]
        out["opposite_order_identity_both_correct"] = [float(np.mean(both)), len(both)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--holdout", choices=sorted(HOLDOUTS), default="two_triples")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--dev-layouts", type=int, default=24)
    parser.add_argument("--tracker-only", action="store_true")
    parser.add_argument("--identity", choices=("matched", "fixed"), default="matched",
                        help="matched: door colours drawn per layout; fixed: A red, B green, C blue")
    parser.add_argument("--aux-components", action="store_true",
                        help="Also supervise order, flash bay, photo bay and photographed door (privileged)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train_lib, dev_lib = libraries()
    model = None if args.tracker_only else train(args, train_lib)
    if model is not None:
        model.eval()
    rows = evaluate(model, layout_range(DEV_START, args.dev_layouts, dev_lib, args.identity), HOLDOUTS[args.holdout])
    summary = summarize(rows)
    (args.out / "eval.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
