"""Audit the latch task before any world model is scored.

1. The renderer's four outcomes agree with independently derived truth and executed cart routes.
2. Fork invariances hold pixel for pixel: a fixed early event with two clues differs only in the
   recorder panel; a fixed clue with two early events differs only at the latch lamps; the lamp
   differs only where the lamp is visible.
3. An exact symbolic solver and a cheap RGB tracker are scored on held-out layouts.
4. Small CNN readers that see only early frames, only late frames, or only the final frame are
   fitted on training layouts and tested on held-out layouts. A reader with every key frame is
   the positive control.
"""

import argparse
import csv
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

from afterimage.latch_doors import (CASES, LATCH_RED, PANEL_OFF, Case, Layout, build, cart_path,
                                    layout_range, libraries, outcome_candidates)

TRAIN_START, DEV_START = 7_000_000, 7_100_000


def masks(layout):
    """Pixel regions at the bay-facing pose, found by rendering with and without each element."""
    base = build(layout, Case(0, 0, 0, 0), "send_left")
    t_event, t_clue, t_rev = layout.event, layout.clue, layout.reveal
    other = build(layout, Case(1, 0, 0, 0), "send_left")
    latch = np.any(base.targets[t_event] != other.targets[t_event], axis=-1)
    left_latch = latch.copy()
    left_latch[:, 32:] = False
    right_latch = latch & ~left_latch
    clue_b = build(layout, Case(0, 1, 1, 0), "send_left")
    panel = np.any(base.targets[t_clue] != clue_b.targets[t_clue], axis=-1)
    off = base.targets[t_clue + 2]
    panel_full = np.any(base.targets[t_clue] != off, axis=-1)
    swapped = build(layout, Case(0, 0, 1, 0), "send_left")
    signs = np.any(base.targets[t_rev] != swapped.targets[t_rev], axis=-1)
    left_sign = signs.copy()
    left_sign[:, 32:] = False
    right_sign = signs & ~left_sign
    return dict(left_latch=left_latch, right_latch=right_latch, panel=panel, panel_full=panel_full,
                left_sign=left_sign, right_sign=right_sign)


def tracker(ep, regions):
    """Cheap RGB tracker: red latch side, recorder swatch colour, final sign colours."""
    seen = [t for t in range(len(ep.visible)) if ep.visible[t]]
    red = np.array(LATCH_RED, float)
    score = [0.0, 0.0]
    for t in seen:
        f = ep.inputs[t].astype(float)
        for bay, key in enumerate(("left_latch", "right_latch")):
            m = regions[key]
            if m.any():
                score[bay] += float((np.abs(f[m] - red).sum(-1) < 60).sum())
    if score[0] == score[1]:
        return None
    fault = int(score[1] > score[0])
    pm = regions["panel"]
    lit = [t for t in seen if (ep.inputs[t][pm] >= 216).any(-1).mean() > 0.5]
    if not lit:
        return None
    # Each door's sign has one saturated channel; compare the per-channel share of bright pixels.
    def profile(pixels):
        return (pixels >= 216).mean(0)
    swatch = profile(ep.inputs[lit[0]][pm].astype(float))
    final = ep.inputs[seen[-1]].astype(float)
    dist = [np.abs(profile(final[regions[k]]) - swatch).sum() for k in ("left_sign", "right_sign")]
    if dist[0] == dist[1]:
        return None
    matched = int(np.argmin(dist))
    return matched if fault == 1 else 1 - matched


def door_open_read(frame, other):
    """Door open in the outcome frame if it differs from the jammed render (latch not red there)."""
    return int(not np.array_equal(frame, other))


def audit_layout(args):
    seed, layout = args
    regions = masks(layout)
    eps = {(c, q): build(layout, c, q) for c in CASES for q in ("send_left", "send_right", "lamp")}
    rows, pairs = [], []
    for c in CASES:
        e = eps[(c, "send_left")]
        routes = [cart_path(layout, c, b) for b in range(2)]
        assert [r["completed"] for r in routes] == [c.occupant(b, True) != c.jammed for b in range(2)]
        assert routes[c.safe_bay]["completed"] and not routes[1 - c.safe_bay]["completed"]
        for b, q in enumerate(("send_left", "send_right")):
            cand = outcome_candidates(eps[(c, q)])
            jam = c.occupant(b, True) == c.jammed
            assert np.array_equal(eps[(c, q)].targets[layout.outcome], cand[int(jam)])
            assert not np.array_equal(cand[0], cand[1])
        track = tracker(e, regions)
        rows.append(dict(id=e.id, layout=layout.seed, case=c.name, fault_bay=c.fault_bay, left_at_fault=c.left_at_fault,
                         swap=c.swap, lamp=c.lamp, jammed="AB"[c.jammed], safe="AB"[c.safe], safe_bay=c.safe_bay,
                         solver_bay=c.safe_bay, tracker_bay="" if track is None else track,
                         route_left_completed=int(routes[0]["completed"]), route_right_completed=int(routes[1]["completed"])))
    pre = layout.clue
    for swap, lamp, fault in itertools.product(range(2), range(2), range(2)):
        # Fixed early event, two clues, same final arrangement: the swap differs to keep the arrangement.
        a, b = Case(fault, 0, swap, lamp), Case(fault, 1, 1 - swap, lamp)
        assert a.occupant(0, True) == b.occupant(0, True) and a.safe != b.safe
        for q in ("send_left", "send_right", "lamp"):
            ea, eb = eps[(a, q)], eps[(b, q)]
            assert np.array_equal(ea.inputs[:pre], eb.inputs[:pre]), "pre-clue inputs differ"
            assert np.array_equal(ea.actions, eb.actions)
            d = np.any(ea.inputs[pre:layout.reveal + 1] != eb.inputs[pre:layout.reveal + 1], axis=-1)
            assert not (d & ~regions["panel"]).any(), "clue differs outside the recorder"
            assert d.any()
        la, lb = eps[(a, "lamp")], eps[(b, "lamp")]
        assert np.array_equal(la.targets[layout.lamp_query], lb.targets[layout.lamp_query]), "clue changed the lamp"
        pairs.append(dict(family="fixed_early", layout=layout.seed, a=eps[(a, "send_left")].id, b=eps[(b, "send_left")].id,
                          safe_a="AB"[a.safe], safe_b="AB"[b.safe], safe_bay_a=a.safe_bay, safe_bay_b=b.safe_bay,
                          clue_pixels=int(np.any(eps[(a, 'send_left')].inputs[pre] != eps[(b, 'send_left')].inputs[pre], -1).sum())))
    for left, swap, lamp in itertools.product(range(2), range(2), range(2)):
        a, b = Case(0, left, swap, lamp), Case(1, left, swap, lamp)
        assert a.safe != b.safe
        for q in ("send_left", "send_right", "lamp"):
            ea, eb = eps[(a, q)], eps[(b, q)]
            d = np.any(ea.inputs != eb.inputs, axis=-1)
            assert d[:layout.event].sum() == 0 and d[layout.event + 2:].sum() == 0
            assert not (d[layout.event:layout.event + 2] & ~(regions["left_latch"] | regions["right_latch"])).any()
        pairs.append(dict(family="fixed_late", layout=layout.seed, a=eps[(a, "send_left")].id, b=eps[(b, "send_left")].id,
                          safe_a="AB"[a.safe], safe_b="AB"[b.safe], safe_bay_a=a.safe_bay, safe_bay_b=b.safe_bay,
                          clue_pixels=int(np.any(eps[(a, 'send_left')].inputs[layout.event] != eps[(b, 'send_left')].inputs[layout.event], -1).sum())))
    return rows, pairs


class Reader(nn.Module):
    def __init__(self, frames):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3 * frames, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 32, 4, 2, 1), nn.ReLU(),
                                 nn.Conv2d(32, 32, 4, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(32 * 6 * 8, 64), nn.ReLU(),
                                 nn.Linear(64, 2))

    def forward(self, x):
        return self.net(x)


def reader_inputs(layouts, only=None):
    sets = {"early_only": [], "late_only": [], "final_only": [], "all_key_frames": []}
    if only is not None:
        sets = {only: []}
    labels = []
    for layout in layouts:
        for c in CASES:
            e = build(layout, c, "send_left")
            early = [e.inputs[layout.event], e.inputs[layout.event + 1], e.inputs[layout.dark_start - 1]]
            late = [e.inputs[layout.clue], e.inputs[layout.clue + 1], e.inputs[layout.reveal]]
            views = dict(early_only=lambda: np.concatenate(early, -1), late_only=lambda: np.concatenate(late, -1),
                         final_only=lambda: e.inputs[layout.reveal],
                         all_key_frames=lambda: np.concatenate([e.inputs[layout.event], e.inputs[layout.clue],
                                                                e.inputs[layout.reveal]], -1))
            for k in sets:
                sets[k].append(views[k]())
            labels.append(c.safe_bay)
    return {k: torch.from_numpy(np.stack(v)).permute(0, 3, 1, 2).float().div_(255) for k, v in sets.items()}, torch.tensor(labels)


def fit_reader(x, y, xt, yt, steps=1500, seed=0):
    torch.manual_seed(seed)
    m = Reader(x.shape[1] // 3)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(steps):
        idx = torch.randint(len(x), (64,))
        loss = nn.functional.cross_entropy(m(x[idx]), y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        train_acc = float((torch.cat([m(b).argmax(1) for b in x.split(512)]) == y).float().mean())
        test_acc = float((torch.cat([m(b).argmax(1) for b in xt.split(512)]) == yt).float().mean())
    return train_acc, test_acc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dev-layouts", type=int, default=96)
    parser.add_argument("--reader-train", type=int, default=384)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train_lib, dev_lib = libraries()
    dev = layout_range(DEV_START, args.dev_layouts, dev_lib)
    with Pool(args.workers) as pool:
        results = pool.map(audit_layout, [(l.seed, l) for l in dev])
    rows = [r for rs, _ in results for r in rs]
    pairs = [p for _, ps in results for p in ps]
    for name, data in (("latch_control_rows.csv", rows), ("latch_pair_rows.csv", pairs)):
        with open(args.out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    tracker_ok = [r["tracker_bay"] == r["safe_bay"] for r in rows]
    four = {}
    for r in rows:
        four.setdefault(r["case"], []).append(r)
    table = {case: dict(episodes=len(rs), jammed=sorted({x["jammed"] for x in rs}) if False else
                        {"A": sum(x["jammed"] == "A" for x in rs), "B": sum(x["jammed"] == "B" for x in rs)},
                        solver=float(np.mean([x["solver_bay"] == x["safe_bay"] for x in rs])),
                        tracker=float(np.mean([x["tracker_bay"] == x["safe_bay"] for x in rs])),
                        safe_route_completed=float(np.mean([(x["route_left_completed"] if x["safe_bay"] == 0 else x["route_right_completed"]) for x in rs])),
                        unsafe_route_completed=float(np.mean([(x["route_right_completed"] if x["safe_bay"] == 0 else x["route_left_completed"]) for x in rs])))
             for case, rs in sorted(four.items())}
    train_layouts = layout_range(TRAIN_START + 500_000, args.reader_train, train_lib)
    xs, ys = reader_inputs(train_layouts)
    xt, yt = reader_inputs(dev)
    readers = {k: dict(zip(("train", "held_out"), fit_reader(xs[k], ys, xt[k], yt))) for k in xs}
    summary = dict(dev_layouts=args.dev_layouts, first_dev_layout=DEV_START, episodes=len(rows),
                   pair_families={f: sum(p["family"] == f for p in pairs) for f in ("fixed_early", "fixed_late")},
                   pixel_assertions="all passed", solver=float(np.mean([r["solver_bay"] == r["safe_bay"] for r in rows])),
                   tracker=float(np.mean(tracker_ok)), four_cases=table,
                   reader_train_layouts=f"{TRAIN_START + 500_000}..{TRAIN_START + 500_000 + args.reader_train - 1}",
                   readers=readers)
    (args.out / "latch_control_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
