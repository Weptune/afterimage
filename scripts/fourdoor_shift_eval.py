"""Evaluate frozen four-door filters under visual shifts (development layouts, evaluation only).

Conditions (same 8 development layouts, matched opposite-parity pairs, every fault x ordered photo pair):
  base        unchanged rendering
  palette     sign colours drawn from eight colours never used in training
  cover30     a grey strip hides the left 30% of every sign (board, doors, photographs)
  yaw3, yaw6  the camera is turned by 3 or 6 degrees for the whole episode (supplied boxes stay put)

    python -m scripts.fourdoor_shift_eval --runs runs/fourdoor/parity/f*-filter-i1 --out docs/evidence/fourdoor-development/shift
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from afterimage import fourdoor as fd
from afterimage.fourdoor_models import EVENTS, Filter
from afterimage.fourdoor_tasks import parity_held, parity_pair
from afterimage.splits import allocate
from scripts.fourdoor_structured import TIMINGS, dev_pairs, events_of

NEW_RGB = ((150, 90, 40), (110, 160, 50), (30, 120, 125), (185, 185, 185), (200, 60, 120), (90, 60, 160), (220, 200, 140), (95, 95, 95))


def layout_for(i, cond):
    lay = fd.Layout.from_seed(allocate("fourdoor/dev", i), timing=TIMINGS[i % 4])
    if cond == "palette":
        rng = np.random.default_rng([lay.seed, 5151])
        pick = rng.permutation(len(NEW_RGB))[:4]
        return fd.Layout(lay.seed, lay.palette, lay.hues, lay.patterns, lay.wait, lay.dark, tuple(NEW_RGB[k] for k in pick))
    if cond == "cover30":
        return fd.Layout(lay.seed, lay.palette, lay.hues, lay.patterns, lay.wait, lay.dark, None, 0.30)
    if cond.startswith("yaw"):
        return fd.Layout(lay.seed, lay.palette, lay.hues, lay.patterns, lay.wait, lay.dark, None, 0.0, math.radians(int(cond[3:])))
    return lay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--layouts", type=int, default=8)
    p.add_argument("--conditions", nargs="+", default=["base", "palette", "cover30", "yaw3", "yaw6"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    models = []
    for r in a.runs:
        cfg = json.loads((r / "manifest.json").read_text())["config"]
        m = Filter(cfg["law"], learned=cfg["model"] == "learned")
        m.load_state_dict(torch.load(r / "final.pt", weights_only=True)["model"])
        models.append((str(r), int(cfg["fold"]), m.eval()))
    table = defaultdict(lambda: [0, 0, 0, 0])
    rows = []
    for cond in a.conditions:
        frames, meta = [], []
        for i in range(a.layouts):
            lay = layout_for(i, cond)
            rng = np.random.default_rng([lay.seed, 77])
            for pi, (kind, ea, eb, f, photos, now) in enumerate(dev_pairs(rng)):
                if kind == "same_parity":
                    continue
                g = parity_pair(ea, eb, f, photos, now)
                for which, c in enumerate(g.cases):
                    frames.append(events_of(fd.build(lay, c, c.repair_bay)))
                    meta.append((f"{lay.seed}-{pi}", which, c.repair_bay, f, photos[0][0], photos[1][0]))
        x = torch.from_numpy(np.stack(frames))
        ev = {k: x[:, i] for i, k in enumerate(EVENTS)}
        for name, fold, m in models:
            with torch.inference_mode():
                choice = m(ev)["repair_bay"].argmax(1).numpy()
            by = defaultdict(dict)
            for (pair, which, rep, f, j, l), ch in zip(meta, choice):
                by[pair][which] = (int(ch == rep), parity_held(fold, f, j, l))
            for pair, mm in by.items():
                ok = mm[0][0] and mm[1][0]
                held = mm[0][1]
                t = table[(cond, "held" if held else "seen")]
                t[0] += ok
                t[1] += 1
                rows.append(dict(condition=cond, run=name, fold=fold, pair=pair, held=int(held), both_correct=int(ok)))
        print(cond, {k: v for k, v in table.items() if k[0] == cond}, flush=True)
    (a.out / "rows.json").write_text(json.dumps(rows))
    lines = ["| Condition | Seen pairs | Held-out pairs |", "|---|---|---|"]
    for cond in a.conditions:
        s, h = table[(cond, "seen")], table[(cond, "held")]
        lines.append(f"| {cond} | {s[0]}/{s[1]} | {h[0]}/{h[1]} |")
    (a.out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
