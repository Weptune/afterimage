"""Score evaluation v2 (crossed timing) from its raw rows. Counts are integers; a pair is a
decisive opposite-order pair at one timing, and both repair choices must be right.

    python -m scripts.report_timing_v2 --root runs/carousel/timing_v2 --out docs/evidence/carousel-timing-v2
"""
import argparse
import csv
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


def group_of(name):
    m = re.match(r"(pilot-)?f?(\d)?-?(structured|learned|unstructured|equivariant)(-plabels|-long)?-i(\d)", name)
    if name.startswith("fixed-"):
        t = "rgb-" + name.split("-")[2]
        return t, int(name.split("-")[1][1])
    if name.startswith("pilot-f0-"):
        return name.split("-")[2], 0
    fold = int(name[1])
    kind = name.split("-", 1)[1].rsplit("-i", 1)[0]
    return kind, fold


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/carousel/timing_v2"))
    p.add_argument("--out", type=Path, default=Path("docs/evidence/carousel-timing-v2"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    per_run = []
    for f in sorted(a.root.glob("*/*/rows.csv.gz")):
        name = f.parent.name
        kind, fold = group_of(name)
        by = defaultdict(dict)
        for r in csv.DictReader(gzip.open(f, "rt")):
            if r["decisive"] != "1":
                continue
            by[(r["checkpoint"], r["pair"], r["wait"], r["dark"])][r["which"]] = (r["repair_correct"] == "1", r[f"held_fold{fold}"] == "1")
        cnt = defaultdict(lambda: [0, 0])
        for (lab, pair, w, d), m in by.items():
            assert set(m) == {"a", "b"}, (f, pair)
            ok = m["a"][0] and m["b"][0]
            split = "held" if m["a"][1] else "seen"
            for key in ((lab, split, f"w{w}d{d}"), (lab, split, "all")):
                cnt[key][0] += ok
                cnt[key][1] += 1
        for (lab, split, t), v in cnt.items():
            agg[(kind, lab.split(":")[-1] if ":" in lab else lab)][(split, t)][0] += v[0]
            agg[(kind, lab.split(":")[-1] if ":" in lab else lab)][(split, t)][1] += v[1]
            per_run.append(dict(run=f"{f.parent.parent.name}/{name}", kind=kind, fold=fold, readout=lab, split=split, timing=t, ok=v[0], n=v[1]))
    timings = ["w0d1", "w0d2", "w1d1", "w1d2"]
    lines = ["# Evaluation v2: frozen checkpoints with all four timings crossed", "",
             "Same 24 development layouts, appearances, histories and reveals as v1; each crossed with",
             "(wait, dark) in (0,1), (0,2), (1,1), (1,2). Cells: decisive opposite-order pairs with both repairs right.", "",
             "| Model | Readout | Split | " + " | ".join(timings) + " | All |", "|---|---|---|" + "---|" * 5]
    for (kind, lab), d in sorted(agg.items()):
        for split in ("seen", "held"):
            cells = [f"{d[(split, t)][0]}/{d[(split, t)][1]}" for t in timings + ["all"]]
            lines.append(f"| {kind} | {lab} | {split} | " + " | ".join(cells) + " |")
    (a.out / "table.md").write_text("\n".join(lines) + "\n")
    with open(a.out / "per_run.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_run[0]))
        w.writeheader()
        w.writerows(per_run)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
