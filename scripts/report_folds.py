"""Collect three-fold carousel results from raw rows into one table and a generalization matrix.

Sources (each run directory holds rows.csv written by its trainer):
  runs/carousel/structured/f<fold>-<model>-i<seed>/   structured (rotation), learned transition, unstructured
  runs/carousel/folds/<identity>-f<fold>-<targets>-i<seed>/  RGB sequence classifiers
  runs/carousel/symbolic/v1/rows.csv                   perfect-perception learners and references

Every number is recomputed from rows with scripts/carousel_score.py (RGB and structured) or the
symbolic summary logic; a release table refuses to build if an expected run is missing
(--expect lists run globs and their required count).

Outputs: folds_table.md, folds_long.csv (one row per model x fold x seed x subset), and
generalization_matrix.png (decisive-case accuracy per (order, flash bay, photo bay) cell, with
held-out cells outlined, one panel per model family; values are means over seeds of the run's
own fold for held-out cells and over all runs for seen cells).

    python -m scripts.report_folds --out docs/evidence/carousel-folds-development
"""

import argparse
import csv
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.carousel_score import score

FOLD_PAIRS = ({0, 1}, {0, 2}, {1, 2})


def run_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def collect(args):
    records = []          # (family, fold, seed, subset, metric, value, n)
    cells = defaultdict(list)   # family -> list of (order, f, j, held, correct)
    specs = []
    for d in sorted(glob.glob("runs/carousel/structured/*f*-*-i*/rows.csv")):
        m = re.search(r"/(?:pilot-)?f(\d)-([\w-]+?)-i(\d+)/", d)
        specs.append((d, int(m.group(1)), int(m.group(3)), m.group(2)))
    for d in sorted(glob.glob("runs/carousel/folds/*-f*-*-i*/rows.csv")):
        m = re.search(r"/(\w+)-f(\d)-(\w+)-i(\d+)/", d)
        specs.append((d, int(m.group(2)), int(m.group(4)), f"rgb-{m.group(1)}-{m.group(3)}"))
    for path, fold, seed, family in specs:
        summary = score(path)
        rows = run_rows(path)
        for ck in summary:                       # score() validated the rows; pairs are recomputed below
            fam = family if ":" not in ck else (f"{family}:{ck.split(':')[1]}" if family == "structured" or family == "learned" else family)
            pairs = defaultdict(dict)
            for r in rows:
                if r["checkpoint"] == ck and r["family"] == "opposite" and r["decisive"] == "1":
                    pairs[r["pair"]][r["which"]] = r
            for subset, want in (("seen", "0"), ("held", "1")):
                v = [int(p["a"]["repair_correct"] == "1" and p["b"]["repair_correct"] == "1") for p in pairs.values()
                     if p["a"][f"held_fold{fold}"] == want]
                records.append((fam, fold, seed, subset, "both_repair_pairs", float(np.mean(v)), len(v)))
            for r in rows:
                if r["checkpoint"] != ck or r["family"] != "opposite" or r["decisive"] != "1":
                    continue
                cells[fam].append((int(r["order"]), int(r["fault_bay"]), int(r["clue_bay"]), r[f"held_fold{fold}"] == "1",
                                   int(r["repair_correct"])))
    rows = []
    for sym in (Path("runs/carousel/symbolic/v1/rows.csv"), Path("runs/carousel/symbolic/circular/rows.csv")):
        if sym.exists():
            rows += [r for r in run_rows(sym) if not (sym.parent.name == "circular" and r["model"] != "circular")]
    if rows:
        groups = defaultdict(lambda: defaultdict(dict))
        for r in rows:
            groups[(r["model"], int(r["fold"]), int(r["seed"]))][r["pair"]][r["which"]] = r
            if r["decisive"] == "1":
                cells[f"symbolic-{r['model']}"].append((int(r["order"]), int(r["fault_bay"]), int(r["clue_bay"]),
                                                       r["held"] == "1", int(r["correct"])))
        for (model, fold, seed), pairs in groups.items():
            for subset, want in (("seen", "0"), ("held", "1")):
                v = [int(p["a"]["correct"] == "1" and p["b"]["correct"] == "1") for p in pairs.values()
                     if p["a"]["decisive"] == "1" and p["a"]["held"] == want]
                # "seen" here means not held out in this fold, matching the trained-run convention below
                records.append((f"symbolic-{model}", fold, seed, subset, "both_repair_pairs", float(np.mean(v)), len(v)))
    return records, cells


def table(records):
    by = defaultdict(lambda: defaultdict(list))
    for fam, fold, seed, subset, metric, value, n in records:
        by[fam][(fold, subset)].append((seed, value))
    lines = ["| Model | " + " | ".join(f"fold {f} {s}" for f in range(3) for s in ("seen", "held")) + " |",
             "|---|" + "---:|" * 6]
    for fam in sorted(by):
        cells = []
        for f in range(3):
            for s in ("seen", "held"):
                v = sorted(by[fam].get((f, s), []))
                cells.append("" if not v else f"{100 * np.mean([x for _, x in v]):.0f} ({len(v)})")
        lines.append(f"| {fam} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def matrix(cells, path, families):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fams = [f for f in families if f in cells]
    fig, axes = plt.subplots(1, len(fams), figsize=(2.6 * len(fams), 3.2), squeeze=False)
    for ax, fam in zip(axes[0], fams):
        img = np.full((6, 3), np.nan)
        held_cells = set()
        acc = defaultdict(list)
        for s, f, j, held, ok in cells[fam]:
            r = (0 if s == 1 else 3) + f
            if held:
                held_cells.add((r, j))
                acc[(r, j, True)].append(ok)
            else:
                acc[(r, j, False)].append(ok)
        for r in range(6):
            for j in range(3):
                if r % 3 == j:
                    continue
                key = (r, j, (r, j) in held_cells)
                vals = acc.get((r, j, True)) if (r, j) in held_cells else acc.get((r, j, False))
                if vals:
                    img[r, j] = np.mean(vals)
        ax.imshow(img, vmin=0, vmax=1, cmap="RdYlGn")
        for r in range(6):
            for j in range(3):
                if r % 3 == j:
                    ax.text(j, r, "easy", ha="center", va="center", fontsize=6, color="gray")
                elif not np.isnan(img[r, j]):
                    ax.text(j, r, f"{100 * img[r, j]:.0f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"j={j}" for j in range(3)], fontsize=7)
        ax.set_yticks(range(6)); ax.set_yticklabels([f"{'+' if r < 3 else '-'} f={r % 3}" for r in range(6)], fontsize=7)
        ax.set_title(fam, fontsize=8)
    fig.suptitle("Decisive-episode accuracy (%) by orientation, flash bay f and photo bay j. Each cell: held out in exactly one fold;\n"
                 "value = accuracy of the runs for which the cell was held out", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--expect", nargs="*", default=[], help="GLOB=COUNT pairs that must be present")
    a = p.parse_args()
    for spec in a.expect:
        pattern, count = spec.rsplit("=", 1)
        found = len(glob.glob(pattern))
        if found != int(count):
            raise SystemExit(f"incomplete: {pattern} has {found} runs, expected {count}")
    a.out.mkdir(parents=True, exist_ok=True)
    records, cells = collect(a)
    with open(a.out / "folds_long.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "fold", "seed", "subset", "metric", "value", "n"])
        w.writerows(records)
    text = table(records)
    (a.out / "folds_table.md").write_text("Both repair choices right on decisive matched pairs, % (number of runs). "
                                          "'seen' = pairs whose case was trained; 'held' = the fold's held-out pairs.\n\n" + text + "\n")
    print(text)
    fams = ["symbolic-mlp", "symbolic-gru", "rgb-fixed-components", "unstructured", "structured:joint", "learned:joint"]
    matrix(cells, a.out / "generalization_matrix.png", fams)


if __name__ == "__main__":
    main()
