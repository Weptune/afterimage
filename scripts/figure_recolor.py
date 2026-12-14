"""Figure: the same latch episode before and after repainting the doors, with a frozen model's choice.

Selection rule (deterministic): the first development layout (latch/dev order) whose two doors are
red- and blue-dominant, its first swap case in CASES order, and the green<->blue exchange
(perm_021), which turns the pair into red and green. Rows: original, repainted. Columns: the
fault flash, the recorder panel, the reveal of the current signs (camera input frames), then the
frozen model's probability for each bay and the simulator's correct bay. A second panel shows the
same episode under all six channel permutations.

Reads runs/recolor/v1/model_rows.csv; renders frames with the simulator.

    python -m scripts.figure_recolor --out docs/evidence/recolor-development/recolor_pair.png
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from afterimage.latch_doors import CASES, build, layout_range, libraries
from scripts.recolor_experiment import PERMS, dominant_set, recolor

MODEL = "runs/latch/curriculum/mixed-cmp0-s1729/step-006000.pt"
CHANNEL = {0: "red", 1: "green", 2: "blue"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, default=Path("runs/recolor/v1/model_rows.csv"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = {(r["id"]): r for r in csv.DictReader(open(a.rows)) if r["model"] == MODEL}
    _, dev = libraries()
    layout = next(l for l in layout_range(7_100_000, 48, dev) if dominant_set(l) == {0, 2})
    case = next(c for c in CASES if c.swap == 1)
    variants = [("original", layout, "perm_012"), ("repainted\n(green and blue\nchannels exchanged)", recolor(layout, "perm_021"), "perm_021")]
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.9]))
    for row, (label, lay, t) in enumerate(variants):
        ep = build(lay, case, "send_left")
        r = rows[f"{ep.id}|{t}"]
        for col, (step, title) in enumerate(((lay.event, "fault flash"), (lay.clue, "recorder panel"),
                                             (lay.reveal, "doors after the dark"))):
            ax = axes[row, col]
            ax.imshow(ep.inputs[step], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(f"camera input, frame {step}\n{title}", fontsize=9)
        axes[row, 0].set_ylabel(label, fontsize=9)
        ax = axes[row, 3]
        pr = float(r["p_right"])
        bars = ax.bar(["left bay", "right bay"], [1 - pr, pr], color=["#4c72b0", "#dd8452"])
        ax.set_ylim(0, 1.05)
        safe = int(r["safe_bay"])
        bars[safe].set_edgecolor("black"); bars[safe].set_linewidth(2.5)
        ax.set_title(("model's choice: " + ("left" if pr < 0.5 else "right") + (" bay, correct" if int(r["correct"]) else " bay, WRONG")
                      + f"\nsimulator: {'left' if safe == 0 else 'right'} bay is safe"), fontsize=9)
        ax.tick_params(labelsize=8)
        doms = ", ".join(CHANNEL[c] for c in sorted(dominant_set(lay)))
        axes[row, 2].set_xlabel(f"door paint: {doms}-dominant", fontsize=8)
    fig.suptitle("Same fault, same swap, same clue, same correct bay; only the door paint differs", fontsize=11)
    fig.text(0.01, 0.01, f"Layout {layout.seed}, case {case.name}. Frames are exactly what the model saw; outlined bar = "
             "correct bay (scorer-side truth). Model: frozen mixed-curriculum latch classifier, seed 1729.", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    # All six permutations of the same episode.
    fig, axes = plt.subplots(2, 6, figsize=(13, 4.2))
    for i, perm in enumerate(PERMS):
        lay = recolor(layout, f"perm_{perm}")
        ep = build(lay, case, "send_left")
        r = rows[f"{ep.id}|perm_{perm}"]
        axes[0, i].imshow(ep.inputs[lay.clue]); axes[1, i].imshow(ep.inputs[lay.reveal])
        for ax in axes[:, i]:
            ax.set_xticks([]); ax.set_yticks([])
        doms = "+".join(CHANNEL[c] for c in sorted(dominant_set(lay)))
        verdict = "right" if int(r["correct"]) else "WRONG"
        axes[0, i].set_title(f"channels {perm}: {doms}\nP(right bay)={float(r['p_right']):.2f}  {verdict}", fontsize=8)
    axes[0, 0].set_ylabel("recorder", fontsize=8); axes[1, 0].set_ylabel("doors now", fontsize=8)
    fig.suptitle("One episode under all six consistent channel permutations: the decision is right exactly when a door is blue-dominant",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(a.out.with_name(a.out.stem + "_six.png"), dpi=150)
    print(layout.seed, case.name)


if __name__ == "__main__":
    main()
