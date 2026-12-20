"""Show all 32 validation geometry comparisons, with no example selection."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(folder):
    v = json.loads((folder/"metrics.json").read_text())["val"]
    ink, grey, blue, orange, green = "#15283c", "#52687a", "#165cba", "#bd5426", "#097661"
    grid = "#dee5eb"
    fig = plt.figure(figsize=(12, 7.3), facecolor="white")
    def text(x, y, msg, size=11, color=ink, bold=False):
        fig.text(x, y, msg, fontsize=size, color=color, weight="bold" if bold else "normal")

    text(.055, .93, "Does the model adapt when the puck moves?", 21, bold=True)
    text(.055, .875, "B1.6 validation   /   16 layouts   /   64 decisions   /   Same architecture and update budget", 12, grey)
    text(.055, .785, "Successful second shots", 14, bold=True)
    text(.535, .785, "Change in predicted contact location", 14, bold=True)
    text(.055, .74, "Mean across three execution offsets per aim", 10, grey)
    text(.535, .74, "Only the starting position changes in each pair.", 10, grey)
    ax = fig.add_axes([.186, .265, .255, .424])
    methods = v["methods"]
    labels = ["B1 imagined", "Pilot imagined", "B1 observed", "Pilot observed", "Commands¹", "RGB rule", "Simulator"]
    vals = [methods[f"{m}_{mode}"]["success"] for mode in ("imagined", "observed")
            for m in ("old", "pilot")] + [v["command_ceiling"], v["rgb"], v["oracle"]]
    ys = np.array([0, 1, 2.5, 3.5, 5, 6, 7])
    ax.barh(ys, np.array(vals)*100, height=.67, color=[orange, blue]*2 + [grey, green, grey])
    for y, value in zip(ys, vals):
        ax.text(value*100+2, y, f"{value:.1%}", fontsize=10, va="center", color=ink)
    ax.set(yticks=ys, yticklabels=labels, ylim=(7.7,-.7), xlim=(0,108), xticks=[0,25,50,75,100])
    ax.grid(axis="x", color=grid)
    ax.set_axisbelow(True)

    hidden = np.asarray(v["hidden_y_mm"])
    def delta(arr):
        return (arr[:, 2:] - arr[:, :2]).flatten()
    true = delta(hidden)
    order = np.argsort(abs(true))
    for i, mode in enumerate(("imagined", "observed")):
        panel = fig.add_axes([.588, .513-.214*i, .355, .14])
        x = np.arange(len(true))
        panel.axhline(0, color=grid)
        panel.plot(x, abs(true)[order], color=green, linewidth=2)
        for tag, color, marker in (("old", orange, "x"), ("pilot", blue, "o")):
            centers = np.array(methods[f"{tag}_{mode}"]["localization"]["centers_mm"])
            shift = delta(centers)*np.sign(true)
            panel.scatter(x + (-.19 if tag=="old" else .19), shift[order],
                          s=14, color=color, marker=marker, zorder=4)
        panel.set(xlim=(-.8,len(x)-.2), xticks=[], yticks=[0, 100], ylim=(-65, max(160, abs(true).max()+10)))
        # Keep every outlier in view even if forecasts reverse direction.
        lo, hi = panel.dataLim.ymin, panel.dataLim.ymax
        panel.set_ylim(min(-65,lo-10), max(160,hi+10))
        panel.set_title(mode.capitalize()+" push", loc="left", fontsize=10, color=ink, fontweight="bold")
        panel.set_ylabel("mm", fontsize=9, color=grey)
    for axis in fig.axes:
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=6, labelsize=10, colors=grey)
    text(.588, .247, "32 matched pairs ordered by physical displacement", 9, grey)
    text(.055, .16, "¹ Best common aim for each pair, using hindsight.", 10, grey)
    text(.055, .113, "Imagined uses the initial frame and commands.", 10, grey)
    text(.055, .073, "Observed also sees the first push.", 10, grey)
    text(.535, .16, "×  B1", 11, orange, True)
    text(.625, .16, "●  Pilot", 11, blue, True)
    text(.72, .16, "—  Actual hidden displacement", 10, green, True)
    text(.535, .113, "Dots show shifts in the center of predicted contact scores.", 10, grey)
    text(.535, .073, "Zero means no shift. Negative means the wrong direction.", 10, grey)
    fig.savefig(folder/"validation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("runs/gate-b16-pilot/eval"))
    draw(p.parse_args().folder)
