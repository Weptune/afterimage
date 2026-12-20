"""Plot the paired B1.6 experiment using both runs' saved predictions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(folder):
    paired = json.loads((folder/"paired.json").read_text())
    old, new = paired["curves"]
    final = paired["comparisons_by_step"]["1160"]
    assert list(old) == list(new)
    x = np.array(list(old), int)
    ink, muted, grey, blue, orange = "#13293d", "#4c6174", "#e0e6eb", "#1455b1", "#a54420"
    fig = plt.figure(figsize=(13.5, 7.3), facecolor="white")
    def label(x, y, s, size=11, color=ink, bold=False):
        fig.text(x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal")

    label(.044,.924, "Afterimage   /   What changed with counterfactual supervision?", 20, bold=True)
    label(.044,.868, "Eight training layouts   •   Same seed and batches   •   1,160 updates", 11, muted)
    label(.684,.868, "■  Original loss", 11, orange, True)
    label(.822,.868, "■  Added ranking loss", 11, blue, True)
    for xpos, title, sub in [
            (.094, "Which position wins?", "79 shots where moving the puck flips the result"),
            (.415, "Both positions solved", "13 pairs that require different training shots"),
            (.732, "New aims at 1,160 updates", "Mean success with ±5 mm execution error")]:
        label(xpos,.776, title, 13, bold=True)
        label(xpos,.732, sub, 9, muted)
    for row, mode in enumerate(("imagined", "observed")):
        y = .463 - row*.291
        fig.text(.023, y+.104, mode.capitalize(), rotation=90, fontsize=12,
                 va="center", weight="bold", color=ink)
        for col, left in enumerate((.094, .415, .732)):
            ax = fig.add_axes([left, y, .243, .214])
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6, labelsize=9, colors=muted)
            ax.set_axisbelow(True)
            if col < 2:
                ax.grid(axis="y", color=grey, linewidth=.7)
                ax.set(xlim=(105,1200), xticks=x[1::2])
                ax.axvline(580, ls=":", color=muted, lw=1)
                if col == 0:
                    ax.set(ylim=(-3,103), yticks=[0,25,50,75,100],
                           yticklabels=["0%","25%","50%","75%","100%"])
                    ax.axhline(50, color=muted, lw=.9, ls="--")
                else:
                    ax.set(ylim=(-.7,13.7), yticks=[0,3,6,9,13])
                for data, color, mark in ((old,orange,"s"), (new,blue,"o")):
                    series = [v[mode] for v in data.values()]
                    values = [v["exit_geometry"]["ordering"]*100 if col==0
                              else v["both_solved"] for v in series]
                    ax.plot(x, values, color=color, marker=mark, lw=2.1,
                            ms=8 if mark=="s" else 5)
                if row == 1:
                    ax.set_xlabel("Optimizer updates", fontsize=10, color=muted, labelpad=8)
            else:
                ax.set(xticks=[0,25,50,75,100], xlim=(0,115), ylim=(-.6,2.8), yticks=[])
                ax.grid(axis="x", color=grey, linewidth=.7)
                for s, sy, title in (("train",1.6,"Familiar layouts"), ("val",.15,"Validation layouts")):
                    v = final[s+"_"+mode]["success"]
                    ax.text(0,sy+.66,title,color=ink,fontsize=10)
                    for key, dy, color in (("control",.24,orange),("ranked",-.24,blue)):
                        a = v[key]*100
                        ax.barh(sy+dy, a, height=.36, color=color)
                        ax.text(a+2,sy+dy,f"{a:.1f}%",color=ink,fontsize=9,va="center")
    label(.044,.046,"Imagined uses the initial image and commands. Observed also sees the first push. The second training block begins after update 580.",10,muted)
    fig.savefig(folder/"comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("runs/gate-b16-eight-ranked/eval"))
    draw(p.parse_args().folder)
