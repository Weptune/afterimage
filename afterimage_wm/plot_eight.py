"""Learning curve and one fixed matched example from the eight-layout run."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .score_eight import exact_inputs


def draw(folder):
    metrics = json.loads((folder/"metrics.json").read_text())
    curve = metrics["curve"]
    exact = metrics["exact"]
    labels, aims = exact_inputs(metrics["ids"])
    with np.load(folder/"step1160.npz") as source:
        p = source["imagined"][0, ..., 0]
    ink, grey, blue, orange, green = "#12263b", "#526879", "#195eb3", "#bc4a24", "#087760"
    fig = plt.figure(figsize=(12.8, 6.3), facecolor="white")
    def text(x, y, msg, size=11, color=ink, weight="normal"):
        fig.text(x, y, msg, fontsize=size, color=color, weight=weight)
    text(.06,.91,"Can Afterimage fit eight layouts?", 21,weight="bold")
    text(.06,.845,"352 training trajectories    /    11 exact shots per situation    /    28 of 32 situations have a successful shot",12,grey)
    text(.06,.739,"Successful choices during training",14,weight="bold")
    text(.554,.739,"Same push, different puck positions",14,weight="bold")
    text(.06,.684,"All 32 situations, including four with no solution",10,grey)
    text(.554,.684,"Layout 08, push 1   /   Final imagined exit probabilities",10,grey)
    ax = fig.add_axes([.088,.284,.364,.34])
    x = list(map(int, curve))
    ax.set(xticks=x[1::2], yticks=[0,5,10,15,20,25,28], ylim=(-1,29), xlim=(80,1225))
    ax.axhline(28, color=green, lw=1.3)
    ax.axhline(32*exact["center"], color=grey, ls="--", lw=1.3)
    ax.axvline(580,color="#cbd5dd",lw=1.2)
    ax.text(620,24.7,"Second training block",fontsize=9,color=grey)
    for mode, color, symbol in (("observed",orange,"s"), ("imagined",blue,"o")):
        ax.plot(x,[v[mode]["solved"] for v in curve.values()],marker=symbol,
                ms=8 if mode=="observed" else 5,color=color,lw=2)
    ax.set_xlabel("Optimizer updates",color=grey,labelpad=9)
    ax.grid(axis="y",color="#e7ebef",lw=.6)
    ax.set_axisbelow(True)
    order = np.argsort(aims[0])
    aims_mm = aims[0, order]
    bx = fig.add_axes([.592,.284,.36,.34])
    for row, color, y in ((0,blue,85),(2,orange,65)):
        hit = labels[0,row,order,1]
        bx.scatter(aims_mm, np.full(11,y), c=np.where(hit,color,"#d7dfe6"),marker="s",s=55)
        bx.plot(aims_mm,100*p[row,order],color=color,marker="o" if row==0 else "x",lw=1.6,
                linestyle="-" if row==0 else "--",ms=5)
    bx.set(xlim=(-132,132),ylim=(0,100),xticks=[-100,-50,0,50,100],
           yticks=[0,20,40,65,85],yticklabels=["0%","20%","40%","B","A"])
    bx.axhline(50, color="#d7dfe6", lw=1)
    bx.set_xlabel("Lateral aim (mm)",color=grey,labelpad=9)
    for panel in (ax,bx):
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=6, labelsize=10, colors=grey)
    text(.06,.121,"●  Imagined",10,blue,"bold")
    text(.18,.121,"■  Observed",10,orange,"bold")
    text(.30,.121,"--  Nearest center",10,grey,"bold")
    text(.06,.066,"The green line marks the 28 achievable successes.",10,grey)
    text(.554,.121,"■  Position A",10,blue,"bold")
    text(.683,.121,"■  Position B",10,orange,"bold")
    text(.808,.121,"Gray means no exit.",10,grey)
    text(.554,.066,"Colored squares mark actual exits. Lines show model scores.",10,grey)
    fig.savefig(folder/"fit.png",dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("runs/gate-b16-eight/eval"))
    draw(p.parse_args().folder)
