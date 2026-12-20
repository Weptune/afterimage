"""All common-menu evaluations by schedule, push and starting position."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def draw(folder):
    ink, grey, hit, miss = "#142b40", "#476174", "#087968", "#dfe6eb"
    fig = plt.figure(figsize=(13, 9), facecolor="white")
    def text(x,y,s,size=11,color=ink,bold=False):
        fig.text(x,y,s,fontsize=size,color=color,weight="bold" if bold else "normal")
    text(.041,.929,"Does the model remember both pushes?",20,bold=True)
    text(.041,.875,"Layout 08    /    Same three shots for every decision    /    100 examples per push",11,grey)
    text(.715,.875,"■  Successful shot",11,hit,True)
    text(.86,.875,"■",11,miss,True)
    text(.879,.875,"No exit",11,grey,True)
    for col, mode in enumerate(("imagined","observed")):
        left = .225+col*.392
        text(left,.788,mode.capitalize()+" first push",14,bold=True)
        for row, name in enumerate(("forward","reverse","alternate","joint")):
            y = .628 - row*.17
            if col==0:
                text(.041,y+.067,["Push 1, then 2","Push 2, then 1","Alternating","Joint"][row],11,bold=True)
                text(.041,y+.033,["Switch at 100","Switch at 100","Switch each step","Both in each update"][row],9,grey)
            history = json.loads((folder/f"{name}_{mode}/history.json").read_text())["history"]
            snapshots = [r for r in history if "common" in r]
            assert [sum(s["trained"]) for s in snapshots]==list(range(0,201,10))
            matrix = np.array([s["common"] for s in snapshots]).reshape(21,4)
            ax = fig.add_axes([left,y,.344,.116])
            for t,values in enumerate(matrix):
                for j,success in enumerate(values):
                    ax.add_patch(Rectangle((t-.46,j-.426),.92,.852,facecolor=hit if success else miss,edgecolor="none"))
            if row < 2:
                ax.axvline(10.5, color=ink, lw=1.6)
            ax.set(xlim=(-.5,20.5),ylim=(3.5,-.5),xticks=[0,5,10,15,20],xticklabels=[0,50,100,150,200],
                   yticks=range(4),yticklabels=["1 · A","1 · B","2 · A","2 · B"])
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=5,colors=grey,labelsize=9)
    text(.041,.055,"The x-axis counts training examples across both pushes. Joint training uses two examples per update. The line marks the switch.",10,grey)
    text(.041,.024,"A and B are starting positions. Four green squares in one column mean all four decisions succeeded at that checkpoint.",10,grey)
    fig.savefig(folder/"two_push.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("runs/gate-b16-two-push"))
    draw(p.parse_args().out)
