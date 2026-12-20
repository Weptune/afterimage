"""Fixed-window success and transfer to new aim commands on layout 08."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def draw(folder):
    result=json.loads((folder/"summary.json").read_text())
    tail=json.loads((folder/"setup.json").read_text())["tail"]
    ink="#122e43"
    grey="#53677a"
    shades=["#f2dcd3","#f6eade","#e5ecf1","#b1ddd5","#087568"]
    fig=plt.figure(figsize=(13.2,7.25),facecolor="white")
    def label(x,y,txt,size=11,color=ink,bold=False,ha="left"):
        fig.text(x,y,txt,fontsize=size,color=color,fontweight="bold" if bold else "normal",
                 va="center",ha=ha)
    label(.04,.924,"Does the model keep all four decisions correct?",21,bold=True)
    label(.04,.85,"Layout 08   /   Joint training   /   Each cell counts successful situations out of four",12,grey)
    groups=[("Imagined · run 1","imagined_1"),("Imagined · run 2","imagined_2"),
            ("Observed","observed_1")]
    for i,(name,key) in enumerate(groups):
        y=.59-i*.17
        label(.04,y+.019,name,11,bold=True)
        label(.19,y+.049,"Ranking only",10,grey)
        label(.19,y-.025,"+ Choice loss",10,ink,True)
    for j,(title,key) in enumerate([("3 training shots","common"),("11 shots","all"),
                                     ("25 grid aims","grid"),("25 fresh","fresh")]):
        x=.31+j*.197
        w=.176 if j<3 else .066
        label(x+w/2,.765,title,11,ink,True,"center")
        steps=tail if j<3 else [100]
        for i,step in enumerate(steps):
            label(x+w*(i+.5)/len(steps),.716,str(step),9,grey,ha="center")
        for row,(_,suffix) in enumerate(groups):
            for a,arm in enumerate(["control","choice"]):
                run=result["methods"][arm+"_"+suffix]
                y=.639-row*.17-a*.074
                for k,t in enumerate(steps):
                    if key=="fresh":
                        value=run["fresh"]["perfect"]
                    elif key=="grid":
                        value=run["grid"][str(t)]["perfect"]
                    else:
                        value=run["audit"]["menus"][str(t)][key]["solved"]
                    width=w/len(steps)
                    fig.add_artist(Rectangle((x+width*k+.001,y-.034),width-.002,.068,
                                   transform=fig.transFigure,facecolor=shades[value],edgecolor="none"))
                    label(x+width*(k+.5),y,str(value),12,"white" if value==4 else ink,True,"center")
    label(.04,.125,"Column labels show training updates. Dark green means all four situations succeeded at that update.",10.5,grey)
    label(.04,.079,"On the grid and fresh menus, each chosen aim must work at −5, 0 and +5 mm to count. The fresh menu was scored only at the end.",10.5,grey)
    fig.savefig(folder/"stability.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("runs/gate-b16-joint-choice"))
    draw(parser.parse_args().out)
