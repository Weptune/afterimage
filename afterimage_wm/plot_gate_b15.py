"""Produce the development-set decision figure from the saved B1.5 scores."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(root, family):
    report = json.loads((root / "summary.json").read_text())
    methods = report["methods"]
    with (root / "choices.csv").open(encoding="utf8") as f:
        picks = {(r["method"], int(r["geometry"]), int(r["push"])): int(r["offset_mm"])/10
                 for r in csv.DictReader(f) if int(r["family"]) == family}
    with np.load(root/"truth.npz") as f:
        y = f["rows"][family, :, :, 1]
    u = (y[:, :-2:2] + y[:, 1::2] + y[:, 2::2])/3
    ink, muted, blue, teal, red = "#172b3b", "#536979", "#2963a3", "#0b816f", "#c84927"
    fig = plt.figure(figsize=(12, 6.4), facecolor="#f8fafc")
    def text(x, y, s, size=11, color=ink, bold=False):
        fig.text(x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal")
    text(.045,.92,"Afterimage    /    Can the model choose a successful second shot?",20,bold=True)
    text(.045,.857,f"B1.5    •    {report['layouts']} development layouts    •    {report['contexts']} decisions    •    25 aim points per decision    •    3 execution offsets per aim",12,muted)
    text(.045,.746,"Puck exits after the chosen shot",14,bold=True)
    text(.555,.746,f"Where successful shots move in layout {family:02d}",14,bold=True)
    names=["rgb_geometry","center","lane_rule","dense_mem/imagined","persistent_mem/imagined","action_only_gru/imagined"]
    labels=["RGB geometry","Center","Lane rule","Dense","Afterimage","Action GRU"]
    a=fig.add_axes([.163,.265,.32,.395],facecolor="none")
    vals=[100*methods[n]["success"] for n in names]
    a.barh(range(6),vals,height=.58,color=[teal,muted,muted,blue,red,blue])
    for i,v in enumerate(vals):
        a.text(v+1.5,i,f"{v:.1f}%",va="center",color=ink,fontsize=11)
    a.set(yticks=range(6),yticklabels=labels,xlim=(0,100),xticks=[0,25,50,75,100])
    a.invert_yaxis()
    a.grid(axis="x",color="#e0e6ed")
    a.set_axisbelow(True)
    b=fig.add_axes([.638,.265,.31,.395],facecolor="none")
    for j in range(4):
        for x,v in zip(range(-12,13),u[j]):
            b.bar(x,.58,width=.91,bottom=j-.29,color=["#e3e9ee","#bce7d7","#62c1a1",teal][round(v*3)])
        for name,marker,color in [("rgb_geometry","o",ink),("persistent_mem/imagined","X",red)]:
            b.scatter(picks[name,j//2,j%2],j,marker=marker,s=105,color=color,edgecolors="white",linewidths=1,zorder=3)
    b.set(yticks=range(4),yticklabels=["A · push 1","A · push 2","B · push 1","B · push 2"],
          xticks=np.arange(-12,13,4),xlim=(-12.65,12.65),ylim=(3.65,-.65))
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=8,colors=muted,labelsize=10)
    text(.045,.15,"Mean success (%) across all layouts",11,bold=True)
    text(.045,.098,"Models predict from the starting image and commands.",10,muted)
    text(.045,.061,"The action GRU receives commands alone.",10,muted)
    text(.555,.15,"Aim (cm)",11,bold=True)
    text(.654,.15,"●  RGB geometry",10,ink,True)
    text(.81,.15,"×  Afterimage",10,red,True)
    text(.555,.098,"A and B are different starting positions. Commands match",10,muted)
    text(.555,.061,"within each push. Darker green means more exits.",10,muted)
    fig.savefig(root/"decisions.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/gate-b15/dev"))
    p.add_argument("--family", type=int, default=1)
    args=p.parse_args()
    draw(args.root,args.family)
