"""Visualize the distinction between a physical move and its observable effect."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
runs=json.loads((ROOT/"docs/evidence/memory-action/transfer.json").read_text())
assert len(runs)==5
op=runs[0]["operators"][1]
assert op["decoded"]==[1,2,3,0] and op["exchange"]==[0,2]
plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":8})
fig,(left,right)=plt.subplots(1,2,figsize=(7.25,2.65),gridspec_kw={"width_ratios":[1.04,1]})
fig.subplots_adjust(left=.02,right=.97,bottom=.18,top=.78,wspace=.31)
blue="#215fa0"
green="#007668"
ink="#132e46"
left.set_xlim(0,7)
left.set_ylim(-.36,3.05)
left.axis("off")
left.set_title("A   Different moves, same opposite bays",loc="left",weight="bold",fontsize=9,color=ink,pad=12)
for i,(label,order) in enumerate([("Start","ABCD"),("Simulator","CBAD"),("Learned","BCDA")]):
    y=2.54-i*1.1
    left.text(0,y,label,ha="left",va="center",fontsize=8.2)
    for j,k in enumerate(order):
        x=2.5+j*1.17
        if i==0:
            left.text(x,y+.53,str(j+1),color="#516676",ha="center",va="center",fontsize=7)
        col=blue if k in "AC" else "#b65117"
        left.scatter(x,y,s=300,c=col,marker="o" if k in "AC" else "s")
        left.text(x,y,k,color="white",ha="center",va="center",weight="bold")
left.text(0,-.34,"Matching symbols mark opposite wheel slots.",fontsize=7.2,color="#516676")
right.set_title("B   Net reward after longer sequences",loc="left",weight="bold",fontsize=9,color=ink,pad=12)
ds=[0,2,4,8,16,32]
x=np.arange(len(ds))
for mode,c in [("soft",blue),("hard",green)]:
    ys=np.array([[r["results"][f"{mode}-{d}"]["net"] for d in ds] for r in runs])
    if mode=="soft":
        for y in ys:
            right.plot(x,y,lw=.65,color=c,alpha=.25)
        right.plot(x,ys.mean(0),"-o",color=c,lw=1.8,ms=4)
    else:
        right.plot(x,ys.mean(0),"--",color=c,lw=1.7)
right.set_xticks(x,ds)
right.set_xlabel("Cable exchanges")
right.set_ylim(.34,1.05)
right.set_yticks([.4,.65,.9])
right.set_axisbelow(True)
right.grid(axis="y",color="#d3dee7",lw=.6)
right.spines[["top","right"]].set_visible(False)
right.text(3.3,.95,"Rounded",color=green,weight="bold")
right.text(.25,.78,"Original",color=blue,weight="bold")
right.text(.25,.43,"No history",color="#516676")
for suffix in ("pdf","png"):
    fig.savefig(ROOT/f"paper/figures/transfer.{suffix}",dpi=210)
