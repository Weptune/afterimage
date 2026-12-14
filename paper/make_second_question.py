"""Rebuild figures from camera replays and archived prediction tables."""
from pathlib import Path
import json, csv, gzip
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.visual_worlds import trials,observe

D=ROOT/"docs/evidence/second-question/visual"
OUT=ROOT/"paper/figures"
ink,teal,blue,muted="#1b334c","#037867","#2e65a4","#526575"
plt.rcParams.update({"pdf.fonttype":42,"font.size":8,"font.family":"DejaVu Sans","text.color":ink,
                    "axes.labelcolor":ink,"axes.titlecolor":ink,"xtick.color":muted,"ytick.color":muted})


def save(fig,name):
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"{name}.{ext}",dpi=210)
    plt.close(fig)


def collision():
    # Earliest two boards in run 1 with the same predicted code, palette and different first slots.
    with gzip.open(D/"mixture-s1-yaw0.csv.gz","rt") as f:
        rows=list(csv.DictReader(f))
    lookup={}
    for idx,((lay,c),row) in enumerate(zip(((l,c) for l,pair in trials() for c in pair),rows)):
        assert c.id==row["case"]
        key=lay.palette,row["route"]
        if key in lookup and lookup[key][1].route0[0]!=c.route0[0]:
            examples=[lookup[key],(lay,c,idx)]
            break
        lookup.setdefault(key,(lay,c,idx))
    fig=plt.figure(figsize=(7.15,2.55))
    gs=fig.add_gridspec(2,3,width_ratios=[1.24,1.06,1.54],left=.02,right=.966,bottom=.19,
                        top=.79,wspace=.28,hspace=.54)
    for j,(l,c,i) in enumerate(examples):
        ax=fig.add_subplot(gs[j,0])
        img=observe(l,c)[0][1]
        ax.imshow(img[14:34],interpolation="nearest")
        ax.set_axis_off()
        ax.text(.5,-.15,"   ".join(str(n+1) for n in c.route0),transform=ax.transAxes,
                va="top",ha="center",size=9,weight="bold")
        mid=fig.add_subplot(gs[j,1])
        mid.axis("off")
        mid.text(.5,.63,"   ".join(str(int(n)+1) for n in key[1]),size=9.5,weight="bold",color=teal,
                 ha="center",va="center",bbox=dict(facecolor="#e3f4ee",edgecolor="none",pad=5))
        mid.text(.5,.03,f"First slot is {c.route0[0]+1}",ha="center",size=7.4)
    ax=fig.add_subplot(gs[:,2])
    data=json.loads((D/"mixture.json").read_text())
    truth=[data[f"mixture-s{i}-yaw0"]["route_ok"]/14.4 for i in range(1,6)]
    x=np.arange(5)
    ax.bar(x-.18,truth,width=.34,color=blue)
    ax.bar(x+.18,np.full(5,100.),width=.34,color=teal)
    ax.set_xticks(x,list(range(1,6)))
    ax.set_xlabel("Training seed")
    ax.set_yticks([0,50,100],["0%","50%","100%"])
    ax.spines[["right","top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",lw=.4,color="#d9e2e9")
    fig.text(.027,.9,"A   Actual routing boards",weight="bold",size=8.6)
    fig.text(.319,.9,"B   Same stored board",weight="bold",size=8.6)
    fig.text(.641,.9,"C   Exact board",weight="bold",color=blue,size=8.6)
    fig.text(.813,.9,"Opposite pairs",weight="bold",color=teal,size=8.6)
    (OUT/"board_collision.json").write_text(json.dumps(dict(selection="First same-palette seed-1 code collision at slot one",
        indices=[e[2] for e in examples],cases=[e[1].id for e in examples],code=key[1]),indent=2))
    save(fig,"board_collision")


def alignment():
    data=json.loads((D/"mixed.json").read_text())
    info=np.load(D/"alignment_offsets.npz")
    angles=info["angles"]
    degrees=np.unique(angles)
    fig,ax=plt.subplots(figsize=(7.15,2.5))
    fig.subplots_adjust(left=.092,right=.969,bottom=.235,top=.805)
    for name,col,label,symbol in [("raw",muted,"Uncorrected","o"),("single",blue,"Offer only","s"),("multi",teal,"Four observations","^")]:
        rates=[]
        for seed in range(1,6):
            key=f"{name}-s{seed}-mixed"
            with gzip.open(D/(key+".csv.gz"),"rt") as f:
                complete=np.array([int(r["informative"])*int(r["success"]) for r in csv.DictReader(f)])
            both=complete.reshape(-1,2).prod(1)
            assert both.sum()==data[key]["both_complete"]
            rates.append([both[angles==d].mean()*100 for d in degrees])
        rates=np.array(rates)
        ax.fill_between(degrees,rates.min(0),rates.max(0),alpha=.13,color=col,lw=0)
        ax.plot(degrees,rates.mean(0),marker=symbol,ms=4,color=col,lw=1.4,label=label)
    ax.set_xticks([-5,-3,-1,0,1,3,5])
    ax.set_ylim(-3,105)
    ax.set_yticks([0,25,50,75,100])
    ax.set_xlabel("Camera rotation (degrees)")
    ax.set_ylabel("Complete pairs (%)")
    ax.grid(axis="y",color="#d9e2e9",lw=.6)
    ax.legend(loc="lower center",ncol=3,bbox_to_anchor=(.5,1.01),frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    save(fig,"visual_shift")


if __name__=="__main__":
    collision()
    alignment()
