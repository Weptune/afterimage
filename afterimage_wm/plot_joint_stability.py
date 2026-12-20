"""Final-window decision counts for the three experiments and matched controls."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .fit_joint_stability import OUT,TAIL

LABELS=dict(control="Original",lower="One-third rate",select="Input + attention",dynamics="Dynamics")
MODES={"imagined_1":"Imagined · 1","imagined_2":"Imagined · 2","observed_1":"Observed"}


def draw(folder):
    result=json.loads((folder/"summary.json").read_text())
    ink,muted="#112e45","#456177"
    palette=["#f6cfc3","#f6e9dd","#eaf0f5","#b8e0d9","#00745f"]
    fig=plt.figure(figsize=(14,8.5),facecolor="white")
    def label(x,y,text,size=11,c=ink,bold=False,align="left"):
        fig.text(x,y,text,va="center",ha=align,fontsize=size,color=c,
                 fontweight="bold" if bold else "normal")
    label(.036,.935,"How often did each model solve all four situations?",20,bold=True)
    label(.036,.88,"Layout 08   /   Same starting model and ranking objective   /   Scores out of 4 at each of the final five checks",12,muted)
    sections=[("3 training shots","common"),("11 shots","all"),("25 grid aims","grid"),("25 new aims","novel")]
    for col,(title,key) in enumerate(sections):
        x=.272+.175*col
        label(x+.079,.804,title,12,bold=True,align="center")
        for i,t in enumerate(TAIL):
            label(x+.032*(i+.5),.759,str(t),10,muted,align="center")
        for j,(suffix,title) in enumerate(MODES.items()):
            y=.705-j*.212
            if col==0:
                label(.036,y-.072,title,11,bold=True)
            for k,(arm,name) in enumerate(LABELS.items()):
                v=result["methods"][f"{arm}_{suffix}"]["verdict"]
                counts=v["last_five"][key] if key in ("common","all") else v["perfect_grid" if key=="grid" else "novel_perfect"]
                row=y-k*.046
                if col==0:
                    label(.15,row,name,10,muted if k==0 else ink)
                for i,n in enumerate(counts):
                    fig.add_artist(Rectangle((x+i*.032,row-.021),.030,.042,
                                             transform=fig.transFigure,facecolor=palette[n],edgecolor="none"))
                    label(x+i*.032+.015,row,str(n),11,"white" if n==4 else ink,True,"center")
    label(.036,.078,"For each 25-aim menu, a situation counts only if the pick works at −5, 0 and +5 mm. Dark green marks a perfect checkpoint.",10.5,muted)
    label(.036,.039,"The two imagined runs repeat the same setup. The observed model sees the executed first push. All four situations use one layout.",10.5,muted)
    fig.savefig(folder/"stability.png",dpi=135)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    draw(parser.parse_args().out)
