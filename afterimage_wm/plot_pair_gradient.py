"""Plot decision margins for both fit recipes without smoothing."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .fit_one_pair import OUT


def draw():
    fig = plt.figure(figsize=(12.4,5.45), facecolor="white")
    ink, muted, blue, orange = "#172c40","#526979","#1558b6","#ba4b20"
    fig.text(.055,.89,"Can the model reverse its choice when the puck moves?",
             fontsize=20, weight="bold", color=ink)
    fig.text(.055,.811,"One matched pair   /   Same push   /   Two candidate shots at −82.4 mm and +15.0 mm",
             fontsize=12,color=muted)
    for i, mode in enumerate(("imagined","observed")):
        ax = fig.add_axes([.073+i*.496,.262,.395,.388])
        for folder,color in (("pair",blue),("control",orange)):
            history = json.loads((OUT/folder/"pair.json").read_text())["modes"][mode]["history"]
            z = np.array([r["logits"] for r in history])
            margins = np.minimum(z[:,0,0]-z[:,0,1],z[:,1,1]-z[:,1,0])
            ax.plot(range(len(z)), margins, color=color, lw=1.9)
        ax.axhline(0,color=ink,lw=1)
        ax.spines[:].set_visible(False)
        ax.set_title(mode.capitalize()+" first push",loc="left",color=ink,weight="bold",pad=13)
        ax.set(xlim=(0,100),xticks=[0,20,40,60,80,100],ylim=(-6,15),yticks=[-4,0,4,8,12])
        ax.axhspan(-6,0, color="#fff0e9",zorder=-2)
        ax.tick_params(length=0,pad=6,labelsize=10,colors=muted)
        ax.set_xlabel("Optimizer updates",labelpad=7,color=muted)
        ax.grid(axis="y",lw=.5,color="#dce3ea")
    fig.text(.055,.095,"■  Ranking only",fontsize=11,color=blue,weight="bold")
    fig.text(.218,.095,"■  Ranking and rollout losses",fontsize=11,color=orange,weight="bold")
    fig.text(.055,.032,"Each line shows the smaller of the two correct-shot logit margins. Above zero, both starting positions get the right shot.",
             fontsize=10.5,color=muted)
    fig.savefig(OUT/"pair.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    draw()
