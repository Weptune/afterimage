"""Plot the matched-geometry intervention from the frozen results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path("runs/gate-b15/dev")
diag = root.parent/"diagnostics"
family = 1
truth = np.load(root/"truth.npz")["rows"][family,...,1]
p = np.load(diag/"persistent_mem_imagined.npz")["pred"][family,...,0]
xy = np.array(json.loads((root/"dataset.json").read_text())["families"][family]["hidden_xy"])
fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.4), sharex=True)
ink, muted, teal, orange = "#162839", "#526675", "#067c6b", "#c24719"
fig.patch.set_facecolor("#f9fbfd")
fig.subplots_adjust(left=.095,right=.955,bottom=.17,top=.76,hspace=.50)
fig.text(.045,.90,"Same commands, different starting positions",size=19,color=ink,weight="bold")
fig.text(.045,.83,"Layout 01   /   Push 1      •      Actual exit frequency",size=11,color=teal,weight="bold")
fig.text(.53,.83,"Afterimage exit score",size=11,color=orange,weight="bold")
x = np.arange(-12,13)
def avg(a):
    return (a[:-2:2]+a[1::2]+a[2::2])/3
for j,ax in enumerate(axes):
    i=2*j
    ax.set_facecolor("#f9fbfd")
    ax.bar(x,avg(truth[i]),width=.94,color=teal,alpha=.75)
    ax.plot(x,avg(p[i]),"-o",ms=3,lw=2.3,color=orange)
    ax.set(ylim=(0,1.08),xlim=(-12.7,12.7),yticks=[0,.5,1],yticklabels=["0","50%","100%"],xticks=np.arange(-12,13,2))
    ax.tick_params(length=0,labelcolor=muted,pad=6)
    offset = xy[i,1]*100
    label = "near center" if abs(offset)<.05 else f"at {offset:+.1f} cm"
    ax.set_title(f"Start {'AB'[j]}     /     Hidden puck {label}",loc="left",fontsize=11,weight="bold",color=ink)
    ax.spines[:].set_visible(False)
    ax.axhline(0,color=muted,lw=.7)
fig.text(.52,.034,"Second-shot offset (cm)    •    Each point averages three aim perturbations",ha="center",color=muted,size=10)
fig.savefig(diag/"geometry.png",dpi=140)
plt.close(fig)
