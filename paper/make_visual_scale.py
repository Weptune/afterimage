"""All panels use stored simulator outputs, training traces or evaluated sign codes."""
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import json

src = Path("docs/evidence/visual-scale")
dest = Path("paper/figures")
navy, blue, rust, teal, grey = "#122D44", "#1763A0", "#A63F16", "#006D63", "#647389"
plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"text.color":navy,
                     "axes.labelcolor":navy, "xtick.color":navy, "ytick.color":navy})


def save(fig,name):
    fig.savefig(dest/f"{name}.pdf",metadata={"CreationDate":None})
    fig.savefig(dest/f"{name}.png",dpi=130)
    plt.close(fig)


def losses():
    fig, ax = plt.subplots(figsize=(9.5,3.45))
    fig.subplots_adjust(left=.105,right=.98,top=.83,bottom=.19)
    ax.axvspan(600,1200,facecolor="#F2F6FA")
    ax.axvline(600,color=grey,ls=":")
    for w,name,col in [(96,"112 K",rust),(352,"951 K",navy),(1248,"10.1 M",teal),(2208,"30.6 M",blue)]:
        traces = []
        for seed in (1,2,3):
            key = f"gru{w}_1600_{seed}"
            path = key+("_steps3600" if w==96 else "")+".npz"
            with np.load(src/path) as data:
                z = data["loss"][:1200].reshape(-1,20).mean(1)
                traces.append(z)
            if w==96:
                with np.load(src/(key+".npz")) as orig, np.load(src/path) as more:
                    assert np.array_equal(orig["loss"],more["loss"][:600])
        x = np.arange(1,len(z)+1)*20
        ax.fill_between(x,np.min(traces,0),np.max(traces,0),color=col,alpha=.115)
        ax.plot(x,np.mean(traces,0),lw=2.4,color=col,label=name)
    ax.text(615,.049,"First evaluation",color=grey,fontsize=10)
    ax.set(xlim=(0,1200),ylim=(-.001,.056),ylabel="Latch RGB loss",xlabel="Training update",
           xticks=np.arange(0,1201,200),yticks=np.arange(0,.051,.01))
    ax.spines[["top","right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#DBE4EA",lw=.7)
    ax.legend(ncol=4,loc="lower center",bbox_to_anchor=(.5,1),frameon=False)
    save(fig,"visual_losses")


def prediction():
    fig = plt.figure(figsize=(10.2,4.75))
    root = fig.add_axes([0,0,1,1])
    root.set(xlim=(0,1),ylim=(0,1))
    root.axis("off")
    def text(x,y,s,color=navy,size=12,bold=False,ha="left"):
        root.text(x,y,s,va="center",ha=ha,fontsize=size,color=color,weight="bold" if bold else "normal")
    with np.load(src/"event_full-1.npz") as a, np.load(src/"event_aux-1.npz") as b:
        panels = (a["actual"], a["examples"], b["examples"])
    for k, title in enumerate(("Simulator outcome","Image loss only","Image + latch loss")):
        x = .303+k*.279
        text(x,.94,title,navy,13,True,"center")
        for j,side in enumerate(("Left","Right")):
            text(x+(j-.5)*.132,.84,side,grey,10,False,"center")
    for row,idx in enumerate((0,8)):
        y = .57-row*.409
        text(.007,y+.112,["Left jammed","Right jammed"][row],navy,12,True)
        text(.007,y+.046,"Same signs",grey,10)
        for k,tensor in enumerate(panels):
            x = .303+k*.279
            chosen = tensor[idx,[0,1],7,[7,8],0].argmin()
            for j in range(2):
                pane = fig.add_axes([x+(j-.5)*.132-.062,y,.124,.196])
                pane.imshow(tensor[idx,j].clip(0,1),interpolation="nearest",aspect="auto")
                pane.add_patch(Rectangle((6.5+j,6.5),1,1,fill=False,ec="white",lw=1.2))
                pane.axis("off")
                text(x+(j-.5)*.132,y-.048,f"{tensor[idx,j,7,7+j,0]:.2f}",grey,10,False,"center")
            text(x,y-.108,["Send left","Send right"][chosen],
                 teal if chosen==1-row else rust,11,True,"center")
    save(fig,"visual_forks")


def inspect_pair():
    with np.load(src/"codes-8.npz") as z, np.load(src/"transfer-concat-1.npz") as run:
        chips, panel = z["view"][0], z["panel"][0]
        q = run["8_query"][0]
        assert q>=0 and q==run["8_query"][4096]
        answers = z["actual"][[0,4096],q]
        pred = run["8_learned"][[0,4096]]
        assert np.array_equal(pred,z["jam"][[0,4096]])
    fig=plt.figure(figsize=(10,3.8))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")

    def text(x,y,t,size=12,color=navy,weight="normal",ha="left"):
        ax.text(x,y,t,fontsize=size,ha=ha,va="center",color=color,weight=weight)

    def chip(x,y,code,w=.088,h=.126,mark=False):
        if mark:
            ax.add_patch(Rectangle((x-.005,y-.014),w+.01,h+.028,facecolor=blue))
        for j,ink in enumerate(code):
            ax.add_patch(Rectangle((x+j*w/9,y),w/9+.0002,h,facecolor=["#E61919","#E6A4A4"][int(ink)]))
    text(.014,.94,"A    The recorder and all eight displays agree across both worlds",14,weight="bold")
    chip(.017,.697,panel)
    text(.061,.616,"Recorder",11,navy,"bold","center")
    for j, c in enumerate(chips):
        x=.164+j*.105
        chip(x,.697,c,mark=j==q)
        text(x+.044,.616,str(j+1)+("  check" if j==q else ""),11,blue if j==q else navy,
             "bold" if j==q else "normal","center")
    text(.014,.475,"B    The agent checks bay "+str(q+1)+" before choosing where to repair",14,weight="bold")
    for j,code in enumerate(answers):
        x=.006+j*.5
        ax.add_patch(Rectangle((x,.018),.486,.36,facecolor="#EFF4F8"))
        chip(x+.02,.115,code)
        text(x+.135,.263,"World "+str(j+1),11,grey,"bold")
        text(x+.135,.168,"Matches recorder" if (panel==code).all() else "Different sign",11)
        text(x+.135,.078,"Repair bay "+str(pred[j]+1),12,teal,"bold")
    save(fig,"bay_pair")


if __name__=="__main__":
    losses()
    prediction()
    inspect_pair()
