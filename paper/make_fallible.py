"""Plots from paid reference receipts. No generated or decorative scene images."""
import json
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

src = Path("docs/evidence/fallible-reference")
dest = Path("paper/figures")
navy, blue, rust, teal, grey = "#122D44", "#1763A0", "#A63F16", "#006D63", "#647389"
plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"text.color":navy,
                     "axes.labelcolor":navy, "xtick.color":navy, "ytick.color":navy})


def save(fig,name):
    fig.savefig(dest/f"{name}.pdf",metadata={"CreationDate":None})
    fig.savefig(dest/f"{name}.png",dpi=130)
    plt.close(fig)


def witness():
    with np.load(src/"outside-k2-c3.npz") as f:
        r = f["receipts"][6,[0,2],0,0]
        actions = f["actions"][6,[0,2],0,0]
        guesses = f["guesses"][6,[0,2],0,0]
        assert r.tolist()==[[33,2,3,0],[34,2,3,0]]
        assert np.array_equal(guesses,f["truth"][[0,2],0,0])
    fig = plt.figure(figsize=(10,3.35))
    ax = fig.add_axes([0,0,1,1])
    ax.axis("off")
    ax.set(xlim=(0,1),ylim=(0,1))
    def text(x,y,label,size=12,c=navy,bold=False,align="center"):
        ax.text(x,y,label,va="center",ha=align,fontsize=size,color=c,weight="bold" if bold else "normal")
    text(.012,.93,"The same two candidate answers can require opposite repairs",15,navy,True,"left")
    columns = [.277,.453,.622,.84]
    for x,s in zip(columns,["Excluded bay","Bay A","Bay B","Repair choice"]):
        text(x,.761,s,12,blue if x==columns[0] else navy,True)
    for i,y in enumerate([.565,.305]):
        ax.add_patch(Rectangle((.008,y-.112),.984,.224,color="#F0F4F8",lw=0))
        ax.add_patch(Rectangle((.197,y-.112),.16,.224,color="#DDECF6",lw=0))
        text(.022,y+.037,["Usually right","Usually reversed"][i],11,navy,True,"left")
        text(.022,y-.044,["90% agreement","10% agreement"][i],10,grey,False,"left")
        for j,x in enumerate(columns[:3]):
            text(x,y,["No","Yes"][(r[i,j]-1)%2],14,blue if j==0 else navy,True)
        text(.84,y+.038,"Bay "+("A" if guesses[i]==0 else "B"),13,teal,True)
        text(.84,y-.047,["Use the replies","Ignore","Invert the replies"][actions[i]],10,teal)
        ax.add_patch(FancyArrowPatch((.69,y),(.742,y),arrowstyle="->",mutation_scale=12,color=grey))
    text(.277,.081,"Different answers",10,blue,True)
    text(.536,.081,"Identical answers",10,grey,True)
    save(fig,"trust_witness")


def recovery():
    with np.load(src/"outside-k2-c3.npz") as data:
        accuracy = (data["guesses"][:,3]==data["truth"][3]).mean(1)
        inverted = (data["actions"][6,3]==2).mean(0)
    fig,axs=plt.subplots(1,2,figsize=(10.2,3.55))
    fig.subplots_adjust(left=.078,bottom=.20,right=.987,top=.84,wspace=.27)
    ticks = np.arange(-5,13)
    ax = axs[0]
    ax.set_title("A   The sensor reverses without warning",loc="left",fontsize=11.5,weight="bold")
    ax.axvspan(-.5,12,color="#F0F4F7")
    ax.axvline(-.5,color=grey,linestyle=":")
    for values,color,style,title in [(accuracy[6],blue,"-","Correct repair"),
                                      (inverted,rust,"--","Chose to invert")]:
        ax.plot(ticks,100*values[48+ticks],color=color,ls=style,marker="o",ms=3,lw=2,label=title)
    ax.set(xlim=(-5,12),xticks=[-5,0,4,8,12],xlabel="Episode relative to reversal",
           ylabel="Streams (%)",ylim=(-2,103),yticks=[0,25,50,75,100])
    ax.legend(frameon=False,fontsize=9,loc="center right",bbox_to_anchor=(1,.42))
    ax=axs[1]
    ax.set_title("B   Weak evidence can cost more than it helps",loc="left",fontsize=11.5,weight="bold")
    y=json.loads((src/"summary.json").read_text())["experiments"]["k2-c3"]["rates"]
    ax.axhline(.5,color=grey,ls=":",lw=1.3)
    ax.text(51,.51,"Guessing",fontsize=9,color=grey,va="bottom",ha="center")
    ax.plot(np.arange(10,100,10),y["net"],marker="o",ms=4,lw=2.3,color=teal)
    ax.set(ylim=(.35,.95),xlim=(7,93),yticks=[.4,.5,.6,.7,.8,.9],xticks=[10,30,50,70,90],
           xlabel="True sensor agreement (%)",ylabel="Net reward per repair")
    for ax in axs:
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#DAE3E9",lw=.7)
        ax.tick_params(labelsize=9)
    save(fig,"trust_switch")


if __name__=="__main__":
    witness()
    recovery()
