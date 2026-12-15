"""Draw the first archived board, model forecasts, and two paid histories."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

root = Path("docs/evidence/visual-diagnostic")
dest = Path("paper/figures")
navy,blue,rust,teal,grey = "#122D44","#1763A0","#A63F16","#006D63","#52667A"
plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"text.color":navy,
                     "axes.labelcolor":navy,"xtick.color":navy,"ytick.color":navy})
with np.load(root/"boards.npz") as d:
    raw = d["raw"][0]
    answers = d["reply"][0]
    truth = d["truth"][0]
with np.load(root/"joint-original-1-1.npz") as data:
    q = data["query"][4,0]
    y = data["guess"][4,0]
with np.load(root/"effects-original-1.npz") as data:
    effect = data["effect"][0]


def save(fig,name):
    fig.savefig(dest/f"{name}.pdf",metadata={"CreationDate":None})
    fig.savefig(dest/f"{name}.png",dpi=145)
    plt.close(fig)


def render(world,steps):
    rgb = raw.copy()
    for x in q[world,:steps]:
        if x==8:
            break
        i,j = divmod(int(x)+1,3)
        rgb[12*i+9:12*i+12,12*j+3:12*j+9] = [91,230,148] if answers[world,x] else [249,78,99]
    return rgb


def board(ax,world,steps,label=False):
    ax.imshow(render(world,steps),interpolation="nearest")
    ax.set_axis_off()
    for i in range(9):
        r,c = divmod(i,3)
        x,y = 12*c-.5,12*r-.5
        ax.add_patch(Rectangle((x,y),12,12,fc="none",ec="white",lw=1))
        if label:
            ax.text(x+6,y+10.4,str(i) if i else "REF",color="white",weight="bold",
                    va="center",ha="center",fontsize=10)


def forecasts():
    fig=plt.figure(figsize=(10,4.13))
    left=fig.add_axes([.01,.12,.345,.77])
    board(left,0,0,True)
    fig.text(.022,.936,"A   The starting image",weight="bold",fontsize=13)
    fig.text(.022,.052,"Numbers added for the reader",fontsize=10,color=grey)
    fig.text(.404,.936,"B   What does one lamp predict about another?",weight="bold",fontsize=13)
    ax=fig.add_axes([.454,.144,.398,.723])
    cmap=LinearSegmentedColormap.from_list("contrast",[rust,"#F3F6F9",teal])
    img=ax.imshow(np.ma.masked_array(effect,mask=np.eye(8)),vmin=-1,vmax=1,cmap=cmap,aspect="auto")
    for i in range(8):
        for j in range(8):
            if i!=j:
                value=effect[i,j]
                ax.text(j,i,"0" if abs(value)<.015 else f"{value:.2f}".replace("-","−"),
                        ha="center",va="center",fontsize=9.2,
                        color="white" if abs(value)>.8 else navy)
    for s in ax.spines.values():
        s.set_visible(False)
    for j in range(7):
        ax.axvline(j+.5,color="white",lw=1)
        ax.axhline(j+.5,color="white",lw=1)
    ax.set(xticks=range(8),yticks=range(8),xticklabels=range(1,9),yticklabels=range(1,9),
           xlabel="Lamp being predicted",ylabel="Lamp changed from red to green")
    ax.tick_params(length=0,labelsize=10)
    cb=fig.colorbar(img,cax=fig.add_axes([.875,.19,.015,.63]),ticks=[-1,0,1])
    cb.ax.set_yticklabels(["Opposite","No shift","Same"])
    cb.ax.tick_params(length=0,labelsize=10)
    cb.outline.set_visible(False)
    save(fig,"diagnostic_map")


def traces():
    assert q[0].tolist()==[2,1,0,8] and q[2].tolist()==[2,1,0,3]
    assert y[0]==y[2]==truth[2]==2 and truth[30]==5
    assert np.array_equal(render(2,4),render(30,4))
    fig=plt.figure(figsize=(10,3.55))
    titles=["A   First two checks","B   They agree","C   They disagree","D   Break the tie"]
    lines=[("3 green, 2 red","Check door 1"),("1 red, like 2","Repair door 3"),
           ("1 green, unlike 2","Check door 4"),("4 red, like 2","Repair door 3")]
    for j,(w,t) in enumerate([(0,2),(0,3),(2,3),(2,4)]):
        x=.006+.25*j
        ax=fig.add_axes([x,.22,.237,.67])
        board(ax,w,t)
        fig.text(x+.118,.938,titles[j],fontsize=11.6,weight="bold",ha="center")
        fig.text(x+.118,.138,lines[j][0],fontsize=10.8,color=grey,ha="center")
        fig.text(x+.118,.045,lines[j][1],fontsize=11.5,color=teal if j in (1,3) else blue,
                 ha="center",weight="bold")
    save(fig,"diagnostic_trace")


if __name__=="__main__":
    forecasts()
    traces()
