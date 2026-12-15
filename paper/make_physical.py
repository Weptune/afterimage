"""Render only the recorded RGB panels and the decisions in the physical audit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scripts.check_physical_audit import load
from scripts.physical_boards import slide

dest = Path("paper/figures")
navy,blue,rust,teal,grey = "#122D44","#1763A0","#A63F16","#006D63","#52667A"
plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"text.color":navy,
                     "axes.labelcolor":navy,"xtick.color":navy,"ytick.color":navy})
d = load("boards")
z = load("reset")


def save(fig,name):
    fig.savefig(dest/f"{name}.pdf",metadata={"CreationDate":None})
    fig.savefig(dest/f"{name}.png",dpi=145)
    plt.close(fig)


def frame(env,j,t):
    idx,case = env["board"][j,t],env["base"][j,t]
    image = d["raw"][idx].copy()
    for k in d["query"][idx,case]:
        if k<8:
            i,x = divmod(int(k)+1,3)
            image[12*i+9:12*i+12,12*x+3:12*x+9] = [91,230,148] if d["reply"][idx,case,k] else [249,78,99]
    return image


def tile(ax,image,i):
    ax.imshow(image,interpolation="nearest")
    ax.set_axis_off()
    y,x = divmod(i+1,3)
    ax.add_patch(Rectangle((x*12-.48,y*12-.48),11.94,11.94,lw=2.4,ec="#FFD052",fc="none"))


def twins():
    e = load("streams")
    r = load("price-24")["actions"][8:10,0,0,64]
    assert (r[:,1]==3).all() and r[:,2].tolist()==[1,0] and r[:,3].tolist()==[0,3]
    rgb = frame(e,0,64)
    before = rgb[12:24,12:24]
    moved = slide(before[None],np.array([True]),np.array([True]))[0]
    fig=plt.figure(figsize=(10,3.5))
    fig.text(.018,.931,"Same lamps, different repairs",fontsize=14,weight="bold")
    tile(fig.add_axes([.017,.115,.26,.741]),rgb,3)
    fig.text(.145,.039,"Push door 4",ha="center",weight="bold",color=blue,fontsize=11)
    for j,(arr,title,label,result) in enumerate([(moved,"A   The panel slides","Door 4 is free","Repair door 1"),
                                                 (before,"B   No movement","Door 4 may be jammed","Repair door 4")]):
        y=.528-.418*j
        for x,picture in [(.323,before),(.503,arr)]:
            ax=fig.add_axes([x,y,.13,.369])
            ax.imshow(picture,interpolation="nearest")
            ax.set_axis_off()
        fig.text(.478,y+.181,"→",ha="center",va="center",fontsize=22,color=grey)
        fig.text(.665,y+.266,title,weight="bold",fontsize=12)
        fig.text(.665,y+.16,label,color=grey,fontsize=11)
        fig.text(.665,y+.052,result,weight="bold",color=teal,fontsize=11)
    for x,s in ((.388,"Before"),(.568,"After")):
        fig.text(x,.039,s,ha="center",color=grey,fontsize=10.5)
    save(fig,"physical_twins")


def fifth():
    f=z["fork"]
    ps=z["fork_prior"][:,0,:,2]
    assert np.all(f[0,0,:5,0]==[3,4,3,4,7])
    fig=plt.figure(figsize=(10,3.67))
    fig.text(.012,.93,"Four silent pushes lead to a test of the motor",fontsize=14,weight="bold")
    for t in range(5):
        x=.006+.2*t
        k=int(f[0,0,t,1])
        tile(fig.add_axes([x,.314,.185,.505]),frame(z,0,t),k)
        fig.text(x+.092,.84,f"Board {t+1}",ha="center",fontsize=10,color=grey)
        fig.text(x+.092,.232,["Lamp choice","Alternative","Lamp choice","Alternative","Excluded door"][t],
                 fontsize=11,ha="center",weight="bold",color=blue if t<4 else rust)
        fig.text(x+.092,.152,f"{100*ps[0,t+1]:.1f}%",ha="center",fontsize=12,weight="bold")
    fig.text(.5,.024,"Estimated chance of a broken motor after each still image",ha="center",fontsize=10.8,color=grey)
    save(fig,"physical_fifth")


def outage():
    t = np.arange(1,193)
    actual = d["truth"][z["board"],np.where(z["normal"][8],z["base"],z["base"]^28)]
    fig,axes=plt.subplots(2,1,figsize=(10,4.45),sharex=True)
    fig.subplots_adjust(left=.083,right=.986,top=.818,bottom=.14,hspace=.35)
    for j,(ax,policy) in enumerate(zip(axes,[1,3])):
        g = z["actions"][8,policy,:,:,3]
        good = (g==actual).mean(0)
        deferred = (g==255).mean(0)
        ax.stackplot(t,good,deferred,1-good-deferred,colors=[teal,"#B6CADC",rust],step="mid")
        for n in [64.5,96.5,128.5]:
            ax.axvline(n,lw=1.2,color=navy,ls="--")
        ax.set(xlim=(33,176),ylim=(0,1),yticks=[0,.5,1],yticklabels=["0","50","100"])
        ax.set_title(["A   Assumes a broken motor stays broken for the entire session",
                      "B   Allows a breakdown and a restart"][j],loc="left",weight="bold",fontsize=11,pad=5)
        ax.tick_params(length=0,pad=5)
        ax.spines[:].set_visible(False)
    axes[-1].set(xticks=[33,65,97,129,161],xlabel="Board number")
    fig.text(.016,.485,"Streams (%)",rotation=90,va="center",fontsize=10.5)
    for x,c,title in [(.083,teal,"Correct"),(.225,"#B6CADC","Deferred"),(.38,rust,"Wrong")]:
        fig.add_artist(Rectangle((x,.944),.022,.031,fc=c,ec="none"))
        fig.text(x+.03,.945,title,fontsize=10.6)
    fig.text(.987,.945,"65  Motor stops     97  Lamps reverse     129  Motor restarts",ha="right",fontsize=9.6,color=grey)
    save(fig,"physical_outage")


if __name__=="__main__":
    twins()
    fifth()
    outage()
