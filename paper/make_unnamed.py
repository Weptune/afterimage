"""Plot recorded alarms, fitted models, a registered tile and the actual action tree."""
from make_physical import save,frame,tile,navy,rust,blue,teal,grey,plt,np,d
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scripts.check_unnamed import get
from scripts.unnamed_light import unlit,light


def alarms():
    e = get("encounter")["first"]
    fig,ax = plt.subplots(figsize=(10,3.24))
    fig.subplots_adjust(left=.074,right=.7,bottom=.204,top=.86)
    t = np.arange(60,121)
    for i,label,c,style in [(1,"Expected to move",teal,"-"),(2,"Random door",blue,"--"),
                            (3,"Alternate suspects",rust,"-."),(0,"Likely jam",grey,":")]:
        ax.step(t,(e[1,i,:,None]<=t).mean(0)*100,where="post",label=label,lw=2.7,c=c,ls=style)
    ax.axvline(65,c=navy,lw=1)
    ax.text(66,91,"Motor stops",color=navy,fontsize=11)
    ax.set(xlim=(60,120),ylim=(-3,104),yticks=[0,25,50,75,100],xlabel="Board number")
    ax.set_title("Streams with a first alarm (%)",loc="left",weight="bold",fontsize=13,pad=10)
    ax.spines[["left","top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.22)
    ax.legend(loc="center left",bbox_to_anchor=(1.015,.5),frameon=False,fontsize=11,labelspacing=1.2)
    save(fig,"unnamed_alarms")


def signatures():
    m = get("fit-intact")["move3"]
    fig,ax = plt.subplots(figsize=(10,2.59))
    fig.subplots_adjust(left=.16,right=.99,bottom=.075,top=.65)
    ax.imshow(m,aspect="auto",vmin=0,vmax=.85,cmap=LinearSegmentedColormap.from_list("p",["#e5eef4",teal]))
    for (i,j),v in np.ndenumerate(m):
        ax.text(j,i,f"{v*100:.1f}",ha="center",va="center",weight="bold",fontsize=11,
                color="white" if v>.5 else navy)
    ax.set(yticks=range(3),yticklabels=["State A","State B","State C"],xticks=range(8),
           xticklabels=["First","Other"]+[str(i) for i in range(3,9)])
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(.5,7),minor=True)
    ax.set_yticks([.5,1.5],minor=True)
    ax.grid(which="minor",color="white",lw=2)
    ax.tick_params(which="both",length=0,pad=7,labelsize=11)
    ax.spines[:].set_visible(False)
    fig.text(.018,.89,"Chance of visible motion after a push (%)",fontsize=13,weight="bold")
    fig.text(.685,.785,"Six doors already ruled out",ha="center",color=grey,fontsize=11)
    save(fig,"unnamed_states")


def lamp():
    z = get("light-test")
    j = np.flatnonzero(z["outcomes"][8,0])[0]
    t = 4
    image = frame(z,j,t)
    board,case = z["board"][j,t],z["base"][j,t]
    k = int(unlit(d["rank"][board,case],d["query"][board,case]))
    y,x = divmod(k+1,3)
    before = image[12*y:12*y+12,12*x:12*x+12]
    shown = light(before[None],np.array([True]))[0]
    fig = plt.figure(figsize=(10,3.42))
    fig.text(.015,.92,"One command, two possible pictures",weight="bold",fontsize=14)
    tile(fig.add_axes([.008,.118,.241,.705]),image,k)
    fig.text(.131,.041,f"Flash door {k+1}",ha="center",weight="bold",color=blue,fontsize=11)
    for x,arr,label in ((.293,before,"Before"),(.49,shown,"Motor stalled"),(.764,before,"Camera stale")):
        ax = fig.add_axes([x,.287,.176,.515])
        ax.imshow(arr,interpolation="nearest")
        ax.set_axis_off()
        fig.text(x+.088,.195,label,ha="center",weight="bold",fontsize=11)
    fig.text(.715,.53,"or",ha="center",fontsize=12,color=grey)
    for x,i,c in ((.578,0,teal),(.852,1,rust)):
        p = z["light-0-pred"][8,i,j]
        fig.text(x,.079,f"Next flash visible   {p:.1%}",ha="center",color=c,fontsize=10.5,weight="bold")
    save(fig,"unnamed_light")


def tree():
    a = get("sequence-0")["action"][-1,::2]
    fig = plt.figure(figsize=(10,3.85))
    def box(x,y,k):
        c = teal if k==8 else blue if k>=2 else rust
        s = "Flash lamp" if k==8 else f"Push rank {k+1}" if k>=2 else "Push first choice"
        fig.text(x,y,s,ha="center",va="center",color="white",fontsize=11.5,weight="bold",
                 bbox=dict(boxstyle="round,pad=.49",fc=c,ec="none"))
    def edge(x,y,X,Y,s):
        fig.add_artist(Line2D([x,X],[y,Y],transform=fig.transFigure,c="#9EB3C5",lw=1.65,zorder=0))
        fig.text((x+X)/2,(y+Y)/2,s,color=grey,ha="center",va="center",fontsize=10.6,
                 bbox=dict(fc="white",ec="none",pad=2))
    for j,x in enumerate((.13,.49,.854)):
        fig.text(x,.92,f"Check {j+1}",ha="center",weight="bold",fontsize=13)
    box(.13,.476,a[0,0])
    for j,y in enumerate((.704,.248)):
        edge(.13,.476,.49,y,("No flash","Flash")[j])
        box(.49,y,a[2*j,1])
        for i,Y in enumerate((y+.112,y-.112)):
            edge(.49,y,.854,Y,(("No flash","Flash"),("Still","Moved"))[j][i])
            box(.854,Y,a[2*j+i,2])
    fig.text(.5,.012,"Ranks 4 and 6 are doors the cart has already ruled out as repair targets.",
             ha="center",fontsize=10.5,color=grey)
    save(fig,"unnamed_tree")


if __name__=="__main__":
    alarms()
    signatures()
    lamp()
    tree()
