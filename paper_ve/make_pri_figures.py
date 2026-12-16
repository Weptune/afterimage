"""Produce vector PDF and high-resolution PNG versions from saved evidence, without torch."""
import argparse
from dataclasses import replace
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scripts.summarize_pri_studies import load, summarize_indicator, summarize_streams, summarize_two, summarize_extra
from verifiable_exec import pri_env as e, pri_compositional as b

DIR=Path("paper_ve/figs_pri")
TEAL,BLUE,RUST,SLATE,GOLD="#116657","#345f91","#ae4b34","#657377","#a97d32"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.labelcolor":"#243a41","text.color":"#243a41",
                     "axes.edgecolor":"#9ca9a9","xtick.color":"#475a60","ytick.color":"#475a60",
                     "pdf.fonttype":42,"axes.titlelocation":"left","axes.titleweight":"bold","axes.titlesize":10})


def finish(fig,name):
    DIR.mkdir(exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(DIR/f"{name}.{ext}",dpi=210,bbox_inches="tight",pad_inches=.08,facecolor="white")
    plt.close(fig)


def hero():
    k=e.get_pri_split_kits("test")[0]
    fig,axes=plt.subplots(4,5,figsize=(7.4,5.2),layout="constrained")
    titles=["Opening image","Open / seated","Open / jammed","Closed / seated","Closed / jammed"]
    rows=[("Opaque lid",e.COVER_HIDES,"none",False),("Flag on rim",e.COVER_REVEALS,"top",False),
          ("Window lid",e.COVER_NEUTRAL,"none",False),("New flag & bezel",e.COVER_REVEALS,"bottom",True)]
    for i,(label,typ,pos,unfam) in enumerate(rows):
        kit=replace(k,cover_type=typ,indicator_pos=pos,unfamiliar_indicator=unfam)
        x,y=kit.bay_centers[0]
        frames=[e.render_pri_rgb(kit,e.PRIState())]
        for pose in (False,True):
            for st in (e.SEATED,e.JAMMED):
                im=e.render_pri_rgb(kit,e.PRIState(bay_status=[st,e.SEATED,e.SEATED],cover_closed=pose))
                frames.append(im[y-18:y+19,x-18:x+19])
        for j,im in enumerate(frames):
            ax=axes[i,j]
            ax.imshow(im,interpolation="nearest");ax.set(xticks=[],yticks=[])
            if not i: ax.set_title(titles[j],fontsize=8)
            if not j: ax.set_ylabel(label,fontsize=8)
            if j in (2,4):
                d=np.count_nonzero(np.any(frames[j-1]!=im,axis=-1))
                ax.set_xlabel(f"{d} changed pixels",fontsize=7,color=RUST if not d else TEAL,labelpad=2)
    finish(fig,"01_workbench")


def forecast():
    d=load("pri_wm_test");summary=summarize_extra(load("pri_extra_baselines_test"))
    fig,(a,bx)=plt.subplots(1,2,figsize=(7.4,3.0),layout="constrained")
    names=["Opaque","Flag","Window","New flag"]
    keys=["cover_hides","cover_reveals_fam","cover_neutral","cover_reveals_unfam"]
    y=np.arange(4)
    for p,color,off in (("open",TEAL,-.13),("closed",RUST,.13)):
        for i,k in enumerate(keys):
            d0=d["check_audit"][k][p]
            pred=(d0["pred_given_seated"][0]+d0["pred_given_jammed"][1])/2
            emp=(d0["emp_given_seated"][0]+d0["emp_given_jammed"][1])/2
            a.plot([emp,pred],[i+off]*2,color=color,lw=2)
            a.scatter(emp,i+off,s=29,color=color,zorder=3,label=p.title()+" measured" if i==0 else None)
            a.scatter(pred,i+off,s=33,facecolor="white",edgecolor=color,zorder=4,label=p.title()+" predicted" if i==0 else None)
    a.set(yticks=y,yticklabels=names,xlim=(-.06,1.06),xlabel="Balanced correct-report probability",title="A   Can the observer read the bay?")
    a.invert_yaxis();a.legend(fontsize=6.7,ncol=2,loc="lower center",bbox_to_anchor=(.5,-.53),frameon=False)
    k=np.array([1,2,4,8,16])
    for si in range(3):
        err=[summary["curve"][str(n)]["group_mean_channel_l1"][si] for n in k]
        bx.plot(np.log2(k),err,"o-",color=BLUE,alpha=.45,markersize=4)
    bx.set(xticks=np.arange(5),xticklabels=k,xlabel="Paired draws per kit per cover pose",ylabel="Mean channel error (L1)",title="B   Cost of learning the channel")
    finish(fig,"02_channels")


def reversal():
    d=load("pri_wm_test")["conditions"]
    fig,ax=plt.subplots(1,3,figsize=(7.6,2.9),layout="constrained",gridspec_kw={"width_ratios":[1.25,1,1]})
    cs=d["default_cam_on"]["causal_subgroups"]
    names=("brass_hides","brass_reveals_fam","brass_neutral","brass_reveals_unfam")
    for i,(pk,c,lab) in enumerate((("pri_wm",TEAL,"PRI"),("pri_no_check",SLATE,"Pooled"),("neural_cond",BLUE,"Direct"))):
        ax[0].bar(np.arange(4)+(i-1)*.24,[100*cs[g][pk]["c0_early"] for g in names],.24,color=c,label=lab)
    ax[0].set(xticks=range(4),xticklabels=["Opaque","Flag","Window","New flag"],ylabel="Closed early (%)",ylim=(0,103),title="A   Work order");ax[0].tick_params(axis="x",labelrotation=25)
    ax[0].legend(fontsize=6.5,ncol=3,frameon=False,bbox_to_anchor=(.5,-.35),loc="upper center")
    for j,(names,labels,title) in enumerate([(["default_cam_on","cam_off_zerolog"],["Live + log","Both lost"],"B   Restart access"),
                                            (["record_valid_no_jolt","default_cam_on"],["No jolt","Jolt"],"C   Recorded check")],1):
        keys=["pri_wm","neural_cond"] if j==1 else ["pri_wm","verify_and_log"]
        for l,key in enumerate(keys):
            ax[j].bar(np.arange(2)+(l-.5)*.36,[d[n]["policies"][key]["ret"] for n in names],.36,color=[TEAL,BLUE if j==1 else GOLD][l],label=["PRI","Direct" if j==1 else "Log"][l])
        ax[j].set(xticks=[0,1],xticklabels=labels,ylabel="Net return",title=title);ax[j].axhline(0,color="#9eabaa",lw=.7);ax[j].legend(fontsize=7,frameon=False)
    finish(fig,"03_work_order")


def prices():
    d=load("pri_wm_test")["conditions"]
    ext=summarize_extra(load("pri_extra_baselines_test"))
    names=["low_stakes_ood","default_cam_on","cheap_lock_ood","expensive_reopen_ood","high_stakes_ood"]
    x=np.arange(len(names))
    fig,(a,ax)=plt.subplots(2,1,figsize=(7.4,4.15),layout="constrained",sharex=True)
    for k,label,col,style in (("pri_wm","PRI",TEAL,"o-"),("pri_no_check","Pooled",SLATE,"^-"),("neural_cond","Direct",BLUE,"s--"),("inrange","Direct, broad prices",RUST,"D--")):
        ys=[ext[n][k]["ret"]["mean"] if k=="inrange" else d[n]["policies"][k]["ret"] for n in names]
        a.plot(x,ys,style,color=col,label=label,ms=4)
    a.set(ylabel="Net return",title="A   Controllers at deployment prices");a.legend(fontsize=7.5,ncol=2,frameon=False)
    for k,label,col in (("defect","Defective shipments",RUST),("reopens","Reopens",GOLD),("locks","Lock attempts",TEAL)):
        ax.plot(x,[d[n]["policies"]["pri_wm"][k] for n in names],"o-",label=label,color=col,ms=4)
    ax.set(xticks=x,xticklabels=["Low stakes","Default","Cheap lock","Dear reopen","High stakes"],ylabel="Events per episode",title="B   What PRI actually did")
    ax.legend(fontsize=7.5,ncol=3,frameon=False)
    finish(fig,"04_prices")


def multi():
    d=load("pri_2cover_test");s=summarize_two(d)
    fig=plt.figure(figsize=(7.35,3.0),layout="constrained")
    gs=fig.add_gridspec(1,3,width_ratios=(1,1.4,1.2))
    a=fig.add_subplot(gs[0,0]);k=b.kits("test")[0]
    a.imshow(b.render(k,[1,1,0,0],(0,1)),interpolation="nearest");a.set(xticks=[],yticks=[],title="A   One chassis",xlabel="A open · B closed")
    bx=fig.add_subplot(gs[0,1]);cx=fig.add_subplot(gs[0,2])
    keys=d["policies"][:5];labels=["PRI","Pooled","Direct","Log","Recover"]
    for i,key in enumerate(keys):
        m=s["unseen"]["default_cam_on"][key]["measures"]
        for ax,metric in [(bx,"joint_correct"),(cx,"ret")]:
            t=m[metric];scale=100 if metric=="joint_correct" else 1
            ax.plot(np.array(t["ci95"])*scale,[i,i],color=SLATE,lw=2)
            ax.scatter(t["mean"]*scale,i,color=TEAL if i==0 else BLUE,s=30,zorder=3)
    for ax in (bx,cx):
        ax.set_yticks(range(5));ax.invert_yaxis()
    bx.set(yticklabels=labels,xlabel="Correct on both covers (%)",title="B   Joint work order",xlim=(-5,105))
    cx.set(yticklabels=[],xlabel="Net return",title="C   Same 36 kits")
    finish(fig,"05_two_covers")


def drift():
    d=summarize_streams(load("pri_online_test"))
    fig,axes=plt.subplots(2,5,figsize=(7.6,3.5),layout="constrained",sharex=True,sharey="row")
    for j,(key,title) in enumerate([("clean","Clean"),("cover_reveals_unfam","New hardware"),("heavy_noise","Noise"),("dim_ood","Dim"),("bay0_smudge_ood","Grease")]):
        for k,c,ls in [("static",SLATE,"--"),("online",TEAL,"-")]:
            for i,m in enumerate(("ret","locks")):
                # Nonoverlapping three-episode bins balance the repeating three cover types.
                ys=np.array(d[key][k]["curve"][m]).reshape(8,3).mean(1)
                axes[i,j].plot(range(2,25,3),ys,ls,color=c,lw=1.7,label=k.title())
        axes[0,j].set_title(title,fontsize=8)
        axes[1,j].set(xticks=[2,11,23],xlabel="Episode")
    axes[0,0].set_ylabel("Net return");axes[1,0].set_ylabel("Locks / episode")
    axes[0,0].legend(fontsize=7,frameon=False)
    finish(fig,"06_drift")


def diagnosis():
    d=summarize_indicator(load("pri_indicator_test"))
    fig,(a,bx)=plt.subplots(1,2,figsize=(7.4,2.9),layout="constrained")
    for j,(k,name,c) in enumerate([("frozen","Original observer",SLATE),("unaug","Local observer",BLUE),("rotaug","Rotation-trained",TEAL)]):
        a.bar(np.arange(4)+(j-1)*.25,[d[g][k]["mean"]*100 for g in ("original","move_flag","change_bezel","both")],.25,label=name,color=c)
    a.set(xticks=range(4),xticklabels=["Original","Move flag","New bezel","Both"],ylabel="Correct reports (%)",title="A   Which hardware change matters?")
    a.legend(fontsize=6.5,frameon=False,ncol=2,bbox_to_anchor=(.5,-.27),loc="upper center")
    doc=load("theory_verification")
    arr=np.array([r["values"] for r in doc["rows"]]).reshape(-1,5)
    bx.scatter(arr[:,1],arr[:,2],s=7,color=BLUE,alpha=.25)
    bx.set(xscale="symlog",yscale="symlog",xlabel="Upper bound on loss",ylabel="Measured excess loss",title="B   Exact one-reading problem")
    hi=max(arr[:,1]);bx.plot([0,hi],[0,hi],":",color=RUST,lw=1)
    finish(fig,"07_diagnosis")


if __name__=="__main__":
    functions=[hero,forecast,reversal,prices,multi,drift,diagnosis]
    p=argparse.ArgumentParser();p.add_argument("figures",nargs="*",type=int)
    for index in p.parse_args().figures or range(1,8):
        functions[index-1]()
