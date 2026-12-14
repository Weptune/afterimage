"""Illustrate two held-out routes with the exact choices of a saved planner."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afterimage import fourdoor as fd, fourdoor_active as fa
from afterimage.splits import allocate
from scripts.active_matched import histories


def render(model="learned", seed=1):
    layout_id = allocate("active/tune", 1)
    layout = fd.Layout.from_seed(layout_id, timing=(0,1))
    source = ROOT / f"docs/evidence/memory-action/active/{model}-{seed}.npz"
    with np.load(source) as archive:
        probs = archive["held"][:2]
    films = []
    meta = dict(layout=layout_id, source=source.relative_to(ROOT).as_posix(),
                selection="First matched held pair, wheel 0, fixed reveal", rows=[])
    for p, (start,swaps,f,offer) in zip(probs,histories(2)):
        c = fa.ActiveCase(start, swaps, 0, f, offer, (1,3,0,2))
        estimates = np.r_[p.max(2).mean(1)-.1, .25]
        a = int(estimates.argmax())
        if a==2:
            raise ValueError("This policy abstains. Adapt the caption and rendering.")
        k = c.at_fault[offer[a]]
        repair = c.now.index(int(p[a,k].argmax()))
        ep = fa.build(layout,c,a,repair)
        films.append(ep)
        meta["rows"].append(dict(id=c.id, values=estimates.tolist(), query=a, bay=offer[a]+1,
                                 photo="ABCD"[k], repair=repair+1, success=ep["success"]))
    t=films[0]["timeline"]
    assert np.array_equal(*(e["inputs"][t.turn:t.choice+1] for e in films))
    assert not np.array_equal(*(e["inputs"][t.route] for e in films))
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42})
    fig=plt.figure(figsize=(7.4,2.92))
    gs=fig.add_gridspec(2,6,left=.068,right=.992,bottom=.095,top=.82,wspace=.11,hspace=.52,
                        width_ratios=[1,1,1,1.26,1,1])
    for i,(ep,info) in enumerate(zip(films,meta["rows"])):
        for j,(title,idx) in enumerate([("Early route",t.route),("Fault",t.flash),("Offer",t.offer),
                                       ("Net estimates",None),("Purchased",t.photo),("Outcome",t.reveal+2)]):
            ax=fig.add_subplot(gs[i,j])
            ax.set_axis_off()
            if not i:
                ax.set_title(title,fontsize=8.5,fontweight="bold",color="#17344a",pad=9)
            if idx is not None:
                ax.imshow(ep["inputs"][idx],interpolation="nearest")
                if j==0:
                    ax.text(-.12,.5,"AB"[i],transform=ax.transAxes,ha="right",va="center",
                            fontsize=11,weight="bold",color="#17344a")
                caption = ["Different","Bay 1","Bays 2 or 3","",f"Bay {info['bay']}","Repaired" if info["success"] else "Failed"][j]
                ax.text(.5,-.15,caption,transform=ax.transAxes,ha="center",va="top",fontsize=7.5)
            else:
                for l,(label,v) in enumerate(zip(["Bay 2","Bay 3","Skip"],info["values"])):
                    y=.80-l*.31
                    best=info["query"]==l
                    col="#006e66" if best else "#57697b"
                    if best:
                        ax.axhspan(y-.14,y+.14,color="#def3ef",lw=0)
                    kw=dict(transform=ax.transAxes,va="center",color=col,fontsize=8,
                            fontweight="bold" if best else "normal")
                    ax.text(.04,y,label,**kw)
                    ax.text(.96,y,f"{v:.2f}",ha="right",**kw)
                ax.set_ylim(0,1)
    dest=ROOT/"paper/figures/inspection_matched"
    fig.savefig(dest.with_suffix(".pdf"))
    fig.savefig(dest.with_suffix(".png"),dpi=200)
    dest.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    render()
