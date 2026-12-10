"""Build the manuscript's three main figures from archived frames, poses and scores."""
import base64
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Polygon
from PIL import Image

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
INK, MUTED, BLUE, ORANGE = "#18242d", "#586671", "#12675e", "#9e4826"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.labelcolor": MUTED, "pdf.fonttype": 42, "axes.unicode_minus": False})


def frame(ep, key):
    raw = base64.b64decode(ep["frames"][key].split(",", 1)[1])
    rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    if key == "glimpse":
        assert hashlib.sha256(rgb.tobytes()).hexdigest()[:16] == ep["frames"]["glimpse_sha16"]
    return rgb


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(PAPER / "figures" / f"{stem}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def field(ax, grid):
    ax.imshow(grid, cmap=ListedColormap(["#f5f2ed", "#3f4c56"]), vmin=0, vmax=1,
              interpolation="nearest", extent=(0, len(grid[0]), len(grid), 0))
    ax.set(xlim=(3.75, 9.25), ylim=(9.25, 3.75), aspect="equal")
    ax.axis("off")


def camera_sequence(case):
    spec = case["spec"]
    ep = case["r3_selective_vis_wrong_hid_right"]
    assert (spec["f_vis"], spec["f_hid"], ep["f_vis_mem"]) == (0, 0, 1)
    fig = plt.figure(figsize=(7.0, 3.2))
    for i, (key, title, heading) in enumerate([
        ("mem_hid", "Side passage is open", spec["hid_dir"]),
        ("mem_vis", "A wall straight ahead", spec["vis_dir"]),
        ("glimpse", "Now the front is open", spec["vis_dir"]),
    ]):
        x = .02 + .33 * i
        fig.text(x, .95, ["Earlier view", "After turning", "One new glimpse"][i],
                 color=BLUE if i == 2 else MUTED, fontsize=9)
        fig.text(x, .875, title, weight="bold", fontsize=10.5)
        ax = fig.add_axes([x, .36, .302, .48])
        ax.imshow(frame(ep, key), interpolation="nearest", aspect="auto")
        ax.axis("off")
        grid = np.array(spec["grid"]).copy()
        if key != "glimpse":
            grid[6, 8] = ep["f_vis_mem"]  # in this named replay the front gate is east
        mp = fig.add_axes([x+.003, .01, .132, .31])
        field(mp, grid)
        a = heading * np.pi / 2
        p = np.array([6.5, 6.5])
        rays = [p + 2.55*np.array([np.cos(t), np.sin(t)]) for t in (a-.52,a+.52)]
        mp.add_patch(Polygon(np.vstack([p,*rays]), color="#59a39b", alpha=.55))
        mp.plot(*p,"o",color=INK,ms=3)
        fig.text(x+.141, .18, ["Facing the\nside passage", "Facing\nforward", "Same heading;\nside out of view"][i],
                 va="center", color=MUTED, fontsize=8.2)
    save(fig,"camera_sequence")


def ranking():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2))
    fig.subplots_adjust(left=.03, right=.97, bottom=.10, top=.65, wspace=.24)
    fig.text(.03,.93,"Selective memory",color=BLUE,weight="bold")
    fig.text(.30,.93,"Whole-frame memory",color=ORANGE,weight="bold")
    keys=("vis_pct","hid_pct","joint_pct")
    for cohort,ax in zip("CD",axes):
        data=json.loads((ROOT/f"docs/evidence/confirmatory-r3-cd/cohort{cohort}_summary.json").read_bytes())
        ax.axis("off")
        ax.set(xlim=(0,107),ylim=(-.65,2.9))
        ax.text(0,2.87,"Cohort "+cohort,fontsize=11,weight="bold")
        for y,key,label in zip((1.98,.89,-.20),keys,("Front correct","Side correct","Both correct")):
            ax.text(0,y+.14,label,fontsize=8.7,va="bottom")
            for m,off,col in (("r3-selective",0,BLUE),("r3-enc-conf",-.27,ORANGE)):
                val=data["models"][m]["selective_dev30"]["vis_wrong_hid_right__partial"][key]
                ax.plot([0,val],[y+off,y+off],lw=3.6, color=col,solid_capstyle="butt")
                ax.text(val+1,y+off,f"{val:.1f}%",fontsize=7.2,va="center",color=col,clip_on=False)
    save(fig,"answers")


def routes(replay):
    fig=plt.figure(figsize=(7.0,2.89))
    for i,(key,title) in enumerate((("success_case","The side passage is used"),
                                    ("failure_case","An open junction is missed"))):
        c=replay[key];spec=c["spec"];ep=c["r3_selective_vis_wrong_hid_right"]
        x=.02+i*.5
        fig.text(x,.93,title,weight="bold",fontsize=10.7)
        fig.text(x,.84,"Development replay "+str(c["idx"]),color=MUTED,fontsize=8.2)
        ax=fig.add_axes([x,.255,.229,.53]);field(ax,np.array(spec["grid"]))
        pts=ep["trace"]["points"]
        ax.plot([p["x"] for p in pts],[p["y"] for p in pts],lw=3.5,color=BLUE)
        ax.scatter(pts[0]["x"],pts[0]["y"],s=37,c="white",edgecolors=BLUE,lw=1.7,zorder=4)
        ax.annotate("",xy=(7.4,6.5),xytext=(6.8,6.5),arrowprops={"arrowstyle":"->","color":INK})
        ax=fig.add_axes([x+.24,.33,.215,.38]);ax.imshow(frame(ep,"glimpse"),interpolation="nearest");ax.axis("off")
        fig.text(x+.24,.265,"Last camera frame",color=MUTED,fontsize=8)
        if ep["route_complete"]:
            message="Side: enter the open passage.\nFront: wait at the wall."
        else:
            message="Side: wait.  Front: wait.\nBoth passages were open."
        fig.text(x,.145,message,fontsize=9,va="center",linespacing=1.4)
    save(fig,"recorded_routes")


if __name__ == "__main__":
    replay=json.loads((ROOT/"website/data/selective_replay.json").read_bytes())
    camera_sequence(replay["failure_case"])
    ranking()
    routes(replay)
