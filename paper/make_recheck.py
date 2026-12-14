"""Build the recheck figures directly from archived readings and simulator frames."""
from itertools import permutations
from pathlib import Path
import json
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

src = Path("docs/evidence/active-recheck")
dest = Path("paper/figures")
navy, blue, rust, teal, grey = "#122D44", "#1763A0", "#A63F16", "#006D63", "#647389"
plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"text.color":navy,
                     "axes.labelcolor":navy, "xtick.color":navy, "ytick.color":navy})


def save(fig, name):
    fig.savefig(dest/f"{name}.pdf", metadata={"CreationDate":None})
    fig.savefig(dest/f"{name}.png", dpi=135)
    plt.close(fig)


def example():
    order = json.loads((src/"scores.json").read_text())["order"]
    with np.load(src.parent/"active-calibration"/"family.npz") as data:
        y = data["answers"][:, order]
    with np.load(src/"frames.npz") as frames, np.load(src/"mixed.npz") as data:
        # First four-way split where the earlier seventh query separates just two.
        selected = np.flatnonzero((data["count"][0] == 4) & (data["splits"][0, :, 6] == 2)
                                  & (data["choice"][0] != 6))[0]
        mask = data["allowed"][0]
        ids = np.flatnonzero((mask == mask[selected]).all(1))
        q, seen = data["choice"][0, selected], frames["dev"][0]
        films = seen[data["clipped"][0], data["source"][0, ids]]
        assert len(ids) == 4 and np.all(films == films[0])
        assert np.array_equal(ids, data["pred"][0, ids])
        labels = data["report"][0, ids]
    pairs = list(permutations(range(1, 7), 2))
    i, j = pairs[order[q]]
    fig = plt.figure(figsize=(10, 4.6))
    base = fig.add_axes([0, 0, 1, 1])
    base.set(xlim=(0, 1), ylim=(0, 1))
    base.axis("off")

    def text(x, vertical, s, size=11, color=navy, bold=False, ha="left"):
        base.text(x, vertical, s, fontsize=size, va="center", ha=ha,
                  color=color, weight="bold" if bold else "normal")

    def image(x, vertical, w, h, frame):
        pane = fig.add_axes([x, vertical, w, h])
        pane.imshow(frame, interpolation="nearest", aspect="auto")
        pane.axis("off")

    text(.012, .946, "A    Four possible wirings give exactly the same six pictures", 15, bold=True)
    for col, view in enumerate(films[0]):
        x = .014 + col*.165
        image(x, .712, .148, .156, view[10:38, :43])
        empty = not (view[24] > 220).all(-1).any()
        text(x+.074, .665, f"Test {col+1}"+("  ·  blank" if empty else ""), 10.5,
             rust if empty else grey, empty, "center")
    base.plot([.013,.988], [.605,.605], color="#B7C8D2", lw=1)
    text(.012,.544,"B    A different command pair separates all four possibilities",15,bold=True)
    for x, label in zip([.115,.341,.565,.815],
                        ["Possible wiring","Repeat test 1","Repeat test 3",f"Run {i} then {j}"]):
        text(x,.438,label,11,teal if x>.7 else navy,True,"center")
    for row, idx in enumerate(ids):
        height = .352 - row*.093
        base.add_patch(Rectangle((.015,height-.04),.966,.08,facecolor="#EFF4F8", edgecolor="none"))
        base.add_patch(Rectangle((.688,height-.04),.293,.08,facecolor="#D6F0EB", edgecolor="none"))
        for x, value in zip([.115,.341,.565], [chr(65+row),y[idx,0]+1,y[idx,2]+1]):
            text(x,height,str(value),12,navy,x<.2,"center")
        image(.737,height-.029,.124,.058,seen[0,labels[row]][18:30,:25])
        text(.91,height,str(labels[row]+1),12,teal,True,"center")
    save(fig,"recheck")


def recovery():
    with np.load(src/"return.npz") as data:
        start = data["end"]
        times = np.arange(-8, 32)
        coords = (np.arange(len(start))[:,None], start[:,None]+times)
        truth = data["worlds"][coords]
        fig, ax = plt.subplots(figsize=(9.7, 3.45))
        fig.subplots_adjust(left=.085,right=.98,top=.93,bottom=.28)
        ax.axvspan(-.5,31,facecolor="#F4F7FA")
        ax.axvline(-.5, color=grey,linestyle=":",lw=1.5)
        ax.axhline(100,color="#DBE4EA",lw=.75)
        for key,title,col,style in [
                ("frozen","Keep the correction",rust,"-"),
                ("uniform","Check a random field",grey,"--"),
                ("target","Check a disputed field",blue,"-"),
                ("always","Check every time",teal,":")]:
            values = (truth == data[f"restored_{key}_pred"][coords]).mean(0)
            ax.plot(times,100*values, color=col, label=title, lw=2.3,ls=style)
        ax.text(-1.1,38,"Sensor restored",va="center",ha="right",fontsize=10,color=grey,rotation=90)
        ax.set(xlim=(-8,31),ylim=(0,104),xticks=np.arange(-8,32,4),yticks=np.arange(0,101,25),
               xlabel="Episodes relative to the first restored display",ylabel="Exact wiring (%)")
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color("#BCCBD5")
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#DBE4EA",lw=.75)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.29),ncol=4,frameon=False,fontsize=9.6,
                  handlelength=2,columnspacing=1.45)
        save(fig,"restoration")


if __name__ == "__main__":
    example()
    recovery()
