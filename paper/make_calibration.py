"""Plot recorded simulator observations and version counts. Run from the repository root."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

root = Path("docs/evidence/active-calibration")
out = Path("paper/figures")
plan = json.loads((root/"design.json").read_text())
with np.load(root/"family.npz") as data:
    responses = data["answers"][:, plan["indices"]]
actual = responses[plan["actual"]]
reported = actual.copy()
reported[2] ^= 1
assert actual[2] == 1 and reported[2] == 0
remaining = ((responses != reported).cumsum(1) <= 1).sum(0)
with np.load(root/"frames.npz") as f, np.load(root/"new_frames.npz") as g:
    nominal, merged, clipped = [f["dev"][:4], f["dev"][40:44], g["dev"][-4:]]
assert np.array_equal(clipped[0], clipped[1])
ink, blue, rust, teal = "#122D44", "#1763A0", "#AD3F16", "#006D63"
plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42})
fig = plt.figure(figsize=(10, 5.25), facecolor="white")
ax = fig.add_axes([0,0,1,1])
ax.axis("off")
ax.set(xlim=(0, 1), ylim=(0, 1))


def text(x,y,s,sz=11,c=ink,bold=False,ha="left"):
    ax.text(x,y,s,fontsize=sz,weight="bold" if bold else "normal",
            color=c,ha=ha,va="center",transform=ax.transAxes)


def sample(x,y,w,h,img):
    pane=fig.add_axes([x,y,w,h])
    pane.imshow(img, interpolation="nearest", aspect="auto")
    pane.axis("off")


text(.01,.95,"A    One wrong report among nine measurements",15,bold=True)
text(.01,.872,"Command pair, in order",10,bold=True)
text(.01,.798,"Source reported",10,bold=True)
text(.01,.724,"Tables still possible",10,bold=True)
for i,(pair,source,n) in enumerate(zip(plan["commands"],reported,remaining)):
    x=.265+i*.084
    c=rust if i==2 else teal if i==8 else ink
    ax.add_patch(Rectangle((x-.038,.687),.076,.225,facecolor=(
        "#FBEADF" if i==2 else "#D6F0EB" if i==8 else "#EFF4F8"),edgecolor="none"))
    text(x,.872,f"{pair[0]+1} → {pair[1]+1}",10.5,c,True,"center")
    text(x,.798,str(source+1),12,c,True,"center")
    text(x,.724,f"{n:,}",11,c,True,"center")
text(.01,.626,"The third report says 1. Only a table that predicts 2 there survives all nine checks.",11,rust)
ax.plot([.01,.975],[.57,.57],color="#ABC0D0",lw=1,transform=ax.transAxes)
text(.01,.505,"B    Why the camera can make the same mistake repeatedly",15,bold=True)
for j,(name,caption,frame) in enumerate([
    ("Straight ahead","Three separate ticks",nominal[2]),
    ("Turned −2.75°","Two ticks touch",merged[2]),
    ("Turned +10°","Source 1 is blank",clipped[0]),
    ("Turned +10°","Source 2 looks identical",clipped[1])]):
    x=.012+j*.249
    text(x,.425,name,11,blue if j<2 else rust,True)
    sample(x,.185,.222,.205,frame[11:37,:52])
    sample(x,.123,.222,.042,frame[24:25,:26])
    text(x,.061,caption,10.2,ink)
fig.savefig(out/"calibration.pdf",metadata={"CreationDate":None})
fig.savefig(out/"calibration.png",dpi=151)
