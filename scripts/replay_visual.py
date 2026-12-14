"""Execute the saved seed-one camera and cart choices in the raycaster."""
from dataclasses import replace
import csv
import gzip
import json
import numpy as np
from scripts.visual_worlds import trials, mixed_angles, fa, fd
from scripts.visual_inspection import load_view, VIEWS


def replay(mixed):
    name="multi-s1-mixed" if mixed else "mixture-s1-yaw0"
    angles=mixed_angles() if mixed else np.zeros(720)
    pre,photos,now=(x.numpy() for x in load_view("mixed" if mixed else 0))
    with gzip.open(VIEWS/(name+".csv.gz"),"rt") as f:
        rows=list(csv.DictReader(f))
    repaired=[]
    for i,(layout,pair) in enumerate(trials(14000 if mixed else 10000)):
        lay=replace(layout,yaw=np.deg2rad(angles[i]))
        for side,c in enumerate(pair):
            pos=i*2+side
            row=rows[pos]
            assert row["case"]==c.id and int(row["index"])==pos
            a,b=int(row["choice"]),int(row["send"])
            ep=fa.build(lay,c,fa.COMMIT if a==2 else a,b)
            t=ep["timeline"]
            frames=ep["inputs"]
            assert np.array_equal(pre[pos],frames[[0,2,4,6,t.flash,t.offer]])
            if a!=2:
                assert np.array_equal(photos[pos,a],frames[t.photo])
            assert np.array_equal(now[pos],frames[t.reveal])
            assert ep["actions"][t.reveal]==fd.REPAIR[b]
            green=(ep["scenes"][t.reveal+2].latch[b]==fd.REPAIRED)
            assert int(green)==int(row["success"])==int(ep["success"])
            repaired.append(green)
    assert len(repaired)==len(rows)==1440
    return dict(run=name,episodes=len(rows),green=sum(repaired),
                repaired_pairs=int(np.array(repaired).reshape(-1,2).all(1).sum()))


if __name__=="__main__":
    out=[replay(False),replay(True)]
    print(out)
    (VIEWS/"cart_replay.json").write_text(json.dumps(out,indent=1)+"\n")
