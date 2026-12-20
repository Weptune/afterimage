"""Create a local, self-contained view of the paired probes."""
import json
from pathlib import Path
import shutil

import numpy as np

from .build_hidden import OUT, observations, read
from .hidden_physics import bounds
from .score_demo import value

DOC = Path("docs/evidence/afterimage-wm-hidden-physics")


def report():
    DOC.mkdir(exist_ok=True,parents=True)
    for key in ("manifest","audit","controls/scores","library/scores"):
        shutil.copyfile(OUT/(key+".json"),DOC/(key.replace("/","-")+".json"))
    rows = []
    for key in json.loads((OUT/"manifest.json").read_text())["pairs"]:
        if not key.startswith("probe/"):
            continue
        d, clips = observations(OUT,key)
        t = read(OUT,key,"truth")
        goals = read(OUT,key,"goals")["goals"]
        pair = [0,int(t["twin"][0])]
        lo,hi = bounds(d["bodies"])
        paths = t["target"][pair]
        reward = value(paths[None],goals[pair],d["actions"][pair])[0]
        row = dict(lo=lo[0]-.055,hi=hi[0]+.055,start=d["bodies"][0,0,:2],
                   reset=d["demo_bodies"][0,0,:2], commands=d["demo_actions"][0],
                   menu=d["actions"][0], demos=clips[pair],paths=paths,params=t["params"][pair],
                   goals=goals[0],reward=reward)
        rows.append(dict(key=key,**{k:np.asarray(v,float).round(6).tolist() for k,v in row.items()}))
    html = Path(__file__).with_name("hidden_review.html").read_text(encoding="utf-8")
    (DOC/"review.html").write_text(html.replace("/*DATA*/",json.dumps(rows,separators=(",",":"))),
                                   encoding="utf-8")


if __name__ == "__main__":
    report()
