"""Package the locked run, diagnostic tables and first test pair for each factor."""
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .analyze_hidden import PRED, ROOT, RUN
from .build_cascade import digest
from .build_hidden import observations, read
from .hidden_physics import bounds
from .score_demo import value

DOC = Path("docs/evidence/afterimage-wm-hidden-first")


def examples():
    rows = []
    with np.load(PRED/"decisions.npz") as decisions:
        for key in json.loads((ROOT/"manifest.json").read_text())["pairs"]:
            d, clips = observations(ROOT,key)
            t = read(ROOT,key,"truth")
            goals = read(ROOT,key,"goals")["goals"]
            pair = [0,int(t["twin"][0])]
            lo,hi = bounds(d["bodies"])
            paths = t["target"][pair]
            reward = value(paths[None],goals[pair],d["actions"][pair])[0]
            row = dict(lo=lo[0]-.055,hi=hi[0]+.055,start=d["bodies"][0,0,:2],
                       reset=d["demo_bodies"][0,0,:2],menu=d["actions"][0],
                       demos=clips[pair],paths=paths,params=t["params"][pair],
                       goals=goals[0],reward=reward)
            display = {k:np.asarray(v,float).round(6).tolist() for k,v in row.items()}
            display.update(pred={},picks={})
            with np.load(PRED/(key+".npz")) as f:
                for name in f.files:
                    p = f[name]
                    p = p[0] if p.ndim==5 else p
                    display["pred"][name] = p[pair].astype(float).round(6).tolist()
                    display["picks"][name] = decisions[key+"/"+name][0,pair].tolist()
            rows.append(display)
    return rows


def viewer():
    html = Path(__file__).with_name("hidden_review.html").read_text(encoding="utf-8")
    def replace(a,b):
        nonlocal html
        assert html.count(a)==1,a
        html = html.replace(a,b)
    replace("HIDDEN PHYSICS &nbsp; / &nbsp; PROBE","FROZEN TEST &nbsp; / &nbsp; SEED 451")
    replace("Same launch, two possible futures","Did the model use the demonstrations?")
    replace("Both worlds have the same visible arena, goal and starting puck. Reveal the three demonstration paths to see what distinguishes them.",
        "The white dashed line is the forecast. The colored line is the actual path. Swap the observations to see how the predictions change for the same launch.")
    replace('<div class="grid" id="plots">','''<nav style="margin-top:10px">
    <select id="model" aria-label="Forecaster"><option value="rollout">Rollout</option>
    <option value="direct">Direct</option><option value="rollout_blind">Rollout · no clips</option>
    <option value="direct_blind">Direct · no clips</option><option value="source_id">Source equations</option>
    <option value="replay">Replay</option><option value="nominal">Nominal</option></select>
    <label><input id="swap" type="checkbox"> Swap observations</label></nav>
    <div class="grid" id="plots">''')
    replace("All curves come from simulation.","Method buttons show realized utility for the selected model’s preferred action. Swapping has no effect on methods that ignore the observations. The display toggle for demonstrations only changes their visibility.")
    replace("r.demos[i].forEach","r.demos[evidence(i)].forEach")
    replace("function plot(", "const evidence=i=>el('swap').checked?1-i:i;\nfunction plot(")
    replace(" return html+'</svg>'", """ const forecast=r.pred[el('model').value][evidence(i)][a];
 const pts=[r.start,...forecast.slice(0,t)];
 html+=path(pts,'#fff','stroke-width="2.5" stroke-dasharray="8 5"')+dot(pts[pts.length-1],4,'white');
 return html+'</svg>'""")
    replace("for(const id of ['action','demos','answer','tick'])",
            "for(const id of ['action','demos','answer','tick','model','swap'])")
    replace("if(reset)el('action').value=show?common:0;",
            "const predicted=r.picks[el('model').value].map((_,i)=>r.picks[el('model').value][evidence(i)][task][g]); if(reset)el('action').value=predicted[0];")
    replace(").join(''):''\n}", """).join(''):'';
 el('picks').innerHTML+=predicted.map((p,i)=>'<button data-index="'+p+'" class="'+(a===p?'active':'')+'">Model '+('AB'[i])+' · '+(p+1)+(show?' ('+u[i][p].toFixed(3)+')':'')+'</button>').join('')
}""")
    replace("/*DATA*/",json.dumps(examples(),separators=(",",":")))
    (DOC/"review.html").write_text(html,encoding="utf-8")


def report():
    DOC.mkdir(exist_ok=True,parents=True)
    for file in (RUN/"locked.json",ROOT/"manifest.json",ROOT/"audit.json",PRED/"forecasts.json",
                 PRED/"frozen.json",PRED/"scores.json",PRED/"decisions.npz",PRED/"intervals.json",
                 PRED/"diagnostics.json"):
        shutil.copyfile(file,DOC/file.name)
    lock = json.loads((RUN/"locked.json").read_text())
    with ZipFile(DOC/"weights.zip","w",ZIP_DEFLATED) as f:
        for name,meta in lock["results"].items():
            path = RUN/(name+".pt")
            assert digest(path)==meta["sha256"]
            f.write(path,path.name)
    viewer()


if __name__=="__main__":
    report()
