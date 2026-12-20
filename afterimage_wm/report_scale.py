"""Inspect identical calibration launches under all twelve dynamics families."""
import json
from pathlib import Path

import numpy as np

from .audit_scale import gaps
from .build_scale import BLOCK, Bank, base_block, blocks, render
from .hidden_physics import bounds
from .scale_physics import LAWS
from .scaling_plan import DOC, DIVERSITIES, PANELS, SEEDS, roster
from .score_demo import value


LABELS = ("Mass","Axis gain","Launch saturation","Launch rotation","Viscous drag",
          "Quadratic drag","Wind","Center spring","Restitution","Tangent loss",
          "Speed-dependent bounce","Axis-specific bounce")
UNITS = ("kg","×","m/s","rad","/s","/m","m/s²","/s²","","","","")


def balance():
    """Show the panel effect on the maximum value of knowing the hidden side."""
    results = {}
    for d in DIVERSITIES:
        panels = []
        for p in PANELS:
            spec = Bank(768,d,p,SEEDS[0],"calibration")
            values = np.concatenate([gaps(x) for x in blocks(spec)])
            panels.append(dict(laws=roster(d,p,SEEDS[0]),gap=float(values.mean())))
        results[d] = dict(panels=panels,mean_gap=float(np.mean([x["gap"] for x in panels])))
    means = [row["mean_gap"] for row in results.values()]
    np.testing.assert_allclose(means,means[0],rtol=0,atol=1e-12)
    (DOC/"panel-balance.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results))


def viewer():
    base = base_block(SEEDS[0],"calibration",0)
    rows = []
    for k,name in enumerate(LAWS):
        z = render(base,[name]*BLOCK)
        d = z["inputs"]
        lo,hi = bounds(d["bodies"])
        goals = z["goals"]["goals"][:2]
        xy = z["truth"]["target"][:2]
        row = dict(lo=lo[0]-.055,hi=hi[0]+.055,start=d["bodies"][0,0,:2],
                   reset=d["demo_bodies"][0,0,:2],menu=d["actions"][0],
                   demos=z["clips"]["observed"][:2],paths=xy,
                   params=z["truth"]["coefficient"][:2],goals=goals[0],
                   reward=value(xy[None],goals,d["actions"][:2])[0])
        rows.append(dict(unit=UNITS[k],**{key:np.asarray(v,float).round(6).tolist() for key,v in row.items()}))
    html = Path(__file__).with_name("hidden_review.html").read_text(encoding="utf-8")
    def line(prefix,replacement):
        nonlocal html
        matches = [s for s in html.splitlines() if s.startswith(prefix)]
        if len(matches)!=1:
            raise ValueError(prefix)
        html = html.replace(matches[0],replacement)
    line("const labels=", "const labels="+json.dumps(LABELS)+";")
    line("   const detail=", "   const detail=labels[+el('world').value]+' '+r.params[i].toFixed(3)+' '+r.unit;")
    line("<h1>", "<h1>One arena, twelve physical mechanisms</h1>")
    line("<p>Both", "<p>Change the mechanism to compare the same launch. The twins differ only in the hidden coefficient. Use the slider to see when their paths separate.</p>")
    line("for(const id of ['world'", "for(const id of ['world','task','goal'])el(id).onchange=()=>render();")
    html = (html.replace("Hidden physics","Mechanism explorer").replace("Physics split","Mechanism")
            .replace("HIDDEN PHYSICS &nbsp; / &nbsp; PROBE","SCALING STUDY &nbsp; / &nbsp; CALIBRATION")
            .replace("Each example uses the first stored pair in its group.",
                     "Every mechanism uses calibration layout zero and the same goals and launch commands.")
            .replace("el('world').value=8;","el('world').value=3;")
            .replace("/*DATA*/",json.dumps(rows,separators=(",",":"))))
    (DOC/"mechanisms.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    DOC.mkdir(exist_ok=True,parents=True)
    balance()
    viewer()
