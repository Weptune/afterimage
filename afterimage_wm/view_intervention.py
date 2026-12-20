"""Export selected timing pairs and their complete response curves, offline."""
import json
from pathlib import Path
import shutil

import numpy as np

from .audit_intervention import audit, other_objectives
from .build_intervention import ROOT, verify
from .intervention import COMBOS, NOVEL, PULSES
from .score_intervention import choose

DOC = Path("docs/evidence/afterimage-wm-intervention")


def export(root=ROOT, doc=DOC):
    audit(root)
    folder = root/"dev"
    with np.load(verify(folder, "public")) as f, np.load(verify(folder, "truth")) as t:
        xy = f["xy"]
        u, pre = t["utility"], t["before"]
        position, velocity = t["position"], t["velocity"]
        extra = other_objectives(xy, t["final"], t["crossing"])
        rows = []
        for launch in range(4):
            a, b = np.flatnonzero((COMBOS[:, 0] == launch) & NOVEL)
            for i in range(len(xy)):
                pick = choose(u[i, [a,b], 0])
                if (3 in pre[i,a,1] or 3 not in pre[i,b,1] or abs(int(pick[0])-int(pick[1])) < 4
                        or u[i,[a,b],0].max(-1).min() < .8):
                    continue
                pair = []
                for j in (a, b):
                    values = np.stack([*u[i,j], extra["protect"][i,j], extra["park"][i,j]])
                    pair.append(dict(ms=round(1000*f["clock"][j]), p=position[i,j,1].round(2).tolist(),
                                     v=velocity[i,j,1].round(2).tolist(),
                                     best=choose(values).tolist(), values=values.round(5).tolist()))
                rows.append(dict(name=f'Layout {i} · launch {f["launch"][a]:g} mm',
                                 goals=f["goals"][i,:,1].round(1).tolist(), pair=pair))
                break
    if len(rows) < 2:
        raise ValueError("Insufficient before and after examples")
    doc.mkdir(exist_ok=True, parents=True)
    for key in ("audit.json", "manifest.json"):
        shutil.copyfile(root/key, doc/key)
    payload = json.dumps(dict(rows=rows, pulses=PULSES.tolist()), separators=(",", ":"))
    (doc/"timing.html").write_text(PAGE.replace("PAYLOAD", payload), encoding="utf-8")


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Afterimage · When to intervene</title>
<style>
body{font:16px/1.5 system-ui;background:#091721;color:#e5f1f8;margin:0}
main{max-width:1080px;margin:auto;padding:4vw}small{color:#60e6bf;letter-spacing:2px}
h1{font-size:clamp(26px,4vw,48px);line-height:1.1;margin:12px 0}
p{max-width:780px;color:#b1cad7}section,article{background:#112735;border:1px solid #304d5c;border-radius:16px;padding:18px}
section{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:16px 0}input{accent-color:#55dbc0;flex:1;min-width:130px}
select,button{font:inherit;color:inherit;background:#204458;border-radius:8px;padding:8px 12px;border:1px solid #427086;cursor:pointer;max-width:100%}
button:hover{background:#30586b}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
svg{display:block;width:100%;background:#091b28;border-radius:10px;margin:14px 0}
.split{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
em{font-style:normal;color:#60e6bf;font-weight:650}footer{font-size:14px;color:#a8c4d4}
@media(max-width:780px){.grid{grid-template-columns:1fr}}
</style><main><small>AFTERIMAGE &nbsp; / &nbsp; SIMULATOR CUTAWAY</small>
<h1>Same launch. Different moment to act.</h1>
<p>Apply a sideways pulse to yellow. On the left, green is about to strike it. On the right, yellow is already moving. Try the best pulse for one moment and see what it scores at the other.</p>
<section><select id="scene" aria-label="Scenario"></select><select id="task" aria-label="Objective"></select></section>
<div class="grid" id="cards"></div>
<section><b id="value"></b><input id="dial" type="range" min="0" max="66" aria-label="Pulse in mm per second"><button id="zero">Zero pulse</button></section>
<p id="detail"></p>
<footer>Snapshots reveal the true state immediately before intervention for a nominal launch. A blind planner only sees the start and commands. White lines indicate current motion. The curves show simulator utility from 0 to 1, averaged over three launch errors. The examples were selected for different optimal pulses. No model forecasts.</footer>
</main><script>
const d=PAYLOAD,$=id=>document.getElementById(id);
let scene,task=0,k=33;
function show(){
 $('dial').value=k;$('value').textContent='Pulse '+d.pulses[k]+' mm/s';
 $('detail').textContent=task<2?'Send the orange center across the white gate near Y = '+scene.goals[task]+' mm. Precision falls smoothly with distance.':task===2?'Keep the orange target within 1 mm of its start while minimizing pulse strength.':'Send orange across the plane and finish with yellow near the horizontal centerline.';
 $('cards').innerHTML=scene.pair.map((s,j)=>{
 const u=s.values[task],best=s.best[task],colors=['#68b4ff','#55dfae','#f6cf56','#ff8257'];
 let board='<path d="M-260 0 H240" stroke="#365966" stroke-dasharray="4 5"/>';
 if(task!==2)board+='<path d="M'+(s.p[3][0]+75)+' '+(task===3?-65:-scene.goals[task]-4)+' v'+(task===3?130:8)+'" stroke="white" stroke-width="4"/>';
 s.p.forEach(([x,y],i)=>{board+='<circle cx="'+x+'" cy="'+(-y)+'" r="26" fill="'+colors[i]+'"/><path d="M'+x+' '+(-y)+' l'+s.v[i][0]*.043+' '+(-s.v[i][1]*.043)+'" stroke="white" stroke-width="3"/>'});
 const pts=u.map((v,i)=>(10+i*7)+','+(101-91*v)).join(' ');
 return '<article><div class="split"><b>'+s.ms+' ms · '+(j?'After':'Before')+' contact</b><em>'+u[k].toFixed(3)+' / 1</em></div>'+
 '<svg viewBox="-247 -80 482 160">'+board+'</svg><footer>Yellow velocity &nbsp; ('+s.v[2].map(Math.round).join(', ')+') mm/s</footer>'+
 '<svg viewBox="0 0 482 112"><polyline points="'+pts+'" stroke="#60e6bf" stroke-width="3" fill="none"/><path d="M'+(10+k*7)+' 5 V106" stroke="white"/><circle cx="'+(10+k*7)+'" cy="'+(101-91*u[k])+'" r="4" fill="white"/></svg>'+
 '<div class="split"><button data-best="'+best+'">Use best · '+d.pulses[best]+' mm/s</button><span>Best '+u[best].toFixed(3)+'</span></div></article>';
 }).join('');
}
function load(i){scene=d.rows[i];$('task').innerHTML=['Aim for Y = '+scene.goals[0]+' mm','Aim for Y = '+scene.goals[1]+' mm','Protect orange','Center yellow after transfer'].map((s,j)=>'<option value="'+j+'">'+s+'</option>').join('');$('task').value=task;k=scene.pair[0].best[task];show()}
$('scene').innerHTML=d.rows.map((s,i)=>'<option value="'+i+'">'+s.name+'</option>').join('');
$('scene').onchange=e=>load(+e.target.value);
$('task').onchange=e=>{task=+e.target.value;show()};
$('dial').oninput=e=>{k=+e.target.value;show()};
$('zero').onclick=()=>{k=33;show()};
$('cards').onclick=e=>{if(e.target.dataset.best!==undefined){k=+e.target.dataset.best;show()}};
load(0);
</script></html>"""
if __name__ == "__main__":
    export()
