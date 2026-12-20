"""Make an offline player from actual recorded simulation samples."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_cascade import ROOT
from .cascade import AIMS, TIMES, TRIPLES
from .score_cascade import choose

DOC = Path("docs/evidence/afterimage-wm-cascade")


def examples(folder):
    with (np.load(folder/"truth.npz") as y, np.load(folder/"public.npz") as menu,
          np.load(folder/"geometry.npz") as geo):
        utility = y["success"][..., TRIPLES].sum(-1)
        path = y["path"]
        times, edges = y["time"], y["edges"]
        cases = []
        for f, k, t in np.ndindex(len(path), 2, 2):
            hits = utility[f, :, k, t]
            if hits.max(-1).min() != 3 or (hits > 0).all(0).any():
                continue
            labels = []
            for g in range(2):
                contacts = []
                for a in TRIPLES[:, 1]:
                    seq = zip(times[f, g, k, a], edges[f, g, k, a])
                    contacts.append([[round(float(s)*1000), int(i), int(j)]
                                     for s, (i, j) in seq if i >= 0])
                labels.append(dict(start=geo["xy"][f, g].round(2).tolist(),
                                   path=path[f, g, k, TRIPLES[:, 1]].astype(float).round(2).tolist(),
                                   events=contacts, hits=hits[g].tolist(), best=int(choose(hits[g]))))
            cases.append(dict(name=f"{folder.name} · family {f} · kick {k} · goal {t}",
                              kick=round(float(menu["kick"][f, k]), 1),
                              goal=menu["goal"][f, t].round(2).tolist(), scenes=labels))
            if len(cases) == 2:
                return cases
        raise ValueError("Expected two disjoint pairs")


def render_page(root, out):
    data = [row for split in ("transfer3", "stress4", "dev3") for row in examples(root/split)]
    payload = json.dumps(dict(cases=data, aims=AIMS.tolist(), ms=np.rint(TIMES*1000).tolist()),
                         separators=(",", ":"))
    out.mkdir(exist_ok=True, parents=True)
    (out/"replay.html").write_text(HTML.replace("PAYLOAD", payload), encoding="utf-8")
    for name in ("audit.json", "manifest.json"):
        (out/name).write_bytes((root/name).read_bytes())


HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Afterimage · Cascade replay</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#09131d;color:#e2ecf2;font:16px/1.48 system-ui}
main{max-width:1120px;margin:auto;padding:4vw 3vw}h1{font-size:clamp(28px,4vw,48px);line-height:1.1;margin:10px 0}
p{color:#acbdcc;margin:12px 0 20px;max-width:780px}small{letter-spacing:2px;color:#54debb;font-weight:700}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}article,section{background:#112230;border:1px solid #254052;border-radius:16px;padding:16px}
button,select{font:inherit;color:inherit;background:#203b4d;border:1px solid #3c566b;padding:7px 12px;border-radius:8px;cursor:pointer}
button:hover,button:focus{border-color:#68f1cb}button.active{background:#5be2bf;color:#102b34}
section{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:14px 0}input{accent-color:#5be2bf;flex:1;min-width:100px}
svg{width:100%;display:block;background:#0a1924;margin:14px 0;border-radius:8px}
.score{color:#66ebc7;font-weight:650}.strip{display:flex;height:36px;align-items:end;gap:3px;margin:10px 0}
.strip button{flex:1;padding:0;border:none;border-radius:2px;background:#55dcba}.strip button.sel{outline:2px solid white}
.caption{font-size:14px;color:#b9cada}.row{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
@media(max-width:760px){.grid{grid-template-columns:1fr}select{max-width:100%}main{padding:16px}}
</style>
<main>
<small>AFTERIMAGE &nbsp; / &nbsp; CASCADE &nbsp; / &nbsp; SIMULATOR REPLAY</small>
<h1>One relay moves. Does the shot still work?</h1>
<p>The yellow puck starts in two different places. The same kick moves the green puck under cover.
Launch blue from the left to send the orange center through the white gate. Both tables use your chosen aim.</p>
<div class="row"><select aria-label="Recorded pair" id="example"></select><span id="kick"></span></div>
<section><button id="before">Initial view</button><button id="cover">Close shutter</button>
<button id="play">Play cutaway</button><input id="step" aria-label="Replay sample" type="range" min="0" max="15" value="0"><b id="clock"></b></section>
<div class="grid" id="boards"></div>
<section><b id="aim"></b><input type="range" min="0" max="32" id="shot" aria-label="Shot aim">
<button id="a">Best for A</button><button id="b">Best for B</button></section>
<p>Each bar shows hits out of three executions at the chosen height and ±1 mm. Select a bar to compare the same aim on both tables. The cutaway shows the nominal shot at 16 recorded times. Contact counts come from the event log.</p>
<p>These six examples were chosen for incompatible successful shots. Scores use every family, including impossible cases. All trajectories come from simulation. No learned forecasts are shown.</p>
</main>
<script>
const data=PAYLOAD, el=id=>document.getElementById(id);
let row, index, phase, frame, timer;
const colors=['#5bb8ff','#37d2b0','#f5ca4e','#9b89f8','#fa6c41'];
function draw(){
 el('shot').value=index;el('step').value=frame;
 el('clock').textContent=phase==='replay'?data.ms[frame]+' ms':phase==='start'?'−90 ms':'0 ms';
 el('aim').textContent='Aim '+data.aims[index]+' mm';
 el('kick').textContent='Kick '+row.kick+' mm/s · gate Y '+row.goal[1]+' mm';
 el('before').className=phase==='start'?'active':'';
 el('cover').className=phase==='hidden'?'active':'';
 el('boards').innerHTML=row.scenes.map((s,g)=>{
  const path=s.path[index], points=phase==='start'?[path[0][0],...s.start]:path[frame];
  const [gx,gy]=row.goal, contacts=s.events[index].filter(e=>e[0]<=data.ms[frame]).length;
  let art='<path d="M-260 0 H260" stroke="#324857" stroke-dasharray="4 6"/>';
  art+='<path stroke="#fff" stroke-width="4" d="M'+gx+' '+(-gy-15)+' v30"/>';
  points.forEach(([x,y],j)=>{
   const c=j===points.length-1?colors[4]:colors[j];
   if(phase==='replay') art+='<polyline points="'+path.slice(0,frame+1).map(p=>p[j][0]+','+(-p[j][1])).join(' ')+'" stroke="'+c+'" stroke-width="3" fill="none" opacity=".7"/>';
   art+='<circle cx="'+x+'" cy="'+(-y)+'" r="26" fill="'+c+'"/>';
  });
  if(phase==='hidden')art+='<rect x="-185" y="-152" height="304" width="'+(225+s.start[1][0])+'" fill="#425466"/>';
  return '<article><div class="row"><b>Layout '+(g?'B':'A')+'</b><span class="score">'+s.hits[index]+' / 3 hits</span></div><svg viewBox="-280 -145 560 290">'+art+'</svg>'+
   '<div class="caption">'+(phase==='replay'?contacts+' contacts so far':phase==='hidden'?'Same covered view':'Before the kick')+'</div>'+
   '<div class="strip">'+s.hits.map((h,i)=>'<button aria-label="Aim '+data.aims[i]+' mm, '+h+' hits" class="'+(i===index?'sel':'')+'" data-shot="'+i+'" style="height:'+(4+h*10)+'px;opacity:'+(h?1:.25)+'"></button>').join('')+'</div><div class="row caption"><span>−32 mm</span><span>+32 mm</span></div></article>';
 }).join('');
}
function stop(){clearTimeout(timer);el('play').textContent='Play cutaway';timer=null}
function view(p,t=0){stop();phase=p;frame=t;draw()}
function pick(i){stop();index=i;draw()}
function load(i){row=data.cases[i];index=row.scenes[0].best;view('start')}
function tick(){draw();if(frame===15){stop();return}timer=setTimeout(()=>{frame++;tick()},160)}
el('example').innerHTML=data.cases.map((d,i)=>'<option value="'+i+'">'+d.name+'</option>').join('');
el('example').onchange=e=>load(+e.target.value);
el('before').onclick=()=>view('start');el('cover').onclick=()=>view('hidden');
el('play').onclick=()=>{if(timer){stop();return}phase='replay';frame=0;el('play').textContent='Pause';tick()};
el('shot').oninput=e=>pick(+e.target.value);el('step').oninput=e=>view('replay',+e.target.value);
el('a').onclick=()=>pick(row.scenes[0].best);el('b').onclick=()=>pick(row.scenes[1].best);
el('boards').onclick=e=>{if(e.target.dataset.shot!==undefined)pick(+e.target.dataset.shot)};
load(0);
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=DOC)
    args = parser.parse_args()
    render_page(args.root, args.out)
