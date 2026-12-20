"""Replay recorded puck paths and decisions from Experiment C, without running a model."""
import argparse
import json
from pathlib import Path

import numpy as np

from .build_early_geometry import COUNT, OUT, digest
from .view_puck_position import png

LABELS = dict(hybrid="C · geometry + visual rollout",geometry="Geometry rollout only",
              direct="Direct · early geometry",direct_dino="Direct · final DINO",
              B="B · visual rollout",small="Small RGB predictor",swap_start="C · swapped starts")


def build(out):
    r = json.loads((out/"summary.json").read_text())["test"]
    assert digest(out/"test_predictions.npz")==r["predictions"]
    with np.load(out/"test_predictions.npz") as f:
        paths = {k:f[k+"_trajectory"] for k in ("hybrid","geometry","B")}
    scenes = []
    for i in range(COUNT):
        with np.load(out/"test"/f"inputs_{i:03d}.npz") as f:
            images = [png(x) for x in f["rgb"]]
        with np.load(out/"test"/f"labels_{i:03d}.npz") as f:
            true = f["trajectory"][:,1:7].round(3).tolist()
        methods = {}
        for k in LABELS:
            m = r["methods"][k]
            methods[k] = dict(y=m["predicted_y"][i],x=m["predicted_x"][i],
                exits=m["selected_exits"][i],aim=m["aim_mm"][i],
                path=paths[k][i].round(3).tolist() if k in paths else None)
        scenes.append(dict(images=images,truth=true,stop=r["true_xy"][i],
                           short=r["limited"][i],methods=methods))
    page = PAGE.replace("__RECORDS__", json.dumps(scenes,separators=(",",":")))
    page = page.replace("__NAMES__", json.dumps(LABELS))
    (out/"paths.html").write_text(page,encoding="utf8")


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>Afterimage · Experiment C</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5ef;color:#133539;font:16px/1.5 system-ui}
main{max-width:1080px;margin:auto;padding:32px 3%}header,small{font-weight:650;letter-spacing:.09em;text-transform:uppercase;font-size:12px;color:#22665f}
h1{margin:6px 0;font-size:clamp(26px,4vw,43px);letter-spacing:-.035em}p{margin:4px 0 18px}
nav,.strip,.caption{display:flex;align-items:center;gap:9px;flex-wrap:wrap}
button,select{border-radius:7px;font:inherit;color:inherit;background:white;border:1px solid #aac1bb;padding:8px 11px;cursor:pointer}
button:hover{border-color:#186853}#reveal{background:#144e48;color:white}
.strip{margin:16px 0 12px;justify-content:space-between}.strip strong{font-size:19px}
#cards{display:grid;grid-template-columns:1fr 1fr;gap:12px}
article,section{border:1px solid #d3ded7;border-radius:14px;background:white;padding:16px}
.caption{justify-content:space-between;font-weight:650}img{width:74px;border-radius:6px}svg{display:block;width:100%}
.caption span{font-size:14px;font-weight:500}.good{color:#06755e}.bad{color:#a24624}
section{margin-top:20px}#bars button{display:grid;width:100%;grid-template-columns:35% 1fr 18%;align-items:center;border:0;text-align:left;font-size:14px}
#bars button:hover,#bars .active{background:#eff5f3}#bars b{text-align:right}i{display:block;height:9px;background:#5f9990;border-radius:3px}
.active i{background:#1252b7}footer{font-size:14px;color:#506667;margin-top:14px}
@media(max-width:650px){#cards{grid-template-columns:1fr}button,select{font-size:14px}#bars button{grid-template-columns:45% 1fr 23%}}
</style>
<main><header>Afterimage · Experiment C · Recorded evaluation</header>
<h1>One table, four possible outcomes</h1>
<p>Two starting positions, each with two possible pushes. Compare the predicted stop and follow-up aim before revealing the simulator.</p>
<nav><button id="prev" aria-label="Previous layout">←</button><select id="layout" aria-label="Layout"></select>
<button id="next" aria-label="Next layout">→</button><select id="model" aria-label="Method"></select>
<button id="reveal">Reveal simulator</button><button id="diff">Next disagreement</button></nav>
<div class="strip"><strong id="title"></strong><span id="legend"></span></div>
<div id="cards"></div>
<footer>Top-down coordinates in mm with equal axis scales. Blue shows the forecast and the dashed line marks the selected aim. Paths connect six recorded states. Direct predictors estimate only the stop. The shaded band marks the bridge center region schematically.</footer>
<section><header>128 unseen layouts · 512 decisions · 1,536 executions</header><h2 id="headline"></h2>
<div id="bars"></div><footer>Choose any row to compare it on the same layout. Each decision was tested at −5, 0 and +5 mm around the chosen aim. Disagreements compare C with the direct early-geometry predictor by successful executions.</footer></section></main>
<script>
const names=__NAMES__,rows=__RECORDS__,el=id=>document.getElementById(id)
const layout=el("layout"),model=el("model")
let shown=false
layout.innerHTML=rows.map((r,i)=>'<option value="'+i+'">Layout '+(i+1)+'</option>').join('')
model.innerHTML=Object.entries(names).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join('')
const X=x=>250+x*.94,Y=y=>143-y*.94
const line=(x,y,a,b,c)=>'<line x1="'+x+'" y1="'+y+'" x2="'+a+'" y2="'+b+'" stroke="'+c+'" stroke-dasharray="4 4"/>'
function track(points,color){
 const positions=points.map(p=>X(p[0])+','+Y(p[1])).join(' ')
 return '<polyline points="'+positions+'" stroke="'+color+'" stroke-width="2.4" fill="none"/>'+points.map((p,k)=>'<circle cx="'+X(p[0])+'" cy="'+Y(p[1])+'" r="'+(k===points.length-1?5:3)+'" fill="'+color+'"/>').join('')
}
const sum=a=>a.reduce((x,y)=>x+y,0)
function draw(){
 const r=rows[+layout.value],key=model.value,m=r.methods[key]
 el("title").textContent=(r.short?"Short stroke":"Normal stroke")+" · "+(shown?sum(m.exits)+"/12 exits":"Predictions locked")
 el("legend").textContent=shown?"Blue · predicted    /    Orange · simulated":"Blue · predicted"
 el("reveal").textContent=shown?"Hide simulator":"Reveal simulator"
 el("cards").innerHTML=m.y.map((y,j)=>{
  let g='<rect x="211" y="10" width="78" height="266" rx="6" fill="#edf1f3"/>'
  for(const u of [-120,-60,0,60,120]){
   g+=line(42,Y(u),349,Y(u),"#c8dad5")+'<text x="36" y="'+(Y(u)+4)+'" font-size="12" fill="#637c7e" text-anchor="end">'+u+'</text>'
  }
  g+=line(42,Y(m.aim[j]),349,Y(m.aim[j]),"#1648a1")
  g+=track(m.path?m.path[j]:[[m.x[j],y]],"#1252b7")
  if(shown)g+=track(r.truth[j],"#e16b30")
  const score=shown?'<b class="'+(m.exits[j]===3?"good":"bad")+'">'+m.exits[j]+'/3 exits</b>':''
  return '<article><div class="caption"><img src="'+r.images[j>>1]+'" alt="Starting image">Start '+"AB"[j>>1]+' · Push '+(1+j%2)+'<span>Aim '+m.aim[j]+' mm</span></div><svg viewBox="0 0 360 285">'+g+'</svg><div class="caption"><span>Stop Y '+y.toFixed(1)+(shown?' · True Y '+r.stop[j][1].toFixed(1):'')+' mm</span>'+score+'</div></article>'
 }).join('')
 el("bars").innerHTML=Object.entries(names).map(([k,v])=>{
  const count=sum(rows.map(r=>sum(r.methods[k].exits)))
  const rate=(count*100/(12*rows.length)).toFixed(1)
  if(k===key)el("headline").textContent=count+" exits · "+rate+"% · "+v
  return '<button class="'+(key===k?"active":"")+'" onclick="selectModel(this.value)" value="'+k+'"><span>'+v+'</span><i style="width:'+rate+'%"></i><b>'+rate+'%</b></button>'
 }).join('')
}
function selectModel(k){model.value=k;draw()}
function move(step,diff=false){
 let i=+layout.value
 for(let n=0;n<rows.length;n++){
  i=(i+step+rows.length)%rows.length
  const m=rows[i].methods
  if(!diff||m.hybrid.exits.some((v,k)=>v!==m.direct.exits[k]))break
 }
 if(diff)model.value="hybrid"
 layout.value=String(i);shown=diff;draw()
}
el("prev").onclick=()=>move(-1);el("next").onclick=()=>move(1);el("diff").onclick=()=>move(1,true)
el("reveal").onclick=()=>{shown=!shown;draw()};layout.onchange=()=>{shown=false;draw()};model.onchange=draw;draw()
</script></html>"""


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    build(p.parse_args().out)
