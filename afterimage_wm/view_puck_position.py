"""Produce a self-contained viewer for the recorded, unseen B1.6 layouts."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .puck_position import OUT
from .score_gate_b15 import TRIPLETS, bootstrap, digest, write_json


def png(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build(out):
    dest = out / "fit"
    base = out / "fresh" / "val"
    s = json.loads((dest / "summary.json").read_text())["fresh"]
    assert digest(base / "planning_check.npz") == s["replay"]
    assert digest(base / "manifest.json") == s["manifest"]
    meta = json.loads((base / "manifest.json").read_text())
    m = s["methods"]
    y = np.array(s["true_xy"])[..., 1]
    a, b = m["mlp"], m["linear"]
    delta = abs(np.array(a["predicted_y"]) - y) - abs(np.array(b["predicted_y"]) - y)
    exits = np.array(a["selected_exits"]) - np.array(b["selected_exits"])
    with np.load(base / "planning_check.npz") as f:
        counts = f["truth"][..., 1][..., TRIPLETS].sum(-1).astype(int)
    data = []
    for i in range(s["layouts"]):
        path = base / f"frames_{i:03d}.npz"
        assert digest(path) == meta["sha256"][path.name]
        with np.load(path) as f:
            rgb, ids = f["rgb"], f["frame_ids"]
            images = [png(rgb[ids[k, 0, 0]]) for k in (0, 2)]
        choices = {k:[row[i] for row in (m[k]["predicted_y"], m[k]["aim_mm"],
                                          m[k]["selected_exits"])] for k in ("mlp", "linear", "rgb")}
        data.append(dict(images=images, short=s["limited"][i], models=choices,
                         truth=y[i].tolist(), counts=counts[i].tolist()))
    write_json(dest / "paired.json", dict(mlp_minus_linear_y_mae_mm=float(delta.mean()),
               y_ci95=bootstrap(delta), success_ci95=bootstrap(exits/3),
               success_gain=float(exits.mean()/3),
               maximum_absolute_y_mm=float(abs(np.array(a["predicted_y"])-y).max()),
               decisions_with_an_exit=int((np.array(a["selected_exits"])>0).sum()),
               solvable=int((counts.max(-1)>0).sum())))
    page = PAGE.replace("__ROWS__", json.dumps(data, separators=(",", ":")))
    (dest / "positions.html").write_text(page, encoding="utf8")


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Afterimage · Hidden puck</title>
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui;color:#173544;background:#f4f5ef;margin:0}
main{max-width:1050px;padding:4% 3%;margin:auto}h1{font-size:clamp(29px,4vw,46px);line-height:1.1;margin:.3em 0}
header{font-size:12px;text-transform:uppercase;letter-spacing:2px;font-weight:700;color:#086959}
section{background:white;border:1px solid #d0dad8;border-radius:16px;padding:2%;margin:18px 0}
nav,aside{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
button,select{border:1px solid #9eb3bc;border-radius:8px;background:white;color:inherit;font:inherit;padding:7px 12px}
button{cursor:pointer}button:hover{background:#ebf6f2}button:active{background:#c3e2d9}
#reveal{background:#0b5458;color:white}small,footer{color:#4a6571;font-size:14px}
#panel{display:grid;grid-template-columns:18% 82%;align-items:center}img{width:100%;border-radius:8px;display:block}
svg{display:block;width:100%;font-family:system-ui}#chart{max-width:370px}aside div{max-width:500px}
@media(max-width:650px){#panel{display:block}#frames{display:flex;gap:12px}img{width:115px}#tracks{overflow:auto}#tracks svg{min-width:630px}}
</style>
<main>
<header>Afterimage &nbsp; / &nbsp; Milestone 01 &nbsp; / &nbsp; Recorded evaluation</header>
<h1>Where did the puck stop?</h1>
<p>Two starting images. Two possible pushes per image. Predict the hidden lateral position, then aim at the nearest 10 mm mark.</p>
<nav><button id="prev" aria-label="Previous layout">←</button><select id="layout" aria-label="Layout"></select><button id="next" aria-label="Next layout">→</button>
<select id="method" aria-label="Method"><option value="mlp">Neural · five models</option><option value="linear">Linear fit</option><option value="rgb">Calibrated image rule</option></select>
<button id="reveal">Reveal simulator</button><button id="miss">Next imperfect shot</button></nav>
<section><b id="status"></b>
<div id="panel"><div id="frames"></div><div id="tracks"></div></div>
<small id="legend"></small></section>
<section><aside><div id="chart"></div><div><header>All 64 fresh layouts</header><h2 id="score"></h2>
<p id="error"></p><p>The diagonal is perfect agreement. Each point represents one hidden stop. The simulator evaluates the chosen aim at −5, 0 and +5 mm.</p>
<small>The image rule gives an aiming offset, used here as a position estimate. All models use the same camera calibration.</small></div></aside></section>
<footer>Recorded MuJoCo outcomes from the same physical setup as training. The examples include short strokes and situations with no successful shot. No live simulation runs on this page.</footer>
</main>
<script>
const rows=__ROWS__;
const el=id=>document.getElementById(id), sel=el("layout"), method=el("method")
let open=false
sel.innerHTML=rows.map((r,i)=>'<option value="'+i+'">Layout '+String(i+1).padStart(2,'0')+'</option>').join('')
const svg=(w,h,s)=>'<svg viewBox="0 0 '+w+' '+h+'">'+s+'</svg>'
const txt=(x,y,s,a="start",color="#173544")=>'<text x="'+x+'" y="'+y+'" fill="'+color+'" text-anchor="'+a+'" font-size="14">'+s+'</text>'
const dot=(x,y,r,c)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>'
const X=v=>370+v*1.95
function draw(){
 const i=Number(sel.value),row=rows[i],key=method.value,[pred,aim,success]=row.models[key]
 el("status").textContent=(row.short?"Short":"Normal")+" stroke  ·  "+(open?success.reduce((a,b)=>a+b,0)+" of 12 executions succeeded":"Predictions locked")
 el("frames").innerHTML=row.images.map((v,k)=>'<div><small>Start '+("AB"[k])+'</small><img alt="Initial frame '+k+'" src="'+v+'"></div>').join('')
 let line=""
 for(let a=-120;a<=120;a+=40)line+=txt(X(a),22,a,"middle")
 line+=txt(648,22,"Aim (mm)")
 for(let j=0;j<4;j++){
  const y=70+j*89
  line+=txt(5,y+2,"AB"[j>>1]+" · Push "+(1+j%2))
  for(let k=0;k<25;k++){
   const x=X(-120+10*k), color=open?["#e2e9e9","#a8ddc7","#5fb897","#0b795f"][row.counts[j][k]]:"#e2e9e9"
   line+='<rect x="'+(x-9)+'" y="'+(y+8)+'" width="18" height="13" fill="'+color+'" rx="2"/>'
  }
  line+='<rect x="'+(X(aim[j])-9)+'" y="'+(y+6)+'" width="18" height="17" stroke="#173544" fill="none" stroke-width="2"/>'
  line+=dot(X(pred[j]),y-8,6,"#1857bc")+txt(648,y,aim[j])
  if(open)line+=dot(X(row.truth[j]),y-8,3.8,"#f37429")+txt(694,y,success[j]+"/3")
  line+=txt(136,y+41,"Estimate "+pred[j].toFixed(1)+(open?"    ·    Actual "+row.truth[j].toFixed(1):"")+" mm")
 }
 el("tracks").innerHTML=svg(750,402,line)
 el("reveal").textContent=open?"Hide simulator":"Reveal simulator"
 el("legend").textContent="Blue marks the estimate. The outline marks the selected aim."+(open?" Orange marks the true stop. Darker green means more exits across three attempts.":"")
 let count=0,err=0,n=0,plot='<path d="M40 295V15 M40 295H320 M40 295L320 15" fill="none" stroke="#809ca6"/>'
 for(const r of rows)for(let j=0;j<4;j++){
  const p=r.models[key][0][j],v=r.truth[j]
  count+=r.models[key][2][j];err+=Math.abs(p-v);n++
  plot+=dot(180+v*.84,155-p*.84,2.7,"#1857bc88")
 }
 for(const v of [-120,0,120])plot+=txt(180+v*.84,316,v,"middle")+txt(33,160-v*.84,v,"end")
 el("chart").innerHTML=svg(350,345,plot+txt(180,340,"Actual lateral stop (mm)","middle")+txt(46,16,"Estimate (mm)"))
 el("score").textContent=count+" / "+n*3+" exits · "+(100*count/(3*n)).toFixed(1)+"%"
 el("error").textContent=(err/n).toFixed(2)+" mm mean absolute lateral error across "+n+" situations."
}
function jump(step,miss=false){
 let i=Number(sel.value)
 for(let k=0;k<rows.length;k++){
  i=(i+step+rows.length)%rows.length
  if(!miss||rows[i].models[method.value][2].some(n=>n<3))break
 }
 sel.value=String(i);open=miss;draw()
}
el("prev").onclick=()=>jump(-1);el("next").onclick=()=>jump(1);el("miss").onclick=()=>jump(1,true)
el("reveal").onclick=()=>{open=!open;draw()};sel.onchange=()=>{open=false;draw()};method.onchange=draw;draw()
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    build(parser.parse_args().out)
