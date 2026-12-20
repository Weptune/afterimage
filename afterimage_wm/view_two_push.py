"""Generate a self-contained shot comparison from recorded predictions and simulator exits."""
import argparse
import json
from pathlib import Path

import numpy as np

from .score_gate_b15 import AIM, TRIPLETS


def export(folder):
    report = json.loads((folder/"summary.json").read_text())
    setup = json.loads((folder/"setup.json").read_text())
    truth = np.array(report["exits"])[...,TRIPLETS].sum(-1)
    data = {}
    for key,run in report["methods"].items():
        data[key] = []
        for t in sorted(run["grid"],key=int):
            grid = run["grid"][t]
            logits = np.asarray(grid["logits"])
            scores = (1/(1+np.exp(-logits)))[...,TRIPLETS].mean(-1)
            picks = np.array(grid["aims_mm"])
            ids = np.searchsorted(AIM,picks)
            np.testing.assert_allclose(np.take_along_axis(truth,ids[...,None],axis=2)[...,0],
                                       np.array(grid["by_context"])*3)
            # Preserve the original FP32 planner's tie break.
            assert np.max(scores.max(-1)-np.take_along_axis(scores,ids[...,None],axis=2)[...,0])<1e-6
            data[key].append(dict(step=int(t),picks=ids.tolist(),scores=scores.round(6).tolist()))
    payload = {"grid":dict(aim=AIM.tolist(),truth=truth.tolist(),runs=data)}
    for name,ids in (("common",setup["common"]),("all",range(11))):
        ids = sorted(ids,key=setup["aims_mm"].__getitem__)
        exact = {}
        for key,run in report["methods"].items():
            exact[key] = []
            records = json.loads((folder/key/"history.json").read_text())["history"]
            for r in records:
                if "full" not in r:
                    continue
                m=run["menus"][str(r["step"])][name]
                scores = np.asarray(r["full"])[...,ids]
                chosen = scores.argmax(-1)
                assert np.all((scores==scores.max(-1,keepdims=True)).sum(-1)==1)
                np.testing.assert_array_equal(np.array(ids)[chosen],m["picks"])
                exact[key].append(dict(step=r["step"],picks=chosen.tolist(),
                                       scores=(1/(1+np.exp(-scores))).round(6).tolist(),
                                       solved=m["solved"]))
        payload[name] = dict(aim=np.asarray(setup["aims_mm"])[ids].round(1).tolist(),
                             truth=(3*np.array(setup["labels"])[...,ids]).tolist(),runs=exact)
    (folder/"shots.html").write_text(PAGE.replace("DATA_HERE",json.dumps(payload,allow_nan=False)), encoding="utf8")


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Afterimage · The hidden shot</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b1720;color:#f4f6f7;font:16px/1.5 system-ui,sans-serif}
main{max-width:1040px;margin:auto;padding:4vw 4vw 2vw}header,article,section{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
header{justify-content:space-between;border-bottom:1px solid #314453;padding-bottom:13px}
small,label,header,footer{font-size:13px;color:#b6c8d4}strong,header b{color:#6fe1bf}
h1{font-size:clamp(26px,4vw,40px);letter-spacing:-.03em;line-height:1.1;margin:28px 0 8px}
p{color:#b6c8d4;margin:6px 0 24px}select{display:block;background:#152b39;color:white;padding:8px;border:1px solid #395261;border-radius:7px;font-size:16px;margin-top:4px}
section{margin:24px 0 15px}article{padding:18px 0;border-top:1px solid #314453}
h2{font-size:18px;margin:0}aside{min-width:130px}
.chart{flex:1;min-width:260px;display:grid;grid-template-columns:repeat(25,1fr);gap:2px}
button{display:flex;flex-direction:column;justify-content:flex-end;align-items:center;background:#172936;height:107px;border:none;padding:0;cursor:pointer;color:#b6c8d4;position:relative}
button.selected{outline:2px solid #ffbc6e;outline-offset:0;z-index:1}
button:hover,button:focus{outline:2px solid white;z-index:2}
i{display:block;background:#759dec;width:80%}em{width:100%;height:16px;margin-top:5px;background:#344959}
mark{background:none;color:#ffbc6e;font-weight:650}output{display:block;min-height:46px;padding:10px;background:#152b39;border-radius:6px;font-size:14px}
footer{padding-top:12px}.tick{color:#9bb1c0;text-align:center;font-size:11px}
@media(max-width:600px){article{display:block}aside{margin-bottom:10px}.tick{font-size:9px}section{gap:9px}}
</style><main>
<header><b>AFTERIMAGE &nbsp; / &nbsp; 08</b><span>Recorded experiment · One training layout</span></header>
<h1>Change the push. Does the aim move?</h1>
<p>Keep the puck’s starting position fixed. Compare the two pushes after the puck disappears under the bridge.</p>
<section>
<label>Starting position<select id="position"><option value="0">A</option><option value="1">B</option></select></label>
<label>First push<select id="mode"><option value="imagined">Imagined</option><option value="observed">Observed</option></select></label>
<label>Training order<select id="order"><option value="joint">Both together</option><option value="forward">Push 1 then 2</option><option value="reverse">Push 2 then 1</option><option value="alternate">Alternating</option></select></label>
<label>Menu<select id="menu"><option value="all">11 shots</option><option value="common">3 shots</option><option value="grid">25 new aims</option></select></label>
<label>Update · All four cases<select id="time"></select></label>
</section>
<small><span style="color:#92b6ff">■ Model score</span> &nbsp; <strong>■ Simulator exits</strong> (brighter means more) &nbsp; <mark>□ Model pick</mark> &nbsp; · &nbsp; Aim in mm</small>
<div id="rows"></div>
<output id="detail" aria-live="polite"></output>
<footer>Choose a bar to inspect an aim. The 3 and 11 shot menus use exact commands. The 25 new aims use mean scores across −5, 0 and +5 mm at the midpoint and end. Scores are uncalibrated. Green shows recorded simulator outcomes. This viewer plays back predictions saved during training. It runs no live inference.</footer>
</main><script>
const data=DATA_HERE, el=id=>document.getElementById(id)
function refresh(reset=false){
 const grid=el('menu').value==='grid', d=data[el('menu').value], steps=d.runs[el('order').value+'_'+el('mode').value]
 if(reset){
  el('time').innerHTML=''
  steps.forEach((s,j)=>{
   const n=s.picks.flat().reduce((v,k,i)=>v+d.truth[Math.floor(i/2)][i%2][k],0)
   el('time').add(new Option(s.step+'  ·  '+(grid?n+'/12':s.solved+'/4'),j))
  })
  el('time').selectedIndex=steps.length-1
 }
 const a=Number(el('position').value), r=steps[el('time').value]
 const exits=v=>grid?v+' / 3 exits':v?'Exit':'No exit'
 el('rows').innerHTML=''
 el('detail').textContent='Update '+r.step+'  ·  '+(r.picks[0][a]===r.picks[1][a]?'The model chose the same aim for both pushes.':'The model changed its aim by '+Math.abs(d.aim[r.picks[0][a]]-d.aim[r.picks[1][a]]).toFixed(1)+' mm.')
 for(let p=0;p<2;p++){
  const row=document.createElement('article'), k=r.picks[p][a], y=d.truth[p][a], chart=document.createElement('div')
  row.innerHTML='<aside><h2>Push '+(p+1)+'</h2><mark>'+d.aim[k]+' mm</mark><br>'+exits(y[k])+'</aside>'
  chart.className='chart'
  chart.style.gridTemplateColumns='repeat('+d.aim.length+',1fr)'
  d.aim.forEach((aim,j)=>{
   const b=document.createElement('button'), s=r.scores[p][a][j]
   const msg='Push '+(p+1)+'  ·  '+aim+' mm  ·  Model score '+s.toFixed(4)+'  ·  '+exits(y[j])+(j===k?'  ·  Model pick':'')
   if(j===k)b.className='selected'
   b.title=msg
   b.setAttribute('aria-label',msg)
   b.innerHTML='<i style="height:'+(s*78)+'%"></i><em style="background:'+['#344959','#256859','#319e84','#6fe1bf'][y[j]]+'"></em>'
   b.onclick=b.onfocus=b.onmouseenter=()=>el('detail').textContent=msg
   chart.appendChild(b)
  })
  d.aim.forEach(aim=>{const t=document.createElement('div');t.className='tick';t.textContent=!grid||aim%60===0?aim:'';chart.appendChild(t)})
  row.appendChild(chart)
  el('rows').appendChild(row)
 }
}
document.querySelectorAll('select').forEach(x=>x.onchange=()=>refresh(!['time','position'].includes(x.id)))
refresh(true)
</script></html>"""


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("runs/gate-b16-two-push"))
    export(parser.parse_args().out)
