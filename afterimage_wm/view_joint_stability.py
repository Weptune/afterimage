"""Compare four sets of recorded planner choices on the exact same controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from .fit_joint_stability import OUT,CONTROL
from .score_gate_b15 import AIM,TRIPLETS
from .plot_joint_stability import LABELS,MODES


def build(folder):
    scored=json.loads((folder/"summary.json").read_text())["methods"]
    new=json.loads((folder/"novel.json").read_text())
    old=json.loads((CONTROL/"fresh.json").read_text())
    grid=np.asarray(json.loads((CONTROL/"summary.json").read_text())["exits"])
    data=dict(grid=(AIM,grid[...,TRIPLETS]),novel=(np.array(new["offsets_mm"])[:,1],np.array(new["exits"])),
              fresh=(np.array(old["offsets_mm"])[:,1],np.array(old["exits"])))
    payload={}
    for menu,(aims,exits) in data.items():
        picks={}
        hits=exits.sum(-1).reshape(4,-1)
        for run,rec in scored.items():
            entries={"100":rec[menu]} if menu=="fresh" else rec[menu]
            picks[run]={}
            for t,entry in entries.items():
                idx=np.searchsorted(aims,np.ravel(entry["aims_mm"]))
                np.testing.assert_array_equal(aims[idx],np.ravel(entry["aims_mm"]))
                np.testing.assert_allclose(hits[np.arange(4),idx],3*np.ravel(entry["by_context"]))
                picks[run][t]=idx.tolist()
        payload[menu]=dict(aims=aims.round(2).tolist(),hits=hits.tolist(),picks=picks)
    obj=dict(menus=payload,arms=LABELS,modes=MODES)
    (folder/"compare.html").write_text(HTML.replace("DATA_HERE",json.dumps(obj,allow_nan=False)),encoding="utf8")


HTML="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Afterimage · Same shot, four models</title>
<style>
body{background:#0b1621;color:#eff6fc;font:16px/1.5 system-ui;margin:0 auto;padding:3vw 4vw;max-width:1080px}
header,nav,h2,article{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{border-bottom:1px solid #314656;padding-bottom:14px}
h1{font-size:clamp(26px,4vw,39px);letter-spacing:-.035em;margin:22px 0 0}
p,label,small{color:#b7cad9}b{color:#6ee6cb}mark{background:none;color:#ffc474}
select{background:#182f40;border:1px solid #456075;color:white;display:block;font:16px system-ui;padding:9px;border-radius:6px;margin-top:4px}
nav{justify-content:flex-start;margin:18px 0}label{font-size:14px}
section{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0}
article{background:#142736;border-radius:10px;padding:14px 18px;display:block}
h2{font-size:17px;margin:0 0 10px}h2 span{font-size:14px;color:#c2d4e0}
.line{margin:10px 0;display:flex;justify-content:space-between;gap:12px;font-size:14px}
.strip{display:grid;grid-template-columns:repeat(25,1fr);gap:3px}
button{height:23px;border:0;cursor:pointer;padding:0;border-radius:2px}
button.selected{outline:2px solid #ffc474;outline-offset:1px}
button:focus,button:hover{outline:2px solid white}
output{color:#dceffd;font-size:15px;display:block;min-height:26px}
@media(max-width:780px){section{grid-template-columns:1fr}h2{font-size:16px}}
</style><main>
<header><b>AFTERIMAGE &nbsp; / &nbsp; 08</b><small>Joint training &nbsp; · &nbsp; Recorded predictions</small></header>
<h1>Which shots stay reliable?</h1>
<p>Each model chooses from the same 25 aims. A decision counts as robust when it succeeds at −5, 0 and +5 mm from the chosen aim.</p>
<nav><label>First push<select id="mode"></select></label>
<label>Evaluation menu<select id="menu"><option value="novel">New aims</option><option value="grid">Standard grid</option><option value="fresh">Previous random aims</option></select></label>
<label>Update<select id="time"></select></label></nav>
<small>Lower to higher aim in mm &nbsp; · &nbsp; <b>■ Brightest green means 3 exits</b> &nbsp; · &nbsp; <mark>□ Selected aim</mark></small>
<section id="panels"></section>
<output id="info" aria-live="polite"></output>
<p>Both imagined fits use the same seed and starting weights. Observed mode includes the executed push. These are simulator replays on one training layout. The previous random menu was tested only at update 100.</p>
</main><script>
const data=DATA_HERE, el=id=>document.getElementById(id)
for(const [v,name] of Object.entries(data.modes))el('mode').add(new Option(name,v))
function draw(){
 const box=el('panels'),m=data.menus[el('menu').value]
 box.innerHTML=''
 el('info').textContent='Select an aim to inspect the simulator result.'
 for(const [arm,title] of Object.entries(data.arms)){
  const idx=m.picks[arm+'_'+el('mode').value][el('time').value]
  const y=idx.map((k,i)=>m.hits[i][k])
  const panel=document.createElement('article')
  panel.innerHTML='<h2>'+title+'<span>'+y.filter(n=>n===3).length+'/4 robust · '+y.reduce((a,b)=>a+b,0)+'/12 exits</span></h2>'
  for(const i of [0,2,1,3]){
   const pos='Start '+'AB'[i%2]+' · Push '+(i<2?1:2)
   const row=document.createElement('div'), strip=document.createElement('div')
   row.className='line';strip.className='strip'
   row.innerHTML=pos+'<span><mark>'+m.aims[idx[i]]+' mm</mark> · '+y[i]+'/3</span>'
   m.aims.forEach((x,j)=>{
    const btn=document.createElement('button'),n=m.hits[i][j]
    btn.style.background=['#304758','#246e65','#3aa18d','#6ee6cb'][n]
    if(j===idx[i])btn.className='selected'
    btn.title=title+' · '+pos+' · '+x+' mm · '+n+'/3 exits'+(j===idx[i]?' · Selected':'')
    btn.setAttribute('aria-label',btn.title)
    btn.onclick=btn.onfocus=btn.onmouseenter=()=>el('info').textContent=btn.title
    strip.appendChild(btn)
   })
   panel.appendChild(row);panel.appendChild(strip)
  }
  box.appendChild(panel)
 }
}
function updateMenu(){
 const t=el('time'),prev=t.value
 t.innerHTML=''
 const steps=Object.keys(data.menus[el('menu').value].picks.control_imagined_1)
 for(const step of steps)t.add(new Option(step,step))
 t.value=steps.includes(prev)?prev:'100'
 draw()
}
el('mode').onchange=el('time').onchange=draw
el('menu').onchange=updateMenu
updateMenu()
</script></html>"""


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    build(parser.parse_args().out)
