"""Interactive review of the saved final shot choices on the two transfer menus."""
import argparse
import json
from pathlib import Path

import numpy as np

from .score_gate_b15 import AIM, TRIPLETS


def export(folder):
    results=json.loads((folder/"summary.json").read_text())
    extra=json.loads((folder/"fresh.json").read_text())
    payload={}
    for key in ("fresh","grid"):
        if key=="fresh":
            aims=np.array(extra["offsets_mm"])[:,1]
            success=np.array(extra["exits"]).sum(-1)
        else:
            aims=AIM
            success=np.array(results["exits"])[...,TRIPLETS].sum(-1)
        methods={}
        for name,m in results["methods"].items():
            g=m["fresh"] if key=="fresh" else m["grid"]["100"]
            picked=np.searchsorted(aims,g["aims_mm"])
            np.testing.assert_array_equal(aims[picked],g["aims_mm"])
            np.testing.assert_allclose(np.take_along_axis(success,picked[...,None],axis=-1)[...,0],
                                       3*np.asarray(g["by_context"]))
            logits=np.array(g["logits"])
            pred=1/(1+np.exp(-logits))
            triples=pred.reshape(2,2,25,3) if key=="fresh" else pred[...,TRIPLETS]
            scores=triples.mean(-1)
            assert (scores.max(-1)-np.take_along_axis(scores,picked[...,None],axis=-1)[...,0]).max()<1e-6
            methods[name]=dict(picks=picked.flatten().tolist(),scores=scores.reshape(4,25).round(6).tolist())
        payload[key]=dict(aims=aims.round(2).tolist(),truth=success.reshape(4,25).tolist(),runs=methods)
    (folder/"compare.html").write_text(PAGE.replace("PAYLOAD",json.dumps(payload,allow_nan=False)),encoding="utf8")


PAGE="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Afterimage · Two pushes</title>
<style>
*{box-sizing:border-box} body{font:16px/1.5 system-ui,sans-serif;background:#0d1924;color:#f4f8ff;margin:0}
main{max-width:1150px;padding:3% 4%;margin:auto}h1{font-size:clamp(26px,4vw,38px);letter-spacing:-.035em;margin:16px 0 0}
p,small,output{color:#bbcad8}header,nav,h2{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header{border-bottom:1px solid #385063;padding-bottom:14px}b{color:#76e0c2}mark{color:#ffbf7c;background:none}
select{padding:8px;font:inherit;border:1px solid #435762;border-radius:5px;color:white;background:#182f41}
nav{justify-content:start;margin:20px 0 12px}section{display:grid;grid-template-columns:1fr 1fr;gap:28px}
h2{font-size:18px}h2 span{font-size:14px;color:#bbcad8}
article{border-top:1px solid #304455;padding:12px 0;font-size:14px}
.band{display:grid;gap:2px;grid-template-columns:repeat(25,1fr);height:70px;margin-top:8px}
button{border:0;padding:0;display:flex;flex-direction:column;justify-content:flex-end;background:#192e3f;cursor:pointer}
button.picked{outline:2px solid #ffbf7c}button:focus,button:hover{outline:2px solid #fff}
i{background:#87acff;width:100%}em{width:100%;height:12px;margin-top:3px}
output{display:block;min-height:45px;background:#1a2d3d;padding:10px;font-size:14px}
@media(max-width:760px){section{grid-template-columns:1fr}header,small{font-size:12px}}
</style><main>
<header><b>AFTERIMAGE &nbsp; / &nbsp; LAYOUT 08</b><small>Recorded predictions · Update 100</small></header>
<h1>Which shot brings the puck back out?</h1>
<p>Change the first push while keeping starting position A or B fixed. Compare the two training objectives on aims excluded from training.</p>
<nav><select id="run" aria-label="Experiment"><option value="imagined_1">Imagined · Run 1</option><option value="imagined_2" selected>Imagined · Run 2</option><option value="observed_1">Observed</option></select>
<select id="menu" aria-label="Menu"><option value="fresh">25 fresh aims</option><option value="grid">25 grid aims</option></select></nav>
<small><span style="color:#87acff">■ Model score</span> &nbsp; <b>■ Simulator exits</b> (brighter means more) &nbsp; <mark>□ Chosen aim</mark> &nbsp; · &nbsp; Lower to higher offsets from left to right</small>
<section id="results"></section><output id="detail" aria-live="polite"></output>
<p>Each recommendation is tested at −5, 0 and +5 mm. An aim must succeed on all three attempts to count toward the four situations. Model scores are averages over those attempts and are uncalibrated. This is a replay on one training layout.</p>
</main><script>
const data=PAYLOAD, el=id=>document.getElementById(id)
function refresh(){
 const d=data[el('menu').value], box=el('results')
 box.innerHTML=''
 el('detail').textContent='Select a bar to inspect its score and simulator results.'
 for(const method of ['control','choice']){
  const title=method==='control'?'Ranking only':'Ranking + choice loss'
  const r=d.runs[method+'_'+el('run').value], panel=document.createElement('div')
  const hits=r.picks.map((k,i)=>d.truth[i][k])
  panel.innerHTML='<h2>'+title+'<span>'+hits.filter(x=>x===3).length+'/4 robust · '+hits.reduce((a,b)=>a+b,0)+'/12 exits</span></h2>'
  for(const i of [0,2,1,3]){
   const label='Position '+'AB'[i%2]+' · Push '+(i<2?1:2), row=document.createElement('article')
   row.innerHTML=label+' &nbsp; <mark>'+d.aims[r.picks[i]]+' mm</mark> &nbsp; '+hits[i]+'/3 exits'
   const band=document.createElement('div')
   band.className='band'
   d.aims.forEach((a,j)=>{
    const btn=document.createElement('button'), s=r.scores[i][j], n=d.truth[i][j]
    if(j===r.picks[i])btn.className='picked'
    btn.innerHTML='<i style="height:'+(s*74)+'%"></i><em style="background:'+['#34485b','#286751','#3d9d82','#76e0c2'][n]+'"></em>'
    btn.title=title+' · '+label+' · '+a+' mm · Score '+s.toFixed(4)+' · '+n+'/3 exits'+(j===r.picks[i]?' · Chosen':'')
    btn.setAttribute('aria-label',btn.title)
    btn.onfocus=btn.onclick=btn.onmouseenter=()=>el('detail').textContent=btn.title
    band.appendChild(btn)
   })
   row.appendChild(band)
   panel.appendChild(row)
  }
  box.appendChild(panel)
 }
}
el('run').onchange=el('menu').onchange=refresh
refresh()
</script></html>"""


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("runs/gate-b16-joint-choice"))
    export(parser.parse_args().out)
