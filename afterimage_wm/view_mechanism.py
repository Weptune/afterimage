"""A self-contained replay of causal changes to the planner's choices."""
import json

import numpy as np

from .mechanism import OUT,SOURCE
from .score_gate_b15 import AIM,TRIPLETS


def export():
    def read(name):
        return json.loads((OUT/(name+".json")).read_text())
    weights,paths,detail,windows=map(read,("weights","paths","detail","window"))
    base=weights["baseline"]
    pair=base["prior"],base["win"]
    extra=json.loads((SOURCE/"fresh.json").read_text())
    truth=np.array(json.loads((SOURCE/"summary.json").read_text())["exits"])
    menus=dict(grid=[AIM.tolist(),truth[...,TRIPLETS].sum(-1).reshape(4,25).tolist()],
               fresh=[np.array(extra["offsets_mm"])[:,1].tolist(),
                      np.array(extra["exits"]).sum(-1).reshape(4,25).tolist()])
    examples=[]
    def add(label,a,b):
        def short(m):
            result={}
            for menu,v in m.items():
                ids=np.searchsorted(menus[menu][0],np.ravel(v["aims_mm"]))
                hits=np.asarray(menus[menu][1])[np.arange(4),ids]
                assert hits.sum()==v["exits"]
                result[menu]=ids.tolist()
            return result
        examples.append([label,short(a),short(b)])
    for name,k in [("Swap spatial changes between pushes","swap_delta"),
                   ("Swap private slots between pushes","swap_mem"),
                   ("Clear spatial changes","clear_delta"),("Erase private slots","erase_mem"),
                   ("Disable all memory reads throughout","no_read_anywhere")]:
        add(name,pair[1],paths["paths"][k])
    add("Compare updates 95 and 100",*pair)
    for label,k in [("Visual input projection","input_linear"),("Spatial attention","attention"),
                    ("Visual output projection","output_linear")]:
        for i,direction in enumerate(("repair","damage")):
            add(f"{label} from update {100-5*i}",pair[i],detail["detail"][k][direction])
    for name,k in [("First three shot steps","0_3"),("Shot steps 2 and 3","1_3"),("Full shot","0_7")]:
        add(name+" with update 100 weights",pair[0],windows["windows"][k]["repair"])
    for case in ("repeat","choice1","choice2","observed","observed_choice"):
        add("Compare with "+case.replace("_"," "),pair[1],base[case])
    data=dict(menus=menus,examples=examples)
    (OUT/"inspect.html").write_text(PAGE.replace("PAYLOAD",json.dumps(data)),encoding="utf8")


PAGE="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Afterimage · What carries the push?</title>
<style>
body{margin:auto;max-width:960px;background:#0c1821;color:#edf5fc;font:16px/1.55 system-ui;padding:4vw}
header,nav,h2,article{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{border-bottom:1px solid #364653;padding-bottom:14px}b{color:#68e1c4}
h1{font-size:clamp(26px,4vw,40px);letter-spacing:-.04em;margin:22px 0 0}
p,small{color:#afbfce}select{font:inherit;background:#152737;color:inherit;padding:9px;max-width:100%;border:1px solid #537187;border-radius:6px}
nav{justify-content:start;margin:22px 0}h2{font-size:17px;margin:0 0 12px}
section{background:#142533;border-radius:10px;padding:18px;margin:14px 0}
article{border-top:1px solid #304554;padding:10px 0}aside{font-size:14px;min-width:125px}
.band{display:grid;grid-template-columns:repeat(25,1fr);gap:3px;min-width:240px;flex:1}
i{height:28px;border-radius:2px}i.hit{outline:3px solid #ffbc67;outline-offset:1px}
output{font-variant-numeric:tabular-nums;font-size:14px;min-width:136px;text-align:right}mark{color:#ffbc67;background:none}
</style>
<header><b>AFTERIMAGE &nbsp; / &nbsp; 08</b><small>Frozen checkpoint replay · Four decisions</small></header>
<h1>What carries the first push?</h1>
<p>The puck is hidden. Exchange one part of the model’s state between two pushes at the same starting position. Compare its chosen aim against the original simulator outcomes.</p>
<nav><select id="change" aria-label="Intervention"></select><select id="menu" aria-label="Aims"><option value="fresh">Fresh aims</option><option value="grid">Standard grid</option></select></nav>
<small>Lower to higher aim in mm &nbsp; · &nbsp; <b>■ Brighter green means more exits</b> &nbsp; · &nbsp; <mark>□ Model pick</mark></small>
<div id="panels"></div><p>Each shot is scored at −5, 0 and +5 mm. Hover over an aim for its simulator result. These are recorded decisions on one familiar layout. The update 95 and 100 weights come from the same imagined run.</p>
<script>
const d=PAYLOAD,el=id=>document.getElementById(id)
d.examples.forEach((r,i)=>el('change').add(new Option(r[0],i)))
function draw(){
 const j=Number(el('change').value), ex=d.examples[j],key=el('menu').value,[aim,y]=d.menus[key]
 const box=el('panels');box.innerHTML=''
 const labels=j===5?['Update 95','Update 100']:[j<5||j>=15||[7,9,11].includes(j)?'Update 100':'Update 95',ex[0]]
 for(let k=0;k<2;k++){
  const panel=document.createElement('section'), picks=ex[k+1][key], total=picks.reduce((s,v,i)=>s+y[i][v],0)
  panel.innerHTML='<h2>'+labels[k]+'<b>'+total+' / 12 exits</b></h2>'
  for(const i of [0,2,1,3]){
   const a=document.createElement('article'), band=document.createElement('div'), p=picks[i]
   a.innerHTML='<aside>Start '+'AB'[i%2]+' · Push '+(i<2?1:2)+'</aside>'
   band.className='band'
   aim.forEach((x,n)=>{
    const b=document.createElement('i'),hits=y[i][n]
    b.style.background=['#304759','#236b63','#3c9d8c','#68e1c4'][hits]
    if(n===p)b.className='hit'
    b.title=x.toFixed(2)+' mm · '+hits+'/3 exits'
    band.appendChild(b)
   })
   a.appendChild(band)
   const result=document.createElement('output')
   result.innerHTML='<mark>'+aim[p].toFixed(2)+' mm</mark> · '+y[i][p]+'/3'
   a.appendChild(result);panel.appendChild(a)
  }
  box.appendChild(panel)
 }
}
el('change').onchange=el('menu').onchange=draw
draw()
</script></html>"""


if __name__=="__main__":
    export()
