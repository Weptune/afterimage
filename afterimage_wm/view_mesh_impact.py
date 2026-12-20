"""Create an offline viewer for all eligible paired restarts."""
import json

import numpy as np

from .report_mesh_impact import DATA, DEST, load, norm


def main():
    rows=[]
    for world in json.loads((DATA/"manifest.json").read_text()):
        name=world["id"]
        r=load("ref",[name])
        models=[load(w,[name]) for w in (96,192,416,832)]
        for i,t in enumerate(r["step"]):
            j=t+1
            truth=r["truth"][i,:,1]
            control=r["ctrl"][i,:,1]
            dv=truth[j,3:6]-control[j,3:6]
            if not r["first"][i] or norm(dv)<.25 or j>6:
                continue
            def path(a):
                return a[:,[0,2]].astype(float).round(4).tolist()
            row=dict(world=name,layout=int(r["j"][i]),plan=int(r["k"][i]),tick=int(r["tick"][i]),
                     boundary=int(j),truth=path(truth),control=path(control),models=[])
            for p in models:
                base=p["base"][i,:,1]
                guess=base[j,3:6]-control[j,3:6]
                dot=float(np.dot(guess,dv)/(norm(guess)*norm(dv)))
                scores=[norm(x-truth[-1,:3]) for x in [base[-1,:3]]+
                        [p[key][i] for key in ("natural_direction","natural_magnitude","natural_vector","post_end")]]
                row["models"].append(dict(points=path(base),angle=round(float(np.degrees(np.arccos(np.clip(dot,-1,1)))),1),
                    ratio=round(float(norm(guess)/norm(dv))*100,1),cm=[round(float(x)*100,1) for x in scores]))
            rows.append(row)
    assert len(rows)==832
    rows.sort(key=lambda r:r["models"][2]["cm"][0])
    doc=PAGE.replace("/*DATA*/",json.dumps(rows,separators=(",",":"),allow_nan=False))
    (DEST/"viewer.html").write_text(doc,encoding="utf-8")


PAGE="""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Afterimage · Collision diagnostics</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#eef3fa;background:#101820;font:16px/1.5 system-ui}
main{max-width:1120px;padding:4vmin;margin:auto}h1{font-size:clamp(26px,4vw,42px);letter-spacing:-.04em;margin:0}
h2{font-size:19px;margin:4px 0 14px}p,small{color:#b1c1d3}p{margin:7px 0 20px}.tag{color:#6cdebf;letter-spacing:.12em;font-size:12px}
nav,.split,.legend{display:flex;align-items:center;gap:10px;flex-wrap:wrap}button,select{border:1px solid #456;
background:#213541;color:white;font:inherit;padding:8px 12px;border-radius:7px;cursor:pointer}
.split{align-items:stretch;margin:20px 0;gap:20px}section{background:#192731;border:1px solid #2a414e;
padding:20px;flex:1 1 325px;min-width:0;border-radius:12px}.legend{font-size:13px;justify-content:space-between}
svg{width:100%;display:block;margin:12px auto;background:#12202a;border-radius:6px}
.row{display:flex;justify-content:space-between;padding:9px 0 5px;font-variant-numeric:tabular-nums}
.track{background:#304652;height:7px;margin-bottom:4px}.track b{height:100%;display:block}
#response{font-size:18px;color:#fdb178;margin:12px 0 6px}#which{font-size:14px}
select{max-width:100%}a{color:#6cdebf}#case{flex:1 1 210px}
</style></head><body><main><div class="tag">AFTERIMAGE / FROZEN CHECKPOINTS</div>
<h1>Where the target goes after impact</h1>
<p>832 held-out impacts, sorted by the 5M model’s endpoint error. The initial example is near the median.</p>
<nav><select aria-label="Model" id="model"><option>301K</option><option>1.12M</option><option selected>5.03M</option><option>19.75M</option></select>
<button id="prev" aria-label="Previous case">←</button><select id="case" aria-label="Test case"></select>
<button id="next" aria-label="Next case">→</button></nav>
<div class="split"><section><h2>Target trajectory · top view</h2>
<div class="legend"><span style="color:#6cdebf">● Simulator</span><span style="color:#fdb178">● Model</span><span style="color:#b1c1d3">┄ No ball contact</span></div>
<svg viewBox="0 0 420 320" role="img" aria-label="Ground plane paths sampled every 150 milliseconds" id="plot"></svg>
<small id="which"></small></section>
<section><h2>Final 3D error after each correction</h2><div id="bars"></div>
<div id="response"></div><small>Transfer compares the model’s target velocity with the simulator’s no-contact reference. Direction and magnitude are measured in 3D.</small>
</section></div>
<p>Each correction uses simulator information once, then lets the frozen model finish the same action sequence. Only the last row replaces both complete body states. These are diagnostic interventions. The uncorrected prediction is the only deployable result shown.</p>
<a href="README.md">Method and aggregate results</a></main><script>
const rows=/*DATA*/, $=id=>document.getElementById(id), box=$('case');
rows.forEach((r,i)=>box.add(new Option((i+1)+' / '+rows.length+' · '+r.world+' · start '+r.layout+' · plan '+r.plan)));
box.selectedIndex=Math.floor(rows.length/2);
function draw(){
 const r=rows[box.selectedIndex],m=r.models[$('model').selectedIndex], paths=[r.control,r.truth,m.points];
 const all=paths.flat(), xs=all.map(p=>p[0]),zs=all.map(p=>p[1]);
 const mid=a=>(Math.max(...a)+Math.min(...a))/2,span=a=>Math.max(...a)-Math.min(...a);
 const scale=Math.min(376/Math.max(.1,span(xs)),276/Math.max(.1,span(zs)));
 const X=p=>210+scale*(p[0]-mid(xs)),Z=p=>160+scale*(p[1]-mid(zs));
 let svg='';
 paths.forEach((path,i)=>{
  const color=['#b1c1d3','#6cdebf','#fdb178'][i];
  svg+='<polyline points="'+path.map(p=>X(p)+','+Z(p)).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="2.5" stroke-dasharray="'+(i?'none':'5 4')+'"/>';
  if(i)path.forEach((p,j)=>svg+='<circle cx="'+X(p)+'" cy="'+Z(p)+'" r="'+(j===r.boundary?7:3)+'" fill="'+(j===r.boundary?'#12202a':color)+'" stroke="'+color+'" stroke-width="2"/>');
 });
 $('plot').innerHTML=svg;
 $('which').textContent='Dots every 150 ms. Contact at '+Math.round(r.tick*1000/120)+' ms. Rings mark the '+(150*r.boundary)+' ms correction boundary. View width '+(420/scale).toFixed(2)+' m.';
 const labels=['Uncorrected','Direction only','Magnitude only','Target velocity','Both complete states'];
 $('bars').innerHTML=m.cm.map((v,i)=>'<div class="row"><span>'+labels[i]+'</span><b>'+v.toFixed(1)+' cm</b></div><div class="track"><b style="width:'+100*v/Math.max(...m.cm,1)+'%;background:'+(i?'#6cdebf':'#fdb178')+'"></b></div>').join('');
 $('response').textContent=m.angle+'° off · '+m.ratio+'% of true transfer';
}
$('prev').onclick=()=>{box.selectedIndex=(box.selectedIndex+rows.length-1)%rows.length;draw()};
$('next').onclick=()=>{box.selectedIndex=(box.selectedIndex+1)%rows.length;draw()};
box.onchange=$('model').onchange=draw;draw();
</script></body></html>"""


if __name__=="__main__":
    main()

