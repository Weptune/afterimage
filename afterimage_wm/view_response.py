"""Generate a standalone, paired planning comparison from frozen ranks."""
import json
from pathlib import Path

DEST=Path(__file__).resolve().parents[1]/"docs/evidence/afterimage-mesh-response"


def main():
    ranks=json.loads((DEST/"ranks.json").read_text())
    scores=json.loads((DEST/"results.json").read_text())
    view={}
    for split in ("dev","test"):
        rows=ranks[split]["first_robust_rank"]
        for arm,data in scores["models"].items():
            for budget in (1,7,16,64):
                assert sum(r[arm]<=budget for r in rows)==data[split]["planning"][str(budget)]["robust"]
        view[split]=dict(rows=rows,control={k:scores["analytic_motion"][split][str(k)]["robust"]
                                           for k in (1,7,16,64)})
    (DEST/"compare.html").write_text(PAGE.replace("/*RANKS*/",json.dumps(view)),encoding="utf-8")


PAGE="""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Afterimage · Collision response and planning</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0e1821;color:#eef4f7;font:16px/1.5 system-ui}
main{max-width:990px;margin:auto;padding:4vmin}h1{font-size:clamp(26px,4vw,40px);line-height:1.15;letter-spacing:-.03em;margin:10px 0}
p,footer{color:#aec1ce}p{margin:9px 0 18px}.tag{font-weight:600;color:#67dbc1;letter-spacing:.1em;font-size:12px}
header{display:flex;align-items:center;flex-wrap:wrap;gap:12px;margin:20px 0}select{padding:9px;background:#1c303e;color:white;border:1px solid #496374;border-radius:7px;font:inherit}
label{font-size:14px;color:#bbd0df}label select{margin-left:6px}
#cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
article{background:#192c38;padding:18px;border-radius:10px}
article strong{display:block;font-size:32px;font-weight:550;font-variant-numeric:tabular-nums}
.bar{height:7px;background:#36505d}i{display:block;height:100%;background:#67dbc1}
#delta{font-size:15px;margin-top:18px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
td,th{text-align:right;padding:8px 14px;border:2px solid #0e1821}
th{color:#a9bfce;background:#14232d}td{background:#182935;color:#a9bfce}
td:first-child,th:first-child{text-align:left;color:white}.ok{color:#91f4de;background:#15453f;font-weight:650}
small{font-size:13px;color:#aec1ce}footer{margin:20px 0;font-size:14px}a{color:#67dbc1}
@media(max-width:580px){article{padding:10px;font-size:12px}article strong{font-size:24px}
#cards{gap:4px}td,th{padding:7px 4px;font-size:12px}header{gap:7px}main{padding:18px 10px}}
</style></head><body><main>
<div class="tag">AFTERIMAGE / 5.03M PARAMETERS</div>
<h1>Which model finds a working plan first?</h1>
<p>Each model orders the same 3,553 action sequences. A plan must reach the destination at all three simulation rates. Change the budget to compare shortlists.</p>
<header><label>Worlds<select id="split"><option value="test">Held out</option><option value="dev">Development</option></select></label>
<label>Attempts<select id="budget"><option>1</option><option>7</option><option>16</option><option selected>64</option></select></label></header>
<div id="cards" aria-live="polite"></div><p id="delta"></p>
<small>Rank of first verified solution. Green marks a solve within budget. Letters distinguish goals from the same start.</small>
<table><thead><tr><th>World / start</th><th>Baseline</th><th>Momentum</th><th>Explicit</th></tr></thead><tbody id="rows"></tbody></table>
<footer>Momentum adds a loss on the target’s change in velocity relative to passive motion. Explicit uses the same loss and applies an internal pair impulse during the rollout. One seed, with the same training order and evaluation protocol throughout. <a href="README.md">Read the experiment report</a></footer>
</main>
<script>
const data=/*RANKS*/, $=id=>document.getElementById(id);
const arms=['baseline','momentum','response'],names=['Baseline','Momentum','Explicit'];
function draw(){
 const {rows,control}=data[$('split').value],k=Number($('budget').value);
 $('cards').innerHTML=arms.map((a,i)=>{
 const n=rows.filter(r=>r[a]<=k).length;
 return '<article>'+names[i]+'<strong>'+n+' / '+rows.length+'</strong><div class="bar"><i style="width:'+100*n/rows.length+'%"></i></div></article>'
 }).join('');
 const gained=rows.filter(r=>r.baseline>k&&r.response<=k).length;
 const lost=rows.filter(r=>r.baseline<=k&&r.response>k).length;
 $('delta').textContent='The analytic planner solves '+control[k]+' of '+rows.length+'. Compared with the baseline, explicit response gains '+gained+' and loses '+lost+'.';
 const counts={};
 $('rows').innerHTML=rows.map(r=>{
 const id=r.world+' / '+r.start;counts[id]=(counts[id]||0)+1;
 return '<tr><td>'+id+String.fromCharCode(64+counts[id])+'</td>'+arms.map(a=>'<td class="'+(r[a]<=k?'ok':'')+'">'+r[a]+'</td>').join('')+'</tr>'
 }).join('');
}
$('budget').onchange=$('split').onchange=draw;draw()
</script></body></html>"""


if __name__=="__main__":
    main()

