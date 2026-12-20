// Standalone offline viewer. No new simulation or server required.
import {writeFileSync} from 'node:fs'
import {doc,read} from './fresh-data.mjs'
const summary=read('summary.json')
const labels={response:'Afterimage',analytic:'Analytic motion',physics:'Random shooting'}
const results=read('results.json')
const ms=summary.by_goal.map((_,idx)=>Object.fromEntries(Object.keys(labels).map(m=>{
  const rows=results.rows.filter(r=>r.idx===idx&&r.method===m)
  return [m,Object.fromEntries(['16','64','Full'].map(k=>{
    const sample=rows.filter(row=>'ms'+k in row)
    return [k,sample.reduce((sum,row)=>sum+row['ms'+k],0)/sample.length]
  }))]
})))
const data=JSON.stringify({summary,labels,ms}).replaceAll('<','\\u003c')
const html=`<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Afterimage · Fresh worlds</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#11171d;color:#f4efe3;font:16px system-ui;font-variant-numeric:tabular-nums}
main{max-width:1050px;margin:auto;padding:42px 5vw}small,label{color:#b2c0cb;letter-spacing:.08em;font-size:.78rem;text-transform:uppercase}
h1{font-size:clamp(28px,5vw,48px);margin:10px 0;letter-spacing:-.04em}h2{font-size:21px;margin:35px 0 10px}
p{line-height:1.55;color:#c1cbd4;max-width:75ch}button{font:inherit;border:1px solid #4f616e;color:#d6e2ea;background:transparent;border-radius:6px;padding:.45em .85em;margin:4px;cursor:pointer}
button[aria-pressed=true]{background:#f4efe3;color:#11171d}section{padding:20px 0;border-bottom:1px solid #3d4953}
.row{display:grid;grid-template-columns:10em 1fr 4em 5em;gap:.8em;align-items:center;padding:10px 0;text-align:right}
.row span:first-child,th:first-child,td:first-child{text-align:left}.track{background:#263039;height:13px}.bar{height:100%;background:var(--color)}
.response{--color:#65e4c2}.analytic{--color:#ffb769}.physics{--color:#afacff}strong{color:var(--color)}
table{border-collapse:collapse;width:100%;font-size:14px;text-align:right}td,th{padding:10px 8px;border-bottom:1px solid #2a343d;white-space:nowrap}
th{background:#18222a;position:sticky;top:0}td span{color:#a9b4bd;display:inline-block;min-width:6em}tr:hover{background:#202c35}
.scroll{max-height:65vh;overflow:auto}.fail{color:#9aa5b0}a{color:#65e4c2}
@media(max-width:600px){.row{grid-template-columns:8em 1fr 3em 4em;font-size:13px;gap:.5em}main{padding:24px 4vw}}
</style><main><small>Afterimage &nbsp; / &nbsp; Frozen evaluation &nbsp; / &nbsp; RTX 3050 Laptop</small>
<h1>Verified solves per second</h1>
<p>29 two-push goals across eight new imported worlds. Every solution must land within 14 cm at 120, 240 and 480 Hz. Elapsed time includes ranking, simulation and failed searches.</p>
<section><label>Plan limit &nbsp;</label><button data-k="16">16</button><button data-k="64">64</button><button data-k="Full">3,553</button>
<div id="bars" aria-live="polite"></div><p id="note"></p></section>
<h2>Which goals took longer?</h2>
<p>Each cell shows the rank of the first verified plan and the time spent on that goal. A dash marks a failure within the selected limit. The start number identifies the shared initial state in each world.</p>
<div class="scroll"><table><thead><tr><th>World · start / goal</th><th>Afterimage</th><th>Analytic motion</th><th>Random shooting</th></tr></thead><tbody></tbody></table></div>
<p>All methods stop at the first verified plan. Random shooting uses one fixed permutation per goal. Scene setup is excluded. See the <a href="README.md">report</a> and <a href="results.json">timing log</a>.</p>
</main><script>
const {summary,labels,ms}=${data}
const names=Object.keys(labels)
function draw(k){
  for(const b of document.querySelectorAll('button'))b.setAttribute('aria-pressed',b.dataset.k===k)
  const limit=k==='Full'?3553:Number(k)
  const max=Math.max(...names.map(m=>summary.methods[m][k].verified_per_second))
  const bars=names.map(m=>{
    const r=summary.methods[m][k],rate=r.verified_per_second
    return '<div class="row '+m+'"><span>'+labels[m]+'</span><div class="track"><div class="bar" style="width:'+100*rate/max+'%"></div></div><strong>'+rate.toFixed(2)+'</strong><span>'+r.solved_per_pass+'/29</span></div>'
  })
  document.querySelector('#bars').innerHTML='<div class="row"><span></span><small></small><small>Per s</small><small>Solved</small></div>'+bars.join('')
  document.querySelector('#note').textContent=k==='Full'?'One pass through the panel. Every search can continue beyond 64 attempts until it succeeds or exhausts the menu.':k==='64'?'Primary comparison. Three passes with rotating planner order.':'Three passes. The estimate removes verifier time spent beyond attempt 16.'
  document.querySelector('tbody').innerHTML=summary.by_goal.map((g,i)=>{
    const prev=summary.by_goal[i-1]
    const id=prev&&prev.scene===g.scene&&prev.start===g.start?'B':'A'
    const cells=names.map(m=>{
      const r=g.ranks[m],time=ms[i][m][k]
      return '<td class="'+m+'">'+(r>limit?'<b class="fail">—</b>':'<strong>#'+r+'</strong>')+' <span>'+Math.round(time).toLocaleString()+' ms</span></td>'
    })
    return '<tr><td>'+g.scene+' · '+g.start+' / '+id+'</td>'+cells.join('')+'</tr>'
  }).join('')
}
for(const b of document.querySelectorAll('button'))b.onclick=()=>draw(b.dataset.k)
draw('64')
</script></html>`
writeFileSync(new URL('compare.html',doc),html)

