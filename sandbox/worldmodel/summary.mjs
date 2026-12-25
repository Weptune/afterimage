// Tables from evaluate.mjs rows. node summary.mjs rows.jsonl [rows2.jsonl ...]
import {readFileSync,writeFileSync} from 'node:fs'
const files=process.argv.slice(2).filter(f=>!f.startsWith('--')),out=process.argv.find(f=>f.startsWith('--out='))?.slice(6)
const merged=new Map()
for(const f of files)for(const l of readFileSync(f,'utf8').trim().split('\n')){
  const r=JSON.parse(l),o=merged.get(r.key)
  if(o)Object.assign(o.methods,r.methods);else merged.set(r.key,r)
}
// Every pair needs every method. A missing one is an error, not a row to leave out.
const rows=[...merged.values()],all=[...new Set(rows.flatMap(r=>Object.keys(r.methods)))]
const marks=new Set(rows.map(r=>r.mark))
if(marks.size!==1||!rows[0].mark)throw Error('Rows come from different code or weights')
for(const r of rows)for(const k of all)if(!r.methods[k])throw Error(r.key+' has no result for '+k)
if(process.argv.includes('--final')){
  const per={};for(const r of rows)per[r.world]=(per[r.world]??0)+1
  if(rows.length<150||Math.max(...Object.values(per))>2)throw Error('The plan asks for at least 150 pairs and at most two per world')
}
const budgets=[8,16,32,64,128],clock=[250,500,1000,2000,4000]
const names=Object.keys(rows[0].methods).filter(k=>k!=='planned')
const by=(k,b)=>rows.map(r=>r.methods[k].runs!=null&&r.methods[k].runs<=b?1:0)
const solved=Object.fromEntries(names.map(k=>[k,budgets.map(b=>by(k,b))]))
// The planner gets the better of its two settings at each budget.
if(rows[0].methods.planned)solved.planner=budgets.map((b,j)=>{
  const alt=rows.map(r=>r.methods.planned[b].runs!=null?1:0),sum=v=>v.reduce((x,y)=>x+y,0)
  return sum(alt)>sum(solved.planner[j])?alt:solved.planner[j]
})
const time=Object.fromEntries(names.map(k=>[k,clock.map(t=>rows.map(r=>{
  const m=r.methods[k]
  return m.runs!=null&&m.model+m.physics<=t?1:0
}))]))
// The planner also gets the better of its settings at each time limit.
if(rows[0].methods.planned)time.planner=clock.map((t,j)=>[time.planner[j],...budgets.map(b=>rows.map(r=>{
  const m=r.methods.planned[b]
  return m.runs!=null&&m.model+m.physics<=t?1:0
}))].reduce((x,y)=>y.reduce((a,b)=>a+b,0)>x.reduce((a,b)=>a+b,0)?y:x))
const ids=[...new Set(rows.map(r=>r.world))],member=ids.map(id=>rows.flatMap((r,i)=>r.world===id?[i]:[]))
let s=12345
const rand=()=>{s=s*1664525+1013904223>>>0;return s/4294967296}
const draws=Array.from({length:10000},()=>Array.from(ids,()=>Math.floor(rand()*ids.length)))
const mean=v=>v.reduce((a,b)=>a+b,0)/v.length
function interval(d){
  const w=member.map(m=>[m.reduce((a,i)=>a+d[i],0),m.length])
  const b=draws.map(x=>{let a=0,n=0;for(const i of x){a+=w[i][0];n+=w[i][1]}return a/n}).sort((x,y)=>x-y)
  return [mean(d),b[250],b[9749]].map(x=>Number((100*x).toFixed(1)))
}
const average=t=>rows.map((_,i)=>mean(t.map(v=>v[i])))
const total=v=>v.reduce((a,b)=>a+b,0)
const result={pairs:rows.length,worlds:ids.length,notCovered:rows.filter(r=>r.reason).length,simulationMs:mean(rows.map(r=>r.ms)),
  solved:Object.fromEntries(names.map(k=>[k,solved[k].map(total)])),
  inTime:Object.fromEntries(names.map(k=>[k,time[k].map(total)])),differences:{},families:{}}
const pairs=[['learned','planner'],['learned','written'],['written','planner'],['trusted','planner'],['trusted','written'],['learned','trusted'],['learned','ballistic'],['learned','random'],['learned+trust','written'],['learned+trust','planner']].filter(p=>p.every(k=>names.includes(k)))
for(const [a,b] of pairs){
  const x=average(solved[a]),y=average(solved[b]),u=average(time[a].slice(1,4)),v=average(time[b].slice(1,4))
  result.differences[a+' - '+b]={runs:interval(x.map((q,i)=>q-y[i])),time:interval(u.map((q,i)=>q-v[i]))}
}
for(const f of new Set(rows.map(r=>r.family)))result.families[f]=Object.fromEntries([['pairs',rows.filter(r=>r.family===f).length],
  ...names.map(k=>[k,[8,32,128].map(b=>rows.filter((r,i)=>r.family===f&&solved[k][budgets.indexOf(b)][i]).length)])])
const covered=rows.map(r=>!r.reason)
result.covered={pairs:covered.filter(Boolean).length,solved:Object.fromEntries(names.map(k=>[k,solved[k].map(v=>v.filter((x,i)=>x&&covered[i]).length)]))}
console.log('pairs',rows.length,'worlds',ids.length,'not covered',result.notCovered,'ms per real run',result.simulationMs.toFixed(1))
console.log('solved within runs',budgets.join(' '))
for(const k of names)console.log(' ',k.padEnd(10),result.solved[k].map(x=>String(x).padStart(4)).join(''),' | in',clock.join('/'),'ms',result.inTime[k].map(x=>String(x).padStart(4)).join(''))
for(const [k,v] of Object.entries(result.differences))console.log(' ',k.padEnd(20),'runs',v.runs.join(' '),'| time',v.time.join(' '))
if(process.argv.includes('--families'))console.log(JSON.stringify(result.families,null,0))
if(out)writeFileSync(out,JSON.stringify(result,null,1)+'\n')
