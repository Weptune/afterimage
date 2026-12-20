import {writeFileSync,readFileSync} from 'node:fs'
import {join} from 'node:path'
import assert from 'node:assert/strict'
import {score,mean,baseline} from './metrics.mjs'
import {out,dataset,predictions} from './load.mjs'
import {digest} from './protocol.mjs'

const [split='dev',...args]=process.argv.slice(2)
const files=args.filter(a=>!a.startsWith('--report='))
const output=args.find(a=>a.startsWith('--report='))?.slice(9)??join(out,split,'report.json')
const {rows,inputs,manifest}=dataset(split)
const supplied=files.map(file=>{
  const text=readFileSync(file,'utf8')
  return {name:file.split(/[\\/]/).pop().replace(/\.jsonl$/,''),hash:digest(text),map:predictions(text,inputs)}
})
const names=['kinematic','copy','adjust',...supplied.map(m=>m.name)]
assert.equal(new Set(names).size,names.length)
const pairs=rows.map(({ids,spec,checks,truth})=>{
  const twins=truth.map((paths,i)=>({paths:[paths],trajectory:inputs.get(ids[i]).calibration.trajectory}))
  const scores=Object.fromEntries(names.map((name,i)=>{
    const pred=ids.map(id=>i<3?baseline(inputs.get(id),name):supplied[i-3].map.get(id))
    return [name,score(twins,checks,pred)]
  }))
  return {spec,checks,scores}
})
const round=v=>v==null?null:Math.round(v*10000)/10000
function summarize(rows){
  const queries=rows.flatMap(p=>p.checks.query)
  const scores={}
  for(const name of names){
    const records=rows.map(p=>p.scores[name])
    scores[name]=Object.fromEntries(Object.keys(records[0]).map(k=>[k,round(mean(records.map(r=>r[k]).filter(x=>x!==null)))]))
  }
  return {pairs:rows.length,worlds:new Set(rows.map(p=>p.spec.source)).size,queries:queries.length,
    visible:rows.filter(r=>r.checks.demoGap>=.05).length,
    stable:queries.filter(q=>q.robust).length,informative:queries.filter(q=>q.informative).length,
    informativePairs:rows.filter(r=>r.checks.query.some(q=>q.informative)).length,
    ablation:queries.filter(q=>q.floorGap>=.1).length,
    informativeAndGeometry:queries.filter(q=>q.floorGap>=.1&&q.informative).length,
    planning:rows.filter(r=>r.checks.goal).length,scores}
}
const by=key=>Object.fromEntries(Object.entries(Object.groupBy(pairs,r=>r.spec[key])).map(([k,r])=>[k,summarize(r)]))
const result={manifest:digest(manifest),predictions:supplied.map(({hash,name})=>({name,hash})),split,
  all:summarize(pairs),cells:by('cell'),families:by('family'),laws:by('law'),sources:by('source')}
console.log(split,JSON.stringify(result.all))
console.table(Object.entries(result.cells).flatMap(([cell,v])=>names.map(method=>({cell,method,...v.scores[method]}))))
writeFileSync(output,JSON.stringify(result,null,2)+'\n')
