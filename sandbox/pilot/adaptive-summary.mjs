// Aggregate paired differences by layout. Repeated timings of the same scene
// are averaged before resampling. Failed searches stay in the latency sample.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const digest=createHash('sha256').update(readFileSync('src/shot-model.json')).digest('hex')
const load=key=>{
  const data=JSON.parse(readFileSync('test-output/adaptive-'+key+'.json'))
  assert.equal(data.model,digest)
  return data
}
const engine=load('engine-heldout')
const ui=process.argv.includes('--engine-only')?null:load('ui-heldout')
const families=['standard','hard','clutter','slide']
import {compare,avg,rnd,percentile,sorted,median} from './paired.mjs'
const checks=new Map()
function aggregate(rows,n,repeats,methods){
  const map=new Map()
  for(const r of rows){
    if(!map.has(r.seed))map.set(r.seed,{family:r.family,seed:r.seed})
    const row=map.get(r.seed)
    const key=r.seed+'-'+r.method
    const signature=JSON.stringify([r.calls,r.solved])
    if(checks.has(key))assert.equal(signature,checks.get(key),'Solve or budget mismatch on '+key)
    checks.set(key,signature)
    if(r.method!=='full')assert(r.solved?r.calls>=2&&r.calls<=16:r.calls===16)
    if(!row[r.method])row[r.method]={...r,times:[],ranks:[]}
    const m=row[r.method]
    assert.equal(m.checksum,r.checksum)
    m.times.push(r.ms)
    m.ranks.push(r.ranking)
    m.ms=avg(m.times)
    m.rank=avg(m.ranks)
  }
  assert.equal(map.size,n)
  const summary={}
  for(const family of [...families,'all']){
    const data=[...map.values()].filter(r=>family==='all'||r.family===family)
    assert.equal(data.length,family==='all'?n:n/4)
    const result={}
    for(const name of methods){
      const a=data.map(r=>r[name])
      assert(a.every(r=>r.times.length===repeats))
      const elapsed=sorted(a.map(r=>r.ms))
      result[name]={solved:a.filter(r=>r.solved).length,first:name==='full'?null:a.filter(r=>r.solved&&r.calls===2).length,
        meanCalls:rnd(avg(a.map(r=>r.calls))),meanMs:rnd(avg(elapsed)),medianMs:rnd(median(elapsed)),
        p90Ms:rnd(percentile(elapsed,.90)),meanRankMs:a[0].ranking===undefined?null:rnd(avg(a.map(r=>r.rank)))}
    }
    const contrasts=methods.slice(1).map(m=>compare(data,m,'geometry'))
    if(methods.includes('full'))contrasts.push(compare(data,'learned','full'),compare(data,'hybrid','full'))
    summary[family]={n:data.length,result,contrasts}
  }
  return summary
}
const methods=['geometry','learned','hybrid']
const report={digest,browser:engine.browser,
  warm:aggregate(engine.records.filter(r=>!r.cold),512,2,methods),
  startup:aggregate(engine.records.filter(r=>r.cold),48,1,methods)}
if(ui){
  const full=load('full-heldout')
  assert.equal(full.browser,engine.browser)
  assert.equal(ui.browser,engine.browser)
  const baseline=new Map(full.records.map(r=>[r.seed,r]))
  assert.equal(full.records.length,512)
  assert.equal(baseline.size,512)
  const warm=engine.records.filter(r=>!r.cold&&r.repeat===0)
  report.fullGeometry={}
  for(const f of [...families,'all']){
    const rows=warm.filter(r=>f==='all'||r.family===f)
    const original=Array.from(new Set(rows.map(r=>baseline.get(r.seed))))
    assert.equal(original.length,report.warm[f].n)
    assert(original.every(r=>r.calls===16&&r.method==='full'))
    const contrasts=methods.map(method=>{
      const paired=rows.filter(r=>r.method===method).map(r=>({[method]:r,full:baseline.get(r.seed)}))
      // Full-search timings were recorded separately. Only compare solved flags here.
      const {a,b,aOnly,bOnly,both,pSign}=compare(paired,method,'full')
      return {a,b,aOnly,bOnly,both,pSign}
    })
    report.fullGeometry[f]={solved:original.filter(r=>r.solved).length,contrasts}
  }
  for(const r of ui.records.filter(r=>r.method==='full'))assert.equal(r.solved,baseline.get(r.seed).solved)
  report.uiStartup=aggregate(ui.records.filter(r=>r.cold),48,1,[...methods,'full'])
  report.uiWarm=aggregate(ui.records.filter(r=>!r.cold),48,1,methods)
  writeFileSync('test-output/adaptive-summary.json',JSON.stringify(report,null,2)+'\n')
  const keys=['family','seed','method','cold','repeat','solved','calls','ms','ranking','checksum']
  const csv=['scope,'+keys.join(',')]
  for(const [scope,source] of Object.entries({engine,full,ui})){
    for(const row of source.records)csv.push([scope,...keys.map(k=>row[k])].join(','))
  }
  writeFileSync('test-output/adaptive-records.csv',csv.join('\n')+'\n')
}
for(const [k,s] of Object.entries(report)){
  if(!s.all)continue
  console.log(k)
  console.table(s.all.result)
  console.log(s.all.contrasts)
}
for(const f of families){console.log(f);console.table(report.warm[f].result)}

