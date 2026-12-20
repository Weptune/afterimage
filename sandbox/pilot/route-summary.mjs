import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {compare,avg,rnd,percentile,sorted} from './paired.mjs'
import {families} from './routes.mjs'
const load=name=>JSON.parse(readFileSync('test-output/'+name+'.json'))
const engine=load('routes-engine-heldout'),checks=load('route-witnesses')
const hash=createHash('sha256').update(readFileSync('src/shot-model.json')).digest('hex')
assert.equal(engine.model,hash)
assert.equal(checks.length,384)
assert.equal(new Set(checks.map(r=>r.seed)).size,384)
const report={hash,browser:engine.browser}
const methods=['geometry','hybrid']
const sig=new Map()
function summary(records,count,repeats){
  assert.equal(records.length,count*3*2*repeats)
  const rows=[]
  for(const d of checks.filter(d=>d.seed%1000-200<count)){
    const row={family:d.family,seed:d.seed}
    rows.push(row)
    for(const method of methods){
      const rr=records.filter(r=>r.method===method&&r.seed===d.seed)
      assert.equal(rr.length,repeats)
      const r=rr[0]
      for(const t of rr){
        assert.equal(t.family,d.family)
        assert.equal(t.checksum,r.checksum)
        assert.deepEqual(t.vel,r.vel)
        assert.deepEqual(t.ticks,r.ticks)
        if(t.ticks)assert.equal(t.solved,t.ticks.length===2)
        assert(t.ms>0&&t.calls<=16&&t.calls>=2&&(t.solved||t.calls===16))
        const key=method+d.seed,mark=[t.solved,t.calls]
        if(sig.has(key))assert.deepEqual(mark,sig.get(key),key)
        sig.set(key,mark)
      }
      row[method]={...r,ms:avg(rr.map(t=>t.ms))}
    }
  }
  const out={}
  for(const family of [...families,'all']){
    const data=rows.filter(r=>family==='all'||r.family===family)
    const group=out[family]={n:data.length}
    assert.equal(data.length,count*(family==='all'?3:1))
    for(const method of methods){
      const m=data.map(r=>r[method]),times=sorted(m.map(r=>r.ms))
      group[method]={solved:m.filter(r=>r.solved).length,first:m.filter(r=>r.calls===2).length,
        initialRound:m.filter(r=>r.calls<=8).length,calls:rnd(avg(m.map(r=>r.calls))),
        meanMs:rnd(avg(times)),medianMs:rnd(avg([times[times.length/2-1],times[times.length/2]])),
        p90Ms:rnd(percentile(times,.9))}
    }
    group.diff=compare(data,'hybrid','geometry')
  }
  return out
}
report.engine=summary(engine.records,128,2)
if(!process.argv.includes('--engine-only')){
  const ui=load('routes-ui-heldout')
  assert.equal(ui.browser,engine.browser)
  assert.equal(ui.model,hash)
  report.freshEditor=summary(ui.records.filter(r=>r.cold),32,1)
  report.warmEditor=summary(ui.records.filter(r=>!r.cold),32,1)
  const coverage=load('route-coverage')
  const details=['family,seed,witnessX,witnessY,witnessZ,witnessTick1,witnessTick2,firstValidGeometryRank,geometryAttempt,hybridAttempt']
  for(const r of checks){
    const v=coverage.find(t=>t.seed===r.seed)
    details.push([r.family,r.seed,...r.witness,...r.ticks,v.firstRank,v.firstGeometry,v.firstHybrid].join(','))
  }
  report.coverage={}
  for(const family of [...families,'all']){
    const data=coverage.filter(r=>family==='all'||r.family===family)
    report.coverage[family]={available:data.filter(r=>r.firstRank).length,
      top16:data.filter(r=>r.firstRank&&r.firstRank<=16).length}
  }
  const csv=['scope,family,seed,method,pass,solved,calls,ms,rankingMs,checksum,vx,vy,vz,tick1,tick2']
  for(const r of [...engine.records,...ui.records]){
    const scope=r.cold==null?'engine':r.cold?'freshEditor':'warmEditor'
    csv.push([scope,r.family,r.seed,r.method,r.pass,r.solved,r.calls,r.ms,r.ranking,r.checksum,
      ...r.vel||[null,null,null],r.ticks?.[0],r.ticks?.[1]].join(','))
  }
  writeFileSync('test-output/route-layouts.csv',details.join('\n')+'\n')
  writeFileSync('test-output/route-records.csv',csv.join('\n')+'\n')
  writeFileSync('test-output/route-summary.json',JSON.stringify(report,null,2)+'\n')
}
console.log(JSON.stringify(report))
