import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {families,indices,methods,motion,problem} from './stages.mjs'
import {compare,avg,rnd} from './paired.mjs'
import {planner} from '../src/planner.js'
import {shortlist} from '../src/learned.js'
import {shotFrame} from '../src/shot-features.js'
const load=s=>JSON.parse(readFileSync('test-output/stage-'+s+'.json'))
const {browser,digest,records}=load('records')
assert.equal(digest,createHash('sha256').update(readFileSync('src/shot-model.json')).digest('hex'))
const certificates=load('certificates')
assert.equal(records.length,indices.length*families.length*methods.length*2)
const summary={browser,digest},rows=[]
const csv=['family,seed,pass,method,editorGoalSupported,strict,ms,calls,firstGoal,firstRoute,firstStageContact,firstTransfer,firstSceneProposals,firstCalls,firstChecksum,vx,vy,vz,secondGoal,secondCalls,secondChecksum,vx2,vy2,vz2,freshFirst,staleFirst,unassisted']
function sign(r){
  const {ranking,ms,...rest}=r
  return rest
}
function count(rows,f){return rows.filter(f).length}
for(const family of families){
  const cases=[]
  for(const index of indices){
    const d=problem(family,index),seed=d.seed
    assert.equal(certificates.filter(c=>c.seed===seed).length,1)
    const row={family,seed}
    for(const method of methods){
      const rr=records.filter(r=>r.seed===seed&&r.method===method)
      assert.deepEqual(rr.map(r=>r.pass),[0,1])
      const [one,two]=rr
      for(const t of rr){
        const {first:a,second:b}=t
        assert.equal(t.supported,d.supported)
        assert.equal(a.reference,false)
        for(const step of [a,b].filter(Boolean)){
          assert(step.ms>0&&step.calls>=2&&step.calls<=16&&(step.solved||step.calls===16))
        }
        assert.equal(t.strict,!!(a.evidence.pass&&(!d.second||b?.evidence.pass&&!b.reference)))
        csv.push([family,seed,t.pass,method,d.supported,t.strict,t.ms,t.calls,a.solved,a.evidence.pass,
          a.evidence.start,a.evidence.transfer,a.special,a.calls,a.checksum,...a.vel,
          b?.solved,b?.calls,b?.checksum,...b?.vel||[null,null,null],t.fresh,t.stale,b?.reference].join(','))
      }
      assert.deepEqual(sign(one.first),sign(two.first))
      if(one.second)assert.deepEqual(sign(one.second),sign(two.second))
      assert.deepEqual([one.strict,one.stale,one.fresh],[two.strict,two.stale,two.fresh])
      const direct=shortlist(d.scene,d.goal,d.p,method,true)
      const proposed=planner(d.scene,d.goal,d.p,direct)(0,[]).slice(1).map(a=>a.vel)
      // Allow for last-bit differences between V8's implementations of sin/cos.
      assert(proposed[0].every((v,j)=>Math.abs(v-one.first.first[j])<1e-6))
      row[method]={...one,ms:avg(rr.map(r=>r.ms)),solved:one.strict,proposed}
    }
    rows.push(row)
    cases.push(row)
  }
  const group=summary[family]={n:cases.length}
  for(const method of methods){
    const m=cases.map(r=>r[method])
    const result=group[method]={strict:count(m,r=>r.strict),firstGoal:count(m,r=>r.first.solved),
      firstRoute:count(m,r=>r.first.evidence.pass),firstMechanism:count(m,r=>r.first.evidence.start),
      everHitRelay:count(m,r=>r.first.hit),specials:count(m,r=>r.first.special>0),
      firstTry:count(m,r=>r.strict&&r.first.calls===2&&(!r.second||r.second.calls===2)),
      meanCalls:rnd(avg(m.map(r=>r.calls))),meanMs:rnd(avg(m.map(r=>r.ms)))}
    if(family==='replan')Object.assign(result,{secondAttempts:count(m,r=>r.second),fresh:count(m,r=>r.fresh),
      stale:count(m,r=>r.stale),unassisted:count(m,r=>r.second?.reference)})
    if(motion.includes(family)){
      const pairs=m.filter((_,i)=>i%2===0).map((r,i)=>[r,m[i*2+1]])
      result.unchangedFirstRound=count(pairs,([a,b])=>JSON.stringify(a.proposed)===JSON.stringify(b.proposed))
      result.bothSolved=count(pairs,([a,b])=>a.solved&&b.solved)
      result.firstShotBoth=count(pairs,([a,b])=>a.first.calls===2&&b.first.calls===2&&a.strict&&b.strict)
      for(const [a,b] of pairs){
        const x=problem(family,a.seed%1000),y=problem(family,b.seed%1000)
        assert.deepEqual(x.scene.items.map(o=>o.pos),y.scene.items.map(o=>o.pos))
        assert.notDeepEqual(x.scene.items[2].vel,y.scene.items[2].vel)
        const f=shotFrame(x.scene,x.goal),g=shotFrame(y.scene,y.goal)
        for(const vel of a.proposed)assert.deepEqual(f.features(vel),g.features(vel))
      }
    }
  }
  group.paired=compare(cases,'sceneHybrid','scene')
  console.log(family,group.scene.strict,group.sceneHybrid.strict,group.scene.meanMs,group.sceneHybrid.meanMs)
}
for(const [key,select] of Object.entries({singleSupported:rows.filter(r=>r.family!=='replan'&&r.scene.supported),
    singleUnsupported:rows.filter(r=>!r.scene.supported),allSingles:rows.filter(r=>r.family!=='replan')})){
  const out=summary[key]={n:select.length,paired:compare(select,'sceneHybrid','scene')}
  for(const m of methods)out[m]={strict:count(select,r=>r[m].strict),meanMs:rnd(avg(select.map(r=>r[m].ms)))}
}
// Motion variants are paired. The generic per-layout intervals above
// should not be used for those panels. Resample entire twin pairs.
for(const key of [...motion,'allSingles','singleSupported','singleUnsupported']){
  const select=rows.filter(r=>key==='singleSupported'?r.family!=='replan'&&r.scene.supported:
    key==='singleUnsupported'?!r.scene.supported:key==='allSingles'?r.family!=='replan':r.family===key)
  const blocks=[]
  for(let i=0;i<select.length;i++){
    const r=select[i]
    const block=[r]
    if(motion.includes(r.family))block.push(select[++i])
    blocks.push(block)
  }
  const diffs=[],times=[]
  let state=807323
  for(let j=0;j<5000;j++){
    let n=0,s=0,t=0
    for(let i=0;i<blocks.length;i++){
      state=(1664525*state+1013904223)>>>0
      for(const row of blocks[Math.floor(blocks.length*state/4294967296)]){
        s+=Number(row.sceneHybrid.strict)-Number(row.scene.strict)
        t+=row.sceneHybrid.ms-row.scene.ms
        n++
      }
    }
    diffs.push(s*100/n)
    times.push(t/n)
  }
  const ci=arr=>{arr.sort((a,b)=>a-b);return [rnd(arr[125]),rnd(arr[4874])]}
  const paired=summary[key].paired
  delete paired.pSign
  paired.intervalMs=ci(times)
  paired.intervalPercentagePoints=ci(diffs)
}
writeFileSync('test-output/stage-results.json',JSON.stringify(summary,null,2)+'\n')
writeFileSync('test-output/stage-records.csv',csv.join('\n')+'\n')
