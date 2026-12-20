// Diagnostic only. Exhaust the original cheap proposal bank with Rapier.
// No outcome or witness is exposed to model inputs or to production search.
import {Worker,isMainThread,parentPort,workerData} from 'node:worker_threads'
import {mkdirSync,writeFileSync} from 'node:fs'
import {problem,families,indices,motion} from './stages.mjs'
import {planner} from '../src/planner.js'
import {simulate} from '../src/branches.js'
import {initPhysics} from '../src/physics.js'
import {snapshot} from './scenes.mjs'
import {trace} from './stage-trace.mjs'
import assert from 'node:assert/strict'

const tasks=families.filter(f=>f!=='replan')
const jobs=indices.flatMap(i=>tasks.map(f=>[f,i]))
const count=4
if(isMainThread){
  const groups=await Promise.all(Array.from({length:count},(_,workerData)=>new Promise((resolve,reject)=>{
    const worker=new Worker(new URL(import.meta.url),{workerData})
    worker.on('message',resolve)
    worker.on('error',reject)
    worker.on('exit',code=>{if(code)reject(Error('Exit '+code))})
  })))
  const rows=groups.flat().sort((a,b)=>a.seed-b.seed)
  assert.equal(new Set(rows.map(r=>r.seed)).size,jobs.length)
  const summary={}
  for(const family of [...tasks,'all']){
    const group=rows.filter(r=>r.family===family||family==='all')
    const n=f=>group.filter(f).length
    summary[family]={cases:group.length,withHit:n(r=>r.hits>0),withSolution:n(r=>r.valid>0),
      validActions:group.reduce((v,r)=>v+r.valid,0)}
    if(motion.includes(family)){
      const twins=group.filter((_,i)=>i%2===0).map((a,i)=>[a,group[2*i+1]])
      const s=summary[family]
      s.staticSeven=n(r=>r.staticSeven)
      s.motionSeven=n(r=>r.motionSeven)
      s.motionChanged=twins.filter(([a,b])=>a.dynamicIds.join()!==b.dynamicIds.join()).length
      s.bothSolvable=twins.filter(([a,b])=>a.valid&&b.valid).length
      for(const [a,b] of twins)assert.deepEqual(a.staticIds,b.staticIds)
    }
  }
  console.table(summary)
  mkdirSync('test-output',{recursive:true})
  writeFileSync('test-output/world-model-audit.json',JSON.stringify({summary,rows},null,2)+'\n')
}else{
  await initPhysics()
  const results=[]
  for(let j=workerData;j<jobs.length;j+=count){
    const data=problem(...jobs[j]),{family,seed,scene,goal,p}=data
    delete data.reference
    const bank=planner(scene,goal,{...p,count:256})(0,[]).slice(1)
    assert.equal(bank.length,127)
    const frozen=snapshot(data)
    const valid=new Set()
    let hits=0
    for(const a of bank){
      const r=simulate(frozen,a,p.seconds)
      if(!r.score.pass)continue
      hits++
      if(trace(data,frozen,a.vel).pass)valid.add(a.id)
    }
    const row={family,seed,hits,valid:valid.size}
    if(motion.includes(family)){
      // Identical actions and direction-independent tie break. Only the
      // first requested collision is scored. No modeling of the second hit.
      const cue=scene.items[goal.actor],relay=scene.items[goal.rules[0].via]
      const delta=relay.pos.map((x,i)=>x-cue.pos[i])
      const ids=moving=>bank.map(({vel,id})=>{
        const v=vel.map((x,i)=>x-(moving?relay.vel[i]:0))
        const t=Math.max(0,Math.min(p.seconds,delta.reduce((s,x,i)=>s+x*v[i],0)/Math.max(1e-9,v.reduce((s,x)=>s+x*x,0))))
        return {id,d:Math.hypot(...delta.map((x,i)=>x-t*v[i]))}
      }).sort((a,b)=>a.d-b.d||a.id-b.id).slice(0,7).map(r=>r.id)
      row.staticIds=ids(false)
      row.dynamicIds=ids(true)
      row.staticSeven=row.staticIds.some(i=>valid.has(i))
      row.motionSeven=row.dynamicIds.some(i=>valid.has(i))
    }
    results.push(row)
    if(workerData===0&&j%80===0)console.log('processed group',j/80)
  }
  parentPort.postMessage(results)
}
