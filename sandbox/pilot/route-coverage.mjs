// Offline diagnostic only. Stop at the first effective shot in the geometry
// ordering, or exhaust all 127. No answers are available to the timed methods.
import {Worker,isMainThread,parentPort,workerData} from 'node:worker_threads'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {initPhysics} from '../src/physics.js'
import {simulate} from '../src/branches.js'
import {planner} from '../src/planner.js'
import {shotFrame} from '../src/shot-features.js'
import {shortlist} from '../src/learned.js'
import {snapshot} from './scenes.mjs'
import {routeCase,families,checkRoute} from './routes.mjs'

if(isMainThread){
  const runs=JSON.parse(readFileSync('test-output/routes-engine-heldout.json')).records
  const groups=await Promise.all(Array.from({length:6},(_,offset)=>new Promise((resolve,reject)=>{
    const w=new Worker(new URL(import.meta.url),{workerData:offset})
    w.once('message',resolve)
    w.once('error',reject)
    w.once('exit',code=>{if(code)reject(Error('Worker exit '+code))})
  })))
  const data=groups.flat().sort((a,b)=>a.seed-b.seed)
  for(const d of data){
    const g=runs.find(r=>r.seed===d.seed&&r.method==='geometry')
    const h=runs.find(r=>r.seed===d.seed&&r.method==='hybrid')
    assert.equal(d.firstGeometry>0,g.calls<=8)
    assert.equal(d.firstHybrid>0,h.calls<=8)
    if(d.firstGeometry)assert.equal(d.firstGeometry,g.calls-1)
    if(d.firstHybrid)assert.equal(d.firstHybrid,h.calls-1)
  }
  for(const f of [...families,'all']){
    const rows=data.filter(d=>f==='all'||f===d.family)
    const n=key=>rows.filter(r=>r[key]>0).length
    console.log(f,{n:rows.length,available:n('firstRank'),top16:rows.filter(d=>d.firstRank&&d.firstRank<=16).length,
      geometry7:n('firstGeometry'),hybrid7:n('firstHybrid')})
  }
  writeFileSync('test-output/route-coverage.json',JSON.stringify(data))
}else{
  await initPhysics()
  const rows=[]
  for(let i=200+workerData;i<328;i+=6){
    for(const family of families){
      const data=routeCase(family,i)
      const {scene,goal,p,seed}=data
      const frozen=snapshot(data),frame=shotFrame(scene,goal)
      const actions=planner(scene,goal,{...p,count:256})(0,[]).slice(1)
      const ranked=actions.map(a=>{
        const f=frame.features(a.vel)
        const score=(f.clearance<=0?1:Math.exp(-f.clearance))*(f.blocked?.01:1)
        return {...a,score}
      }).sort((a,b)=>b.score-a.score)
      assert.equal(ranked.length,127)
      const cache=new Map()
      function success(vel){
        const key=JSON.stringify(vel)
        if(!cache.has(key)){
          const result=simulate(frozen,{id:1,vel},p.seconds)
          if(result.score.pass)checkRoute(data,simulate(frozen,{id:1,vel},p.seconds,true))
          cache.set(key,result.score.pass)
        }
        return cache.get(key)
      }
      const firstRank=ranked.findIndex(r=>success(r.vel))+1
      const firstGeometry=shortlist(scene,goal,p,'geometry',true).findIndex(success)+1
      const firstHybrid=shortlist(scene,goal,p,'hybrid',true).findIndex(success)+1
      rows.push({family,seed,firstRank,firstGeometry,firstHybrid})
    }
  }
  parentPort.postMessage(rows)
}
