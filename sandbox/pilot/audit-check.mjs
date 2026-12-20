// Independent stress confirmation. Only selected actions are simulated here.
// No weights, thresholds or deployment settings change.
import {fixture,snapshot} from './scenes.mjs'
import {planner} from '../src/planner.js'
import {shotFrame} from '../src/shot-features.js'
import {forecast,shortlist} from '../src/learned.js'
import {initPhysics} from '../src/physics.js'
import {simulate} from '../src/branches.js'
import {Worker,isMainThread,parentPort,workerData} from 'node:worker_threads'
import {writeFileSync,mkdirSync} from 'node:fs'
import assert from 'node:assert/strict'

const size=512,workers=4
const methods=['geometry','learned','noPenalty','noSpacing','neither','hitOnly','mixed','geometryRaw','geometryNoPenalty','geometryNeither']
const hard=!process.argv.includes('--standard')
const test=i=>{
  const stress=isMainThread?hard:workerData.hard
  const seed=(stress?2100000000:4000000000)+((Math.imul(i,2654435761)>>>0)%(stress?1900000000:290000000))
  const data=fixture(seed,stress)
  const {scene,goal}=data, p={...data.p,count:16}
  const frozen=snapshot(data)
  const frame=shotFrame(scene,goal)
  const bank=planner(scene,goal,{...p,count:256})(0,[]).slice(1).map(({vel})=>{
    const f=frame.features(vel)
    const {hit,barrier}=forecast(f)
    return {vel,hit,score:hit*(1-barrier),direct:(f.clearance<=0?1:Math.exp(-f.clearance))*(f.blocked?.01:1)}
  })
  const geometry=shortlist(scene,goal,p,'geometry')
  const cache=new Map()
  const results={}
  for(const method of methods){
    const penalty=['noPenalty','neither','mixed','geometryNoPenalty','geometryNeither'].includes(method)?0:.003
    const score=a=>(method.startsWith('geometry')?a.direct:method==='hitOnly'?a.hit:a.score)-penalty*Math.hypot(...a.vel)
    const ranked=bank.slice().sort((a,b)=>score(b)-score(a))
    // Diagnostic mixed shortlist: three ordinary geometry picks plus four
    // highest unpenalized neural picks at distinct velocities.
    const vel=method==='mixed'?geometry.slice(0,3):[]
    for(const gap of ['noSpacing','neither','mixed','geometryRaw','geometryNeither'].includes(method)?[0]:[1,.25,0]){
      for(const a of ranked){
        if(vel.length===7)break
        if(vel.every(v=>Math.hypot(...a.vel.map((x,j)=>x-v[j]))>gap))vel.push(a.vel)
      }
    }
    if(method==='learned')assert.deepEqual(vel,shortlist(scene,goal,p,'learned'))
    if(method==='geometry')assert.deepEqual(vel,geometry)
    const plan=planner(scene,goal,p,vel),rows=[]
    for(let j=0;j<3;j++)for(const a of plan(j,rows)){
      const k=a.vel.join(',')
      if(!cache.has(k))cache.set(k,simulate(frozen,a,2))
      rows.push({...cache.get(k),id:a.id})
    }
    assert.equal(rows.length,16)
    const wins=rows.filter(r=>r.id&&r.score.pass)
    const speeds=wins.map(r=>Math.hypot(...r.vel))
    const distances=vel.map((v,i)=>Math.min(...vel.filter((_,j)=>j!==i).map(w=>Math.hypot(...w.map((x,k)=>x-v[k])))))
    const endpoints=wins.map(r=>r.score.finish.map(x=>Math.floor(x/.5)).join(','))
    results[method]={first:wins[0]?.id||0,hits:wins.length,speed:wins.length?Math.min(...speeds):null,
      minGap:Math.min(...distances),cells:new Set(endpoints).size}
  }
  return {seed,groups:results}
}

if(isMainThread){
  const batches=await Promise.all(Array.from({length:workers},(_,id)=>new Promise((resolve,reject)=>{
    const w=new Worker(new URL(import.meta.url),{workerData:{id,hard}})
    w.on('message',resolve)
    w.on('error',reject)
    w.on('exit',code=>{if(code)reject(Error('Confirmation failed'))})
  })))
  const rows=batches.flat().sort((a,b)=>a.seed-b.seed)
  assert.equal(new Set(rows.map(r=>r.seed)).size,size)
  mkdirSync('test-output/frozen-audit',{recursive:true})
  writeFileSync('test-output/frozen-audit/'+(hard?'check':'checkStandard')+'.json',JSON.stringify(rows))
  console.table(methods.map(m=>({m,top1:rows.filter(r=>r.groups[m].first===1).length,
    firstRound:rows.filter(r=>r.groups[m].first&&r.groups[m].first<=7).length,
    solved:rows.filter(r=>r.groups[m].first).length})))
}else{
  await initPhysics()
  const rows=[]
  for(let i=workerData.id;i<size;i+=workers)rows.push(test(i))
  parentPort.postMessage(rows)
}
