// Read-only with respect to the app and weights. Run from sandbox with Node 22+.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {Worker,isMainThread,parentPort,workerData} from 'node:worker_threads'
import {fixture,snapshot} from './scenes.mjs'
import {initPhysics} from '../src/physics.js'
import {forecast,shortlist} from '../src/learned.js'
import {shotFrame} from '../src/shot-features.js'
import {simulate} from '../src/branches.js'
import {planner} from '../src/planner.js'

const count=16,workers=4,pairs=256
const root='test-output/frozen-audit'
const digest=()=>createHash('sha256').update(readFileSync('src/shot-model.json')).digest('hex')
const file=name=>root+'/'+name+'.json'
const arms=['geometry','learned','geoTarget','geoBarrier','noPenalty','noSpacing']
const seedFor=i=>100000+((Math.imul(i,2654435761)>>>0)%1900000000)
const jobs=[
  ['standard',96,i=>80000+i],['stress',96,i=>90000+i],
  ...['base','target','wall','both'].map(s=>[s,pairs,seedFor])
]
const compact=r=>({id:r.id,hit:r.hits.some(([i])=>i===1),barrier:r.hits.some(([i])=>i===2)})

function audit(label,seed){
  const hard=label==='stress'||label==='both'
  const data=fixture(seed,hard)
  if(label==='target'||label==='wall'){
    const index=label==='target'?1:2
    data.scene.items[index]=fixture(seed,true).scene.items[index]
  }
  const {scene,goal}=data
  // Paired sweeps use *identical* actions from the standard counterpart
  // on all four geometries. Do not re-aim when swapping a target.
  const paired=!['standard','stress'].includes(label)
  const base=paired?fixture(seed):data
  const p={...base.p,count}
  const bank=planner(base.scene,goal,{...p,count:256})(0,[])
  const frozen=snapshot(data)
  const frame=shotFrame(scene,goal)
  const cache=new Map()
  function run(a){
    const k=a.vel.join(',')
    if(!cache.has(k))cache.set(k,simulate(frozen,a,p.seconds))
    return {...cache.get(k),id:a.id}
  }
  const scored=bank.slice(1).map(a=>{
    const f=frame.features(a.vel)
    const pred=forecast(f)
    const result=run(a)
    const {hit,barrier}=compact(result)
    assert.equal(result.score.pass,hit&&!barrier)
    const gt=f.clearance<=0?1:Math.exp(-f.clearance),gb=f.blocked?.01:1
    const speed=Math.hypot(...a.vel),penalty=.003*speed
    const prob=pred.hit*(1-pred.barrier)
    const scores={geometry:gt*gb-penalty,learned:prob-penalty,geoTarget:gt*(1-pred.barrier)-penalty,
      geoBarrier:pred.hit*gb-penalty,noPenalty:prob,noSpacing:prob-penalty}
    return {...a,hit,barrier,pass:result.score.pass,scores,
      values:[+hit,+barrier,pred.hit,pred.barrier,f.clearance,f.input[28],+f.blocked,speed]}
  })
  const groups={}
  for(const method of arms){
    const ranked=scored.slice().sort((a,b)=>b.scores[method]-a.scores[method])
    const selected=[]
    for(const gap of method==='noSpacing'?[0]:[1,.25,0]){
      for(const a of ranked){
        if(selected.length===7)break
        if(selected.every(b=>Math.hypot(...a.vel.map((v,j)=>v-b.vel[j]))>gap))selected.push(a)
      }
    }
    const proposals=selected.map(a=>a.vel)
    if(!paired&&['geometry','learned'].includes(method)){
      assert.deepEqual(proposals,shortlist(scene,goal,p,method))
    }
    const plan=planner(base.scene,goal,p,proposals)
    const rows=[]
    for(let round=0;round<3;round++){
      for(const a of plan(round,rows))rows.push(run(a))
    }
    assert.equal(rows.length,16)
    assert.deepEqual(rows.slice(1,8).map(r=>r.vel),proposals)
    const wins=rows.filter(r=>r.id&&r.score.pass)
    groups[method]={ids:selected.map(a=>a.id),first:wins[0]?.id||0,hits:wins.length,raw:ranked.findIndex(a=>a.pass)+1}
  }
  const features=frame.features(bank[1].vel).input
  return {seed,groups,layout:[features[9],features[12]*2,features[13]*2,features[24]*2,features[25]*2],
    candidates:scored.map(a=>a.values)}
}

if(isMainThread){
  mkdirSync(root,{recursive:true})
  const hash=digest()
  writeFileSync(file('manifest'),JSON.stringify({hash,count,workers,pairs,
    layout:['relative target height','target height','target width','wall height','wall width'],
    candidates:['hit','barrier','pHit','pBarrier','clearance','barrierClearance','blocked','speed']}))
  for(const [label,n,seed] of jobs){
    const seeds=Array.from({length:n},(_,i)=>seed(i))
    assert.equal(new Set(seeds).size,n)
    const batches=await Promise.all(Array.from({length:workers},(_,id)=>new Promise((resolve,reject)=>{
      const w=new Worker(new URL(import.meta.url),{workerData:{label,seeds:seeds.filter((_,i)=>i%workers===id)}})
      w.on('message',resolve)
      w.on('error',reject)
      w.on('exit',code=>{if(code)reject(Error('Audit worker failed'))})
    })))
    const rows=batches.flat().sort((a,b)=>a.seed-b.seed)
    assert.equal(rows.length,n)
    writeFileSync(file(label),JSON.stringify(rows))
    console.log(label,arms.map(m=>m+' '+rows.filter(r=>r.groups[m].first).length).join(' | '))
  }
  assert.equal(hash,digest())
  console.log('Model hash unchanged',hash)
}else{
  await initPhysics()
  parentPort.postMessage(workerData.seeds.map(seed=>audit(workerData.label,seed)))
}
