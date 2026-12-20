// Fresh whole-layout test of the simplest time-dependent first-contact prior.
// No label, simulator trial, learned score or future path informs the ranking.
import {writeFileSync,mkdirSync} from 'node:fs'
import assert from 'node:assert/strict'
import {problem,motion} from './stages.mjs'
import {sceneShots} from '../src/scene-shots.js'
import {shortlist} from '../src/learned.js'
import {planner} from '../src/planner.js'
import {simulate,sameOutcome} from '../src/branches.js'
import {initPhysics} from '../src/physics.js'
import {snapshot} from './scenes.mjs'

function closest({scene,goal,p},moving){
  const cue=scene.items[goal.actor],other=scene.items[goal.rules[0].via]
  const delta=other.pos.map((x,i)=>x-cue.pos[i])
  return planner(scene,goal,{...p,count:256})(0,[]).slice(1).map(({vel,id})=>{
    const v=vel.map((x,i)=>x-(moving?other.vel[i]:0))
    const t=Math.max(0,Math.min(p.seconds,delta.reduce((s,x,i)=>s+x*v[i],0)/Math.max(1e-9,v.reduce((s,x)=>s+x*x,0))))
    return {id,vel,d:Math.hypot(...delta.map((x,i)=>x-t*v[i]))}
  }).sort((a,b)=>a.d-b.d||a.id-b.id).slice(0,7).map(r=>r.vel)
}

function solve(data,method,frozen){
  const {scene,goal,p}=data
  const proposals=method==='moving'||method==='static'?closest(data,method==='moving'):
    shortlist(scene,goal,p,method,true)
  const plan=planner(scene,goal,p,proposals),rows=[]
  for(let i=0;i<3;i++)for(const action of plan(i,rows)){
    const row=simulate(frozen,action,p.seconds)
    rows.push(row)
    if(!action.id)assert(!row.score.pass)
    if(row.score.pass){
      assert(sameOutcome(row,simulate(frozen,action,p.seconds,true)))
      return {attempt:action.id,calls:rows.length,vel:action.vel}
    }
  }
  assert.equal(rows.length,16)
  return {attempt:null,calls:16}
}

await initPhysics()
const records=[],summary={}
const methods=['scene','sceneHybrid','static','moving']
for(const family of motion){
  for(let i=600;i<664;i+=2){
    const pair=[problem(family,i),problem(family,i+1)]
    for(const d of pair){
      delete d.reference
      assert(!sceneShots(d.scene,d.goal,d.p).length)
    }
    const states=pair.map(snapshot)
    for(const method of methods){
      const tries=pair.map((d,k)=>solve(d,method,states[k]))
      for(let j=0;j<2;j++){
        const r=tries[j]
        if(r.vel)r.cross=simulate(states[1-j],{id:1,vel:r.vel},pair[j].p.seconds).score.pass
        records.push({family,seed:pair[j].seed,method,...r})
      }
    }
  }
  console.log(family,'complete')
}
for(const f of [...motion,'all']){
  summary[f]={}
  for(const m of methods){
    const a=records.filter(r=>r.method===m&&(f==='all'||r.family===f))
    const n=fn=>a.filter(fn).length
    summary[f][m]={n:a.length,first:n(r=>r.attempt===1),seven:n(r=>r.attempt&&r.attempt<=7),
      solved:n(r=>r.attempt),both:n((r,i)=>i%2===0&&r.attempt&&a[i+1].attempt),
      transferred:n(r=>r.cross),meanCalls:+(a.reduce((s,r)=>s+r.calls,0)/a.length).toFixed(3)}
  }
  console.log(f)
  console.table(summary[f])
}
mkdirSync('test-output',{recursive:true})
writeFileSync('test-output/world-model-motion.json',JSON.stringify({summary,records},null,2)+'\n')
