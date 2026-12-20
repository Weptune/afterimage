import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {families,motion,methods,problem} from './stages.mjs'
import {snapshot} from './scenes.mjs'
import {trace} from './stage-trace.mjs'
import {initPhysics} from '../src/physics.js'
import {simulate,sameOutcome} from '../src/branches.js'
import {shortlist} from '../src/learned.js'
import {planner} from '../src/planner.js'

const trials=JSON.parse(readFileSync('test-output/stage-records.json')).records.filter(r=>!r.pass)
assert.equal(trials.length,1024)
const solutions=JSON.parse(readFileSync('test-output/stage-certificates.json'))
await initPhysics()
function verify(data,vel){
  const frozen=data.start||snapshot(data)
  const a={id:1,vel},row=simulate(frozen,a,data.p.seconds,true)
  if(!row.score.pass)return false
  assert(sameOutcome(row,simulate(frozen,a,data.p.seconds)))
  return trace(data,frozen,vel,row).pass
}
function disable(data,vel){
  const {family,scene}=data
  const [cue,goal,relay,block,rail]=scene.items
  if(motion.includes(family))return verify(problem(family,(data.seed%1000)^1),vel)
  if(family==='bankFirst'||family==='relayFirst'||family==='replan')rail.pos[2]=40
  if(family==='aperture'){
    const h=data.gate.hi-data.gate.lo
    block.pos[1]+=h/2
    block.size[1]+=h
  }
  if(family==='shutters'){
    block.vel=rail.vel=[0,0,0]
  }
  // Use the ordinary contact predicate so removing the mechanism does
  // not invalidate a solution merely because its route label changed.
  return simulate(snapshot(data),{id:1,vel},data.p.seconds).score.pass
}
// Same proposals, original loss, original two refinements. Stop only if
// the route also passes. Additional simulations are excluded from timings.
function later(d,miss){
  const {scene,goal,p}=d,frozen=snapshot(d),rows=[]
  const plan=planner(scene,goal,p,shortlist(scene,goal,p,miss.method,true))
  let first=0
  for(let j=0;j<3;j++){
    for(const action of plan(j,rows)){
      const r=simulate(frozen,action,p.seconds)
      rows.push(r)
      if(!r.id||!r.score.pass)continue
      if(!first){
        first=rows.length
        assert.equal(first,miss.first.calls)
        assert.equal(r.checksum,miss.first.checksum)
      }
      if(verify(d,r.vel))return rows.length
    }
  }
  assert(first)
  return 0
}
const report={}
for(const family of families){
  const group=report[family]={}
  for(const method of methods){
    const rows=trials.filter(r=>r.method===method&&r.family===family)
    let accepted=0,stillWorks=0,shortcuts=0,rescued=0
    for(const r of rows){
      const d=problem(family,r.seed%1000)
      if(r.strict){
        accepted++
        if(disable(d,r.first.vel))stillWorks++
      }else if(!d.second&&r.first.solved){
        shortcuts++
        if(later(d,r))rescued++
      }
    }
    group[method]={accepted,stillWorks,shortcuts,rescued}
  }
  let alternate=0
  for(const r of solutions.filter(s=>s.family===family)){
    const d=problem(family,r.seed%1000)
    if(disable(d,r.vel))alternate++
  }
  group.witnessStillWorks=alternate
  console.log(family,group)
}
writeFileSync('test-output/stage-controls.json',JSON.stringify(report,null,2)+'\n')
