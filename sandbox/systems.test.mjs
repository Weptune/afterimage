import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { Simulation } from './src/runtime.js'
import { freeze,simulate } from './src/branches.js'
import { pendulum,pin } from './src/mechanism.js'
import { createView,make,sample } from './src/world.js'
import { validate,serialize,deserialize } from './src/document.js'
import { removeBody,emptySystems } from './src/systems.js'
import { parseGoal,vocabulary } from './src/language.js'

await initPhysics()
const assets=new Map()
const action={id:0,vel:[0,0,0]}
function setup(scene){
  validate(scene,assets)
  const views=new Map(scene.items.map(o=>[o.id,createView(o,assets)]))
  return new Simulation(scene,assets,views)
}
function compare(scene,seconds,goal){
  const sim=setup(scene)
  try{
    const frozen=structuredClone(freeze(sim,scene,0))
    if(goal)frozen.goal=parseGoal(goal,scene,0,vocabulary(scene,assets))
    const row=simulate(frozen,action,seconds,true)
    for(let frame=0;frame<=seconds*60;frame++){
      if(frame)sim.step()
      for(const [j,[i]] of frozen.dynamic.entries()){
        const p=(frame*frozen.dynamic.length+j)*7
        assert.deepEqual(row.poses.slice(p,p+7),sim.frames[frame].slice(i*13,i*13+7),'Pose mismatch at '+frame+' for body '+i)
      }
    }
    return {row,frozen}
  }finally{sim.free()}
}

const w=pendulum(),goal='Knock over all the dominoes'
const {frozen}=compare(w,4,goal)
w.systems.fields[0].enabled=false
const control=compare(w,4,goal).frozen
for(const rate of [1,2,4]){
  const on=simulate(frozen,action,4,true,rate),off=simulate(control,action,4,true,rate)
  console.log(120*rate+' Hz, field on / off',on.score.tests[0].detail,off.score.tests[0].detail)
  assert(on.score.pass)
  assert(!off.score.pass)
  assert.deepEqual(off.hits,[])
  assert.equal(on.hits[0][0],1)
  // Local top of the paddle must remain at the axle after impact.
  for(let frame=0;frame<=240;frame++){
    const start=(frame*frozen.dynamic.length+1)*7
    const [x,y,z,qx,qy,qz,qw]=on.poses.slice(start,start+7)
    assert(Math.hypot(x+1+2.9*(qx*qy-qz*qw),y-3.1+1.45*(1-2*(qx*qx+qz*qz)),z+2.9*(qy*qz+qx*qw))<.01)
  }
}
const world={...sample('empty'),floor:false,gravity:0,systems:emptySystems()}
const mover=make('Box',[0,0,0],{spin:[1,0,0]}),target=make('Box',[2,3,0],{vel:[1,0,0]})
world.items.push(mover,target)
world.systems.agents.push({type:'follow',id:'track',body:mover.id,target:target.id,axis:0,limit:10})
const {row}=compare(world,2)
assert(row.end[0]>3&&row.end[0]<4)
assert.equal(row.end[1],0)
assert(Math.abs(row.end[3])>.1)
world.systems.agents=[]
assert.equal(compare(world,2).row.end[0],0)
// Verify deterministic sinusoidal patrol moving obstacle (live vs worker parity & 120/240/480 Hz!)
const patrolWorld={...sample('empty'),gravity:9.81,systems:emptySystems()}
const gate=make('Box',[0,.55,0],{name:'Patrol gate',size:[.45,1.1,1.2],mass:6,friction:.02,bounce:.1})
patrolWorld.items.push(gate)
patrolWorld.systems.agents.push({id:'p1',type:'patrol',body:gate.id,axis:2,origin:0,amplitude:2.2,frequency:.5,phase:0,limit:40})
const {row:pRow,frozen:pFrozen}=compare(patrolWorld,2)
assert(Math.abs(pRow.poses[30*7+2])>1.8,'Patrol obstacle should swing past 1.8 m along Z at t=0.5s')
const p240=simulate(pFrozen,action,2,false,2),p480=simulate(pFrozen,action,2,false,4)
assert(Math.abs(p240.end[2]-pRow.end[2])<.05&&Math.abs(p480.end[2]-pRow.end[2])<.05,'Patrol obstacle should remain rate-consistent across 120/240/480 Hz')
world.systems.joints.push(pin(mover,target,'free',0))
compare(world,1)
const shifted=structuredClone(world)
shifted.items[0].pos[1]+=1
assert.throws(()=>setup(shifted),/out of alignment/)
const saved=await serialize(world,assets)
assert.equal(JSON.parse(saved).afterimage,2)
assert.deepEqual((await deserialize(new Blob([saved]))).scene,world)
const old=await serialize(sample(),assets)
assert.equal(JSON.parse(old).afterimage,1)
assert.deepEqual((await deserialize(new Blob([old]))).scene,JSON.parse(old).scene)
await assert.rejects(deserialize(new Blob([saved.replace('"afterimage":2','"afterimage":1')])),/version 2/)
removeBody(world,mover.id)
assert.deepEqual(world.systems,emptySystems())
for(const corrupt of [
  s=>s.joints[0].axis=[0,0,0],
  s=>s.joints[0].a='gone',
  s=>s.fields[0].type='unknown',
  s=>s.fields[0].id=s.joints[0].id,
  s=>s.fields[0].acceleration[1]=Infinity,
  s=>s.agents.push({id:'missing',type:'follow'}),
  s=>s.fluids=[]
]){
  const bad=structuredClone(w)
  corrupt(bad.systems)
  assert.throws(()=>validate(bad,assets))
}
console.log('Live and worker pose parity, follow control, spin, pivots, documents and invalid references passed')
