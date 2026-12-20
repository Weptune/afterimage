import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import { configurePhysics } from './src/physics.js'
import { simulate,checkSensitivity } from './src/branches.js'
import { routeCase } from './pilot/routes.mjs'
import { snapshot } from './pilot/scenes.mjs'
import { sceneShots } from './src/scene-shots.js'
await R.init()

const g=9.81,mu=.24,r=.17,v=2.5,e=.28
function probe(hz,mode){
  const w=new R.World({x:0,y:-g,z:0})
  try{
    w.timestep=1/hz
    w.numSolverIterations=8
    const p=w.integrationParameters
    if(mode==='tolerance')p.allowedLinearError=0
    if(mode==='passes'||mode==='current')configurePhysics(w,hz)
    if(mode==='passes')p.predictionDistance=.002
    w.createCollider(R.ColliderDesc.cuboid(20,1,20).setTranslation(0,-1,0).setFriction(.3).setRestitution(e))
    const spawn=(shape,x,y,z,vx=0)=>{
      const b=w.createRigidBody(R.RigidBodyDesc.dynamic().setCcdEnabled(true)
        .setTranslation(x,y,z).setLinvel(vx,0,0))
      w.createCollider(shape.setMass(1).setFriction(.18).setRestitution(e),b)
      return b
    }
    const rolling=spawn(R.ColliderDesc.ball(r),0,r,-5,v)
    const bounce=spawn(R.ColliderDesc.ball(r),0,r+.6,-6)
    const free=spawn(R.ColliderDesc.ball(r),0,4,-7)
    const tower=Array.from({length:12},(_,i)=>spawn(R.ColliderDesc.cuboid(.25,.25,.25),0,.25+.5*i,-8))
    // Sweep collision phase through a full 120 Hz interval, in free fall.
    const pairs=Array.from({length:24},(_,i)=>[spawn(R.ColliderDesc.ball(r),0,3,i*.6,2),
      spawn(R.ColliderDesc.ball(r),.6+i/1440,3,i*.6)])
    let rebound=0,slide,impact,flight,speed
    for(let i=1;i<=hz*3;i++){
      w.step()
      if(i<=hz/2)rebound=Math.max(rebound,bounce.linvel().y)
      if(i===hz/5){
        slide=Math.abs(rolling.linvel().x-(v-g*mu*.2))
        impact=Math.max(...pairs.map(([a,b])=>Math.abs((b.linvel().x-a.linvel().x)/2-e)))
      }
      if(i===hz/2){
        flight=Math.abs(free.translation().y-(4-g/8))
        speed=rolling.linvel().x
      }
    }
    const stack=Math.max(...tower.map((b,i)=>{
      const {x,y,z}=b.translation()
      return Math.hypot(x,y-.25-i*.5,z+8)
    }))
    return {mode,hz,slide,speed,impact,flight,stack,restitution:rebound/Math.sqrt(2*g*.6)}
  }finally{w.free()}
}

const results=[]
for(const mode of ['legacy','tolerance','passes','current']){
  for(const hz of [120,240,480])results.push(probe(hz,mode))
}
console.table(results.map(row=>Object.fromEntries(Object.entries(row).map(([k,v])=>[k,typeof v==='number'?+v.toFixed(5):v]))))
for(const row of results.filter(r=>r.mode==='current')){
  assert(row.slide<.04,'Coulomb sliding speed')
  assert(Math.abs(row.speed-v*5/7)<.01,'No-slip speed of a uniform sphere')
  assert(row.impact<.001,'Equal-mass impact restitution')
  assert(Math.abs(row.restitution-e)<.025,'Drop restitution')
  assert(row.flight<.011,'Free fall displacement')
  assert(row.stack<.025,'Resting tower drift')
}
const data=routeCase('bank',80),frozen=snapshot(data)
const launch={id:1,vel:sceneShots(data.scene,data.goal,data.p)[0].vel}
const row=simulate(frozen,launch,2,true)
const trials=checkSensitivity(frozen,row,2)
assert.deepEqual(trials.map(t=>t.hz),[240,480])
assert(trials.every(t=>Number.isFinite(t.endpoint)&&Number.isFinite(t.drift)))
const perturbed=structuredClone(row)
perturbed.end[0]+=100
const fine=simulate(frozen,launch,2,false,2)
perturbed.score.tests[0].pass=!fine.score.tests[0].pass
const flagged=checkSensitivity(frozen,perturbed,2)[0]
assert(flagged.endpoint>90&&flagged.goalChanged)
for(const n of [1,2,4]){
  const replay=simulate(frozen,launch,2,true,n)
  assert.equal(replay.path.length,row.path.length)
  assert.equal(replay.poses.length,row.poses.length)
  assert(replay.hits.every(([,tick])=>tick>0&&tick<=240))
  assert(replay.path.every(Number.isFinite))
}
assert.throws(()=>simulate(frozen,launch,2,false,3))
console.log('Analytic physics, stack and replay timing checks passed.')
