import R from '@dimforge/rapier3d-compat'
import assert from 'node:assert/strict'
import {Simulation} from '../../src/runtime.js'
import {xyz,v3} from '../../src/physics.js'
import {bindMotion} from '../../src/systems.js'
import {frames,fps,random,actions,demo,rates,validatePaths} from './protocol.mjs'

// Each pair shares geometry, observations at t=0 and commands. The sampled
// scalar is private and constant from the calibration shot through all queries.
const ranges={
  gravity:[3.5,16],bounce:[.01,.99],mass:[.68,1.7],wind:[-3,3],drag:[.05,1.7],friction:[.01,.98],
  tether:[.2,6],thrust:[-2,3],
  vortex:[-1.4,1.4],buoyancy:[1,17],magnet:[-8,8],governor:[1.7,6.4]
}
export function values({source,law}){
  const [lo,hi]=ranges[law],rng=random(source+'/'+law)
  return [lo+(hi-lo)*.12*rng(),hi-(hi-lo)*.12*rng()]
}

function force(law,k,body,origin,dt){
  const p=body.translation(),v=body.linvel()
  let x=0,y=0,z=0
  switch(law){
    case 'wind':z=k;break
    case 'drag':x=-k*v.x;y=-k*v.y;z=-k*v.z;break
    case 'tether':x=k*(origin[0]-p.x);z=k*(origin[2]-p.z);break
    case 'thrust':x=k;break
    case 'vortex':x=-k*v.z;z=k*v.x;break
    case 'buoyancy':{
      // A prescribed immersion force, not a fluid solver.
      const wet=Math.max(0,Math.min(1,(.95-p.y)/.55))
      y=wet*(k-1.4*v.y);x=-wet*v.x;z=-wet*v.z;break
    }
    case 'magnet':{
      const a=-p.x,b=.8-p.z,s=k/(1+a*a+b*b)**1.5
      x=a*s;z=b*s;break
    }
    case 'governor':{
      const speed=Math.hypot(v.x,v.z)
      if(speed<=k)return
      const braking=9*(k-speed)/speed
      x=v.x*braking;z=v.z*braking;break
    }
    default:throw Error('Unknown law '+law)
  }
  const m=body.mass()*dt
  body.applyImpulse({x:x*m,y:y*m,z:z*m},true)
}

export function experiment(arena,law,k,flat=false){
  const {scene,assets,views}=arena
  const configured={...scene,items:scene.items.map(o=>({...o}))}
  if(law==='gravity')configured.gravity=k
  if(law==='mass')configured.items[0].mass=k
  if(law==='friction'||law==='bounce')configured.items[0][law]=k
  if(flat){
    const item=configured.items.find(o=>o.kind==='Mesh')
    Object.assign(item,{kind:'Box',asset:undefined,pos:[0,-.1,0],size:[40,.2,40]})
  }
  const driven=!['gravity','mass','bounce','friction'].includes(law)
  const sim=new Simulation(configured,assets,views)
  const {rules}=sim
  const handles=[...sim.bodies.values()].map(b=>b.handle)
  const initial=sim.world.takeSnapshot()
  sim.free()
  return (plan,hz)=>{
    const world=R.World.restoreSnapshot(initial)
    try{
      world.timestep=1/hz
      const bodies=handles.map(h=>world.getRigidBody(h))
      const actor=bodies[0],moving=bodies.filter(b=>b.isDynamic()),motion=bindMotion(rules,bodies)
      const path=[]
      for(let f=0;f<frames;f++){
        for(const a of plan)if(a.frame===f)actor.applyImpulse(v3(a.impulse),true)
        for(let t=0;t<hz/fps;t++){
          if(driven)force(law,k,actor,scene.items[0].pos,world.timestep)
          motion?.(world.timestep)
          world.step()
        }
        path.push(moving.map(b=>xyz(b.translation())))
      }
      return path
    }finally{world.free()}
  }
}

export function runPair(spec,arena){
  const n=arena.world.bodies.filter(o=>o.dynamic).length
  return values(spec).map(k=>{
    const run=experiment(arena,spec.law,k)
    const trajectory=run(demo,120)
    const paths=rates.map(hz=>actions.map(a=>run(a,hz)))
    const flat=experiment(arena,spec.law,k,true)
    const plane=actions.map(a=>flat(a,120))
    for(const result of [...paths,plane])validatePaths(result,n)
    assert.deepEqual(run(actions.at(-1),120),paths[0].at(-1))
    return {trajectory,paths,plane}
  })
}
