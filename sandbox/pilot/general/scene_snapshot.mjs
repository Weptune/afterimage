// One immutable, unstepped Rapier snapshot per worker. Each alternative owns a
// fresh world, including independent contact, sleeping and broad-phase state.
import R from '@dimforge/rapier3d-compat'
import assert from 'node:assert/strict'
import {Quaternion,Euler} from 'three'
import {make} from '../../src/world.js'
import {v3,xyz} from '../../src/physics.js'
import {Simulation} from '../../src/runtime.js'
import {bindMotion} from '../../src/systems.js'
import {field} from '../gen2/solver.mjs'

const rotation=angles=>new Quaternion().setFromEuler(new Euler(...angles.map(a=>a*Math.PI/180)))
function unpack(data,Type){
  const bytes=Buffer.from(data,'base64')
  assert(bytes.length%12===0)
  return new Type(bytes.buffer,bytes.byteOffset,bytes.length/4)
}

export function snapshot(world,profile){
  const start=performance.now()
  assert(!world.floor&&world.systems)
  const assets=new Map(Object.entries(world.meshes).map(([name,a])=>[name,{
    size:a.size,vertices:unpack(a.vertices,Float32Array),indices:unpack(a.indices,Uint32Array)
  }]))
  const items=world.bodies.map((o,i)=>{
    assert(!o.dynamic||!o.asset,'Only fixed meshes can use this cache')
    const state=o.dynamic?{pos:[0,0,0],vel:[0,0,0],spin:[0,0,0],rot:[0,0,0]}:{}
    return make(o.kind,o.pos,{...o,...state,id:o.asset?'ground':String(i)})
  })
  assert(items[0].dynamic&&new Set(items.map(x=>x.id)).size===items.length)
  assert(!world.systems.joints.length,'Articulated resets require the original builder')
  const scene={name:'Gen2',items,gravity:world.gravity,systems:world.systems,floor:false}
  const views=new Map(items.map(o=>[o.id,{quaternion:rotation(o.rot)}]))
  profile.unpack=performance.now()-start
  const init=performance.now()
  const sim=new Simulation(scene,assets,views)
  try{
    const handles=[],index=new Map()
    for(const [i,b] of [...sim.bodies.values()].entries()){
      handles.push(b.handle)
      if(b.isDynamic())b.collider(0).setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)
      index.set(b.collider(0).handle,i)
    }
    const bytes=sim.world.takeSnapshot()
    profile.construct=performance.now()-init
    profile.snapshotBytes=bytes.byteLength
    return {bytes,handles,index,rules:sim.rules,items:items.filter(o=>o.dynamic)}
  }finally{sim.free()}
}

// This is the impulse-only, position-and-contact output of rapier.mjs.
// Neural residuals, impulses, motion rules and contact timestamps retain its order.
export function batch(cache,{reset,seconds,correction,plans},profile){
  const {bytes,handles,index,rules,items}=cache
  assert(reset.length===items.length)
  if(correction)assert(correction.rules.length===items.length)
  const states=reset.map((o,i)=>({...o,q:rotation(o.rot),props:correction?.rules[i]??items[i]}))
  const forces=[]
  correction?.rules.forEach((r,i)=>{
    if(r.bias.some(Boolean)||r.right.some(row=>row.some(Boolean)))forces.push([i,states[i].pos,r])
  })
  profile.reset=profile.run=0
  return plans.map(plan=>{
    const start=performance.now()
    const world=R.World.restoreSnapshot(bytes),events=new R.EventQueue(true)
    try{
      const bodies=handles.map(h=>world.getRigidBody(h))
      const moving=bodies.filter(b=>b.isDynamic()),actor=moving[0]
      if(correction)world.gravity.y=-correction.gravity
      for(const [i,b] of moving.entries()){
        const {pos,q,vel,spin,props}=states[i]
        b.setTranslation(v3(pos),true)
        b.setRotation(q,true)
        b.setLinvel(v3(vel),true)
        b.setAngvel(v3(spin),true)
        if(correction){
          const c=b.collider(0)
          c.setFriction(props.friction)
          c.setRestitution(props.bounce)
          c.setMass(props.mass)
          b.recomputeMassPropertiesFromColliders()
        }
      }
      world.propagateModifiedBodyPositionsToColliders()
      const motion=bindMotion(rules,bodies),contacts=[],frames=[]
      const record=()=>frames.push(moving.map(b=>xyz(b.translation())))
      const t=performance.now()
      profile.reset+=t-start
      record()
      for(let tick=0;tick<seconds*120;tick++){
        for(const [at,...v] of plan)if(at===tick)actor.applyImpulse(v3(v),true)
        for(const [i,origin,r] of forces){
          const b=moving[i],dt=world.timestep,k=b.mass()*dt
          const [x,y,z,u,v,w]=field(r,origin,xyz(b.translation()),xyz(b.linvel()),xyz(b.angvel()))
          if(x||y||z)b.applyImpulse({x:k*x,y:k*y,z:k*z},true)
          if(u||v||w)b.applyTorqueImpulse({x:u*dt,y:v*dt,z:w*dt},true)
        }
        motion?.(world.timestep)
        world.step(events)
        events.drainCollisionEvents((u,v,begin)=>{
          const a=index.get(u),b=index.get(v)
          assert(Number.isInteger(a)&&Number.isInteger(b))
          contacts.push([tick+1,Math.min(a,b),Math.max(a,b),+begin])
        })
        if((tick+1)%10===0)record()
      }
      profile.run+=performance.now()-t
      return {frames,contacts}
    }finally{events.free();world.free()}
  })
}
