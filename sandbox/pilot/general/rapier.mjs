// Native traces, before scoring. Every candidate restores the identical snapshot.
import assert from 'node:assert/strict'
import {createWriteStream,readFileSync} from 'node:fs'
import {once} from 'node:events'
import {pathToFileURL} from 'node:url'
import {field as decodedField} from '../gen2/solver.mjs'
import R from '@dimforge/rapier3d-compat'
import {Simulation} from '../../src/runtime.js'
import {initPhysics,xyz,v3} from '../../src/physics.js'
import {bindMotion,emptySystems} from '../../src/systems.js'
import {make} from '../../src/world.js'
import {arena,pack} from '../diverse/arenas.mjs'
import {random} from '../diverse/protocol.mjs'
import {program,field} from '../gen2-data/physics.mjs'
import {ranges} from '../gen2-data/design.mjs'
import {load,meshFor} from '../transfer/panel.mjs'
import {fresh,extendWorlds} from '../transfer/imported_launches.mjs'
import {intercepts} from '../transfer/intercepts.mjs'
import {RapierBackend} from '../../src/proposal.js'

const state=b=>{
  const q=b.rotation()
  return [...xyz(b.translation()),q.x,q.y,q.z,q.w,...xyz(b.linvel()),...xyz(b.angvel())]
}

export function simulate(a,settings,seconds,launch=false,correction=null){
  const {scene,assets,views}=a
  const prog=program(a.world,settings,false)
  const configured={...scene,gravity:prog.gravity,items:scene.items.map(o=>({...o}))}
  const [mass,friction,bounce]=prog.properties
  Object.assign(configured.items[0],{mass,friction,bounce})
  const forces=[]
  if(correction){
    configured.gravity=correction.gravity
    const moving=configured.items.filter(o=>o.dynamic)
    assert.equal(correction.rules.length,moving.length)
    for(const [i,rule] of correction.rules.entries()){
      const {mass,friction,bounce}=rule
      Object.assign(moving[i],{mass,friction,bounce})
      if(rule.bias.some(Boolean)||rule.right.some(row=>row.some(Boolean)))forces.push([i,moving[i].pos,rule])
    }
  }
  const sim=new Simulation(configured,assets,views)
  const handles=scene.items.map(x=>sim.bodies.get(x.id).handle)
  const index=new Map(),rules=sim.rules
  for(const [i,h] of handles.entries()){
    const b=sim.world.getRigidBody(h)
    if(b.isDynamic())b.collider(0).setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)
    index.set(b.collider(0).handle,i)
  }
  const snapshot=sim.world.takeSnapshot()
  sim.free()
  return (plan,full)=>{
    const world=R.World.restoreSnapshot(snapshot),events=new R.EventQueue(true)
    try{
      const bodies=handles.map(h=>world.getRigidBody(h)),actor=bodies[0]
      const moving=bodies.filter(b=>b.isDynamic()),motion=bindMotion(rules,bodies)
      const frames=[],contacts=[]
      const record=()=>frames.push(moving.map(b=>full?state(b):xyz(b.translation())))
      record()
      for(let tick=0;tick<seconds*120;tick++){
        for(const [at,...v] of plan)if(at===tick){
          if(launch)actor.setLinvel(v3(v),true)
          else actor.applyImpulse(v3(v),true)
        }
        if(prog.effects.length){
          const [x,y,z,u,v,w]=field(prog.effects,scene.items[0].pos,xyz(actor.translation()),xyz(actor.linvel()),xyz(actor.angvel()))
          const dt=world.timestep,k=actor.mass()*dt
          if(x||y||z)actor.applyImpulse({x:x*k,y:y*k,z:z*k},true)
          if(u||v||w)actor.applyTorqueImpulse({x:u*dt,y:v*dt,z:w*dt},true)
        }
        for(const [i,start,rule] of forces){
          const b=moving[i],dt=world.timestep,k=b.mass()*dt
          const [x,y,z,u,v,w]=decodedField(rule,start,xyz(b.translation()),xyz(b.linvel()),xyz(b.angvel()))
          if(x||y||z)b.applyImpulse({x:k*x,y:k*y,z:k*z},true)
          if(u||v||w)b.applyTorqueImpulse({x:u*dt,y:v*dt,z:w*dt},true)
        }
        motion?.(world.timestep)
        world.step(events)
        events.drainCollisionEvents((u,v,begin)=>{
          const x=index.get(u),y=index.get(v)
          assert(Number.isInteger(x)&&Number.isInteger(y))
          contacts.push([tick+1,Math.min(x,y),Math.max(x,y),+begin])
        })
        if((tick+1)%10===0)record()
      }
      return {frames,contacts}
    }finally{events.free();world.free()}
  }
}

function menu(seed){
  const rng=random(seed+'/action')
  const plan=i=>{
    const aim=(rng()-.5)*3.6
    const commands=[[0,2+4*rng(),i%3===0?1.4+1.7*rng():.5*rng(),aim]]
    if(i%2===1)commands.push([40+10*Math.floor(6*rng()),4*rng()-2,rng(),4*rng()-2])
    return commands
  }
  return Array.from({length:14},(_,i)=>plan(i))
}

function traces(a,settings,seconds,plans,launch=false){
  const run=simulate(a,settings,seconds,launch)
  const demos=plans.slice(0,2).map(p=>run(p,true))
  const tests=plans.slice(2).map(p=>run(p,false))
  assert.deepEqual(tests.at(-1),run(plans.at(-1),false))
  return {demos,tests}
}

async function procedural(job,emit){
  const a=await arena(job)
  await emit({geometry:a.geometry,world:a.world})
  for(const [start,laws] of job.starts.entries()){
    const seed=job.source+'/start/'+start,r=random(seed)
    const p=a.world.bodies[0].pos
    const actor=a.scene.items[0]
    actor.pos=[p[0]+.36*r()-.18,p[1]+.16*r(),p[2]+.6*r()-.3]
    actor.vel=[.5*r(),0,.6*r()-.3]
    const plans=menu(seed),seconds=job.seconds[start]
    for(const [cell,names] of Object.entries(laws)){
      const values=names.map(name=>{
        const [lo,hi]=ranges[name],rng=random(seed+'/'+name)
        return [lo+(hi-lo)*.14*rng(),hi-(hi-lo)*.14*rng()]
      })
      for(let side=0;side<2;side++){
        const settings=Object.fromEntries(names.map((name,i)=>[name,values[i][i===0?side:0]]))
        await emit({start,cell,side,plans,seconds,...traces(a,settings,seconds,plans)})
      }
    }
  }
}

// A separate transfer check on real, previously used meshes. Both signs use
// exactly the same action bank. Never pass motion sign or material IDs to a scorer.
async function external(job,emit){
  const worlds=load().filter(w=>w.split==='imported')
  await extendWorlds(worlds)
  const w=worlds[job.index],mesh=w.getMesh?await w.getMesh():await meshFor(w.id)
  const cases=fresh(w,mesh,'motion-inputs-v1').filter(t=>t.kind==='near')
  await emit({geometry:w.geometry,name:w.id})
  for(const start of [0,1]){
    const pair=cases.slice(2*start,2*start+2)
    const actions=pair.flatMap(t=>intercepts(t,0,6))
    for(const [side,t] of [pair[0],pair[1],pair[0]].entries()){
      const ball=(pos,vel,id)=>make('Ball',pos,{id,size:[.34,.34,.34],mass:1,vel,friction:t.friction,bounce:t.bounce})
      const items=[ball(t.start,[0,0,0],'0'),ball(t.target,t.velocity,'1'),
        make('Mesh',mesh.position,{id:'2',asset:'world',size:[1,1,1],dynamic:false,
          friction:t.friction,bounce:side===2?.99:t.bounce})]
      const scene={name:'Probe',items,gravity:t.gravity,floor:false,systems:emptySystems()}
      const a=pack(scene,new Map([['world',{...mesh,size:[1,1,1]}]]))
      const backend=new RapierBackend(scene,t.goal,t.params)
      const plans=[[0,0,0],[0,.25,0],...actions].map(u=>[[0,...backend.velocity(u)]])
      const {meshes,...world}=a.world
      await emit({start,cell:'external',side,world,plans,seconds:1,...traces(a,{},1,plans,true)})
    }
  }
}

await initPhysics()
if(import.meta.url===pathToFileURL(process.argv[1]).href)for(const job of JSON.parse(readFileSync(process.argv[2]))){
  const out=createWriteStream(job.path)
  const emit=async item=>{
    const line=JSON.stringify(item,(_,v)=>{
      if(typeof v==='number'&&!Number.isFinite(v))throw new Error('Nonfinite physical quantity')
      return v
    })
    if(!out.write(line+'\n'))await once(out,'drain')
  }
  await (job.engine==='imports'?external:procedural)(job,emit)
  out.end()
  await once(out,'finish')
  console.log(job.source)
}
