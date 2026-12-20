// The model supplies a small state-dependent program once per clip. The
// integrator never calls a GPU synchronously inside its contact loop.
import R from '@dimforge/rapier3d-compat'
import {createInterface} from 'node:readline'
import {pathToFileURL} from 'node:url'
import {make} from '../../src/world.js'
import {initPhysics,v3,xyz} from '../../src/physics.js'
import {Simulation} from '../../src/runtime.js'
import {bindMotion} from '../../src/systems.js'
import {pack} from '../diverse/arenas.mjs'

const valid=(c,msg)=>{if(!c)throw Error(msg)}
const vec=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(Number.isFinite)
const clamp=(v,m)=>Math.max(-m,Math.min(m,v))
const dot=(a,b)=>{
  let y=0
  for(let i=0;i<a.length;i++)y+=a[i]*b[i]
  return y
}

export function restore(w){
  valid(w.meshes&&w.systems&&!w.floor,'Expected a rigid diverse-v1 scene')
  const assets=new Map(Object.entries(w.meshes).map(([key,a])=>[key,{
    size:a.size,vertices:Float32Array.from(a.vertices),indices:Uint32Array.from(a.indices)
  }]))
  const items=w.bodies.map((o,i)=>make(o.kind,o.pos,{...o,id:o.asset?'ground':String(i),color:o.asset?null:'#cccccc'}))
  return pack({name:'Gen2',items,systems:w.systems,gravity:w.gravity,floor:w.floor},assets)
}

export function field(rule,start,p,v,w){
  const inputs=[1,...p.map(x=>x/4),...p.map((x,i)=>(x-start[i])/4),
    ...v.map(x=>x/6),...w.map(x=>x/20),Math.hypot(...v)/6]
  const hidden=rule.left.map(row=>Math.tanh(dot(row,inputs)))
  return rule.right.map((row,i)=>clamp(rule.bias[i]+dot(row,hidden),i<3?32:10))
}

function check(rule){
  valid(rule.mass>0&&Number.isFinite(rule.mass)&&[rule.friction,rule.bounce].every(x=>x>=0&&x<=1&&Number.isFinite(x)),'Invalid physical parameters')
  valid(vec(rule.bias,6)&&rule.left.length===16&&rule.left.every(r=>vec(r,14))&&
    rule.right.length===6&&rule.right.every(r=>vec(r,16)),'Invalid field')
}

export function compile(arena,program=null){
  const initial=arena.scene.items.filter(o=>o.dynamic)
  let scene=arena.scene
  const forces=[]
  if(program){
    valid(Number.isFinite(program.gravity)&&Math.abs(program.gravity)<=100&&program.rules.length===initial.length,'Invalid program')
    let j=0
    scene={...scene,gravity:program.gravity,items:scene.items.map(o=>{
      if(!o.dynamic)return o
      const rule=program.rules[j++]
      check(rule)
      if(rule.bias.some(Boolean)||rule.right.some(row=>row.some(Boolean)))forces.push([j-1,o.pos,rule])
      return {...o,mass:rule.mass,friction:rule.friction,bounce:rule.bounce}
    })}
  }
  // Rebuild colliders once so Rapier derives the inertia tensor from shape
  // and inferred mass. Each alternative starts from an identical snapshot.
  const sim=new Simulation(scene,arena.assets,arena.views)
  const handles=[...sim.bodies.values()].map(b=>b.handle)
  const snapshot=sim.world.takeSnapshot(),rules=sim.rules
  sim.free()
  return function simulate(plan,{frames=18,fps=12,hz=120}={}){
    valid([120,240,480].includes(hz)&&Number.isSafeInteger(fps)&&fps>0&&120%fps===0&&Number.isSafeInteger(frames)&&frames>0,'Bad clock')
    const commands=new Map()
    for(const cmd of plan){
      const tick=cmd.tick??(cmd.frame*120/fps)
      valid(Number.isInteger(tick)&&tick>=0&&tick<frames*120/fps&&vec(cmd.impulse,3)&&
        Number.isInteger(cmd.body??0)&&initial[cmd.body??0]&&((cmd.tick===undefined)!==(cmd.frame===undefined)),'Invalid command')
      const key=tick*(hz/120)
      if(!commands.has(key))commands.set(key,[])
      commands.get(key).push(cmd)
    }
    const world=R.World.restoreSnapshot(snapshot)
    try{
      world.timestep=1/hz
      const bodies=handles.map(h=>world.getRigidBody(h))
      const moving=bodies.filter(b=>b.isDynamic()),motion=bindMotion(rules,bodies),path=[]
      for(let t=0;t<frames*hz/fps;t++){
        for(const a of commands.get(t)??[])moving[a.body??0].applyImpulse(v3(a.impulse),true)
        for(const [i,start,rule] of forces){
          const b=moving[i],dt=world.timestep
          const [x,y,z,u,v,w]=field(rule,start,xyz(b.translation()),xyz(b.linvel()),xyz(b.angvel()))
          const m=b.mass()*dt
          if(x||y||z)b.applyImpulse({x:x*m,y:y*m,z:z*m},true)
          if(u||v||w)b.applyTorqueImpulse({x:u*dt,y:v*dt,z:w*dt},true)
        }
        motion?.(world.timestep)
        world.step()
        if((t+1)%(hz/fps)===0)path.push(moving.map(b=>{
          const position=xyz(b.translation())
          valid(vec(position,3),'Divergent state')
          return position
        }))
      }
      return path
    }finally{world.free()}
  }
}

async function serve(){
  await initPhysics()
  let arena,nominal
  for await(const line of createInterface({input:process.stdin})){
    try{
      const q=JSON.parse(line)
      if(q.world){
        arena=restore(q.world)
        nominal=compile(arena)
      }
      if(q.probe){
        const {rule,start,p,v,w}=q.probe
        check(rule)
        console.log(JSON.stringify({values:field(rule,start,p,v,w)}))
        continue
      }
      const run=q.program?compile(arena,q.program):nominal
      const paths=(q.actions??[]).map(plan=>run(plan,q))
      console.log(JSON.stringify({paths}))
    }catch(e){console.log(JSON.stringify({error:e.message}))}
  }
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href)await serve()
