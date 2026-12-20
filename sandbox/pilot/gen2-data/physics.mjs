import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import {Simulation} from '../../src/runtime.js'
import {xyz,v3} from '../../src/physics.js'
import {bindMotion} from '../../src/systems.js'
import {frames,fps,rates,ranges,heldOut,rng} from './design.mjs'

const intrinsic=['mass','friction','bounce','gravity']
const clip=(x,limit)=>Math.max(-limit,Math.min(limit,x))

// Return [linear acceleration, torque] for the driven body in SI units.
// Exactly this function supplies both the solver and the training probe targets.
export function field(effects,start,[x,y,z],[u,v,w],[a,b,c]){
  let fx=0,fy=0,fz=0,tx=0,ty=0,tz=0
  const dx=x-start[0],dz=z-start[2],speed=Math.hypot(u,v,w)
  for(const [key,k] of effects){
    switch(key){
      case 'wind':fz+=k;break
      case 'drag':fx-=k*u;fy-=k*v;fz-=k*w;break
      case 'tether':fx-=k*dx;fz-=k*dz;break
      case 'magnus':fx+=k*(b*w-c*v);fy+=k*(c*u-a*w);fz+=k*(a*v-b*u);break
      case 'quadraticDrag':fx-=k*speed*u;fy-=k*speed*v;fz-=k*speed*w;break
      case 'driveTorque':tz+=k;break
      case 'rail':fz-=k*z;break
      case 'belt':fx+=1.4*(k-u);break
      case 'softWall':fx-=k*Math.max(0,x+1.8);break
      case 'spinBrake':tx-=k*a;ty-=k*b;tz-=k*c;break
      case 'updraft':fy+=k*Math.exp(-.7*(x+1.7)**2);break
      case 'shear':fz+=k*y;break
      case 'fin':{
        const q=k*(u+w)/2
        fx-=q;fz-=q;break
      }
      case 'dryBrake':{
        const q=k/Math.max(.12,Math.hypot(u,w))
        fx-=q*u;fz-=q*w;break
      }
      case 'crossSpring':fz-=k*dx;fx-=k*dz;break
      case 'alignment':tx+=k*u/Math.max(.25,speed);tz+=k*w/Math.max(.25,speed);break
      case 'floorJet':fz+=k*Math.max(0,1-y/1.2);break
      case 'centrifugal':fx+=k*x;fz+=k*z;break
      case 'speedDragZ':fz-=k*Math.abs(w)*w;break
      case 'fallBrake':fy-=k*Math.min(v,0);break
      // Held out even from validation. No training program may use these.
      case 'vortex':fx-=k*w;fz+=k*u;break
      case 'buoyancy':{
        const wet=Math.max(0,Math.min(1,(.95-y)/.55))
        fx-=wet*u;fy+=wet*(k-1.4*v);fz-=wet*w;break
      }
      case 'magnet':{
        const q=k/(1+x*x+(.8-z)**2)**1.5
        fx-=x*q;fz+=(.8-z)*q;break
      }
      case 'governor':{
        const s=Math.hypot(u,w)
        if(s>k){const q=9*(k-s)/s;fx+=q*u;fz+=q*w}
        break
      }
      case 'bungee':{
        const l=Math.hypot(dx,dz)
        if(l>1.35){const q=k*(1-1.35/l);fx-=q*dx;fz-=q*dz}
        break
      }
      case 'speedLift':fy+=k*(u*u+w*w);break
      default:throw Error('No field for '+key)
    }
  }
  return [clip(fx,32),clip(fy,32),clip(fz,32),clip(tx,10),clip(ty,10),clip(tz,10)]
}

export function program(world,settings,training=true){
  const effects=[]
  const actor=world.bodies[0]
  assert(actor.dynamic)
  for(const [law,k] of Object.entries(settings)){
    assert(Object.hasOwn(ranges,law)&&Number.isFinite(k)&&k>=ranges[law][0]&&k<=ranges[law][1])
    if(training)assert(!heldOut.includes(law),'Held-out law in fitting split')
    if(!intrinsic.includes(law))effects.push([law,k])
  }
  return {effects,gravity:settings.gravity??world.gravity,
    properties:['mass','friction','bounce'].map(key=>settings[key]??actor[key])}
}

export function probes(world,source,slot){
  const r=rng(source+'/probe/'+slot)
  const sample=scale=>(2*r()-1)*scale
  return Array.from({length:frames},()=>[
    [world.bodies[0].pos[0]+3+sample(3.5),.7+sample(.65),sample(2)],
    [2+sample(4),sample(3),sample(3)],[sample(12),sample(12),sample(12)]])
}

export function simulate(arena,prog,flat=false){
  const {scene,assets,views}=arena
  const configured={...scene,gravity:prog.gravity,items:scene.items.map(o=>({...o}))}
  const [mass,friction,bounce]=prog.properties
  Object.assign(configured.items[0],{mass,friction,bounce})
  if(flat)Object.assign(configured.items.find(o=>o.kind==='Mesh'),
    {kind:'Box',asset:undefined,pos:[0,-.1,0],size:[40,.2,40]})
  const sim=new Simulation(configured,assets,views)
  const {rules}=sim
  const handles=[...sim.bodies.values()].map(b=>b.handle)
  const initial=sim.world.takeSnapshot()
  sim.free()
  const start=scene.items[0].pos
  return (plan,hz=120)=>{
    assert(rates.includes(hz))
    const world=R.World.restoreSnapshot(initial)
    try{
      world.timestep=1/hz
      const bodies=handles.map(h=>world.getRigidBody(h))
      const actor=bodies[0],moving=bodies.filter(b=>b.isDynamic()),motion=bindMotion(rules,bodies)
      const path=[]
      for(let f=0;f<frames;f++){
        for(const command of plan)if(command.frame===f)actor.applyImpulse(v3(command.impulse),true)
        for(let tick=0;tick<hz/fps;tick++){
          if(prog.effects.length){
            const [x,y,z,u,v,w]=field(prog.effects,start,xyz(actor.translation()),xyz(actor.linvel()),xyz(actor.angvel()))
            const m=actor.mass()*world.timestep
            if(x||y||z)actor.applyImpulse({x:m*x,y:m*y,z:m*z},true)
            if(u||v||w)actor.applyTorqueImpulse({x:u*world.timestep,y:v*world.timestep,z:w*world.timestep},true)
          }
          motion?.(world.timestep)
          world.step()
        }
        path.push(moving.map(b=>xyz(b.translation())))
      }
      return path
    }finally{world.free()}
  }
}
