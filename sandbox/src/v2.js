import * as T from 'three'
import {Simulation} from './runtime.js'
import {rad,xyz,v3} from './physics.js'
import {emptySystems} from './systems.js'

export const steps=90
const pose=i=>new T.Quaternion().setFromEuler(new T.Euler(...i.rot.map(v=>v*rad),'XYZ'))
const moving=w=>w.items.filter(x=>x.dynamic)

// Neural input only. Rapier always uses the unmodified editor colliders.
function surfaces(world,assets,actor){
  const out=[]
  if(world.floor){
    // Sample the top locally so the 1 km collider cannot drown out imported meshes.
    for(let i=-6;i<6;i++)for(let j=-4;j<4;j++)
      out.push([actor.pos[0]+i+.5,0,actor.pos[2]+j+.5,0,1,0,1,.65,0])
  }
  const meshes=world.items.filter(i=>i.asset&&!i.box)
  const limit=512-out.length
  const a=new T.Vector3(),b=a.clone(),c=a.clone(),normal=a.clone()
  for(const [idx,i] of meshes.entries()){
    const asset=assets.get(i.asset)
    const mat=new T.Matrix4().compose(new T.Vector3(...i.pos),pose(i),
      new T.Vector3(...i.size).divide(new T.Vector3(...asset.size)))
    const n=asset.indices.length/3
    const budget=Math.floor((idx+1)*limit/meshes.length)-Math.floor(idx*limit/meshes.length)
    const vertex=(v,k)=>v.fromArray(asset.vertices,3*asset.indices[k]).applyMatrix4(mat)
    for(let k=0;k<Math.min(n,budget);k++){
      const off=3*Math.floor((k+.5)*n/Math.min(n,budget))
      vertex(a,off);vertex(b,off+1);vertex(c,off+2)
      normal.crossVectors(b.sub(a),c.sub(a))
      const area=normal.length()/2
      if(area>1e-10)out.push([...a.addScaledVector(b,1/3).addScaledVector(c,1/3).toArray(),
        ...normal.normalize().toArray(),area,i.friction,i.bounce])
    }
  }
  if(!out.length)out.push(Array(9).fill(0))
  return out
}

export function features(world,assets,actor){
  const sys=world.systems??emptySystems()
  if(world.items.length+sys.fields.length+Number(world.floor)>160)
    throw Error('V2 supports 160 objects, fields and floor nodes in total. Simplify the world to compare.')
  const nodes=world.items.map(o=>{
    const kind=({Ball:0,Box:1,Domino:1,Cylinder:2,Cone:2,Ramp:1,Mesh:3})[o.box?'Box':o.kind]
    if(kind===undefined)throw Error('Unknown shape for V2.')
    const r=o.rot.map(v=>v*rad)
    return [...[0,1,2,3,4].map(k=>Number(k===kind)),Number(o.dynamic),...o.pos,...o.size,
      ...r.map(Math.sin),...r.map(Math.cos),...o.vel,...(o.spin??[0,0,0]),Math.log(o.mass),o.friction,o.bounce,world.gravity/10]
  })
  if(world.floor)nodes.push([0,0,0,1,0,0,actor.pos[0],-.1,actor.pos[2],12,.2,8,0,0,0,1,1,1,0,0,0,0,0,0,0,.65,0,world.gravity/10])
  for(const f of sys.fields)nodes.push([0,0,0,0,1,Number(f.enabled),...f.center,...f.size,...Array(6).fill(0),
    ...f.acceleration,...Array(6).fill(0),world.gravity/10])
  const ids=new Map(world.items.map((i,j)=>[i.id,j]))
  const edges=new Map()
  function edge(a,b){
    const key=JSON.stringify([a,b])
    if(!edges.has(key))edges.set(key,[ids.get(a),ids.get(b),Array(16).fill(0)])
    return edges.get(key)[2]
  }
  for(const j of sys.joints)for(const [a,b,x,y] of [[j.a,j.b,j.anchorA,j.anchorB],[j.b,j.a,j.anchorB,j.anchorA]]){
    const e=edge(a,b)
    if(e[0]||e[1])throw Error('V2 accepts one joint per body pair.')
    e.splice(0,11,Number(j.type==='hinge'),Number(j.type==='spherical'),...x,...y,...(j.axis??[0,0,0]))
  }
  for(const c of sys.agents)edge(c.body,c.target).splice(11,5,1,...[0,1,2].map(k=>Number(c.axis===k)),c.limit/10)
  return {nodes,edges:[...edges.values()],surface:surfaces(world,assets,actor),gravity:world.gravity}
}

export function field(rule,start,p,v,w){
  const x=[1,...p.map(a=>a/4),...p.map((a,i)=>(a-start[i])/4),...v.map(a=>a/6),...w.map(a=>a/20),Math.hypot(...v)/6]
  const dot=(a,b)=>{let s=0;for(let j=0;j<a.length;j++)s+=a[j]*b[j];return s}
  const h=rule.left.map(r=>Math.tanh(dot(r,x)))
  return rule.right.map((r,i)=>T.MathUtils.clamp(rule.bias[i]+dot(r,h),i<3?-32:-10,i<3?32:10))
}

// No playback state is borrowed from the viewport. Every branch starts afresh.
export function rollout(world,assets,actor,plan,{program,effect='none'}={}){
  const items=moving(world)
  const views=new Map(world.items.map(i=>[i.id,{quaternion:pose(i)}]))
  let scene=world
  if(program){
    let j=0
    if(program.rules.length!==items.length)throw Error('Inconsistent V2 body count.')
    scene={...world,gravity:program.gravity,items:world.items.map(i=>{
      if(!i.dynamic)return i
      const {mass,friction,bounce}=program.rules[j++]
      return {...i,mass,friction,bounce}
    })}
  }
  const sim=new Simulation(scene,assets,views)
  try{
    const bodies=items.map(i=>sim.bodies.get(i.id))
    const driven=sim.bodies.get(actor.id)
    const motion=sim.motion
    if(program||effect!=='none')sim.motion=dt=>{
      if(program)for(const [i,body] of bodies.entries()){
        const [x,y,z,u,v,w]=field(program.rules[i],items[i].pos,xyz(body.translation()),xyz(body.linvel()),xyz(body.angvel()))
        const m=dt*body.mass()
        if(x||y||z)body.applyImpulse({x:x*m,y:y*m,z:z*m},true)
        if(u||v||w)body.applyTorqueImpulse({x:u*dt,y:v*dt,z:w*dt},true)
      }
      if(effect==='wind')driven.applyImpulse({x:0,y:0,z:2.4*dt*driven.mass()},true)
      if(effect==='drag'){
        const f=-1.2*dt*driven.mass()
        driven.applyImpulse(v3(xyz(driven.linvel()).map(v=>v*f)),true)
      }
      motion?.(dt)
    }
    const trajectory=[]
    for(let k=0;k<steps;k++){
      for(const cmd of plan)if(k===5*cmd.frame)bodies[cmd.body].applyImpulse(v3(cmd.impulse),true)
      sim.step()
      if((k+1)%5===0)trajectory.push(bodies.map(b=>xyz(b.translation())))
    }
    if(sim.frames.some(frame=>!frame.every(Number.isFinite)))throw Error('Unstable simulation. Reduce the impulse or simplify this world.')
    const offset=13*world.items.indexOf(actor)
    const path=sim.frames.map(f=>new T.Vector3().fromArray(f,offset))
    return {frames:sim.frames,path,trajectory}
  }finally{sim.free()}
}

export async function infer(payload,signal){
  if(location.protocol!=='http:'||!['localhost','127.0.0.1'].includes(location.hostname))
    throw Error('Open the local server for V2. Run npm start in the sandbox folder and visit http://127.0.0.1:4176.')
  const res=await fetch('/api/v2',{signal,method:'POST',headers:{'Content-Type':'application/json','X-Afterimage':'v2'},
    body:JSON.stringify(payload)})
  if(res.status===404)throw Error('Restart the local sandbox server to enable V2.')
  const result=await res.json()
  if(!res.ok||result.error)throw Error(result.error||'Could not reach V2.')
  return result
}
