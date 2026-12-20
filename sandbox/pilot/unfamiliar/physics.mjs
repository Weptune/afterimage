import R from '@dimforge/rapier3d-compat'
import { Vector3 } from 'three'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { unpack, place } from '../../src/import.js'
import { collider, configurePhysics, xyz, v3 } from '../../src/physics.js'

globalThis.ProgressEvent ??= class { constructor(type,data){ Object.assign(this,data,{type}) } }
export const sources=JSON.parse(readFileSync(new URL('sources.json',import.meta.url)))
export const root=new URL('../../test-output/unfamiliar/',import.meta.url)
export const hash=(...items)=>items.reduce((h,item)=>h.update(item),createHash('sha256')).digest('hex')
export const hz=120, horizon=144, radius=.17, speed=2.5
const slots=[0,36,72]
const commands=slots.flatMap(tick=>Array.from({length:6},(_,i)=>{
  const angle=i*Math.PI/3
  return {tick,impulse:[speed*Math.cos(angle),0,speed*Math.sin(angle)]}
}))
export const plans=[[],...commands.map(c=>[c]),
  ...commands.flatMap(a=>commands.filter(b=>b.tick>a.tick).map(b=>[a,b]))]
export const shortCount=1+commands.length

export async function loadMesh(source){
  const name=source.id+(source.url.endsWith('.obj')?'.obj':'.gltf')
  const data=readFileSync(new URL('assets/'+name,root))
  if(hash(data)!==source.sha256.geometry_file)throw Error('Invalid cache for '+name)
  return importGeometry([new File([data],name)])
}

export async function importGeometry(files){
  const scene=await unpack(files,false)
  const parts=place(scene,'world','fit',new Vector3())
  if(parts.length!==1)throw Error('Expected one baked world')
  const [{item,asset}]=parts
  const vertices=asset.vertices.slice()
  for(let i=0;i<vertices.length;i++)vertices[i]*=item.size[i%3]/asset.size[i%3]
  return {vertices,indices:asset.indices,position:item.pos,friction:.3,bounce:.28}
}

export function observation(mesh,bodies,goal={event:'touch',objects:[0,1],byTick:horizon}){
  return {state:{mesh,bodies,gravity:[0,-9.81,0],floor:false,hz},
    goal,
    actions:{body:0,maxCommands:2,plans}}
}

export function ball(pos,vel=[0,0,0]){
  return {kind:'Ball',pos,vel,size:[2*radius,2*radius,2*radius],mass:1,friction:.18,bounce:.28,
    rotation:[0,0,0,1],angularVelocity:[0,0,0],angularDamping:.08}
}

// The v1 certificate generator deliberately retains its original solver and
// scoring rule. Use CurrentArena for new experiments and user-supplied files.
export class Arena {
  constructor(mesh,flatY,substeps=1){
    this.substeps=substeps
    this.world=new R.World({x:0,y:-9.81,z:0})
    this.world.timestep=1/(hz*substeps)
    this.world.numSolverIterations=8
    if(mesh){
      const shape=flatY===undefined?
        R.ColliderDesc.trimesh(mesh.vertices,mesh.indices).setTranslation(...mesh.position):
        R.ColliderDesc.cuboid(100,.1,100).setTranslation(0,flatY-.1,0)
      this.world.createCollider(shape.setFriction(mesh.friction).setRestitution(mesh.bounce))
      this.world.updateSceneQueries()
    }
  }
  ground(x,z,y=11,length=12){
    const ray=new R.Ray({x,y,z},{x:0,y:-1,z:0})
    const hit=this.world.castRayAndGetNormal(ray,length,false,R.QueryFilterFlags.EXCLUDE_DYNAMIC)
    return hit&&Math.abs(hit.normal.y)>.65?y-hit.toi:null
  }
  clear(pos){
    return !this.world.intersectionWithShape(v3(pos),{x:0,y:0,z:0,w:1},
      new R.Ball(radius+.01),R.QueryFilterFlags.EXCLUDE_DYNAMIC)
  }
  run(bodies,plan,full=false,observe){
    const w=this.world
    const spawned=bodies.map(o=>{
      const b=w.createRigidBody(R.RigidBodyDesc.dynamic().setTranslation(...o.pos)
        .setLinvel(...o.vel).setCcdEnabled(true).setAngularDamping(o.angularDamping))
      const shape=collider(o).setMass(o.mass).setFriction(o.friction).setRestitution(o.bounce)
      if(this.events)shape.setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)
      w.createCollider(shape,b)
      return b
    })
    const [cue,target]=spawned
    try{
      let next=0,hit=0,sampledHit=0
      const events=this.events
      const first=events&&cue.collider(0).handle,second=events&&target.collider(0).handle
      let tick=0
      function contact(a,b,began){
        if(began&&((a===first&&b===second)||(a===second&&b===first)))hit ||= tick
      }
      for(let t=0;t<horizon;t++){
        if(plan[next]?.tick===t)cue.applyImpulse(v3(plan[next++].impulse),true)
        tick=t+1
        for(let step=0;step<this.substeps;step++){
          w.step(events)
          if(events)events.drainCollisionEvents(contact)
        }
        const a=cue.translation(),b=target.translation()
        if(observe)observe(xyz(a),xyz(b))
        // Tick-end sphere intersection avoids speculative collision events.
        const d2=(a.x-b.x)**2+(a.y-b.y)**2+(a.z-b.z)**2
        if(!Number.isFinite(d2))throw Error('Invalid physics state')
        if(!sampledHit&&d2<=(2*radius)**2)sampledHit=tick
        if(!events)hit=sampledHit
        if(hit&&!full)return hit
      }
      return full?{hit,sampledHit,end:xyz(target.translation()),cueEnd:xyz(cue.translation())}:0
    }finally{
      for(const b of spawned.reverse())w.removeRigidBody(b)
    }
  }
  free(){this.events?.free();this.world.free()}
}

export class CurrentArena extends Arena {
  constructor(mesh,flatY,substeps=1){
    super(mesh,flatY,substeps)
    configurePhysics(this.world,hz*substeps)
    this.events=new R.EventQueue(true)
  }
}

