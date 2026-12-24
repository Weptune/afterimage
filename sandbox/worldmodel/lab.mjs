// Shared helpers: build a world in Rapier, step it, read coarse states.
import R from '@dimforge/rapier3d-compat'
import {initPhysics,v3} from '../src/physics.js'
import {Simulation} from '../src/runtime.js'
import {createView} from '../src/world.js'
import {freeze,simulate} from '../src/branches.js'
import {bindMotion} from '../src/systems.js'

export {simulate,R}
export const ready=initPhysics()
export function freezeWorld(world,actor,goal=null){
  const views=new Map(world.items.map(o=>[o.id,createView(o,new Map())]))
  const sim=new Simulation(world,new Map(),views)
  try{
    const f=freeze(sim,world,actor)
    f.goal=goal
    return f
  }finally{sim.free()}
}
// A Rapier world whose state can be read and written every coarse step.
export class Truth{
  constructor(frozen){
    this.frozen=frozen
    this.world=R.World.restoreSnapshot(frozen.bytes)
    this.bodies=frozen.colliders.map(([h])=>this.world.getCollider(h).parent())
    this.motion=frozen.rules&&bindMotion(frozen.rules,this.bodies)
    this.tick=0
  }
  launch(vel){this.world.getRigidBody(this.frozen.handle).setLinvel(v3(vel),true)}
  step(ticks=4){
    for(let k=0;k<ticks;k++){
      this.motion?.(this.world.timestep,this.tick*this.world.timestep)
      this.world.step()
      this.tick++
    }
  }
  read(out=new Float64Array(13*this.bodies.length)){
    let i=0
    for(const b of this.bodies){
      const p=b.translation(),q=b.rotation(),v=b.linvel(),w=b.angvel()
      out[i]=p.x;out[i+1]=p.y;out[i+2]=p.z;out[i+3]=q.x;out[i+4]=q.y;out[i+5]=q.z;out[i+6]=q.w
      out[i+7]=v.x;out[i+8]=v.y;out[i+9]=v.z;out[i+10]=w.x;out[i+11]=w.y;out[i+12]=w.z
      i+=13
    }
    return out
  }
  write(s,tick){
    let i=0
    for(const b of this.bodies){
      if(b.isDynamic()){
        b.setTranslation({x:s[i],y:s[i+1],z:s[i+2]},true)
        b.setRotation({x:s[i+3],y:s[i+4],z:s[i+5],w:s[i+6]},true)
        b.setLinvel({x:s[i+7],y:s[i+8],z:s[i+9]},true)
        b.setAngvel({x:s[i+10],y:s[i+11],z:s[i+12]},true)
      }
      i+=13
    }
    this.tick=tick
  }
  free(){this.world.free()}
}
