import R from '@dimforge/rapier3d-compat'
import { Simulation as RigidSimulation, v3 } from './physics.js'
import { validateSystems, motionRules, bindMotion } from './systems.js'
import { Vector3 } from 'three'

function aligned(j,a,b){
  const pivot=(body,p)=>new Vector3(...p).applyQuaternion(body.rotation()).add(body.translation())
  if(pivot(a,j.anchorA).distanceTo(pivot(b,j.anchorB))>.01)return false
  if(j.type==='spherical')return true
  const dir=body=>new Vector3(...j.axis).applyQuaternion(body.rotation())
  return dir(a).distanceTo(dir(b))<.01
}

export class Simulation extends RigidSimulation {
  constructor(scene,assets,views){
    validateSystems(scene)
    super(scene,assets,views)
    try{
      let spinning=false
      for(const item of scene.items)if(item.dynamic&&item.spin){
        this.bodies.get(item.id).setAngvel(v3(item.spin),true)
        spinning=true
      }
      if(spinning){this.frames.length=0;this.record()}
      for(const j of scene.systems?.joints??[]){
        const a=this.bodies.get(j.a),b=this.bodies.get(j.b)
        if(!aligned(j,a,b))throw Error('Joint out of alignment. Undo the transform or reconnect the bodies in World.')
        const data=j.type==='hinge'?
          R.JointData.revolute(v3(j.anchorA),v3(j.anchorB),v3(j.axis)):
          R.JointData.spherical(v3(j.anchorA),v3(j.anchorB))
        this.world.createImpulseJoint(data,a,b,true).setContactsEnabled(false)
      }
      this.rules=motionRules(scene)
      this.motion=bindMotion(this.rules,[...this.bodies.values()])
    }catch(e){this.free();throw e}
  }
  step(grab){
    if(!this.motion)return super.step(grab)
    this.frames.length=this.cursor+1
    const baseStep=(this.offset+this.cursor)*2
    for(let k=0;k<2;k++){
      if(grab){
        const b=this.bodies.get(grab.id)
        b.setLinvel(grab.target.clone().sub(b.translation()).multiplyScalar(16).clampLength(0,24),true)
        b.setAngvel({x:0,y:0,z:0},true)
      }
      this.motion(this.world.timestep,(baseStep+k)*this.world.timestep)
      this.world.step()
    }
    this.record()
  }
}
