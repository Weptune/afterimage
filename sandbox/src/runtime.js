import { Simulation as RigidSimulation, v3 } from './physics.js'
import { validateSystems, motionRules, bindMotion } from './systems.js'
import { createJoint } from './effects.js'
import { Vector3 } from 'three'

function aligned(j,a,b){
  const pivot=(body,p)=>new Vector3(...p).applyQuaternion(body.rotation()).add(body.translation())
  const gap=pivot(a,j.anchorA).sub(pivot(b,j.anchorB))
  const dir=(body,v)=>new Vector3(...v).applyQuaternion(body.rotation())
  if(j.type==='slider')gap.projectOnPlane(dir(b,j.axisB??j.axis))
  if(gap.length()>.01)return false
  if(j.type==='spherical'||j.type==='fixed')return true
  return dir(a,j.axis).distanceTo(dir(b,j.axisB??j.axis))<.01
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
      for(const j of scene.systems?.joints??[]){
        const a=this.bodies.get(j.a),b=this.bodies.get(j.b)
        if(!aligned(j,a,b))throw Error('Joint out of alignment. Undo the transform or reconnect the bodies in World.')
        createJoint(this.world,j,a,b,scene.systems.triggers)
      }
      for(const l of scene.systems?.links??[])if(l.type==='rope'){
        const end=(body,p)=>new Vector3(...p).applyQuaternion(body.rotation()).add(body.translation())
        if(end(this.bodies.get(l.a),l.anchorA).distanceTo(end(this.bodies.get(l.b),l.anchorB))>l.length+.02)
          throw Error('“'+(l.name??'A rope')+'” is shorter than the gap between its ends. Undo the move or remove the rope.')
      }
      this.compiled=motionRules(scene)
      this.motion=bindMotion(this.compiled,[...this.bodies.values()])
      if(spinning||this.motion?.effects){this.frames.length=0;this.record()}
    }catch(e){this.free();throw e}
  }
  // Rules for a frozen copy. After play has started they carry ropes already
  // broken, triggers already pressed and the clock.
  get rules(){
    const effects=this.motion?.effects
    if(!effects||this.offset+this.cursor===0)return this.compiled
    return {...this.compiled,start:effects.capture()}
  }
  record(){
    const dropped=this.offset
    super.record()
    const effects=this.motion?.effects
    if(!effects)return
    if(this.offset>dropped)this.states?.shift()
    // One entry per recorded frame, kept in step with the pose history.
    this.states??=[]
    this.states.length=this.cursor
    this.states[this.cursor]=effects.capture()
  }
  seek(n){
    const effects=this.motion?.effects
    if(effects)effects.restore(this.states[n])
    super.seek(n)
  }
  sync(views){
    super.sync(views)
    const state=this.motion?.effects?.state
    if(state)for(const id of this.bodies.keys())views.get(id).userData.broken=new Set(Object.keys(state.broken))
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
    this.motion.effects?.rest()
    this.record()
  }
}
