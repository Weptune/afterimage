import R from '@dimforge/rapier3d-compat'
import {parseGoal} from '../src/language.js'
import {xyz,v3} from '../src/physics.js'

// Second replay from the identical Rapier snapshot. Record both moving balls'
// events, rather than inferring a bank from the final target contact.
export function trace(data,frozen,vel,expected=null){
  const {scene,p,family,gate}=data
  const world=R.World.restoreSnapshot(frozen.bytes),events=new R.EventQueue(true)
  try{
    const index=new Map(frozen.colliders)
    const bodies=frozen.dynamic.map(([,h])=>world.getRigidBody(h))
    const [cue,relay]=bodies
    for(const body of [cue,relay])body.collider(0).setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)
    cue.setLinvel(v3(vel),true)
    const contacts=[],motion=[[],[]]
    let cross=null
    const route=family==='shutters'?relay:cue
    let prev=route.translation()
    for(let k=0;k<=p.seconds*120;k++){
      if(k){
        world.step(events)
        events.drainCollisionEvents((a,b,began)=>{
          if(!began||!index.has(a)||!index.has(b))return
          const i=index.get(a),j=index.get(b)
          contacts.push([Math.min(i,j),Math.max(i,j),k])
        })
        const point=route.translation()
        if(gate&&!cross&&prev.x<gate.x&&point.x>=gate.x){
          const t=(gate.x-prev.x)/(point.x-prev.x)
          const height=prev.y+t*(point.y-prev.y),z=prev.z+t*(point.z-prev.z)
          if(family==='shutters'){
            const left=bodies[2].translation().z+4,right=bodies[3].translation().z-4
            cross={tick:k,through:z>left&&z<right,clearance:Math.min(z-left,right-z)}
          }else cross={tick:k,through:height>gate.lo&&height<gate.hi,clearance:Math.min(height-gate.lo,gate.hi-height)}
        }
        prev=point
      }
      motion[0].push(cue.linvel().z)
      motion[1].push(relay.linvel().z)
      if(expected&&k%2===0){
        let i=k/2*bodies.length*7
        for(const b of bodies){
          const q=b.rotation()
          for(const x of [...xyz(b.translation()),q.x,q.y,q.z,q.w])
            if(Math.fround(x)!==expected.poses[i++])throw Error('Pose mismatch '+data.seed+' at '+k)
        }
      }
    }
    const at=(a,b)=>contacts.find(([i,j])=>i===Math.min(a,b)&&j===Math.max(a,b))?.[2]??Infinity
    const reversed=(body,k)=>{
      const v=motion[body===0?0:1]
      return Number.isFinite(k)&&v[Math.max(0,k-3)]*v[Math.min(v.length-1,k+3)]<-.01
    }
    const transfer=at(0,2),target=at(2,1)
    const relayGoal=transfer<target&&Number.isFinite(target)&&!Number.isFinite(at(0,1))
    let start,pass
    if(family==='bankFirst'){
      const bank=at(0,4)
      start=bank<transfer&&reversed(0,bank)&&at(0,3)>transfer
      pass=start&&relayGoal&&at(2,3)>target
    }else if(family==='relayFirst'){
      const bank=at(2,4)
      start=Number.isFinite(transfer)
      pass=relayGoal&&transfer<bank&&bank<target&&reversed(2,bank)&&at(2,3)>target
    }else if(family==='aperture'){
      start=!!cross?.through&&cross.tick<transfer&&Math.min(at(0,3),at(0,4))>transfer
      pass=start&&relayGoal
    }else if(family==='shutters'){
      start=Number.isFinite(transfer)
      pass=relayGoal&&!!cross?.through&&transfer<cross.tick&&cross.tick<target&&
        Math.min(at(0,3),at(0,4),at(2,3),at(2,4))>target
    }else if(data.second){
      const bank=at(0,4)
      start=bank<at(0,5)&&reversed(0,bank)
      pass=start&&Number.isFinite(at(0,5))&&!Number.isFinite(at(0,3))&&!Number.isFinite(transfer)&&
        !Number.isFinite(at(0,1))&&!Number.isFinite(target)&&Math.hypot(...xyz(relay.linvel()))<.03
    }else{
      start=Number.isFinite(transfer)
      pass=relayGoal
    }
    const evidence={pass:!!pass,start:!!start,transfer:Number.isFinite(transfer),contacts,cross}
    if(data.second&&pass){
      // Carry angular velocities, sleeping bodies, contacts and solver state.
      const next=structuredClone(scene)
      for(const [i,h] of frozen.dynamic){
        const body=world.getRigidBody(h)
        next.items[i].pos=xyz(body.translation())
        next.items[i].vel=xyz(body.linvel())
      }
      const goal=parseGoal(data.second.prompt,next,0)
      const snapshot={...frozen,goal,bytes:world.takeSnapshot(),initial:next.items.map(o=>o.pos)}
      evidence.next={seed:data.seed,family,p:data.second.p,scene:next,goal,start:snapshot}
    }
    return evidence
  }finally{events.free();world.free()}
}
