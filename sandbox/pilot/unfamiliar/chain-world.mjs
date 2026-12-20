// Independent live validation for action-conditioned dynamic contact paths.
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import {CurrentArena,horizon,hz} from './physics.mjs'
import {rates,dist} from './delivery-v2/actions.mjs'
import {collider,xyz,v3} from '../../src/physics.js'

export class ChainWorld extends CurrentArena {
  constructor(mesh,rate,flatY){super(mesh,flatY,rate/hz)}
  simulate(bodies,plan,stop=horizon,follow=false,observe=null){
    const w=this.world,events=this.events,ids=new Map(),spawned=[]
    const paths=bodies.map(()=>null)
    paths[0]=[0]
    const times=[]
    let next=0,depth=0
    try{
      for(const [i,o] of bodies.entries()){
        const b=w.createRigidBody(R.RigidBodyDesc.dynamic().setTranslation(...o.pos)
          .setLinvel(...o.vel).setCcdEnabled(true).setAngularDamping(o.angularDamping))
        spawned.push(b)
        const c=w.createCollider(collider(o).setMass(o.mass).setFriction(o.friction)
          .setRestitution(o.bounce).setActiveEvents(R.ActiveEvents.COLLISION_EVENTS),b)
        ids.set(c.handle,i)
      }
      // Propagate first arrival once per substep. Simultaneous contacts cannot
      // create a chain by arbitrary callback order. A shortcut wins a tie.
      const hits=[]
      function record(a,b,began){
        if(!began)return
        const i=ids.get(a),j=ids.get(b)
        if(i===undefined||j===undefined)return
        if(paths[i]&&!paths[j])hits.push([i,j])
        if(paths[j]&&!paths[i])hits.push([j,i])
      }
      for(let t=0;t<stop;t++){
        if(plan[next]?.tick===t)spawned[0].applyImpulse(v3(plan[next++].impulse),true)
        for(let s=0;s<this.substeps;s++){
          w.step(events)
          hits.length=0
          events.drainCollisionEvents(record)
          if(hits.length>1)hits.sort(([a],[b])=>paths[a].length-paths[b].length||a-b)
          for(const [i,j] of hits)if(!paths[j]){
            paths[j]=[...paths[i],j]
            times[j]=(t*this.substeps+s+1)/this.substeps
            depth=Math.max(depth,paths[j].length-1)
          }
        }
        if(observe)observe(spawned.map(b=>xyz(b.translation())))
        if(follow&&paths[1]&&t+1>=times[1]+1)break
      }
      const pos=spawned.map(b=>xyz(b.translation()))
      assert(pos.every(p=>p.every(Number.isFinite)))
      const path=paths[1]??[]
      return {pos,end:pos[1],cueVelocity:xyz(spawned[0].linvel()),
        relay:follow?xyz(spawned[1].linvel()):null,depth,path,ticks:path.slice(1).map(i=>times[i])}
    }finally{
      for(const b of spawned.reverse())w.removeRigidBody(b)
    }
  }
}

export const arenas=mesh=>rates.map(r=>new ChainWorld(mesh,r))
export const samePath=(a,b)=>a.length===b.length&&a.every((v,i)=>v===b[i])
export function verifyPlan(worlds,bodies,plan,goal){
  const checks=[]
  for(const w of worlds){
    const {path,ticks,end}=w.simulate(bodies,plan)
    const error=dist(end,goal.center)
    checks.push({path,ticks,error,end})
    if(error>goal.radius||path.length<=goal.links||!samePath(path,checks[0].path))return {ok:false,checks}
  }
  // Remove each relay separately. A genuine chain must need all of them.
  let removals=0
  for(const id of checks[0].path.slice(1,-1)){
    const reduced=bodies.filter((_,i)=>i!==id)
    for(const w of worlds){
      removals++
      if(dist(w.simulate(reduced,plan).end,goal.center)<=goal.radius)return {ok:false,checks,removals}
    }
  }
  if(goal.requireMesh){
    const flatErrors=[]
    const floor=Math.min(...bodies.map(o=>o.pos[1]-o.size[0]/2))-.02
    for(const rate of rates){
      const flat=new ChainWorld({friction:.3,bounce:.28},rate,floor)
      try{
        const error=dist(flat.simulate(bodies,plan).end,goal.center)
        flatErrors.push(error)
        if(error<.22)return {ok:false,checks,removals,flatErrors}
      }finally{flat.free()}
    }
    return {ok:true,checks,removals,flatErrors}
  }
  return {ok:true,checks,removals}
}

