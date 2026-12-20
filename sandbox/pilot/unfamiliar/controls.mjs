// Zero simulator calls. Compare identical rankings with and without initial target velocity.
function closest({state,actions,goal},motion){
  const [a,b]=state.bodies
  const vx=motion?b.vel[0]:0,vz=motion?b.vel[2]:0
  const deadline=goal.byTick??goal.atTick
  const ranked=actions.plans.map((plan,i)=>{
    let best=Infinity
    for(let tick=1;tick<=deadline;tick++){
      let dx=b.pos[0]-a.pos[0]+vx*tick/state.hz,dz=b.pos[2]-a.pos[2]+vz*tick/state.hz
      let ux=0,uz=0
      for(const {tick:start,impulse} of plan){
        const dt=Math.max(0,tick-start)/state.hz/a.mass
        dx-=impulse[0]*dt
        dz-=impulse[2]*dt
        if(dt>0){ux+=impulse[0]/a.mass;uz+=impulse[2]/a.mass}
      }
      if(goal.event==='inside'){
        // Approximate a single planar impact and coast to the deadline.
        const r=Math.hypot(dx,dz)
        best=Math.min(best,10+r)
        if(r>0&&r<=(a.size[0]+b.size[0])/2){
          const closing=Math.max(0,((ux-vx)*dx+(uz-vz)*dz)/r)
          const gain=closing*(1+b.bounce)*a.mass/(a.mass+b.mass)*(deadline-tick)/state.hz
          const x=b.pos[0]+vx*deadline/state.hz+dx/r*gain
          const z=b.pos[2]+vz*deadline/state.hz+dz/r*gain
          best=Math.hypot(goal.center[0]-x,goal.center[2]-z)
          break
        }
        continue
      }
      best=Math.min(best,dx*dx+dz*dz)
    }
    return {i,best}
  })
  return ranked.sort((a,b)=>a.best-b.best||a.i-b.i).map(r=>r.i)
}

export const blind=input=>closest(input,false)
export const motion=input=>closest(input,true)

