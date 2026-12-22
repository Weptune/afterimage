import {planner} from './planner.js'

const signature=vel=>vel.map(Math.fround).join('/')
const clamp=x=>Math.max(-1,Math.min(1,x))

// Preserve the guided first round. The original is separate from the seven
// measurement launches and every probe is eligible for selection and replay.
export function guidedStart(backend){
  const {scene,goal,p}=backend
  const plan=planner(scene,goal,p,[],96)
  const first=plan(0,[])
  const probes=backend.probeActions().map((a,i)=>({...a,id:first.length+i}))
  const limit=p.count-first.length-probes.length
  if(limit<1)throw Error('Increase the budget for guided scoring.')
  return {first,probes,limit,bank(rows){
    const seen=new Set(rows.map(r=>signature(r.vel)))
    const actions=plan(1,rows).filter(a=>{
      const key=signature(a.vel)
      if(seen.has(key))return false
      seen.add(key)
      return true
    }).map((a,i)=>({vel:a.vel,id:first.length+probes.length+i}))
    const range=(v,lo,hi)=>hi===lo?0:clamp(2*(v-lo)/(hi-lo)-1)
    const launches=actions.map(({vel:[x,y,z]})=>{
      const delta=(Math.atan2(z,x)*180/Math.PI-p.heading+540)%360-180
      return [range(Math.hypot(x,z),p.min,p.max),p.spread?clamp(delta/p.spread):0,range(y,p.down,p.up)]
    })
    return {actions,launches}
  }}
}

export function scorePacket(backend,probes,bank){
  const samples=probes.map((row,id)=>({...row,id}))
  return {...backend.packet(samples),launches:bank.launches}
}

// Identical distance bonus for physical ordering, the initial linear response
// and frozen neural scoring. Keep the original velocities at full precision.
export function selectGuided(bank,limit,reply=null,outcomes=null){
  const {actions,launches}=bank,n=actions.length
  if(outcomes&&(outcomes.length!==n||!outcomes[0]?.length||
     outcomes.some(v=>v.length!==outcomes[0].length||!v.every(Number.isFinite))))throw Error('Invalid outcome coordinates.')
  if(reply&&(reply.version!==1||reply.verified!==false||!Array.isArray(reply.scores)||
     reply.scores.length!==n||!reply.scores.every(Number.isFinite)))throw Error('Invalid guided ranking.')
  const order=actions.map((_,i)=>i)
  if(reply)order.sort((a,b)=>reply.scores[b]-reply.scores[a]||a-b)
  const distance=actions.map(()=>Infinity)
  const selected=[]
  while(selected.length<Math.min(limit,n)){
    let best=-Infinity,index=-1
    for(const [rank,i] of order.entries()){
      const utility=1-rank/Math.max(1,n-1)+.8*Math.min(distance[i],.5)
      if(utility>best){best=utility;index=i}
    }
    selected.push({...actions[index],id:actions[0].id+selected.length})
    distance[index]=-Infinity
    const coordinates=outcomes??launches
    const u=coordinates[index]
    for(const [i,v] of coordinates.entries()){
      let squared=0
      for(let j=0;j<u.length;j++)squared+=(v[j]-u[j])**2
      distance[i]=Math.min(distance[i],squared/u.length)
    }
  }
  return selected
}
