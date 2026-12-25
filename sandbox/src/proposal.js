// The solver stays in the sandbox. Only bounded numeric probe observations
// cross the local planning boundary. No meshes, filenames or snapshots leave it.
import {launches} from './branches.js'

const count=4096
const amplitude=.25
const times=[1,2,3]
const xyz=(path,i)=>Array.from(path.slice(i*3,i*3+3))
const distance=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]))
const finite=x=>Number.isFinite(x)&&Math.abs(x)<=1

export async function localProposals(packet,signal){
  const response=await fetch('/api/v2',{method:'POST',signal,
    headers:{'Content-Type':'application/json','X-Afterimage':'v2'},
    body:JSON.stringify({...packet,op:packet.launches?'scoreLaunches':'propose'})})
  const reply=await response.json()
  if(!response.ok||reply.error)throw Error(reply.error||'Local proposal service unavailable.')
  return reply
}

// One normalized launch (horizontal speed, heading, vertical speed). The
// simulated path still has three observation times, just like motor commands.
export class RapierBackend{
  constructor(scene,goal,p){
    this.scene=scene
    this.goal=goal
    this.p=p
    launches(p,scene.items[goal.actor].vel) // same physical limits as manual search
    if(!goal.rules.length||goal.rules.length>6||p.count<9||p.count>128)
      throw Error('Use 1–6 conditions and 16–128 trials for proposals.')
    this.axes=[p.max-p.min,p.spread,p.up-p.down].map((x,i)=>x?i:-1).filter(i=>i>=0)
    this.probes=1+2*this.axes.length
    this.limit=p.count-this.probes-1 // reserve the original separately
  }
  velocity(u){
    if(!Array.isArray(u)||u.length!==3||!u.every(finite))throw Error('Invalid normalized launch.')
    const p=this.p
    const speed=p.min+(p.max-p.min)*(.5+.5*u[0])
    const angle=(p.heading+p.spread*u[1])*Math.PI/180
    const y=p.down+(p.up-p.down)*(.5+.5*u[2])
    return [Math.cos(angle)*speed,y,Math.sin(angle)*speed]
  }
  probeActions(){
    const vectors=[[0,0,0]]
    for(const i of this.axes)for(const sign of [1,-1]){
      const u=[0,0,0]
      u[i]=sign*amplitude
      vectors.push(u)
    }
    return vectors.map((u,id)=>({id,vel:this.velocity(u)}))
  }
  observe(row){
    const {scene,goal,p}=this
    const points=times.map(t=>xyz(row.path,t*10*p.seconds))
    const origin=scene.items[goal.actor].pos
    const errors=goal.rules.map((r,i)=>{
      const target=scene.items[r.via??r.target??r.targets?.[0]]
      const test=row.score.tests[i]
      // Distances to the initial target steer proposals only. Exact moving
      // targets, impact order and deadlines are judged by Rapier on replay.
      let closest=Infinity,rise=0,cursor=0
      return points.map((point,j)=>{
        const end=(j+1)*10*p.seconds
        for(;cursor<=end;cursor++){
          const v=xyz(row.path,cursor)
          if(target)closest=Math.min(closest,distance(v,target.pos))
          rise=Math.max(rise,v[1]-origin[1])
        }
        if(j===2&&test.pass)return 0
        if(r.kind==='travel')return 2-Math.hypot(point[0]-origin[0],point[2]-origin[2])/r.value
        if(r.kind==='rise')return 2-rise/r.value
        if(r.kind==='near')return Math.max(0,distance(point,target.pos)-(r.edge?Math.max(...target.size)/2:0))/r.value
        if(r.kind==='avoid'||r.kind==='avoidAll')return test.pass?0:2
        const approach=target?closest/(1+closest):0
        return 1+approach+(j===2?test.loss:0)
      })
    })
    return {points,errors}
  }
  packet(rows){
    const p=this.p
    if(rows.length!==this.probes||rows.some((r,i)=>r.id!==i||r.path.length!==3*(30*p.seconds+1)))
      throw Error('Incomplete physics probes.')
    const [ref,...probes]=rows.map(r=>this.observe(r))
    const ranges=[(p.max-p.min)/2,p.spread*Math.PI/180,(p.up-p.down)/2]
    return {version:1,stages:1,count,limit:this.limit,seed:3181,amplitude,
      reference:ref.errors,equal:this.goal.rules.map(()=>false),
      basis:this.axes.map(i=>[0,1,2].map(j=>Number(i===j))),
      features:this.axes.map(i=>this.goal.rules.map(r=>[Math.asinh(ranges[i]),0,0,0,0,0,
        p.seconds,Number(!['near','travel'].includes(r.kind))])),
      samples:probes.map(({points,errors})=>({errors,
        delta:points.map((v,i)=>v.map((x,j)=>x-ref.points[i][j]))}))}
  }
  actions(reply){
    if(reply.version!==1||reply.verified!==false||reply.generated!==count||reply.probes!==this.probes||
       !Array.isArray(reply.commands)||!reply.commands.length||reply.commands.length>this.limit||
       reply.ids?.length!==reply.commands.length||new Set(reply.ids).size!==reply.ids.length||
       !reply.ids.every(i=>Number.isInteger(i)&&i>=0&&i<count))throw Error('Invalid proposal response.')
    const actions=[{id:0,vel:[...this.scene.items[this.goal.actor].vel]}]
    const seen=new Set([actions[0].vel.map(Math.fround).join('/')])
    for(const [i,stages] of reply.commands.entries()){
      if(!Array.isArray(stages)||stages.length!==1)throw Error('Expected a single launch.')
      const vel=this.velocity(stages[0]),key=vel.map(Math.fround).join('/')
      if(seen.has(key))continue
      seen.add(key)
      actions.push({id:actions.length,vel,proposal:reply.ids[i]})
    }
    if(actions.length===1)throw Error('No distinct launch within these limits.')
    return actions
  }
}
