// All inputs are known before the last five checks. No native calls,
// additional probes, simulated candidate traces or fitted parameters here.
import {selectGuided} from '../../src/guided-proposals.js'

export const strategies=['score','command','outcome','fusedCommand','fusedOutcome']
export const sources=['intercept','generator','diversity']
export const descending=values=>values.map((_,i)=>i).sort((i,j)=>values[j]-values[i]||i-j)
const sq=(a,b)=>(a[0]-b[0])**2+(a[1]-b[1])**2+(a[2]-b[2])**2
const norm=v=>Math.sqrt(v[0]**2+v[1]**2+v[2]**2)
const clip=x=>Math.max(-1,Math.min(1,x))

// Use the longest undisturbed target track, observed during the first 18
// checks. Extrapolate only when *every* prefix launch made contact.
function targetTrack(prefix){
  const r=prefix.reduce((best,r)=>(r.tick??121)>(best.tick??121)?r:best)
  const n=r.tick?Math.floor((r.tick-1)/4):30
  const path=r.targetPath.slice()
  for(let j=n+1;j<=30;j++)for(let a=0;a<3;a++){
    const i=3*j+a
    path[i]=path[i-3]+(n?path[i-3]-path[i-6]:0)
  }
  return path
}

export function estimates(t,prefix,actions){
  if(prefix.length!==18||prefix.some(r=>r.pass||r.targetPath?.length!==93))throw Error('Expected 18 observed misses')
  const target=targetTrack(prefix)
  return actions.map(({vel})=>{
    // Local trajectory interpolation in velocity space. Before surface contact,
    // correct the observed launch by delta velocity times elapsed seconds.
    // Dampen extrapolation after contact. Also keep the free-flight estimate
    // since nearby launches can encounter entirely different obstacles.
    const near=prefix.map(r=>({r,d:sq(r.vel,vel)})).sort((a,b)=>a.d-b.d).slice(0,3)
    const weights=near.map(({d})=>1/(.04+d)**2)
    const sum=weights.reduce((a,b)=>a+b)
    let closest=Infinity,freeClosest=Infinity,when=0,miss,end,freeEnd
    for(let j=1;j<=30;j++){
      const dt=j/30, offset=3*j
      const p=[0,0,0],free=[0,0,0]
      for(let a=0;a<3;a++){
        const i=offset+a
        free[a]=t.start[a]+vel[a]*dt-(a===1?.5*t.gravity*dt*(dt+1/120):0)-target[i]
        for(let k=0;k<near.length;k++){
          const r=near[k].r, before=Math.min(dt,(r.surface??120)/120)
          const adjusted=r.path[i]+(vel[a]-r.vel[a])*(before+.35*(dt-before))
          p[a]+=weights[k]/sum*(adjusted-target[i])
        }
      }
      const gap=norm(p)
      if(gap<closest){closest=gap;when=dt;miss=p}
      freeClosest=Math.min(freeClosest,norm(free))
      if(j===30){end=p;freeEnd=free}
    }
    // Near depends on final separation. Hit and push both require contact.
    // These proxies do not claim to solve post-impact momentum transfer.
    const nearGoal=t.kind==='near'
    const distance=nearGoal?norm(end):closest
    const ballistic=nearGoal?norm(freeEnd):freeClosest
    const risk=.5*distance+.5*ballistic
    const vector=[...miss.map(x=>clip(x/.68)),2*when-1,...end.map(x=>clip(x/1.3))]
    return {vector,distance,ballistic,risk,when}
  })
}

function ranks(values){
  const ranks=[]
  descending(values).forEach((i,k)=>{ranks[i]=k+1})
  return ranks
}

export function select(t,prefix,bank,reply,method,details=null){
  if(!strategies.includes(method)||bank.actions.length!==96||reply.scores.length!==96)throw Error('Invalid selector inputs')
  if(method==='command')return selectGuided(bank,5,reply)
  if(method==='score')return descending(reply.scores).slice(0,5).map((i,k)=>({...bank.actions[i],id:k+19}))
  const predicted=estimates(t,prefix,bank.actions)
  const net=ranks(reply.scores),physics=ranks(predicted.map(p=>-p.risk))
  const fused=net.map((rank,i)=>1/(6+rank)+1/(6+physics[i]))
  if(details)Object.assign(details,{predicted,net,physics,fused:ranks(fused)})
  const ranking=method.startsWith('fused')?{...reply,scores:fused}:reply
  if(method==='fusedCommand')return selectGuided(bank,5,ranking)
  return selectGuided(bank,5,ranking,predicted.map(p=>p.vector))
}

export function indices(bank,actions){
  return actions.map(a=>{
    const i=bank.actions.findIndex(r=>r.vel===a.vel)
    if(i<0)throw Error('Selector returned a different command')
    return i
  })
}
