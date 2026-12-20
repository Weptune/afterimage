import {actions,frames,dist,validatePaths,demo,fps} from './protocol.mjs'

export const mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null
const endpoint=path=>path.at(-1)[0]
const indexMin=a=>a.indexOf(Math.min(...a))
const peak=(a,b)=>Math.max(...a.map((frame,i)=>dist(frame[0],b[i][0])))
const diff=(a,b)=>a.map((x,i)=>x-b[i])
const midpoint=(a,b)=>a.map((x,i)=>(x+b[i])/2)
const distances=(paths,goal)=>paths.map(path=>dist(endpoint(path),goal))

// Choose a shared goal using ONLY simulator outputs. A plan is a win if
// it lands inside the same ball at all three rates. Every other plan must
// miss at every rate in both twins. Disjoint wins rule out blind success.
export function certificate(twins,eligible){
  if(!eligible)return null
  const ends=twins.map(t=>t.paths[0].map(endpoint))
  let best=null
  for(const a of ends[0])for(const b of ends[1]){
    const center=midpoint(a,b)
    const sets=twins.map(t=>t.paths.map(paths=>distances(paths,center)))
    for(const radius of [.2,.35,.5]){
      const wins=sets.map(runs=>actions.map((_,i)=>runs.every(r=>r[i]<=radius-.02)?i:-1).filter(i=>i>=0))
      if(!wins.every(w=>w.length)||wins[0].some(i=>wins[1].includes(i)))continue
      const margins=sets.flatMap((runs,s)=>runs.flatMap(r=>r.map((d,i)=>wins[s].includes(i)?radius-d:d-radius)))
      const margin=Math.min(...margins)
      if(margin>=.02&&(!best||margin>best.margin))best={center,radius,wins,margin}
    }
  }
  return best
}

export function audit(twins){
  const demoGap=peak(twins[0].trajectory,twins[1].trajectory)
  const query=actions.map((_,a)=>{
    const spread=Math.max(...twins.flatMap(t=>t.paths.slice(1).map(row=>dist(endpoint(row[a]),endpoint(t.paths[0][a])))))
    const gap=Math.min(...twins[0].paths.map((r,i)=>dist(endpoint(r[a]),endpoint(twins[1].paths[i][a]))))
    const floorGap=Math.max(...twins.map(t=>peak(t.paths[0][a],t.plane[a])))
    return {spread,gap,floorGap,robust:spread<=.1,informative:demoGap>=.05&&spread<=.1&&gap>=.2}
  })
  return {demoGap,query,goal:certificate(twins,demoGap>=.05)}
}

export function score(twins,checks,pred){
  const n=twins[0].trajectory[0].length
  if(!Array.isArray(pred)||pred.length!==2)throw Error('Expected two predictions')
  for(const paths of pred)validatePaths(paths,n)
  const ade=[],fde=[],stable=[],other=[],delta=[],right=[],late=[],correct=[]
  const decision=[]
  for(let side=0;side<2;side++){
    const ref=twins[side].paths[0]
    for(const [a,path] of pred[side].entries()){
      const actual=ref[a],err=dist(endpoint(path),endpoint(actual))
      fde.push(err)
      if(checks.query[a].robust)stable.push(err)
      if(actions[a].length>1)late.push(err)
      path.forEach((frame,t)=>{
        ade.push(dist(frame[0],actual[t][0]))
        for(let j=1;j<n;j++)other.push(dist(frame[j],actual[t][j]))
      })
    }
    if(checks.goal){
      const {center,wins}=checks.goal
      const choice=indexMin(distances(pred[side],center))
      decision.push(choice)
      correct.push(Number(wins[side].includes(choice)))
    }
  }
  for(const [a,q] of checks.query.entries())if(q.informative){
    const truth=twins.map(t=>endpoint(t.paths[0][a])),p=pred.map(paths=>endpoint(paths[a]))
    const gap=diff(...truth),forecast=diff(...p)
    delta.push(dist(forecast,gap))
    right.push(Number(forecast.reduce((v,x,i)=>v+x*gap[i],0)>0))
  }
  return {ade:mean(ade),fde:mean(fde),stableFde:mean(stable),twoImpulseFde:mean(late),
    secondaryAde:mean(other),deltaError:mean(delta),direction:mean(right),
    top1:mean(correct),both:decision.length?Number(correct.every(Boolean)):null}
}

// A weak context-free kinematic control and two frozen, non-learning clip controls.
function offset(plan,t){
  return [0,1,2].map(i=>plan.reduce((s,a)=>s+a.impulse[i]*Math.max(0,t-a.frame)/fps,0))
}
export function baseline(input,kind){
  const bodies=input.world.bodies.filter(o=>o.dynamic)
  return input.actions.map(plan=>Array.from({length:frames},(_,i)=>{
    const u=offset(plan,i+1),v=offset(demo,i+1)
    return bodies.map((o,j)=>o.pos.map((x,k)=>{
      if(kind==='kinematic')return x+o.vel[k]*(i+1)/fps+(j?0:u[k]/o.mass)
      const p=input.calibration.trajectory[i][j][k]
      if(kind==='copy')return p
      if(kind==='adjust')return p+(j?0:(u[k]-v[k])/o.mass)
      throw Error('Unknown control')
    }))
  }))
}
