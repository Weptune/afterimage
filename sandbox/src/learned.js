import model from './shot-model.json' with {type:'json'}
import {planner} from './planner.js'
import {shotFrame} from './shot-features.js'
import {sceneShots} from './scene-shots.js'

export function eligible(scene,goal,seconds){
  if(!goal||seconds<2||scene.items[goal.actor].kind!=='Ball'||!scene.floor||scene.gravity<=0)return false
  const hits=goal.rules.filter(r=>r.kind==='hit')
  return hits.length===1&&!hits[0].deadline&&goal.rules.length<=2&&
    goal.rules.every(r=>['hit','avoid'].includes(r.kind)&&!scene.items[r.target].dynamic)
}

const sigmoid=x=>1/(1+Math.exp(-x))
// Use fixed float64 workspaces for the synchronous, contact-only batch.
// Accumulate in the same order as forecast() and skip the unused pose head.
function contactScorer(avoid){
  const input=new Float64Array(32),hidden=new Float64Array(64),latent=new Float64Array(64)
  function dense(x,y,layer){
    const {w,b}=layer
    for(let i=0,j=0;i<y.length;i++){
      let s=b[i]
      for(let k=0;k<x.length;k++)s+=x[k]*w[j++]
      y[i]=Math.max(0,s)
    }
  }
  return f=>{
    for(let i=0;i<32;i++)input[i]=Math.max(-5,Math.min(5,(f.input[i]-model.mean[i])/model.scale[i]))
    dense(input,hidden,model.layers[0])
    dense(hidden,latent,model.layers[1])
    const {w,b}=model.layers[2]
    let h=b[0],a=b[1]
    for(let i=0;i<64;i++){
      h+=latent[i]*w[i]
      a+=latent[i]*w[64+i]
    }
    return sigmoid(h)*(avoid?1-sigmoid(a):1)
  }
}
export function forecast(features){
  let x=features.input.map((v,i)=>Math.max(-5,Math.min(5,(v-model.mean[i])/model.scale[i])))
  for(const {w,b} of model.layers){
    const out=[]
    let j=0
    for(let i=0;i<b.length;i++){
      let sum=b[i]
      for(let k=0;k<x.length;k++)sum+=x[k]*w[j++]
      out.push(b.length===26?sum:Math.max(0,sum))
    }
    x=out
  }
  return {hit:sigmoid(x[0]),barrier:sigmoid(x[1]),path:x.slice(2).map((v,i)=>v*model.trajectory[i])}
}

// The predicted contact scores only prioritize the first round. All goal
// checks, paths, refinements and exports use actual Rapier results.
export function shortlist(scene,goal,p,method='learned',first=false){
  // Reserve up to three first-round slots for paths the direct rankers
  // cannot see. Keep the same fallback bank, simulation cap and refinement.
  if(method==='scene'||method==='sceneHybrid'){
    const direct=shortlist(scene,goal,p,method==='scene'?'geometry':'hybrid',first)
    const paths=sceneShots(scene,goal,p)
    if(!paths.length)return direct
    const proposals=paths.map(x=>x.vel)
    for(const vel of direct){
      if(!proposals.some(v=>v.every((x,i)=>Math.fround(x)===Math.fround(vel[i]))))proposals.push(vel)
    }
    return proposals.slice(0,Math.ceil(p.count/2)-1)
  }
  const frame=shotFrame(scene,goal)
  const n=Math.max(128,Math.min(512,p.count*2))
  const bank=planner(scene,goal,{...p,count:n*2})(0,[]).slice(1)
  const avoid=goal.rules.some(r=>r.kind==='avoid')
  const neural=method==='learned'||method==='hybrid'?contactScorer(avoid):null
  const candidates=bank.map(({vel})=>{
    const f=frame.features(vel)
    const score=method==='learned'?neural(f):
      (f.clearance<=0?1:Math.exp(-f.clearance))*(f.blocked?.01:1)
    return {vel,score:first?score:score-.003*Math.hypot(...vel),f}
  }).sort((a,b)=>b.score-a.score)
  if(method==='hybrid'){
    // Only run the MLP on the most plausible direct shots. Alternate rankings
    // so a wrong neural forecast doesn't monopolize the remaining attempts.
    const top=candidates.slice(0,16)
    for(const c of top)c.prob=neural(c.f)
    top.sort((a,b)=>b.prob-a.prob)
    const merged=new Set()
    for(let i=0;i<top.length;i++){merged.add(top[i]);merged.add(candidates[i])}
    candidates.splice(0,top.length,...merged)
  }
  const proposals=[],needed=Math.ceil(p.count/2)-1
  for(const gap of first?[0]:[1,.25,0]){
    for(const {vel} of candidates){
      if(proposals.some(v=>Math.hypot(v[0]-vel[0],v[1]-vel[1],v[2]-vel[2])<=gap))continue
      proposals.push(vel)
      if(proposals.length===needed)return proposals
    }
  }
  return proposals
}
