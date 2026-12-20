// Build per-launch measurements from the real physics world. Direct hits come
// from collision events. Proximity helps steer misses but can never prove a hit.
const xyz=p=>[p.x,p.y,p.z]
const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y,a.z-b.z)
function up(q){
  return [2*(q.x*q.y-q.z*q.w),1-2*(q.x*q.x+q.z*q.z),2*(q.y*q.z+q.x*q.w)]
}
function tilt(a,b){
  // Rotate the initial world vertical into the final orientation.
  const v=up({...a,w:-a.w}),w=up({...b,w:-b.w})
  return Math.acos(Math.max(-1,Math.min(1,v.reduce((s,x,i)=>s+x*w[i],0))))*180/Math.PI
}
const short=x=>Number(x.toFixed(3))
const deficit=(value,needed)=>Math.max(0,1-value/needed)

export function measurements(frozen,world){
  const {rules}=frozen.goal
  const indices=new Set(rules.flatMap(r=>r.targets||[r.target]).filter(i=>i!=null))
  const bodies=new Map()
  for(const i of indices){
    const body=world.getCollider(frozen.colliders[i][0]).parent()
    bodies.set(i,{body,initial:body.translation(),rotation:body.rotation(),closest:Infinity})
  }
  const tracked=[...new Set([...rules.filter(r=>r.kind==='hit').map(r=>bodies.get(r.target)),...bodies.values()])].slice(0,24)
  return {
    sample(p){
      for(const x of tracked)x.closest=Math.min(x.closest,distance(p,x.body.translation()))
    },
    evaluate(row,last,relayTick){
      const hits=new Map(row.hits)
      const tests=rules.map(r=>{
        const x=bodies.get(r.target),tick=hits.get(r.target)
        if(r.kind==='hitAll'||r.kind==='avoidAll'){
          const n=r.targets.filter(i=>hits.has(i)).length
          const loss=r.kind==='hitAll'?1-n/r.targets.length:n/r.targets.length
          return {pass:loss===0,loss,detail:n+' hit'}
        }
        if(r.kind==='avoid')return {pass:!tick,loss:tick?1:0,detail:tick?'Hit at '+short(tick/120)+' s':'No contact'}
        if(r.kind==='hit'){
          if(r.via!=null){
            const first=hits.get(r.via)
            const pass=!tick&&first!=null&&relayTick!=null&&first<relayTick
            const detail=tick?'Direct hit':!first?'Missed relay':!relayTick?'Relay missed target':
              !pass?'Wrong order':short(first/120)+' s → '+short(relayTick/120)+' s'
            return {pass,loss:pass?0:(tick?2:!first?1:0)+x.closest/(1+x.closest),detail,first,relayTick}
          }
          const order=r.after==null||hits.get(r.after)<tick
          const onTime=r.deadline==null||tick/120<=r.deadline
          const pass=!!tick&&order&&onTime
          const loss=!tick?1+x.closest/(1+x.closest):!order?1:!onTime?1-r.deadline*120/tick:0
          return {pass,loss,detail:tick?(order?'':'Wrong order · ')+short(tick/120)+' s':'Missed'}
        }
        if(r.kind==='near'){
          const d=distance(last,x.body.translation())
          return {pass:d<=r.value,loss:Math.max(0,1-r.value/d),detail:short(d)+' m apart'}
        }
        if(r.kind==='on'){
          const actor=world.getRigidBody(frozen.handle)
          let support=false
          world.contactPair(x.body.collider(0),actor.collider(0),(m,flipped)=>{
            if(m.numSolverContacts()&&m.normal().y*(flipped?-1:1)>.5)support=true
          })
          const speed=Math.hypot(...xyz(actor.linvel()))
          const pass=support&&(!r.stop||speed<=.1)
          const d=distance(last,x.body.translation())
          return {pass,loss:pass?0:support?1-.1/speed:1+d/(1+d),
            detail:support?'Supported · '+short(speed)+' m/s':'No support at finish'}
        }
        if(r.kind==='travel'||r.kind==='rise'){
          const d=r.kind==='rise'?row.height:row.distance
          return {pass:d>=r.value,loss:deficit(d,r.value),detail:short(d)+' m'}
        }
        const values=r.targets.map(i=>{
          const b=bodies.get(i)
          return r.kind==='move'?distance(b.initial,b.body.translation()):tilt(b.rotation,b.body.rotation())
        }).sort((a,b)=>b-a)
        const n=values.filter(v=>v>=r.value).length
        const missing=values.slice(0,r.count).reduce((s,v)=>s+deficit(v,r.value),0)/r.count
        const near=Math.min(...r.targets.map(i=>bodies.get(i).closest))
        const pass=n>=r.count
        return {pass,loss:pass?0:missing+.2*(1-1/(1+near)),detail:r.type?n+' of '+values.length:short(values[0])+(r.kind==='move'?' m':'°')}
      })
      return {tests,pass:tests.every(t=>t.pass),passed:tests.filter(t=>t.pass).length,
        loss:tests.reduce((s,t)=>s+t.loss,0),finish:xyz(last)}
    }
  }
}
