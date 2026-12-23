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
    evaluate(row,last,relayTick,crossings=[],chainEvents=null){
      const hits=new Map(row.hits)
      const names=frozen.names??[]
      const apById=new Map((frozen.apertures??[]).map(a=>[a.id,a]))
      const tests=rules.map(r=>{
        const x=bodies.get(r.target),tick=hits.get(r.target)
        if(r.kind==='through'){
          let lastTick=-1,passedCount=0,failDetail=''
          const times=[]
          for(const apId of r.apertures){
            const ap=apById.get(apId)
            const events=crossings.filter(c=>c.id===apId)
            const good=events.find(c=>c.inside&&c.tick>lastTick)
            if(good){
              lastTick=good.tick
              passedCount++
              times.push(ap?.name+': '+short(good.tick/120)+' s')
            }else if(!failDetail){
              const over=events.find(c=>c.overTop)
              const miss=events[0]
              failDetail=over
                ?'Went over '+(ap?.name||apId)+' (bottom '+over.yBottom+' m > '+ap?.yMax+' m)'
                :miss
                  ?'Outside '+(ap?.name||apId)+' (y '+miss.yBottom+'–'+miss.yTop+' m, z '+miss.z+' m)'
                  :'Never crossed '+(ap?.name||apId)
            }
          }
          const pass=passedCount===r.apertures.length
          return {pass,loss:pass?0:1-passedCount/r.apertures.length,detail:pass?times.join(' → '):failDetail}
        }
        if(r.kind==='avoidAperture'){
          const entered=crossings.find(c=>r.apertures.includes(c.id)&&c.inside)
          if(entered){
            return {pass:false,loss:1,detail:'Passed through '+entered.name+' at '+short(entered.tick/120)+' s'}
          }
          const bypass=crossings.find(c=>r.apertures.includes(c.id))
          const detail=bypass?.overTop
            ?'Bypassed over '+bypass.name+' at '+short(bypass.tick/120)+' s (bottom '+bypass.yBottom+' m)'
            :bypass
              ?'Bypassed '+bypass.name+' at '+short(bypass.tick/120)+' s'
              :'Did not enter opening'
          return {pass:true,loss:0,detail}
        }
        if(r.kind==='chain'){
          const e=chainEvents||{}
          const viaName=names[r.via]||('#'+(r.via+1))
          const tName=e.viaTargetIdx!=null?(names[e.viaTargetIdx]||('#'+(e.viaTargetIdx+1))):'target'
          const dName=e.directIdx!=null?(names[e.directIdx]||('#'+(e.directIdx+1))):'target'
          const noDirect=e.directHit===null||e.directHit===undefined
          const ordered=e.actorToVia!=null&&e.viaToTarget!=null&&e.actorToVia<=e.viaToTarget
          const pass=noDirect&&ordered
          const detail=!noDirect
            ?'Direct hit on '+dName+' at '+short(e.directHit/120)+' s'
            :e.actorToVia==null
              ?'Missed '+viaName
              :e.viaToTarget==null
                ?viaName+' missed target'
                :!ordered
                  ?'Wrong contact order'
                  :viaName+' ('+short(e.actorToVia/120)+' s) → '+tName+' ('+short(e.viaToTarget/120)+' s) · no direct hit'
          return {pass,loss:pass?0:!noDirect?2:e.actorToVia==null?1:.5,detail}
        }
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
