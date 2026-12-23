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
          const axisName=a=>a===1?'Y':a===2?'Z':'X'
          const dirLabel=(d,a=0)=>d>0?'+'+axisName(a):d<0?'-'+axisName(a):'0'
          const firstAp=apById.get(r.apertures[0])
          const apAxis=firstAp?.axis??0
          const expDir=r.expectedDir??firstAp?.expectedDir??(apAxis===1?-1:1)
          const hitTick=r.boundKind==='hit'?hits.get(r.boundTarget):null
          const hitLabel=r.boundName||(r.boundTarget!=null?(names[r.boundTarget]||('#'+(r.boundTarget+1))):'target')
          const afterTick=r.afterTarget!=null?hits.get(r.afterTarget):null
          const afterLabel=r.afterName||(r.afterTarget!=null?(names[r.afterTarget]||('#'+(r.afterTarget+1))):null)
          // Check live aperture validity first — deleted/modified openings never pass!
          for(const apId of r.apertures){
            const ap=apById.get(apId)
            if(!ap||ap.valid===false){
              return {pass:false,loss:1,detail:ap?.invalidReason||'Opening geometry was deleted or modified — rebuild before verifying.'}
            }
          }
          if(r.afterTarget!=null&&afterTick==null){
            return {pass:false,loss:1,detail:'Must hit '+afterLabel+' before passing through '+r.label}
          }
          let lastExit=afterTick!=null?afterTick:-1,passedCount=0,failDetail=''
          const spans=[]
          for(const apId of r.apertures){
            const ap=apById.get(apId)
            const events=crossings.filter(c=>c.id===apId)
            // Require completed full-passage crossing in expectedDir, strictly AFTER any preceding "then" hit
            // (c.enterTick > afterTick) and previous aperture, and strictly BEFORE the qualifying hit (c.exitTick < hitTick)!
            const good=events.find(c=>
              c.complete&&c.inside&&c.dir===expDir&&c.enterTick>lastExit&&
              (hitTick==null||c.exitTick<hitTick)
            )
            if(good){
              lastExit=good.exitTick
              passedCount++
              spans.push(ap.name+' ('+dirLabel(good.dir,ap.axis??0)+', '+short(good.enterTick/120)+'–'+short(good.exitTick/120)+' s)')
            }else if(!failDetail){
              const earlyBeforeAfter=afterTick!=null&&events.find(c=>c.complete&&c.inside&&c.dir===expDir&&c.enterTick<=afterTick)
              const tiedHit=hitTick!=null&&events.find(c=>c.complete&&c.inside&&c.dir===expDir&&Math.abs(c.exitTick-hitTick)<1e-6)
              const lateHit=hitTick!=null&&events.find(c=>c.complete&&c.inside&&c.exitTick>=hitTick)
              const wrongDir=events.find(c=>c.complete&&c.inside&&c.dir!==expDir)
              const turned=events.find(c=>c.turnedBack)
              const over=events.find(c=>c.overTop&&(hitTick==null||c.tick<=hitTick))||events.find(c=>c.overTop)
              const miss=events[0]
              failDetail=earlyBeforeAfter
                ?ap.name+' crossed ('+dirLabel(earlyBeforeAfter.dir)+', '+short(earlyBeforeAfter.enterTick/120)+'–'+short(earlyBeforeAfter.exitTick/120)+' s) before '+afterLabel+' hit ('+short(afterTick/120)+' s)'
                :tiedHit
                  ?'Unresolved order: '+ap.name+' cleared at same tick as '+hitLabel+' hit ('+short(hitTick/120)+' s)'
                  :lateHit
                    ?ap.name+' crossed ('+dirLabel(lateHit.dir)+', '+short(lateHit.exitTick/120)+' s) after '+hitLabel+' hit ('+short(hitTick/120)+' s)'
                    :wrongDir
                      ?'Crossed '+ap.name+' in wrong direction ('+dirLabel(wrongDir.dir)+' at '+short(wrongDir.exitTick/120)+' s, expected '+dirLabel(expDir)+')'
                      :turned
                        ?'Entered '+ap.name+' at '+short(turned.enterTick/120)+' s but turned back without clearing far face'
                        :over
                          ?'Went over '+ap.name+' ('+dirLabel(over.dir)+', bottom '+over.yBottom+' m > '+ap.yMax+' m at '+short(over.tick/120)+' s)'
                          :miss
                            ?'Outside '+ap.name+' (y '+miss.yBottom+'–'+miss.yTop+' m, z '+miss.z+' m)'
                            :'Never crossed '+ap.name
            }
          }
          const pass=passedCount===r.apertures.length&&(r.boundKind!=='hit'||hitTick!=null)
          const prefix=afterTick!=null?'after '+afterLabel+' ('+short(afterTick/120)+' s) → ':''
          const suffix=hitTick!=null?' < hit '+short(hitTick/120)+' s':''
          return {
            pass,
            loss:pass?0:1-passedCount/r.apertures.length,
            detail:pass?(prefix+spans.join(' → ')+suffix):(failDetail||(r.boundKind==='hit'&&hitTick==null?'Target never hit':failDetail))
          }
        }
        if(r.kind==='avoidAperture'){
          const dirLabel=d=>d>0?'+X':d<0?'-X':'0'
          for(const apId of r.apertures){
            const ap=apById.get(apId)
            if(!ap||ap.valid===false){
              return {pass:false,loss:1,detail:ap?.invalidReason||'Opening geometry was deleted or modified — rebuild before verifying.'}
            }
          }
          const hitTick=r.boundKind==='hit'?hits.get(r.boundTarget):null
          const always=r.scope==='always'
          const relevant=crossings.filter(c=>r.apertures.includes(c.id))
          const violated=relevant.find(c=>(c.inside||c.enteredInside)&&(always||hitTick==null||c.enterTick<=hitTick))
          if(violated){
            const when=violated.complete?short(violated.exitTick/120)+' s':short(violated.enterTick/120)+' s'
            return {pass:false,loss:1,detail:(violated.complete?'Passed through ':'Entered ')+violated.name+' ('+dirLabel(violated.dir)+', '+when+')'+(always?'':' before target hit')}
          }
          const lateReturn=!always&&hitTick!=null?relevant.find(c=>(c.inside||c.enteredInside)&&c.enterTick>hitTick):null
          const bypass=relevant.find(c=>c.overTop&&(hitTick==null||c.tick<=hitTick))||relevant.find(c=>hitTick==null||c.tick<=hitTick)
          const note=lateReturn?'; later entered '+lateReturn.name+' at '+short(lateReturn.enterTick/120)+' s after hit':''
          const detail=bypass?.overTop
            ?'Bypassed over '+bypass.name+' ('+dirLabel(bypass.dir)+', '+short(bypass.tick/120)+' s, bottom '+bypass.yBottom+' m)'+(hitTick!=null?' < hit '+short(hitTick/120)+' s':'')+note
            :bypass
              ?'Bypassed '+bypass.name+' ('+dirLabel(bypass.dir)+', '+short(bypass.tick/120)+' s)'+note
              :'Did not enter opening'+note
          return {pass:true,loss:0,detail}
        }
        if(r.kind==='chain'){
          const e=chainEvents||{}
          const viaName=names[r.via]||('#'+(r.via+1))
          const tName=e.viaTargetIdx!=null?(names[e.viaTargetIdx]||('#'+(e.viaTargetIdx+1))):'target'
          const dName=e.directIdx!=null?(names[e.directIdx]||('#'+(e.directIdx+1))):'target'
          const noDirect=e.directHit===null||e.directHit===undefined
          const strictOrdered=e.actorToVia!=null&&e.viaToTarget!=null&&e.actorToVia<e.viaToTarget
          const tied=e.actorToVia!=null&&e.viaToTarget!=null&&e.actorToVia===e.viaToTarget
          const pass=noDirect&&strictOrdered
          const detail=!noDirect
            ?'Direct hit on '+dName+' at '+short(e.directHit/120)+' s'
            :e.actorToVia==null
              ?'Missed '+viaName
              :e.viaToTarget==null
                ?viaName+' missed target'
                :tied
                  ?'Unresolved order: simultaneous contacts at '+short(e.actorToVia/120)+' s ('+viaName+' and '+tName+' tied)'
                  :!strictOrdered
                    ?'Wrong contact order: '+viaName+' → '+tName+' ('+short(e.viaToTarget/120)+' s) before actor → '+viaName+' ('+short(e.actorToVia/120)+' s)'
                    :'Contact order: '+viaName+' ('+short(e.actorToVia/120)+' s) → '+tName+' ('+short(e.viaToTarget/120)+' s) · no direct hit'
          return {pass,loss:pass?0:!noDirect?2:e.actorToVia==null?1:tied?.75:.5,detail,unresolved:tied}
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
            const tied=first!=null&&relayTick!=null&&first===relayTick
            const onTime=r.deadline==null||(relayTick!=null&&relayTick/120<=r.deadline)
            const pass=!tick&&first!=null&&relayTick!=null&&first<relayTick&&onTime
            const detail=tick?'Direct hit':!first?'Missed relay':!relayTick?'Relay missed target':
              tied?'Unresolved order: simultaneous contacts at '+short(first/120)+' s':
              !(first<relayTick)?'Wrong order':!onTime?'Late · '+short(relayTick/120)+' s':
              short(first/120)+' s → '+short(relayTick/120)+' s'
            return {pass,loss:pass?0:(tick?2:!first?1:tied?.75:0)+x.closest/(1+x.closest),detail,first,relayTick,unresolved:tied}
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
        if(r.kind==='inside'){
          const {xMin,xMax,yMin,yMax,zMin,zMax}=r.bounds
          const dx=last.x<xMin?xMin-last.x:last.x>xMax?last.x-xMax:0
          const dy=last.y<yMin?yMin-last.y:last.y>yMax?last.y-yMax:0
          const dz=last.z<zMin?zMin-last.z:last.z>zMax?last.z-zMax:0
          const distOut=Math.hypot(dx,dy,dz)
          const actor=world.getRigidBody(frozen.handle)
          const speed=Math.hypot(...xyz(actor.linvel()))
          const inside=distOut===0
          const pass=inside&&(!r.stop||speed<=.25)
          return {
            pass,
            loss:pass?0:inside?1-.25/Math.max(.25,speed):distOut/(1+distOut)+.2,
            detail:inside?'Inside '+r.name+' · '+short(speed)+' m/s':short(distOut)+' m outside '+r.name,
          }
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
