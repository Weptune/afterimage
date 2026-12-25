// Build per-launch measurements from the real physics world. Direct hits come
// from collision events. Proximity helps steer misses but can never prove a hit.
import { Quaternion, Vector3 } from 'three'
import { gap, touching } from './physics.js'
import { effectsOf } from './effects.js'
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
function quatAngleDeg(a,b){
  const dot=Math.abs(a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w)
  return 2*Math.acos(Math.min(1,dot))*180/Math.PI
}
function orientedHalfY(kind,size,q){
  if(!size)return .5
  if(kind==='Ball')return size[0]/2
  const {x,y,z,w}=q
  const r10=Math.abs(2*(x*y+w*z)),r11=Math.abs(1-2*(x*x+z*z)),r12=Math.abs(2*(y*z-w*x))
  return r10*(size[0]/2)+r11*(size[1]/2)+r12*(size[2]/2)
}
const short=x=>Number(x.toFixed(3))
const deficit=(value,needed)=>Math.max(0,1-value/needed)

export function measurements(frozen,world){
  const {rules}=frozen.goal
  const effects=effectsOf(frozen.rules)
  const indices=new Set(rules.flatMap(r=>[
    ...(r.targets||[]),
    ...(r.subjects||[]),
    ...(Array.isArray(r.causedBy)?r.causedBy:[]),
    ...(Array.isArray(r.sequence)?r.sequence:[]),
    r.target,
    r.subject,
    r.support,
    r.by,
    typeof r.surface==='number'?r.surface:null,
    r.via,
    r.after,
  ]).filter(i=>i!=null))
  const bodies=new Map()
  for(const i of indices){
    const body=world.getCollider(frozen.colliders[i][0]).parent()
    bodies.set(i,{body,initial:body.translation(),rotation:body.rotation(),closest:Infinity})
  }
  const actorBody=world.getRigidBody(frozen.handle)
  const crossGapStates=new Map()
  const afterEventStates=new Map()
  const stepFns=[]
  for(const r of rules){
    if(r.kind==='crossGap'){
      const subjIdx=r.subject!=null?r.subject:frozen.source
      const subjBody=r.subject!=null?bodies.get(r.subject).body:actorBody
      const ax=r.axis??0
      const gapMin=Math.min(r.gapMin,r.gapMax),gapMax=Math.max(r.gapMin,r.gapMax)
      const dir=r.dir??1,groundY=r.groundY??0
      const kind=frozen.kinds?.[subjIdx]??frozen.actorKind??'Ball'
      const size=frozen.sizes?.[subjIdx]??(frozen.actorHalf?frozen.actorHalf.map(v=>v*2):[1,1,1])
      const st={touchedGround:false,touchTick:null,reachedFarTick:null,maxProgress:-Infinity,minBottomInGap:Infinity}
      crossGapStates.set(r,st)
      stepFns.push(tick=>{
        const p=subjBody.translation(),q=subjBody.rotation()
        const coord=ax===2?p.z:p.x
        const hy=orientedHalfY(kind,size,q)
        const bottomY=p.y-hy
        const progress=dir>=0?(coord-gapMin):(gapMax-coord)
        if(progress>st.maxProgress)st.maxProgress=progress
        if(coord>gapMin+.03&&coord<gapMax-.03){
          if(bottomY<st.minBottomInGap)st.minBottomInGap=bottomY
          let hitGround=bottomY<=groundY+.045
          if(!hitGround&&frozen.floorCollider!=null&&Math.abs(groundY)<=.05){
            touching(world,frozen.floorCollider,subjBody,m=>{
              if(m.numSolverContacts())hitGround=true
            })
          }
          if(hitGround&&!st.touchedGround){st.touchedGround=true;st.touchTick=tick}
        }
        if(st.reachedFarTick==null&&(dir>=0?coord>=gapMax:coord<=gapMin)){
          st.reachedFarTick=tick
        }
      })
    }else if(r.kind==='stays'){
      const st={dropped:null,why:''}
      afterEventStates.set(r,st)
      stepFns.push(tick=>{
        if(st.dropped!=null||tick/120>r.seconds)return
        for(const i of r.subjects){
          const b=bodies.get(i),p=b.body.translation(),lean=tilt(b.rotation,b.body.rotation())
          const fell=b.initial.y-p.y>r.drop
          if(!fell&&lean<=r.lean)continue
          st.dropped=tick/120
          st.why=(frozen.names?.[i]??'#'+(i+1))+(fell?' dropped':' tipped')
          return
        }
      })
    }else if(r.kind==='triggered'&&r.zone){
      const st={gap:Infinity}
      afterEventStates.set(r,st)
      stepFns.push(()=>{
        for(const b of r.by!=null?[bodies.get(r.by).body]:[actorBody]){
          const p=xyz(b.translation())
          st.gap=Math.min(st.gap,Math.hypot(...p.map((v,k)=>Math.max(0,Math.abs(v-r.zone.center[k])-r.zone.size[k]/2))))
        }
      })
    }else if(r.kind==='floats'||r.kind==='sinks'){
      // A floating body bobs, so one instant says little. Keep the last second.
      const st={rows:[]}
      afterEventStates.set(r,st)
      stepFns.push(tick=>{
        st.rows.push([tick,effects?.wet[r.subject]??0,effects?.lift[r.subject]??0,Math.abs(bodies.get(r.subject).body.linvel().y)])
        while(st.rows[0][0]<tick-120)st.rows.shift()
      })
    }else if(r.kind==='afterEvent'){
      const subj=bodies.get(r.subject)
      const st={eventTick:null,maxVal:0}
      afterEventStates.set(r,st)
      stepFns.push(tick=>{
        const val=r.event==='opens'
          ?quatAngleDeg(subj.rotation,subj.body.rotation())
          :r.event==='tilts'
            ?tilt(subj.rotation,subj.body.rotation())
            :distance(subj.initial,subj.body.translation())
        if(val>st.maxVal)st.maxVal=val
        if(st.eventTick==null&&val>=r.threshold)st.eventTick=tick
      })
    }
  }
  const tracked=[...new Set([...rules.filter(r=>r.kind==='hit').map(r=>bodies.get(r.target)),...bodies.values()])].slice(0,24)
  return {
    step:stepFns.length?tick=>{for(const fn of stepFns)fn(tick)}:null,
    sample(p){
      for(const x of tracked)x.closest=Math.min(x.closest,distance(p,x.body.translation()))
    },
    evaluate(row,last,relayTick,crossings=[],chainEvents=null,pairContacts=null){
      const hits=new Map(row.hits)
      const names=frozen.names??[]
      const apById=new Map((frozen.apertures??[]).map(a=>[a.id,a]))
      const pairKey=(a,b)=>a<b?a+':'+b:b+':'+a
      const checkCausalSequence=(seq,noSkip=true)=>{
        if(!Array.isArray(seq)||seq.length<2)return {pass:true,loss:0,detail:''}
        const pc=pairContacts||new Map()
        const nameOf=i=>names[i]||('#'+(i+1))
        const linkTicks=[]
        let reached=0
        for(let k=0;k<seq.length-1;k++){
          const t=pc.get(pairKey(seq[k],seq[k+1]))
          linkTicks.push(t??null)
          if(t!=null&&reached===k)reached=k+1
        }
        // Check no-skip: no earlier link directly hits a later non-adjacent body before its predecessor!
        if(noSkip){
          for(let i=0;i<seq.length;i++){
            for(let j=i+2;j<seq.length;j++){
              const skipT=pc.get(pairKey(seq[i],seq[j]))
              if(skipT!=null){
                const prevT=linkTicks[j-1]
                if(prevT==null||skipT<prevT){
                  return {
                    pass:false,
                    loss:1.25,
                    detail:'Skipped chain: '+nameOf(seq[i])+' directly hit '+nameOf(seq[j])+' at '+short(skipT/120)+' s instead of via '+nameOf(seq[j-1]),
                  }
                }
              }
            }
          }
        }
        for(let k=0;k<linkTicks.length;k++){
          if(linkTicks[k]==null){
            return {
              pass:false,
              loss:1-reached/linkTicks.length,
              detail:'Chain broken: '+nameOf(seq[k])+' never hit '+nameOf(seq[k+1]),
            }
          }
        }
        for(let k=1;k<linkTicks.length;k++){
          if(linkTicks[k]<linkTicks[k-1]){
            return {
              pass:false,
              loss:.6,
              detail:'Wrong chain order: '+nameOf(seq[k])+'→'+nameOf(seq[k+1])+' ('+short(linkTicks[k]/120)+' s) before '+nameOf(seq[k-1])+'→'+nameOf(seq[k])+' ('+short(linkTicks[k-1]/120)+' s)',
            }
          }
        }
        if(linkTicks.length>=2&&linkTicks[linkTicks.length-1]<=linkTicks[0]){
          return {pass:false,loss:.5,detail:'Unresolved chain order: simultaneous contacts at '+short(linkTicks[0]/120)+' s'}
        }
        const firstT=short(linkTicks[0]/120),lastT=short(linkTicks[linkTicks.length-1]/120)
        return {pass:true,loss:0,detail:'Chain '+nameOf(seq[0])+'→…→'+nameOf(seq[seq.length-1])+' ('+firstT+'–'+lastT+' s)'}
      }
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
          if(Array.isArray(r.sequence)&&r.sequence.length>=2){
            return checkCausalSequence(r.sequence,r.noSkip!==false)
          }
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
        if(r.kind==='hitAll'||r.kind==='avoidAll'||r.kind==='hitAny'){
          const n=r.targets.filter(i=>hits.has(i)).length
          if(r.kind==='hitAny'){
            const near=Math.min(...r.targets.map(i=>bodies.get(i).closest))
            const pass=n>=1
            return {pass,loss:pass?0:1+near/(1+near),detail:n+' hit'}
          }
          const loss=r.kind==='hitAll'?1-n/r.targets.length:n/r.targets.length
          return {pass:loss===0,loss,detail:n+' hit'}
        }
        if(r.kind==='offSupport'){
          const subjList=Array.isArray(r.subjects)&&r.subjects.length?r.subjects:[r.subject]
          const supp=bodies.get(r.support)
          const suppP=supp.body.translation(),suppQ=supp.body.rotation()
          const suppHy=orientedHalfY(frozen.kinds?.[r.support],frozen.sizes?.[r.support],suppQ)
          const suppTopY=suppP.y+suppHy
          const suppName=names[r.support]||('#'+(r.support+1))
          const suppHalfX=(frozen.sizes?.[r.support]?.[0]??1)/2
          const suppHalfZ=(frozen.sizes?.[r.support]?.[2]??1)/2
          const refDrop=Math.max(.1,suppTopY)
          const perSubj=subjList.map(sIdx=>{
            const subj=bodies.get(sIdx)
            const subjP=subj.body.translation(),subjQ=subj.body.rotation()
            const subjHy=orientedHalfY(frozen.kinds?.[sIdx],frozen.sizes?.[sIdx],subjQ)
            const subjBottomY=subjP.y-subjHy
            let onSupport=false
            touching(world,supp.body,subj.body,(m,flipped)=>{
              if(m.numSolverContacts()&&m.normal().y*(flipped?-1:1)>.35)onSupport=true
            })
            const dropBelowTop=suppTopY-subjBottomY
            const ok=!onSupport&&dropBelowTop>=.03
            const dropLoss=Math.max(0,1-Math.max(0,dropBelowTop)/refDrop)
            const approachLoss=sIdx!==frozen.source?.25*(1-1/(1+subj.closest)):0
            const horizRatio=Math.max(Math.abs(subjP.x-suppP.x)/Math.max(.1,suppHalfX),Math.abs(subjP.z-suppP.z)/Math.max(.1,suppHalfZ))
            const horizLoss=Math.max(0,1-horizRatio)*.35
            return {ok,onSupport,dropBelowTop,subjBottomY,loss:ok?0:(onSupport?.35:0)+dropLoss+horizLoss+approachLoss}
          })
          if(subjList.length===1&&r.mode==null&&r.count==null){
            const s=perSubj[0]
            return {
              pass:s.ok,
              loss:s.loss,
              detail:s.ok
                ?'Off '+suppName+' · bottom '+short(s.dropBelowTop)+' m below top'
                :s.onSupport
                  ?'Still supported by '+suppName
                  :'Still above '+suppName+' top (bottom '+short(s.subjBottomY)+' m vs top '+short(suppTopY)+' m)',
            }
          }
          const n=perSubj.filter(s=>s.ok).length
          const mode=r.mode||'at_least'
          const count=r.count??subjList.length
          const pass=mode==='exact'?n===count:mode==='at_most'?n<=count:n>=count
          const sortedLosses=perSubj.map(s=>s.loss).sort((a,b)=>a-b)
          const loss=pass?0:(n<count?sortedLosses.slice(0,Math.max(1,count)).reduce((a,b)=>a+b,0)/Math.max(1,count):(n-count)/Math.max(1,subjList.length))
          const modeSuffix=mode==='exact'?' (need exactly '+count+')':mode==='at_most'?' (max '+count+')':''
          return {pass,loss,detail:n+' of '+subjList.length+' off '+suppName+modeSuffix}
        }
        if(r.kind==='onSurface'){
          const subjList=Array.isArray(r.subjects)&&r.subjects.length?r.subjects:[r.subject]
          const surf=typeof r.surface==='number'?bodies.get(r.surface):null
          const surfName=r.surface==='floor'?'floor':(names[r.surface]||('#'+(r.surface+1)))
          const perSubj=subjList.map(sIdx=>{
            const subj=bodies.get(sIdx)
            const subjP=subj.body.translation(),subjQ=subj.body.rotation()
            const subjHy=orientedHalfY(frozen.kinds?.[sIdx],frozen.sizes?.[sIdx],subjQ)
            const subjBottomY=subjP.y-subjHy
            const speed=Math.hypot(...xyz(subj.body.linvel()))
            const approachLoss=sIdx!==frozen.source?.25*(1-1/(1+subj.closest)):0
            if(r.surface==='floor'){
              let floorTouch=false
              if(frozen.floorCollider!=null){
                touching(world,frozen.floorCollider,subj.body,(m,flipped)=>{
                  if(m.numSolverContacts()&&m.normal().y*(flipped?-1:1)>.35)floorTouch=true
                })
              }
              const supported=frozen.floor!==false&&subjBottomY<=.06&&subjBottomY>=-.25&&
                (frozen.floorCollider==null||floorTouch||(subjBottomY<=.035&&Math.abs(subj.body.linvel().y)<=.2))
              const ok=supported&&(!r.stop||speed<=.25)
              const yLoss=Math.max(0,subjBottomY)/(1+Math.max(0,subjBottomY))
              return {ok,supported,speed,subjBottomY,loss:ok?0:supported?1-.25/Math.max(.25,speed):1+yLoss+approachLoss}
            }
            let supported=false
            touching(world,surf.body,subj.body,(m,flipped)=>{
              if(m.numSolverContacts()&&m.normal().y*(flipped?-1:1)>.45)supported=true
            })
            const ok=supported&&(!r.stop||speed<=.25)
            const d=distance(subjP,surf.body.translation())
            return {ok,supported,speed,subjBottomY,loss:ok?0:supported?1-.25/Math.max(.25,speed):1+d/(1+d)+approachLoss}
          })
          if(subjList.length===1&&r.mode==null&&r.count==null){
            const s=perSubj[0]
            return {
              pass:s.ok,
              loss:s.loss,
              detail:r.surface==='floor'
                ?(s.supported?'On floor · '+short(s.speed)+' m/s':'Not on floor (bottom y='+short(s.subjBottomY)+' m)')
                :(s.supported?'On '+surfName+' · '+short(s.speed)+' m/s':'Not supported by '+surfName),
            }
          }
          const n=perSubj.filter(s=>s.ok).length
          const mode=r.mode||'at_least'
          const count=r.count??subjList.length
          const pass=mode==='exact'?n===count:mode==='at_most'?n<=count:n>=count
          const sortedLosses=perSubj.map(s=>s.loss).sort((a,b)=>a-b)
          const loss=pass?0:(n<count?sortedLosses.slice(0,Math.max(1,count)).reduce((a,b)=>a+b,0)/Math.max(1,count):(n-count)/Math.max(1,subjList.length))
          const modeSuffix=mode==='exact'?' (need exactly '+count+')':mode==='at_most'?' (max '+count+')':''
          return {pass,loss,detail:n+' of '+subjList.length+' on '+surfName+modeSuffix}
        }
        if(r.kind==='crossGap'){
          const st=crossGapStates.get(r)
          const subjBody=r.subject!=null?bodies.get(r.subject).body:actorBody
          const p=subjBody.translation()
          const ax=r.axis??0,dir=r.dir??1
          const gapMin=Math.min(r.gapMin,r.gapMax),gapMax=Math.max(r.gapMin,r.gapMax)
          const gapSpan=Math.max(.1,gapMax-gapMin)
          const endCoord=ax===2?p.z:p.x
          const endedFar=dir>=0?endCoord>=gapMax-.05:endCoord<=gapMin+.05
          const pass=st.reachedFarTick!=null&&!st.touchedGround&&endedFar
          const progressLoss=Math.max(0,1-Math.max(0,st.maxProgress)/gapSpan)
          const detail=st.touchedGround
            ?'Touched ground inside gap at '+short(st.touchTick/120)+' s'
            :st.reachedFarTick==null
              ?'Did not reach far side ('+short(Math.max(0,st.maxProgress))+' / '+short(gapSpan)+' m)'
              :!endedFar
                ?'Reached far edge at '+short(st.reachedFarTick/120)+' s but fell back into gap'
                :'Crossed gap cleanly at '+short(st.reachedFarTick/120)+' s (min clearance '+short(Math.max(0,st.minBottomInGap-(r.groundY??0)))+' m)'
          return {
            pass,
            loss:pass?0:(st.touchedGround?.65:0)+progressLoss+(endedFar?0:.35),
            detail,
          }
        }
        if(r.kind==='afterEvent'){
          const st=afterEventStates.get(r)
          const hitTick=hits.get(r.target)
          const subjName=names[r.subject]||('#'+(r.subject+1))
          const tgtName=names[r.target]||('#'+(r.target+1))
          const unitStr=r.event==='moves'?' m':'°'
          const verbPast=r.event==='opens'?'opened':r.event==='tilts'?'tilted':'moved'
          const tied=st.eventTick!=null&&hitTick!=null&&Math.abs(hitTick-st.eventTick)<1e-6
          const pass=st.eventTick!=null&&hitTick!=null&&hitTick>st.eventTick&&!tied
          const tgtClosest=bodies.get(r.target)?.closest??1
          const detail=pass
            ?subjName+' '+verbPast+' ('+short(st.eventTick/120)+' s) → hit '+tgtName+' ('+short(hitTick/120)+' s)'
            :st.eventTick==null
              ?subjName+' only '+verbPast+' '+short(st.maxVal)+unitStr+' (need ≥ '+r.threshold+unitStr+')'
              :hitTick==null
                ?subjName+' '+verbPast+' ('+short(st.eventTick/120)+' s) but missed '+tgtName
                :tied
                  ?'Unresolved order: hit '+tgtName+' at same tick as '+subjName+' '+verbPast+' ('+short(hitTick/120)+' s)'
                  :'Hit '+tgtName+' ('+short(hitTick/120)+' s) before '+subjName+' '+verbPast+' ('+short(st.eventTick/120)+' s)'
          return {
            pass,
            loss:pass?0:(st.eventTick==null?deficit(st.maxVal,r.threshold)+.5:0)+(hitTick==null?1+tgtClosest/(1+tgtClosest):hitTick<=st.eventTick?.5:0),
            detail,
            unresolved:tied,
          }
        }
        if(r.kind==='stays'){
          const st=afterEventStates.get(r),pass=st.dropped==null
          return {pass,loss:pass?0:1-st.dropped/r.seconds,detail:pass?'Stayed up for '+r.seconds+' s':st.why+' at '+short(st.dropped)+' s'}
        }
        if(r.kind==='triggered'){
          const at=effects?.fired[r.trigger]?.at,done=at!==undefined,pass=done&&(r.deadline==null||at<=r.deadline)
          const gap=r.zone?afterEventStates.get(r).gap:Math.min(100,...r.targets.map(i=>bodies.get(i).closest))
          return {pass,loss:pass?0:done?1-r.deadline/at:1+gap/(1+gap),detail:done?'Set off at '+short(at)+' s':'Never set off'}
        }
        if(r.kind==='broken'){
          const times=r.links.map(id=>effects?.broken[id]).filter(t=>t!==undefined).sort((a,b)=>a-b)
          const done=times.length>=r.count,at=done?times[r.count-1]:null
          const pass=done&&(r.deadline==null||at<=r.deadline)
          const load=Math.min(1,Math.max(0,...r.links.map(id=>effects?.peak[id]??0)))
          const gap=Math.min(...r.targets.map(i=>bodies.get(i).closest),100)
          return {pass,loss:pass?0:done?1-r.deadline/at:1-load+(1-times.length/r.count)+.5*gap/(1+gap),
            detail:done?'Broke at '+short(at)+' s':(times.length?times.length+' of '+r.count+' broke':'Held')+', load reached '+Math.round(load*100)+'% of the limit'}
        }
        if(r.kind==='floats'||r.kind==='sinks'){
          const i=r.subject,b=bodies.get(i),rows=afterEventStates.get(r).rows,n=rows.length||1
          const wet=rows.reduce((t,x)=>t+x[1],0)/n,lift=rows.reduce((t,x)=>t+x[2],0)/n
          const under=rows.length>0&&rows.every(x=>x[1]>=.995),fast=Math.max(0,...rows.map(x=>x[3]))
          // Floating means that over the last second the water alone carried the weight. Sunk means under water and still too heavy.
          const floats=wet>.001&&!under&&Math.abs(lift-1)<=.1&&fast<1
          const pass=r.kind==='floats'?floats:under&&lift<.99
          const gap=b.closest,near=i===frozen.source?0:.25*gap/(1+gap)
          const p=b.body.translation(),far=r.water?Math.hypot(...['x','y','z'].map((k,j)=>Math.max(0,Math.abs(p[k]-r.water.center[j])-r.water.size[j]/2))):0
          return {pass,loss:pass?0:(wet>.001?.5:1+far/(1+far))+near,
            detail:wet<=.001?'Not in the water':Math.round(wet*100)+'% under water, '+(floats?'floating':under?(lift>=.99?'still rising':'sunk'):lift<.9?'not carried by the water':'still bobbing')}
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
          // Beside an opened model its surface counts. The middle of a long bench is out of reach.
          const d=r.edge?world.gap?world.gap(frozen.handle,r.target):gap(world.getRigidBody(frozen.handle),x.body):distance(last,x.body.translation())
          return {pass:d<=r.value,loss:Math.max(0,1-r.value/d),detail:short(d)+' m apart'}
        }
        if(r.kind==='inside'){
          let {xMin,xMax,yMin,yMax,zMin,zMax}=r.bounds,at=last
          if(r.cavity){
            // The hollow of an object that can move is measured in that object's own frame.
            const p=x.body.translation(),q=x.body.rotation(),h=(frozen.sizes?.[r.target]?.[1]??1)/2
            const v=new Vector3(last.x-p.x,last.y-p.y,last.z-p.z).applyQuaternion(new Quaternion(-q.x,-q.y,-q.z,q.w))
            at=v;[xMin,xMax,yMin,yMax,zMin,zMax]=[-r.cavity[0],r.cavity[0],r.cavity[1],h,-r.cavity[2],r.cavity[2]]
          }
          const dx=at.x<xMin?xMin-at.x:at.x>xMax?at.x-xMax:0
          const dy=at.y<yMin?yMin-at.y:at.y>yMax?at.y-yMax:0
          const dz=at.z<zMin?zMin-at.z:at.z>zMax?at.z-zMax:0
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
          touching(world,x.body,actor,(m,flipped)=>{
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
        const mode=r.mode||'at_least'
        const needCount=Math.max(1,r.count)
        const missing=values.slice(0,needCount).reduce((s,v)=>s+deficit(v,r.value),0)/needCount
        const near=Math.min(...r.targets.map(i=>bodies.get(i).closest))
        const countPass=mode==='exact'?n===r.count:mode==='at_most'?n<=r.count:n>=r.count
        const countLoss=countPass?0:(n<r.count?missing+.2*(1-1/(1+near)):(n-r.count)/Math.max(1,r.targets.length))
        const modeSuffix=mode==='exact'?' (need exactly '+r.count+')':mode==='at_most'?' (max '+r.count+')':''
        const baseDetail=r.type?n+' of '+values.length+modeSuffix:short(values[0])+(r.kind==='move'?' m':'°')
        if(Array.isArray(r.causedBy)&&r.causedBy.length>=2){
          const ch=checkCausalSequence(r.causedBy,r.noSkip!==false)
          const pass=countPass&&ch.pass
          return {pass,loss:pass?0:countLoss+ch.loss,detail:baseDetail+' · '+ch.detail}
        }
        return {pass:countPass,loss:countLoss,detail:baseDetail}
      })
      return {tests,pass:tests.every(t=>t.pass),passed:tests.filter(t=>t.pass).length,
        loss:tests.reduce((s,t)=>s+t.loss,0),finish:xyz(last)}
    }
  }
}
