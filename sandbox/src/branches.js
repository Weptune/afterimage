import { collidersOf } from './physics.js'
import R from '@dimforge/rapier3d-compat'
import { measurements } from './measure.js'
import { bindMotion } from './systems.js'
import { resolveLiveApertures } from './apertures.js'

// Compute exact world-space AABB half-extents for a rigid body at live orientation q.
function orientedHalfExtents(kind, localHalf, q) {
  if (kind === 'Ball') return [localHalf[0], localHalf[0], localHalf[0]]
  const { x, y, z, w } = q
  const xx = x * x, yy = y * y, zz = z * z
  const xy = x * y, xz = x * z, yz = y * z
  const wx = w * x, wy = w * y, wz = w * z
  const r00 = Math.abs(1 - 2 * (yy + zz)), r01 = Math.abs(2 * (xy - wz)), r02 = Math.abs(2 * (xz + wy))
  const r10 = Math.abs(2 * (xy + wz)), r11 = Math.abs(1 - 2 * (xx + zz)), r12 = Math.abs(2 * (yz - wx))
  const r20 = Math.abs(2 * (xz - wy)), r21 = Math.abs(2 * (yz + wx)), r22 = Math.abs(1 - 2 * (xx + yy))
  const [hx, hy, hz] = localHalf
  return [
    r00 * hx + r01 * hy + r02 * hz,
    r10 * hx + r11 * hy + r12 * hz,
    r20 * hx + r21 * hy + r22 * hz,
  ]
}

// Rapier handles are floating point values with bit-encoded indices. Preserve
// them through structured cloning. All user-facing references use scene indices.
export function freeze(sim,scene,source){
  const selected=sim.bodies.get(scene.items[source]?.id)
  if(!selected?.isDynamic())throw Error('Choose a dynamic launch object.')
  const dynamic=[],colliders=[],pieces=[]
  scene.items.forEach((item,index)=>{
    const b=sim.bodies.get(item.id)
    if(item.dynamic)dynamic.push([index,b.handle])
    const [first,...rest]=collidersOf(b)
    colliders.push([first.handle,index])
    // The other pieces of an object count as its first one.
    for(const c of rest)pieces.push([c.handle,first.handle])
  })
  return {
    bytes:sim.world.takeSnapshot(),source,handle:selected.handle,dynamic,colliders,...(pieces.length?{pieces}:{}),
    initial:scene.items.map(i=>i.pos),
    sizes:scene.items.map(i=>i.size),
    kinds:scene.items.map(i=>i.kind),
    floor:scene.floor!==false,
    floorCollider:sim.floorCollider?.handle??null,
    actorKind:scene.items[source].kind,
    actorHalf:scene.items[source].size.map(v=>v/2),
    names:scene.items.map(i=>i.name),
    apertures:resolveLiveApertures(scene),
    rules:sim.rules
  }
}

// One reference plus a reproducible low-discrepancy sweep. World Y is up.
export function halton(i,base){
  let n=0,f=1
  while(i){f/=base;n+=f*(i%base);i=Math.floor(i/base)}
  return n
}
export function launches(params,initial){
  const {count,min,max,heading,spread,up,down,seconds}=params
  if(!Number.isInteger(count)||count<2||count>1024||!Number.isInteger(seconds)||seconds<1||seconds>10
      ||![min,max,heading,spread,up,down].every(Number.isFinite)||min<0||min>max||max>1000
      ||spread<0||spread>180||Math.abs(heading)>360||down>up||up>1000||down< -1000){
    throw Error('Check launch bounds. Minimums must be at or below maximums.')
  }
  if(min===max&&up===down&&(!spread||!max))throw Error('Vary speed, heading or vertical speed to explore different launches.')
  const actions=[{id:0,vel:[...initial]}]
  for(let id=1;id<count;id++){
    const speed=min+(max-min)*halton(id,2)
    const angle=(heading+(halton(id,3)*2-1)*spread)*Math.PI/180
    const lift=down+(up-down)*halton(id,5)
    actions.push({id,vel:[Math.cos(angle)*speed,lift,Math.sin(angle)*speed]})
  }
  return actions
}

// Search keeps one 30 Hz path. Replay regenerates every moving pose at 60 Hz.
// Optional extraGoals (sharing the same actor and requiring no relay/chain events)
// are evaluated against the exact live Rapier world in the same physics pass.
export function simulate(frozen,action,seconds,replay=false,substeps=1,extraGoals=null){
  if(![1,2,4].includes(substeps))throw Error('Unsupported replay rate')
  const world=R.World.restoreSnapshot(frozen.bytes)
  const events=new R.EventQueue(true)
  try{
    if(substeps>1)world.timestep=1/(120*substeps)
    const moving=frozen.dynamic.map(([,h])=>world.getRigidBody(h))
    const motion=frozen.rules&&bindMotion(frozen.rules,frozen.colliders.map(([h])=>world.getCollider(h).parent()))
    const source=world.getRigidBody(frozen.handle)
    const collider=source.collider(0), index=new Map(frozen.colliders)
    const listen=h=>{for(const c of collidersOf(world.getCollider(h).parent()))c.setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)}
    const main=new Map(frozen.pieces)
    listen(collider.handle)
    const relay=frozen.goal?.rules.find(r=>r.kind==='hit'&&r.via!=null)
    const via=relay&&frozen.colliders[relay.via][0]
    const destination=relay&&frozen.colliders[relay.target][0]
    if(relay)listen(via)
    let relayTick=null
    // Track ordered causal chain contacts ("via" body -> any target in group) AND sequential chains (causedBy / chain.sequence)!
    const chainRule=frozen.goal?.rules.find(r=>r.kind==='chain'&&r.via!=null)
    const chainViaHandle=chainRule?frozen.colliders[chainRule.via][0]:null
    const chainTargetSet=chainRule?new Set(chainRule.targets.map(t=>frozen.colliders[t][0])):null
    if(chainViaHandle!=null)listen(chainViaHandle)
    const chainEvents={actorToVia:null,viaToTarget:null,viaTargetIdx:null,directHit:null,directIdx:null}
    const seqIndices=new Set()
    for(const r of frozen.goal?.rules??[]){
      if(Array.isArray(r.causedBy))for(const idx of r.causedBy)seqIndices.add(idx)
      if(r.kind==='chain'&&Array.isArray(r.sequence))for(const idx of r.sequence)seqIndices.add(idx)
    }
    const seqHandles=new Set()
    for(const idx of seqIndices){
      const h=frozen.colliders[idx]?.[0]
      if(h!=null){seqHandles.add(h);listen(h)}
    }
    const pairContacts=new Map()

    const [x,y,z]=action.vel
    source.setLinvel({x,y,z},true)
    const start=source.translation()
    const actorKind=frozen.actorKind??'Ball'
    const localHalf=frozen.actorHalf??[.5,.5,.5]
    const apertures=(frozen.apertures??[]).filter(a=>a.valid!==false)
    const crossings=[]
    let prevPos={x:start.x,y:start.y,z:start.z}
    let prevH=orientedHalfExtents(actorKind,localHalf,source.rotation())
    const apState=apertures.map(ap=>{
      const ax=ap.axis??0
      const slabMin=ax===1?(ap.yMin??(ap.plane-.14)):ax===2?(ap.zMin??(ap.plane-.14)):(ap.xMin??(ap.plane-.14))
      const slabMax=ax===1?(ap.yMax??(ap.plane+.14)):ax===2?(ap.zMax??(ap.plane+.14)):(ap.xMax??(ap.plane+.14))
      const coord=(p)=>ax===1?p.y:ax===2?p.z:p.x
      const side=(pCoord,hCoord)=>(pCoord+hCoord<=slabMin+1e-4)?-1:(pCoord-hCoord>=slabMax-1e-4)?1:0
      return {ap,ax,slabMin,slabMax,coord,side,lastSide:side(coord(start),prevH[ax]),active:null}
    })
    const metrics=frozen.goal?measurements(frozen,world):null
    const multiMetrics=extraGoals?extraGoals.map(g=>measurements({...frozen,goal:g},world)):null
    const path=new Float32Array((seconds*30+1)*3)
    const poses=replay?new Float32Array((seconds*60+1)*7*moving.length):null
    const hits=[],seen=new Set()
    let height=0,pi=0,fi=0
    function record(){
      for(const b of moving){
        const p=b.translation(),q=b.rotation()
        poses[fi++]=p.x;poses[fi++]=p.y;poses[fi++]=p.z
        poses[fi++]=q.x;poses[fi++]=q.y;poses[fi++]=q.z;poses[fi++]=q.w
      }
    }
    for(let step=0;step<=seconds*120*substeps;step++){
      const tick=step/substeps
      if(step){
        motion?.(world.timestep,(step-1)*world.timestep)
        world.step(events)
        events.drainCollisionEvents((a,b,began)=>{
          if(!began)return
          a=main.get(a)??a;b=main.get(b)??b
          if(seqHandles.size&&seqHandles.has(a)&&seqHandles.has(b)){
            const ia=index.get(a),ib=index.get(b)
            if(ia!==undefined&&ib!==undefined&&ia!==ib){
              const k=ia<ib?ia+':'+ib:ib+':'+ia
              if(!pairContacts.has(k))pairContacts.set(k,tick)
            }
          }
          if(chainRule){
            if((a===chainViaHandle&&chainTargetSet.has(b))||(b===chainViaHandle&&chainTargetSet.has(a))){
              if(chainEvents.viaToTarget===null){
                chainEvents.viaToTarget=tick
                chainEvents.viaTargetIdx=index.get(a===chainViaHandle?b:a)
              }
            }
          }
          if(a!==collider.handle&&b!==collider.handle){
            if(relay&&((a===via&&b===destination)||(b===via&&a===destination)))relayTick??=tick
            return
          }
          const other=index.get(a===collider.handle?b:a)
          if(other!==undefined&&!seen.has(other)){
            hits.push([other,tick])
            seen.add(other)
            if(chainRule){
              if(other===chainRule.via&&chainEvents.actorToVia===null)chainEvents.actorToVia=tick
              if(chainRule.targets.includes(other)&&chainEvents.directHit===null){
                chainEvents.directHit=tick;chainEvents.directIdx=other
              }
            }
          }
        })
        // Exact oriented-body full-passage crossing detection across every live aperture slab (any axis 0/1/2)!
        if(apState.length){
          const cur=source.translation()
          const curH=orientedHalfExtents(actorKind,localHalf,source.rotation())
          const [hx,hy,hz]=curH
          const tPrev=(step-1)/substeps,tCur=step/substeps
          const checkBounds=(ap,ax,cx,cy,cz,bx,by,bz)=>{
            const mins=[ap.xMin,ap.yMin,ap.zMin],maxs=[ap.xMax,ap.yMax,ap.zMax]
            const c=[cx,cy,cz],h=[bx,by,bz]
            const sMin=mins[ax]??(ap.plane-.14),sMax=maxs[ax]??(ap.plane+.14)
            let s0=h[0],s1=h[1],s2=h[2]
            if(actorKind==='Ball'){
              const da=c[ax]<sMin?sMin-c[ax]:c[ax]>sMax?c[ax]-sMax:0
              const rSlice=da<h[ax]?Math.sqrt(Math.max(0,h[ax]*h[ax]-da*da)):0
              s0=rSlice;s1=rSlice;s2=rSlice
            }
            const s=[s0,s1,s2]
            for(let k=0;k<3;k++){
              if(k===ax)continue
              if(c[k]-s[k]<mins[k]-.025||c[k]+s[k]>maxs[k]+.025)return false
            }
            return true
          }
          for(const st of apState){
            const {ap,ax,slabMin,slabMax,coord}=st
            const pA0=coord(prevPos),pA1=coord(cur)
            const prevSide=st.side(pA0,prevH[ax])
            const curSide=st.side(pA1,curH[ax])
            const wallTop=ap.wallTop??ap.yMax
            const d0=pA0-ap.plane,d1=pA1-ap.plane
            let planeEvent=null
            if((d0<0&&d1>=0)||(d0>0&&d1<=0)){
              const span=pA1-pA0
              const alpha=Math.abs(span)>1e-9?Math.max(0,Math.min(1,(ap.plane-pA0)/span)):1
              const xC=prevPos.x+alpha*(cur.x-prevPos.x)
              const yC=prevPos.y+alpha*(cur.y-prevPos.y)
              const zC=prevPos.z+alpha*(cur.z-prevPos.z)
              const bx=prevH[0]+alpha*(hx-prevH[0]),by=prevH[1]+alpha*(hy-prevH[1]),bz=prevH[2]+alpha*(hz-prevH[2])
              planeEvent={
                tick:tPrev+alpha/substeps,
                dir:pA1>=pA0?1:-1,
                yBottom:yC-by,yTop:yC+by,z:zC,
                inside:checkBounds(ap,ax,ax===0?ap.plane:xC,ax===1?ap.plane:yC,ax===2?ap.plane:zC,bx,by,bz),
                overTop:ax!==1&&(yC-by)>=wallTop-.05
              }
            }
            if(prevSide!==0&&curSide===-prevSide){
              const dir=curSide
              const insideNow=planeEvent?planeEvent.inside:checkBounds(ap,ax,(prevPos.x+cur.x)/2,(prevPos.y+cur.y)/2,(prevPos.z+cur.z)/2,hx,hy,hz)
              const overTop=ax!==1&&(planeEvent?planeEvent.overTop:(cur.y-hy)>=wallTop-.05)
              const yB=planeEvent?planeEvent.yBottom:(cur.y-hy)
              const yT=planeEvent?planeEvent.yTop:(cur.y+hy)
              const zC=planeEvent?planeEvent.z:cur.z
              const pTick=planeEvent?planeEvent.tick:tCur
              crossings.push({
                id:ap.id,name:ap.name,axis:ax,dir,
                enterTick:tPrev,exitTick:tCur,planeTick:pTick,tick:tCur,
                inside:insideNow,enteredInside:insideNow,complete:true,overTop:!insideNow&&overTop,
                yBottom:Number(yB.toFixed(3)),yTop:Number(yT.toFixed(3)),z:Number(zC.toFixed(3))
              })
              st.active=null
              st.lastSide=curSide
              continue
            }
            if(prevSide!==0&&curSide===0){
              const stepIn=checkBounds(ap,ax,cur.x,cur.y,cur.z,hx,hy,hz)
              st.active={
                entrySide:prevSide,enterTick:tCur,
                inBounds:stepIn,enteredInside:stepIn,
                minYBottom:cur.y-hy,maxYTop:cur.y+hy,z:cur.z,
                planeEvent
              }
            }else if(prevSide===0&&curSide===0&&st.active){
              const stepIn=checkBounds(ap,ax,cur.x,cur.y,cur.z,hx,hy,hz)
              st.active.inBounds=st.active.inBounds&&stepIn
              st.active.enteredInside=st.active.enteredInside||stepIn
              st.active.minYBottom=Math.min(st.active.minYBottom,cur.y-hy)
              st.active.maxYTop=Math.max(st.active.maxYTop,cur.y+hy)
              st.active.z=cur.z
              if(planeEvent)st.active.planeEvent=planeEvent
            }else if(prevSide===0&&curSide!==0){
              const act=st.active
              if(act){
                if(planeEvent)act.planeEvent=planeEvent
                let exitAlpha=1
                if(curSide===1){
                  const f0=pA0-prevH[ax],f1=pA1-curH[ax]
                  if(Math.abs(f1-f0)>1e-9)exitAlpha=Math.max(0,Math.min(1,(slabMax-f0)/(f1-f0)))
                }else{
                  const f0=pA0+prevH[ax],f1=pA1+curH[ax]
                  if(Math.abs(f1-f0)>1e-9)exitAlpha=Math.max(0,Math.min(1,(slabMin-f0)/(f1-f0)))
                }
                const exitTick=tPrev+exitAlpha/substeps
                const pe=act.planeEvent
                const completed=curSide===-act.entrySide
                const insideFull=completed&&act.inBounds&&(pe?pe.inside:true)
                const overTop=ax!==1&&!insideFull&&Boolean(pe?.overTop||act.minYBottom>=wallTop-.05)
                const yB=pe?pe.yBottom:act.minYBottom
                const yT=pe?pe.yTop:act.maxYTop
                const zC=pe?pe.z:act.z
                crossings.push({
                  id:ap.id,name:ap.name,axis:ax,dir:completed?curSide:0,
                  enterTick:act.enterTick,exitTick,planeTick:pe?pe.tick:exitTick,
                  tick:overTop&&pe?pe.tick:exitTick,
                  inside:insideFull,enteredInside:act.enteredInside,complete:completed,
                  turnedBack:!completed,overTop,
                  yBottom:Number(yB.toFixed(3)),yTop:Number(yT.toFixed(3)),z:Number(zC.toFixed(3))
                })
                st.active=null
              }
              st.lastSide=curSide
            }else if(planeEvent){
              crossings.push({
                id:ap.id,name:ap.name,axis:ax,dir:planeEvent.dir,
                enterTick:planeEvent.tick,exitTick:planeEvent.tick,planeTick:planeEvent.tick,tick:planeEvent.tick,
                inside:false,enteredInside:planeEvent.inside,complete:false,overTop:planeEvent.overTop,
                yBottom:Number(planeEvent.yBottom.toFixed(3)),yTop:Number(planeEvent.yTop.toFixed(3)),z:Number(planeEvent.z.toFixed(3))
              })
            }
          }
          prevPos={x:cur.x,y:cur.y,z:cur.z}
          prevH=curH
        }
        metrics?.step?.(tick)
        if(multiMetrics)for(const m of multiMetrics)m.step?.(tick)
      }
      if(tick%4===0){
        const p=source.translation()
        metrics?.sample(p)
        if(multiMetrics)for(const m of multiMetrics)m.sample(p)
        path[pi++]=p.x;path[pi++]=p.y;path[pi++]=p.z
        height=Math.max(height,p.y-start.y)
      }
      if(poses&&tick%2===0)record()
    }
    // Flush any aperture traversal still inside the opening at end of rollout (incomplete, enteredInside preserved)
    for(const st of apState){
      if(st.active){
        const act=st.active
        crossings.push({
          id:st.ap.id,name:st.ap.name,dir:0,
          enterTick:act.enterTick,exitTick:seconds*120,planeTick:act.planeEvent?.tick??act.enterTick,
          tick:act.enterTick,inside:false,enteredInside:act.enteredInside,complete:false,
          incompleteAtEnd:true,overTop:false,
          yBottom:Number(act.minYBottom.toFixed(3)),yTop:Number(act.maxYTop.toFixed(3)),z:Number(act.z.toFixed(3))
        })
      }
    }
    const moved=[]
    const end=new Float32Array(moving.length*7)
    for(const [j,b] of moving.entries()){
      const p=b.translation(), q=b.rotation(), i=frozen.dynamic[j][0]
      end.set([p.x,p.y,p.z,q.x,q.y,q.z,q.w],j*7)
      const [a,h,c]=frozen.initial[i]
      if(i!==frozen.source&&Math.hypot(p.x-a,p.y-h,p.z-c)>=.05)moved.push(i)
    }
    if(!end.every(Number.isFinite)||!path.every(Number.isFinite)||poses&&!poses.every(Number.isFinite)){
      throw Error('Unstable simulation. Check collision shapes, overlap and launch speeds.')
    }
    const last=source.translation(),distance=Math.hypot(last.x-start.x,last.z-start.z)
    // Keep a compact checksum of all moving end poses for replay integrity.
    let checksum=2166136261
    for(const word of new Uint32Array(end.buffer))checksum=Math.imul(checksum^word,16777619)
    const row={...action,checksum,hits,moved,shifted:moved.length,height,distance,path,poses,
      ...(apertures.length?{crossings}:{}),
      ...(chainRule?{chain:chainEvents}:{})}
    if(replay||substeps>1||frozen.includeEnd)row.end=end
    if(metrics)row.score=metrics.evaluate(row,last,relayTick,crossings,chainEvents,pairContacts)
    if(multiMetrics)row.multiScores=multiMetrics.map(m=>m.evaluate(row,last,null,crossings,null,pairContacts))
    return row
  } finally {events.free();world.free()}
}

// Replay one selection at finer integration rates, with the same 30 Hz path
// samples and physical deadlines. No high-rate pose buffers or batch reruns.
export function checkSensitivity(frozen,row,seconds){
  if(!row.end||row.end.length!==frozen.dynamic.length*7)throw Error('Replay before checking precision')
  const trials=[]
  for(const substeps of [2,4]){
    const next=simulate(frozen,{id:row.id,vel:row.vel},seconds,false,substeps)
    const goalChanged=row.score?.tests.some((t,i)=>t.pass!==next.score.tests[i].pass)??false
    const contactsChanged=route(row)!==route(next)
    const movedChanged=row.moved.join(',')!==next.moved.join(',')
    let endpoint=0
    for(let j=0;j<row.end.length;j+=7){
      const a=row.end,b=next.end
      endpoint=Math.max(endpoint,Math.hypot(a[j]-b[j],a[j+1]-b[j+1],a[j+2]-b[j+2]))
    }
    trials.push({hz:120*substeps,goalChanged,contactsChanged,movedChanged,
      endpoint,drift:deviation(row.path,next.path)})
  }
  return trials
}

export function sameOutcome(a,b){
  return a.id===b.id&&a.checksum===b.checksum&&a.path.length===b.path.length&&JSON.stringify(a.score)===JSON.stringify(b.score)&&
    a.path.every((v,i)=>v===b.path[i])&&JSON.stringify(a.hits)===JSON.stringify(b.hits)
}

export function matches(r,hit,avoid,moves=-1){
  return (hit<0||r.hits.some(([i])=>i===hit))&&(avoid<0||!r.hits.some(([i])=>i===avoid))&&
    (moves<0||r.moved.includes(moves))
}

export function deviation(a,b){
  let max=0
  for(let j=0;j<a.length;j+=3)max=Math.max(max,(a[j]-b[j])**2+(a[j+1]-b[j+1])**2+(a[j+2]-b[j+2])**2)
  return Math.sqrt(max)
}

export const route=r=>r.hits.map(([i])=>i).join('/')

// Highlight different contact orders first. Within each route prefer stronger
// chain reactions, then spread representatives across different landing zones.
export function rank(rows,order,cellSize){
  const by=(f)=>(a,b)=>f(b)-f(a)||a.id-b.id
  if(order!=='variety'){
    const score={impact:r=>r.shifted,contacts:r=>r.hits.length,far:r=>r.distance,high:r=>r.height,
      deviation:r=>r.deviation||0,id:r=>-r.id}[order]
    return [...rows].sort(by(score))
  }
  const compare=(a,b)=>b.shifted-a.shifted||b.hits.length-a.hits.length||b.height-a.height||a.id-b.id
  const routes=new Set(),bins=new Set(),primary=[],secondary=[],rest=[]
  for(const r of [...rows].sort(compare)){
    const key=route(r), p=r.path
    const bin=key+'@'+Math.floor(p.at(-3)/cellSize)+','+Math.floor(p.at(-1)/cellSize)
    if(!routes.has(key))primary.push(r)
    else if(!bins.has(bin))secondary.push(r)
    else rest.push(r)
    routes.add(key);bins.add(bin)
  }
  return [...primary,...secondary,...rest]
}
