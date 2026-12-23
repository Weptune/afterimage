import R from '@dimforge/rapier3d-compat'
import { measurements } from './measure.js'
import { bindMotion } from './systems.js'

// Rapier handles are floating point values with bit-encoded indices. Preserve
// them through structured cloning. All user-facing references use scene indices.
export function freeze(sim,scene,source){
  const selected=sim.bodies.get(scene.items[source]?.id)
  if(!selected?.isDynamic())throw Error('Choose a dynamic launch object.')
  const dynamic=[],colliders=[]
  scene.items.forEach((item,index)=>{
    const b=sim.bodies.get(item.id)
    if(item.dynamic)dynamic.push([index,b.handle])
    colliders.push([b.collider(0).handle,index])
  })
  return {
    bytes:sim.world.takeSnapshot(),source,handle:selected.handle,dynamic,colliders,
    initial:scene.items.map(i=>i.pos),
    actorHalf:scene.items[source].size.map(v=>v/2),
    names:scene.items.map(i=>i.name),
    apertures:scene.context?.extensions?.apertures??[],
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
export function simulate(frozen,action,seconds,replay=false,substeps=1){
  if(![1,2,4].includes(substeps))throw Error('Unsupported replay rate')
  const world=R.World.restoreSnapshot(frozen.bytes)
  const events=new R.EventQueue(true)
  try{
    if(substeps>1)world.timestep=1/(120*substeps)
    const moving=frozen.dynamic.map(([,h])=>world.getRigidBody(h))
    const motion=frozen.rules&&bindMotion(frozen.rules,frozen.colliders.map(([h])=>world.getCollider(h).parent()))
    const source=world.getRigidBody(frozen.handle)
    const collider=source.collider(0), index=new Map(frozen.colliders)
    collider.setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)
    const relay=frozen.goal?.rules.find(r=>r.kind==='hit'&&r.via!=null)
    const via=relay&&frozen.colliders[relay.via][0]
    const destination=relay&&frozen.colliders[relay.target][0]
    if(relay)world.getCollider(via).setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)
    let relayTick=null
    // Track ordered causal chain contacts ("via" body -> any target in group) on physics substeps!
    const chainRule=frozen.goal?.rules.find(r=>r.kind==='chain')
    const chainViaHandle=chainRule?frozen.colliders[chainRule.via][0]:null
    const chainTargetSet=chainRule?new Set(chainRule.targets.map(t=>frozen.colliders[t][0])):null
    if(chainViaHandle!=null)world.getCollider(chainViaHandle).setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)
    const chainEvents={actorToVia:null,viaToTarget:null,viaTargetIdx:null,directHit:null,directIdx:null}

    const [x,y,z]=action.vel
    source.setLinvel({x,y,z},true)
    const start=source.translation()
    const [hx,hy,hz]=frozen.actorHalf??[.5,.5,.5]
    const apertures=frozen.apertures??[]
    const crossings=[]
    let prevPos={x:start.x,y:start.y,z:start.z}
    const metrics=frozen.goal?measurements(frozen,world):null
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
        // Swept crossing detection across every aperture plane on every physics substep!
        if(apertures.length){
          const cur=source.translation()
          for(const ap of apertures){
            const d0=prevPos.x-ap.plane,d1=cur.x-ap.plane
            if((d0<0&&d1>=0)||(d0>0&&d1<=0)){
              const span=cur.x-prevPos.x
              const alpha=Math.abs(span)>1e-9?(ap.plane-prevPos.x)/span:1
              const yC=prevPos.y+alpha*(cur.y-prevPos.y)
              const zC=prevPos.z+alpha*(cur.z-prevPos.z)
              const yBottom=yC-hy,yTop=yC+hy,zLeft=zC-hz,zRight=zC+hz
              const inside=(yBottom>=ap.yMin-.02)&&(yTop<=ap.yMax+.02)&&(zLeft>=ap.zMin-.02)&&(zRight<=ap.zMax+.02)
              const overTop=yBottom>=(ap.wallTop??ap.yMax)-.05
              crossings.push({
                id:ap.id,name:ap.name,tick:(step-1+alpha)/substeps,
                inside,overTop,
                yBottom:Number(yBottom.toFixed(3)),yTop:Number(yTop.toFixed(3)),z:Number(zC.toFixed(3))
              })
            }
          }
          prevPos={x:cur.x,y:cur.y,z:cur.z}
        }
      }
      if(tick%4===0){
        const p=source.translation()
        metrics?.sample(p)
        path[pi++]=p.x;path[pi++]=p.y;path[pi++]=p.z
        height=Math.max(height,p.y-start.y)
      }
      if(poses&&tick%2===0)record()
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
    if(metrics)row.score=metrics.evaluate(row,last,relayTick,crossings,chainEvents)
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
