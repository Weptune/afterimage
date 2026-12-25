import {halton,launches} from './branches.js'
import {resolveLiveApertures} from './apertures.js'

const rad=Math.PI/180
const clip=(x,min,max)=>Math.max(min,Math.min(max,x))
const wrap=a=>((a+180)%360+360)%360-180
const speed=r=>Math.hypot(...r.vel)
export const bestFirst=(a,b)=>b.score.passed-a.score.passed||a.score.loss-b.score.loss||speed(a)-speed(b)||a.id-b.id

function aimPoints(world,goal){
  const origin=world.items[goal.actor].pos
  const result=[]
  for(const r of goal.rules){
    if(r.kind==='avoid'||r.kind==='avoidAll'||r.kind==='avoidAperture')continue
    if(r.kind==='inside'&&r.bounds){
      const b=r.bounds
      const cx=(b.xMin+b.xMax)*.5, cy=r.cavity?(b.yMin+b.yMax)*.5:b.yMax+.45, cz=(b.zMin+b.zMax)*.5
      const x=cx-origin[0], y=cy-origin[1], z=cz-origin[2]
      result.push({x,y,z,d:Math.hypot(x,z),heading:Math.atan2(z,x)/rad,deadline:r.deadline,v:[0,0,0],dynamic:false})
      continue
    }
    if(r.kind==='through'&&r.apertures?.length){
      const list=resolveLiveApertures(world)
      const ap=list.find(a=>a.id===r.apertures[0]&&a.valid!==false)
      if(ap){
        const ax=ap.axis??0
        const cx=ax===0?ap.plane:(ap.xMin+ap.xMax)*.5
        const cy=ax===1?(ap.plane+.55):(ap.yMin+ap.yMax)*.5
        const cz=ax===2?ap.plane:(ap.zMin+ap.zMax)*.5
        const x=cx-origin[0], y=cy-origin[1], z=cz-origin[2]
        result.push({x,y,z,d:Math.hypot(x,z),heading:Math.atan2(z,x)/rad,deadline:r.deadline,v:[0,0,0],dynamic:false})
      }
      continue
    }
    if(r.kind==='crossGap'){
      const ax=r.axis??0,dir=r.dir??1
      const farCoord=dir>=0?(Math.max(r.gapMin,r.gapMax)+.8):(Math.min(r.gapMin,r.gapMax)-.8)
      const cx=ax===0?farCoord:origin[0], cz=ax===2?farCoord:origin[2]
      const x=cx-origin[0], y=(r.groundY??0)+1.2-origin[1], z=cz-origin[2]
      result.push({x,y,z,d:Math.hypot(x,z),heading:Math.atan2(z,x)/rad,deadline:r.deadline,v:[0,0,0],dynamic:false})
      continue
    }
    if(r.kind==='offSupport'||r.kind==='onSurface'){
      const subjList=Array.isArray(r.subjects)&&r.subjects.length?r.subjects:(r.subject!=null?[r.subject]:[])
      const focusIds=subjList.filter(idx=>idx!==goal.actor)
      if(!focusIds.length){
        const fallback=typeof r.surface==='number'?r.surface:r.support
        if(fallback!=null)focusIds.push(fallback)
      }
      for(const idx of focusIds.slice(0,4)){
        const item=world.items[idx]
        if(!item)continue
        const [x,y,z]=item.pos.map((v,j)=>v-origin[j])
        result.push({x,y,z,d:Math.hypot(x,z),heading:Math.atan2(z,x)/rad,deadline:r.deadline,v:item.vel,dynamic:item.dynamic})
      }
      continue
    }
    if(r.kind==='chain'&&Array.isArray(r.sequence)&&r.sequence.length){
      const nextIdx=r.sequence.find(i=>i!==goal.actor)
      if(nextIdx!=null&&world.items[nextIdx]){
        const item=world.items[nextIdx]
        const [x,y,z]=item.pos.map((v,j)=>v-origin[j])
        result.push({x,y,z,d:Math.hypot(x,z),heading:Math.atan2(z,x)/rad,deadline:r.deadline,v:item.vel,dynamic:item.dynamic})
      }
      continue
    }
    if(r.kind==='afterEvent'){
      for(const idx of [r.subject,r.target]){
        const item=world.items[idx]
        if(!item)continue
        const [x,y,z]=item.pos.map((v,j)=>v-origin[j])
        result.push({x,y,z,d:Math.hypot(x,z),heading:Math.atan2(z,x)/rad,deadline:r.deadline,v:item.vel,dynamic:item.dynamic})
      }
      continue
    }
    const ids=r.kind==='chain'&&r.via!=null?[r.via,...(r.targets||[])]:(r.targets||(r.target==null?[]:[r.target]))
    const points=ids.map(i=>{
      const item=world.items[i]
      const [x,y,z]=item.pos.map((v,j)=>v-origin[j])
      return {x,y,z,d:Math.hypot(x,z),heading:Math.atan2(z,x)/rad,deadline:r.deadline,v:item.vel,dynamic:item.dynamic}
    }).sort((a,b)=>a.d-b.d)
    result.push(...points.slice(0,4))
  }
  return result
}

export function automaticLimits(world,goal,seconds){
  const points=aimPoints(world,goal)
  const g=Math.abs(world.gravity)
  const travel=Math.max(0,...goal.rules.filter(r=>r.kind==='travel').map(r=>r.value))
  const rise=Math.max(0,...goal.rules.filter(r=>r.kind==='rise').map(r=>r.value))
  const d=Math.max(travel,...points.map(p=>p.d))
  const reach=Math.max(d/seconds,...points.map(p=>p.d/Math.min(seconds,p.deadline||seconds)))
  const height=Math.max(rise,...points.map(p=>p.y))
  const scale=Math.sqrt(g*Math.max(d,1))
  const max=Math.ceil(Math.max(8,reach*2,scale*1.8))
  const up=Math.ceil(Math.max(5,scale,Math.sqrt(2*g*height)*1.35,2*height/seconds))
  return {min:0,max:Math.min(1000,max),down:-Math.min(1000,Math.ceil(up*.4)),up:Math.min(1000,up),
    heading:Math.round(points[0]?.heading||0),spread:180}
}

// "Roll the ball" and "push the box" ask for a level push. Throwing it over everything is a different answer.
export function levelPush(text){
  // "The bowl" and "a slide" are things here, not ways to move.
  const s=String(text??'').replace(/\b(?:the|a|an|this|that|each|every|one|my|your|its)\s+(?:(?:[\w-]+\s+){0,2}?bowls?|slide|roll)\b/gi,'it')
  return /\b(?:roll|push|slide|shove|putt|nudge|bowl|sweep|flick)(?:s|es|ed|ing)?\b/i.test(s)&&!/\b(?:throw|toss|kick|lob|launch|jump|chip|fling|hop)(?:e|s|es|ped|ed|ping|ing)?\b/i.test(s)
}

// First explore full bounds and ballistic intercepts. After each barrier, refine
// around several good launches. IDs and samples are independent of worker timing.
export function planner(world,goal,p,proposals=[],refinements=0){
  const {min,max,down,up,heading,spread,count,seconds}=p
  const original=world.items[goal.actor].vel
  const broad=launches(refinements?{...p,count:Math.ceil(count/2)+refinements}:p,original)
  const points=aimPoints(world,goal)
  const budget=[Math.ceil(count/2),refinements||Math.ceil(count/4),Math.floor(count/4)]
  const used=new Set()
  let cursor=0
  const key=v=>v.map(x=>Math.fround(x)||0).join('/')
  const action=(s,h,y)=>{
    const a=(heading+clip(wrap(h-heading),-spread,spread))*rad
    return [Math.cos(a)*clip(s,min,max),clip(y,down,up),Math.sin(a)*clip(s,min,max)]
  }
  function aimed(j){
    const t=points[(j-1)%points.length]
    const k=Math.ceil(j/points.length)
    const horizon=Math.min(seconds,t.deadline||seconds)
    const minTime=Math.min(horizon,t.d/(max||1))
    const time=clip(minTime+(horizon-minTime)*halton(k,2)**2,.01,horizon)
    const [vx,vy,vz]=t.dynamic?t.v:[0,0,0]
    const x=t.x/time+vx,z=t.z/time+vz
    const direct=Math.atan2(z,x)/rad
    if(k%3===0)return action(min+(max-min)*halton(k,5),t.heading+(halton(k,7)-.5)*24,down+(up-down)*halton(k,3))
    if(k%3===1)return action(Math.hypot(x,z),direct,t.y/time+vy+world.gravity*time*.5)
    return action(min+(max-min)*halton(k,2),t.heading,k%2===0?0:halton(k,3)*up)
  }
  return (round,rows)=>{
    const sorted=rows.filter(r=>r.id).sort(bestFirst)
    const parents=sorted.slice(0,6)
    const routes=new Set(parents.map(r=>r.hits.map(h=>h[0]).join('/')))
    for(const r of sorted){
      const route=r.hits.map(h=>h[0]).join('/')
      if(!routes.has(route)){parents.push(r);routes.add(route)}
      if(parents.length>=10)break
    }
    const actions=[]
    for(let j=0;j<budget[round];j++){
      const id=cursor++
      let vel=broad[id].vel
      if(round===0){
        if(id&&proposals[id-1])vel=proposals[id-1]
        else if(id&&points.length&&id%4!==0)vel=aimed(id-Math.floor(id/4))
      }else if(j%9!==8&&parents.length){
        const [x,y,z]=parents[j%parents.length].vel
        const radius=round===1?.17:.045
        const h=Math.atan2(z,x)/rad
        vel=action(Math.hypot(x,z)+(halton(id,2)*2-1)*(max-min)*radius,
          h+(halton(id,3)*2-1)*Math.min(spread,70)*radius,y+(halton(id,5)*2-1)*(up-down)*radius)
      }
      if(used.has(key(vel)))vel=broad[id].vel
      used.add(key(vel))
      actions.push({id,vel})
    }
    return actions
  }
}
