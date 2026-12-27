import { collidersOf } from './physics.js'
// Search for goals that one push cannot reach: ordered pushes of the actor.
//
//   planPushes(world, goal, {maxPushes, seconds, seed, onProgress, signal}) -> Promise<{
//     solved,      true only if the whole plan, replayed from the start, passes at 120, 240 and 480 Hz
//     pushes,      [{vel:[x,y,z], at}]  at = s from the start. vel replaces the actor's velocity (m/s).
//                  Empty unless solved. The best failed plan is in closest.
//     seconds,     length of the plan. Goals are checked at this time, at least stepSeconds after the last push.
//     checks,      [{hz, pass, tests:[{pass, detail}]}] for the three replays
//     oddness,     0 when every push goes where it points and nothing is bounced off. See oddness().
//     robustness,  {tried, passed}: near copies of the plan (about 1.5% different) that also pass at 120 Hz
//     closest,     {pushes, seconds, remaining, checks} the plan that got furthest. remaining = metres of open path
//                  left, or null if there is no open path
//     reason,      one plain sentence
//     stats }>     steps, rollouts, elapsed, passed120, ratesDisagree, gridCells, ...
//
// world   A scene, as the rest of the app uses it: {gravity, floor, items, systems?, context?}
// goal    {actor, rules} from compileScenario(), or a sentence plus options.actor.
// options maxPushes 3 (1 to 5), seconds 60 (wall clock), seed 1, signal (AbortSignal),
//         onProgress({elapsed, seconds, steps, rollouts, depth, remaining, passed120, pushes}),
//         stepSeconds 4 (longest wait after a push), limits {max, down, up} m/s,
//         maxSteps (physics steps, for repeatable runs), assets (Map, for imported meshes).
//
// Runs in a page, a worker or Node: no DOM. Call await initPhysics() first. It yields about every
// 40 ms, so an abort or a cancel message gets through. For more cores, start one worker per seed
// and keep the first solved result.
//
// When a push happens: once the actor has nearly settled, or after 1, 2 or stepSeconds seconds. All of
// these fall on 1/30 s ticks, so a push lands on the same instant at every replay rate.
//
// Every step continues from a Rapier snapshot of the state the last one left (all bodies, joints
// and contacts) plus the goal's own record of hits, crossings and motion. Movers and fields depend only on
// the state and the clock. plan-search.test.mjs checks that a replay from the start is identical bit for bit.
//
// replayPlan(frozen, plan, {substeps, poses}) returns the same row as simulate() in branches.js,
// so a one-push plan is exactly one launch. prepare(world, actor, goal) makes the frozen start.
import R from '@dimforge/rapier3d-compat'
import {Euler,Quaternion} from 'three'
import {Simulation} from './runtime.js'
import {freeze,halton} from './branches.js'
import {measurements} from './measure.js'
import {bindMotion} from './systems.js'
import {automaticLimits} from './planner.js'
import {compileScenario} from './scenario.js'

const HZ=120,SAMPLE=4
const rad=Math.PI/180
const none={x:0,y:0,z:0,w:1}
const clip=(x,a,b)=>Math.max(a,Math.min(b,x))
const arr=p=>[p.x,p.y,p.z]
const vec=p=>({x:p[0],y:p[1],z:p[2]})
const gap=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])
const now=()=>performance.now()
function random(seed){
  let a=(seed>>>0)+0x6d2b79f5
  return ()=>{
    a=a+0x6d2b79f5|0
    let t=Math.imul(a^a>>>15,1|a)
    t=t+Math.imul(t^t>>>7,61|t)^t
    return ((t^t>>>14)>>>0)/4294967296
  }
}

export function prepare(world,actor,goal=null,assets=new Map()){
  // Only the orientation of a view is read, so no meshes are built here.
  const views=new Map(world.items.map(o=>[o.id,
    {quaternion:new Quaternion().setFromEuler(new Euler(...o.rot.map(v=>v*rad),'XYZ'))}]))
  const sim=new Simulation(world,assets,views)
  try{return {...freeze(sim,world,actor),goal}}finally{sim.free()}
}

// ---- One run of the physics, which can be saved at any 1/30 s tick and continued ----

function halfExtents(kind,h,q){
  if(kind==='Ball')return [h[0],h[0],h[0]]
  const {x,y,z,w}=q
  const m=[[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]]
  return m.map(r=>Math.abs(r[0])*h[0]+Math.abs(r[1])*h[1]+Math.abs(r[2])*h[2])
}
const slab=(ap,j)=>{
  const k='xyz'[j],on=(ap.axis??0)===j
  return [ap[k+'Min']??(on?ap.plane-.14:undefined),ap[k+'Max']??(on?ap.plane+.14:undefined)]
}
const sideOf=(c,h,[a,b])=>c+h<=a+1e-4?-1:c-h>=b-1e-4?1:0
function fits(ap,ax,c,h,ball){
  let s=h
  if(ball){
    const [a,b]=slab(ap,ax),d=c[ax]<a?a-c[ax]:c[ax]>b?c[ax]-b:0
    const r=d<h[ax]?Math.sqrt(Math.max(0,h[ax]*h[ax]-d*d)):0
    s=[r,r,r]
  }
  for(let k=0;k<3;k++){
    if(k===ax)continue
    const [a,b]=slab(ap,k)
    if(c[k]-s[k]<a-.025||c[k]+s[k]>b+.025)return false
  }
  return true
}
const short=x=>Number(x.toFixed(3))
// The same passage rules as simulate() in branches.js, but with state that can be copied.
function crossOpenings(s,frozen,openings,cur,curH,substeps){
  const ball=(frozen.actorKind??'Ball')==='Ball',prev=s.prev,prevH=s.prevH
  const t0=(s.step-1)/substeps,t1=s.step/substeps
  openings.forEach((ap,n)=>{
    const ax=ap.axis??0,range=slab(ap,ax),a0=prev[ax],a1=cur[ax]
    const was=sideOf(a0,prevH[ax],range),is=sideOf(a1,curH[ax],range)
    const top=ap.wallTop??ap.yMax,d0=a0-ap.plane,d1=a1-ap.plane
    let plane=null
    if((d0<0&&d1>=0)||(d0>0&&d1<=0)){
      const span=a1-a0,f=Math.abs(span)>1e-9?clip((ap.plane-a0)/span,0,1):1
      const c=prev.map((v,k)=>v+f*(cur[k]-v)),h=prevH.map((v,k)=>v+f*(curH[k]-v))
      const at=c.map((v,k)=>k===ax?ap.plane:v)
      plane={tick:t0+f/substeps,dir:a1>=a0?1:-1,yBottom:c[1]-h[1],yTop:c[1]+h[1],z:c[2],
        inside:fits(ap,ax,at,h,ball),overTop:ax!==1&&c[1]-h[1]>=top-.05}
    }
    const add=(e,b,t,z)=>s.crossings.push({id:ap.id,name:ap.name,axis:ax,...e,yBottom:short(b),yTop:short(t),z:short(z)})
    const lo=cur[1]-curH[1],hi=cur[1]+curH[1]
    if(was!==0&&is===-was){
      const inside=plane?plane.inside:fits(ap,ax,prev.map((v,k)=>(v+cur[k])/2),curH,ball)
      const over=ax!==1&&(plane?plane.overTop:lo>=top-.05)
      add({dir:is,enterTick:t0,exitTick:t1,planeTick:plane?plane.tick:t1,tick:t1,
        inside,enteredInside:inside,complete:true,overTop:!inside&&over},
        plane?plane.yBottom:lo,plane?plane.yTop:hi,plane?plane.z:cur[2])
      s.active[n]=null
    }else if(was!==0&&is===0){
      const inside=fits(ap,ax,cur,curH,ball)
      s.active[n]={side:was,enterTick:t1,inBounds:inside,enteredInside:inside,lo,hi,z:cur[2],plane}
    }else if(was===0&&is===0&&s.active[n]){
      const a=s.active[n],inside=fits(ap,ax,cur,curH,ball)
      a.inBounds=a.inBounds&&inside
      a.enteredInside=a.enteredInside||inside
      a.lo=Math.min(a.lo,lo);a.hi=Math.max(a.hi,hi);a.z=cur[2]
      if(plane)a.plane=plane
    }else if(was===0&&is!==0){
      const a=s.active[n]
      if(a){
        if(plane)a.plane=plane
        const g=is===1?-1:1,f0=a0+g*prevH[ax],f1=a1+g*curH[ax]
        const f=Math.abs(f1-f0)>1e-9?clip(((is===1?range[1]:range[0])-f0)/(f1-f0),0,1):1
        const exitTick=t0+f/substeps,p=a.plane,complete=is===-a.side
        const inside=complete&&a.inBounds&&(p?p.inside:true)
        const over=ax!==1&&!inside&&Boolean(p?.overTop||a.lo>=top-.05)
        add({dir:complete?is:0,enterTick:a.enterTick,exitTick,planeTick:p?p.tick:exitTick,tick:over&&p?p.tick:exitTick,
          inside,enteredInside:a.enteredInside,complete,turnedBack:!complete,overTop:over},
          p?p.yBottom:a.lo,p?p.yTop:a.hi,p?p.z:a.z)
        s.active[n]=null
      }
    }else if(plane)add({dir:plane.dir,enterTick:plane.tick,exitTick:plane.tick,planeTick:plane.tick,tick:plane.tick,
      inside:false,enteredInside:plane.inside,complete:false,overTop:plane.overTop},plane.yBottom,plane.yTop,plane.z)
  })
}

// measure.js keeps its running record in closures. Log what it reads, so that a
// continued run can feed the same readings to a new set of measurements.
class Measured{
  constructor(frozen,world,saved){
    this.world=world
    this.bodies=new Map()
    this.past=null
    this.log=saved?[...saved.log]:[]
    const body=handle=>{
      if(!this.bodies.has(handle)){
        const live=world.getRigidBody(handle),n=this.bodies.size
        this.bodies.set(handle,{
          translation:()=>this.past?{x:this.past[n*7],y:this.past[n*7+1],z:this.past[n*7+2]}:live.translation(),
          rotation:()=>this.past?{x:this.past[n*7+3],y:this.past[n*7+4],z:this.past[n*7+5],w:this.past[n*7+6]}:live.rotation(),
          linvel:()=>live.linvel(),collider:i=>live.collider(i),numColliders:()=>live.numColliders(),live
        })
      }
      return this.bodies.get(handle)
    }
    let touches=null
    const facade={
      getRigidBody:body,
      getCollider:h=>({parent:()=>body(world.getCollider(h).parent().handle)}),
      contactPair:(a,b,f)=>{
        if(touches){if(touches[this.touch++])f({numSolverContacts:()=>1});return}
        if(!this.stepping){world.contactPair(a,b,f);return}
        let hit=0
        world.contactPair(a,b,(m,flip)=>{if(m.numSolverContacts())hit=1;f(m,flip)})
        this.touched.push(hit)
      }
    }
    // Bodies must be known in a fixed order before any past pose can be read.
    const order=saved?.order
    if(order){for(const h of order)body(h);this.past=saved.first}
    this.m=measurements(frozen,facade)
    if(order){
      for(const [tick,poses,contact] of saved.log){
        this.past=poses
        if(tick===null)this.m.sample(facade.getRigidBody(frozen.handle).translation())
        else{touches=contact;this.touch=0;this.m.step(tick)}
      }
      this.past=touches=null
      this.first=saved.first
    }else this.first=this.poses()
    this.hasStep=Boolean(this.m.step)
  }
  poses(){
    const out=new Float32Array(this.bodies.size*7)
    let i=0
    for(const {live} of this.bodies.values()){
      const p=live.translation(),q=live.rotation()
      out.set([p.x,p.y,p.z,q.x,q.y,q.z,q.w],i);i+=7
    }
    return out
  }
  step(tick,keep){
    this.stepping=true;this.touched=[]
    this.m.step(tick)
    this.stepping=false
    if(keep)this.log.push([tick,this.poses(),this.touched])
  }
  sample(p,keep){
    this.m.sample(p)
    if(keep)this.log.push([null,this.poses(),null])
  }
  save(){return {order:[...this.bodies.keys()],first:this.first,log:this.log.slice()}}
}

const copyMap=m=>new Map(m)
export class PlanRun{
  // saved comes from save(). keep:false skips the log when the run will not be continued.
  constructor(frozen,{substeps=1,saved=null,poses=false,keep=true,counter=null}={}){
    if(![1,2,4].includes(substeps))throw Error('Unsupported replay rate')
    if(saved&&substeps!==1)throw Error('A saved run continues at 120 Hz')
    this.frozen=frozen;this.substeps=substeps;this.keep=keep;this.counter=counter
    this.world=R.World.restoreSnapshot(saved?.bytes??frozen.bytes)
    this.events=new R.EventQueue(true)
    if(substeps>1)this.world.timestep=1/(HZ*substeps)
    const w=this.world
    this.moving=frozen.dynamic.map(([,h])=>w.getRigidBody(h))
    this.motion=frozen.rules&&bindMotion(frozen.rules,frozen.colliders.map(([h])=>w.getCollider(h).parent()))
    this.actor=w.getRigidBody(frozen.handle)
    this.collider=this.actor.collider(0).handle
    this.index=new Map(frozen.colliders)
    this.main=new Map(frozen.pieces)
    this.openings=(frozen.apertures??[]).filter(a=>a.valid!==false)
    const rules=frozen.goal?.rules??[],handle=i=>frozen.colliders[i]?.[0]
    const listen=h=>{for(const c of collidersOf(w.getCollider(h).parent()))c.setActiveEvents(R.ActiveEvents.COLLISION_EVENTS)}
    listen(this.collider)
    const relay=rules.find(r=>r.kind==='hit'&&r.via!=null)
    this.relay=relay&&[handle(relay.via),handle(relay.target)]
    if(relay)listen(this.relay[0])
    const chain=rules.find(r=>r.kind==='chain'&&r.via!=null)
    this.chain=chain&&{rule:chain,via:handle(chain.via),targets:new Set(chain.targets.map(handle))}
    if(chain)listen(this.chain.via)
    this.linked=new Set()
    for(const r of rules){
      for(const i of [...(Array.isArray(r.causedBy)?r.causedBy:[]),...(r.kind==='chain'&&Array.isArray(r.sequence)?r.sequence:[])]){
        const h=handle(i)
        if(h!=null){this.linked.add(h);listen(h)}
      }
    }
    if(saved)this.s={...saved.s,hits:[...saved.s.hits],crossings:[...saved.s.crossings],pairs:copyMap(saved.s.pairs),
      chain:{...saved.s.chain},active:saved.s.active.map(a=>a&&{...a}),path:[...saved.s.path]}
    else{
      const start=arr(this.actor.translation())
      this.s={step:0,start,prev:start,prevH:halfExtents(frozen.actorKind??'Ball',frozen.actorHalf??[.5,.5,.5],this.actor.rotation()),
        hits:[],crossings:[],active:this.openings.map(()=>null),relayTick:null,height:0,calm:0,path:[],pairs:new Map(),
        chain:{actorToVia:null,viaToTarget:null,viaTargetIdx:null,directHit:null,directIdx:null}}
    }
    this.measured=frozen.goal?new Measured(frozen,w,saved?.measured):null
    this.record=poses?[]:null
    if(!saved)this.sample()
  }
  get tick(){return this.s.step/this.substeps}
  get at(){return this.tick/HZ}
  push(vel){this.actor.setLinvel(vec(vel),true);this.s.calm=0}
  sample(){
    const p=this.actor.translation(),s=this.s
    this.measured?.sample(p,this.keep)
    s.path.push(p.x,p.y,p.z)
    s.height=Math.max(s.height,p.y-s.start[1])
    const v=this.actor.linvel(),w=this.actor.angvel()
    const slow=Math.hypot(v.x,v.y,v.z)<.12&&Math.hypot(w.x,w.y,w.z)*Math.max(...(this.frozen.actorHalf??[.5]))<.2
    s.calm=slow?s.calm+1:0
  }
  poses(){
    for(const b of this.moving){
      const p=b.translation(),q=b.rotation()
      this.record.push(p.x,p.y,p.z,q.x,q.y,q.z,q.w)
    }
  }
  advance(){
    const s=this.s,w=this.world,step=++s.step,tick=step/this.substeps
    this.motion?.(w.timestep,(step-1)*w.timestep)
    w.step(this.events)
    if(this.counter)this.counter.steps++
    this.events.drainCollisionEvents((a,b,began)=>{if(began)this.contact(this.main.get(a)??a,this.main.get(b)??b,tick)})
    if(this.openings.length){
      const cur=arr(this.actor.translation()),h=halfExtents(this.frozen.actorKind??'Ball',this.frozen.actorHalf??[.5,.5,.5],this.actor.rotation())
      crossOpenings(s,this.frozen,this.openings,cur,h,this.substeps)
      s.prev=cur;s.prevH=h
    }
    if(this.measured?.hasStep)this.measured.step(tick,this.keep)
    if(tick%SAMPLE===0)this.sample()
    if(this.record&&tick%2===0)this.poses()
  }
  contact(a,b,tick){
    const s=this.s,{index,collider}=this
    if(this.linked.size&&this.linked.has(a)&&this.linked.has(b)){
      const i=index.get(a),j=index.get(b)
      if(i!==undefined&&j!==undefined&&i!==j){
        const k=i<j?i+':'+j:j+':'+i
        if(!s.pairs.has(k))s.pairs.set(k,tick)
      }
    }
    if(this.chain&&s.chain.viaToTarget===null){
      const {via,targets}=this.chain
      if((a===via&&targets.has(b))||(b===via&&targets.has(a))){
        s.chain.viaToTarget=tick
        s.chain.viaTargetIdx=index.get(a===via?b:a)
      }
    }
    if(a!==collider&&b!==collider){
      if(this.relay?.includes(a)&&this.relay.includes(b))s.relayTick??=tick
      return
    }
    const other=index.get(a===collider?b:a)
    if(other===undefined||s.hits.some(h=>h[0]===other))return
    s.hits.push([other,tick])
    if(this.chain){
      if(other===this.chain.rule.via)s.chain.actorToVia??=tick
      if(this.chain.rule.targets.includes(other)&&s.chain.directHit===null){s.chain.directHit=tick;s.chain.directIdx=other}
    }
  }
  score(){
    if(!this.measured)return null
    const s=this.s,last=this.actor.translation()
    const row={hits:s.hits,height:s.height,distance:Math.hypot(last.x-s.start[0],last.z-s.start[2])}
    return this.measured.m.evaluate(row,last,s.relayTick,s.crossings,s.chain,s.pairs)
  }
  // Some misses are final. Stop paying for them.
  doomed(){
    const {hits,step}=this.s,rules=this.frozen.goal?.rules??[],seen=new Map(hits)
    const open=(r)=>r.apertures.filter(id=>!this.s.crossings.some(c=>c.id===id&&c.complete&&c.inside)).length
    return rules.some(r=>
      r.kind==='avoid'?seen.has(r.target):
      r.kind==='avoidAll'?r.targets.some(i=>seen.has(i)):
      r.kind==='avoidAperture'?r.scope==='always'&&this.s.crossings.some(c=>r.apertures.includes(c.id)&&(c.inside||c.enteredInside)):
      r.kind==='hit'?(r.via!=null&&seen.has(r.target))||(r.after!=null&&seen.has(r.target)&&!(seen.get(r.after)<seen.get(r.target)))||
        (r.deadline!=null&&r.via==null&&!(seen.get(r.target)<=r.deadline*HZ)&&(seen.has(r.target)||step/this.substeps>r.deadline*HZ)):
      r.kind==='chain'?this.s.chain.directHit!==null:
      r.kind==='through'?r.boundKind==='hit'&&seen.has(r.boundTarget)&&open(r)>0:false)
  }
  settled(){return this.s.calm>=4}
  save(){
    const s=this.s
    return {bytes:this.world.takeSnapshot(),measured:this.measured?.save(),s:{...s,hits:[...s.hits],crossings:[...s.crossings],
      pairs:copyMap(s.pairs),chain:{...s.chain},active:s.active.map(a=>a&&{...a}),path:[...s.path]}}
  }
  finish(){
    const {s,frozen}=this,crossings=[...s.crossings]
    this.openings.forEach((ap,n)=>{
      const a=s.active[n]
      if(a)crossings.push({id:ap.id,name:ap.name,dir:0,enterTick:a.enterTick,exitTick:this.tick,
        planeTick:a.plane?.tick??a.enterTick,tick:a.enterTick,inside:false,enteredInside:a.enteredInside,complete:false,
        incompleteAtEnd:true,overTop:false,yBottom:short(a.lo),yTop:short(a.hi),z:short(a.z)})
    })
    const end=new Float32Array(this.moving.length*7),moved=[]
    this.moving.forEach((b,j)=>{
      const p=b.translation(),q=b.rotation(),i=frozen.dynamic[j][0]
      end.set([p.x,p.y,p.z,q.x,q.y,q.z,q.w],j*7)
      if(i!==frozen.source&&gap(arr(p),frozen.initial[i])>=.05)moved.push(i)
    })
    if(!end.every(Number.isFinite))throw Error('Unstable simulation. Check collision shapes, overlap and launch speeds.')
    let checksum=2166136261
    for(const word of new Uint32Array(end.buffer))checksum=Math.imul(checksum^word,16777619)
    const last=this.actor.translation()
    const saved=s.crossings
    s.crossings=crossings
    const score=this.score()
    s.crossings=saved
    return {checksum,hits:s.hits,moved,shifted:moved.length,height:s.height,
      distance:Math.hypot(last.x-s.start[0],last.z-s.start[2]),path:new Float32Array(s.path),
      poses:this.record&&new Float32Array(this.record),end,
      ...(this.openings.length?{crossings}:{}),...(this.chain?{chain:s.chain}:{}),...(score?{score}:{})}
  }
  free(){this.events.free();this.world.free()}
}

// plan = {pushes:[{vel,at}], seconds}
export function replayPlan(frozen,plan,{substeps=1,poses=false,counter=null}={}){
  const run=new PlanRun(frozen,{substeps,poses,keep:false,counter})
  try{
    const pushes=plan.pushes.map(p=>({vel:p.vel,step:Math.round(p.at*30)*SAMPLE*substeps}))
    const end=Math.round(plan.seconds*30)*SAMPLE*substeps
    let k=0
    const due=()=>{while(k<pushes.length&&pushes[k].step===run.s.step)run.push(pushes[k++].vel)}
    due()
    if(run.record)run.poses()
    while(run.s.step<end){run.advance();due()}
    return {id:plan.id??0,vel:plan.pushes[0]?.vel??[0,0,0],pushes:plan.pushes,seconds:plan.seconds,...run.finish()}
  }finally{run.free()}
}

export function checkPlan(frozen,plan,{counter=null,stopEarly=false}={}){
  const checks=[]
  // The search has already seen 120 Hz pass, so a quick no is most likely at the other rates.
  for(const substeps of stopEarly?[2,4,1]:[1,2,4]){
    const row=replayPlan(frozen,plan,{substeps,counter})
    checks.push({hz:HZ*substeps,pass:row.score.pass,tests:row.score.tests.map(t=>({pass:t.pass,detail:t.detail}))})
    if(stopEarly&&!row.score.pass)break
  }
  return checks.sort((a,b)=>a.hz-b.hz)
}

// ---- Open space, and the distance through it to each part of the goal ----

export class Space{
  constructor(frozen,rules){
    this.frozen=frozen
    const w=this.world=R.World.restoreSnapshot(frozen.bytes)
    w.updateSceneQueries()
    const r=this.radius=Math.min(...frozen.actorHalf)
    const actor=frozen.initial[frozen.source]
    const lo=[...actor],hi=[...actor]
    const include=(p,m)=>p.forEach((v,k)=>{lo[k]=Math.min(lo[k],v-m[k]);hi[k]=Math.max(hi[k],v+m[k])})
    const live=w=>frozen.colliders.map(([h])=>w.getCollider(h))
    live(w).forEach((c,i)=>{
      const p=arr(c.translation()),q=c.rotation(),h=halfExtents(frozen.kinds[i]==='Ball'?'Ball':'Box',frozen.sizes[i].map(v=>v/2),q)
      if(Math.max(...h)<40)include(p,h)
    })
    for(const rule of rules)if(rule.bounds){
      const b=rule.bounds
      include([b.xMin,b.yMin,b.zMin],[0,0,0]);include([b.xMax,b.yMax,b.zMax],[0,0,0])
    }
    const margin=2*r+.6
    this.lo=[lo[0]-margin,(frozen.floor?0:lo[1])+r,lo[2]-margin]
    this.hi=[hi[0]+margin,Math.max(hi[1]+1.2*r,this.lo[1]+.1),hi[2]+margin]
    let c=clip(r*.7,.12,.3)
    const size=()=>this.lo.map((v,k)=>Math.max(1,Math.ceil((this.hi[k]-v)/c)+1))
    while(size().reduce((a,b)=>a*b)>36000)c*=1.12
    this.cell=c
    this.n=size()
    const [nx,ny,nz]=this.n,total=nx*ny*nz
    // 0 open, 1 a movable body is there, 2 blocked
    this.kind=new Uint8Array(total)
    const never=new Set(rules.flatMap(x=>x.kind==='avoid'?[x.target]:x.kind==='avoidAll'?x.targets:[]))
    const index=new Map(frozen.colliders),dynamic=new Set(frozen.dynamic.map(([i])=>i))
    const shape=new R.Ball(r*.85),body=w.getRigidBody(frozen.handle)
    const shut=rules.filter(x=>x.kind==='avoidAperture').flatMap(x=>x.apertures.map(id=>frozen.apertures.find(a=>a.id===id))).filter(Boolean)
    for(let i=0;i<total;i++){
      const p=this.point(i)
      let k=0
      w.intersectionsWithShape(vec(p),none,shape,other=>{
        const id=index.get(other.handle)
        k=Math.max(k,id!==undefined&&dynamic.has(id)&&!never.has(id)?1:2)
        return k<2
      },undefined,undefined,undefined,body)
      if(k<2&&shut.some(a=>[0,1,2].every(j=>{const [x,y]=slab(a,j);return p[j]>=x&&p[j]<=y})))k=2
      this.kind[i]=k
    }
    // Neighbours, with climbing dearer than rolling and falling cheap.
    this.near=[]
    for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++)for(let z=-1;z<=1;z++)if(x||y||z){
      const flat=Math.hypot(x,z)*c
      // Fields grow outward from the goal, so +y here is a drop for the actor.
      this.near.push([x,y,z,(x*ny+y)*nz+z,flat+(y<0?2.2*c:y>0?.4*c:0)])
    }
    this.fields=new Map()
  }
  point(i){
    const [,ny,nz]=this.n,z=i%nz,y=(i-z)/nz%ny,x=Math.floor(i/(ny*nz))
    return [this.lo[0]+x*this.cell,this.lo[1]+y*this.cell,this.lo[2]+z*this.cell]
  }
  coords(p){return p.map((v,k)=>clip(Math.round((v-this.lo[k])/this.cell),0,this.n[k]-1))}
  id(x,y,z){return (x*this.n[1]+y)*this.n[2]+z}
  // Distance along open space from every cell to the seeds.
  flood(seeds){
    const total=this.kind.length,d=new Float32Array(total).fill(Infinity),[nx,ny,nz]=this.n
    const width=this.cell*.5,buckets=[]
    const put=(i,x)=>{const v=d[i]=Math.fround(x);(buckets[Math.floor(v/width)]??=[]).push(i)}
    for(const i of seeds)put(i,0)
    for(let b=0;b<buckets.length;b++){
      const list=buckets[b]
      if(!list)continue
      for(let j=0;j<list.length;j++){
        const i=list[j],v=d[i]
        if(Math.floor(v/width)!==b)continue
        const z=i%nz,y=(i-z)/nz%ny,x=Math.floor(i/(ny*nz))
        for(const [dx,dy,dz,o,cost] of this.near){
          const X=x+dx,Y=y+dy,Z=z+dz
          if(X<0||Y<0||Z<0||X>=nx||Y>=ny||Z>=nz)continue
          const n=i+o,k=this.kind[n]
          if(k===2)continue
          const next=v+cost*(k?3:1)
          if(next<d[n]-1e-6)put(n,next)
        }
      }
      buckets[b]=null
    }
    return d
  }
  at(d,p){
    const [x,y,z]=this.coords(p),outside=gap(p,this.point(this.id(x,y,z)))
    for(const reach of [1,2]){
      let best=Infinity
      for(let a=x-reach;a<=x+reach;a++)for(let b=y-reach;b<=y+reach;b++)for(let c=z-reach;c<=z+reach;c++){
        if(a<0||b<0||c<0||a>=this.n[0]||b>=this.n[1]||c>=this.n[2])continue
        const i=this.id(a,b,c)
        if(d[i]<Infinity)best=Math.min(best,d[i]+gap(p,this.point(i)))
      }
      if(best<Infinity)return outside>2*this.cell?best+outside:best
    }
    return Infinity
  }
  // Free cells from which a stage counts as reached.
  seeds(stage,run){
    const out=[],c=this.cell,r=this.radius
    const scan=(lo,hi,test)=>{
      const a=this.coords(lo),b=this.coords(hi)
      for(let x=a[0];x<=b[0];x++)for(let y=a[1];y<=b[1];y++)for(let z=a[2];z<=b[2];z++){
        const i=this.id(x,y,z)
        if(this.kind[i]<2||stage.solid){const p=this.point(i);if(test(p))out.push(i)}
      }
    }
    if(stage.bodies){
      for(const t of stage.bodies){
        const collider=run.world.getCollider(this.frozen.colliders[t][0]),p=arr(collider.translation())
        const reach=Math.hypot(...this.frozen.sizes[t])/2+r+2*c
        for(const slack of [1,1.8]){
          scan(p.map(v=>v-reach),p.map(v=>v+reach),q=>{
            const hit=collider.projectPoint(vec(q),true)
            if(!hit)return false
            const d=gap(q,arr(hit.point))
            return d<=r+slack*c&&(!stage.top||q[1]-hit.point.y>.7*d&&d>0)
          })
          if(out.length)break
        }
      }
    }else if(stage.opening){
      const a=stage.opening,ax=a.axis??0,box=[0,1,2].map(j=>slab(a,j)),dir=stage.dir
      const lo=box.map((b,j)=>j===ax?(dir>0?b[0]-r-1.6*c:b[0]):b[0]),hi=box.map((b,j)=>j===ax?(dir>0?b[1]:b[1]+r+1.6*c):b[1])
      scan(lo,hi,p=>dir*(p[ax]-a.plane)<=0&&[0,1,2].every(j=>j===ax||p[j]>=box[j][0]+Math.min(r*.8,(box[j][1]-box[j][0])/2-c*.5)&&p[j]<=box[j][1]-Math.min(r*.8,(box[j][1]-box[j][0])/2-c*.5)))
    }else if(stage.box){
      const b=stage.box
      scan(b.lo,b.hi,p=>p.every((v,j)=>v>=b.lo[j]-c*.5&&v<=b.hi[j]+c*.5))
    }else if(stage.center){
      const p=stage.center,m=Math.max(stage.reach,c)
      scan(p.map(v=>v-m),p.map(v=>v+m),q=>gap(p,q)<=m)
    }
    return [...new Set(out)]
  }
  field(stage,run){
    const moving=stage.bodies?.some(i=>this.frozen.dynamic.some(([d])=>d===i))
    const where=moving?stage.bodies.map(i=>arr(run.world.getCollider(this.frozen.colliders[i][0]).translation()).map(v=>Math.round(v/.4)).join()).join(';'):''
    const key=stage.key+'|'+where
    let f=this.fields.get(key)
    if(!f){
      const seeds=this.seeds(stage,run)
      const d=this.flood(seeds)
      let center=stage.center
      if(!center&&seeds.length){
        const sum=[0,0,0]
        for(const i of seeds)this.point(i).forEach((v,k)=>sum[k]+=v/seeds.length)
        center=sum
      }
      f={d,center,empty:!seeds.length}
      if(this.fields.size>60)this.fields.delete(this.fields.keys().next().value)
      this.fields.set(key,f)
    }
    return f
  }
  clear(a,b){
    const n=Math.ceil(gap(a,b)/(this.cell*.6))
    for(let i=1;i<=n;i++)if(this.kind[this.id(...this.coords(a.map((v,k)=>v+(b[k]-v)*i/n)))]===2)return false
    return true
  }
  route(d,p,limit=160){
    let [x,y,z]=this.coords(p),i=this.id(x,y,z)
    if(!(d[i]<Infinity)){
      let best=Infinity
      for(const [dx,dy,dz,o] of this.near){
        const X=x+dx,Y=y+dy,Z=z+dz
        if(X<0||Y<0||Z<0||X>=this.n[0]||Y>=this.n[1]||Z>=this.n[2])continue
        if(d[i+o]<best){best=d[i+o]}
      }
      const o=this.near.find(q=>d[i+q[3]]===best&&best<Infinity)
      if(!o)return []
      i+=o[3]
    }
    const out=[]
    for(let k=0;k<limit;k++){
      out.push(this.point(i))
      if(!d[i])break
      const c=this.coords(this.point(i))
      let next=i,v=d[i]
      for(const [dx,dy,dz,o] of this.near){
        const X=c[0]+dx,Y=c[1]+dy,Z=c[2]+dz
        if(X<0||Y<0||Z<0||X>=this.n[0]||Y>=this.n[1]||Z>=this.n[2])continue
        if(d[i+o]<v){v=d[i+o];next=i+o}
      }
      if(next===i)break
      i=next
    }
    return out
  }
  free(){this.world.free()}
}

// What is still to do, in order, read from the goal's own rules.
export function stagesLeft(frozen,run,score){
  const rules=frozen.goal.rules,seen=new Map(run.s.hits),stages=[],last=[],used=new Set()
  const openings=new Map((frozen.apertures??[]).map(a=>[a.id,a]))
  const touch=(ids,tag='')=>{
    const key='touch'+tag+ids.join()
    if(ids.length&&!used.has(key)){used.add(key);stages.push({key,bodies:ids})}
  }
  const through=(r)=>{
    let from=r.afterTarget!=null?seen.get(r.afterTarget)??-1:-1
    let open=false
    for(const id of r.apertures){
      const a=openings.get(id),dir=r.expectedDir??a?.expectedDir??((a?.axis??0)===1?-1:1)
      const done=!open&&run.s.crossings.find(c=>c.id===id&&c.complete&&c.inside&&c.dir===dir&&c.enterTick>from)
      if(done)from=done.exitTick
      else if(a){open=true;stages.push({key:'gap'+id+dir,opening:a,dir})}
    }
  }
  const routes=rules.filter(r=>r.kind==='through'),bound=new Set()
  const hits=rules.filter(r=>r.kind==='hit')
  const order=[]
  const visit=r=>{
    if(order.includes(r))return
    const before=r.after!=null&&hits.find(q=>q.target===r.after)
    if(before)visit(before)
    order.push(r)
  }
  hits.forEach(visit)
  for(const r of order){
    if(r.via!=null){if(!seen.has(r.via))touch([r.via]);continue}
    if(seen.has(r.target))continue
    for(const t of routes)if(t.boundKind==='hit'&&t.boundTarget===r.target){bound.add(t);through(t)}
    touch([r.target])
  }
  rules.forEach((r,i)=>{
    const ok=score.tests[i].pass
    if(r.kind==='through'&&!bound.has(r)&&!ok)through(r)
    if(ok||r.kind==='hit')return
    if(r.kind==='hitAny')touch(r.targets)
    if(r.kind==='hitAll'){
      // Nearest next. The rest are added in the same greedy order.
      let p=arr(run.actor.translation())
      const left=r.targets.filter(t=>!seen.has(t))
      while(left.length){
        const at=t=>arr(run.world.getCollider(frozen.colliders[t][0]).translation())
        left.sort((a,b)=>gap(at(a),p)-gap(at(b),p)||a-b)
        const t=left.shift()
        p=at(t);touch([t])
      }
    }
    if(r.kind==='chain')touch(r.via!=null?(seen.has(r.via)?[]:[r.via]):[r.sequence.find(t=>t!==frozen.source)])
    if(r.kind==='afterEvent')touch(/ only /.test(score.tests[i].detail)?[r.subject]:[r.target],'e')
    if(r.kind==='move'||r.kind==='topple')touch(r.targets.filter(t=>t!==frozen.source),'m')
    if(r.kind==='offSupport'||r.kind==='onSurface'){
      const ids=(r.subjects??[r.subject]).filter(t=>t!==frozen.source)
      if(ids.length)touch(ids,'s')
      else if(typeof r.surface==='number')last.push({key:'top'+r.surface,bodies:[r.surface],top:true})
    }
    if(r.kind==='on')last.push({key:'top'+r.target,bodies:[r.target],top:true})
    if(r.kind==='near'){
      const p=arr(run.world.getCollider(frozen.colliders[r.target][0]).translation())
      last.push({key:'near'+r.target+'@'+p.map(v=>Math.round(v/.4)).join(),center:p,reach:r.value+(r.edge?Math.max(...(frozen.sizes?.[r.target]??[0]))/2:0)})
    }
    if(r.kind==='inside'){
      const b=r.bounds
      last.push({key:'inside'+i,box:{lo:[b.xMin,b.yMin,b.zMin],hi:[b.xMax,b.yMax,b.zMax]}})
    }
    if(r.kind==='crossGap'&&(r.subject==null||r.subject===frozen.source)){
      const ax=r.axis??0,p=[...frozen.initial[frozen.source]],far=(r.dir??1)>0?r.gapMax:r.gapMin
      const lo=[...p].map(v=>v-1),hi=[...p].map(v=>v+1)
      lo[ax]=(r.dir??1)>0?far+.2:far-1.8;hi[ax]=(r.dir??1)>0?far+1.8:far-.2
      last.push({key:'gapfar'+i,box:{lo,hi}})
    }
  })
  return [...stages,...last]
}

// Metres of open path left through every remaining stage. Infinity if there is none.
function pathLeft(space,stages,run,p){
  let total=0,from=p
  for(const s of stages){
    const f=space.field(s,run)
    if(f.empty)return Infinity
    const d=space.at(f.d,from)
    if(d===Infinity)return Infinity
    total+=d
    from=f.center
  }
  return total
}

// ---- How odd a plan looks ----

// A push should send the actor where it points. 0 is a straight push that meets nothing. Each sharp turn that
// no push explains adds 1, a push that sends the actor the opposite way adds 2, and so does one straight down.
// path holds [x,y,z] every 1/30 s from the start.
export function oddness(path,pushes){
  const n=path.length/3,at=i=>[path[i*3],path[i*3+1],path[i*3+2]],due=pushes.map(p=>Math.round(p.at*30))
  let odd=0
  due.forEach((from,k)=>{
    const [x,y,z]=pushes[k].vel,to=Math.min(n-1,from+15,due[k+1]??Infinity)
    if(to<=from)return
    const a=at(from),b=at(to),flat=Math.hypot(x,z),speed=Math.hypot(x,y,z)
    const dx=b[0]-a[0],dz=b[2]-a[2],moved=Math.hypot(dx,dz)
    if(speed>.05&&y<0)odd+=2*-y/speed
    // A push this weak is a brake, not a push.
    if(speed<.3)odd+=1
    if(flat>.05)odd+=moved>.02?1-(dx*x+dz*z)/(moved*flat):1
  })
  // Turns over 1/10 s, so that one bounce counts once.
  for(let i=3;i+3<n;i++){
    if(due.some(d=>Math.abs(d-i)<=3))continue
    const a=at(i-3),b=at(i),c=at(i+3),u=[b[0]-a[0],b[2]-a[2]],v=[c[0]-b[0],c[2]-b[2]]
    const p=Math.hypot(...u),q=Math.hypot(...v)
    if(p<.05||q<.03||(u[0]*v[0]+u[1]*v[1])/(p*q)>.8)continue
    odd+=1;i+=5
  }
  return odd
}

// ---- The search ----

const effects=new Set(['move','topple','offSupport','onSurface','on','near','inside','travel','rise','afterEvent','chain','crossGap'])
function effectLoss(rules,score){
  return score.tests.reduce((s,t,i)=>s+(t.pass||!effects.has(rules[i].kind)?0:Math.min(2,t.loss)),0)
}

export async function planPushes(world,goal,options={}){
  const {maxPushes=3,seconds=60,seed=1,onProgress,signal,stepSeconds=4,maxSteps=Infinity,assets,actor=0}=options
  if(!Number.isInteger(maxPushes)||maxPushes<1||maxPushes>5)throw Error('Use 1 to 5 pushes.')
  if(!(seconds>0)||!(stepSeconds>=1&&stepSeconds<=10))throw Error('Use a positive time budget and 1 to 10 s per push.')
  if(typeof goal==='string')goal=compileScenario(goal,{engine:'rapier',world,actor}).goal
  const begun=now(),elapsed=()=>(now()-begun)/1000
  const counter={steps:0}
  const frozen=prepare(world,goal.actor,goal,assets)
  const limits={...automaticLimits(world,goal,Math.min(10,Math.ceil(stepSeconds))),...options.limits}
  const rng=random(seed),rules=goal.rules
  const waits=[...new Set([1,2,stepSeconds].filter(t=>t<=stepSeconds))].map(t=>Math.round(t*30)*SAMPLE)
  const space=new Space(frozen,rules)
  const stats={steps:0,rollouts:0,passed120:0,ratesDisagree:0,snapshots:0,gridCells:space.kind.length,gridCell:short(space.cell),
    gridSeconds:short(elapsed()),pushLimits:limits}
  const archive=Array.from({length:maxPushes},()=>[])
  const confirmed=[],fragile=[]
  let best=null,pause=now(),told=0,nodes=0
  const spent=()=>signal?.aborted||elapsed()>=seconds||counter.steps>=maxSteps
  const rest=async depth=>{
    if(now()-pause<40)return
    if(onProgress&&now()-told>200){
      told=now()
      onProgress({elapsed:elapsed(),seconds,steps:counter.steps,rollouts:stats.rollouts,depth,
        remaining:!best||best.stuck?null:best.remaining,passed120:stats.passed120,pushes:best?.pushes??[]})
    }
    await new Promise(r=>setTimeout(r,0))
    pause=now()
  }
  // Lower is better: metres left, plus the goal's own shortfall for anything that is not a route.
  function look(run){
    const score=run.score(),stages=stagesLeft(frozen,run,score),p=arr(run.actor.translation())
    const v=run.actor.linvel()
    const direct=pathLeft(space,stages,run,p),stuck=direct===Infinity
    // With no open path, straight-line distance still orders the attempts.
    const goal=stages[0]&&(stages[0].bodies?arr(run.world.getCollider(frozen.colliders[stages[0].bodies[0]][0]).translation()):space.field(stages[0],run).center)
    const remaining=stuck?60+(goal?gap(p,goal):0):direct
    return {score,stages,p,remaining,stuck,
      value:remaining+3*effectLoss(rules,score)+.04*Math.hypot(v.x,v.y,v.z)}
  }
  function keep(depth,node){
    const list=archive[depth]
    node.bin=node.stages+'@'+node.p.map(v=>Math.round(v/.9)).join()
    const k=list.findIndex(n=>n.bin===node.bin)
    if(k>=0){if(list[k].value<=node.value)return false;list[k]=node;return true}
    if(list.length>=80){
      let w=0
      list.forEach((n,i)=>{if(n.value>list[w].value)w=i})
      if(list[w].value<=node.value)return false
      list[w]=node
      return true
    }
    list.push(node)
    return true
  }
  function aims(node){
    if(node.aims)return node.aims
    // Follow the open path past the first stage, so that a push can go through a gap, not only up to it.
    const line=[]
    let from=node.p
    for(const s of node.left.slice(0,3)){
      const f=node.fields.get(s.key)
      if(!f||f.empty)break
      line.push(...space.route(f.d,from))
      from=line.at(-1)??from
      if(s.opening){
        const a=s.opening,ax=a.axis??0,mid=[0,1,2].map(j=>{const [x,y]=slab(a,j);return (x+y)/2})
        mid[1]=ax===1?mid[1]:from[1]
        for(let j=0;j<3;j++)if(j!==ax){
          const [x,y]=slab(a,j)
          if(j!==1)mid[j]=clip(from[j],Math.min(x+space.radius,mid[j]),Math.max(y-space.radius,mid[j]))
        }
        const past=[...mid];past[ax]+=s.dir*(space.radius*2+.3)
        line.push(mid,past);from=past
      }
      if(s.bodies&&!s.top&&f.where){line.push(f.where);break}
      // Landing in the middle beats landing on the edge.
      if(s.top||s.box||s.center){line.push(f.center);break}
      if(line.length>220)break
    }
    let seen=-1
    for(let i=0;i<line.length;i++)if(space.clear(node.p,line[i])||i<2)seen=i
    return node.aims={line,seen}
  }
  const heading=(h,s,y,low=limits.down)=>[Math.cos(h)*s,clip(y,low,limits.up),Math.sin(h)*s]
  function propose(node){
    const n=node.tries++,mode=n%8,{line,seen}=aims(node)
    if(node.good.length&&(mode===3||mode===6)){
      const [x,y,z]=node.good[Math.floor(rng()*Math.min(4,node.good.length))].vel
      const f=.02+.13*rng()
      return heading(Math.atan2(z,x)+(rng()-.5)*2*f,clip(Math.hypot(x,z)*(1+(rng()-.5)*2*f),0,limits.max),y+(y?(rng()-.5)*2*f*3:0),node.low)
    }
    if(line.length&&mode!==2&&mode!==5){
      const i=mode===0?seen:Math.floor(Math.max(1,seen+1)*(1-rng()*rng()))
      const aim=line[clip(i,0,line.length-1)]
      const x=aim[0]-node.p[0],y=aim[1]-node.p[1],z=aim[2]-node.p[2],d=Math.max(.1,Math.hypot(x,z))
      const h=Math.atan2(z,x)+(rng()-.5)*.22*(mode===0?.3:1)
      const g=Math.abs(world.gravity),climb=y>space.radius*.7
      if(climb||mode===7){
        const top=Math.sqrt(2*g*Math.max(.05,y+.25+rng()*.8)),t=(top+Math.sqrt(Math.max(0,top*top-2*g*y)))/Math.max(.1,g)
        return heading(h,Math.min(limits.max,d/Math.max(.15,t)*(.85+.4*rng())),top)
      }
      // A sliding ball ends up rolling at 5/7 of its speed. Aim to arrive when the next push is due.
      const wait=[1,2,stepSeconds][Math.floor(rng()*3)]
      return heading(h,Math.min(limits.max,1.4*d/wait*(.75+.75*rng()*(mode===4?2:1))),0)
    }
    const j=node.offset+n
    return heading(2*Math.PI*halton(j,3),limits.max*halton(j,2),rng()<.5?0:node.low+(limits.up-node.low)*halton(j,5),node.low)
  }
  const below=new R.Ray({x:0,y:0,z:0},{x:0,y:-1,z:0})
  function supported(run){
    const p=run.actor.translation();below.origin=vec(arr(p))
    run.world.updateSceneQueries?.()
    const reach=halfExtents(frozen.actorKind??'Ball',frozen.actorHalf,run.actor.rotation())[1]+.03
    return Boolean(run.world.castRay(below,reach,true,undefined,undefined,undefined,run.actor))
  }
  function node(run,seen,pushes,path){
    const left=seen.stages,fields=new Map()
    for(const s of left.slice(0,3)){
      const f=space.field(s,run)
      fields.set(s.key,{d:f.d,empty:f.empty,center:f.center,where:s.bodies?.length===1?arr(run.world.getCollider(frozen.colliders[s.bodies[0]][0]).translation()):null})
    }
    stats.snapshots++
    // Pushing something down into what it rests on does nothing useful.
    const resting=Math.abs(run.actor.linvel().y)<.15&&supported(run)
    return {low:resting?0:limits.down,odd:oddness(run.s.path,pushes),saved:run.save(),p:seen.p,value:seen.value,stages:left.length,left,fields,pushes,tries:0,good:[],
      at:run.at,offset:1+Math.floor(rng()*400),n:nodes++,remaining:seen.remaining}
  }
  // One push from a saved state. It is run to stepSeconds, and each wait on the way is a possible next state.
  function rollout(from,vel,depth){
    stats.rollouts++
    const pushes=[...from.pushes,{vel:vel.map(Math.fround),at:from.at}]
    const run=new PlanRun(frozen,{saved:from.saved,counter,keep:depth+1<maxPushes})
    try{
      run.push(vel)
      const start=run.s.step
      let low=Infinity,latest=0,calm=false,known=run.s.hits.length+run.s.crossings.length
      const consider=()=>{
        const seen=look(run)
        low=Math.min(low,seen.value);latest=seen.value
        const plan={pushes,seconds:(start/HZ)+stepSeconds}
        if(!best.pushes.length||seen.value<best.value)best={...plan,value:seen.value,remaining:seen.remaining,stuck:seen.stuck}
        if(depth+1<maxPushes&&!seen.score.tests.every(t=>t.pass)){
          const list=archive[depth+1],trial={value:seen.value,stages:seen.stages.length,p:seen.p}
          const bin=trial.stages+'@'+trial.p.map(v=>Math.round(v/.9)).join(),same=list.find(n=>n.bin===bin)
          if(same?same.value>trial.value:list.length<80||list.some(n=>n.value>trial.value))keep(depth+1,node(run,seen,pushes))
        }
      }
      const end=start+waits.at(-1)
      while(run.s.step<end){
        run.advance()
        const t=run.s.step-start
        if(t%SAMPLE)continue
        const facts=run.s.hits.length+run.s.crossings.length
        if(facts!==known||t%24===0){
          known=facts
          if(run.doomed())return {pass:false,low:low+20,vel}
        }
        if(run.s.path.at(-2)<space.lo[1]-8)return {pass:false,low:low+20,vel}
        const quiet=!calm&&run.settled()
        if(quiet)calm=true
        if(quiet||(!calm&&waits.includes(t))){
          consider()
          // Two seconds on and further from the goal than before the push: not worth the rest.
          if(t>=2*HZ&&t<waits.at(-1)&&latest>from.value+.5)return {pass:false,low,vel}
        }
        // Nothing left that could change.
        if(calm&&!frozen.rules&&run.moving.every(b=>b.isSleeping()))break
      }
      const pass=run.score().pass
      return {pass,low,vel,pushes,odd:pass?oddness(run.s.path,pushes):0,plan:{pushes,seconds:start/HZ+stepSeconds}}
    }finally{run.free()}
  }
  const nudge=(plan,size)=>({...plan,pushes:plan.pushes.map(p=>{
    const s=Math.max(.3,Math.hypot(...p.vel))*size
    return {at:p.at,vel:p.vel.map(v=>Math.fround(v+(rng()+rng()+rng()-1.5)*1.15*s))}
  })})
  function confirm(plan,odd){
    stats.passed120++
    const checks=checkPlan(frozen,plan,{counter,stopEarly:true})
    if(checks.length===3&&checks.every(c=>c.pass)){
      const tried=6
      let passed=0
      for(let i=0;i<tried&&!signal?.aborted;i++)passed+=replayPlan(frozen,nudge(plan,.015),{counter}).score.pass
      confirmed.push({plan,checks,robustness:{tried,passed},odd})
      return true
    }
    stats.ratesDisagree++
    fragile.push({plan,checks})
    return false
  }
  // Work out whether there is any way there at all before spending the budget.
  let enclosed=false
  try{
    const root=new PlanRun(frozen)
    try{
      const seen=look(root)
      enclosed=seen.stuck
      archive[0].push(node(root,seen,[]))
      best={pushes:[],seconds:0,value:seen.value,remaining:seen.remaining,stuck:seen.stuck}
      stats.pathAtStart=enclosed?null:short(seen.remaining)
    }finally{root.free()}
    const scale=Math.max(2,Math.min(20,best.remaining))
    // Keep looking a little when the coarse grid finds no way: the grid can be wrong.
    const share=enclosed?.15:1
    const over=()=>spent()||elapsed()>=seconds*share||counter.steps>=maxSteps*share
    let foundAt=null
    // The first plan that works is often an odd one. Spend a little longer on a plain one.
    const sound=c=>c.robustness.passed>=c.robustness.tried-1
    const score=c=>c.odd+.5*c.plan.pushes.length+(sound(c)?0:10)
    const plainest=()=>confirmed.reduce((a,b)=>score(b)<score(a)?b:a)
    const enough=()=>confirmed.length&&(confirmed.some(c=>sound(c)&&c.odd<.35)||
      elapsed()-foundAt.time>Math.min(15,seconds*.25)||counter.steps-foundAt.steps>Math.min(1.2e6,maxSteps*.25))
    search:for(let pass=0;;pass++){
      for(let depth=0;depth<maxPushes;depth++){
        const list=archive[depth]
        const rank=n=>n.value+scale*(.012*n.tries+(foundAt?.12*n.odd:0))
        const width=depth===0?1:6
        const beam=[...list].sort((a,b)=>rank(a)-rank(b)||a.n-b.n).slice(0,width)
        for(const from of beam){
          const count=depth===0?(pass===0?40:12):10
          for(let i=0;i<count;i++){
            if(over()||enough())break search
            await rest(depth+1)
            const result=rollout(from,propose(from),depth)
            from.good.push({vel:result.vel,low:result.low})
            from.good.sort((a,b)=>a.low-b.low)
            from.good.length=Math.min(6,from.good.length)
            if(result.pass){
              // Once there is a plan, only a plainer one is worth checking.
              if(foundAt&&result.odd+.5*result.plan.pushes.length>=score(plainest())-.05)continue
              let ok=confirm(result.plan,result.odd)
              // The rates disagree. Look for a sturdier plan close by.
              for(let k=0;!ok&&k<8&&!over();k++){
                await rest(depth+1)
                const near=nudge(result.plan,.01+.008*k)
                const row=replayPlan(frozen,near,{counter})
                if(row.score.pass)ok=confirm(near,oddness(row.path,near.pushes))
              }
              if(ok&&!foundAt){foundAt={time:elapsed(),steps:counter.steps};stats.firstSolvedSteps=counter.steps}
            }
          }
        }
      }
    }
    // Tidy the best plan: leave out pushes it does not need, then try small changes that make it plainer.
    if(confirmed.length&&!signal?.aborted){
      const until=elapsed()+Math.min(8,seconds*.15),stepsLeft=counter.steps+Math.min(6e5,maxSteps*.15)
      const time=()=>!signal?.aborted&&elapsed()<until&&counter.steps<stepsLeft
      // drop: a push the goal does not need goes, whatever the shorter plan looks like.
      const attempt=(plan,drop=false)=>{
        const row=replayPlan(frozen,plan,{counter})
        if(!row.score.pass)return false
        const odd=oddness(row.path,plan.pushes),now=plainest()
        if(drop){
          if(!confirm(plan,odd))return false
          const made=confirmed.pop()
          if(made.robustness.passed<Math.min(5,now.robustness.passed))return false
          confirmed.splice(0,confirmed.length,made)
          return true
        }
        if(odd+.5*plan.pushes.length>=score(now)-.02)return false
        return confirm(plan,odd)&&plainest().plan===plan
      }
      for(let again=true;again&&time();){
        again=false
        const {plan}=plainest()
        for(let k=plan.pushes.length-1;k>=0&&plan.pushes.length>1&&!again&&time();k--){
          await rest(plan.pushes.length)
          const pushes=plan.pushes.filter((_,i)=>i!==k)
          // The first push always starts the plan.
          if(k)again=attempt({...plan,pushes},true)
        }
      }
      for(let k=0;k<160&&time()&&plainest().odd>.15;k++){
        await rest(maxPushes)
        const {plan}=plainest(),which=Math.floor(rng()*plan.pushes.length),size=[.04,.12,.35][k%3]
        attempt({...plan,pushes:plan.pushes.map((p,i)=>{
          if(i!==which)return p
          const [x,y,z]=p.vel,turn=(rng()-.5)*2*size,grow=1+(rng()-.5)*2*size,h=Math.atan2(z,x)+turn,f=Math.min(limits.max,Math.hypot(x,z)*grow)
          return {at:p.at,vel:[Math.cos(h)*f,Math.abs(y)<.3||k%5===0?0:y*(1+(rng()-.5)*size),Math.sin(h)*f].map(Math.fround)}
        })})
      }
    }
    confirmed.sort((a,b)=>score(a)-score(b))
    const winner=confirmed[0]
    const near=winner?.plan??fragile[0]?.plan??(best.pushes.length?{pushes:best.pushes,seconds:best.seconds}:null)
    const checks=winner?.checks??(near?checkPlan(frozen,near,{counter}):[])
    stats.steps=counter.steps
    stats.elapsed=short(elapsed())
    const mm=best.remaining,cm=short(space.cell*100)
    const count=n=>n+(n===1?' push':' pushes')
    const reason=winner?count(winner.plan.pushes.length)+' reach the goal. The full replay passes at 120, 240 and 480 Hz.'.replace('reach',winner.plan.pushes.length===1?'reaches':'reach')
      :signal?.aborted?'Stopped before a plan was found.'
      :fragile.length?'Plans passed at 120 Hz, but none kept passing at 240 and 480 Hz. Do not trust them.'
      :enclosed?'Fixed or forbidden objects leave no open path for the actor on a '+cm+' cm grid, and '+stats.rollouts+' pushes found no way either.'
      :'No plan of up to '+count(maxPushes)+' passed in this budget. The closest got to about '+short(mm)+' m of open path from the goal. This does not prove that no plan exists.'
    return {solved:Boolean(winner),pushes:winner?.plan.pushes??[],seconds:near?.seconds??0,checks,
      robustness:winner?.robustness??null,oddness:winner?short(winner.odd):null,closest:near&&{pushes:near.pushes,seconds:near.seconds,remaining:winner?0:best.stuck?null:short(mm),checks},
      reason,enclosed,stats}
  }finally{space.free()}
}
