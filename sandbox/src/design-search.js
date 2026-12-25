// "What should I change?" The inverse of a what-if. Given a world, a fixed launch
// (or a few launches) and a goal, find small changes to the WORLD that make the goal
// happen (fix), happen more reliably (robust) or stop happening (prevent).
//   1. Every allowed part and property becomes a knob with a range and a size of change.
//   2. Single changes are tried first, smallest first, on a coarse grid.
//   3. Knobs whose goal score improves are refined (interval search or diagonal CMA-ES).
//   4. If too little was found, the best knobs are tried in pairs.
//   5. A working change is shrunk, then rebuilt from a fresh world and run again at
//      120, 240 and 480 Hz. Rates that disagree make it "timestep sensitive", never an option.
import { Euler, Quaternion, Vector3 } from 'three'
import { Simulation } from './runtime.js'
import { freeze, simulate, halton, deviation } from './branches.js'
import { replayPlan } from './plan-search.js'
import { compileScenario } from './scenario.js'
import { preflightRapier, pairPenetration, worldAABB } from './preflight.js'
import { diffPreflightIssues } from './counterfactual.js'
import { runSettleTest } from './scene-ir.js'
import { resolveLiveApertures, syncLiveApertures } from './apertures.js'

const rad=Math.PI/180
const RATES=[1,2,4]
const clip=(x,lo,hi)=>Math.max(lo,Math.min(hi,x))
const size=x=>Math.hypot(...x)
const round=(x,step)=>Number((Math.round(x/step)*step).toFixed(6))
const quat=rot=>new Quaternion().setFromEuler(new Euler(rot[0]*rad,rot[1]*rad,rot[2]*rad))
const degrees=q=>{const e=new Euler().setFromQuaternion(q);return [e.x,e.y,e.z].map(v=>round(v/rad,1e-4))}
// Three significant digits keep a reported 1.47 kg equal to the simulated 1.47 kg.
const tidy=v=>Number(Number(v).toPrecision(3))

export const PROPERTIES=['move','turn','size','mass','friction','bounce','gravity','wind']
// How far each property may go by default. Moves are metres, turns degrees, the rest ratios
// or absolute amounts. Callers can widen any of them through options.range.
export const RANGE={move:2,lift:1,turn:45,tilt:30,size:2,mass:4,friction:1,bounce:1,gravity:2,wind:5}
export const LAUNCH_ERROR={speed:.06,heading:4,lift:4}

// ---------- world helpers ----------
const light=world=>new Map(world.items.map(o=>[o.id,{quaternion:quat(o.rot)}]))
const copy=world=>({...world,
  items:world.items.map(o=>({...o,pos:[...o.pos],rot:[...o.rot],size:[...o.size],vel:[...o.vel]})),
  ...(world.systems?{systems:structuredClone(world.systems)}:{})})
const jointed=(world,a,b)=>Boolean(world.systems?.joints?.some(j=>j.a===a&&j.b===b||j.a===b&&j.b===a))
const boxesTouch=(a,b,gap=0)=>a.min.every((v,k)=>v<=b.max[k]+gap)&&b.min.every((v,k)=>v<=a.max[k]+gap)
const lowered=o=>({...o,pos:[o.pos[0],o.pos[1]-.03,o.pos[2]]})

// What holds each part up: indices of parts beneath it, or 'floor'.
function supportsOf(world,i){
  const o=world.items[i],down=lowered(o),box=worldAABB(down),found=[]
  if(world.floor&&box.min[1]<=.001)found.push('floor')
  world.items.forEach((p,j)=>{
    if(i===j||p.pos[1]-p.size[1]/2>=o.pos[1]||!boxesTouch(box,worldAABB(p)))return
    if(pairPenetration(down,p)>Math.max(0,pairPenetration(o,p))+.008)found.push(j)
  })
  return found
}

function partIndex(world,ref){
  if(Number.isInteger(ref)&&world.items[ref])return ref
  const exact=world.items.findIndex(o=>o.id===ref)
  if(exact>=0)return exact
  const key=String(ref).trim().toLowerCase().replace(/^the /,'')
  const named=world.items.flatMap((o,i)=>o.name.toLowerCase()===key?[i]:[])
  if(named.length===1)return named[0]
  throw Error(named.length?'Several parts are called “'+ref+'”. Use an id.':'No part called “'+ref+'”.')
}

// Everything the goal names. These stay put unless the caller frees them. A body that must
// only be avoided is fair game in "fix": moving the vase out of the way is a real answer.
export function goalParts(world,goal){
  const parts=new Set(),apertures=resolveLiveApertures(world)
  const add=i=>{if(Number.isInteger(i))parts.add(i)}
  const byId=new Map(world.items.map((o,i)=>[o.id,i]))
  for(const r of goal.rules){
    if(r.kind==='avoid'||r.kind==='avoidAll')continue
    for(const k of ['target','subject','support','surface','via','after','boundTarget','afterTarget'])add(r[k])
    for(const k of ['targets','subjects','sequence','causedBy','boundTargets'])if(Array.isArray(r[k]))r[k].forEach(add)
    for(const ap of apertures)if(r.apertures?.includes(ap.id)||r.kind==='inside'&&r.name===ap.name)
      ap.deps?.required?.forEach(id=>add(byId.get(id)))
    if(r.kind==='inside'){
      const b=r.bounds,word=String(r.name).toLowerCase()
      const box={min:[b.xMin-.35,b.yMin-.35,b.zMin-.35],max:[b.xMax+.35,b.yMax+.35,b.zMax+.35]}
      world.items.forEach((o,i)=>{
        if(o.dynamic)return
        const a=worldAABB(o)
        if(o.name.toLowerCase().includes(word)||a.min.every((v,k)=>v>=box.min[k])&&a.max.every((v,k)=>v<=box.max[k]))add(i)
      })
    }
  }
  return parts
}

// Pieces that only make sense together: joints, built groups ("table.top") and openings.
function rigidGroups(world){
  const parent=world.items.map((_,i)=>i),byId=new Map(world.items.map((o,i)=>[o.id,i]))
  const find=i=>parent[i]===i?i:(parent[i]=find(parent[i]))
  const join=ids=>{const list=ids.map(id=>byId.get(id)).filter(i=>i!=null);for(const i of list)parent[find(i)]=find(list[0])}
  for(const j of world.systems?.joints??[])join([j.a,j.b])
  for(const ap of resolveLiveApertures(world))join(ap.deps?.required??[])
  const prefix=new Map()
  for(const o of world.items)if(o.id.includes('.')){
    const key=o.id.slice(0,o.id.indexOf('.'))
    prefix.set(key,[...(prefix.get(key)??[]),o.id])
  }
  for(const ids of prefix.values())join(ids)
  const groups=new Map()
  parent.forEach((_,i)=>groups.set(find(i),[...(groups.get(find(i))??[]),i]))
  return i=>groups.get(find(i))
}

function label(world,members){
  const items=members.map(i=>world.items[i])
  if(items.length===1)return items[0].name
  const words=items.map(o=>o.name.split(/[\s_]+/))
  let k=0
  while(words.every(w=>w[k]&&w[k]===words[0][k]))k++
  if(k)return words[0].slice(0,k).join(' ')
  return items.toSorted((a,b)=>b.size.reduce((s,v)=>s*v)-a.size.reduce((s,v)=>s*v))[0].name
}
const the=name=>'the '+name.replaceAll('_',' ').replace(/^(the|a|an) /i,'').replace(/^[A-Z](?=[a-z ])/,c=>c.toLowerCase())

// ---------- plain words ----------
const length=m=>Math.abs(m)>=1?Number(Math.abs(m).toFixed(2))+' m':Math.round(Math.abs(m)*100)+' cm'
function direction([x,y,z]){
  const parts=[]
  if(x)parts.push([Math.abs(x),length(x)+(x>0?' right':' left')])
  if(z)parts.push([Math.abs(z),length(z)+(z>0?' toward the front':' toward the back')])
  if(y)parts.push([Math.abs(y),length(y)+(y>0?' up':' down')])
  return parts.sort((a,b)=>b[0]-a[0]).map(p=>p[1]).join(' and ')
}
const kilos=v=>v>=1?tidy(v)+' kg':tidy(v*1000)+' g'
const upper=s=>s[0].toUpperCase()+s.slice(1)

// ---------- knobs ----------
// A knob maps a small vector to a world edit. Zero is "no change", and one unit of cost is
// a clearly visible change: 1 m, 45 degrees, double the mass or size, 0.5 friction or bounce.
function buildKnobs(world,ctx){
  const {frozenParts,allowProp,allowPart,range,explicit,actor}=ctx
  const knobs=[],group=rigidGroups(world)
  const supports=world.items.map((_,i)=>supportsOf(world,i))
  const controlled=new Map((world.systems?.agents??[]).map(a=>[a.body,a]))
  const has=p=>allowProp.has(p)
  const heading=ctx.launches[0].vel,alongX=Math.abs(heading[0])>=Math.abs(heading[2])
  // Loose parts that stand only on the moved ones travel with them.
  const ridersOf=members=>{
    const set=new Set(members)
    for(let grew=true;grew;){
      grew=false
      world.items.forEach((o,i)=>{
        if(set.has(i)||frozenParts.has(i)||!supports[i].length)return
        if(supports[i].every(s=>set.has(s))){set.add(i);grew=true}
      })
    }
    return [...set].filter(i=>!members.includes(i))
  }
  const shift=(w,list,d)=>{
    for(const i of list){
      w.items[i].pos=w.items[i].pos.map((v,k)=>round(v+d[k],1e-5))
      const agent=w.systems?.agents?.find(a=>a.body===w.items[i].id&&a.type==='patrol')
      if(agent)agent.origin+=d[agent.axis]
    }
  }
  const seen=new Set()
  world.items.forEach((o,i)=>{
    const open=allowPart(i),members=group(i),first=!seen.has(members[0])
    seen.add(members[0])
    const pinned=members.some(m=>frozenParts.has(m)||!allowPart(m)||controlled.get(world.items[m].id)?.type==='follow')
    const name=label(world,members),riders=ridersOf(members)
    const carried=riders.length?' with '+(riders.length===1?the(label(world,riders)):'what is on it'):''
    if(first&&!pinned&&has('move')){
      const grounded=members.some(m=>supports[m].length)
      const free=!grounded&&!o.dynamic
      const lim=free?[range.move,range.move,range.lift]:[range.move,range.move]
      const at=x=>[round(x[0],.01),free?round(x[2],.01):0,round(x[1],.01)]
      knobs.push({id:'move:'+o.id,kind:'move',part:i,members,moved:[...members,...riders],name,
        lo:lim.map(v=>-v),hi:lim,unit:lim.map(()=>1),cost:x=>size(at(x))*1+(at(x).filter(Boolean).length>1?.05:0),
        apply:(w,x)=>shift(w,[...members,...riders],at(x)),snap:x=>{const d=at(x);return free?[d[0],d[2],d[1]]:[d[0],d[2]]},
        say:x=>'move '+the(name)+' '+direction(at(x))+carried,
        change:x=>({property:'position',from:o.pos.map(v=>round(v,.001)),to:o.pos.map((v,k)=>round(v+at(x)[k],.001)),unit:'m'}),
        range:'move '+the(name)+' up to '+length(range.move)})
    }
    const single=members.length===1
    if(single&&!pinned&&has('turn')&&o.kind!=='Ball'){
      const spin=(id,axis,limit,say)=>knobs.push({id:id+':'+o.id,kind:'turn',part:i,members,moved:[i,...riders],name,
        lo:[-limit],hi:[limit],unit:[45],cost:x=>Math.abs(x[0])/45,snap:x=>[round(x[0],1)],
        apply:(w,x)=>{
          const it=w.items[i],before=worldAABB(it).min[1]
          it.rot=degrees(new Quaternion().setFromAxisAngle(axis,x[0]*rad).multiply(quat(it.rot)))
          // Keep the lowest point where it was, so a fixed part never sinks or lifts off.
          if(id==='tilt')it.pos[1]=round(it.pos[1]+before-worldAABB(it).min[1],1e-5)
        },say:x=>say(round(x[0],1)),
        change:x=>({property:id==='turn'?'direction':'tilt',from:0,to:round(x[0],1),unit:'degrees'}),
        range:(id==='turn'?'turn ':'tilt ')+the(name)+' up to '+limit+'°'})
      const round_=['Cylinder','Cone'].includes(o.kind)&&Math.abs(o.rot[0])+Math.abs(o.rot[2])<.01
      if(!round_)spin('turn',new Vector3(0,1,0),range.turn,a=>'turn '+the(name)+' '+Math.abs(a)+'° '+(a>0?'counterclockwise':'clockwise')+', seen from above')
      if(!o.dynamic)spin('tilt',alongX?new Vector3(0,0,1):new Vector3(1,0,0),range.tilt,a=>
        'tilt '+the(name)+' '+Math.abs(a)+'°, '+(alongX?(a>0?'right':'left'):(a>0?'back':'front'))+' side up')
    }
    if(single&&!pinned&&has('size')){
      const scale=(id,axes,more,less)=>{
        const limit=Math.log2(range.size),value=x=>axes.map(a=>round(o.size[a]*2**x[0],.01))
        knobs.push({id:id+':'+o.id,kind:'size',part:i,members,moved:[i,...riders],name,
          lo:[-limit],hi:[limit],unit:[1],cost:x=>Math.abs(x[0]),
          snap:x=>[Math.log2(Math.max(.01,value(x)[0])/o.size[axes[0]])],
          apply:(w,x)=>{
            const it=w.items[i],before=worldAABB(it)
            axes.forEach((a,k)=>{it.size[a]=Math.max(.01,value(x)[k])})
            const after=worldAABB(it)
            it.pos[1]=round(it.pos[1]+before.min[1]-after.min[1],1e-5)
            const top=worldAABB(it).max[1]-before.max[1]
            if(riders.length&&top)shift(w,riders,[0,top,0])
          },
          say:x=>{const d=value(x)[0]-o.size[axes[0]];return 'make '+the(name)+' '+length(d)+' '+(d>0?more:less)},
          change:x=>({property:id,from:round(o.size[axes[0]],.001),to:value(x)[0],unit:'m'}),
          range:'make '+the(name)+' from '+tidy(1/range.size)+' to '+range.size+' times as '+(more==='taller'?'tall':more==='longer'?'long':more==='wider'?'wide':'big')})
      }
      if(o.kind==='Ball'||o.kind==='Mesh'||o.dynamic)scale('size',[0,1,2],'bigger','smaller')
      else{
        scale('height',[1],'taller','shorter')
        if(['Cylinder','Cone'].includes(o.kind))scale('width',[0,2],'wider','narrower')
        else{scale('length',[0],'longer','shorter');scale('width',[2],'wider','narrower')}
      }
    }
    // The launched object keeps its place, turn and size. Its material may change.
    const material=open&&(!frozenParts.has(i)||i===actor&&!ctx.locked.has(i)||explicit)
    if(material&&has('mass')&&o.dynamic){
      const limit=Math.log2(range.mass),value=x=>tidy(clip(o.mass*2**x[0],.01,9000))
      knobs.push({id:'mass:'+o.id,kind:'mass',part:i,members:[i],moved:[],name:o.name,
        lo:[-limit],hi:[limit],unit:[1],cost:x=>Math.abs(x[0]),snap:x=>[Math.log2(value(x)/o.mass)],
        apply:(w,x)=>{w.items[i].mass=value(x)},
        say:x=>'make '+the(o.name)+' '+kilos(Math.abs(value(x)-o.mass))+(value(x)>o.mass?' heavier':' lighter')+' ('+kilos(o.mass)+' to '+kilos(value(x))+')',
        change:x=>({property:'mass',from:o.mass,to:value(x),unit:'kg'}),
        range:'make '+the(o.name)+' '+kilos(o.mass/range.mass)+' to '+kilos(o.mass*range.mass)})
    }
    for(const [prop,more,less] of [['friction','grippier','more slippery'],['bounce','bouncier','less bouncy']]){
      if(!material||!has(prop))continue
      const value=x=>round(clip(o[prop]+x[0],0,1),.01)
      knobs.push({id:prop+':'+o.id,kind:prop,part:i,members:[i],moved:[],name:o.name,
        lo:[-Math.min(range[prop],o[prop])],hi:[Math.min(range[prop],1-o[prop])],unit:[.5],cost:x=>Math.abs(x[0])/.5,snap:x=>[value(x)-o[prop]],
        apply:(w,x)=>{w.items[i][prop]=value(x)},
        say:x=>'make '+the(o.name)+' '+(value(x)>o[prop]?more:less)+' ('+prop+' '+tidy(o[prop])+' to '+value(x)+')',
        change:x=>({property:prop,from:o[prop],to:value(x),unit:''}),
        range:'set the '+prop+' of '+the(o.name)+' anywhere from '+tidy(Math.max(0,o[prop]-range[prop]))+' to '+tidy(Math.min(1,o[prop]+range[prop]))})
    }
  })
  // Gravity and wind change everything at once, so they carry a surcharge.
  if(has('gravity')&&world.gravity>0){
    const g=world.gravity,limit=Math.log2(range.gravity),value=x=>tidy(g*2**x[0])
    knobs.push({id:'gravity',kind:'gravity',part:null,members:[],moved:[],name:'gravity',global:true,
      lo:[-limit],hi:[limit],unit:[1],cost:x=>x[0]?.5+Math.abs(x[0]):0,snap:x=>[Math.log2(value(x)/g)],
      apply:(w,x)=>{w.gravity=value(x)},
      say:x=>(value(x)>g?'raise':'lower')+' gravity from '+tidy(g)+' to '+value(x)+' m/s²',
      change:x=>({property:'gravity',from:g,to:value(x),unit:'m/s²'}),
      range:'set gravity from '+tidy(g/range.gravity)+' to '+tidy(g*range.gravity)+' m/s²'})
  }
  if(has('wind')){
    const at=x=>x.map(v=>round(v,.1)),old=(world.systems?.fields??[]).findIndex(f=>f.enabled&&f.type==='acceleration')
    const name='wind',blow=([x,z])=>[x&&Math.abs(x)+' m/s² '+(x>0?'to the right':'to the left'),z&&Math.abs(z)+' m/s² toward the '+(z>0?'front':'back')].filter(Boolean).join(' and ')
    knobs.push({id:'wind',kind:'wind',part:null,members:[],moved:[],name,global:true,
      lo:[-range.wind,-range.wind],hi:[range.wind,range.wind],unit:[5,5],cost:x=>size(at(x))?.5+size(at(x))/5:0,snap:at,
      apply:(w,x)=>{
        const [ax,az]=at(x)
        w.systems??={joints:[],fields:[],agents:[]}
        if(old>=0){const a=w.systems.fields[old].acceleration;w.systems.fields[old].acceleration=[round(a[0]+ax,1e-4),a[1],round(a[2]+az,1e-4)]}
        else w.systems.fields.push({id:'design-wind',type:'acceleration',enabled:true,name:'Wind',center:[0,50,0],size:[400,120,400],acceleration:[ax,0,az]})
      },
      say:x=>(old>=0?'push the wind ':'add a steady wind of ')+blow(at(x)),
      change:x=>({property:'wind',from:old>=0?world.systems.fields[old].acceleration:[0,0,0],to:at(x),unit:'m/s²'}),
      range:'add wind up to '+range.wind+' m/s² in any level direction'})
  }
  return {knobs:knobs.filter(k=>k.hi.some((v,d)=>v-k.lo[d]>1e-6)),supports}
}

const compose=(world,cand)=>{const w=copy(world);for(const {knob,x} of cand)knob.apply(w,x);return w}
const costOf=cand=>cand.reduce((s,c)=>s+c.knob.cost(c.x),0)+.25*(cand.length-1)
const snapped=cand=>cand.map(({knob,x})=>({knob,x:knob.snap(x.map((v,d)=>clip(v,knob.lo[d],knob.hi[d])))}))
const keyOf=cand=>cand.map(c=>c.knob.id+'@'+c.x.map(v=>v.toFixed(4)).join(',')).join('|')
const scaled=(cand,t)=>cand.map(c=>({knob:c.knob,x:c.x.map(v=>v*t)}))

// ---------- validity ----------
// Cheap check on moved parts only. The Rapier preflight and settle test run on every finalist.
function clash(base,next,moved,supports){
  const set=new Set(moved)
  for(const i of moved){
    const a=next.items[i],was=base.items[i],box=worldAABB(a)
    if(base.floor&&box.min[1]<Math.min(-.004,worldAABB(was).min[1]-.002))return a.name+' would sink into the floor'
    for(let j=0;j<next.items.length;j++){
      if(set.has(j)&&j<=i)continue
      const b=next.items[j]
      if(jointed(base,a.id,b.id)||!boxesTouch(box,worldAABB(b)))continue
      const now=pairPenetration(a,b)
      if(now>.004&&now>Math.max(0,pairPenetration(was,base.items[j]))+.002)return a.name+' would overlap '+b.name
    }
  }
  for(let i=0;i<next.items.length;i++){
    if(!supports[i].length||!set.has(i)&&!supports[i].some(s=>set.has(s)))continue
    if(base.systems?.joints?.some(j=>j.a===base.items[i].id||j.b===base.items[i].id))continue
    if(!supportsOf(next,i).length)return next.items[i].name+' would be left hanging'
  }
  return null
}

// ---------- goal and launches ----------
function compile(world,actor,goal){
  const text=typeof goal==='string'?goal:goal?.text??''
  const checks=typeof goal==='string'?null:goal?.checks
  return compileScenario(text,{engine:'rapier',world,actor,...(checks?.length?{goalChecks:checks}:{})}).goal
}
const asLaunches=launch=>{
  const list=Array.isArray(launch)&&typeof launch[0]==='number'?[{vel:launch}]:[launch].flat()
  if(!list.length||list.length>8||list.some(l=>!Array.isArray(l?.vel)||l.vel.length!==3||!l.vel.every(Number.isFinite)))
    throw Error('Give one to eight launches, each with a velocity [x, y, z].')
  return list.map((l,i)=>({id:l.id??i+1,vel:[...l.vel],...(l.pushes?{pushes:asPushes(l.pushes)}:{})}))
}
// An action is one launch, or several timed pushes: {vel, pushes:[{vel, at}]}. vel is the first push.
function asPushes(list){
  if(!Array.isArray(list)||!list.length||list.length>5||list[0].at!==0||
    list.some((p,i)=>!Array.isArray(p?.vel)||p.vel.length!==3||!p.vel.every(Number.isFinite)||!Number.isFinite(p.at)||(i&&p.at<=list[i-1].at)))
    throw Error('Give one to five pushes in order, the first at 0 s, each with a velocity [x, y, z] and a time.')
  return list.map(p=>({vel:[...p.vel],at:p.at}))
}
const act=(frozen,action,seconds,replay,substeps=1)=>action.pushes?
  replayPlan(frozen,{id:action.id,pushes:action.pushes,seconds},{substeps,poses:replay}):simulate(frozen,action,seconds,replay,substeps)
// Small errors in every push of the action.
function actionErrors(action,count,o){
  const first=launchErrors(action.vel,count,o)
  if(!action.pushes)return first
  const rest=action.pushes.slice(1).map((p,k)=>launchErrors(p.vel,count,{...o,seed:(o.seed??1)+7919*(k+1)}))
  return first.map((l,i)=>({...l,pushes:action.pushes.map((p,k)=>({at:p.at,vel:k?rest[k-1][i].vel:l.vel}))}))
}
// A fixed set of small launch errors. The same seed always gives the same set.
export function launchErrors(vel,count,{seed=1,spread=LAUNCH_ERROR,offset=0}={}){
  const [x,y,z]=vel,flat=Math.hypot(x,z),speed=Math.hypot(flat,y)
  const h0=Math.atan2(z,x),e0=Math.atan2(y,flat)
  const turn=[2,3,5].map((_,k)=>((seed*(k+1)*.6180339887)%1+1)%1)
  return Array.from({length:count},(_,i)=>{
    const u=[2,3,5].map((b,k)=>((halton(i+1+offset,b)+turn[k])%1)*2-1)
    const s=speed*(1+u[0]*spread.speed),h=h0+u[1]*spread.heading*rad,e=e0+u[2]*spread.lift*rad
    return {id:1000+offset+i,vel:[s*Math.cos(e)*Math.cos(h),s*Math.sin(e),s*Math.cos(e)*Math.sin(h)]}
  })
}

function random(seed){
  let a=seed>>>0||1
  return ()=>{a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296}
}
const normal=rng=>Math.sqrt(-2*Math.log(1-rng()))*Math.cos(2*Math.PI*rng())

// Small diagonal CMA-ES. Coordinates are in units of cost, so one step size fits all knobs.
class Evolution{
  constructor(mean,sigma,rng){
    const n=mean.length
    Object.assign(this,{n,mean:[...mean],sigma,rng,var:mean.map(()=>1),pc:mean.map(()=>0),ps:mean.map(()=>0),age:0})
    this.pop=4+Math.floor(3*Math.log(n+1))
    const mu=this.pop>>1,w=Array.from({length:mu},(_,i)=>Math.log(mu+.5)-Math.log(i+1)),s=w.reduce((a,b)=>a+b)
    this.w=w.map(v=>v/s)
    this.mueff=1/this.w.reduce((a,v)=>a+v*v,0)
    this.cs=(this.mueff+2)/(n+this.mueff+5)
    this.ds=1+this.cs+2*Math.max(0,Math.sqrt((this.mueff-1)/(n+1))-1)
    this.cc=(4+this.mueff/n)/(n+4+2*this.mueff/n)
    this.c1=Math.min(.5,2/((n+1.3)**2+this.mueff)*(n+2)/3)
    this.cm=Math.min(1-this.c1,2*(this.mueff-2+1/this.mueff)/((n+2)**2+this.mueff)*(n+2)/3)
    this.chi=Math.sqrt(n)*(1-1/(4*n)+1/(21*n*n))
  }
  ask(){return this.mean.map((m,d)=>m+this.sigma*Math.sqrt(this.var[d])*normal(this.rng))}
  tell(rows){
    this.age++
    const best=rows.toSorted((a,b)=>a.f-b.f).slice(0,this.w.length),old=this.mean
    if(!best.length)return
    const total=this.w.slice(0,best.length).reduce((a,b)=>a+b)
    this.mean=old.map((_,d)=>best.reduce((s,r,i)=>s+this.w[i]/total*r.x[d],0))
    const y=this.mean.map((m,d)=>(m-old[d])/this.sigma)
    this.ps=this.ps.map((p,d)=>(1-this.cs)*p+Math.sqrt(this.cs*(2-this.cs)*this.mueff)*y[d]/Math.sqrt(this.var[d]))
    const len=size(this.ps),still=len/Math.sqrt(1-(1-this.cs)**(2*this.age))<(1.4+2/(this.n+1))*this.chi?1:0
    this.pc=this.pc.map((p,d)=>(1-this.cc)*p+still*Math.sqrt(this.cc*(2-this.cc)*this.mueff)*y[d])
    this.var=this.var.map((v,d)=>Math.max(1e-6,(1-this.c1-this.cm)*v+this.c1*this.pc[d]**2+
      this.cm*best.reduce((s,r,i)=>s+this.w[i]/total*((r.x[d]-old[d])/this.sigma)**2,0)))
    this.sigma=clip(this.sigma*Math.exp(this.cs/this.ds*(len/this.chi-1)),.004,1.5)
  }
}

// ---------- the search ----------
class Search{
  constructor(world,actor,goal,launch,o){
    if(!world.items[actor]?.dynamic)throw Error('Choose a movable launch object.')
    Object.assign(this,{world,actor,goalText:goal,mode:o.mode??'fix',seconds:o.seconds??4,seed:o.seed??1,assets:o.assets??new Map(),
      onProgress:o.onProgress,signal:o.signal,want:o.want??5,yieldMs:o.yieldMs??15})
    if(!['fix','robust','prevent'].includes(this.mode))throw Error('Mode must be fix, robust or prevent.')
    const longest=[launch].flat().some(l=>l?.pushes)?30:10
    if(!(this.seconds>=1&&this.seconds<=longest)||longest===10&&!Number.isInteger(this.seconds))throw Error('Use a whole number of seconds from 1 to 10.')
    this.maxSims=o.maxSims??1500
    this.budgetMs=o.budgetMs??30000
    this.launches=asLaunches(launch)
    if(this.launches.some(l=>l.pushes?.at(-1).at>=this.seconds))throw Error('The last push comes after the end of the replay.')
    if(this.mode==='robust'&&this.launches.length>1)throw Error('Reliability is measured around one launch.')
    this.goal=compile(world,actor,goal)
    if(this.goal.actor!==actor)throw Error('The goal launches “'+world.items[this.goal.actor].name+'”, not “'+world.items[actor].name+'”.')
    this.rng=random(this.seed)
    this.sims=0
    this.steps=0
    this.invalid=0
    this.skipped=0
    this.cache=new Map()
    this.start=performance.now()
    this.lastYield=this.start
    const allow=o.allow??{},props=new Set(allow.properties??PROPERTIES)
    for(const p of props)if(!PROPERTIES.includes(p))throw Error('Unknown property “'+p+'”. Use '+PROPERTIES.join(', ')+'.')
    const locked=new Set((o.lock??[]).map(r=>partIndex(world,r)))
    const named=allow.parts?new Set(allow.parts.map(r=>partIndex(world,r))):null
    const frozenParts=new Set([...goalParts(world,this.goal),actor])
    // Naming a part frees it, even the launched object or the target. Locks always win.
    if(named)for(const i of named)frozenParts.delete(i)
    for(const i of locked)frozenParts.add(i)
    const spread={...LAUNCH_ERROR,...o.launchError}
    this.range={...RANGE,...o.range}
    const ctx={frozenParts,locked,launches:this.launches,range:this.range,explicit:Boolean(named),actor,allowProp:props,
      allowPart:i=>!locked.has(i)&&(!named||named.has(i))}
    if(named&&!allow.properties){props.delete('gravity');props.delete('wind')}
    Object.assign(this,buildKnobs(world,ctx),{frozenParts,spread})
    this.goalMoves=named&&[...named].some(i=>goalParts(world,this.goal).has(i))
    // Search and check sets never share a launch, so a reported gain is not self-scored.
    this.trial=actionErrors(this.launches[0],12,{seed:this.seed,spread})
    this.check=actionErrors(this.launches[0],o.checks??(this.mode==='robust'?40:16),{seed:this.seed,spread,offset:500})
  }
  get spent(){return Math.max(this.sims/this.maxSims,(performance.now()-this.start)/this.budgetMs)}
  over(share=1){return this.signal?.aborted||this.spent>=share}
  async breathe(phase){
    const now=performance.now()
    if(now-this.lastYield<this.yieldMs)return
    this.onProgress?.({phase:phase??this.phase,done:Math.min(1,this.spent),sims:this.sims,found:this.found?.length??0})
    await new Promise(r=>setTimeout(r))
    this.lastYield=performance.now()
  }
  // Build a world once, then replay any number of launches and rates from its snapshot.
  build(world,goal=this.goal){
    const sim=new Simulation(world,this.assets,light(world))
    try{const f=freeze(sim,world,this.actor);f.goal=goal;return f}finally{sim.free()}
  }
  sim(frozen,action,substeps=1,replay=false){
    this.sims+=substeps
    this.steps+=this.seconds*120*substeps
    return act(frozen,action,this.seconds,replay,substeps)
  }
  baseline(){
    const f=this.base=this.build(this.world)
    this.baseRows=this.launches.map(l=>this.sim(f,l,1,true))
    this.baseRates=this.launches.map((l,k)=>RATES.map((s,i)=>i?this.sim(f,l,s).score.pass:this.baseRows[k].score.pass))
    // Volumes swept by everything that moves, in short windows. A part that stays outside
    // all of them before and after its change cannot alter the outcome.
    const rows=this.mode==='robust'?[...this.baseRows,...this.trial.slice(0,6).map(l=>this.sim(f,l,1,true))]:this.baseRows
    const dyn=f.dynamic.map(([i])=>i),n=dyn.length
    this.swept=dyn.map(()=>[])
    for(const r of rows)for(let s=0;s<n;s++){
      const o=this.world.items[dyn[s]],reach=o.kind==='Ball'?o.size[0]/2:size(o.size)/2,frames=r.poses.length/(7*n)
      for(let a=0;a<frames;a+=8){
        const box={min:[Infinity,Infinity,Infinity],max:[-Infinity,-Infinity,-Infinity]}
        for(let t=a;t<Math.min(frames,a+9);t++)for(let k=0;k<3;k++){
          const v=r.poses[(t*n+s)*7+k]
          box.min[k]=Math.min(box.min[k],v-reach-.05);box.max[k]=Math.max(box.max[k],v+reach+.05)
        }
        const last=this.swept[s].at(-1)
        if(!last||box.min.some((v,k)=>Math.abs(v-last.min[k])>1e-3)||box.max.some((v,k)=>Math.abs(v-last.max[k])>1e-3))this.swept[s].push(box)
      }
    }
    this.sweptBy=dyn
  }
  reached(box,except){return this.swept.some((list,s)=>!except.has(this.sweptBy[s])&&list.some(b=>boxesTouch(b,box)))}
  idle(cand,next){
    if(this.goalMoves)return false
    return cand.every(({knob})=>{
      if(knob.global)return false
      if(!knob.moved.length)return !this.world.items[knob.part].dynamic&&!this.reached(worldAABB(this.world.items[knob.part]),new Set())
      const own=new Set(knob.moved)
      return knob.moved.every(i=>!this.reached(worldAABB(this.world.items[i]),own)&&!this.reached(worldAABB(next.items[i]),own))
    })
  }
  // Score one candidate at 120 Hz. Lower f is better, ok means the aim is met.
  async score(raw,launches=null){
    const cand=snapped(raw),key=keyOf(cand)+(launches?'#'+launches.length:'')
    if(this.cache.has(key))return this.cache.get(key)
    await this.breathe()
    let out
    const next=compose(this.world,cand),moved=[...new Set(cand.flatMap(c=>c.knob.moved))]
    if(cand.every(c=>c.x.every(v=>!v)))out=null
    else if(moved.length&&clash(this.world,next,moved,this.supports)){this.invalid++;out=null}
    else if((launches?.length??0)<=5&&this.idle(cand,next)){this.skipped++;out={cand,cost:costOf(cand),...this.baseScore,idle:true}}
    else{
      syncLiveApertures(next)
      let rows=null
      try{
        const f=this.build(next,this.goalMoves?compile(next,this.actor,this.goalText):this.goal)
        rows=(launches??this.launches).map(l=>this.sim(f,l))
      }catch(e){if(!/Unstable|unsafe|recursive/i.test(e.message)&&!this.goalMoves)throw e}
      out=rows?{cand,cost:costOf(cand),...this.judge(rows)}:null
      if(!rows)this.invalid++
    }
    this.cache.set(key,out)
    return out
  }
  judge(rows){
    const n=rows.length,wins=rows.filter(r=>r.score.pass).length
    if(this.mode==='prevent'){
      const near=rows.reduce((s,r,i)=>s+1/(1+4*deviation(this.baseRows[i].path,r.path)),0)/n
      return {ok:!wins,wins,loss:wins/n+near}
    }
    return {ok:wins===n,wins,loss:rows.reduce((s,r)=>s+Math.min(4,r.score.loss),0)/n,same:rows.every((r,i)=>r.checksum===this.baseRows[i]?.checksum)}
  }
  value(e){return !e?9:e.ok?e.cost-10:e.loss+.03*e.cost}
  // Coarse points of one knob: rings of growing size, plus spots on the launch's own path.
  coarse(knob){
    const list=[],n=knob.lo.length
    const push=x=>{if(x.every((v,d)=>v>=knob.lo[d]-1e-9&&v<=knob.hi[d]+1e-9))list.push({knob,x})}
    if(n===1){
      const far=Math.max(-knob.lo[0],knob.hi[0])
      for(const t of [.07,.15,.3,.5,.75,1])for(const s of [1,-1])push([clip(s*t*far,knob.lo[0],knob.hi[0])])
      return list
    }
    const wheel=[[1,0],[-1,0],[0,1],[0,-1],[.71,.71],[-.71,.71],[.71,-.71],[-.71,-.71]]
    const far=knob.hi[0]
    for(const r of [.05,.12,.25,.5,1])for(const [k,[a,b]] of wheel.entries())
      if(r>.05||k<4)push([a*r*far,b*r*far,...(n>2?[0]:[])])
    if(n>2)for(const r of [.1,.25,.5,1])for(const s of [1,-1])push([0,0,s*r*knob.hi[2]])
    if(knob.kind==='move'){
      const o=this.world.items[knob.part],box=worldAABB(o),path=this.baseRows[0].path
      for(let k=1;k<=6;k++){
        const j=3*Math.floor((path.length/3-1)*k/8)
        if(path[j+1]<box.min[1]-.6||path[j+1]>box.max[1]+.6)continue
        push([path[j]-o.pos[0],path[j+2]-o.pos[2],...(n>2?[0]:[])])
      }
    }
    return list
  }
  // Try single changes from the smallest up. Stop early once clearly larger changes add nothing.
  async singles(share){
    this.phase='Trying one change at a time'
    const queue=this.knobs.flatMap(k=>this.coarse(k)).map(c=>({c:snapped([c]),cost:costOf(snapped([c]))})).sort((a,b)=>a.cost-b.cost)
    const board=new Map(this.knobs.map(k=>[k,{knob:k,rows:[],tested:0}])),wins=[]
    this.reachedAll=true
    for(const {c,cost} of queue){
      const row=board.get(c[0].knob)
      if(row.dead||row.win)continue
      if(wins.length>=this.want+2&&cost>2.5*wins[0].cost){this.largerSkipped=true;break}
      if(this.over(share)){this.reachedAll=false;break}
      const e=await this.score(c)
      row.tested++
      if(!e)continue
      row.rows.push(e)
      if(e.ok){row.win=e;wins.push(e)}
    }
    this.untested=[...board.values()].filter(r=>!r.tested).map(r=>r.knob)
    return [...board.values()]
  }
  best(row){return row.rows.reduce((a,b)=>this.value(b)<this.value(a)?b:a,row.rows[0])}
  // Refine one or two knobs together. Returns the first working candidate, if any.
  refiner(knobs,starts){
    const units=knobs.flatMap(k=>k.unit),from=starts.flatMap(e=>e.x).map((v,d)=>v/units[d])
    const split=x=>{let i=0;return knobs.map(knob=>({knob,x:knob.lo.map(()=>x[i]*units[i++])}))}
    return {engine:new Evolution(from,Math.max(.08,.3*size(from)),this.rng),split,knobs,best:null}
  }
  async generation(r){
    const rows=[]
    for(let k=0;k<r.engine.pop&&!this.over(.92);k++){
      let e=null,x
      for(let t=0;t<4&&!e;t++){x=r.engine.ask();e=await this.score(r.split(x))}
      if(!e)continue
      rows.push({x,f:this.value(e)})
      if(!r.best||this.value(e)<this.value(r.best))r.best=e
      if(e.ok)return e
    }
    r.engine.tell(rows)
    return null
  }
  // A one-number knob is squeezed between its best sample and that sample's neighbours.
  async squeeze(row,rounds=7){
    const knob=row.knob
    for(let k=0;k<rounds&&!this.over(.92);k++){
      const best=this.best(row),x=best.cand[0].x[0]
      const xs=[0,...row.rows.map(e=>e.cand[0].x[0])]
      const left=Math.max(knob.lo[0],...xs.filter(v=>v<x-1e-9)),right=Math.min(knob.hi[0],...xs.filter(v=>v>x+1e-9))
      for(const v of [(x+left)/2,(x+right)/2]){
        const e=await this.score([{knob,x:[v]}])
        if(!e)continue
        row.rows.push(e)
        if(e.ok){row.win=e;return e}
      }
    }
    return null
  }
  // Pull a working change back toward no change, then drop directions it does not need.
  async shrink(e){
    let best=e
    const scale=async()=>{
      let lo=0,hi=1
      const from=best.cand
      for(let k=0;k<6;k++){
        const mid=(lo+hi)/2,t=await this.score(scaled(from,mid))
        if(t?.ok){hi=mid;if(t.cost<best.cost)best=t}
        else{lo=mid;this.edge=t}
      }
    }
    await scale()
    const many=best.cand.flatMap(c=>c.x).filter(Boolean).length>1
    if(many){
      // A whole knob can drop out on the way, so look each one up by name.
      for(const {knob:k,x} of best.cand)for(let d=0;d<x.length;d++)for(const t of [0,.5]){
        if(!best.cand.find(o=>o.knob===k)?.x[d])continue
        const trial=best.cand.map(o=>o.knob===k?{knob:o.knob,x:o.x.map((v,k)=>k===d?v*t:v)}:o).filter(o=>o.x.some(Boolean))
        if(!trial.length)continue
        const r=await this.score(trial)
        if(r?.ok&&r.cost<best.cost){best=r;break}
      }
      // A few short steps downhill in cost around the solution.
      const r=this.refiner(best.cand.map(c=>c.knob),best.cand),sigma=.15*Math.max(.1,best.cost)
      r.engine.sigma=sigma
      for(let k=0;k<12&&!this.over(.95);k++){
        const t=await this.score(r.split(r.engine.ask()))
        if(t?.ok&&t.cost<best.cost){best=t;r.engine.mean=t.cand.flatMap(c=>c.x.map((v,d)=>v/c.knob.unit[d]))}
      }
      await scale()
    }
    return best
  }
  // ---------- final checks, always from a fresh world ----------
  verify(cand){
    const world=JSON.parse(JSON.stringify(compose(this.world,cand)))
    syncLiveApertures(world)
    const bad=reason=>({state:'invalid',reason,world})
    this.basePreflight??=preflightRapier(this.world,{tol:.005,assets:this.assets})
    const {introduced}=diffPreflightIssues(this.basePreflight,preflightRapier(world,{tol:.005,assets:this.assets}))
    if(introduced.length)return bad(introduced[0].a+' would overlap '+introduced[0].b)
    this.baseSettle??=this.settle(this.world)
    const moved=this.settle(world).find(i=>!this.baseSettle.has(i.id))
    if(moved)return bad(moved.name+' would not stay where it is put')
    let goal
    try{goal=compile(world,this.actor,this.goalText)}catch(e){return bad('The goal no longer fits this world. '+e.message)}
    if(!this.goalMoves&&JSON.stringify(goal)!==JSON.stringify(this.goal))return bad('It would change the goal itself')
    const f=this.build(world,goal)
    if(this.mode!=='prevent'&&(this.launches[0].pushes??this.launches).some(p=>size(p.vel)>.05)){
      const still={id:0,vel:[0,0,0]}
      this.baseStill??=this.sim(this.base,still).score.pass
      if(!this.baseStill&&this.sim(f,still).score.pass)return bad('It would happen without any launch')
    }
    const good=p=>this.mode==='prevent'?!p:p
    const rows=[],rates=this.launches.map((l,i)=>RATES.map(s=>{
      const r=this.sim(f,l,s)
      if(s===1)rows[i]=r
      return r.score.pass
    }))
    return {state:rates.flat().every(good)?'ok':'sensitive',world,frozen:f,rates,row:rows[0]}
  }
  settle(world){
    const w=copy(world)
    w.items[this.actor].vel=[0,0,0]
    const list=w.items.some(o=>o.asset)?this.settleMeshes(w):runSettleTest(w,{expectMotionIds:new Set([w.items[this.actor].id])})
    return Object.assign(list,{has:id=>list.some(i=>i.id===id)})
  }
  settleMeshes(world){
    const sim=new Simulation(world,this.assets,light(world))
    try{
      for(let k=0;k<120;k++)sim.step()
      return world.items.filter(o=>{
        const p=o.dynamic&&o!==world.items[this.actor]&&sim.bodies.get(o.id).translation()
        return p&&Math.hypot(p.x-o.pos[0],p.y-o.pos[1],p.z-o.pos[2])>.15
      }).map(o=>({id:o.id,name:o.name}))
    }finally{sim.free()}
  }
  reliability(frozen,count=this.check.length){
    let n=0
    for(const l of this.check.slice(0,count))if(this.sim(frozen,l).score.pass===(this.mode!=='prevent'))n++
    return {passed:n,of:count}
  }
  // Settle on the smallest change that holds up. Slightly larger steps are tried when the
  // smallest one only works at one rate, or sits right on the edge.
  async finish(e){
    let fallback=null,bad=null,least=null
    const tried=new Set()
    for(const t of [1,1.04,1.1,1.2,1.35,1.6,2,2.5]){
      const cand=snapped(scaled(e.cand,t)),key=keyOf(cand)
      if(tried.has(key)||this.signal?.aborted)continue
      tried.add(key)
      const quick=await this.score(cand)
      if(!quick?.ok)continue
      const v=this.verify(cand)
      await this.breathe('Checking at three rates')
      if(v.state!=='ok'){bad??={...v,cand};continue}
      least??=costOf(cand)
      const quality=this.reliability(v.frozen,8)
      const option={cand,...v,cost:costOf(cand),least,quality}
      if(quality.passed>=5)return {option,bad}
      if(!fallback||quality.passed>fallback.quality.passed+1)fallback=option
      if(this.over(1.1))break
    }
    return {option:fallback,bad}
  }
  describe(o){
    const steps=o.cand.map(c=>c.knob.say(c.x))
    return {
      sentence:upper(steps.join(', and '))+'.',
      // least is the smallest amount of the same change that already worked at all three rates.
      cost:round(o.cost,.001),least:round(o.least??o.cost,.001),
      changes:o.cand.map(c=>({part:c.knob.part==null?null:this.world.items[c.knob.part].id,name:c.knob.name,kind:c.knob.kind,...c.knob.change(c.x)})),
      rates:o.rates&&{hz:[120,240,480],happens:o.rates},
      before:this.baseRows[0].score.tests.map(t=>t.detail).join(' · '),
      after:o.row?.score.tests.map(t=>t.detail).join(' · '),
      ...(o.reliable?{reliable:o.reliable,fragile:fragile(o)}:{}),
      world:o.world,
    }
  }
}

// Works for this launch but hardly any other. Offered last, and labelled.
const fragile=o=>o.reliable.passed<o.reliable.of/4

// Keep a varied list: one answer per knob set, at most two about the same part.
function pick(list,want){
  const out=[],sets=new Set(),parts=new Map()
  for(const o of list){
    const set=o.cand.map(c=>c.knob.kind+c.knob.part).sort().join('|'),part=o.cand.map(c=>c.knob.part).sort().join('|')
    if(sets.has(set)||(parts.get(part)??0)>=2)continue
    // A pair that only adds to a change already on the list teaches nothing.
    if(o.cand.length>1&&out.some(p=>p.cand.length===1&&o.cand.some(c=>c.knob.id===p.cand[0].knob.id)))continue
    sets.add(set);parts.set(part,(parts.get(part)??0)+1)
    out.push(o)
    if(out.length>=want)break
  }
  return out
}

function searchedText(s,pairs){
  const ranges=s.knobs.filter(k=>!s.untested?.includes(k)).map(k=>k.range)
  return {ranges,pairs,complete:Boolean(s.reachedAll)&&!s.largerSkipped,
    note:s.largerSkipped?'Much larger changes were skipped once small ones worked.':s.reachedAll?null:'The largest changes were not reached within the budget.',notReached:(s.untested??[]).map(k=>k.range),
    held:[...s.frozenParts].map(i=>s.world.items[i].name),sims:s.sims,steps:s.steps,invalid:s.invalid,skipped:s.skipped,ms:Math.round(performance.now()-s.start)}
}

async function fixOrPrevent(s){
  const prevent=s.mode==='prevent',rows=s.baseRates.flat()
  if(rows.every(p=>p!==prevent))return {status:'already',message:prevent?'It already does not happen with this launch.':'It already works with this launch at all three rates.'}
  const nowPass=s.baseRows.filter(r=>r.score.pass).length
  s.baseScore={...s.judge(s.baseRows)}
  if(!s.knobs.length)return {status:'none',message:'Nothing is allowed to change. Unlock a part or allow another property.'}
  s.found=[]
  const sensitive=[],rejected=[]
  const settle=async e=>{
    const {option,bad}=await s.finish(await s.shrink(e))
    if(option)s.found.push(option)
    else if(bad?.state==='sensitive')sensitive.push(bad)
    else if(bad)rejected.push(bad.reason)
  }
  const board=await s.singles(.45)
  s.phase='Making working changes smaller'
  for(const row of board.filter(r=>r.win).sort((a,b)=>a.win.cost-b.win.cost).slice(0,s.want+3)){
    if(s.over(.8))break
    await settle(row.win)
  }
  // Refine knobs that moved the score, cheapest halving first: many briefly, few for longer.
  const promising=board.filter(r=>!r.win&&r.rows.length).map(r=>({...r,top:s.best(r)}))
    .filter(r=>!r.top.idle&&s.value(r.top)<s.baseScore.loss+.02).sort((a,b)=>s.value(a.top)-s.value(b.top)).slice(0,10)
  s.phase='Refining the closest ones'
  const live=promising.filter(r=>r.knob.lo.length>1).map(r=>({row:r,...s.refiner([r.knob],[r.top.cand[0]])}))
  for(const r of promising.filter(r=>r.knob.lo.length===1)){
    if(s.found.length>=s.want||s.over(.7))break
    const e=await s.squeeze(r)
    if(e)await settle(e)
  }
  for(let round_=0,pool=live;round_<3&&pool.length;round_++){
    for(const r of pool)for(let g=0;g<3+round_*2;g++){
      if(s.found.length>=s.want||s.over(.75))break
      const e=await s.generation(r)
      if(e){r.done=true;await settle(e);break}
    }
    pool=pool.filter(r=>!r.done).sort((a,b)=>s.value(a.best)-s.value(b.best)).slice(0,Math.ceil(pool.length/2))
  }
  let pairs=0
  if(s.found.length<2){
    s.phase='Trying two changes together'
    const top=board.filter(r=>r.rows.some(e=>!e.idle)).map(r=>({knob:r.knob,top:s.best(r)}))
      .filter(r=>!r.top.ok).sort((a,b)=>s.value(a.top)-s.value(b.top)).slice(0,6)
    const teams=top.flatMap((a,i)=>top.slice(i+1).map((b,j)=>({a,b,rank:2*i+j}))).sort((p,q)=>p.rank-q.rank).slice(0,8)
      .map(({a,b})=>s.refiner([a.knob,b.knob],[a.top.cand[0],b.top.cand[0]]))
    for(let round_=0,pool=teams;round_<4&&pool.length;round_++){
      for(const r of pool)for(let g=0;g<2+round_*2;g++){
        if(s.found.length>=2||s.over(.92))break
        pairs++
        const e=await s.generation(r)
        if(e){r.done=true;await settle(e);break}
      }
      pool=pool.filter(r=>!r.done).sort((a,b)=>s.value(a.best)-s.value(b.best)).slice(0,Math.ceil(pool.length/2))
    }
    // Two parts can block together, so that moving either one alone changes nothing. Spend what
    // is left on random pairs, half of them moves of two parts that the launched object runs into.
    const hit=new Set(s.baseRows.flatMap(r=>r.hits.map(h=>h[0])))
    const near=s.knobs.filter(k=>hit.has(k.part)||top.some(t=>t.knob===k)),blocks=near.filter(k=>k.kind==='move'&&hit.has(k.part))
    const draw=list=>list[Math.floor(s.rng()*list.length)]
    for(let k=0;k<3*s.maxSims&&near.length>1&&s.found.length<2&&!s.over(.85);k++){
      const from=k%2&&blocks.length>1?blocks:near,a=draw(from),b=draw(from)
      if(a===b)continue
      pairs++
      const e=await s.score([a,b].map(knob=>({knob,x:knob.lo.map((lo,d)=>lo+s.rng()*(knob.hi[d]-lo))})))
      if(e?.ok)await settle(e)
    }
  }
  const options=pick(s.found.sort((a,b)=>a.cost-b.cost),s.want)
  s.phase='Trying slightly different launches'
  for(const o of options){
    o.reliable=s.reliability(o.frozen)
    await s.breathe()
  }
  options.sort((a,b)=>fragile(a)-fragile(b)||a.cost-b.cost)
  const before=s.reliability(s.base)
  return {options,sensitive,rejected,pairs:pairs>0,before,nowPass}
}

async function robust(s){
  const nominal=s.launches[0]
  const before=s.reliability(s.base)
  if(before.passed===before.of&&s.baseRates[0].every(Boolean))
    return {status:'already',before,message:'It already works for all '+before.of+' slightly different launches.'}
  const few=[nominal,...s.trial.slice(0,4)],all=[nominal,...s.trial]
  const judge=s.judge
  // Here a candidate is better when more of the nearby launches work.
  s.judge=rows=>{
    const wins=rows.filter(r=>r.score.pass).length,n=rows.length
    return {ok:false,wins,share:wins/n,nominal:rows[0].score.pass,loss:3-3*wins/n+rows.reduce((t,r)=>t+Math.min(2,r.score.loss),0)/n*.5}
  }
  s.baseRows=few.map(l=>s.sim(s.base,l))
  s.baseScore=s.judge(s.baseRows)
  if(!s.knobs.length)return {status:'none',before,message:'Nothing is allowed to change. Unlock a part or allow another property.'}
  s.found=[]
  const plain=s.score.bind(s)
  s.score=(c,l=few)=>plain(c,l)
  const board=(await s.singles(.45)).filter(r=>r.rows.some(e=>!e.idle)).map(r=>({...r,top:s.best(r)}))
    .sort((a,b)=>s.value(a.top)-s.value(b.top)).slice(0,8)
  s.score=(c,l=all)=>plain(c,l)
  s.phase='Refining the closest ones'
  const finals=[]
  for(const [k,r] of board.entries()){
    if(s.over(.8))break
    const engine=s.refiner([r.knob],[r.top.cand[0]])
    engine.best=await s.score(r.top.cand)
    for(let g=0;g<(k<3?3:1);g++)await s.generation(engine)
    let best=engine.best
    if(!best)continue
    for(const t of [.5,.75]){
      const e=await s.score(scaled(best.cand,t))
      if(e&&e.wins>=best.wins){best=e;break}
    }
    finals.push(best)
  }
  s.judge=judge
  const sensitive=[],rejected=[]
  s.phase='Checking on launches it has not seen'
  for(const e of finals.sort((a,b)=>b.wins-a.wins||a.cost-b.cost)){
    if(s.over(1.3)||s.found.length>=s.want+1)break
    const v=s.verify(e.cand)
    await s.breathe()
    if(v.state==='sensitive')sensitive.push({...v,cand:e.cand})
    if(v.state==='invalid')rejected.push(v.reason)
    if(v.state!=='ok')continue
    const reliable=s.reliability(v.frozen)
    if(reliable.passed>=before.passed+Math.max(2,.1*before.of))s.found.push({cand:e.cand,...v,cost:e.cost,reliable})
  }
  const options=pick(s.found.sort((a,b)=>b.reliable.passed-a.reliable.passed||a.cost-b.cost),s.want)
  return {options,sensitive,rejected,pairs:false,before}
}

// Find changes to the world. Pure: the world passed in is never modified.
//   mode     'fix' | 'robust' | 'prevent'
//   allow    {parts:[id|name|index], properties:[...PROPERTIES]}, default everything but the
//            launched object's place and whatever the goal names
//   lock     [id|name|index], always kept as they are
//   goal     a sentence, or {text, checks} for structured goal checks
export async function designChange(world,actor,goal,launch,options={}){
  const s=new Search(world,actor,goal,launch,options)
  s.phase='Watching what happens now'
  s.baseline()
  const r=await (s.mode==='robust'?robust(s):fixOrPrevent(s))
  const list=(r.options??[]).map(o=>s.describe(o))
  const stopped=Boolean(s.signal?.aborted)
  const searched=searchedText(s,Boolean(r.pairs))
  const sensitive=(r.sensitive??[]).map(o=>({...s.describe(o),label:'timestep sensitive'}))
  const status=r.status??(list.length?'found':stopped?'stopped':'none')
  const aim={fix:'makes this happen',prevent:'stops this',robust:'makes this clearly more reliable'}[s.mode]
  const message=r.message??(list.length?null:stopped?'Stopped before anything was found.':
    'No change that '+aim+' was found in '+s.sims+' simulations'+(s.mode==='robust'&&r.before?'. It works now for '+r.before.passed+' of '+r.before.of+' slightly different launches':'')+(searched.complete?'.':'. '+searched.note)+
    ' That does not prove there is none.'+(sensitive.length?' '+sensitive.length+' looked right but gave different answers at different timesteps, so '+(sensitive.length===1?'it is':'they are')+' not offered.':''))
  s.onProgress?.({phase:'Done',done:1,sims:s.sims,found:list.length})
  return {status,mode:s.mode,message,options:list,sensitive,
    baseline:{rates:{hz:[120,240,480],happens:s.baseRates},detail:s.baseRows[0].score.tests.map(t=>t.detail).join(' · '),...(r.before?{reliable:r.before}:{})},
    searched,launchError:s.spread,seed:s.seed,seconds:s.seconds,stopped}
}

// Both replays for the side-by-side 3D view.
export function designReplay(world,option,actor,goal,launch,seconds,assets=new Map()){
  const action=asLaunches(launch)[0]
  const run=w=>{
    const sim=new Simulation(w,assets,light(w))
    let f
    try{f=freeze(sim,w,actor);f.goal=compile(w,actor,goal)}finally{sim.free()}
    const r=act(f,action,seconds,true)
    const n=f.dynamic.length,slot=f.dynamic.findIndex(([i])=>i===actor),path=[]
    // The view draws one path point per 60 Hz frame. The search keeps only 30 Hz paths.
    for(let k=slot*7;k<r.poses.length;k+=n*7)path.push(r.poses[k],r.poses[k+1],r.poses[k+2])
    return {items:w.items,pass:r.score.pass,path,poses:r.poses,dynamicIds:f.dynamic.map(([i])=>w.items[i].id)}
  }
  return {actorId:world.items[actor].id,frames:Math.round(seconds*60)+1,seconds,firstDiv:null,orig:run(world),mod:run(option.world)}
}

// Same uniform-over-everything search used as the benchmark's comparison: draw a knob and a
// value at random, keep the smallest change that works, verify it the same way.
export async function randomChange(world,actor,goal,launch,options={}){
  const s=new Search(world,actor,goal,launch,options)
  s.baseline()
  if(!s.knobs.length)return {status:'none',options:[],searched:{sims:s.sims}}
  s.baseScore={...s.judge(s.baseRows)}
  const wins=[]
  let draws=0
  while(!s.over(.9)&&draws++<50*s.maxSims){
    const knob=s.knobs[Math.floor(s.rng()*s.knobs.length)]
    const e=await s.score([{knob,x:knob.lo.map((lo,d)=>lo+s.rng()*(knob.hi[d]-lo))}])
    if(e?.ok)wins.push(e)
  }
  for(const e of wins.sort((a,b)=>a.cost-b.cost).slice(0,12)){
    const v=s.verify(e.cand)
    if(v.state==='ok')return {status:'found',options:[s.describe({...v,cand:e.cand,cost:e.cost})],searched:searchedText(s,false)}
  }
  return {status:'none',options:[],searched:searchedText(s,false)}
}

// One line for a worker: if(data.design)return designWorker(data.design,m=>self.postMessage(m))
export async function designWorker({jobId,world,actor,goal,launch,options},post){
  try{
    const result=await designChange(world,actor,goal,launch,{...options,yieldMs:120,
      onProgress:p=>post({designProgress:true,jobId,...p})})
    post({designDone:true,jobId,result})
  }catch(e){post({designDone:true,jobId,error:e.message||'Could not search this world.'})}
}
