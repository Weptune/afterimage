// Portable evidence travels with a scene, never with a renderer or a solver.
import {coordinates,quaternion,vector} from './coordinates.js'

function check(ok,why){if(!ok)throw Error(why)}
const id=s=>typeof s==='string'&&s.length>0&&s.length<=512
const score=x=>x===undefined||(Number.isFinite(x)&&x>=0&&x<=1)
const time=t=>Number.isFinite(t)&&t>=0
export function fields(o,keys,label){
  check(o&&typeof o==='object'&&!Array.isArray(o),'Expected '+label+'.')
  for(const k of Object.keys(o))check(keys.includes(k),'Unknown '+label+' field '+k+'. Use extensions for source metadata.')
}
function extensions(o){
  if(o===undefined)return
  check(o&&typeof o==='object'&&!Array.isArray(o),'Expected an extensions object.')
  // Prevent a decoder from accidentally persisting functions, handles or NaNs.
  function visit(x,depth){
    check(depth<=32,'Extension nesting exceeds 32 levels.')
    if(x===null||['string','boolean'].includes(typeof x)||Number.isFinite(x))return
    check(typeof x==='object'&&(Array.isArray(x)||Object.getPrototypeOf(x)===Object.prototype),'Expected plain JSON in extensions.')
    for(const v of Object.values(x))visit(v,depth+1)
  }
  visit(o,0)
}
export function emptyContext(){
  return {sources:[],nodes:[],tracks:[],actions:[],warnings:[],requires:[]}
}
export function validateContext(scene){
  const ctx=scene.context
  if(ctx===undefined&&!scene.items.some(i=>i.link!==undefined))return
  const keys=Object.keys(emptyContext())
  fields(ctx,[...keys,'extensions'],'world context')
  for(const k of keys)check(Array.isArray(ctx[k]),'Expected a list of '+k+'.')
  check(ctx.nodes.length<=5000&&ctx.tracks.length<=5000&&ctx.actions.length<=100000,'Too many context records.')
  check(ctx.warnings.every(id)&&ctx.requires.every(id),'Invalid warning or capability.')
  extensions(ctx.extensions)
  const sources=new Set(),parents=new Map(),records=new Set()
  for(const s of ctx.sources){
    fields(s,['id','kind','name','frame','extensions'],'source')
    check(id(s.id)&&!sources.has(s.id)&&id(s.name)&&id(s.kind),'Invalid or duplicate source.')
    sources.add(s.id)
    if(s.frame!==undefined)coordinates(s.frame)
    extensions(s.extensions)
  }
  function entity(e){
    check(id(e.id)&&!parents.has(e.id),'Invalid or duplicate entity ID.')
    const l=e.link
    if(l!==undefined){
      fields(l,['source','key','parent','confidence','extensions'],'entity link')
      check((l.source===undefined||sources.has(l.source))&&(l.key===undefined||id(l.key))&&
        (l.parent===undefined||id(l.parent))&&score(l.confidence),'Invalid source, parent or confidence.')
      extensions(l.extensions)
    }
    parents.set(e.id,l?.parent)
  }
  for(const item of scene.items)entity(item)
  for(const n of ctx.nodes){
    fields(n,['id','name','role','position','orientation','link','extensions'],'passive node')
    entity(n)
    check(id(n.role)&&id(n.name)&&vector(n.position),'Invalid passive node.')
    quaternion(n.orientation)
    extensions(n.extensions)
  }
  const done=new Set()
  for(const start of parents.keys()){
    let p=start
    const path=new Set()
    while(p!==undefined&&!done.has(p)){
      check(parents.has(p),'Missing parent '+p+'.')
      check(!path.has(p),'Cyclic entity hierarchy.')
      path.add(p)
      p=parents.get(p)
    }
    for(const k of path)done.add(k)
  }
  function record(r){
    check(id(r.id)&&!records.has(r.id)&&parents.has(r.entity)&&id(r.channel)&&
      (r.source===undefined||sources.has(r.source))&&id(r.unit),'Invalid record ID, target, channel, unit or source.')
    records.add(r.id)
    extensions(r.extensions)
  }
  const common=['id','entity','channel','source','unit','extensions']
  let total=0
  for(const t of ctx.tracks){
    fields(t,[...common,'samples'],'track')
    record(t)
    check(Array.isArray(t.samples)&&t.samples.length>0,'Missing observation samples.')
    total+=t.samples.length
    check(total<=250000,'Keep the world under 250,000 observation samples.')
    let prev=-1,width
    for(const s of t.samples){
      fields(s,['time','value','confidence'],'sample')
      width??=s.value?.length
      check(time(s.time)&&s.time>prev&&score(s.confidence)&&width>0&&width<=256&&vector(s.value,width),
        'Expected increasing timestamps, finite samples and confidence between 0 and 1.')
      if(t.channel==='position')check(width===3&&t.unit==='m','Position tracks require XYZ in metres.')
      if(t.channel==='orientation'){check(t.unit==='xyzw','Expected xyzw orientation.');quaternion(s.value)}
      prev=s.time
    }
  }
  for(const a of ctx.actions){
    fields(a,[...common,'time','value'],'action')
    record(a)
    check(time(a.time)&&a.value?.length>0&&a.value.length<=256&&vector(a.value,a.value.length),'Invalid recorded action.')
    if(a.channel==='impulse')check(a.unit==='N*s'&&vector(a.value),'Expected a 3D impulse in N*s.')
  }
}

// Keep provenance for the remaining bodies. Observations of a removed object
// cannot be silently reassigned to its clone or to another array index.
export function unlink(scene,id){
  const ctx=scene.context
  if(!ctx)return
  for(const e of [...scene.items,...ctx.nodes])if(e.link?.parent===id)delete e.link.parent
  for(const k of ['actions','tracks'])ctx[k]=ctx[k].filter(r=>r.entity!==id)
}

export function recordedWorld(scene,plan,observed,effect){
  const copy=structuredClone(scene)
  const ctx=copy.context??=emptyContext()
  const source=crypto.randomUUID()
  const moving=copy.items.filter(i=>i.dynamic)
  ctx.sources.push({id:source,kind:'sandbox-recording',name:'Demo at 12 Hz',extensions:{effect}})
  for(const cmd of plan)ctx.actions.push({id:crypto.randomUUID(),source,entity:moving[cmd.body].id,
    channel:'impulse',unit:'N*s',value:cmd.impulse,time:cmd.frame/12})
  moving.forEach((i,j)=>ctx.tracks.push({id:crypto.randomUUID(),source,entity:i.id,channel:'position',unit:'m',
    samples:observed.map((frame,k)=>({time:(k+1)/12,value:frame[j]}))}))
  validateContext(copy)
  return copy
}

// Only editor-authored clips with the exact observation clock are candidates.
// Comparison.record still has to reproduce every position before using the clip.
export function embeddedClip(scene){
  const ctx=scene.context
  const source=ctx?.sources.findLast(s=>s.kind==='sandbox-recording')
  if(!source)return
  const effect=source.extensions?.effect
  const actions=ctx.actions.filter(a=>a.source===source.id)
  const moving=scene.items.filter(o=>o.dynamic)
  const actor=moving.findIndex(o=>o.id===actions[0]?.entity)
  const tracks=ctx.tracks.filter(t=>t.source===source.id)
  if(actor<0||actions.length!==1||actions[0].time!==0||actions[0].channel!=='impulse'||
    !['none','wind','drag'].includes(effect)||tracks.length!==moving.length)return
  const byId=new Map(tracks.map(t=>[t.entity,t]))
  const ordered=moving.map(i=>byId.get(i.id))
  if(!ordered.every(t=>t?.channel==='position'&&t.samples.length===18&&
    t.samples.every((s,k)=>s.time===(k+1)/12)))return
  return {actor,effect,impulse:actions[0].value,
    observed:Array.from({length:18},(_,k)=>ordered.map(t=>t.samples[k].value))}
}
