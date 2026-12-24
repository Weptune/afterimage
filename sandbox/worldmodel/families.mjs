// Seeded worlds and goals, split by family. See PLAN.md for the split.
import {compileBlueprint,rng} from '../src/procedural-world.js'
import {compileScenario} from '../src/scenario.js'
import {compileScene} from '../src/scene-ir.js'
import {make,sample} from '../src/world.js'
import {pairPenetration} from '../src/preflight.js'
import {resolveLiveApertures} from '../src/apertures.js'

const base=['target','wall','pillar','ramp','arch','dominoes','ball','box','gate','wind','patrol']
export const splits={
  train:{start:100000,envs:['yard','yard','open','room','corridor','hills','road'],old:base,fresh:[]},
  tune:{start:300000,envs:['rooms','valley'],old:base,fresh:['cylinder','tower','boost']},
  heldout:{start:700000,envs:['maze','terrain','curved_road','bridge','tunnel'],old:base,
    fresh:['pendulum','windmill','goalie','seesaw','updraft','cone']},
}
const pick=(r,list)=>list[Math.floor(r()*list.length)]
const between=(r,a,b)=>a+(b-a)*r()
const log=(r,a,b)=>Math.exp(between(r,Math.log(a),Math.log(b)))
const round=x=>Math.round(x*1e3)/1e3

function material(r,kind){
  const m={}
  if(r()<.7)m.mass=round(log(r,.15,12))
  if(r()<.7)m.friction=round(r())
  if(r()<.7)m.bounce=round(r()*(kind==='ball'?.95:.6))
  return m
}
function feature(r,kind){
  const f={kind}
  if(['target','wall','pillar','ramp','ball','box','cylinder','cone','tower','dominoes'].includes(kind)&&r()<.7)f.scale=round(between(r,.6,1.4))
  if(['ball','box','cylinder','cone','tower','dominoes'].includes(kind))Object.assign(f,material(r,kind))
  if(['wall','ramp','target','pillar'].includes(kind)&&r()<.6){f.friction=round(r());f.bounce=round(r()*.9)}
  if(['pendulum','gate','seesaw','windmill'].includes(kind)&&r()<.6)f.mass=round(log(r,.6,6))
  if(kind==='dominoes')f.count=3+Math.floor(r()*5)
  if(kind==='tower')f.count=2+Math.floor(r()*4)
  if(['ball','box','cylinder','cone'].includes(kind)&&r()<.35)f.count=2
  if(kind==='target'&&r()<.45){f.dynamic=true;f.mass=round(log(r,.4,6))}
  if(['target','ball','box','pillar','wall','cylinder','cone','dominoes','tower'].includes(kind)&&r()<.6)f.offsetZ=round(between(r,-1.1,1.1))
  return f
}
function blueprint(split,seed){
  const r=rng(seed%999999+1),s=splits[split],env=pick(r,s.envs)
  if(env==='yard')return yard(seed)
  const kinds=[]
  const n=1+Math.floor(r()*3)
  for(let i=0;i<n;i++)kinds.push(s.fresh.length&&(i===0||r()<.4)?pick(r,s.fresh):pick(r,s.old.slice(1)))
  if(r()<.75)kinds.push('target')
  const actor={kind:r()<.75?'Ball':pick(r,['Box','Cylinder']),...material(r,'ball')}
  if(r()<.6)actor.scale=round(between(r,.55,1.35))
  const environment={kind:env,length:round(between(r,11,20))}
  if(r()<.3)actor.offsetZ=round(between(r,-1,1))
  const bp={format:'afterimage-blueprint',version:1,seed:seed%999999+1,environment,actor,features:kinds.map(k=>feature(r,k))}
  if(r()<.12)bp.gravity=round(between(r,1.6,15))
  const c=compileBlueprint(bp)
  return {world:c.world,actor:c.actor,seconds:c.seconds,family:env,mechanisms:[...new Set(kinds)]}
}
// Random clutter: shapes, poses, spins and materials beyond what the builder makes.
function yard(seed){
  const r=rng(seed%999999+1),items=[],kinds=['Ball','Box','Box','Domino','Cylinder','Ramp']
  const place=(kind,options,y)=>{
    for(let k=0;k<40;k++){
      const size=[...make(kind,[0,0,0]).size].map(v=>v*between(r,.5,1.5))
      if(kind==='Ball')size[1]=size[2]=size[0]
      if(kind==='Cylinder')size[2]=size[0]
      const fixed=options.dynamic===false,rot=[0,r()*360,0]
      if(fixed&&r()<.4)rot[2]=between(r,-35,35)
      const air=y??(r()<.25?between(r,.2,2.5):.002)
      const lift=rot[2]?Math.abs(Math.sin(rot[2]*Math.PI/180))*size[0]/2+Math.abs(Math.cos(rot[2]*Math.PI/180))*size[1]/2:size[1]/2
      const o=make(kind,[between(r,-5,5),lift+air,between(r,-3.5,3.5)].map(round),{size:size.map(round),rot:rot.map(round),
        mass:round(log(r,.15,12)),friction:round(r()),bounce:round(r()*(kind==='Ball'?.95:.6)),...options})
      o.name=kind+' '+(items.length+1)
      if(items.every(q=>pairPenetration(o,q)<=0)){items.push(o);return o}
    }
  }
  const a=place(pick(r,['Ball','Ball','Ball','Box','Cylinder']),{dynamic:true},r()<.5?.002:between(r,.3,2))
  a.name='Launch object'
  const moving=2+Math.floor(r()*5),fixed=1+Math.floor(r()*4)
  for(let i=0;i<moving;i++){
    const o=place(pick(r,kinds.slice(0,5)),{dynamic:true})
    if(o&&r()<.15)o.vel=[between(r,-3,3),0,between(r,-3,3)].map(round)
  }
  for(let i=0;i<fixed;i++){
    const wall=r()<.5
    place(wall?'Box':pick(r,['Ramp','Box','Cylinder','Ball']),wall?{dynamic:false,size:[round(between(r,.2,.5)),round(between(r,.6,2.5)),round(between(r,1,4))]}:{dynamic:false},.002)
  }
  return {world:{...sample('empty'),gravity:r()<.15?round(between(r,1.6,15)):9.81,items},actor:0,seconds:4,family:'yard',mechanisms:[]}
}

// Goals in the words a person would type, then the normal parser.
function goals(r,plan){
  const {world,actor}=plan,items=world.items,list=[]
  const free=items.map((o,i)=>i).filter(i=>i!==actor&&items[i].dynamic&&!world.systems?.agents?.some(c=>c.body===items[i].id)&&!world.systems?.joints?.some(j=>j.a===items[i].id||j.b===items[i].id))
  const target=items.findIndex(o=>o.name==='Target'),dominoes=items.filter(o=>/^Domino/.test(o.name)&&o.kind==='Domino').length
  const blocks=items.filter(o=>/^Block/.test(o.name)).length
  const barrier=items.find((o,i)=>i!==actor&&i!==target&&/^(Wall|Pillar|Moving barrier|Defender|Spinning blade|Swinging gate|Pendulum paddle)$/.test(o.name))
  if(target>=0){
    list.push('Hit the target','Hit the target within '+pick(r,['0.8','1.2'])+' s','Finish within '+pick(r,['0.9','1.2'])+' m of Target')
    if(barrier)list.push('Hit the target without touching '+barrier.name,'Hit the target without touching '+barrier.name)
    if(items[target].dynamic)list.push('Move Target by at least '+pick(r,['1','2'])+' m')
    if(resolveLiveApertures(world).length)list.push('Hit the target through the '+(resolveLiveApertures(world)[0].name.toLowerCase()))
    for(const i of free)if(i!==target&&r()<.5)list.push('Hit '+items[i].name+', then hit Target')
  }
  if(dominoes)list.push('Knock over all the dominoes','Knock over all the dominoes','Knock over exactly '+Math.max(1,dominoes-2)+' dominoes')
  if(blocks)list.push('Move at least 2 blocks','Knock over all the blocks')
  for(const i of free.slice(0,4))if(i!==target){
    const n=items[i].name
    list.push('Move '+n+' by at least '+pick(r,['0.5','1','2'])+' m')
    if(r()<.4)list.push('Finish within 0.9 m of '+n)
    const wall=items.find((o,j)=>!o.dynamic&&j!==i&&/^(Wall|Box|Ramp|Pillar)/.test(o.name))
    if(wall&&r()<.4)list.push('Hit '+n+' without touching '+wall.name)
  }
  if(!list.length)list.push('Travel 6 m')
  return list
}
export function buildWorld(split,seed){
  try{return {...blueprint(split,seed),id:split+'-'+seed,seed}}catch{return null}
}
export function worldGoals(plan,count=2){
  const r=rng((plan.seed*7+13)%999999+1),list=goals(r,plan),out=[]
  while(list.length&&out.length<count){
    const text=list.splice(Math.floor(r()*list.length),1)[0]
    if(out.some(g=>g.text===text))continue
    try{
      const {goal}=compileScenario(text,{engine:'rapier',world:plan.world,actor:plan.actor})
      if(goal.actor===plan.actor)out.push({text,goal})
    }catch{}
  }
  return out
}
export function* worlds(split,from,count){
  let seed=splits[split].start+from,made=0
  for(;made<count;seed++){
    const w=buildWorld(split,seed)
    if(w){made++;yield w}
  }
}
// Hand-made scenes. Only read by the held-out evaluation.
export async function examples(){
  const m=await import('../src/scene-examples-15.js'),list=Object.values(m).find(Array.isArray)
  return list.flatMap(e=>{
    try{
      const c=compileScene(e.scene??e.spec,{runSettle:false})
      return [{world:c.world,actor:c.actor,seconds:c.seconds,family:'example',mechanisms:[e.id],id:'example-'+e.id,seed:0,
        goals:[{text:c.goal,goal:c.compiledGoal}]}]
    }catch(err){return []}
  })
}
