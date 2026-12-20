// Independent 120 Hz state traces for paired diagnostic interventions only.
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import {root,hash} from './physics.mjs'
import {xyz} from '../../src/physics.js'
import {load} from './fresh-data.mjs'
import {actions,dist} from './delivery-v2/actions.mjs'
import {ChainWorld,samePath} from './chain-world.mjs'

await R.init()
const input=new URL('../../../docs/evidence/afterimage-multibody/',import.meta.url)
const dest=new URL('chains-v2/audit/',root)
mkdirSync(dest,{recursive:true})
const read=file=>JSON.parse(readFileSync(new URL(file,input)))
const prior=read('predictions.json')
function trace(mesh,caseData,id,flatY){
  const {bodies}=caseData
  const world=new ChainWorld(mesh,120,flatY)
  // Capture references in creation order. No changes to integration, events or bodies.
  const spawned=[],states=[]
  const create=world.world.createRigidBody.bind(world.world)
  world.world.createRigidBody=(...a)=>{
    const rb=create(...a)
    spawned.push(rb)
    return rb
  }
  try{
    const {path,ticks,end}=world.simulate(bodies,actions[id],144,false,positions=>{
      states.push(spawned.map((b,i)=>{
        const q=b.rotation()
        return [...positions[i],...xyz(b.linvel()),q.x,q.y,q.z,q.w,...xyz(b.angvel())]
      }))
    })
    assert.equal(states.length,144)
    assert.equal(states[0].length,bodies.length)
    assert.deepEqual(states.at(-1)[1].slice(0,3),end)
    return {path,ticks,states}
  }finally{world.free()}
}
function changed(id){
  // Rotate the final command by exactly one available heading of the same magnitude.
  const plan=actions[id],last=plan.at(-1)
  assert(last)
  const [x,,z]=last.impulse
  const ids=actions.flatMap((a,i)=>{
    if(a.length!==plan.length||a.at(-1).tick!==last.tick||i===id)return []
    if(plan.length===2&&JSON.stringify(a[0])!==JSON.stringify(plan[0]))return []
    const [u,,v]=a.at(-1).impulse
    if(Math.abs(Math.hypot(x,z)-Math.hypot(u,v))>1e-6)return []
    return [{id:i,angle:(Math.atan2(x*v-z*u,x*u+z*v)+2*Math.PI)%(2*Math.PI)}]
  })
  return ids.sort((a,b)=>a.angle-b.angle)[0].id
}
const manifest=[]
for(const prefix of ['','elastic-','geometry-','moving-']){
  for(const c of read(prefix+'panel.json').panel){
    const {name,key,bodies,goal}=c,mesh=load(name).mesh
    const floor=Math.min(...bodies.map(o=>o.pos[1]-o.size[0]/2))-.02
    const id=prior[key].id
    const real=trace(mesh,c,id)
    const shift=changed(id)
    const flat=trace(mesh,c,id,floor)
    const repeat=trace(mesh,c,id)
    assert.deepEqual(real,repeat)
    const ref=read((prefix==='elastic-'?'':prefix)+'guarded.json').rows.find(r=>r.key===key)
    if(ref.success)assert(samePath(real.path,ref.success.checks[0].path))
    assert(real.path.length>goal.links&&dist(real.states.at(-1)[1],goal.center)<=goal.radius)
    const file=JSON.stringify({key,id,floor,shift,real,flat,control:trace(mesh,c,shift),passive:trace(mesh,c,0)})
    writeFileSync(new URL(key+'.json',dest),file)
    manifest.push({key,id,shift,sha:hash(file),replayDeviation:dist(prior[key].actual,real.states.at(-1)[1])})
  }
}
assert.equal(manifest.length,56)
writeFileSync(new URL('manifest.json',dest),JSON.stringify(manifest,null,2))
console.log('Cases',manifest.length,'largest replay deviation (m)',Math.max(...manifest.map(x=>x.replayDeviation)))

