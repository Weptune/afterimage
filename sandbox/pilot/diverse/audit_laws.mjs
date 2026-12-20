// Diagnostic only. The last bank is given the four held-out force formulas,
// never a case's hidden effect, setting, target, seed or future.
import {join} from 'node:path'
import {mkdirSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {initPhysics} from '../../src/physics.js'
import {make} from '../../src/world.js'
import {out,publicInputs} from './load.mjs'
import {experiment} from './engine.mjs'
import {dist,digest} from './protocol.mjs'
import {pack} from './arenas.mjs'

function restore(world){
  const assets=new Map(Object.entries(world.meshes).map(([key,a])=>[key,{
    size:a.size,vertices:Float32Array.from(a.vertices),indices:Uint32Array.from(a.indices)
  }]))
  const items=world.bodies.map((o,i)=>make(o.kind,o.pos,{...o,id:o.asset?'ground':String(i),color:o.asset?null:'#cccccc'}))
  const scene=pack({name:'Audit',items,systems:world.systems,gravity:world.gravity,floor:false},assets)
  assert.equal(digest(scene.world),digest(world))
  return scene
}
const grid=[['gravity',9.81],['gravity',4,15],['bounce',.05,.95],['mass',.75,1.6],['friction',.07,.92],
  ['wind',-2.7,2.7],['drag',.15,1.6],
  ['vortex',-1.25,1.25],['buoyancy',2,16],['magnet',-7,7],['governor',2,6]]
const banks={materialOnly:[0,3,4,7,8],four:9,six:13,privileged:21}
await initPhysics()
const dir=join(out,'audit')
mkdirSync(dir,{recursive:true})
const inputs=publicInputs(join(out,'test'))
const cache=new Map(),records=[]
for(const [id,q] of inputs){
  if(!cache.has(q.world)){
    const arena=restore(q.world)
    const hypotheses=grid.flatMap(([law,...ks])=>ks.map(k=>{
      const run=experiment(arena,law,k)
      return {run,clip:run(q.calibration.plan,120)}
    }))
    cache.set(q.world,hypotheses)
  }
  const hypotheses=cache.get(q.world)
  const errors=hypotheses.map(h=>h.clip.reduce((s,f,t)=>s+dist(f[0],q.calibration.trajectory[t][0]),0))
  const outcomes={}
  for(const [method,indices] of Object.entries(banks)){
    const allowed=Array.isArray(indices)?indices:Array.from({length:indices},(_,i)=>i)
    const i=allowed.reduce((a,b)=>errors[b]<errors[a]?b:a)
    const h=hypotheses[i]
    h.ends??=q.actions.map(a=>h.run(a,120).at(-1)[0])
    outcomes[method]={i,ends:h.ends}
  }
  records.push({id,outcomes})
}
writeFileSync(join(dir,'law-banks.json'),JSON.stringify({grid,banks,records}))
console.log('Fixed Rapier hypothesis banks:',records.length,'requests')
