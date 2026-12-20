// Simulator labels for scoring only. Never loaded by the fitting process.
import {isMainThread} from 'node:worker_threads'
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import {sources,CurrentArena,root,hash} from './physics.mjs'
import {acrossWorlds} from './workers.mjs'
import {actions} from './delivery-v2/actions.mjs'
import {startsFor,readCache,dataset} from './delivery-v2/dataset.mjs'
import {evaluate} from './delivery-v2/evaluate.mjs'
import {motion} from './controls.mjs'
import {observer} from './mesh-train.mjs'

const out=new URL('mesh-score/',root)
const read=url=>JSON.parse(readFileSync(url))
async function build(source){
  await R.init()
  const {id,split}=source
  const starts=await startsFor(source)
  const meta=read(new URL('mesh-inputs/'+id+'.json',root))
  const {mesh}=starts[0]
  assert.equal(hash(mesh.vertices,mesh.indices),hash(readFileSync(new URL('mesh-inputs/'+id+'.vertices',root)),readFileSync(new URL('mesh-inputs/'+id+'.indices',root))))
  assert.deepEqual([mesh.position,mesh.friction,mesh.bounce],[meta.position,meta.friction,meta.bounce])
  const arena=new CurrentArena(mesh)
  const run=observer(arena)
  const all=[],sample=[]
  const repeat={maxMeters:0,over1cm:0,changedHit:0,changedTick:0}
  try{
    for(const [j,start] of starts.entries()){
      for(const [k,b] of start.bodies.entries()){
        assert.deepEqual(meta.states[j].bodies[k].slice(0,6),[...b.pos,...b.vel].map(Math.fround))
      }
      const traces=readCache(id,start).traces[0]
      all.push(...traces.map(t=>[t.hit,...t.end]))
      for(let i=0;i<256;i++){
        const k=Math.round(i*(actions.length-1)/255)
        const row=run(start.bodies,k)
        // Different orders of arena reuse can perturb floating point contacts.
        // Preserve both measurements. Never discard discrepant trajectories.
        const end=row.slice(2+7*18+9,2+7*18+12)
        const delta=Math.hypot(...end.map((x,d)=>x-traces[k].end[d]))
        repeat.maxMeters=Math.max(repeat.maxMeters,delta)
        repeat.over1cm+=Number(delta>.01)
        repeat.changedHit+=Number(Boolean(row[1])!==Boolean(traces[k].hit))
        repeat.changedTick+=Number(row[1]!==traces[k].hit)
        sample.push(row)
      }
    }
  }finally{arena.free()}
  const full=new Float32Array(all.flat()),panel=new Float32Array(sample.flat())
  writeFileSync(new URL(id+'.all',out),full)
  writeFileSync(new URL(id+'.panel',out),panel)
  return {id,split,sha:hash(full,panel),indices:starts.map(s=>s.index),repeat}
}
if(isMainThread){
  await R.init()
  mkdirSync(out,{recursive:true})
  assert.deepEqual(read(new URL('mesh-inputs/actions.json',root)).plans,actions)
}
const worlds=await acrossWorlds(import.meta.url,sources,build,(s,r)=>{console.log(s.id,'verified');return r},3)
if(isMainThread){
  const goals=[],baseline={}
  for(const split of ['dev','test']){
    for(const {id,index,task} of await dataset(split,true)){
      const j=worlds.find(w=>w.id===id).indices.indexOf(index)
      assert(j>=0)
      goals.push({id,j,center:task.goal.center,wins:task.wins,nominal:task.nominal})
    }
    baseline[split]=await evaluate(motion,split)
  }
  writeFileSync(new URL('labels.json',out),JSON.stringify({worlds,goals,baseline}))
}
