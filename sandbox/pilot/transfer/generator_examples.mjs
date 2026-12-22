// Rebuild exceptional proximity wins and measure center-to-center distances.
import assert from 'node:assert/strict'
import {initPhysics} from '../../src/physics.js'
import {guidedStart} from '../../src/guided-proposals.js'
import {CurrentArena} from '../unfamiliar/physics.mjs'
import {placements} from '../unfamiliar/generate.mjs'
import {load,tasks,meshFor,cache,evidence,read,digest,write} from './panel.mjs'
import {panel,load as extra} from '../v2-imports/worlds.mjs'
import {open} from './native.mjs'
import {intercepts} from './intercepts.mjs'

await initPhysics()
const summary=read(new URL('generator-evaluation.json',evidence))
const archive=read(new URL('generator-evaluation.json',cache))
assert.equal(digest(archive),summary.audit.archive)
const examples=[]
for(const {key,seed} of summary.coverage.examples){
  const row=archive.rows.find(x=>x.key===key)
  if(row.kind!=='near')continue
  const world=load().find(w=>w.id===row.id)
  const mesh=world?await meshFor(row.id):await extra(panel.find(x=>x.id===row.id))
  const arena=new CurrentArena(mesh)
  let pairs
  try{pairs=placements(arena,mesh,archive.meta.version+'/'+row.id,4)}finally{arena.free()}
  const patches=[pairs[0],pairs[2]].map(([a,b])=>({start:a.pos,goal:b.pos,velocity:b.vel,boxes:[]}))
  const t=tasks({id:row.id,split:'imported',gravity:9.81,friction:.3,bounce:.28,...world,patches}).find(x=>x.key===key)
  assert.equal(digest(t),row.scene)
  const env=await open(t,'rapier',null,mesh)
  const g=guidedStart(env.adapter)
  const bank=g.bank(await env.run([...g.first.slice(1),...g.probes]))
  const trials=Object.fromEntries(row.trials.filter(x=>x.seed===seed).map(x=>[x.method,x]))
  const commands=m=>trials[m].actions.map(([vel],id)=>({id,vel}))
  async function closest(actions,pass){
    const results=await env.run(actions,true)
    assert.equal(results.some(r=>r.pass),pass)
    if(pass)assert.equal(results[0].stamp,trials.generator.replay)
    return Math.min(...results.map(r=>Math.hypot(...r.path.slice(-3).map((x,j)=>x-r.target[j]))))
  }
  const selected=commands('generator').slice(-1)
  const record={key,seed,launch:selected[0].vel,threshold:t.goal.rules[0].value,
    conventional:await closest(commands('guided'),false),
    guided:await closest(bank.actions,false),
    intercept:await closest(intercepts(t).map((u,id)=>({id,vel:env.adapter.velocity(u)})),false),
    generator:await closest(selected,true)}
  examples.push(record)
  console.log(record)
}
write(new URL('generator-examples.json',evidence),examples)
