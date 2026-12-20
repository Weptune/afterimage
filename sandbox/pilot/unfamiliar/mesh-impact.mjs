// Offline instrumentation only. No edits to the locked solver or scoring caches.
import {isMainThread} from 'node:worker_threads'
import {mkdirSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import {xyz} from '../../src/physics.js'
import {sources,CurrentArena,root,hash,horizon} from './physics.mjs'
import {acrossWorlds} from './workers.mjs'
import {startsFor,readCache} from './delivery-v2/dataset.mjs'
import {actions,dist} from './delivery-v2/actions.mjs'

const out=new URL('mesh-impact/',root)
function snapshot(b){
  const q=b.rotation()
  return [...xyz(b.translation()),...xyz(b.linvel()),q.x,q.y,q.z,q.w,...xyz(b.angvel())]
}
function replay(arena,bodies,k,control=false){
  let live,t=0
  const states=[],contacts=[],velocities=[],axes=[]
  const {hit,end}=arena.run(bodies,actions[k],true,(cue,target)=>{
    if(!t){
      live=arena.world.bodies.getAll()
      if(dist(xyz(live[0].translation()),cue)!==0)live.reverse()
      assert.deepEqual(live.map(b=>xyz(b.translation())),[cue,target])
    }
    ++t
    velocities.push(xyz(live[1].linvel()))
    axes.push(target.map((x,i)=>x-cue[i]))
    if(!control){
      arena.world.contactPair(live[0].collider(0),live[1].collider(0),(m,flip)=>{
        let impulse=0
        for(let p=0;p<m.numContacts();p++)impulse+=m.contactImpulse(p)
        if(impulse>0){
          const n=xyz(m.normal()).map(x=>flip?-x:x)
          assert(n.reduce((v,x,i)=>v+x*(target[i]-cue[i]),0)>0)
          contacts.push([t,impulse,...n])
        }
      })
    }
    if(t%18===0)states.push(live.map(snapshot))
  })
  assert.equal(t,horizon)
  return {states,hit,end,contacts,velocities,axes}
}
async function build(source){
  await R.init()
  const starts=await startsFor(source),{mesh}=starts[0]
  const arena=new CurrentArena(mesh),isolated=new CurrentArena(mesh)
  // Both dynamic balls belong to group 1 and accept group 2 only. The static
  // collider was already built and belongs to all groups.
  const create=isolated.world.createCollider.bind(isolated.world)
  isolated.world.createCollider=(shape,body)=>create(shape.setCollisionGroups(0x00010002),body)
  const rows=[]
  let maxDrift=0,maxControl=0,maxPrefix=0
  try{
    for(const [j,start] of starts.entries()){
      const traces=readCache(source.id,start).traces[0]
      const {bodies}=start
      assert(bodies.every(b=>b.mass===1))
      for(const [k,ref] of traces.entries()){
        if(!ref.hit)continue
        const actual=replay(arena,bodies,k)
        const ctrl=replay(isolated,bodies,k,true)
        assert.equal(ctrl.hit,0)
        assert.equal(actual.hit,ref.hit)
        maxDrift=Math.max(maxDrift,dist(actual.end,ref.end))
        maxControl=Math.max(maxControl,dist(ctrl.end,traces[0].end))
        for(let i=0;i<Math.floor((ref.hit-1)/18);i++)
          for(let b=0;b<2;b++)maxPrefix=Math.max(maxPrefix,dist(actual.states[i][b].slice(0,3),ctrl.states[i][b].slice(0,3)))
        const delta=actual.velocities.map((v,t)=>v.map((x,i)=>x-ctrl.velocities[t][i]))
        const jumps=delta.map((v,t)=>dist(v,delta[t-1]??[0,0,0]))
        const first=delta.findIndex(v=>Math.hypot(...v)>.001)
        rows.push({j,k,tick:actual.hit,contacts:actual.contacts,states:actual.states,control:ctrl.states,
          first:first+1,axis:actual.axes[actual.hit-1],peak:Math.max(...jumps),
          tickChange:delta[actual.hit-1],after:delta[Math.min(horizon-1,actual.hit+1)]})
      }
    }
  }finally{arena.free();isolated.free()}
  const raw=JSON.stringify(rows)
  writeFileSync(new URL(source.id+'.json',out),raw)
  return {id:source.id,count:rows.length,sha:hash(raw),maxDrift,maxControl,maxPrefix,
    withImpulse:rows.filter(r=>r.contacts.length).length}
}

if(isMainThread)mkdirSync(out,{recursive:true})
const stats=await acrossWorlds(import.meta.url,sources.filter(s=>s.split==='test'),build,(s,r)=>{
  console.log(r)
  return r
},3)
if(isMainThread)writeFileSync(new URL('manifest.json',out),JSON.stringify(stats))

