// Sidecar diagnostic. Observe real states at interval boundaries and record new
// static contacts separately. Nothing from this file enters the rollout profile.
import R from '@dimforge/rapier3d-compat'
import { mkdirSync,writeFileSync } from 'node:fs'
import { root,sources,CurrentArena,radius,hz,horizon } from './physics.mjs'
import { actions } from './delivery-v2/actions.mjs'
import { startsFor } from './delivery-v2/dataset.mjs'
import { xyz } from '../../src/physics.js'
import assert from 'node:assert/strict'

await R.init()
const data={}
for(const source of sources.filter(s=>s.split==='dev')){
  const starts=await startsFor(source)
  const arena=new CurrentArena(starts[0].mesh)
  const statics=[]
  arena.world.forEachCollider(c=>statics.push(c.handle))
  assert.equal(statics.length,1)
  const records=[]
  try{
    const drain=arena.events.drainCollisionEvents.bind(arena.events)
    let live,contacts,tick
    arena.events.drainCollisionEvents=callback=>drain((a,b,began)=>{
      if(began&&(a===statics[0]||b===statics[0])){
        const other=a===statics[0]?b:a
        contacts.add(other)
      }
      callback(a,b,began)
    })
    for(const {bodies} of starts){
      for(let j=0;j<16;j++){
        const plan=actions[Math.round(j*(actions.length-1)/15)]
        tick=0
        contacts=new Set()
        let state=bodies.map(o=>[o.pos,o.vel])
        arena.run(bodies,plan,true,(cue,target)=>{
          if(!tick){
            live=arena.world.bodies.getAll()
            // Match both simulator translations exactly, independent of handle order.
            if(xyz(live[0].translation()).some((v,i)=>v!==cue[i]))live.reverse()
            assert.deepEqual(live.map(b=>xyz(b.translation())),[cue,target])
          }
          tick++
          if(tick%18)return
          const impulse=plan.find(c=>c.tick===tick-18)?.impulse
          for(const [k,body] of live.entries()){
            const [pos,v]=state[k]
            const vel=v.map((x,d)=>x+(!k&&impulse?impulse[d]/bodies[k].mass:0))
            records.push({pos,vel,contact:contacts.has(body.collider(0).handle)})
          }
          state=live.map(b=>[xyz(b.translation()),xyz(b.linvel())])
          contacts.clear()
        })
        assert.equal(tick,horizon)
      }
    }
    data[source.id]=records
    console.log(source.id,records.filter(r=>r.contact).length,'new contact intervals of',records.length)
  }finally{arena.free()}
}
mkdirSync(new URL('mesh-audit/',root),{recursive:true})
writeFileSync(new URL('mesh-audit/intervals.json',root),JSON.stringify({data,dt:18/hz,radius}))

