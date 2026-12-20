import { readFileSync,writeFileSync } from 'node:fs'
import { isMainThread } from 'node:worker_threads'
import { acrossWorlds } from './workers.mjs'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import { loadMesh,root,sources,hash,Arena,plans,horizon,shortCount,radius } from './physics.mjs'
import { compressed,turns,winners } from './generate.mjs'

const distance=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]))
const within=(goal,end)=>distance(end,goal.center)<=goal.radius

// Derive candidate destinations from a fixed 25 cm grid. Score by final position alone.
// Prefer the lexicographically first qualifying cell, independent of plan index.
function choose(traces,combined){
  const cells=traces.map(t=>t.end.map(v=>Math.round(4*v)/4))
  cells.sort((a,b)=>a[0]-b[0]||a[1]-b[1]||a[2]-b[2])
  for(const center of cells){
    const goal={event:'inside',body:1,atTick:horizon,center,radius:.26}
    if(distance(center,traces[0].end)<.76||combined.some(t=>within(goal,t.end)))continue
    const hits=traces.map(t=>within(goal,t.end)?horizon:0)
    const wins=winners(hits)
    if(!wins.length||!wins.every(i=>i>=shortCount&&turns(i)&&
      traces[i].hit>plans[i][1].tick&&traces[i].hit<=horizon-12))continue
    return {goal,hits}
  }
}

async function build(source){
  await R.init()
  const {cases}=JSON.parse(readFileSync(new URL('private/'+source.id+'.json',root)))
  const mesh=await loadMesh(source),arena=new Arena(mesh),replay=new Arena(mesh)
  const rows=[]
  try{
    for(const [index,c] of cases.entries()){
      const traces=plans.map(p=>arena.run(c.bodies,p,true))
      assert.deepEqual(traces.map(t=>t.hit),c.hits)
      const combined=compressed.map(p=>arena.run(c.bodies,p,true))
      const result=choose(traces,combined)
      if(!result)continue
      const {goal,hits}=result
      const flat=new Arena(mesh,c.bodies[0].pos[1]-radius-.04)
      try{
        const meshRequired=winners(hits).every(i=>!within(goal,flat.run(c.bodies,plans[i],true).end))
        for(let i=plans.length-1;i>=0;i--){
          const t=replay.run(c.bodies,plans[i],true)
          assert.equal(within(goal,t.end),!!hits[i])
        }
        assert(!compressed.some(p=>within(goal,replay.run(c.bodies,p,true).end)))
        rows.push({index,goal,hits,meshRequired})
      }finally{flat.free()}
    }
  }finally{arena.free();replay.free()}
  writeFileSync(new URL('private/'+source.id+'-delivery.json',root),JSON.stringify(rows))
  return {id:source.id,delivery:rows.length,deliveryMesh:rows.filter(r=>r.meshRequired).length,
    deliveryDigest:hash(JSON.stringify(rows))}
}

const summary=await acrossWorlds(import.meta.url,sources,build,(s,r)=>{
  console.log(s.id,r.delivery,'deliveries,',r.deliveryMesh,'mesh sensitive')
  return r
})
if(isMainThread)writeFileSync(new URL('delivery-summary.json',root),JSON.stringify(summary,null,2)+'\n')
