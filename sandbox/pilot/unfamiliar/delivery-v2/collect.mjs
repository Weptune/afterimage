// Offline feasibility runs only. The planner never receives the trace cache.
import { existsSync,mkdirSync,readFileSync,renameSync,writeFileSync } from 'node:fs'
import { isMainThread } from 'node:worker_threads'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import { CurrentArena,sources,hz,hash } from '../physics.mjs'
import { acrossWorlds } from '../workers.mjs'
import { starts,startsFor,out } from './dataset.mjs'
import { pilot,expanded,cache,rates,dist } from './actions.mjs'

function indices(base,next){
  const lookup=new Map(base.map((p,i)=>[JSON.stringify(p),i]))
  return next.map(p=>lookup.get(JSON.stringify(p)))
}
const previous=indices(pilot.actions,expanded.actions)
const combined=indices(pilot.merged,expanded.merged)
const verifySample=process.argv.includes('--verify-sample')

function pass({mesh,bodies,index},id,menu,prior){
  const {actions,simple,merged,fingerprint}=menu
  const key=hash(fingerprint(),mesh.vertices,mesh.indices,JSON.stringify([mesh.position,bodies]))
  const dir=prior?cache:out
  const path=new URL(id+'-'+index+'.json',dir)
  if(!verifySample&&existsSync(path)){
    const data=JSON.parse(readFileSync(path))
    if(data.key===key)return data
  }
  const traces=[],shortcuts=[],simpleIds=new Set(simple)
  for(const [k,rate] of rates.entries()){
    const arena=new CurrentArena(mesh,undefined,rate/hz)
    try{
      assert(bodies.every(b=>arena.clear(b.pos)))
      const row=actions.map((plan,i)=>{
        // A robust plan must hit at 120 Hz. A 14 cm target at least 40 cm
        // from passive flight requires >=26 cm displacement. The second pass
        // fills in any missing fine-rate traces above the 25 cm cutoff.
        if(k&&!simpleIds.has(i)&&dist(traces[0][i].end,traces[0][0].end)<(prior ? .25 : .49))return null
        const old=prior?.traces[k][previous[i]]
        if(old)return old
        const {end,hit}=arena.run(bodies,plan,true)
        return {end,hit}
      })
      traces.push(row)
      shortcuts.push(merged.map((plan,i)=>prior?.shortcuts[k][combined[i]]??arena.run(bodies,plan,true).end))
    }finally{arena.free()}
  }
  const tmp=new URL(id+'-'+index+'.tmp',dir)
  const result={key,traces,shortcuts}
  if(verifySample){
    assert.equal(hash(JSON.stringify(result)),hash(readFileSync(path)),'Cold trace mismatch')
    return result
  }
  writeFileSync(tmp,JSON.stringify(result))
  renameSync(tmp,path)
  return result
}

async function collect(source){
  await R.init()
  const start=(await startsFor(source)).find(s=>s.index===source.index)
  const base=pass(start,source.id,pilot,null)
  pass(start,source.id,expanded,base)
}

if(isMainThread)mkdirSync(cache,{recursive:true})
const jobs=starts.flatMap(index=>sources.map(source=>({...source,index})))
await acrossWorlds(import.meta.url,verifySample?jobs.slice(0,1):jobs,collect,s=>{
  console.log('Checked',s.id,s.index)
  return s
},4)

