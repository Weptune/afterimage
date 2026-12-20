// Single-thread CPU timing, same mesh and action sequence. Run after other tests finish.
import R from '@dimforge/rapier3d-compat'
import { cpus } from 'node:os'
import { writeFileSync } from 'node:fs'
import { panel } from './panel.mjs'
import { Arena,CurrentArena,plans,root } from './physics.mjs'
import { snapshot } from '../scenes.mjs'
import { routeCase } from '../routes.mjs'
import { simulate,checkSensitivity } from '../../src/branches.js'
import { sceneShots } from '../../src/scene-shots.js'

await R.init()
const rounds=7
const median=xs=>xs.slice().sort((a,b)=>a-b)[Math.floor(xs.length/2)]
const format=xs=>({medianMs:median(xs),runsMs:xs})
function measure(methods,repetitions){
  const names=Object.keys(methods),samples=Object.fromEntries(names.map(k=>[k,[]]))
  for(const run of Object.values(methods))run()
  for(let i=0;i<repetitions;i++){
    for(const key of i%2?names.slice().reverse():names){
      const start=performance.now()
      methods[key]()
      samples[key].push(performance.now()-start)
    }
  }
  return Object.fromEntries(names.map(k=>[k,format(samples[k])]))
}

const results={cpu:cpus()[0].model,node:process.version,rapier:R.version(),plans:plans.length,rounds,worlds:{}}
const groups=await panel('dev')
for(const id of ['lounge','terraces','valley']){
  const {mesh,bodies}=groups.motion.flat().find(c=>c.id===id)
  const old=new Arena(mesh),now=new CurrentArena(mesh),fine=new CurrentArena(mesh,undefined,4)
  try{
    const batch=arena=>()=>{for(const p of plans)arena.run(bodies,p,true)}
    results.worlds[id]=measure({legacy:batch(old),current:batch(now),fourTimes:batch(fine)},rounds)
    console.log(id,Object.values(results.worlds[id]).map(v=>v.medianMs))
  }finally{old.free();now.free();fine.free()}
}
const data=routeCase('bank',80),frozen=snapshot(data)
const launch={id:1,vel:sceneShots(data.scene,data.goal,data.p)[0].vel}
const row=simulate(frozen,launch,2,true)
results.single=measure({replay:()=>simulate(frozen,launch,2,true),
  extraCheck:()=>checkSensitivity(frozen,row,2)},21)
console.log('Single replay and optional check',results.single.replay.medianMs,results.single.extraCheck.medianMs)
writeFileSync(new URL('latency.json',root),JSON.stringify(results,null,2)+'\n')
