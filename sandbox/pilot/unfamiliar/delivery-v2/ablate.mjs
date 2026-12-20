// Fixed-plan counterfactuals. These measure transfer of the original robust
// solutions. They do not replan, evaluate a policy or change the goal lock.
import R from '@dimforge/rapier3d-compat'
import { writeFileSync } from 'node:fs'
import { CurrentArena,hz,radius } from '../physics.mjs'
import { actions,rates,dist } from './actions.mjs'
import { dataset,out } from './dataset.mjs'

await R.init()
const summary={}
for(const split of ['dev','test']){
  const cases=await dataset(split)
  const results=[]
  for(const mesh of new Set(cases.map(c=>c.mesh))){
    const full=rates.map(h=>new CurrentArena(mesh,undefined,h/hz))
    try{
      for(const {bodies,task} of cases.filter(c=>c.mesh===mesh)){
        const planeY=bodies[0].pos[1]-radius-.04
        const flat=rates.map(h=>new CurrentArena(mesh,planeY,h/hz))
        const reverse=structuredClone(bodies)
        reverse[1].vel=reverse[1].vel.map(v=>-v)
        const transfer=(worlds,start)=>task.wins.some(i=>worlds.every(arena=>
          dist(arena.run(start,actions[i],true).end,task.goal.center)<=task.goal.radius))
        try{
          const valid=bodies.every(b=>flat[0].clear(b.pos)&&b.pos[1]>planeY)
          results.push({flat:valid?transfer(flat,bodies):null,reverse:transfer(full,reverse)})
        }finally{for(const arena of flat)arena.free()}
      }
    }finally{for(const arena of full)arena.free()}
  }
  summary[split]=Object.fromEntries(['flat','reverse'].map(k=>[k,{
    eligible:results.filter(r=>r[k]!==null).length,
    retained:results.filter(r=>r[k]===true).length,
    lost:results.filter(r=>r[k]===false).length
  }]))
}
console.log(summary)
writeFileSync(new URL('ablation.json',out),JSON.stringify(summary,null,2)+'\n')
