// Standalone diagnostic for matched development goals. Never exports held-out examples.
import { readFileSync,writeFileSync } from 'node:fs'
import R from '@dimforge/rapier3d-compat'
import { CurrentArena,hz } from '../physics.mjs'
import { actions,dist,rates } from './actions.mjs'
import { dataset,out } from './dataset.mjs'

await R.init()
const rows=await dataset('dev')
const examples=[]
for(const a of rows){
  const b=rows.find(r=>r.bodies===a.bodies&&r!==a)
  if(!b||bodiesSeen(a))continue
  const arenas=rates.map(h=>new CurrentArena(a.mesh,undefined,h/hz))
  try{
    const goals=[a,b].map(({task,bodies})=>{
      const plan=actions[task.wins[0]],[first,last]=plan
      const reverse=[{...first,impulse:last.impulse},{...last,impulse:first.impulse}]
      const variants=[plan,[last],[first],reverse,[]].map(p=>arenas.map(arena=>{
        const frames=[bodies.map(b=>b.pos)]
        const result=arena.run(bodies,p,true,(x,y)=>frames.push([x,y]))
        return {hit:result.hit,error:dist(result.end,task.goal.center),
          frames:frames.map(frame=>frame.map(([x,,z])=>[+x.toFixed(4),+z.toFixed(4)]))}
      }))
      return {center:task.goal.center,radius:task.goal.radius,plan,variants}
    })
    examples.push({id:a.id,index:a.index,goals})
  }finally{for(const arena of arenas)arena.free()}
}
function bodiesSeen(a){return examples.some(e=>e.id===a.id&&e.index===a.index)}
const template=readFileSync(new URL('review.html',import.meta.url),'utf8')
writeFileSync(new URL('review.html',out),template.replace('/*DATA*/',JSON.stringify(examples)))
console.log(examples.length,'development pairs exported')

