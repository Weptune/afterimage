// Export offline development traces for profiling only. Never part of planner input.
import R from '@dimforge/rapier3d-compat'
import { writeFileSync } from 'node:fs'
import { plans,Arena,CurrentArena,root,horizon,radius } from './physics.mjs'
import { panel } from './panel.mjs'

await R.init()
const {mesh,bodies}=(await panel('dev')).motion.flat().find(c=>c.id==='lounge')
const current=process.argv.includes('--current')
const arena=current?new CurrentArena(mesh):new Arena(mesh),boxes=[]
try{
  for(const plan of plans){
    const paths=bodies.map(o=>[o.pos])
    arena.run(bodies,plan,true,(a,b)=>{paths[0].push(a);paths[1].push(b)})
    for(const path of paths){
      for(let i=0;i<horizon;i+=18){
        const window=path.slice(i,i+19)
        boxes.push([0,1,2].map(k=>Math.min(...window.map(p=>p[k]))-radius)
          .concat([0,1,2].map(k=>Math.max(...window.map(p=>p[k]))+radius)))
      }
    }
  }
}finally{arena.free()}
const vertices=Array.from(mesh.vertices,(v,i)=>v+mesh.position[i%3])
const file=current?'private/sweeps-current.json':'private/sweeps.json'
writeFileSync(new URL(file,root),JSON.stringify({vertices,indices:Array.from(mesh.indices),boxes}))
console.log(boxes.length,'swept boxes from',plans.length,'futures')

