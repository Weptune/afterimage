// Keep command and scoring times fixed. Only vary the integration timestep.
import { writeFileSync } from 'node:fs'
import R from '@dimforge/rapier3d-compat'
import assert from 'node:assert/strict'
import { Arena,hz,plans,root,hash } from './physics.mjs'
import { panel } from './panel.mjs'
import { winners } from './generate.mjs'

await R.init()
const rows=[],checks={}
for(const split of ['dev','test']){
  const groups=await panel(split)
  const cases=[...new Set(Object.values(groups).flat(2))]
  const stable=cases.map(c=>winners(c.hits))
  for(const substeps of [1,2,4]){
    const reps=new Map()
    for(const mesh of new Set(cases.map(c=>c.mesh))){
      const arena=new Arena(mesh,undefined,substeps)
      try{
        for(const [j,c] of cases.entries()){
          if(c.mesh!==mesh)continue
          const distances=[],accepted=[]
          for(const i of winners(c.hits)){
            const {hit,end}=arena.run(c.bodies,plans[i],true)
            if(c.goal){
              const err=Math.hypot(...end.map((v,k)=>v-c.goal.center[k]))
              distances.push(err)
              if(err<=c.goal.radius)accepted.push(i)
            }else if(hit)accepted.push(i)
          }
          if(substeps===1)assert.deepEqual(accepted,stable[j])
          stable[j]=stable[j].filter(i=>accepted.includes(i))
          reps.set(c,{accepted,distances,stable:stable[j]})
        }
      }finally{arena.free()}
    }
    for(const [group,list] of Object.entries(groups)){
      const entries=list.flat(),distances=entries.flatMap(c=>reps.get(c).distances).sort((a,b)=>a-b)
      const n=distances.length
      rows.push({split,hz:substeps*hz,group,cases:entries.length,
        tested:entries.reduce((s,c)=>s+winners(c.hits).length,0),
        accepted:entries.reduce((s,c)=>s+reps.get(c).accepted.length,0),
        retained:entries.filter(c=>reps.get(c).accepted.length).length,
        common:entries.filter(c=>reps.get(c).stable.length).length,
        medianGoalDistance:n?(distances[Math.floor(n/2)]+distances[Math.floor((n-1)/2)])/2:undefined})
    }
  }
  const data=JSON.stringify(stable)
  checks[split]=hash(data)
  writeFileSync(new URL('private/'+split+'-stable.json',root),data)
}
writeFileSync(new URL('stability.json',root),JSON.stringify({checks,rows},null,2)+'\n')
console.table(rows)
