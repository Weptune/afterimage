import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import { resolve } from 'node:path'
import { readFileSync,writeFileSync } from 'node:fs'
import { observation,plans,root,hash } from './physics.mjs'
import { panel } from './panel.mjs'
import { blind,motion } from './controls.mjs'

const budgets=[1,7,16]
export function robustCases(groups,split){
  const cases=[...new Set(Object.values(groups).flat(2))]
  const data=readFileSync(new URL('private/'+split+'-stable.json',root))
  const {checks}=JSON.parse(readFileSync(new URL('stability.json',import.meta.url)))
  assert.equal(hash(data),checks[split])
  const stable=JSON.parse(data)
  assert.equal(cases.length,stable.length)
  for(const [i,c] of cases.entries()){
    assert(stable[i].every(j=>c.hits[j]))
    c.stable=stable[i]
  }
  return cases
}
export function validateRanking(order){
  assert(Array.isArray(order)&&order.length>=Math.max(...budgets)&&order.length<=plans.length)
  assert.equal(new Set(order).size,order.length)
  assert(order.every(i=>Number.isInteger(i)&&i>=0&&i<plans.length))
}

// A planner commits to a ranking without seeing outcomes or receiving simulator feedback.
// Inputs are cloned so edits to a proposal cannot mutate a label, twin or later query.
export async function evaluate(rank,split='dev'){
  const groups=await panel(split)
  const cases=robustCases(groups,split)
  const rankings=new Map()
  const key=c=>hash(JSON.stringify([c.bodies,c.mesh.position]))
  cases.sort((a,b)=>key(a).localeCompare(key(b)))
  for(const c of cases){
    const order=structuredClone(await rank(structuredClone(observation(c.mesh,c.bodies,c.goal))))
    validateRanking(order)
    rankings.set(c,order)
  }
  const result={}
  for(const [name,pairs] of Object.entries(groups)){
    const rows=pairs.flat()
    const report=name==='delivery'?{cases:rows.length}:{pairs:pairs.length}
    for(const k of budgets){
      const solves=c=>rankings.get(c).slice(0,k).some(i=>c.hits[i])
      const subset=list=>[list.filter(solves).length,list.length]
      const robust=rows.filter(c=>rankings.get(c).slice(0,k).some(i=>c.stable.includes(i))).length
      const metrics={solved:subset(rows),robust,robustCeiling:rows.filter(c=>c.stable.length).length}
      if(name!=='delivery')metrics.both=pairs.filter(pair=>pair.every(solves)).length
      if(name==='motion')for(const field of ['turnRequired','timingRequired'])
        metrics[field]=subset(rows.filter(c=>c[field]))
      if(name!=='geometry'){
        metrics.meshRequired=subset(rows.filter(c=>c.meshRequired))
        metrics.byWorld=Object.fromEntries([...new Set(rows.map(c=>c.id))].map(id=>[id,subset(rows.filter(c=>c.id===id))]))
      }
      report[k]=metrics
    }
    result[name]=report
  }
  return result
}

if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  const file=process.argv[2]
  if(file){
    assert(process.argv.length===3||process.argv.length===4&&process.argv[3]==='--test')
    const {rank}=await import(pathToFileURL(resolve(file)))
    console.log(JSON.stringify(await evaluate(rank,process.argv[3]?'test':'dev'),null,2))
  }else{
    const results={}
    for(const [name,rank] of Object.entries({blind,motion})){
      const result=await evaluate(rank)
      assert.equal(result.geometry[1].both,0)
      if(name==='blind')assert.equal(result.motion[1].both,0)
      results[name]=result
      console.log(name,result.motion[1].solved,result.motion[7].solved,result.motion[16].solved)
    }
    writeFileSync(new URL('dev-controls.json',root),JSON.stringify(results,null,2)+'\n')
  }
}
