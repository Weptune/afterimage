import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import { resolve } from 'node:path'
import { writeFileSync } from 'node:fs'
import R from '@dimforge/rapier3d-compat'
import { motion,blind } from '../controls.mjs'
import { hash } from '../physics.mjs'
import { actions,input,originalIndices } from './actions.mjs'
import { dataset,out } from './dataset.mjs'

const budgets=[1,7,16,64]
export function validate(order){
  assert(Array.isArray(order)&&order.length>=64&&order.length<=actions.length)
  assert.equal(new Set(order).size,order.length)
  assert(order.every(i=>Number.isInteger(i)&&i>=0&&i<actions.length))
}

export async function evaluate(rank,split='dev'){
  await R.init()
  const rows=await dataset(split)
  const key=r=>hash(JSON.stringify([r.bodies,r.task.goal]))
  rows.sort((a,b)=>key(a).localeCompare(key(b)))
  for(const r of rows){
    // No IDs, contact histories, setup poses, witnesses, reference rankings or other goals.
    const order=structuredClone(await rank(structuredClone(input(r.mesh,r.bodies,r.task.goal))))
    validate(order)
    r.order=order
  }
  const pairs=rows.flatMap((a,j)=>rows.slice(j+1).filter(b=>a.bodies===b.bodies).map(b=>[a,b]))
  const needsNew=r=>!r.task.wins.some(i=>originalIndices.has(i))
  const results={cases:rows.length,pairs:pairs.length,expandedOnly:rows.filter(needsNew).length}
  for(const k of budgets){
    const solves=r=>r.order.slice(0,k).some(i=>r.task.wins.includes(i))
    const solved=rows.filter(solves)
    results[k]={robust:solved.length,
      nominal:rows.filter(r=>r.order.slice(0,k).some(i=>r.task.nominal.includes(i))).length,
      bothGoals:pairs.filter(p=>p.every(solves)).length,expandedOnly:solved.filter(needsNew).length,
      byWorld:Object.fromEntries([...new Set(rows.map(r=>r.id))].map(id=>
        [id,[solved.filter(r=>r.id===id).length,rows.filter(r=>r.id===id).length]]))}
  }
  return results
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
  const file=process.argv[2]
  if(file){
    assert(process.argv.length===3||process.argv.length===4&&process.argv[3]==='--test')
    const {rank}=await import(pathToFileURL(resolve(file)))
    console.log(JSON.stringify(await evaluate(rank,process.argv[3]?'test':'dev'),null,2))
  }else{
    const result={}
    for(const [name,rank] of Object.entries({blind,motion})){
      result[name]=await evaluate(rank)
      console.log(name,'robust at 1/7/16/64',budgets.map(k=>result[name][k].robust),'of',result[name].cases)
    }
    writeFileSync(new URL('dev-controls.json',out),JSON.stringify(result,null,2)+'\n')
  }
}
