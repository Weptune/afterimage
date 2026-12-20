import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { hash,loadMesh,root,sources } from '../physics.mjs'
import { actions,cache,fingerprint,originalIndices,dist,merged,simple,rates } from './actions.mjs'
import { limits,incompatible,robust,validateCache } from './certify.mjs'

export const starts=[0,3,4,7]
export const out=new URL('delivery-v2/',root)
const read=url=>JSON.parse(readFileSync(url))
export const contract=()=>hash(fingerprint(),JSON.stringify({limits,starts}))

// Use the pinned source worlds and measured initial conditions only.
// The old interception labels and destinations never enter the new goal search.
export async function startsFor(source){
  const mesh=await loadMesh(source)
  const ref=read(new URL('../panel.json',import.meta.url)).find(s=>s.id===source.id)
  assert.equal(hash(mesh.vertices,mesh.indices,JSON.stringify(mesh.position)),ref.geometry)
  assert.equal(ref.split,source.split)
  const {cases}=read(new URL('private/'+source.id+'.json',root))
  return starts.map(index=>({index,bodies:cases[index].bodies,mesh}))
}

export function readCache(id,{index,bodies,mesh}){
  const data=read(new URL(id+'-'+index+'.json',cache))
  assert.equal(data.key,hash(fingerprint(),mesh.vertices,mesh.indices,JSON.stringify([mesh.position,bodies])))
  validateCache(data)
  return data
}

export function summary(id,split,rows){
  const tasks=rows.flatMap(r=>r.tasks),wins=tasks.flatMap(t=>t.wins)
  const n=field=>Math.min(...tasks.map(t=>t[field]))
  const max=field=>Math.max(...tasks.map(t=>t[field]))
  return {id,split,starts:rows.length,used:rows.filter(r=>r.tasks.length).length,
    matched:rows.filter(r=>r.tasks.length===2).length,tasks:tasks.length,
    robust:wins.length,nominal:tasks.reduce((s,t)=>s+t.nominal.length,0),
    needsExpansion:tasks.filter(t=>!t.wins.some(i=>originalIndices.has(i))).length,
    ...(tasks.length?{maxSpread:max('maxSpread'),maxError:max('worst'),minSetup:n('minSetup'),
      minShortcut:n('clearance'),minRetimed:n('minTiming'),minReversed:n('minSwap'),
      minPassive:n('passive'),minCombined:n('minCombined')}:{}),
    digest:hash(JSON.stringify(rows))}
}

export function describe(worlds){
  return {version:2,contract:contract(),rates,limits,actions:actions.length,
    singles:actions.filter(p=>p.length===1).length,collinear:simple.length-1-actions.filter(p=>p.length===1).length,
    simultaneous:merged.length,worlds}
}

export async function dataset(split,checkTraces=false){
  assert(['dev','test'].includes(split))
  const lock=read(new URL('manifest.json',import.meta.url))
  assert.deepEqual(lock,describe(lock.worlds))
  assert.equal(lock.worlds.length,sources.length)
  const result=[]
  for(const source of sources.filter(s=>s.split===split)){
    const {id}=source
    const rows=read(new URL(id+'-tasks.json',out))
    const ref=lock.worlds.find(s=>s.id===id)
    assert.deepEqual(summary(id,split,rows),ref)
    const starts=await startsFor(source)
    assert.deepEqual(rows.map(r=>r.index),starts.map(c=>c.index))
    for(const [j,{tasks}] of rows.entries()){
      const start=starts[j]
      assert.equal(rows[j].stateHash,hash(JSON.stringify(start.bodies)))
      assert(tasks.length<=2)
      if(tasks.length===2)assert(incompatible(...tasks))
      const data=checkTraces?readCache(id,start):null
      for(const task of tasks){
        assert(task.wins.length>0&&task.wins.every(i=>task.nominal.includes(i)))
        if(data){
          const ids=robust(data.traces,task.goal.center)
          assert.deepEqual(ids,{nominal:task.nominal,wins:task.wins})
          for(const [k,row] of data.traces.entries()){
            assert(dist(row[0].end,task.goal.center)>=limits.passive)
            const safe=e=>dist(e,task.goal.center)>=limits.radius+limits.margin
            assert(simple.every(i=>safe(row[i].end)))
            assert(data.shortcuts[k].every(safe))
          }
        }
        result.push({...start,id,task})
      }
    }
  }
  return result
}
