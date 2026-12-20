// Only generate alternative outcomes for the original supervised splits.
import {readFileSync,writeFileSync} from 'node:fs'
import {Worker,isMainThread,parentPort,workerData} from 'node:worker_threads'
import assert from 'node:assert/strict'
import {initPhysics} from '../../src/physics.js'
import {arena} from '../diverse/arenas.mjs'
import {experiment} from '../diverse/engine.mjs'
import {actions,laws,worlds,digest} from '../diverse/protocol.mjs'

const base=new URL('../../../runs/',import.meta.url)
if(isMainThread){
  for(const split of ['train','valid']){
    const rows=readFileSync(new URL('gen2-pilot-v1/'+split+'.jsonl',base),'utf8').trim().split('\n').map(r=>JSON.parse(r))
    const tasks=Array.from({length:4},(_,i)=>new Promise((resolve,reject)=>{
      const w=new Worker(new URL(import.meta.url),{workerData:rows.filter((_,j)=>j%4===i)})
      w.once('message',resolve)
      w.once('error',reject)
      w.on('exit',code=>{if(code)reject(Error(String(code)))})
    }))
    const map=new Map((await Promise.all(tasks)).flat().map(r=>[r.geometry,r]))
    assert.equal(map.size,rows.length)
    const data=rows.map(r=>JSON.stringify(map.get(r.geometry))+'\n').join('')
    writeFileSync(new URL('gen2-residual-v1/'+split+'.jsonl',base),data,{flag:'wx'})
    console.log(split,rows.length,rows.length*13*actions.length,'trajectories',digest(data))
  }
}else{
  await initPhysics()
  const result=[]
  for(const row of workerData){
    assert(worlds.base.includes(row.family))
    assert.deepEqual(row.clips.map(c=>c.law),laws.base.flatMap(l=>[l,l]))
    const a=await arena(row)
    assert.equal(digest(a.world),digest(row.world))
    const responses=[{law:'gravity',k:a.world.gravity,trajectory:row.reference},...row.clips].map(c=>{
      const run=experiment(a,c.law,c.k)
      assert.deepEqual(run(row.plan,120),c.trajectory)
      return actions.map(action=>run(action,120).at(-1)[0])
    })
    result.push({geometry:row.geometry,responses})
  }
  parentPort.postMessage(result)
}
