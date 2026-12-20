import {initPhysics} from '../src/physics.js'
import {simulate} from '../src/branches.js'
import {fixture,snapshot} from './scenes.mjs'
import {planner} from '../src/planner.js'
import {shortlist} from '../src/learned.js'
import {writeFileSync,mkdirSync} from 'node:fs'
import {Worker,workerData,isMainThread} from 'node:worker_threads'

const modes=[['guided',32],['guided',16],['geometry',16],['learned',16]]
const workers=4,total=96
const hard=isMainThread?process.argv.includes('--hard'):workerData.hard
if(isMainThread){
  const groups=await Promise.all(Array.from({length:workers},(_,index)=>new Promise((resolve,reject)=>{
    const w=new Worker(new URL(import.meta.url),{workerData:{index,hard}})
    w.on('error',reject)
    w.on('message',resolve)
  })))
  const runs=groups.flat().sort((a,b)=>a.seed-b.seed)
  const summary=modes.map(([name,count],j)=>{
    const results=runs.map(r=>r.results[j])
    const solved=results.filter(r=>r.solved)
    const median=key=>solved.map(r=>r[key]).sort((a,b)=>a-b)[Math.floor(solved.length/2)]
    return {name,count,worlds:total,solved:solved.length,hits:results.reduce((s,r)=>s+r.hits,0),
      medianSpeed:median('speed'),medianFirst:median('first'),
      medianMs:results.map(r=>r.ms).sort((a,b)=>a-b)[total/2]}
  })
  console.table(summary)
  for(let i=0;i<3;i++)console.log(modes[i], 'only baseline / only learned',
    runs.filter(r=>r.results[i].solved&&!r.results[3].solved).length,
    runs.filter(r=>!r.results[i].solved&&r.results[3].solved).length)
  mkdirSync('test-output',{recursive:true})
  writeFileSync('test-output/benchmark'+(hard?'-hard':'')+'.json',JSON.stringify({summary,runs},null,2))
}else{
  const {parentPort}=await import('node:worker_threads')
  await initPhysics()
  const runs=[]
  for(let i=workerData.index;i<total;i+=workers){
    const seed=(hard?90000:80000)+i,data=fixture(seed,hard)
    const {scene,goal}=data,frozen=snapshot(data)
    const results=[]
    // Rotate method order to spread cold start and JIT overhead.
    for(let k=0;k<modes.length;k++){
      const j=(k+i)%modes.length,[mode,count]=modes[j]
      const p={...data.p,count}
      const start=performance.now()
      const proposals=mode==='guided'?[]:shortlist(scene,goal,p,mode)
      const plan=planner(scene,goal,p,proposals)
      const rows=[]
      for(let round=0;round<3;round++){
        for(const a of plan(round,rows))rows.push(simulate(frozen,a,p.seconds))
      }
      if(rows.length!==count)throw Error('Budget mismatch')
      const hits=rows.filter(r=>r.id&&r.score.pass)
      results[j]={solved:!!hits.length,hits:hits.length,first:hits[0]?.id,
        speed:hits.length?Math.min(...hits.map(r=>Math.hypot(...r.vel))):null,ms:performance.now()-start}
    }
    runs.push({seed,results})
  }
  parentPort.postMessage(runs)
}
