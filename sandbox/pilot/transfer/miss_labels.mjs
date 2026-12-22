// Offline supervision for the *last five* checks. Never open imported geometry.
import assert from 'node:assert/strict'
import {Worker,isMainThread,workerData,parentPort} from 'node:worker_threads'
import {existsSync,mkdirSync,writeFileSync,renameSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {initPhysics} from '../../src/physics.js'
import {guidedStart,scorePacket} from '../../src/guided-proposals.js'
import {generated,random,tasks,cache,evidence,digest,read,write} from './panel.mjs'
import {open} from './native.mjs'

const sizes={train:768,validation:160}
const folder=new URL('miss-v1/',cache)
const shards=4
export function layout(split,i){
  const w=generated('miss-'+split,i),r=random(w.id+'/geometry')
  const p=w.patches[0]
  // Include raised targets, transverse motion and varied release distances.
  p.goal[0]=p.start[0]+1.55+1.75*r()
  p.goal[1]=.23+.78*r()
  p.velocity[2]=.55+1.25*r()
  if(i%8>=4){
    const x=p.goal[0]+.38,h=.1+.3*r()
    w.patches[0].boxes.push({pos:[x+.65,h/2,0],size:[1.3,h,5]})
  }
  return w
}
async function collect(t){
  const env=await open(t,'rapier',null)
  const g=guidedStart(env.adapter)
  const first=await env.run(g.first.slice(1))
  const base={key:t.key,scene:digest(t),kind:t.kind}
  if(first.some(r=>r.pass))return {...base,stage:'guided'}
  const probes=await env.run(g.probes)
  if(probes.some(r=>r.pass))return {...base,stage:'probe'}
  const rows=first.concat(probes)
  assert.equal(rows.length,18)
  const bank=g.bank(rows)
  const results=await env.run(bank.actions)
  assert(results.length>=5&&results.length<=96)
  return {...base,stage:'miss',prefix:rows.map(r=>[r.pass,r.stamp]),bank:digest(bank.actions),
    packet:scorePacket(env.adapter,probes,bank),passed:results.map(r=>r.pass)}
}
async function part(j){
  await initPhysics()
  for(const [split,n] of Object.entries(sizes)){
    for(let i=j;i<n;i+=shards){
      const w=layout(split,i)
      const dest=new URL(w.id+'.json',folder)
      if(workerData.resume&&existsSync(dest))continue
      const rows=[]
      for(const t of tasks(w))rows.push(await collect(t))
      const temp=new URL(w.id+'.tmp',folder)
      writeFileSync(temp,JSON.stringify({id:w.id,rows,hash:digest(rows)}))
      renameSync(temp,dest)
      if(i%64===0)console.log(split,i,n,Math.round(process.uptime()))
    }
  }
}
if(!isMainThread&&workerData?.missLabels){
  await part(workerData.j)
  parentPort.close()
}else if(isMainThread&&process.argv[1]===fileURLToPath(import.meta.url)){
  mkdirSync(folder,{recursive:true})
  await Promise.all(Array.from({length:shards},(_,j)=>new Promise((ok,fail)=>{
    const worker=new Worker(new URL(import.meta.url),{workerData:{missLabels:true,j,resume:process.argv.includes('--resume')}})
    worker.on('error',fail)
    worker.on('exit',c=>c?fail(Error('Label worker exited '+c)):ok())
  })))
  const seen=new Set(),meta={}
  for(const [split,n] of Object.entries(sizes)){
    const samples=[],stats={worlds:n,requests:6*n,guided:0,probe:0,miss:0,solvable:0,positives:0,candidates:0}
    for(let i=0;i<n;i++){
      const w=layout(split,i)
      const {rows,hash,id}=read(new URL(w.id+'.json',folder))
      assert.equal(id,w.id)
      assert.equal(digest(rows),hash)
      assert.equal(rows.length,6)
      for(const [j,t] of tasks(w).entries()){
        const r=rows[j]
        assert.equal(r.scene,digest(t))
        const unique=digest([t.boxes,t.start,t.target,t.velocity,t.gravity,t.kind])
        assert(!seen.has(unique))
        seen.add(unique)
        stats[r.stage]++
        if(r.stage!=='miss')continue
        assert(r.prefix.length===18&&r.prefix.every(([passed])=>!passed))
        assert.equal(r.packet.launches.length,r.passed.length)
        stats.solvable+=Number(r.passed.some(Boolean))
        stats.positives+=r.passed.filter(Boolean).length
        stats.candidates+=r.passed.length
        samples.push(r)
      }
    }
    writeFileSync(new URL('miss-'+split+'.json',cache),JSON.stringify(samples))
    meta[split]={...stats,sha256:digest(samples)}
    console.log(split,stats)
  }
  write(new URL('miss-data.json',evidence),meta)
}
