// Expand offline targets exclusively for the difficult training requests.
// Validation receives unlabeled anchors only. No imported world is opened.
import assert from 'node:assert/strict'
import {Worker,isMainThread,workerData} from 'node:worker_threads'
import {existsSync,writeFileSync,renameSync,mkdirSync} from 'node:fs'
import {initPhysics} from '../../src/physics.js'
import {tasks,digest,cache,evidence,read,write} from './panel.mjs'
import {open} from './native.mjs'
import {layout} from './miss_labels.mjs'
import {intercepts} from './intercepts.mjs'

const folder=new URL('intercept-labels-v1/',cache)
const meta=read(new URL('miss-data.json',evidence))
const workers=4
function examples(split){
  const rows=read(new URL('miss-'+split+'.json',cache))
  assert.equal(digest(rows),meta[split].sha256)
  return rows.map(r=>{
    const [name]=r.key.split('/')
    const w=layout(split,Number(name.split('-').at(-1)))
    const t=tasks(w).find(t=>t.key===r.key)
    assert.equal(digest(t),r.scene)
    assert(r.prefix.length===18&&r.prefix.every(([pass])=>!pass))
    return {t,r}
  })
}
async function collect(){
  await initPhysics()
  const rows=examples('train')
  for(let i=workerData.j;i<rows.length;i+=workers){
    const {t,r}=rows[i]
    const dest=new URL(i+'.json',folder)
    if(workerData.resume&&existsSync(dest))continue
    const env=await open(t,'rapier',null)
    const commands=intercepts(t,1024,128)
    const labels=await env.run(commands.map((u,id)=>({id,vel:env.adapter.velocity(u)})))
    const sample={key:r.key,scene:r.scene,commands:digest(commands),passed:labels.map(l=>l.pass)}
    const temp=new URL(i+'.tmp',folder)
    writeFileSync(temp,JSON.stringify({...sample,hash:digest(sample)}))
    renameSync(temp,dest)
    if(i%100===0)console.log('Training request',i,'of',rows.length,Math.round(process.uptime()))
  }
}
if(!isMainThread)await collect()
else{
  mkdirSync(folder,{recursive:true})
  await Promise.all(Array.from({length:workers},(_,j)=>new Promise((ok,fail)=>{
    const w=new Worker(new URL(import.meta.url),{workerData:{j,resume:process.argv.includes('--resume')}})
    w.on('error',fail)
    w.on('exit',code=>code?fail(Error('Worker '+j+' failed')):ok())
  })))
  const info={source:meta,additionalChecks:128,bank:96,extraSolvable:0,positives:0,supervised:0}
  for(const split of ['train','validation']){
    const data=examples(split).map(({t,r},i)=>{
      const result={key:r.key,scene:r.scene,anchors:intercepts(t)}
      if(split==='validation')return result
      const {hash,...sample}=read(new URL(i+'.json',folder))
      const commands=intercepts(t,1024,128)
      assert.equal(digest(sample),hash)
      assert.equal(sample.scene,r.scene)
      assert.equal(sample.commands,digest(commands))
      assert.equal(sample.passed.length,128)
      const extra=commands.filter((_,k)=>sample.passed[k])
      info.positives+=extra.length
      if(extra.length&&!r.passed.some(Boolean))info.extraSolvable++
      if(extra.length||r.passed.some(Boolean))info.supervised++
      return {...result,extra}
    })
    info[split]=digest(data)
    writeFileSync(new URL('generator-'+split+'.json',cache),JSON.stringify(data))
  }
  write(new URL('generator-data.json',evidence),info)
  console.log(info)
}
