import assert from 'node:assert/strict'
import {Worker} from 'node:worker_threads'
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs'
import {availableParallelism} from 'node:os'
import {resolve,join} from 'node:path'
import {fileURLToPath} from 'node:url'
import {digest,version,roster,observe,actions,demo,rates,frames,fps} from './protocol.mjs'

const count=Number(process.env.DIVERSE_SEEDS??2)
const copies=Number(process.env.DIVERSE_WORKERS??Math.min(4,availableParallelism()))
const offset=Number(process.env.DIVERSE_TEST_OFFSET??0)
assert(Number.isInteger(count)&&count>0&&Number.isSafeInteger(offset)&&offset>=0&&Number.isSafeInteger(offset+count))
assert(Number.isInteger(copies)&&copies>0&&copies<=16)
const out=resolve(fileURLToPath(new URL('../../test-output/',import.meta.url)),process.env.DIVERSE_OUT??version)
const jobs=process.argv.slice(2)
const splits=jobs.length?jobs:['reference','dev','test']
assert(new Set(splits).size===splits.length)
const used=new Set()
const start=performance.now()
for(const split of splits){
  const specs=split==='external'?(await import('./external.mjs')).externalRoster():
    split==='stress'?(await import('./continuum.mjs')).stressRoster(count):roster(split,count)
  if(split==='test')for(const s of specs){
    s.seed+=offset
    s.source=[split,s.family,s.seed].join('/')
  }
  const groups=Object.values(Object.groupBy(specs,s=>s.source))
  const groupsOut=[]
  let next=0
  async function dispatch(){
    const worker=new Worker(new URL('./worker.mjs',import.meta.url))
    try{
      while(next<groups.length){
        const i=next++
        const result=await new Promise((resolve,reject)=>{
          const fail=e=>{worker.off('message',finish);reject(e)}
          const finish=r=>{worker.off('error',fail);r.error?reject(Error(r.error)):resolve(r)}
          worker.once('error',fail)
          worker.once('message',finish)
          worker.postMessage(groups[i])
        })
        groupsOut[i]=result
      }
    }finally{await worker.terminate()}
  }
  await Promise.all(Array.from({length:Math.min(groups.length,copies)},dispatch))
  const dir=join(out,split)
  mkdirSync(dir,{recursive:true})
  const worlds={},inputs=[],answers=[]
  for(const {world,pairs,geometry} of groupsOut){
    assert(!used.has(geometry),'Repeated world geometry across sources')
    used.add(geometry)
    const key=digest(world)
    worlds[key]=world
    for(const {job,clips,truth,checks} of pairs){
      const ids=clips.map(clip=>{
        const request=observe(key,clip)
        const id=digest(request)
        inputs.push({id,...request})
        return id
      })
      const {asset,...spec}=job
      answers.push({spec,geometry,ids,truth,checks})
    }
  }
  assert.equal(answers.length,specs.length)
  assert.equal(new Set(inputs.map(q=>q.id)).size,inputs.length,'Duplicate visible query')
  inputs.sort((a,b)=>a.id.localeCompare(b.id))
  const files={}
  function save(name,data){
    files[name]=digest(data)
    writeFileSync(join(dir,name),data)
  }
  const lines=rows=>rows.map(r=>JSON.stringify(r)+'\n').join('')
  save('worlds.json',JSON.stringify(worlds))
  save('inputs.jsonl',lines(inputs))
  save('answers.jsonl',lines(answers))
  const code=Object.fromEntries(['protocol.mjs','arenas.mjs','engine.mjs','metrics.mjs','worker.mjs','build.mjs',
    '../../src/physics.js','../../src/runtime.js','../../src/systems.js','../../src/import.js','../../package-lock.json',
    '../../src/world.js','../../src/mechanism.js','../../src/document.js',
    ...(split==='stress'?['continuum.mjs']:split==='external'?['external.mjs','../unfamiliar/physics.mjs','../unfamiliar/generate.mjs']:[])
  ].map(name=>[name,digest(readFileSync(new URL(name,import.meta.url),'utf8').replaceAll('\r\n','\n'))]))
  const manifest={version,split,instances:groups.length,pairs:answers.length,forecasts:inputs.length*actions.length,
    rates,frames,fps,demo,actions,files,code,offset:split==='test'?offset:0}
  writeFileSync(join(dir,'manifest.json'),JSON.stringify(manifest,null,2)+'\n')
  console.log(split,groups.length,'worlds,',answers.length,'pairs,',answers.filter(r=>r.checks.goal).length,'planning certificates,',Math.round((performance.now()-start)/1000),'s elapsed')
}
