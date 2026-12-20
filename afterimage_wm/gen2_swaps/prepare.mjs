import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,existsSync,renameSync} from 'node:fs'
import {join} from 'node:path'
import {Worker,isMainThread,parentPort} from 'node:worker_threads'
import {gzipSync} from 'node:zlib'
import {arena} from '../../sandbox/pilot/diverse/arenas.mjs'
import {initPhysics} from '../../sandbox/src/physics.js'
import {audit} from '../../sandbox/pilot/diverse/metrics.mjs'
import {validatePaths} from '../../sandbox/pilot/diverse/protocol.mjs'
import {program,simulate,field,probes} from '../../sandbox/pilot/gen2-data/physics.mjs'
import {commands,layout,testCases,trainCases,groups,ranges,rates,frames,fps,digest} from '../../sandbox/pilot/gen2-data/design.mjs'
import {root,read,hash,signature} from '../../sandbox/pilot/gen2-data/build.mjs'
import {load} from '../../sandbox/pilot/gen2-data/evaluate.mjs'

const run='runs/gen2-swaps-v1',doc='docs/evidence/afterimage-gen2-swaps'
const plan=read(join(doc,'plan.json')),control=plan.control
const code=hash(readFileSync(new URL(import.meta.url)))
function settings(old,law){
  const [a,b]=ranges[control],[c,d]=ranges[law]
  return Object.fromEntries(Object.entries(old).map(([key,v])=>key===control?[law,c+(v-a)/(b-a)*(d-c)]:[key,v]))
}
async function generate({index,law}){
  const split=law?'train':'pilot'
  const info=layout(split,index)
  const {source,family}=info
  const a=await arena(info)
  const {world,geometry}=a
  const n=world.bodies.filter(o=>o.dynamic).length
  const cases=law?trainCases(split,index,6,0):testCases(split,index)
  const pairs=[]
  for(const [slot,s] of cases.entries()){
    if(law?![s.primary,s.context].includes(control):!['magnet','bungee'].includes(s.primary))continue
    const {plan:demo,actions}=commands(source,slot,0)
    const states=probes(world,source,slot)
    const twins=s.settings.map(old=>{
      const params=law?settings(old,law):old
      const prog=program(world,params,!!law)
      const run=simulate(a,prog)
      const trajectory=run(demo)
      const paths=(law?[120]:rates).map(hz=>actions.map(cmd=>run(cmd,hz)))
      paths.forEach(ps=>validatePaths(ps,n))
      if(law)return {params,trajectory,gravity:prog.gravity,properties:prog.properties,
        targets:states.map(z=>field(prog.effects,world.bodies[0].pos,...z)),ends:paths[0].map(p=>p.at(-1)[0])}
      const flat=simulate(a,prog,true)
      return {trajectory,paths,plane:actions.map(cmd=>flat(cmd))}
    })
    if(law){
      pairs.push({slot,twins})
    }else{
      const inputs=twins.map(({trajectory})=>{
        const q={world:digest(world),frames,fps,actions,calibration:{plan:demo,trajectory}}
        return {id:digest(q),...q}
      })
      const answer={source,geometry,family,cell:s.cell,primary:s.primary,ids:inputs.map(x=>x.id),
        truth:twins.map(t=>t.paths[0]),checks:audit(twins),index}
      pairs.push({inputs,answer})
    }
  }
  return law?{index,geometry,pairs}:{world,geometry,pairs}
}

function store(path,data){
  const blob=gzipSync(JSON.stringify(data,(k,v)=>{
    if(typeof v==='number')assert(Number.isFinite(v))
    return v
  }),{level:3})
  writeFileSync(path+'.tmp',blob)
  renameSync(path+'.tmp',path)
  return hash(blob)
}
if(!isMainThread){
  await initPhysics()
  parentPort.on('message',async job=>{
    try{parentPort.postMessage(await generate(job))}
    catch(e){parentPort.postMessage({error:e.stack})}
  })
}else{
  assert.deepEqual([...plan.anchors,control],groups[0])
  assert.deepEqual([...plan.candidates].sort(),groups.slice(1).flat().sort())
  const base=join(root,'train/d6p0')
  const meta=read(join(base,'manifest.json'))
  assert.equal(meta.config.code,signature())
  const expected=new Map()
  for(let b=0;b<2;b++){
    const key='b'+b+'-r0'
    const rows=load(base,meta.blocks[key],'examples/'+key+'.jsonl.gz')
    for(const row of rows){
      const cases=trainCases('train',row.index,6,0)
      const slots=[]
      for(const [slot,x] of row.pairs.entries()){
        const s=cases[slot]
        assert.deepEqual(s.settings,x.twins.map(t=>t.params))
        assert.equal(digest(commands(row.source,slot,0)),digest({plan:x.plan,actions:x.actions}))
        assert.deepEqual(x.states,probes(row.world,row.source,slot))
        if([s.primary,s.context].includes(control))slots.push(slot)
      }
      expected.set(row.index,{geometry:row.geometry,slots})
    }
  }
  assert.equal(expected.size,240)
  const pool=Array.from({length:4},()=>new Worker(new URL(import.meta.url)))
  async function batch(size,law){
    let next=0
    const rows=[]
    await Promise.all(pool.map(async w=>{
      while(next<size){
        const index=next++
        rows[index]=await new Promise((resolve,reject)=>{
          const fail=e=>reject(e)
          w.once('error',fail)
          w.once('message',r=>{
            w.off('error',fail)
            if(r.error)reject(Error(r.error))
            else resolve(r)
          })
          w.postMessage({index,law})
        })
      }
    }))
    return rows
  }
  try{
    const rows=await batch(40)
    const worlds={},requests={},answers=[]
    const old=join(root,'pilot/shared')
    const prior=load(old,read(join(old,'manifest.json')).blocks['b0-r0'],'private/b0-r0.answers.gz')
    const seen=new Set(['train/d6p0','valid/d6p0'].flatMap(k=>Object.values(read(join(root,k,'manifest.json')).blocks).flatMap(b=>b.geometry)))
    for(const row of rows){
      assert(!seen.has(row.geometry))
      seen.add(row.geometry)
      worlds[digest(row.world)]=row.world
      for(const {inputs,answer} of row.pairs){
        if(answer.index<10){
          const ref=prior.find(x=>x.source===answer.source&&x.primary===answer.primary)
          for(const k of ['ids','truth','checks','geometry'])assert.equal(digest(ref[k]),digest(answer[k]))
        }
        for(const q of inputs)requests[q.id]=q
        answers.push(answer)
      }
    }
    assert.equal(answers.length,80)
    const panel={code,signature:signature(),count:Object.keys(requests).length,
      inputs:store(join(run,'public.gz'),{worlds,requests:Object.values(requests).sort((a,b)=>a.id.localeCompare(b.id))}),
      answers:store(join(run,'private.gz'),answers)}
    writeFileSync(join(doc,'panel.json'),JSON.stringify(panel,null,2)+'\n')
    console.log('pilot reproduction and fresh cases verified',panel.count)
    for(const law of plan.candidates){
      const path=join(run,law+'.data.gz'),report=join(doc,law+'.data.json')
      if(existsSync(report)){
        const r=read(report)
        assert(r.code===code&&r.sha===hash(readFileSync(path))&&r.signature===signature())
        continue
      }
      const rows=await batch(240,law)
      let primary=0,context=0
      for(const row of rows){
        const ref=expected.get(row.index)
        assert.equal(row.geometry,ref.geometry)
        assert.deepEqual(row.pairs.map(p=>p.slot),ref.slots)
        const cases=trainCases('train',row.index,6,0)
        for(const {slot,twins} of row.pairs){
          const s=cases[slot]
          if(s.primary===control)primary++
          else context++
          assert.deepEqual(twins.map(t=>t.params),s.settings.map(x=>settings(x,law)))
        }
      }
      assert.equal(primary,400)
      assert.equal(context,80)
      const record={law,code,primary,context,signature:signature(),sha:store(path,rows)}
      writeFileSync(report,JSON.stringify(record,null,2)+'\n')
      console.log(law,primary,context)
    }
  }finally{await Promise.all(pool.map(w=>w.terminate()))}
}
