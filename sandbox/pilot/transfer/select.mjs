// Resolve all model choices using native validation solves before any test request.
import assert from 'node:assert/strict'
import {mkdirSync,copyFileSync} from 'node:fs'
import {initPhysics} from '../../src/physics.js'
import {cache,evidence,read,write,load,tasks,digest,seeds,engines} from './panel.mjs'
import {bridge,open} from './native.mjs'

const stage=new URL('candidates/',cache)
const target=new URL('../../../artifacts/cross-engine/',import.meta.url)
const rpc=bridge()
async function main(){
  await initPhysics()
  const fits=read(new URL('fits.json',stage))
  const dev=load().filter(w=>w.split==='validation').flatMap(tasks)
  assert.equal(dev.length,48)
  const sources=[...engines,'mixed']
  assert.equal(fits.runs.length,seeds.length*sources.length)
  const labels=Object.fromEntries(engines.map(e=>[e,read(new URL('validation-'+e+'.json',cache))]))
  const runtime=await rpc.request({op:'status'})
  assert.deepEqual(runtime,read(new URL('labels.json',cache)).runtime)
  const begin=performance.now()
  const runs=new Set()
  const pending=[]
  for(const run of fits.runs){
    const {source,seed}=run.lineage
    const name=source+'-'+seed
    assert(sources.includes(source)&&seeds.includes(seed)&&!runs.has(name))
    runs.add(name)
    assert.equal(run.steps,288)
    assert.deepEqual(run.validation.map(x=>x.epoch),fits.config.validate)
    const trials=run.validation.map(v=>read(new URL(name+'/epoch-'+v.epoch+'.json',stage)))
    for(const v of run.validation){v.solved=0;v.requests=0;v.passes=0}
    for(const [i,t] of dev.entries()){
      const from=source==='mixed'?engines[(Math.floor(i/3)+Math.floor(i/24)+seeds.indexOf(seed))%2]:source
      const env=await open(t,from,rpc)
      assert.deepEqual(await env.probes(),labels[from][i].packet)
      for(const [j,v] of run.validation.entries()){
        const trial=trials[j][i]
        assert.equal(trial.key,t.key)
        assert.equal(trial.scene,digest(t))
        assert.equal(trial.source,from)
        const actions=env.adapter.actions(trial.reply).slice(1)
        assert.equal(actions.length,16)
        const rows=await env.run(actions)
        const win=rows.find(x=>x.pass)
        if(win){
          const [replay]=await env.run([{id:win.id,vel:win.vel}])
          assert(replay.pass&&win.stamp===replay.stamp)
          v.solved++
        }
        v.requests++
        v.passes+=rows.filter(x=>x.pass).length
      }
    }
    const best=[...run.validation].sort((a,b)=>b.solved-a.solved||a.loss-b.loss||a.epoch-b.epoch)[0]
    run.selected=best.epoch
    run.weights=best.weights
    pending.push({name,run})
    console.log(name,'solves',run.validation.map(v=>v.solved),'selected',best.epoch)
  }
  assert.equal(new Set(pending.map(p=>p.run.weights)).size,9)
  fits.validationSeconds=(performance.now()-begin)/1000
  fits.runtime=runtime
  mkdirSync(target,{recursive:true})
  for(const {name,run} of pending){
    copyFileSync(new URL(name+'/epoch-'+run.selected+'.pt',stage),new URL(name+'.pt',target))
    write(new URL(name+'.json',target),{lineage:run.lineage,weights:run.weights,selected:run.selected})
  }
  write(new URL('training.json',evidence),fits)
}
try{await main()}finally{rpc.close()}
