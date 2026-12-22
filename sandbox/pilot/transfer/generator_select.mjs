import assert from 'node:assert/strict'
import {mkdirSync,copyFileSync} from 'node:fs'
import {initPhysics} from '../../src/physics.js'
import {selectGuided} from '../../src/guided-proposals.js'
import {layout} from './miss_labels.mjs'
import {open} from './native.mjs'
import {cache,evidence,read,write,digest,tasks,seeds} from './panel.mjs'

const diversity=process.argv.includes('--diversity')
const tag=diversity?'diversity':'generator', model=diversity?'diversity':'launch'
const stage=new URL(tag+'-fits/',cache)
const out=new URL('../../../artifacts/'+model+'-generator/',import.meta.url)
const fits=read(new URL('fits.json',stage))
assert.equal('crowdingWeight' in fits.config,diversity)
assert.deepEqual(fits.data,read(new URL('generator-data.json',evidence)))
const rows=read(new URL('miss-validation.json',cache))
assert.equal(digest(rows),fits.data.source.validation.sha256)
assert.deepEqual(fits.runs.map(r=>r.seed),seeds)
const cases=[]
await initPhysics()
for(const r of rows){
  const w=layout('validation',Number(r.key.split('/')[0].split('-').at(-1)))
  const t=tasks(w).find(t=>t.key===r.key)
  assert.equal(digest(t),r.scene)
  cases.push(t)
}
for(const run of fits.runs){
  const trials=run.checkpoints.map(c=>{
    Object.assign(c,{requests:rows.length,solved:0,checks:0,first:0})
    return read(new URL(run.seed+'/'+c.epoch+'.json',stage))
  })
  for(const [i,t] of cases.entries()){
    const env=await open(t,'rapier',null)
    for(const [k,v] of trials.entries()){
      const {key,reply}=v[i]
      assert.equal(t.key,key)
      const c=run.checkpoints[k]
      const launches=reply.launches
      assert.equal(launches.length,96)
      const actions=launches.map((u,id)=>({id:id+19,vel:env.adapter.velocity(u)}))
      const selected=selectGuided({actions,launches},5,reply)
      const checked=await env.run(selected)
      const index=checked.findIndex(r=>r.pass)
      c.checks+=index<0?5:index+1
      if(index>=0){
        const [again]=await env.run([selected[index]])
        assert(again.pass&&again.stamp===checked[index].stamp)
        c.solved++
        c.first+=Number(index===0)
      }
    }
  }
  run.selected=[...run.checkpoints].sort((a,b)=>b.solved-a.solved||a.checks-b.checks||a.epoch-b.epoch)[0]
  console.log(run.seed,run.checkpoints.map(c=>c.solved),run.selected.epoch)
}
mkdirSync(out,{recursive:true})
for(const r of fits.runs)copyFileSync(new URL(r.seed+'/'+r.selected.epoch+'.pt',stage),new URL(model+'-'+r.seed+'.pt',out))
write(new URL(tag+'-training.json',evidence),fits)
