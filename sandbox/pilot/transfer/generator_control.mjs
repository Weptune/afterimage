// Post-selection procedural diagnosis. No fitting, no imports or selection.
import assert from 'node:assert/strict'
import {initPhysics} from '../../src/physics.js'
import {selectGuided} from '../../src/guided-proposals.js'
import {layout} from './miss_labels.mjs'
import {bridge,open} from './native.mjs'
import {intercepts} from './intercepts.mjs'
import {cache,evidence,read,write,digest,tasks,seeds} from './panel.mjs'

const rpc=bridge()
const diversity=process.argv.includes('--diversity')
const tag=diversity?'diversity':'generator'
try{
  await initPhysics()
  for(const op of ['load','loadMiss','loadGenerators'])await rpc.request({op})
  if(diversity)await rpc.request({op:'loadDiversity'})
  const fits=read(new URL(tag+'-training.json',evidence))
  const rows=read(new URL('miss-validation.json',cache))
  assert.equal(digest(rows),fits.data.source.validation.sha256)
  const totals=Object.fromEntries(seeds.map(s=>[s,{intercept:0,[tag]:0,gained:0,lost:0}]))
  for(const row of rows){
    const w=layout('validation',Number(row.key.split('/')[0].split('-').at(-1)))
    const t=tasks(w).find(t=>t.key===row.key)
    assert.equal(digest(t),row.scene)
    const env=await open(t,'rapier',null)
    const packet={...row.packet,launches:intercepts(t)}
    for(const seed of seeds){
      const wins={}
      for(const method of ['intercept',tag]){
        const gen=method===tag
        const reply=await rpc.request({op:gen?'generate':'score',name:(gen?(diversity?'diversity-':'launch-'):'miss-')+seed,packet})
        const launches=gen?reply.launches:packet.launches
        const actions=launches.map((u,id)=>({id:id+19,vel:env.adapter.velocity(u)}))
        const selected=selectGuided({actions,launches},5,reply)
        const tests=await env.run(selected)
        const win=tests.findIndex(x=>x.pass)
        wins[method]=win>=0
        if(win>=0){
          const [replay]=await env.run([selected[win]])
          assert(replay.pass&&replay.stamp===tests[win].stamp)
          totals[seed][method]++
        }
      }
      totals[seed].gained+=Number(wins[tag]&&!wins.intercept)
      totals[seed].lost+=Number(wins.intercept&&!wins[tag])
    }
  }
  for(const run of fits.runs)assert.equal(totals[run.seed][tag],run.selected.solved)
  write(new URL(tag+'-control.json',evidence),{requests:rows.length,totals})
  console.log(totals)
}finally{rpc.close()}
