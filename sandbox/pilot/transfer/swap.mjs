// Diagnostic only. Re-evaluate frozen component combinations on validation scenes.
import assert from 'node:assert/strict'
import {initPhysics} from '../../src/physics.js'
import {cache,evidence,engines,load,read,seeds,tasks,write} from './panel.mjs'
import {bridge,open} from './native.mjs'

const data=read(new URL('validation-swap.json',cache))
const rpc=bridge()
const cases=load().filter(w=>w.split==='validation').flatMap(tasks)
const modes={'initial-both':'initial','initial-swapped':'trainedScorer',
  'trained-swapped':'trainedGenerator','trained-both':'bothTrained'}
const results={}
let index=0
try{
  await initPhysics()
  for(const target of engines){
    const labels=read(new URL('validation-'+target+'.json',cache))
    const source=engines.find(s=>s!==target)
    const stats=Object.fromEntries(Object.values(modes).map(k=>[k,{solved:0,passes:0,bySeed:{}}]))
    for(const [i,t] of cases.entries()){
      const env=await open(t,target,rpc)
      assert.deepEqual(await env.probes(),labels[i].packet)
      for(const seed of seeds){
        const row=data[index++]
        assert.deepEqual([row.engine,row.source,row.key,row.seed],[target,source,t.key,seed])
        for(const [key,k] of Object.entries(modes)){
          const actions=env.adapter.actions(row.variants[key]).slice(1)
          assert.equal(actions.length,16)
          const trials=await env.run(actions)
          const win=trials.find(x=>x.pass)
          stats[k].bySeed[seed]??=0
          if(win){
            const [replay]=await env.run([{id:win.id,vel:win.vel}])
            assert(replay.pass&&replay.stamp===win.stamp)
            stats[k].solved++
            stats[k].bySeed[seed]++
          }
          stats[k].passes+=trials.filter(x=>x.pass).length
        }
      }
    }
    results[target]={source,requests:cases.length*seeds.length,stats}
    console.log(target,Object.entries(stats).map(([k,v])=>[k,v.solved]))
  }
  assert.equal(index,data.length)
  write(new URL('swap.json',evidence),results)
}finally{rpc.close()}
