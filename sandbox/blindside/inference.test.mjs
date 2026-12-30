import {readFileSync} from 'node:fs'
import {loadModel,distance,nearest} from './model.mjs'
import {simulate,init} from './physics.mjs'
import assert from 'node:assert/strict'
const read=name=>JSON.parse(readFileSync(new URL('../test-output/blindside/'+name+'.json',import.meta.url)))
const data=read('model'), model=loadModel(data)
await init()
for(const {wind,clips,paths} of read('reference')){
  const observations=data.probes.map(a=>simulate(data.scene,a,wind))
  assert.deepEqual(observations,clips.map(c=>c.actor_path))
  assert.deepEqual(observations.slice(0,3),data.refs.slice(0,3))
  const pred=model.revise(observations)
  const flat=pred.flat(2)
  const error=Math.max(...paths.flat(2).map((x,i)=>Math.abs(x-flat[i])))
  assert(error<1e-5)
  console.log('Wind',wind,'max coordinate error vs PyTorch',error)
  if(wind===-2.55){
    const goal=[5,0,2]
    const ids=[model.nominal,model.revise(observations.slice(0,3)),pred].map(bank=>nearest(bank,goal))
    assert.deepEqual(ids,[60,60,87])
    for(const hz of [120,240]){
      const d=ids.map(i=>distance(simulate(data.scene,data.actions[i],wind,hz).at(-1),goal))
      console.log(hz,'Hz endpoint offsets (m)',d)
      assert(d[0]>.45&&d[2]<.45)
    }
  }
}
