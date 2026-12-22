// Generate offline examples. No model fitting or validation/test feedback.
import {writeFileSync,renameSync} from 'node:fs'
import assert from 'node:assert/strict'
import {initPhysics} from '../../src/physics.js'
import {load,cache,tasks,digest,engines,write} from './panel.mjs'
import {bridge,trainingRow} from './native.mjs'

await initPhysics()
const worlds=load(),rpc=bridge()
try{
  const meta={runtime:await rpc.request({op:'status'}),datasets:{}}
  for(const split of ['validation','train']){
    const requests=worlds.filter(w=>w.split===split).flatMap(tasks)
    const sets={mujoco:[],rapier:[]}
    let disagreements=0
    for(const [i,t] of requests.entries()){
      for(const engine of engines)sets[engine].push(await trainingRow(t,engine,rpc))
      const x=sets.mujoco[i],y=sets.rapier[i]
      assert.equal(x.scene,y.scene)
      assert.deepEqual(x.commands,y.commands)
      disagreements+=x.labels.filter((l,j)=>l.pass!==y.labels[j].pass).length
      if((i+1)%24===0)console.log(split,i+1,'/',requests.length,'elapsed',Math.round(process.uptime()))
    }
    meta.datasets[split]={disagreements}
    for(const engine of engines){
      const rows=sets[engine],file=split+'-'+engine+'.json'
      const hits=rows.map(r=>r.labels.filter(x=>x.pass).length)
      const info={requests:rows.length,actions:rows.length*32,hits:hits.reduce((a,b)=>a+b,0),
        mixed:hits.filter(n=>n&&n<32).length,sha256:digest(rows)}
      assert(info.hits>0&&info.hits<info.actions)
      meta.datasets[split][engine]=info
      const tmp=new URL(file+'.tmp',cache)
      writeFileSync(tmp,JSON.stringify(rows))
      renameSync(tmp,new URL(file,cache))
    }
    console.log(meta.datasets[split])
  }
  assert.deepEqual(meta.runtime,await rpc.request({op:'status'}))
  write(new URL('labels.json',cache),meta)
}finally{rpc.close()}
