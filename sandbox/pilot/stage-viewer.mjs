import {readFileSync,writeFileSync} from 'node:fs'
import {families,methods,problem} from './stages.mjs'
import {trace} from './stage-trace.mjs'
import {initPhysics} from '../src/physics.js'
import {simulate} from '../src/branches.js'
import {snapshot} from './scenes.mjs'
import assert from 'node:assert/strict'

const records=JSON.parse(readFileSync('test-output/stage-records.json')).records
const refs=JSON.parse(readFileSync('test-output/stage-certificates.json'))
await initPhysics()
// Compact 30Hz projections of the verified 60Hz replays. Use the side
// elevation for the opening and the launch-aligned overhead view elsewhere.
const examples=[]
for(const family of families)for(const i of [300,301]){
  const d=problem(family,i),angle=d.p.heading*Math.PI/180,side=family==='aperture'
  const project=([x,y,z])=>[x*Math.cos(angle)+z*Math.sin(angle),side?-y:z*Math.cos(angle)-x*Math.sin(angle)].map(x=>+x.toFixed(3))
  const items=d.scene.items.map(o=>({name:o.name,color:o.color,ball:o.kind==='Ball'||o.kind==='Cylinder',
    size:[o.size[0],o.size[side?1:2]],pos:project(o.pos),moves:o.dynamic}))
  const moving=items.map((o,id)=>o.moves?id:-1).filter(id=>id>=0)
  const runs=[]
  for(const method of [...methods,'reference']){
    const ref=method==='reference'
    const r=ref?refs.find(t=>t.seed===d.seed):records.find(t=>t.seed===d.seed&&t.method===method&&!t.pass)
    const frames=[]
    function append(data,trial){
      const frozen=data.start||snapshot(data)
      const row=simulate(frozen,{id:1,vel:trial.vel},data.p.seconds,true)
      if(!ref)assert.equal(trial.checksum,row.checksum)
      for(let j=0;j<=data.p.seconds*60;j+=2){
        const offset=j*7*moving.length
        frames.push(moving.map((_,k)=>project(row.poses.slice(offset+7*k,offset+7*k+3))))
      }
      return trace(data,frozen,trial.vel,row).next
    }
    const next=append(d,ref?r:r.first)
    if(next){frames.pop();append(next,ref?r.next:r.second)}
    runs.push({frames,status:ref?'Feasible shot':r.strict?'Verified':r.first.solved?'Wrong route':'Miss',calls:r.calls})
  }
  examples.push({family,seed:d.seed,side,items,moving,runs,seconds:d.second?4:d.p.seconds})
}
const template=readFileSync('pilot/stage-template.html','utf8')
writeFileSync('test-output/stage-review.html',template.replace('/*REPLAYS*/',()=>JSON.stringify(examples)))
