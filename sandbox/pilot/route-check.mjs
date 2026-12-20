import assert from 'node:assert/strict'
import {initPhysics} from '../src/physics.js'
import {snapshot} from './scenes.mjs'
import {simulate,sameOutcome} from '../src/branches.js'
import {parseGoal} from '../src/language.js'
import {serialize,deserialize} from '../src/import.js'
import {routeCase,families,checkRoute} from './routes.mjs'
import {mkdirSync,writeFileSync} from 'node:fs'
await initPhysics()
mkdirSync('test-output',{recursive:true})
const certificates=[]
const shot=(frozen,vel,id=1,replay=false)=>simulate(frozen,{id,vel},2,replay)
for(const family of families){
  for(let i=200;i<328;i++){
    const data=routeCase(family,i)
    const {scene,seed,witness,p}=data
    const frozen=snapshot(data)
    if(family==='bank'){
      // At the barrier plane, the widest straight ray reaching the expanded
      // target is still inside the expanded blocker. No vertical launch.
      const [cue,goal,barrier]=scene.items
      const r=cue.size[0]/2
      const edge=(goal.size[2]/2+r)*(barrier.pos[0]-cue.pos[0])/(goal.pos[0]-cue.pos[0]-goal.size[0]/2-r)
      assert(edge<barrier.size[2]/2+r&&p.up===0)
    }
    const [x,y,z]=witness
    const s=Math.hypot(x,z)
    assert(s>=p.min&&s<=p.max&&y>=p.down&&y<=p.up&&Math.abs(Math.atan2(z,x)*180/Math.PI)<=p.spread)
    const base=shot(frozen,[0,0,0],0)
    assert(!base.score.pass&&!base.hits.length&&!base.moved.length)
    const row=shot(frozen,witness)
    const replay=shot(frozen,witness,1,true)
    assert(sameOutcome(row,replay))
    const ticks=checkRoute(data,replay)
    if([61201,62207,63200].includes(seed)){
      // Separate, playable examples, never read as benchmark inputs.
      const example=structuredClone(scene)
      example.items[0].vel=witness
      example.items.forEach((o,j)=>{o.id='route-'+seed+'-'+j})
      const text=await serialize(example,new Map())
      const copy=await deserialize(new File([text],family+'.afterimage'))
      const saved=shot(snapshot({...copy,goal:data.goal}),copy.scene.items[0].vel,1,true)
      assert(sameOutcome(replay,saved))
      writeFileSync('test-output/'+family+'.afterimage',text)
    }
    // Knock out the required mechanism and rerun exactly the same launch.
    if(family==='window')scene.items[2].size[1]+=4
    else scene.items[family==='relay'?2:3].pos[2]=30
    const altered=shot(snapshot(data),witness)
    assert(!altered.score.pass)
    if(family==='relay')assert(!altered.score.tests[0].relayTick)
    if(family==='bank')assert(!altered.hits.some(([id])=>id===1))
    certificates.push({family,seed,witness,ticks,checksum:row.checksum})
  }
  console.log(family,'128 feasible, matching replays, original and knockout controls failed as expected')
}
const relay=routeCase('relay',5)
assert.throws(()=>parseGoal('Hit Goal via Goal',relay.scene,0))
assert.throws(()=>parseGoal('Hit Goal via Cue',relay.scene,0))
const second=relay.scene.items[2]
second.pos[2]=1.5
const direct=shot(snapshot(relay),[11,0,0])
assert(direct.hits.some(([id])=>id===1)&&!direct.score.pass)
second.pos[2]=0
second.vel=[10,0,0]
const spontaneous=shot(snapshot(relay),[0,0,0])
assert(spontaneous.score.tests[0].relayTick&&!spontaneous.score.pass&&!spontaneous.hits.length)
writeFileSync('test-output/route-witnesses.json',JSON.stringify(certificates))
console.log('Direct shortcuts, autonomous contacts and invalid relay requests rejected')

