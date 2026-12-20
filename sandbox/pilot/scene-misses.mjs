// Exploratory feasibility check after the measured run. Only replay cases
// missed by all four methods. The larger budget is never part of search timing.
import {readFileSync,writeFileSync} from 'node:fs'
import {initPhysics} from '../src/physics.js'
import {snapshot} from './scenes.mjs'
import {simulate,sameOutcome} from '../src/branches.js'
import {sceneCase} from './scene-cases.mjs'
import {checkRoute} from './routes.mjs'
import assert from 'node:assert/strict'
const records=JSON.parse(readFileSync('test-output/scene-engine-heldout.json')).records
assert.equal(records.length,4608)
const cases=records.filter(r=>!r.pass&&r.method==='scene'&&!r.solved&&!records.some(t=>t.solved&&r.seed===t.seed))

function* grid(data){
  const {scene,p,family}=data
  const [cue,goal]=scene.items
  if(family==='bank'){
    for(const speed of [9,13,6,15]){
      for(let j=1;j<=160;j++)for(const sign of [-1,1]){
        const theta=sign*j*p.spread*Math.PI/28800
        yield [speed*Math.cos(theta),0,speed*Math.sin(theta)]
      }
    }
  }else{
    const d=goal.pos[0]-cue.pos[0]
    for(const offset of [0,.25,-.25,.5,-.5]){
      for(let j=0;j<=240;j++){
        const speed=p.min+(p.max-p.min)*j/240
        const t=d/speed
        const y=(goal.pos[1]+offset-cue.pos[1])/t+scene.gravity*t/2
        if(y>=p.down&&y<=p.up)yield [speed,y,0]
      }
    }
  }
}
await initPhysics()
const results=[]
for(const {family,seed} of cases){
  const data=sceneCase(family,seed%1000),frozen=snapshot(data)
  const record={family,seed,tried:0,solved:false}
  for(const vel of grid(data)){
    const action={id:++record.tried,vel}
    const row=simulate(frozen,action,data.p.seconds)
    if(!row.score.pass)continue
    const replay=simulate(frozen,action,data.p.seconds,true)
    assert(sameOutcome(row,replay))
    Object.assign(record,{solved:true,vel,ticks:checkRoute(data,replay)})
    break
  }
  results.push(record)
  console.log(record)
}
writeFileSync('test-output/scene-misses.json',JSON.stringify(results,null,2)+'\n')
