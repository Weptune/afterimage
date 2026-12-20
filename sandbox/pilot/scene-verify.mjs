// Rerun each accepted scene-aware shot outside the timed searches, then
// replay it with the physical mechanism removed or the gap closed.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {sceneCase} from './scene-cases.mjs'
import {checkRoute} from './routes.mjs'
import {initPhysics} from '../src/physics.js'
import {snapshot} from './scenes.mjs'
import {simulate} from '../src/branches.js'
const {records}=JSON.parse(readFileSync('test-output/scene-engine-heldout.json'))
assert.equal(records.length,4608)
await initPhysics()
const report={}
for(const r of records){
  if(r.pass||!r.method.startsWith('scene')||!r.solved)continue
  const data=sceneCase(r.family,r.seed%1000)
  const {scene,p}=data
  const [vx,vy,vz]=r.vel,speed=Math.hypot(vx,vz)
  assert(speed>=p.min-1e-6&&speed<=p.max+1e-6&&vy>=p.down&&vy<=p.up)
  assert(Math.abs(Math.atan2(vz,vx)*180/Math.PI)<=p.spread+1e-6)
  const action={id:r.calls-1,vel:r.vel}
  const row=simulate(snapshot(data),action,p.seconds,true)
  assert.equal(row.checksum,r.checksum)
  assert.deepEqual(checkRoute(data,row),r.ticks)
  if(r.family==='window'){
    // Extend the lower box up to the lintel, preserving its floor contact.
    const gap=data.gate.hi-data.gate.lo
    scene.items[2].pos[1]+=gap/2
    scene.items[2].size[1]+=gap
  }else scene.items[r.family==='bank'?3:2].pos[2]=50
  const altered=simulate(snapshot(data),action,p.seconds)
  assert(!altered.score.pass,r.family+' knockout '+r.seed)
  const summary=report[data.panel]??={}
  const counts=summary[r.method]??={relay:0,bank:0,window:0}
  counts[r.family]++
}
console.log(report)
writeFileSync('test-output/scene-verified.json',JSON.stringify(report,null,2)+'\n')

