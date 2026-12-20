import assert from 'node:assert/strict'
import {initPhysics} from './src/physics.js'
import {simulate,sameOutcome} from './src/branches.js'
import {shortlist} from './src/learned.js'
import {sceneShots} from './src/scene-shots.js'
import {routeCase,families} from './pilot/routes.mjs'
import {snapshot} from './pilot/scenes.mjs'
import {make} from './src/world.js'

await initPhysics()
const shots=d=>sceneShots(d.scene,d.goal,d.p)
const kind={bank:'bank',relay:'relay',window:'arc'}
for(const family of families){
  // New origins, yaw, item order and labels. Only the actual colliders and
  // resolved goal should influence the proposal. Compare rotated velocities.
  for(const [i,heading] of [108,-168,358,42].entries()){
    const data=routeCase(family,80+i)
    const {scene,goal,p}=data
    const before=shots(data)[0]
    assert.equal(before.kind,kind[family])
    const th=heading*Math.PI/180,c=Math.cos(th),s=Math.sin(th)
    const turn=([x,y,z])=>[x*c-z*s,y,z*c+x*s]
    p.heading=heading
    scene.name='Unknown'
    scene.items.reverse()
    const index=id=>scene.items.length-1-id
    goal.actor=index(goal.actor)
    for(const rule of goal.rules){
      rule.target=index(rule.target)
      if(rule.via!=null)rule.via=index(rule.via)
    }
    for(const obj of scene.items){
      const [x,y,z]=turn(obj.pos)
      obj.pos=[x+10,y,z-8]
      obj.rot[1]-=heading
      obj.name='Unnamed'
    }
    scene.items.push(make('Box',[40,2,40],{dynamic:false}))
    const paths=shots(data)
    assert.equal(paths[0].kind,before.kind)
    turn(before.vel).forEach((x,j)=>assert(Math.abs(x-paths[0].vel[j])<1e-6))
    for(const method of ['scene','sceneHybrid']){
      const proposals=shortlist(scene,goal,p,method,true)
      assert.equal(proposals.length,7)
      assert.deepEqual(proposals[0],paths[0].vel)
      assert.equal(new Set(proposals.map(v=>v.map(Math.fround).join(','))).size,7)
    }
    const frozen=snapshot(data),action={id:1,vel:paths[0].vel}
    const row=simulate(frozen,action,2)
    assert(row.score.pass,family+' at '+heading+'°')
    assert(sameOutcome(row,simulate(frozen,action,2,true)))
    p.heading=heading>0?heading-180:heading+180
    assert.equal(shots(data).length,0)
    for(const [method,base] of [['scene','geometry'],['sceneHybrid','hybrid']]){
      assert.deepEqual(shortlist(scene,goal,p,method,true),shortlist(scene,goal,p,base,true))
    }
  }
}
const bank=routeCase('bank',74)
bank.scene.items[3].size[0]=.05
bank.scene.items[3].pos[0]=-2
assert.deepEqual(shots(bank),[])
const relay=routeCase('relay',74)
relay.scene.items[2].vel[2]=3
assert.deepEqual(shots(relay),[])
const aperture=routeCase('window',74)
aperture.p.up=0
assert.deepEqual(shots(aperture),[])
aperture.p.up=9
aperture.scene.items[3].pos[1]-=1
assert.deepEqual(shots(aperture),[])
console.log('Scene proposals passed rotated, translated, renamed and reordered cases, replay, limits and fallback checks.')

