// Persistent, serial live solver. No access to generated traces or certificates.
import {createInterface} from 'node:readline'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import {CurrentArena,hz,horizon} from './physics.mjs'
import {motion} from './controls.mjs'
import {actions,dist,rates,input} from './delivery-v2/actions.mjs'
import {load} from './fresh-data.mjs'

await R.init()
let scene,arenas,query
function open(name){
  if(arenas)for(const a of arenas)a.free()
  scene=load(name)
  arenas=rates.map(rate=>new CurrentArena(scene.mesh,undefined,rate/hz))
  return {version:R.version(),n:actions.length}
}
function attempt(limit){
  const {bodies,goal,order}=query
  const start=performance.now()
  let at16=null
  while(!query.success && query.tried<limit){
    const plan=order[query.tried++]
    const errors=[]
    for(const arena of arenas){
      const {end}=arena.run(bodies,actions[plan],true)
      ++query.calls
      const error=dist(end,goal.center)
      errors.push(error)
      if(error>goal.radius)break
    }
    if(errors.length===rates.length&&errors.every(d=>d<=goal.radius)){
      query.success={plan,errors,rank:query.tried}
    }
    if(query.tried===16)at16={ms:performance.now()-start,calls:query.calls}
  }
  const ms=performance.now()-start
  return {tried:query.tried,calls:query.calls,success:query.success,ms,
    at16:at16??{ms,calls:query.calls},analyticMs:query.analyticMs}
}
function handle(req){
  if(req.op==='open')return open(req.name)
  if(req.op==='order')return query.order
  if(req.op==='continue'){
    assert(query.tried===64&&!query.success)
    return attempt(actions.length)
  }
  assert.equal(req.op,'run')
  const {j,goal,method}=req
  assert(goal.body===1&&goal.radius===.14&&goal.atTick===horizon)
  const bodies=scene.bodies[j]
  const start=performance.now()
  const order=method==='analytic'?motion(input(scene.mesh,bodies,goal)):req.order
  const analyticMs=method==='analytic'?performance.now()-start:0
  assert.equal(order.length,actions.length)
  query={bodies,goal,order,tried:0,calls:0,success:null,analyticMs}
  return attempt(64)
}
for await(const line of createInterface({input:process.stdin})){
  process.stdout.write(JSON.stringify(handle(JSON.parse(line)))+'\n')
}
if(arenas)for(const a of arenas)a.free()

