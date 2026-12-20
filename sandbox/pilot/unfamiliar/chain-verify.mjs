import {createInterface} from 'node:readline'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import {load} from './fresh-data.mjs'
import {arenas,verifyPlan} from './chain-world.mjs'
import {motion} from './controls.mjs'
import {actions,input} from './delivery-v2/actions.mjs'

await R.init()
let worlds,mesh,last
function handle({op,name,bodies,goal,order,limit=64}){
  if(op==='open'){
    if(worlds)for(const w of worlds)w.free()
    mesh=load(name).mesh
    worlds=arenas(mesh)
    return {ok:true}
  }
  if(op==='order')return last
  assert.equal(op,'run')
  const t=performance.now()
  last=order??motion(input(mesh,bodies,goal))
  const rankMs=performance.now()-t
  let calls=0,tried=0,success=null
  const start=performance.now()
  for(const id of last.slice(0,limit)){
    const outcome=verifyPlan(worlds,bodies,actions[id],goal)
    tried++
    calls+=outcome.checks.length+(outcome.removals??0)+(outcome.flatErrors?.length??0)
    if(outcome.ok){
      success={id,...outcome}
      break
    }
  }
  return {success,tried,calls,rankMs,verifyMs:performance.now()-start}
}
for await(const line of createInterface({input:process.stdin})){
  process.stdout.write(JSON.stringify(handle(JSON.parse(line)))+'\n')
}
if(worlds)for(const w of worlds)w.free()

