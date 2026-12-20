import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import { CurrentArena,horizon,hz,plans } from '../physics.mjs'
import { actions,input,originalIndices,rates,ticks,merged,simple,isTurn,dist } from './actions.mjs'
import { limits,alternatives,spread,supported,robust } from './certify.mjs'
import { dataset,out } from './dataset.mjs'
import { validate } from './evaluate.mjs'

await R.init()
const lock=JSON.parse(readFileSync(new URL('manifest.json',import.meta.url)))
assert.deepEqual(lock,JSON.parse(readFileSync(new URL('manifest.json',out))))
assert.equal(actions.length,3553)
assert.equal(new Set(actions.map(p=>JSON.stringify(p))).size,actions.length)
assert.equal(originalIndices.size,plans.length)
assert(!originalIndices.has(undefined))
assert.equal(merged.length,1200)
assert(actions.every(p=>p.length<=2&&p.every(a=>ticks.includes(a.tick))
  &&(p.length<2||p[1].tick-p[0].tick>=18)))
assert(simple.every(i=>!isTurn(actions[i])))
assert.throws(()=>validate(Array(64).fill(1)))
assert.throws(()=>validate(Array.from({length:64},(_,i)=>i+actions.length)))
assert.throws(()=>validate([1,2,3]))
validate(Array.from({length:64},(_,i)=>i))
const near={end:[0,0,0]},far={end:[0,0,.2]}
assert.deepEqual(robust([[near,far],[far,near],[near,near]],near.end).wins,[],
  'Different plans at different rates must fail')

for(const split of ['dev','test']){
  const rows=await dataset(split,true)
  assert(rows.length>0)
  let wins=0
  const safe=limits.radius+limits.margin
  const byMesh=new Map()
  // Reverse the order of goals, winners and rates during independent replay.
  for(const {mesh,bodies,task} of rows.reverse()){
    const {goal}=task
    assert.deepEqual(goal,{event:'inside',body:1,atTick:horizon,center:goal.center,radius:limits.radius})
    const obs=input(mesh,bodies,goal)
    assert.deepEqual(Object.keys(obs),['state','goal','actions'])
    assert.deepEqual(Object.keys(obs.state),['mesh','bodies','gravity','floor','hz'])
    assert.deepEqual(Object.keys(obs.actions),['body','maxCommands','plans'])
    assert.equal(obs.actions.plans,actions)
    assert.equal(obs.actions.body,0)
    assert.equal(obs.actions.maxCommands,2)
    assert(task.minCombined>=safe&&task.clearance>=safe&&task.minTiming>=safe&&task.minSwap>=safe)
    assert(task.maxSpread<=limits.spread&&task.worst<=limits.radius-limits.margin)
    if(!byMesh.has(mesh))byMesh.set(mesh,[])
    byMesh.get(mesh).push({task,bodies})
  }
  for(const [mesh,list] of byMesh){
    const arenas=rates.slice().reverse().map(h=>new CurrentArena(mesh,undefined,h/hz))
    try{
      for(const {task,bodies} of list){
        const {center}=task.goal
        assert(supported(arenas[0],center))
        for(const i of task.wins.slice().reverse()){
          const plan=actions[i]
          assert(isTurn(plan))
          assert.equal(new Set(alternatives(i)).size,11)
          const ends=[]
          for(const a of arenas){
            const position=(p)=>{
              let at=0,setup
              const trace=a.run(bodies,p,true,point=>{if(++at===plan[1].tick)setup=point})
              return {...trace,setup}
            }
            const replay=position(plan)
            assert(replay.hit>plan[1].tick&&replay.hit<=horizon-limits.lead)
            assert(dist(replay.end,center)<=limits.radius-limits.margin)
            assert(supported(a,replay.end))
            ends.push(replay.end)
            const passive=position([])
            assert(dist(passive.setup,replay.setup)>=limits.setup)
            assert(dist(passive.end,center)>=limits.passive)
            const sum=plan[0].impulse.map((x,k)=>x+plan[1].impulse[k])
            const shortcuts=[[plan[0]],[plan[1]],...alternatives(i).map(j=>actions[j]),
              ...ticks.map(tick=>[{tick,impulse:sum}])]
            for(const p of shortcuts)assert(dist(a.run(bodies,p,true).end,center)>=safe)
          }
          assert(spread(ends)<=limits.spread)
          wins++
        }
      }
    }finally{for(const a of arenas)a.free()}
  }
  console.log(split,rows.length,'tasks and',wins,'winning plans verified at all three rates')
}
