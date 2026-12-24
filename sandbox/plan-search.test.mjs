// Ordered pushes: saved runs continue exactly, and a plan only counts after a full replay.
import assert from 'node:assert/strict'
import {initPhysics} from './src/physics.js'
import {simulate,sameOutcome} from './src/branches.js'
import {make} from './src/world.js'
import {buildPrompt,proceduralStarters,sceneExamples,compileScene} from './src/world-prompt.js'
import {compileScenario} from './src/scenario.js'
import {prepare,PlanRun,replayPlan,checkPlan,planPushes,Space,stagesLeft} from './src/plan-search.js'
import {scenes} from './benchmark/multistep/scenes.mjs'

await initPhysics()
const same=(a,b,why)=>{
  assert.equal(a.checksum,b.checksum,why+': end poses')
  assert.deepEqual(a.path,b.path,why+': path')
  assert.deepEqual(a.hits,b.hits,why+': contacts')
  assert.deepEqual(a.moved,b.moved,why+': moved')
  assert.deepEqual(a.crossings,b.crossings,why+': openings')
  assert.deepEqual(a.chain,b.chain,why+': chain')
  assert.deepEqual(a.score,b.score,why+': goal checks')
}

// Worlds with joints, movers, fields, openings, terrain and every kind of goal the app writes.
const worlds=[]
for(const [name,prompt] of proceduralStarters){
  const b=buildPrompt(prompt,1)
  worlds.push({name,world:b.world,goal:compileScenario(b.goal,{engine:'rapier',world:b.world,actor:b.actor}).goal})
}
for(const s of sceneExamples){
  const c=compileScene(s.spec)
  worlds.push({name:s.id,world:c.world,goal:c.compiledGoal??compileScenario(c.goal,{engine:'rapier',world:c.world,actor:c.actor}).goal})
}
for(const s of scenes){const b=s.build();worlds.push({name:s.id,world:b.world,goal:b.goal})}
const kinds=new Set(worlds.flatMap(w=>w.goal.rules.map(r=>r.kind)))
assert(worlds.length>=30&&kinds.size>=8,'Broad enough to mean something: '+[...kinds])
assert(worlds.some(w=>w.world.systems?.joints.length)&&worlds.some(w=>w.world.systems?.agents.length)&&worlds.some(w=>w.world.systems?.fields.length))

// 1. A one-push plan is exactly one launch of the ordinary search, at every rate.
let crossings=0,launchesRun=0
for(const w of worlds){
  const frozen=prepare(w.world,w.goal.actor,w.goal)
  for(const vel of [[7,2,1.5],[-3,5,-4],[4.5,0,.2]])for(const substeps of vel[0]===7?[1,2,4]:[1]){
    const a=simulate(frozen,{id:0,vel},3,false,substeps),b=replayPlan(frozen,{pushes:[{vel,at:0}],seconds:3},{substeps})
    if(!a.end)a.end=b.end
    same(a,b,w.name+' at '+120*substeps+' Hz')
    crossings+=a.crossings?.length??0;launchesRun++
  }
  const vel=[6,3,1],full=simulate(frozen,{id:0,vel},2,true)
  const again=replayPlan(frozen,{pushes:[{vel,at:0}],seconds:2},{poses:true})
  assert(sameOutcome(full,{...again,id:0}))
  assert.deepEqual(full.poses,again.poses,w.name+': recorded poses')
}
assert(crossings>30,'Openings were really crossed')

// 2. Saving and continuing three times is bit for bit the same as one replay from the start.
for(const w of worlds){
  const frozen=prepare(w.world,w.goal.actor,w.goal)
  const pushes=[{vel:[6,2,1],at:0},{vel:[-4,3,2],at:1},{vel:[5,0,-3],at:1.7}]
  let saved=null,last
  for(const [k,p] of pushes.entries()){
    const run=new PlanRun(frozen,{saved})
    assert(Math.abs(run.at-p.at)<1e-9)
    run.push(p.vel)
    const until=(pushes[k+1]?.at??3)*120
    while(run.s.step<Math.round(until))run.advance()
    if(k===2)last=run.finish()
    else saved=run.save()
    run.free()
  }
  same(last,replayPlan(frozen,{pushes,seconds:3}),w.name+' continued')
}

// 3. The goal covers the whole plan. A touch during the first push is not forgiven by the second.
{
  const items=[make('Ball',[0,.5,0],{name:'Ball',bounce:.1}),make('Box',[-2.5,.5,0],{name:'Post',size:[.5,1,1],dynamic:false}),make('Box',[2.5,.5,0],{name:'Goal',size:[.5,1,1],dynamic:false})]
  const world={name:'Both ways',gravity:9.81,floor:true,items}
  const goal=compileScenario('Hit Goal without touching Post',{engine:'rapier',world,actor:0}).goal
  const frozen=prepare(world,0,goal)
  const clean=checkPlan(frozen,{pushes:[{vel:[1,0,0],at:0},{vel:[5,0,0],at:1}],seconds:3})
  const touched=checkPlan(frozen,{pushes:[{vel:[-6,0,0],at:0},{vel:[6,0,0],at:1}],seconds:3})
  assert(clean.every(c=>c.pass),'The clean plan passes')
  assert(touched.every(c=>!c.pass&&c.tests[0].pass&&!c.tests[1].pass),'It hits the goal, but the earlier touch still counts')
}

// 4. Progress is measured round walls, not through them.
{
  const s=scenes.find(s=>s.id==='guard').build(),frozen=prepare(s.world,s.goal.actor,s.goal)
  const space=new Space(frozen,s.goal.rules),run=new PlanRun(frozen)
  const [stage]=stagesLeft(frozen,run,run.score()),field=space.field(stage,run)
  const from=frozen.initial[frozen.source],to=s.world.items[stage.bodies[0]].pos
  const straight=Math.hypot(from[0]-to[0],from[2]-to[2]),path=space.at(field.d,from)
  assert(straight<3&&path>10,'Straight '+straight.toFixed(1)+' m, open path '+path.toFixed(1)+' m')
  assert(space.at(field.d,[2.9,.36,-1.4])<path-4,'Going the long way round is progress')
  run.free();space.free()
}

// 5. Search: finds three separate targets that one launch cannot, and the answer really replays.
{
  const s=scenes.find(s=>s.id==='bays').build(),steps=250000
  const options={seed:12,seconds:300,maxSteps:steps,limits:s.limits},seen=[]
  const a=await planPushes(s.world,s.goal,{...options,onProgress:p=>seen.push(p)})
  assert(a.solved,a.reason)
  assert(a.pushes.length>1&&a.pushes.length<=3&&a.pushes[0].at===0)
  assert.deepEqual(a.checks.map(c=>[c.hz,c.pass]),[[120,true],[240,true],[480,true]])
  const again=checkPlan(prepare(s.world,s.goal.actor,s.goal),a)
  assert.deepEqual(again,a.checks,'An independent replay gives the same checks')
  assert(seen.length>1&&seen.every((p,i)=>!i||p.steps>=seen[i-1].steps)&&seen.at(-1).steps>0)
  assert.doesNotThrow(()=>structuredClone(a),'The result can cross a worker boundary')
  const b=await planPushes(s.world,s.goal,options)
  assert.deepEqual(b.pushes.at(0),a.pushes.at(0),'The same seed gives the same first push')
}

// 6. No way in: say so, never claim success, and keep the closest attempt.
{
  const s=scenes.find(s=>s.id==='narrow').build()
  const r=await planPushes(s.world,s.goal,{seconds:60,maxSteps:120000})
  assert(!r.solved&&!r.pushes.length&&r.enclosed)
  assert(r.closest.pushes.length&&r.closest.remaining===null&&r.checks.every(c=>!c.pass))
  assert.match(r.reason,/no open path/)
}

// 7. Cancel, and refuse bad requests.
{
  const s=scenes.find(s=>s.id==='tower').build(),stop=new AbortController(),t=performance.now()
  setTimeout(()=>stop.abort(),400)
  const r=await planPushes(s.world,s.goal,{seconds:60,signal:stop.signal,limits:s.limits})
  assert(!r.solved&&performance.now()-t<5000)
  assert.match(r.reason,/Stopped/)
  await assert.rejects(planPushes(s.world,s.goal,{maxPushes:6}),/1 to 5/)
}
console.log('PASS '+worlds.length+' worlds, '+kinds.size+' kinds of check: '+launchesRun+' one-push plans match single launches, saved runs continue bit for bit')
