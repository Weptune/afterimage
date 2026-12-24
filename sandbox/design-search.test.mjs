import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { Simulation } from './src/runtime.js'
import { createView } from './src/world.js'
import { freeze, simulate } from './src/branches.js'
import { compileScenario } from './src/scenario.js'
import { preflightRapier } from './src/preflight.js'
import { validate } from './src/document.js'
import { designChange, designReplay, designWorker, launchErrors } from './src/design-search.js'
import { cases, hopeless, make } from './benchmark/design/worlds.mjs'

await initPhysics()
const passes=(world,c,goal=c.goal)=>{
  const sim=new Simulation(world,new Map(),new Map(world.items.map(o=>[o.id,createView(o,new Map())])))
  try{
    const f=freeze(sim,world,c.actor)
    f.goal=compileScenario(goal,{engine:'rapier',world,actor:c.actor}).goal
    return [1,2,4].map(s=>simulate(f,{id:1,vel:c.vel},c.seconds,false,s).score.pass)
  }finally{sim.free()}
}
const solve=(c,more={})=>designChange(c.world,c.actor,c.goal,c.vel,{seconds:c.seconds,budgetMs:1e9,maxSims:700,...more})
const find=id=>cases.find(c=>c.id===id)

// A broken scene gets several answers, each small, legal and true at all three rates.
const bank=find('bank-moved'),before=structuredClone(bank.world)
const fixed=await solve(bank)
assert.deepEqual(bank.world,before,'The world passed in must not change')
assert.equal(fixed.status,'found')
assert(fixed.options.length>=2,'Expected more than one way to fix it')
assert(fixed.options[0].cost<=bank.knownCost)
for(const o of fixed.options){
  assert.deepEqual(passes(o.world,bank),[true,true,true],o.sentence)
  assert.deepEqual(preflightRapier(o.world),[],o.sentence)
  validate(o.world,new Map())
  assert(o.rates.happens.flat().every(Boolean)&&o.changes.length>=1&&o.before&&o.after&&/^[A-Z].*\.$/.test(o.sentence))
  for(const id of ['ball','target'])assert.deepEqual(o.world.items.find(i=>i.id===id).pos,before.items.find(i=>i.id===id).pos)
}
assert.deepEqual((await solve(bank)).options,fixed.options,'The same seed and budget must give the same answer')

// Locks and allow lists hold.
const held=await solve(bank,{lock:['Board'],maxSims:400})
assert(held.options.every(o=>o.changes.every(c=>c.part!=='board')))
const only=await solve(bank,{allow:{parts:['Board'],properties:['move']}})
assert(only.options.length&&only.options.every(o=>o.changes.every(c=>c.part==='board'&&c.property==='position')))
await assert.rejects(solve(bank,{lock:['Nobody']}),/No part called/)
await assert.rejects(solve(bank,{allow:{properties:['colour']}}),/Unknown property/)

// The table may only slide while the ball on it is still held up.
const chute=make('chute')
const table=await solve(chute,{mode:'prevent',allow:{parts:['Table'],properties:['move','size']},maxSims:300})
for(const o of table.options){
  const t=o.world.items.find(i=>i.id==='table'),b=o.world.items.find(i=>i.id==='ball')
  assert(Math.abs(t.pos[0]-b.pos[0])<t.size[0]/2+.16&&Math.abs(t.pos[1]+t.size[1]/2-(b.pos[1]-.15))<.06,o.sentence)
}

// Honest when nothing works: the range and effort are reported, and nothing is offered.
const none=await solve(hopeless.find(c=>c.id==='boxed-in'),{allow:hopeless.find(c=>c.id==='boxed-in').allow,maxSims:200})
assert.equal(none.status,'none')
assert.equal(none.options.length,0)
assert.match(none.message,/No change .* found in \d+ simulations.*does not prove there is none/)
assert(none.searched.ranges.length&&none.searched.steps>0)

// Two posts that block together need two changes, and the pair is reported as one answer.
const gate=await solve(find('gate-both'),{maxSims:1500})
assert(gate.options.length&&gate.options[0].changes.length===2&&passes(gate.options[0].world,find('gate-both')).every(Boolean),gate.message)

// A pair that turns out to need only one of its two changes is reported as one change.
const strong=await solve(find('gusty-strong'),{maxSims:1500,want:1})
assert(strong.options.length&&strong.options.every(o=>o.changes.length===1&&passes(o.world,find('gusty-strong')).every(Boolean)))

// How heavy can the block be before this stops working?
const relay=make('relay')
const heavy=await solve(relay,{mode:'prevent',allow:{parts:['Block'],properties:['mass']}})
const limit=heavy.options[0]
assert(limit&&limit.changes[0].property==='mass')
assert(passes(limit.world,relay).every(p=>!p))
const nearly=structuredClone(relay.world),block=nearly.items.find(o=>o.id==='block')
block.mass+=.5*(limit.changes[0].to-block.mass)
assert(passes(nearly,relay)[0],'Half of the smallest stopping change should not stop it')

// Reliability is scored on launches the search never used.
const kicker=make('kicker')
kicker.vel=[7.6,0,0]
const steady=await solve(kicker,{mode:'robust',maxSims:900})
assert(steady.baseline.reliable.of===40)
for(const o of steady.options)assert(o.reliable.passed>steady.baseline.reliable.passed&&passes(o.world,kicker).every(Boolean))
const errors=launchErrors([6,2,0],40,{seed:1,offset:500}).map(l=>l.vel.join())
assert(new Set(errors).size===40&&!launchErrors([6,2,0],12,{seed:1}).some(l=>errors.includes(l.vel.join())))

// Nothing to do, a stop button, structured checks and the worker message.
assert.equal((await solve(make('bank'))).status,'already')
const stop=new AbortController()
let calls=0
const halted=await solve(bank,{signal:stop.signal,yieldMs:0,onProgress(){if(++calls===20)stop.abort()}})
assert(halted.stopped&&halted.searched.sims<fixed.searched.sims)
const written=structuredClone(find('gate-left'))
written.goal='Send it home'
written.world.context={sources:[],nodes:[],tracks:[],actions:[],requires:[],warnings:[],extensions:{builder:{goal:written.goal,goalChecks:[{kind:'hit',target:'target'}]}}}
const checked=await solve(written)
assert(checked.options.length&&passes(checked.options[0].world,written).every(Boolean),'A world with its own goal checks must work')
const posts=[]
await designWorker({jobId:7,world:bank.world,actor:0,goal:bank.goal,launch:{id:1,vel:bank.vel},options:{seconds:3,maxSims:150,budgetMs:1e9}},m=>posts.push(structuredClone(m)))
assert(posts.at(-1).designDone&&posts.at(-1).jobId===7&&posts.at(-1).result.options.length)
const view=designReplay(bank.world,fixed.options[0],0,bank.goal,bank.vel,3)
assert(!view.orig.pass&&view.mod.pass&&view.orig.poses.length===view.frames*7*view.orig.dynamicIds.length&&view.mod.path.length===view.frames*3)

// Answers whose rates disagree are kept apart, whichever way the scene falls.
for(const r of [fixed,held,only,table,heavy,steady,checked]){
  const want=r.mode!=='prevent'
  assert(r.options.every(o=>o.rates.happens.flat().every(p=>p===want)))
  assert(r.sensitive.every(o=>o.label==='timestep sensitive'&&o.rates.happens.flat().some(p=>p!==want)))
}
console.log('Design search tests passed.',fixed.options.map(o=>o.sentence).join(' | '))
