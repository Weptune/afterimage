// Preview checks without a browser. Uses the real worker, or the CPU emulation of the same
// kernel when AFTERIMAGE_LAUNCH_EMULATOR points to a compiled library.
import assert from 'node:assert/strict'
import {initPhysics} from '../../src/physics.js'
import {make} from '../../src/world.js'
import {previewLaunches,screenReason,screenScene,screenCandidates,checkPlan,findFirst} from '../../src/gpu-screen.js'
import {cases} from './cases.mjs'
import {connect} from './worker.mjs'

await initPhysics()
const none=new Map(),goal={actor:0,rules:[{kind:'travel',value:1}]}
const world=(...items)=>({name:'t',gravity:9.81,floor:true,items})
const ball=(x,o)=>make('Ball',[x,.5,0],{size:[1,1,1],...o})
assert.equal(screenReason(world(ball(0),make('Box',[3,1,0],{dynamic:false})),goal,none),null)
for(const [scene,text] of [[world(ball(0),make('Box',[3,1,0])),/only balls/],
  [world(...Array.from({length:9},(_,i)=>ball(2*i))),/eight/],
  [world(ball(0),make('Cylinder',[3,1,0],{dynamic:false})),/cylinder/],
  [{...world(ball(0),ball(2)),systems:{joints:[{}],fields:[],agents:[]}},/joints/]])assert.match(screenReason(scene,goal,none),text)
assert.match(screenReason(world(ball(0),make('Ramp',[3,1,0])),{actor:0,rules:[{kind:'on',target:1}]},none),/resting/)
const p={count:32,min:0,max:8,heading:0,spread:180,down:-2,up:6,seconds:2}
const {actions}=screenCandidates(world(ball(0),ball(3)),{actor:0,rules:[{kind:'hit',target:1}]},p,4096)
assert.equal(actions.length,4096)
assert.equal(new Set(actions.map(a=>a.vel.map(Math.fround).join())).size,4096)
assert(actions.every((a,i)=>a.id===i))

const link=connect()
// A 45° box face and a rotated mesh must bake to the pose the solver uses.
const tilted=screenScene(world(ball(0),make('Box',[3,1,2],{dynamic:false,rot:[0,0,45],size:[2,2,2]})),none)
const corners=new Float32Array(Uint8Array.from(atob(tilted.payload.vertices),c=>c.charCodeAt(0)).buffer)
assert(Math.abs(Math.max(...corners.filter((_,i)=>i%3===1))-1-Math.SQRT2)<1e-5)
let first,solved=0
for await(const c of cases(1)){
  const preview=await previewLaunches(c.world,c.goal,c.assets,c.p,undefined,link.send)
  assert.match(preview.device,/./)
  const likely=preview.rows.filter(r=>r.id&&r.score.pass)
  const {plan,previews}=checkPlan(c.world,c.goal,{...c.p,count:16},preview.rows)
  const rows=plan(0).map(c.check)
  rows.push(...plan(1,rows).map(c.check))
  assert.equal(rows.length,16)
  assert.equal(new Set(rows.map(r=>r.id)).size,16)
  assert.equal(plan(2,rows),null)
  solved+=rows.some(r=>r.id&&r.score.pass)
  assert(previews.size)
  // With no confirmed preview the second half becomes guided physics.
  const miss=rows.slice(0,9).map(r=>({...r,score:{...r.score,pass:false}}))
  const refined=checkPlan(c.world,c.goal,{...c.p,count:16},preview.rows)
  refined.plan(0)
  const next=refined.plan(1,miss)
  assert(next.length>0&&next.every(a=>a.id>8&&!refined.previews.has(a.id)))
  // Find one never exceeds the budget or repeats a launch, whichever method wins.
  for(const [reason,send] of [[null,link.send],['no GPU',null],[null,async()=>{throw Error('worker died')}]]){
    const batches=[]
    const one=await findFirst(c.world,c.goal,c.assets,{...c.p,count:16},{reason,send,check:async actions=>{
      batches.push(actions)
      const done=[]
      for(const a of actions){done.push(c.check(a));if(a.id&&done.at(-1).score.pass)break}
      return done
    }})
    assert(one.rows.length<=16&&one.rows[0].id===0)
    assert.equal(new Set(one.rows.map(r=>r.id)).size,one.rows.length)
    const wins=one.rows.filter(r=>r.id&&r.score.pass)
    assert(wins.length<=1&&(!wins.length||one.rows.at(-1)===wins[0]))
    if(!wins.length)assert.equal(one.rows.length,16)
    if(send!==link.send){
      assert.equal(one.previews,null)
      if(!wins.length)assert.match(one.reason,/no GPU|worker died/)
    }
    if(one.previews)for(const r of one.rows)if(one.previews.has(r.id))
      assert.deepEqual(r.vel,one.previews.get(r.id).vel)
  }
  console.log(c.name,preview.rows.length,'previews',likely.length,'promising',rows.filter(r=>r.id&&r.score.pass).length+'/15 verified',Math.round(preview.ms)+' ms')
  first??=[c,preview]
}
// One push request sits on its 1 m threshold and needs more than 16 checks.
assert(solved>=7,'Solved only '+solved+' of 8')
// Cancelling returns what ran and leaves the worker usable.
const abort=new AbortController(),{0:sample}=first
const partial=await findFirst(sample.world,{...sample.goal,rules:[{kind:'travel',value:1e4}]},sample.assets,{...sample.p,count:128},
  {signal:abort.signal,send:link.send,check:async a=>{abort.abort();return a.map(sample.check)}})
assert.equal(partial.rows.length,8)
assert.equal(partial.previews,null)
// Same request twice gives the same previews. Another scene makes the token stale.
const [c,before]=first
const again=await previewLaunches(c.world,c.goal,c.assets,c.p,undefined,link.send)
assert.deepEqual(again.rows.map(r=>[r.vel,r.hits]),before.rows.map(r=>[r.vel,r.hits]))
assert.equal((await link.send({op:'screen',scene:'gone'})).stale,true)
await assert.rejects(link.send({op:'nope'}),/Unknown/)
await assert.rejects(link.send({op:'register',scene:{...tilted.payload,balls:[]}}),/moving balls/)
await assert.rejects(previewLaunches(c.world,c.goal,c.assets,c.p,undefined,
  async b=>({...await link.send(b),...(b.op==='screen'?{verified:true}:{})})),/Invalid preview/)
link.close()

console.log('Preview support rules, geometry, shortlists, repeatability and stale scenes passed.')
