import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { panel,checkPair } from './panel.mjs'
import { observation,plans,root } from './physics.mjs'
import { robustCases,validateRanking } from './evaluate.mjs'
import { compressed,winners } from './generate.mjs'

const read=name=>JSON.parse(readFileSync(new URL(name+'-summary.json',root)))
const lock=JSON.parse(readFileSync(new URL('panel.json',import.meta.url)))
const swap=read('swap'),delivery=read('delivery')
assert.deepEqual(read('all').map(r=>({...r,...swap.find(s=>s.id===r.id),...delivery.find(s=>s.id===r.id)})),lock)
assert.equal(new Set(plans.map(p=>JSON.stringify(p))).size,127)
assert.equal(plans.filter(p=>p.length<2).length,19)
assert.equal(compressed.length,63)
assert(plans.every(p=>p.length<2||p[0].tick<p[1].tick))
assert.throws(()=>validateRanking(Array(16).fill(0)))
assert.throws(()=>validateRanking(plans.map((_,i)=>i+1)))
assert.throws(()=>validateRanking([0]))
assert.throws(()=>checkPair(plans.map(()=>0),plans.map(()=>0)))
const fake=plans.map((_,i)=>i===99?130:0)
assert.throws(()=>checkPair(fake,fake))

for(const split of ['dev','test']){
  const group=await panel(split)
  for(const c of robustCases(group,split)){
    const obs=observation(c.mesh,c.bodies,c.goal)
    assert.deepEqual(Object.keys(obs),['state','goal','actions'])
    assert.deepEqual(Object.keys(obs.state),['mesh','bodies','gravity','floor','hz'])
    assert.deepEqual(Object.keys(obs.state.mesh),['vertices','indices','position','friction','bounce'])
    for(const b of obs.state.bodies){
      assert.deepEqual(Object.keys(b),['kind','pos','vel','size','mass','friction','bounce','rotation','angularVelocity','angularDamping'])
    }
    assert.deepEqual(Object.keys(obs.goal),c.goal?['event','body','atTick','center','radius']:['event','objects','byTick'])
    assert.deepEqual(obs.actions,{body:0,maxCommands:2,plans})
  }
  for(const [a,b] of group.geometry){
    assert.deepEqual(a.bodies,b.bodies)
    assert.notEqual(a.mesh.vertices,b.mesh.vertices)
  }
  assert(group.delivery.every(c=>winners(c.hits).length===1))
  assert.equal(new Set(group.delivery.map(c=>c.id)).size,lock.filter(s=>s.split===split).length)
  console.log(split,group.motion.length,'motion pairs,',group.geometry.length,'world pairs,',group.delivery.length,'deliveries verified')
}
