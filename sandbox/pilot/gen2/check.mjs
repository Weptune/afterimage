import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {initPhysics} from '../../src/physics.js'
import {publicInputs,out,predictions} from '../diverse/load.mjs'
import {experiment} from '../diverse/engine.mjs'
import {digest,validatePaths} from '../diverse/protocol.mjs'
import {restore,compile} from './solver.mjs'

await initPhysics()
const panels={}
let total=0
for(const split of ['dev','reference','test','external']){
  const inputs=publicInputs(join(out,split))
  const seen=new Set()
  const ref=split==='test'?predictions(readFileSync(join(out,'nominal.jsonl'),'utf8'),inputs):null
  const panel=panels[split]={worlds:0,branches:0,methods:{},multirate:0,interventions:0}
  for(const [id,q] of inputs){
    const w=q.world
    if(seen.has(w))continue
    seen.add(w)
    const arena=restore(w)
    assert.equal(digest(arena.world),digest(w))
    const n=w.bodies.filter(o=>o.dynamic).length
    const nominal=compile(arena)
    const reference=experiment(arena,'gravity',w.gravity)
    const paths=q.actions.map(a=>nominal(a))
    validatePaths(paths,n)
    assert.deepEqual(paths,ref?ref.get(id):q.actions.map(a=>reference(a,120)))
    assert.deepEqual(nominal(q.calibration.plan),reference(q.calibration.plan,120))
    assert.deepEqual(nominal(q.actions[0]),paths[0])
    const second=q.actions.at(-1)
    for(const [law,k] of [['gravity',6.45],['mass',1.31],['bounce',.7],['friction',.2],['wind',1.3]]){
      const program={gravity:w.gravity,rules:w.bodies.filter(o=>o.dynamic).map(o=>({
        mass:o.mass,friction:o.friction,bounce:o.bounce,bias:Array(6).fill(0),
        left:Array.from({length:16},()=>Array(14).fill(0)),right:Array.from({length:6},()=>Array(16).fill(0))
      }))}
      if(law==='gravity')program.gravity=k
      else if(law==='wind')program.rules[0].bias[2]=k
      else program.rules[0][law]=k
      assert.deepEqual(compile(arena,program)(second),experiment(arena,law,k)(second,120))
      panel.interventions++
    }
    assert.deepEqual(nominal(second.map(c=>({tick:c.frame*10,impulse:c.impulse}))),paths.at(-1))
    for(const hz of [240,480]){
      assert.deepEqual(nominal(second,{hz}),reference(second,hz))
      panel.multirate++
    }
    assert.throws(()=>nominal([{tick:1.2,impulse:[0,0,0]}]))
    assert.deepEqual(nominal([{tick:59,impulse:[1,0,0]}]).slice(0,5),nominal([]).slice(0,5))
    assert.notDeepEqual(nominal([{tick:59,impulse:[1,0,0]}])[5],nominal([])[5])
    for(const b of w.bodies)panel.methods[b.kind]=(panel.methods[b.kind]??0)+1
    for(const list of Object.values(w.systems))for(const o of list)panel.methods[o.type]=(panel.methods[o.type]??0)+1
    panel.branches+=paths.length
    panel.worlds++
    total+=paths.length
  }
  console.log(split,panel.worlds,'public worlds,',panel.branches,'nominal branches matched')
}
const stress=publicInputs(join(out,'stress'))
assert.throws(()=>restore(stress.values().next().value.world),/rigid/)
writeFileSync(new URL('../../../docs/evidence/afterimage-gen2/parity.json',import.meta.url),JSON.stringify({panels,total},null,2)+'\n')
