// Replay saved model shortlists through the unmodified Delivery v2 evaluator.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import R from '@dimforge/rapier3d-compat'
import {sources,hash} from './physics.mjs'
import {evaluate,validate} from './delivery-v2/evaluate.mjs'
import {startsFor} from './delivery-v2/dataset.mjs'

const base=new URL('../../../',import.meta.url)
const read=name=>JSON.parse(readFileSync(new URL(name,base)))
const response=process.argv.includes('--response')
const path=response?'runs/mesh-response-v1/':'runs/mesh-width-pilot-v1/'
const report=read(response?'docs/evidence/afterimage-mesh-response/results.json':'docs/evidence/afterimage-mesh-training/results.json')
await R.init()
const starts={}
for(const source of sources)starts[source.id]=await startsFor(source)
const key=(bodies,center)=>hash(JSON.stringify([bodies,center]))
for(const [width,result] of Object.entries(report.models)){
  for(const split of ['dev','test']){
    const rows=read(path+width+'-'+split+'-rank.json')
    const table=new Map()
    for(const {id,j,center,top64} of rows){
      validate(top64)
      table.set(key(starts[id][j].bodies,center),top64)
    }
    const reference=await evaluate(({state,goal})=>table.get(key(state.bodies,goal.center)),split)
    const scores=result[split].planning
    assert.equal(reference.cases,table.size)
    assert.equal(reference.cases,scores.cases)
    assert.equal(reference.pairs,scores.pairs)
    for(const k of [1,7,16,64]){
      const {expandedOnly,...values}=reference[k]
      assert.deepEqual(values,scores[k])
    }
    console.log(width,split,reference.cases,'goals verified at all four budgets')
  }
}
