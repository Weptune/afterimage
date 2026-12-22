import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {cache,evidence,read,digest} from './panel.mjs'
const diagnosis=read(new URL('selection-diagnosis.json',evidence))
const input=read(new URL('selection-cases.json',cache))
assert.equal(input.archive,diagnosis.archive)
const report=read(new URL('selection-evaluation.json',evidence))
assert.equal(report.archive,digest(read(new URL('selection-timed.json',cache))))
const cases=input.cases.map(({t,seed,results,order},i)=>{
  const row=diagnosis.rows[i]
  assert.equal(t.key,row.key)
  assert.equal(seed,row.seed)
  function compact(item){
    const r=results[item.index]
    assert.equal(order[item.netRank-1],item.index)
    assert.equal(r.pass,item.pass)
    return {...item,path:r.path,target:r.targetPath}
  }
  return {key:t.key,heading:t.params.heading,start:t.start,seed,kind:t.kind,rescued:row.rescued,
    chosen:row.attempts.map(compact),wins:row.winners.map(compact)}
})
const data=JSON.stringify({cases,results:report.results,comparisons:report.comparisons,control:report.control,
  trials:report.trials,late:report.lateTrials}).replaceAll('<','\\u003c')
const html=readFileSync(new URL('selection_view.html',import.meta.url),'utf8')
writeFileSync(new URL('selection-results.html',evidence),html.replace('/*DATA*/{}',()=>data))
console.log('Built selector comparison and',cases.length,'replay inspections')
