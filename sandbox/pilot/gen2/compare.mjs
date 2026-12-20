// Post-run only. This file never supplies observations to a predictor.
import {readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import assert from 'node:assert/strict'
import {score,mean} from '../diverse/metrics.mjs'
import {digest,random,roster} from '../diverse/protocol.mjs'

const docs=fileURLToPath(new URL('../../../docs/evidence/afterimage-gen2/',import.meta.url))
const dir=fileURLToPath(new URL('../../test-output/gen2-fresh/',import.meta.url))
process.env.DIVERSE_OUT=dir
const {dataset,predictions,publicInputs}=await import('../diverse/load.mjs')
const read=file=>readFileSync(file,'utf8')
const lock=JSON.parse(read(join(docs,'precommit.json')))
for(const [name,id] of Object.entries(lock.code)){
  assert.equal(digest(read(new URL('../../../'+name,import.meta.url)).replaceAll('\r\n','\n')),id)
}
const report=JSON.parse(read(join(docs,'fresh.json')))
const old=new Set()
for(const split of ['reference','dev','test','external']){
  for(const w of publicInputs(fileURLToPath(new URL('../../test-output/diverse-v1/'+split,import.meta.url))).values()){
    old.add(w.world.meshes)
  }
}
const previous=new Set([...old].map(digest))
const {inputs,rows,manifest}=dataset('test')
assert.equal(manifest.offset,lock.offset)
assert.equal(digest(manifest),report.manifest)
assert.equal(rows.length,roster('test',lock.count).length)
const models=Object.fromEntries(report.predictions.map(({name,hash})=>{
  const text=read(join(dir,name+'.jsonl'))
  assert.equal(digest(text),hash)
  return [name,predictions(text,inputs)]
}))
const outcome=rows.map(({ids,truth,checks,spec,geometry})=>{
  assert(!previous.has(geometry))
  assert.equal(geometry,digest(inputs.get(ids[0]).world.meshes))
  const twins=truth.map((paths,i)=>({paths:[paths],trajectory:inputs.get(ids[i]).calibration.trajectory}))
  const run=(name,keys)=>score(twins,checks,keys.map(id=>models[name].get(id)))
  const a=run('selected',ids),b=run('match',ids)
  return {source:spec.source,cell:spec.cell,fde:a.fde-b.fde,
          goal:!!checks.goal,both:a.both-b.both,selected:a.both,match:b.both,
          swapped:run('selected',ids.slice().reverse()).both}
})
function summarize(items){
  const bySource=Object.values(Object.groupBy(items,r=>r.source))
  const effect=cases=>[mean(cases.map(c=>c.fde)),mean(cases.filter(c=>c.goal).map(c=>c.both))]
  const rng=random('gen2/fresh/paired')
  const samples=Array.from({length:4000},()=>effect(bySource.flatMap(()=>bySource[Math.floor(rng()*bySource.length)])))
  function interval(i){
    const values=samples.map(row=>row[i]).filter(x=>x!==null).sort((a,b)=>a-b)
    return [.025,.975].map(p=>values[Math.floor(p*values.length)])
  }
  const goals=items.filter(r=>r.goal)
  return {worlds:bySource.length,lowerErrorWorlds:bySource.filter(s=>effect(s)[0]<0).length,
    goals:goals.length,selected:goals.filter(r=>r.selected).length,match:goals.filter(r=>r.match).length,
    selectedOnly:goals.filter(r=>r.both===1).length,matchOnly:goals.filter(r=>r.both===-1).length,
    swapped:goals.filter(r=>r.swapped).length,meanDifference:effect(items),fdeInterval:interval(0),bothInterval:interval(1)}
}
const result={all:summarize(outcome),byCell:Object.fromEntries(Object.entries(Object.groupBy(outcome,r=>r.cell)).map(([key,items])=>[key,summarize(items)]))}
for(const [s,a] of Object.entries(result.byCell)){
  assert.equal(a.goals,report.cells[s].planning)
  assert.equal(a.selected,Math.round(a.goals*report.cells[s].scores.selected.both))
  assert.equal(a.match,Math.round(a.goals*report.cells[s].scores.match.both))
}
console.log(result.all,result.byCell.both)
writeFileSync(join(docs,'paired.json'),JSON.stringify(result,null,2)+'\n')
