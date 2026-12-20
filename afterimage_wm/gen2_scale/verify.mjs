// Cross-check the Python calculations with the unmodified benchmark scorer.
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import assert from 'node:assert/strict'
import {score,mean} from '../../sandbox/pilot/diverse/metrics.mjs'
import {digest} from '../../sandbox/pilot/diverse/protocol.mjs'
const root=fileURLToPath(new URL('../../',import.meta.url))
const docs=join(root,'docs/evidence/afterimage-gen2-scale')
const run=join(root,'runs/gen2-scale-v1')
const read=path=>readFileSync(path,'utf8')
const plan=JSON.parse(read(join(docs,'plan.json')))
const partial=process.argv.includes('--main')
const results=JSON.parse(read(partial?join(run,'main-results.json'):join(docs,'results.json')))
const dir=join(root,'sandbox/test-output',plan.reference)
process.env.DIVERSE_OUT=dir
const {inputs,rows,manifest}=(await import('../../sandbox/pilot/diverse/load.mjs')).dataset('test')
const {predictions}=await import('../../sandbox/pilot/diverse/load.mjs')
const earlier=JSON.parse(read(join(docs,'../afterimage-gen2-residual/results.json')))
assert.equal(digest(manifest),earlier.manifest)
const saved=read(join(run,partial?'selection-main.json':'selection.json'))
assert.equal(results.selectionHash,digest(saved))
const {labels,keys,learned}=JSON.parse(saved)
const index=new Map(keys.map((id,i)=>[id,i]))
const analytic=predictions(read(join(dir,'analytic.jsonl')),inputs)
const old=JSON.parse(read(join(root,'runs/gen2-oracle-v1/errors.json')))
for(const [col,name] of labels.entries()){
  if(!col)continue
  const small=name.startsWith('w128s')
  const file=small?'residual'+name.slice(5):name==='reducedRate'?'rate/w1792s3181':name
  const text=read(join(small?dir:run,file+'.jsonl'))
  const pred=predictions(text,inputs)
  for(const line of text.trim().split('\n')){
    const q=JSON.parse(line)
    const ade=small?old[file][q.id].ade:q.ade
    assert.equal(ade<old.analytic[q.id].ade,learned[index.get(q.id)][col])
  }
  const records=rows.map(({ids,truth,checks,spec})=>{
    const twins=truth.map((paths,j)=>({paths:[paths],trajectory:inputs.get(ids[j]).calibration.trajectory}))
    const run=(a,b)=>score(twins,checks,[a.get(ids[0]),b.get(ids[1])])
    const raw=run(pred,pred)
    const routed=run(...ids.map(id=>learned[index.get(id)][col]?pred:analytic))
    const oracle=checks.goal?Math.max(raw.both,run(analytic,analytic).both,run(analytic,pred).both,run(pred,analytic).both):0
    return {raw,routed,oracle,cell:spec.cell}
  })
  for(const [key,summary] of Object.entries({all:results.all,...results.cells})){
    const group=records.filter(r=>key==='all'||r.cell===key)
    const expected=summary.runs[name]
    for(const kind of ['raw','routed']){
      assert.equal(group.filter(r=>r[kind].both).length,expected[kind])
      assert(Math.abs(mean(group.map(r=>r[kind].fde))-expected[kind+'Fde'])<1.e-9)
    }
    assert.equal(group.filter(r=>r.oracle).length,expected.oracle)
  }
}
console.log('Verified every width and seed with the original benchmark scorer on',rows.length,'pairs.')

