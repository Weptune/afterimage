// Independent cross-check using the original benchmark's goal scoring.
import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import assert from 'node:assert/strict'
import {score} from '../../sandbox/pilot/diverse/metrics.mjs'
import {digest} from '../../sandbox/pilot/diverse/protocol.mjs'

const root=fileURLToPath(new URL('../../',import.meta.url))
const docs=join(root,'docs/evidence/afterimage-gen2-oracle')
const run=join(root,'runs/gen2-oracle-v1')
const read=path=>readFileSync(path,'utf8')
const plan=JSON.parse(read(join(docs,'plan.json')))
const results=JSON.parse(read(join(docs,'results.json')))
const dir=join(root,'sandbox/test-output',plan.source)
process.env.DIVERSE_OUT=dir
const {dataset,predictions}=await import('../../sandbox/pilot/diverse/load.mjs')
const {inputs,rows,manifest}=dataset('test')
const earlier=JSON.parse(read(join(docs,'../afterimage-gen2-residual/results.json')))
assert.equal(digest(manifest),earlier.manifest)
const saved=read(join(run,'decisions.json'))
assert.equal(results.decisionsHash,digest(saved))
const {ids,pools,choices}=JSON.parse(saved)
const index=new Map(ids.map((id,i)=>[id,i]))
const models=plan.models.map(name=>predictions(read(join(dir,name+'.jsonl')),inputs))
const records=rows.filter(r=>r.checks.goal).map(({ids,spec,checks,truth})=>{
  const twins=truth.map((paths,i)=>({paths:[paths],trajectory:inputs.get(ids[i]).calibration.trajectory}))
  const test=(a,b)=>score(twins,checks,[models[a].get(ids[0]),models[b].get(ids[1])]).both
  const wins=plan.models.map((_,i)=>plan.models.map((_,j)=>test(i,j)))
  const values={}
  for(const [key,pool] of Object.entries(pools)){
    const a={analytic:wins[0][0],sameModel:Math.max(...pool.map(i=>wins[i][i])),
      oracle:Math.max(...pool.flatMap(i=>pool.map(j=>wins[i][j])))}
    for(const [rule,decisions] of Object.entries(choices[key])){
      const [i,j]=ids.map(id=>pool[decisions[index.get(id)]])
      a[rule]=wins[i][j]
    }
    values[key]=a
  }
  return {cell:spec.cell,values}
})
for(const [k,summary] of Object.entries({all:results.all,...results.cells})){
  const subset=records.filter(r=>k==='all'||r.cell===k)
  assert.equal(subset.length,summary.goals)
  for(const [name,v] of Object.entries(summary.runs)){
    for(const metric of ['analytic','sameModel','oracle','replay','actor','late','margin']){
      assert.equal(subset.reduce((s,r)=>s+r.values[name][metric],0),v[metric].solved??v[metric])
    }
  }
}
console.log('Verified all 49 assignments for each of',records.length,'goals. All bounds and four fixed selectors agree.')
