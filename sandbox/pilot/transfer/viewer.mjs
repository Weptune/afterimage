// Self-contained offline view of the audited matrix. No engine or assets required.
import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {cache,evidence,read} from './panel.mjs'

const raw=readFileSync(new URL('evaluation.json',cache))
const report=read(new URL('evaluation.json',evidence))
const probes=read(new URL('probes.json',evidence))
assert.equal(probes.archive,report.audit.archive)
assert.equal(report.audit.archive,createHash('sha256').update(raw).digest('hex'))
const data=JSON.parse(raw)
const methods=['initial','mujoco','rapier','mixed','uniform','guided']
const blocks={}
for(const [key,section] of Object.entries(report.blocks)){
  const rows=data.rows.filter(r=>r.split+'-'+r.arm===key)
  const audit=probes.blocks[key]
  assert.equal(audit.requests,rows.length)
  assert.equal(audit.probeSolved,Object.keys(audit.firstProbeByRequest).length)
  blocks[key]={source:section.otherSource,interval:section.comparisons[section.otherSource+'-initial'].interval95[0],
    rows:rows.flatMap(row=>[12071,22147,33113].map(seed=>{
      const values=methods.map(m=>{
        const trial=row.trials.find(t=>t.method===m&&t.seed===seed)
        return [trial.first,Math.round(trial.ms*1000)]
      })
      return [row.id,row.kind,seed,...values,Object.hasOwn(audit.firstProbeByRequest,row.key)]
    }))}
  for(const [i,m] of methods.entries()){
    assert.equal(blocks[key].rows.filter(x=>x[3+i][0]).length,section.methods[m].solved)
    if(m!=='guided'){
      assert.equal(section.methods[m].solved,audit.methods[m].original)
      assert.equal(blocks[key].rows.filter(x=>x[3+i][0]||x.at(-1)).length,audit.methods[m].union)
    }
  }
}
const template=readFileSync(new URL('viewer.html',import.meta.url),'utf8')
writeFileSync(new URL('results.html',evidence),template.replace('/*DATA*/{}',JSON.stringify(blocks).replaceAll('<','\\u003c')))
console.log('Built offline results for',report.audit.trials,'paired searches')
