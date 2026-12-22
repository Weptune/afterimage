import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {cache,evidence,read,digest} from './panel.mjs'

const diversity=process.argv.includes('--diversity')
const generator=diversity||process.argv.includes('--generator')
const tag=diversity?'diversity':generator?'generator':'miss'
const result=read(new URL(tag+'-evaluation.json',evidence))
const raw=read(new URL(tag+'-evaluation.json',cache))
const training=read(new URL(tag+'-training.json',evidence))
assert.equal(result.audit.archive,digest(raw))
for(const r of training.runs)assert.equal(result.meta.status.weights[(diversity?'diversity-':generator?'launch-':'miss-')+r.seed],r.selected.weights)
const methods=result.meta.methods
const worlds=result.meta.worlds.map(w=>w[0])
const intervals=Object.fromEntries([['all',result],...Object.entries(result.panels)].map(
  ([id,part])=>[id,part.comparisons]))
const rows=raw.rows.flatMap((r,i)=>{
  const coverage=result.audit.coverage[i]
  assert.equal(coverage.key,r.key)
  return result.meta.seeds.map(seed=>{
    const trials=methods.map(method=>{
      const t=r.trials.find(t=>t.method===method&&t.seed===seed)
      return diversity?[!!t.replay,t.ms,t.stage==='refinement'?t.actions.length-18:null]:[!!t.replay,t.ms]
    })
    return {w:worlds.indexOf(r.id),g:r.kind,s:seed,hard:coverage.stage==='miss',
      available:coverage.passes>0,trials,...(generator?{key:r.key,counts:coverage.counts,
        spread:diversity&&coverage.spreads?Object.fromEntries(methods.slice(2).map(m=>[m,coverage.spreads[m+'-'+seed]])):undefined,
        action:r.trials.find(t=>t.method===tag&&t.seed===seed&&t.stage==='refinement')?.actions.at(-1)[0]}:{})}
  })
})
for(const [i,m] of methods.entries()){
  const times=rows.reduce((v,r)=>v+r.trials[i][1],0)
  const solved=rows.filter(r=>r.trials[i][0]).length
  assert.equal(solved,result.methods[m].solved)
  assert(Math.abs(1000*solved/times-result.methods[m].solvesPerSecond)<1e-8)
  if(diversity&&i>=2){
    const curve=[1,2,3,4,5].map(k=>rows.filter(r=>r.hard&&(r.trials[i][2]??6)<=k).length)
    assert.deepEqual(curve,result.coverage.methods[m].solvedByCheck)
  }
}
const template=readFileSync(new URL((generator?'generator':tag)+'_view.html',import.meta.url),'utf8')
const data=JSON.stringify({methods,worlds,rows,intervals,seeds:result.meta.seeds}).replaceAll('<','\\u003c')
writeFileSync(new URL(tag+'-results.html',evidence),template.replace('/*DATA*/{}',()=>data))
console.log('Built '+tag+'-results.html for',rows.length,'paired trials')
