// Offline scoring. All systems must cover the same public IDs, including
// settings with no reachable shared goal. No model selection on the answers.
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {join} from 'node:path'
import assert from 'node:assert/strict'
import {root,hash,read,signature} from '../../sandbox/pilot/gen2-data/build.mjs'
import {load,ranking} from '../../sandbox/pilot/gen2-data/evaluate.mjs'
import {heldOut,digest} from '../../sandbox/pilot/gen2-data/design.mjs'
import {dist} from '../../sandbox/pilot/diverse/protocol.mjs'
import {score,mean} from '../../sandbox/pilot/diverse/metrics.mjs'

const run='runs/gen2-factorial-v1',doc='docs/evidence/afterimage-gen2-factorial'
const partial=process.argv.includes('--partial')
const plan=read(join(doc,'plan.json')),panel=read(join(doc,'requests.json'))
const dir=join(root,'pilot/shared'),manifest=read(join(dir,'manifest.json'))
assert.equal(manifest.config.code,signature())
assert.equal(digest(manifest),panel.manifest)
const block=manifest.blocks['b0-r0']
const cases=load(dir,block,'private/b0-r0.answers.gz').filter(r=>heldOut.includes(r.primary))
const obs=new Map(load(dir,block,'public/b0-r0.requests.gz').map(r=>[r.id,r.calibration.trajectory]))
assert.deepEqual(cases.flatMap(r=>r.ids).sort(),panel.ids)
function forecasts(name){
  const bytes=readFileSync(join(run,name+'.forecast.gz'))
  const meta=read(join(run,name+'.meta.json'))
  assert.equal(meta.sha,hash(bytes))
  assert.equal(meta.code,hash(readFileSync('afterimage_wm/gen2_factorial/forecast.py')))
  const rows=gunzipSync(bytes).toString().trim().split('\n').map(x=>JSON.parse(x))
  assert.deepEqual(rows.map(r=>r.id).sort(),panel.ids)
  assert(rows.every(r=>Number.isFinite(r.ade)&&r.ade>=0))
  return new Map(rows.map(r=>[r.id,r]))
}
const base=forecasts('analytic')
function evaluate(map){
  return cases.map(({ids,source,family,primary,cell,checks,truth})=>{
    const twins=ids.map((id,i)=>({trajectory:obs.get(id),paths:[truth[i]]}))
    const rows=ids.map(id=>map.get(id))
    const pred=rows.map(row=>row.paths)
    const result=score(twins,checks,pred)
    const rank=ranking(truth,checks)
    const nearest=rank?Number(pred.every((paths,i)=>{
      const ds=paths.map(path=>dist(path.at(-1)[0],rank.center))
      return ds.indexOf(Math.min(...ds))===rank.winners[i]
    })):null
    return {source,family,law:primary,cell,...result,nearest,choices:rows.map(x=>x.choice),adeDemo:mean(rows.map(x=>x.ade))}
  })
}
const analytic=evaluate(base)
const old=read('docs/evidence/afterimage-gen2-data/pilot.json')
for(const cell of ['both','new-law']){
  const subset=analytic.filter(r=>r.cell===cell)
  const total=subset.reduce((s,r)=>s+(r.both??0),0)
  assert.equal(total,old.cells[cell].solved)
  assert(Math.abs(mean(subset.map(r=>r.fde))-old.cells[cell].metrics.fde)<1e-5)
}
let results=[]
const orders=new Map(),initials=new Map()
for(const [d,p] of plan.banks)for(const width of plan.widths)for(const passes of plan.passes){
  const name='d'+d+'p'+p+'w'+width+'r'+passes
  if(partial&&!existsSync(join(run,name+'.meta.json')))continue
  const report=read(join(doc,name+'.json'))
  assert.deepEqual([report.name,report.width,report.passes,report.seed],[name,width,passes,plan.seed])
  assert.equal(report.history.at(-1).step,plan.updates)
  assert.equal(report.programs,hash(readFileSync(join(run,name+'.gz'))))
  for(const [file,h] of Object.entries(report.hashes))assert.equal(hash(readFileSync(file)),h,file)
  if(orders.has(passes))assert.equal(orders.get(passes),report.order)
  orders.set(passes,report.order)
  if(initials.has(report.bank))assert.deepEqual(initials.get(report.bank),report.initial)
  initials.set(report.bank,report.initial)
  const residual=forecasts(name)
  const hybrid=new Map(panel.ids.map(k=>[k,residual.get(k).ade<base.get(k).ade?residual.get(k):base.get(k)]))
  const selected=panel.ids.filter(k=>hybrid.get(k)===residual.get(k)).length
  results.push({name,d,p,width,passes,selected,initial:report.initial,valid:report.valid,
    parameters:report.parameters,peakMiB:report.peakMiB,seconds:report.history.at(-1).seconds,
    residual:evaluate(residual),hybrid:evaluate(hybrid)})
}
const counts=rs=>rs.filter(x=>x.both).length
console.table(results.map(r=>({name:r.name,chosen:r.selected,residual:counts(r.residual),hybrid:counts(r.hybrid),
    both:counts(r.hybrid.filter(q=>q.cell==='both')),fde:mean(r.hybrid.map(q=>q.fde)).toFixed(3)})))
if(!partial)assert.equal(results.length,40)
writeFileSync(join(run,partial?'interim.json':'scores.json'),JSON.stringify({analytic,results})+'\n')
