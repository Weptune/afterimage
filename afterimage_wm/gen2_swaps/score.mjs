// Applies the frozen scorer to predictions. No target paths enter training or forecasting.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {join} from 'node:path'
import {ranking} from '../../sandbox/pilot/gen2-data/evaluate.mjs'
import {read,hash,signature} from '../../sandbox/pilot/gen2-data/build.mjs'
import {score,mean} from '../../sandbox/pilot/diverse/metrics.mjs'
import {dist,digest} from '../../sandbox/pilot/diverse/protocol.mjs'

const doc='docs/evidence/afterimage-gen2-swaps',run='runs/gen2-swaps-v1'
const plan=read(join(doc,'plan.json')),panel=read(join(doc,'panel.json'))
const partial=process.argv.includes('--partial'),repeat=process.argv.includes('--repeat')
const seed=repeat?plan.replicate:plan.seed
const laws=repeat?read(join(doc,'repeat.json')).laws:[plan.control,...plan.candidates]
const bytes=(name,h)=>{
  const data=readFileSync(join(run,name))
  assert.equal(hash(data),h)
  return gunzipSync(data).toString()
}
assert.equal(panel.signature,signature())
assert.equal(panel.code,hash(readFileSync('afterimage_wm/gen2_swaps/prepare.mjs')))
const inputs=JSON.parse(bytes('public.gz',panel.inputs))
const answers=JSON.parse(bytes('private.gz',panel.answers))
assert.equal(answers.length,80)
const q=new Map(inputs.requests.map(({id,...x})=>{
  assert.equal(digest(x),id)
  assert.equal(digest(inputs.worlds[x.world]),x.world)
  return [id,x]
}))
assert.deepEqual(answers.flatMap(r=>r.ids).sort(),[...q.keys()].sort())
const ranks=answers.map(r=>ranking(r.truth,r.checks))
for(const a of answers){
  const [x,y]=a.ids.map(id=>q.get(id))
  assert.equal(x.world,y.world)
  assert.deepEqual(x.actions,y.actions)
  assert.deepEqual(x.calibration.plan,y.calibration.plan)
}
function load(name){
  const info=read(join(run,name+'.meta.json'))
  assert.equal(info.code,hash(readFileSync('afterimage_wm/gen2_factorial/forecast.py')))
  const rows=bytes(name+'.forecast.gz',info.sha).trim().split('\n').map(x=>JSON.parse(x))
  assert.deepEqual(rows.map(r=>r.id).sort(),[...q.keys()].sort())
  assert(rows.every(r=>r.ade>=0&&Number.isFinite(r.ade)))
  return new Map(rows.map(r=>[r.id,r]))
}
const analytic=load('analytic')
function evaluate(map){
  return answers.map(({index,primary,family,cell,checks,truth,ids},j)=>{
    const twins=ids.map((id,i)=>({trajectory:q.get(id).calibration.trajectory,paths:[truth[i]]}))
    const rows=ids.map(id=>map.get(id))
    const pred=rows.map(r=>r.paths)
    const metrics=score(twins,checks,pred)
    const rank=ranks[j]
    const nearest=rank?Number(pred.every((paths,i)=>{
      const ds=paths.map(p=>dist(p.at(-1)[0],rank.center))
      return ds.indexOf(Math.min(...ds))===rank.winners[i]
    })):null
    return {index,primary,family,cell,...metrics,nearest,chosen:rows.filter(r=>r!==analytic.get(r.id)).length,
      replay:mean(rows.map(r=>r.ade)),internal:rows.map(x=>x.choice)}
  })
}
const rows=[],orders=new Set(),weights=new Set(),initials=new Set()
for(const law of laws)for(const width of plan.widths){
  const name='s'+seed+'_'+law+'_w'+width+'r1'
  if(partial&&!existsSync(join(run,name+'.meta.json')))continue
  const r=read(join(doc,name+'.json'))
  assert.deepEqual([r.name,r.width,r.seed,r.passes,r.history.at(-1).step],[name,width,seed,1,plan.steps])
  for(const [file,h] of Object.entries(r.hashes))assert.equal(hash(readFileSync(file)),h,file)
  assert.equal(hash(readFileSync(join(run,name+'.gz'))),r.programs)
  if(!repeat&&law===plan.control){
    const old=read('docs/evidence/afterimage-gen2-factorial/d6p0w'+width+'r1.json')
    assert.equal(r.weights,old.weights)
    assert.equal(r.order,old.order)
  }
  orders.add(r.order)
  initials.add(digest(r.initial))
  weights.add(r.weights)
  const residual=load(name)
  const hybrid=new Map([...q.keys()].map(k=>[k,residual.get(k).ade<analytic.get(k).ade?residual.get(k):analytic.get(k)]))
  rows.push({law,width,seed,name,residual:evaluate(residual),hybrid:evaluate(hybrid)})
}
if(rows.length){
  assert.equal(orders.size,1)
  assert.equal(initials.size,1)
  assert.equal(weights.size,rows.length)
}
console.log(seed,rows.length,'models verified')
const out={seed,analytic:evaluate(analytic),rows}
writeFileSync(join(run,(partial?'interim':'scores')+seed+'.json'),JSON.stringify(out)+'\n')
for(const m of rows.slice(-4)){
  const b=m.hybrid.filter(x=>x.index>=10&&x.primary==='bungee')
  const g=m.hybrid.filter(x=>x.index>=10&&x.primary==='magnet')
  console.log(m.name,'bungee FDE',mean(b.map(x=>x.fde)).toFixed(4),'magnet FDE',mean(g.map(x=>x.fde)).toFixed(4),
    'strict',g.filter(x=>x.both).length)
}
