// Scoring is intentionally separated from generation. Never imported by inference.
import {readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {score,mean} from '../diverse/metrics.mjs'
import {dist,digest,random,roster,worlds,laws} from '../diverse/protocol.mjs'

const root=fileURLToPath(new URL('../../../',import.meta.url))
const docs=join(root,'docs/evidence/afterimage-gen2-residual')
const dir=join(root,'sandbox/test-output/gen2-residual-v1')
const run=join(root,'runs/gen2-residual-v1')
process.env.DIVERSE_OUT=dir
const {dataset,predictions,parseLines}=await import('../diverse/load.mjs')
const read=file=>readFileSync(file,'utf8')
const json=file=>JSON.parse(read(file))
const fileHash=file=>createHash('sha256').update(readFileSync(file)).digest('hex')
const plan=json(join(docs,'plan.json'))
const training=json(join(docs,'training.json'))
const timing=json(join(docs,'timing.json'))
assert.deepEqual(training.plan,plan)
assert.deepEqual(training.weights,timing.weights)
for(const [file,hash] of Object.entries(training.hashes))assert.equal(fileHash(join(root,file.replaceAll('\\','/'))),hash,file)
for(const [name,hash] of Object.entries(training.weights))assert.equal(fileHash(join(run,name+'.pt')),hash,name)
assert.equal(timing.code,fileHash(join(root,'afterimage_wm/gen2_residual/evaluate.py')))
for(const [name,h] of Object.entries(json(join(docs,'../afterimage-gen2/precommit.json')).code)){
  assert.equal(digest(read(join(root,name)).replaceAll('\r\n','\n')),h,name)
}
const used=new Set()
for(const s of ['train','valid']){
  const lines=parseLines(read(join(run,'..',plan.source,s+'.jsonl')))
  const targets=parseLines(read(join(run,s+'.jsonl')))
  assert.equal(lines.length,plan[s])
  assert.equal(lines.length,targets.length)
  for(const [i,r] of lines.entries()){
    assert(!used.has(r.geometry))
    assert.equal(r.geometry,digest(r.world.meshes))
    assert.equal(targets[i].geometry,r.geometry)
    used.add(r.geometry)
    assert(worlds.base.includes(r.family))
    assert.deepEqual(r.clips.map(c=>c.law),laws.base.flatMap(name=>[name,name]))
  }
}
for(const panel of ['diverse-v1/reference','diverse-v1/dev','diverse-v1/test','diverse-v1/external','gen2-fresh/test','gen2-pilot-v1/test']){
  for(const w of Object.values(json(join(dir,'..',panel,'worlds.json'))))used.add(digest(w.meshes))
}
const {inputs,rows,manifest}=dataset('test')
const specs=roster('test',plan.testCount)
assert(manifest.offset>=plan.testOffset&&(manifest.offset-plan.testOffset)%plan.testCount===0)
for(let start=plan.testOffset;start<manifest.offset;start+=plan.testCount){
  assert(read(join(run,'panel-'+start+'.log')).includes('Duplicate visible query'))
}
for(const s of specs){
  s.seed+=manifest.offset
  s.source=['test',s.family,s.seed].join('/')
}
const sign=items=>items.map(s=>[s.source,s.cell,s.law].join('/')).sort()
assert.deepEqual(sign(rows.map(r=>r.spec)),sign(specs))
for(const {geometry,ids} of rows){
  assert(!used.has(geometry))
  assert.equal(geometry,digest(inputs.get(ids[0]).world.meshes))
}
assert.equal(new Set(rows.map(r=>r.geometry)).size,manifest.instances)
for(const [k,h] of Object.entries(timing.publicHashes))assert.equal(manifest.files[k],h)
const runs={analytic:['analytic'],residual:plan.seeds.map(s=>'residual'+s),counterfactual:plan.seeds.map(s=>'counterfactual'+s)}
assert.deepEqual(Object.values(runs).flat().sort(),[...timing.arms].sort())
const records=rows.map(({spec,checks})=>({...spec,goal:!!checks.goal,scores:{}}))
for(const name of timing.arms){
  const text=read(join(dir,name+'.jsonl'))
  assert.equal(digest(text),timing.hashes[name])
  const pred=predictions(text,inputs)
  for(const [i,{ids,truth,checks}] of rows.entries()){
    const twins=truth.map((paths,j)=>({paths:[paths],trajectory:inputs.get(ids[j]).calibration.trajectory}))
    const paths=ids.map(id=>pred.get(id))
    const metrics=score(twins,checks,paths)
    if(checks.goal){
      const {center,wins}=checks.goal
      const order=paths.map(actions=>actions.map((path,a)=>({a,d:dist(path.at(-1)[0],center)})).sort((a,b)=>a.d-b.d).map(x=>x.a))
      const ranks=order.map((a,j)=>a.findIndex(k=>wins[j].includes(k))+1)
      assert(ranks.every(v=>v>0))
      assert.equal(Number(Math.max(...ranks)===1),metrics.both)
      assert.equal(ranks.filter(r=>r===1).length/2,metrics.top1)
      metrics.top2=Number(Math.max(...ranks)<=2)
      metrics.same=Number(order[0][0]===order[1][0])
      metrics.swap=score(twins,checks,[paths[1],paths[0]]).both
    }else metrics.swap=metrics.same=metrics.top2=null
    records[i].scores[name]=metrics
  }
}
const keys=Object.keys(records[0].scores.analytic)
const map=(items,fn)=>Object.fromEntries(items.map(k=>[k,fn(k)]))
const avg=(a,fn)=>mean(a.map(fn).filter(v=>v!=null))
const group=(data,key,fn)=>Object.fromEntries(Object.entries(Object.groupBy(data,r=>r[key])).map(([k,v])=>[k,fn(v)]))
const sum=a=>a.reduce((x,y)=>x+y,0)
for(const row of records){
  row.arms=map(plan.arms,arm=>map(keys,key=>avg(runs[arm],n=>row.scores[n][key])))
}
function paired(items,a,b){
  const groups=Object.values(Object.groupBy(items,r=>r.source))
  const d=(r,key)=>r.arms[a][key]-r.arms[b][key]
  const clusters=groups.map(g=>[g.length,sum(g.map(r=>d(r,'fde'))),g.filter(r=>r.goal).length,
    sum(g.filter(r=>r.goal).map(r=>d(r,'both')))])
  const rng=random('residual-paired-2026')
  const fdes=[],wins=[]
  for(let t=0;t<5000;t++){
    let n=0,fde=0,count=0,delta=0
    for(let k=0;k<groups.length;k++){
      const c=clusters[Math.floor(rng()*clusters.length)]
      n+=c[0];fde+=c[1];count+=c[2];delta+=c[3]
    }
    fdes.push(fde/n)
    if(count)wins.push(delta/count)
  }
  function interval(values){
    values.sort((a,b)=>a-b)
    return [.025,.975].map(p=>values[Math.floor(p*values.length)]??null)
  }
  const goals=items.filter(r=>r.goal)
  const discordance=plan.seeds.map((_,i)=>{
    const diffs=goals.map(r=>r.scores[runs[a][i]??'analytic'].both-r.scores[runs[b][i]??'analytic'].both)
    return {gains:diffs.filter(d=>d>0).length,losses:diffs.filter(d=>d<0).length}
  })
  return {fde:avg(items,r=>d(r,'fde')),fde95:interval(fdes),both:avg(goals,r=>d(r,'both')),both95:interval(wins),
          discordance,worldsUp:clusters.filter(c=>c[3]>1.e-8).length,worldsDown:clusters.filter(c=>c[3]<-1.e-8).length}
}
function summarize(items,bootstrap=false){
  const goals=items.filter(r=>r.goal).length
  function calc(field,k){
    const metrics=map(keys,key=>avg(items,r=>r[field][k][key]))
    return {...metrics,solved:goals?metrics.both*goals:null}
  }
  return {pairs:items.length,goals,worlds:new Set(items.map(r=>r.source)).size,
    runs:map(timing.arms,k=>calc('scores',k)),arms:map(plan.arms,k=>calc('arms',k)),
    ...(bootstrap?{residualVsAnalytic:paired(items,'residual','analytic'),
      cfVsAnalytic:paired(items,'counterfactual','analytic'),cfVsResidual:paired(items,'counterfactual','residual')}:{})}
}
const result={manifest:digest(manifest),offset:manifest.offset,forecasts:manifest.forecasts,
  all:summarize(records,true),cells:group(records,'cell',rows=>summarize(rows,true)),
  laws:group(records,'law',summarize),families:group(records,'family',summarize),
  bothByLaw:group(records.filter(r=>r.cell==='both'),'law',summarize)}
writeFileSync(join(docs,'results.json'),JSON.stringify(result,null,2)+'\n')
writeFileSync(join(run,'pairScores.jsonl'),records.map(r=>JSON.stringify(r)+'\n').join(''))
console.log('Frozen panel verified. Both unseen',result.cells.both.goals,'goals')
console.table(Object.entries(result.cells.both.runs).map(([name,r])=>({name,solved:r.solved,fde:r.fde,top1:r.top1,same:r.same})))
