// Post-inference only. Verify the panel and pair the scores by physical layout.
import {readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import assert from 'node:assert/strict'
import {score,mean} from '../diverse/metrics.mjs'
import {digest,random,roster,worlds,laws,dist} from '../diverse/protocol.mjs'

const root=fileURLToPath(new URL('../../../',import.meta.url))
const docs=join(root,'docs/evidence/afterimage-gen2-pilot')
const dir=join(root,'sandbox/test-output/gen2-pilot-v1')
process.env.DIVERSE_OUT=dir
const {dataset,predictions,parseLines}=await import('../diverse/load.mjs')
const read=file=>readFileSync(file,'utf8')
const json=file=>JSON.parse(read(file))
const plan=json(join(docs,'plan.json'))
const training=json(join(docs,'training.json'))
const lock=json(join(docs,'../afterimage-gen2/precommit.json'))
assert.deepEqual(training.plan,plan)
for(const [name,id] of Object.entries(lock.code)){
  assert.equal(digest(read(join(root,name)).replaceAll('\r\n','\n')),id,name)
}
for(const [name,id] of Object.entries(training.hashes))assert.equal(digest(read(join(root,name))),id,name)
const used=new Set()
for(const s of ['train','valid']){
  for(const r of parseLines(read(join(root,'runs/gen2-pilot-v1',s+'.jsonl')))){
    assert(!used.has(r.geometry))
    assert.equal(r.geometry,digest(r.world.meshes))
    used.add(r.geometry)
    assert(worlds.base.includes(r.family))
    assert.deepEqual(r.clips.map(c=>c.law),laws.base.flatMap(name=>[name,name]))
  }
}
for(const panel of ['diverse-v1/reference','diverse-v1/dev','diverse-v1/test','diverse-v1/external','gen2-fresh/test']){
  for(const w of Object.values(json(join(dir,'..',panel,'worlds.json'))))used.add(digest(w.meshes))
}
const {inputs,rows,manifest}=dataset('test')
const specs=roster('test',plan.testInstancesPerFamily)
assert.equal(manifest.offset,plan.testOffset+plan.testInstancesPerFamily)
for(const s of specs){
  s.seed+=manifest.offset
  s.source=['test',s.family,s.seed].join('/')
}
const signature=items=>items.map(s=>[s.source,s.cell,s.law].join('/')).sort()
assert.deepEqual(signature(rows.map(r=>r.spec)),signature(specs))
for(const {geometry,ids} of rows){
  assert(!used.has(geometry))
  assert.equal(geometry,digest(inputs.get(ids[0]).world.meshes))
}
assert.equal(new Set(rows.map(r=>r.geometry)).size,manifest.instances)
console.log('Verified frozen code, train/valid/test separation and fresh panel')
if(process.argv.includes('--check-only'))process.exit(0)
const report=json(join(docs,'results.json'))
const timing=json(join(docs,'timing.json'))
assert.equal(timing.weights,training.weights)
assert.equal(digest(manifest),report.manifest)
for(const [k,h] of Object.entries(timing.publicHashes))assert.equal(manifest.files[k],h)
const models=Object.fromEntries(report.predictions.map(({name,hash})=>{
  const text=read(join(dir,name+'.jsonl'))
  assert.equal(digest(text),hash)
  assert.equal(hash,timing.hashes[name])
  return [name,predictions(text,inputs)]
}))
const names=Object.keys(models)
const traces=json(join(dir,'times.json'))
assert.equal(traces.length,inputs.size*names.length)
const durations=new Map(traces.map(([id,method,,ms])=>[id+method,ms]))
assert.equal(durations.size,traces.length)
const choices=Object.fromEntries(names.map(name=>[name,new Map(
  traces.filter(t=>t[1]===name).map(([key,,choice])=>[key,choice]))]))
const outcome=rows.map(({ids,truth,checks,spec})=>{
  const twins=truth.map((paths,i)=>({paths:[paths],trajectory:inputs.get(ids[i]).calibration.trajectory}))
  const scores={}
  for(const name of names){
    const run=keys=>score(twins,checks,keys.map(id=>models[name].get(id)))
    const swapped=run(ids.slice().reverse())
    // Exploratory diagnostic only. The goal and simulator wins never enter inference.
    const first=[]
    const ranks=checks.goal?ids.map((id,side)=>{
      const {center,wins}=checks.goal
      const order=models[name].get(id).map((path,i)=>({i,d:dist(path.at(-1)[0],center)})).sort((a,b)=>a.d-b.d)
      first.push(order[0].i)
      return 1+order.findIndex(({i})=>wins[side].includes(i))
    }):[]
    const original=run(ids)
    if(checks.goal){
      assert.equal(Number(ranks.every(r=>r===1)),original.both)
      assert.equal(ranks.filter(r=>r===1).length/2,original.top1)
    }
    scores[name]={...original,ranks,sameAction:checks.goal?Number(first[0]===first[1]):null,
      swapped:swapped.both,swappedFde:swapped.fde,
      picks:ids.map(id=>choices[name].get(id)),ms:ids.map(id=>durations.get(id+name))}
  }
  return {...spec,goal:!!checks.goal,scores}
})
const sum=a=>a.reduce((a,b)=>a+b,0)
const mapGroups=(items,key,fn)=>Object.fromEntries(Object.entries(Object.groupBy(items,r=>r[key])).map(([k,group])=>[k,fn(group)]))
function paired(items,a,b){
  const delta=(r,field)=>r.scores[a][field]-r.scores[b][field]
  const groups=Object.values(Object.groupBy(items,r=>r.source)).map(group=>({
    n:group.length,goals:group.filter(r=>r.goal).length,
    fde:sum(group.map(r=>delta(r,'fde'))),both:sum(group.filter(r=>r.goal).map(r=>delta(r,'both')))
  }))
  const rng=random('v2-pilot/paired/3181')
  const error=[],success=[]
  for(let i=0;i<4000;i++){
    let n=0,goals=0,fde=0,both=0
    for(let j=0;j<groups.length;j++){
      const g=groups[Math.floor(rng()*groups.length)]
      n+=g.n;goals+=g.goals;fde+=g.fde;both+=g.both
    }
    error.push(fde/n)
    if(goals)success.push(both/goals)
  }
  function interval(values){
    values.sort((a,b)=>a-b)
    return [.025,.975].map(p=>values[Math.floor(p*values.length)]??null)
  }
  const goals=items.filter(r=>r.goal)
  return {learnedOnly:goals.filter(r=>delta(r,'both')===1).length,baselineOnly:goals.filter(r=>delta(r,'both')===-1).length,
    lowerErrorWorlds:groups.filter(g=>g.fde<0).length,
    fde:mean(items.map(r=>delta(r,'fde'))),fde95:interval(error),
    both:mean(goals.map(r=>delta(r,'both'))),both95:interval(success)}
}
function summarize(items){
  const goals=items.filter(r=>r.goal)
  const scores=Object.fromEntries(names.map(name=>{
    const get=key=>items.map(r=>r.scores[name][key]).filter(v=>v!==null)
    const picks=get('picks').flat()
    const ms=get('ms').flat().sort((a,b)=>a-b)
    const ranks=goals.map(g=>g.scores[name].ranks)
    assert(ms.every(x=>Number.isFinite(x)&&x>0))
    assert(picks.every(Boolean))
    return [name,{fde:mean(get('fde')),both:sum(get('both')),swapped:sum(get('swapped')),swappedFde:mean(get('swappedFde')),
      meanMs:mean(ms),medianMs:mean(ms.slice(ms.length/2-1,ms.length/2+1)),
      goalRanking:{meanFirstWinningRank:mean(ranks.flat()),sameAction:sum(get('sameAction')),
        sidesByRank:Array.from({length:8},(_,i)=>ranks.flat().filter(r=>r===i+1).length),
        pairedRecallAtK:[1,2,3,4].map(k=>ranks.filter(rs=>Math.max(...rs)<=k).length)},
      certifiedPairWinsPerSecond:1000*sum(get('both'))/sum(ms),
      choices:Object.fromEntries(Object.entries(Object.groupBy(picks,x=>x)).map(([k,v])=>[k,v.length]))}]
  }))
  return {worlds:new Set(items.map(r=>r.source)).size,pairs:items.length,goals:goals.length,scores,
    selector:paired(items,'learnedSelect','estimator'),single:paired(items,'learned','analytic')}
}
const result={all:summarize(outcome),byCell:mapGroups(outcome,'cell',summarize),
  byLaw:mapGroups(outcome,'law',summarize),bothByLaw:mapGroups(outcome.filter(r=>r.cell==='both'),'law',summarize),
  byFamily:mapGroups(outcome,'family',summarize)}
for(const [s,a] of Object.entries(result.byCell)){
  assert.equal(a.goals,report.cells[s].planning)
  for(const name of names){
    assert.equal(a.scores[name].both,Math.round(a.goals*report.cells[s].scores[name].both))
    assert(Math.abs(a.scores[name].fde-report.cells[s].scores[name].fde)<.000051)
  }
}
console.log(result.byCell.both)
writeFileSync(join(docs,'paired.json'),JSON.stringify(result,null,2)+'\n')
