// Read-only scoring. Keep these labels and the privileged diagnostic outputs
// out of the public forward adapter. No fabricated submissions for missing cases.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {dataset,out,predictions} from './load.mjs'
import {score,mean} from './metrics.mjs'
import {digest,dist,actions} from './protocol.mjs'

const temp=join(out,'audit')
const data=JSON.parse(readFileSync(join(temp,'frozen.json')))
const report={...data,panels:{}}
const root=new URL('../../../docs/evidence/afterimage-diverse-audit/',import.meta.url)
mkdirSync(root,{recursive:true})
const end=path=>path.at(-1)[0]
const total=values=>values.reduce((s,v)=>s+v,0)
const grouped=(rows,key,fn)=>Object.fromEntries(Object.entries(Object.groupBy(rows,key)).map(([k,r])=>[k,fn(r)]))
function compareBanks(rows,eligible,match){
  const {banks,records,grid}=JSON.parse(readFileSync(join(temp,'law-banks.json')))
  const table=new Map(records.map(r=>[r.id,r.outcomes]))
  assert.equal(table.size,2*rows.length)
  const settings=grid.flatMap(([law,...values])=>values.map(k=>[law,k]))
  assert.deepEqual([['nominal',0],...settings.slice(1,9)],data.grid)
  const summarizeBank=cases=>{
    const goals=cases.filter(r=>r.checks.goal)
    const methods=Object.fromEntries(Object.keys(banks).map(key=>{
      const errors=[],wins=[],pick=[]
      for(const {ids,truth,checks,spec} of cases){
        const passed=ids.map((id,side)=>{
          const {i,ends}=table.get(id)[key]
          assert.equal(ends.length,actions.length)
          if(key==='six')assert.deepEqual(ends,match.get(id).map(end))
          errors.push(...ends.map((p,a)=>dist(p,end(truth[side][a]))))
          pick.push(Number(i!==0&&settings[i][0]===spec.law))
          if(!checks.goal)return false
          const costs=ends.map(p=>dist(p,checks.goal.center))
          return checks.goal.wins[side].includes(costs.indexOf(Math.min(...costs)))
        })
        if(checks.goal)wins.push(Number(passed.every(Boolean)))
      }
      return [key,{fde:mean(errors),both:total(wins),pickedLaw:mean(pick)}]
    }))
    return {pairs:cases.length,goals:goals.length,methods}
  }
  return {grid,banks,all:summarizeBank(rows),compatible:summarizeBank(eligible),
    cells:grouped(rows,r=>r.spec.cell,summarizeBank),laws:grouped(rows,r=>r.spec.law,summarizeBank)}
}
function choose(bank,q){
  const costs=bank.map(batch=>mean(batch[8].map((frame,i)=>dist(frame[0],q.calibration.trajectory[i][0]))))
  return costs.indexOf(Math.min(...costs))
}
function summarize(rows){
  const goals=rows.filter(row=>row.goal)
  const byMethod={}
  for(const name of Object.keys(rows[0].scores)){
    const records=rows.map(r=>r.scores[name])
    const metrics=Object.fromEntries(Object.keys(records[0]).map(k=>[k,mean(records.map(s=>s[k]).filter(v=>v!=null))]))
    metrics.bothCount=total(goals.map(r=>r.scores[name].both))
    metrics.top1Count=total(goals.map(r=>Math.round(2*r.scores[name].top1)))
    byMethod[name]=metrics
  }
  const perAction=rows.flatMap(r=>r.errors)
  const errorTable=items=>Object.fromEntries(Object.keys(items[0]?.fde??{}).map(k=>[k,mean(items.map(r=>r.fde[k]))]))
  const impacts=perAction.filter(o=>o.hit)
  return {pairs:rows.length,goals:goals.length,stable:perAction.filter(o=>o.stable).length,
    informative:perAction.filter(o=>o.informative).length,
    lowerBound:mean(perAction.map(o=>o.blindBound)),byMethod,
    single:errorTable(perAction.filter(o=>o.single)),impact:errorTable(impacts),
    impacts:impacts.length,changed:perAction.filter(o=>o.shift>1e-5).length,
    motionShift:mean(perAction.map(o=>o.shift)),prefersConfidence:perAction.filter(o=>o.fde.frozen+1e-5<o.fde.physical).length,
    prefersPhysical:perAction.filter(o=>o.fde.physical+1e-5<o.fde.frozen).length}
}

for(const split of ['test','external','reference','dev','stress']){
  const {rows,inputs,manifest}=dataset(split)
  assert.equal(data.inputs[split],manifest.files['inputs.jsonl'],'Stale public inputs')
  const panel=data.panels[split]
  const worldKeys=new Map([...inputs.values()].map(q=>q.world).map(w=>[w,digest(w)]))
  assert.equal(worldKeys.size,Object.keys(panel).length)
  for(const key of worldKeys.values())assert(panel[key])
  const item=row=>panel[worldKeys.get(inputs.get(row.ids[0]).world)]
  const ok=rows.filter(r=>!item(r).blockers.length)
  const summary=report.panels[split]={manifest:digest(manifest),pairs:rows.length,eligible:ok.length,
    families:grouped(rows,r=>r.spec.family,group=>({
      pairs:group.length,worlds:new Set(group.map(r=>r.spec.source)).size,
      blockers:[...new Set(group.flatMap(r=>item(r).blockers))]
    }))}
  if(!['test','external'].includes(split))continue
  const sampled=Object.values(panel).filter(r=>r.contact)
  summary.parityMax=Math.max(...sampled.map(r=>r.parity))
  summary.clockMax=Math.max(...sampled.map(r=>r.clock_error))
  summary.gridSizes=sampled.map(r=>r.dims)
  const readControl=name=>predictions(readFileSync(split==='test'?join(out,name+'.jsonl'):join(temp,'external-'+name+'.jsonl'),'utf8'),inputs)
  const nominal=readControl('nominal'),match=readControl('match')
  if(split==='test')summary.banks=compareBanks(rows,ok,match)
  const records=ok.map(row=>{
    const {ids,spec,truth,checks}=row
    const src=item(row)
    const controls=ids.map(id=>nominal.get(id))
    assert.deepEqual(controls[0],controls[1])
    const choices=ids.map(id=>choose(src.contact,inputs.get(id)))
    const pred={
      nominal:controls,match:ids.map(id=>match.get(id)),
      frozen:ids.map(()=>src.contact[0].slice(0,8)),
      physical:ids.map(()=>src.physical[0].slice(0,8)),
      selected:choices.map(i=>src.contact[i].slice(0,8)),
      sameSelection:choices.map(i=>src.physical[i].slice(0,8)),
      physicalSelected:ids.map(id=>src.physical[choose(src.physical,inputs.get(id))].slice(0,8))
    }
    const twins=truth.map((paths,i)=>({paths:[paths],trajectory:inputs.get(ids[i]).calibration.trajectory}))
    const scores=Object.fromEntries(Object.entries(pred).map(([k,p])=>[k,score(twins,checks,p)]))
    if(checks.goal)assert.equal(scores.frozen.both,0)
    const errors=actions.map((a,i)=>{
      const actual=truth.map(s=>end(s[i]))
      const fde=Object.fromEntries(Object.entries(pred).map(([k,p])=>[k,mean(p.map((v,j)=>dist(end(v[i]),actual[j])))]))
      const single=a.length===1
      if(single)fde.residual=mean(actual.map(p=>dist(src.native[i][0],p)))
      const frozen=end(pred.frozen[0][i]),physical=end(pred.physical[0][i])
      const shift=dist(frozen,physical)
      if(!src.hits[i])assert(shift<1e-5)
      const blindBound=dist(...actual)/2
      assert(fde.frozen+1e-6>=blindBound)
      const ref=end(controls[0][i])
      return {single,hit:src.hits[i],shift,blindBound,fde,stable:checks.query[i].robust,informative:checks.query[i].informative,
        known:{frozen:dist(frozen,ref),physical:dist(physical,ref),...(single?{residual:dist(src.native[i][0],ref)}:{})}}
    })
    return {spec,scores,errors,goal:!!checks.goal,choices}
  })
  summary.all=summarize(records)
  summary.cells=grouped(records,r=>r.spec.cell,summarize)
  summary.effects=grouped(records,r=>r.spec.law,summarize)
  summary.byScene=grouped(records,r=>r.spec.family,summarize)
  summary.propertyGroup=grouped(records,r=>data.grid.some(([name])=>name===r.spec.law)?'supported':'missing',summarize)
  const individual=[...new Map(records.map(r=>[r.spec.source,r])).values()].flatMap(r=>r.errors)
  const aligned=individual.filter(r=>r.single)
  summary.knownDynamics={plans:individual.length,impacts:individual.filter(o=>o.hit).length,
    distinct:individual.filter(o=>o.shift>1e-5).length,meanShift:mean(individual.map(o=>o.shift)),
    single:aligned.length,singleFde:Object.fromEntries(['physical','frozen','residual'].map(k=>[k,mean(aligned.map(o=>o.known[k]))])),
    allFde:Object.fromEntries(['physical','frozen'].map(k=>[k,mean(individual.map(o=>o.known[k]))]))}
  console.log(split,summary.knownDynamics)
  writeFileSync(join(temp,split+'-details.json'),JSON.stringify(records))
}
writeFileSync(new URL('summary.json',root),JSON.stringify(report,(k,v)=>typeof v==='number'?Number(v.toFixed(7)):v,2)+'\n')
console.log('Wrote',root.pathname)
