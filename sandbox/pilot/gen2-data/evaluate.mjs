// Offline only. Public IDs are content hashes, and never carry a law or family hint.
import {gunzipSync} from 'node:zlib'
import {readFileSync,writeFileSync,createReadStream} from 'node:fs'
import {createInterface} from 'node:readline'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'
import assert from 'node:assert/strict'
import {digest,version,layout,testCases,commands,frames,fps,roster,heldOut} from './design.mjs'
import {root,read,hash,signature} from './build.mjs'
import {validatePaths,dist} from '../diverse/protocol.mjs'
import {score,mean} from '../diverse/metrics.mjs'

export function load(dir,entry,path){
  const bytes=readFileSync(join(dir,path))
  assert.equal(hash(bytes),entry.files[path].sha256,path)
  const rows=gunzipSync(bytes).toString().trim().split('\n').map(line=>JSON.parse(line))
  assert.equal(rows.length,entry.files[path].records)
  return rows
}

// Secondary objective only. When a shared hit radius is impossible, which
// action gets closest? Triangle inequality bounds all three simulation rates.
export function ranking(truth,checks){
  if(checks.demoGap<.05)return null
  const ends=truth.map(side=>side.map(path=>path.at(-1)[0]))
  let best=null
  for(const a of ends[0])for(const b of ends[1]){
    const center=a.map((x,i)=>(x+b[i])/2)
    let margin=Infinity
    const winners=ends.map(side=>{
      const d=side.map(point=>dist(point,center))
      const i=d.indexOf(Math.min(...d))
      const upper=d[i]+checks.query[i].spread
      for(let j=0;j<d.length;j++)if(i!==j)margin=Math.min(margin,d[j]-checks.query[j].spread-upper)
      return i
    })
    if(winners[0]!==winners[1]&&margin>=.02&&(!best||margin>best.margin))best={center,winners,margin}
  }
  return best
}

function summarize(items){
  const out={pairs:items.length,layouts:new Set(items.map(r=>r.source)).size,
    visible:items.filter(r=>r.visible).length,informative:items.filter(r=>r.informative).length,
    goals:items.filter(r=>r.goal).length,rankingPairs:items.filter(r=>r.ranking).length,
    stableActions:items.reduce((n,r)=>n+r.stable,0)}
  if(items.length&&items[0].metrics){
    out.metrics=Object.fromEntries(Object.keys(items[0].metrics).map(k=>[k,mean(items.map(r=>r.metrics[k]).filter(x=>x!==null))]))
    out.solved=items.filter(r=>r.metrics.both).length
    out.rankingCorrect=items.filter(r=>r.rankingCorrect).length
    out.swapped=items.filter(r=>r.swapped).length
  }
  return out
}

export async function evaluate({out=root,split='pilot',d=24,p=0,predictions}){
  assert(['pilot','test'].includes(split))
  const allowed=new Set(roster(d,p))
  const dir=join(out,split,'shared')
  const manifest=read(join(dir,'manifest.json'))
  assert.equal(manifest.config.code,signature())
  assert.equal(manifest.config.version,version)
  assert.equal(manifest.config.split,split)
  const reader=predictions?createInterface({input:createReadStream(predictions),crlfDelay:Infinity})[Symbol.asyncIterator]():null
  const results=[],geometries=new Set()
  let requestCount=0,excluded=0
  for(const [block,entry] of Object.values(manifest.blocks).entries()){
    const key=entry.key
    assert.equal(key,'b'+block+'-r0')
    const worlds=new Map(load(dir,entry,'public/'+key+'.worlds.gz').map(({id,world})=>{
      assert.equal(id,digest(world))
      const geom=digest(world.meshes)
      assert(!geometries.has(geom))
      geometries.add(geom)
      return [id,world]
    }))
    const queries=new Map()
    for(const {id,...q} of load(dir,entry,'public/'+key+'.requests.gz')){
      assert.equal(id,digest(q))
      assert(!queries.has(id)&&worlds.has(q.world))
      assert.deepEqual(Object.keys(q).sort(),['actions','calibration','fps','frames','world'])
      assert.deepEqual(Object.keys(q.calibration).sort(),['plan','trajectory'])
      assert.equal(q.frames,frames)
      assert.equal(q.fps,fps)
      queries.set(id,q)
    }
    const forecasts=new Map()
    if(reader)for(let i=0;i<queries.size;i++){
      const line=await reader.next()
      assert(!line.done,'Missing predictions')
      const {id,paths}=JSON.parse(line.value)
      assert(queries.has(id)&&!forecasts.has(id),'Unexpected ID, repeated ID or wrong block order')
      validatePaths(paths,worlds.get(queries.get(id).world).bodies.filter(o=>o.dynamic).length)
      forecasts.set(id,paths)
    }
    requestCount+=queries.size
    const answers=load(dir,entry,'private/'+key+'.answers.gz')
    assert.equal(answers.length,entry.pairs)
    const used=new Set()
    let j=0
    for(let i=0;i<manifest.config.size;i++){
      const index=block*manifest.config.size+i
      const {source,family}=layout(split,index)
      for(const [slot,s] of testCases(split,index).entries()){
        const r=answers[j++]
        const {ids,checks,truth}=r
        assert.deepEqual([r.source,r.family,r.primary,r.context,r.kind,r.cell],[source,family,s.primary,s.context,s.kind,s.cell])
        const {actions,plan}=commands(source,slot,0)
        const twins=ids.map((id,t)=>{
          const q=queries.get(id)
          assert.equal(digest(q.actions),digest(actions))
          assert.equal(digest(q.calibration.plan),digest(plan))
          assert.equal(digest(worlds.get(q.world).meshes),r.geometry)
          assert.equal(r.geometry,entry.geometry[i])
          used.add(id)
          return {trajectory:q.calibration.trajectory,paths:[truth[t]]}
        })
        assert.equal(queries.get(ids[0]).world,queries.get(ids[1]).world)
        if(checks.goal){
          const {wins,margin}=checks.goal
          assert(margin>=.02&&wins.every(w=>w.length)&&!wins[0].some(k=>wins[1].includes(k)))
          assert.equal(score(twins,checks,truth).both,1)
          assert.equal(score(twins,checks,[truth[0],truth[0]]).both,0)
          assert.equal(score(twins,checks,truth.slice().reverse()).both,0)
        }
        // Same underlying test for every run. Restrict "known" controls and
        // compositions to laws actually present in that run's training bank.
        if(!heldOut.includes(r.primary)&&(!allowed.has(r.primary)||(r.context&&!allowed.has(r.context)))){
          excluded++
          continue
        }
        const pred=reader?ids.map(id=>forecasts.get(id)):null
        const rank=ranking(truth,checks)
        const rankingCorrect=rank&&pred&&pred.every((side,t)=>{
          const d=side.map(path=>dist(path.at(-1)[0],rank.center))
          return d.indexOf(Math.min(...d))===rank.winners[t]
        })
        results.push({source,cell:r.cell,kind:r.kind,primary:r.primary,family,
          ranking:!!rank,rankingCorrect,
          visible:checks.demoGap>=.05,goal:!!checks.goal,informative:checks.query.some(q=>q.informative),
          stable:checks.query.filter(q=>q.robust).length,
          metrics:pred?score(twins,checks,pred):null,swapped:pred&&checks.goal?score(twins,checks,pred.slice().reverse()).both:null})
      }
    }
    assert.equal(j,answers.length)
    assert.equal(used.size,queries.size)
  }
  if(reader)assert((await reader.next()).done,'Extra predictions')
  const by=(rs,k)=>Object.fromEntries(Object.entries(Object.groupBy(rs,r=>r[k])).map(([name,items])=>[name,summarize(items)]))
  const both=results.filter(r=>r.cell==='both')
  return {split,d,p,manifest:digest(manifest),requests:requestCount,excluded,
    all:summarize(results),cells:by(results,'cell'),byLaw:by(results.filter(r=>r.kind!=='composition'),'primary'),
    primaryByLaw:by(both,'primary'),primaryByLayout:by(both,'source')}
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const {values:v}=parseArgs({options:Object.fromEntries(['out','split','d','p','predictions','report'].map(k=>[k,{type:'string'}]))})
  const result=await evaluate({...v,d:Number(v.d??24),p:Number(v.p??0)})
  console.table(Object.entries(result.cells).map(([cell,{pairs,visible,informative,goals,solved,swapped,metrics}])=>
    ({cell,pairs,visible,informative,goals,solved,swapped,fde:metrics?.fde})))
  if(v.report)writeFileSync(v.report,JSON.stringify(result,null,2)+'\n')
}
