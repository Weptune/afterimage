// Offline design and physics checks. Does not generate or open the final test panel.
import assert from 'node:assert/strict'
import {existsSync,writeFileSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {parseArgs} from 'node:util'
import {initPhysics} from '../../src/physics.js'
import {arena} from '../diverse/arenas.mjs'
import {experiment} from '../diverse/engine.mjs'
import {load,evaluate,ranking} from './evaluate.mjs'
import {root,build,read,signature} from './build.mjs'
import {program,simulate,field,probes} from './physics.mjs'
import {generate} from './generate.mjs'
import {digest,layout,groups,heldOut,trainCases,testCases,commands,ranges,blockSize,rates,
        roster,panels,diversities,widths,seeds,matrix,slots,worlds} from './design.mjs'

const {values:args}=parseArgs({options:{out:{type:'string'},report:{type:'string'},designOnly:{type:'boolean'}}})
const out=resolve(args.out??root)
const plan=matrix()
const combos=new Set(testCases('pilot',0).filter(c=>c.context).map(c=>[c.primary,c.context].sort().join('/')))
assert.equal(combos.size,12)
assert.equal(plan.jobs.length,540)
assert.equal(new Set(plan.jobs.map(digest)).size,plan.jobs.length)
const clipCounts=new Set()
for(const job of plan.jobs){
  assert.equal(job.updates*job.clipsPerUpdate,240000)
  assert.equal(job.updates%job.prefix,0)
  assert.equal(job.uniqueClips,job.layouts*job.passes*slots*2)
  clipCounts.add(job.uniqueClips)
}
assert.deepEqual([...clipCounts],[4800,24000,120000])
const allLaws=groups.flat()
assert.equal(new Set([...allLaws,...heldOut]).size,30)
assert.equal(new Set([...worlds.base,...worlds.novel]).size,10)
for(const d of diversities){
  for(const l of allLaws){
    const count=panels(d).filter(p=>roster(d,p).includes(l)).length
    assert.equal(count,panels(d).length*d/24)
  }
  for(const p of panels(d)){
    const allowed=roster(d,p)
    const jobs=plan.jobs.filter(j=>j.d===d&&j.p===p)
    assert.equal(jobs.length,5*widths.length*seeds.length)
    // All 50 blocks, including the largest geometry budget. No physics rollouts.
    for(let start=0;start<6000;start+=blockSize){
      const totals=new Map()
      for(let i=start;i<start+blockSize;i++){
        const {family}=layout('train',i)
        const cases=trainCases('train',i,d,p)
        assert.equal(cases.length,10)
        assert.equal(cases.filter(c=>c.context).length,2)
        for(const {primary,context,settings} of cases){
          assert(allowed.includes(primary))
          assert.notEqual(settings[0][primary],settings[1][primary])
          if(context){
            assert(allowed.includes(context)&&primary!==context)
            assert.equal(settings[0][context],settings[1][context])
            assert(!combos.has([primary,context].sort().join('/')))
          }
          const key=[family,primary,!!context].join('/')
          totals.set(key,(totals.get(key)??0)+1)
        }
      }
      for(const family of worlds.base)for(const l of allowed){
        assert.equal(totals.get([family,l,false].join('/')),24*8/d)
        assert.equal(totals.get([family,l,true].join('/')),24*2/d)
      }
    }
  }
}
for(const split of ['train','valid','pilot','test']){
  const cases=split==='train'||split==='valid'?trainCases(split,0,6,0):testCases(split,0)
  assert.equal(cases.filter(c=>heldOut.includes(c.primary)).length,split==='train'||split==='valid'?0:6)
}
const design={jobs:plan.jobs.length,clips:[...clipCounts],laws:allLaws.length,heldOut,compositions:combos.size,
  scheduleBlocks:50*9,geometryFamilies:worlds.base,novelFamilies:worlds.novel,code:signature()}
console.log('Design verified across all 540 jobs, 450 roster blocks and 12 held-out combinations.')
if(args.designOnly)process.exit(0)
assert.deepEqual(read(join(out,'matrix.json')),plan)
await initPhysics()
const first=await arena(layout('train',0))
for(const law of heldOut)assert.throws(()=>program(first.world,{[law]:ranges[law][0]}),/Held-out/)
const {plan:demo}=commands(layout('train',0).source,0,0)
for(const l of [...groups[0],'tether',...heldOut.slice(0,4)]){
  const k=ranges[l][1]
  const fn=simulate(first,program(first.world,{[l]:k},false))
  // Test the inherited mechanisms against the original independent runner.
  assert.deepEqual(fn(demo),experiment(first,l,k)(demo,120),l)
}
for(const law of Object.keys(ranges)){
  const [a,b]=ranges[law].map(k=>program(first.world,{[law]:k},false))
  assert.notDeepEqual(simulate(first,a)(demo),simulate(first,b)(demo),law)
}
const geometry=new Map(),hashes=new Map(),baseRows=new Map(),stats={}
const countGeometry=(split,source,h)=>{
  if(geometry.has(source))assert.equal(geometry.get(source),h)
  if(hashes.has(h))assert.equal(hashes.get(h),source,'Geometry collision across sources or splits')
  geometry.set(source,h)
  hashes.set(h,source)
  assert(source.includes('/'+split+'/'))
}
for(const split of ['train','valid'])for(const d of [24,6,12]){
  const dir=join(out,split,'d'+d+'p0')
  const data=read(join(dir,'manifest.json'))
  const passes=split==='train'&&d===24?2:1
  const layouts=split==='train'?240:120
  const repeated=await build({out,split,d,layouts,passes,workers:1})
  assert.deepEqual(repeated,data)
  const statsKey=split+'-'+d
  const info=stats[statsKey]={layouts,passes,clips:0,visible:0,separated:0,compressedBytes:0}
  for(let pass=0;pass<passes;pass++)for(let i=0;i<layouts/blockSize;i++){
    const key='b'+i+'-r'+pass
    const block=data.blocks[key]
    const path='examples/'+key+'.jsonl.gz'
    const rows=load(dir,block,path)
    assert.equal(rows.length,blockSize)
    info.compressedBytes+=block.files[path].bytes
    info.clips+=block.pairs*2
    info.visible+=block.visible
    info.separated+=block.separated
    for(const [j,row] of rows.entries()){
      const index=blockSize*i+j
      assert.equal(row.index,index)
      assert.equal(row.pass,pass)
      const {family,source}=layout(split,index)
      assert.equal(row.source,source)
      assert.equal(row.family,family)
      assert.equal(row.geometry,digest(row.world.meshes))
      assert.equal(block.geometry[j],row.geometry)
      countGeometry(split,source,row.geometry)
      const cases=trainCases(split,index,d,0)
      assert.equal(cases.length,row.pairs.length)
      const base=digest([row.world,row.pairs.map(s=>[s.plan,s.actions,s.states,s.reference])])
      if(!pass&&d===24)baseRows.set(source,base)
      if(!pass)assert.equal(baseRows.get(source),base)
      else assert.notEqual(baseRows.get(source),base)
      for(const [slot,pair] of row.pairs.entries()){
        const c=cases[slot]
        assert.deepEqual(pair.spec,{primary:c.primary,context:c.context})
        // JSON encodes -0 as 0, including rounded impulse components.
        assert.equal(digest(commands(source,slot,pass)),digest({plan:pair.plan,actions:pair.actions}))
        assert.deepEqual(pair.states,probes(row.world,source,slot))
        assert.deepEqual(pair.twins.map(t=>t.params),c.settings)
        for(const t of pair.twins){
          const pr=program(row.world,t.params)
          assert.equal(pr.gravity,t.gravity)
          assert.deepEqual(pr.properties,t.properties)
          assert.equal(t.ends.length,8)
          assert.equal(t.trajectory.length,18)
          assert.equal(digest(t.targets),digest(pair.states.map(s=>field(pr.effects,row.world.bodies[0].pos,...s))))
        }
      }
    }
    // Re-create the entire first layout in a different process from the worker.
    const replica=await generate({split,index:i*blockSize,pass,d,p:0})
    assert.equal(digest(replica),digest(rows[0]))
  }
}
const pilotDir=join(out,'pilot/shared')
const pilot=read(join(pilotDir,'manifest.json'))
let rankReplays=0
for(const block of Object.values(pilot.blocks)){
  const answers=load(pilotDir,block,'private/'+block.key+'.answers.gz')
  const scenes=new Map()
  for(const [i,r] of answers.entries()){
    countGeometry('pilot',r.source,r.geometry)
    // Independent replay across all rates for the held-out laws on the first
    // pilot block. Check the bound used to certify the nearest action.
    if(block.key!=='b0-r0'||r.kind!=='primitive')continue
    const index=block.geometry.indexOf(r.geometry)
    assert(index>=0)
    if(!scenes.has(index))scenes.set(index,await arena(layout('pilot',index)))
    const scene=scenes.get(index)
    const cases=testCases('pilot',index)
    const slot=i%cases.length
    const {actions}=commands(r.source,slot,0)
    const rank=ranking(r.truth,r.checks)
    for(const [t,settings] of cases[slot].settings.entries()){
      const run=simulate(scene,program(scene.world,settings,false))
      for(const hz of rates){
        const ends=actions.map(plan=>run(plan,hz).at(-1)[0])
        if(hz===120)assert.equal(digest(ends),digest(r.truth[t].map(path=>path.at(-1)[0])))
        if(rank){
          const d=ends.map(e=>Math.hypot(...e.map((x,j)=>x-rank.center[j])))
          assert.equal(d.indexOf(Math.min(...d)),rank.winners[t])
          rankReplays++
        }
      }
    }
  }
}
const predictions=join(out,'pilot/analytic.jsonl')
assert(existsSync(predictions))
const analytic=await evaluate({out,predictions})
const matched=[]
for(const d of diversities)for(const p of panels(d)){
  const filtered=await evaluate({out,d,p})
  for(const cell of ['both','new-law']){
    for(const k of ['goals','pairs','visible','informative','stableActions','rankingPairs']){
      assert.equal(filtered.cells[cell][k],analytic.cells[cell][k])
    }
  }
  assert.equal(filtered.cells.composition.pairs,d*5/2*Object.keys(pilot.blocks).length)
  matched.push({d,p,heldOutPairs:filtered.cells.both.pairs+filtered.cells['new-law'].pairs,
                primaryGoals:filtered.cells.both.goals})
}
assert(heldOut.every(k=>analytic.primaryByLaw[k].rankingPairs>0))
const result={design,stats,distinctGeometry:geometry.size,rankReplays,matched,analytic:analytic.all,primary:analytic.cells.both}
console.log('Data checks passed',result.distinctGeometry,'geometries,',analytic.requests,'unique public requests,',analytic.all.goals,'goals')
if(args.report)writeFileSync(args.report,JSON.stringify(result,null,2)+'\n')

