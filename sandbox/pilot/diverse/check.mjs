import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {actions,roster,digest,dist,worlds,laws,demo,validatePaths} from './protocol.mjs'
import {predictions,dataset,out} from './load.mjs'
import {audit,baseline,score} from './metrics.mjs'
import {initPhysics} from '../../src/physics.js'
import {arena} from './arenas.mjs'
import {runPair} from './engine.mjs'
import {runSpecial} from './continuum.mjs'

await initPhysics()
for(const group of [worlds,laws]){
  const flat=Object.values(group).flat()
  assert.equal(flat.length,new Set(flat).size)
}
assert(!actions.some(plan=>digest(plan)===digest(demo)))
const seenGeometry=new Map(),seenQueries=new Set()
const keys=obj=>Object.keys(obj).sort()
const extra=process.argv.slice(2)
for(const split of ['reference','dev','test','stress',...extra]){
  const {inputs,rows,manifest}=dataset(split)
  if(['reference','dev','test'].includes(split)){
    const count=rows.length/roster(split).length
    const expected=roster(split,count)
    for(const s of expected){
      s.seed+=manifest.offset
      s.source=[split,s.family,s.seed].join('/')
    }
    assert.deepEqual(rows.map(r=>digest(r.spec)).sort(),expected.map(digest).sort())
  }
  const [first,q]=inputs.entries().next().value
  const single=new Map([[first,q]])
  const sample=baseline(q,'copy')
  const one=JSON.stringify({id:first,paths:sample})
  assert.throws(()=>predictions(one+'\n'+one,single),/duplicate/)
  assert.throws(()=>predictions(one,inputs),/Incomplete/)
  assert.throws(()=>predictions(one.replace(first,'unknown'),inputs),/Foreign/)
  assert.throws(()=>validatePaths(sample.slice(1),1))
  const bad=structuredClone(sample)
  bad[0][0][0][0]=NaN
  assert.throws(()=>validatePaths(bad,sample[0][0].length))
  const unique=new Set(),seenWorld=new Set()
  for(const [id,input] of inputs){
    assert(!seenQueries.has(id));seenQueries.add(id)
    assert.deepEqual(keys(input),['actions','calibration','fps','frames','world'])
    assert.deepEqual(keys(input.calibration),['plan','trajectory'])
    if(seenWorld.has(input.world))continue
    seenWorld.add(input.world)
    assert.deepEqual(keys(input.world),split==='stress'?['bodies','edges','floor','gravity','meshType','nodes']:
      ['bodies','floor','gravity','meshes','systems'])
    for(const b of input.world.bodies){
      assert(!('name' in b||'law' in b||'source' in b||'seed' in b||'id' in b))
    }
  }
  for(const row of rows){
    const {spec,ids,geometry,checks,truth}=row
    if(seenGeometry.has(geometry))assert.equal(seenGeometry.get(geometry),spec.source,'Source geometry leak')
    seenGeometry.set(geometry,spec.source)
    unique.add(spec.source)
    const twins=ids.map((id,i)=>({trajectory:inputs.get(id).calibration.trajectory,paths:[truth[i]]}))
    assert.equal(checks.demoGap,Math.max(...twins[0].trajectory.map((p,t)=>dist(p[0],twins[1].trajectory[t][0]))))
    const oracle=score(twins,checks,truth)
    assert.equal(oracle.fde,0)
    assert.equal(oracle.ade,0)
    if(checks.goal){
      const {wins,center,radius,margin}=checks.goal
      assert(!wins[0].some(i=>wins[1].includes(i))&&wins.every(w=>w.length)&&margin>=.02)
      truth.forEach((paths,s)=>paths.forEach((p,i)=>assert.equal(dist(p.at(-1)[0],center)<=radius,wins[s].includes(i))))
      assert.equal(oracle.both,1)
      assert.equal(score(twins,checks,[truth[0],truth[0]]).both,0)
      assert.equal(score(twins,checks,[truth[1],truth[0]]).top1,0)
    }
    if(checks.query.some(q=>q.informative)){
      assert.equal(oracle.direction,1)
      assert.equal(oracle.deltaError,0)
      assert.equal(score(twins,checks,[truth[1],truth[0]]).direction,0)
    }
  }
  assert.equal(unique.size,manifest.instances)
  assert.equal(seenWorld.size,manifest.instances)
  // Recreate independently after worker shutdown, including all finer-rate
  // outcomes for a sentinel from every cell. Compare serialized float values.
  for(const group of Object.values(Object.groupBy(rows,r=>r.spec.cell))){
    const row=group.at(-1)
    const {spec}=row
    let twins,world
    if(spec.special)({twins,world}=runSpecial(spec))
    else{
      let scene
      if(split==='external'){
        const mod=await import('./external.mjs')
        scene=await mod.external(mod.externalRoster().find(o=>o.source===spec.source))
      }else scene=await arena(spec)
      world=scene.world
      twins=runPair(spec,scene)
    }
    assert.equal(digest(world),digest(inputs.get(row.ids[0]).world))
    assert.equal(digest(twins.map(t=>t.paths[0])),digest(row.truth))
    assert.equal(digest(twins.map(t=>t.trajectory)),digest(row.ids.map(id=>inputs.get(id).calibration.trajectory)))
    assert.equal(digest(audit(twins)),digest(row.checks))
  }
  if(split==='test'){
    const nominal=predictions(readFileSync(join(out,'nominal.jsonl'),'utf8'),inputs)
    for(const row of rows)assert.deepEqual(nominal.get(row.ids[0]),nominal.get(row.ids[1]))
    const report=JSON.parse(readFileSync(join(out,split,'report.json')))
    assert.equal(report.all.scores.nominal.both,0)
    assert.equal(report.manifest,digest(manifest))
    assert(report.all.planning>0&&Object.values(report.cells).every(c=>c.informative>0&&c.planning>0))
  }
  console.log(split,rows.length,'pairs passed integrity, replay, isolation and score controls')
}
