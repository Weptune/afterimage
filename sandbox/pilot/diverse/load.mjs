import {readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {resolve,join} from 'node:path'
import assert from 'node:assert/strict'
import {version,digest,validatePaths,actions,demo,frames,fps,rates} from './protocol.mjs'

export const out=resolve(fileURLToPath(new URL('../../test-output/',import.meta.url)),process.env.DIVERSE_OUT??version)
export const parseLines=s=>s.trim().split('\n').map(line=>JSON.parse(line))

// A forward runner only needs these two files. Keep answer loading separate.
export function publicInputs(dir){
  const worlds=JSON.parse(readFileSync(join(dir,'worlds.json'),'utf8'))
  const queries=parseLines(readFileSync(join(dir,'inputs.jsonl'),'utf8'))
  for(const [id,w] of Object.entries(worlds))assert.equal(id,digest(w))
  const inputs=new Map()
  for(const {id,...q} of queries){
    assert.equal(digest(q),id)
    assert(!inputs.has(id)&&Object.hasOwn(worlds,q.world))
    assert.deepEqual(q.actions,actions)
    assert.deepEqual(q.calibration.plan,demo)
    assert.equal(q.fps,fps)
    assert.equal(q.frames,frames)
    const world=worlds[q.world]
    validatePaths(actions.map(()=>q.calibration.trajectory),world.bodies.filter(o=>o.dynamic).length)
    inputs.set(id,{...q,world})
  }
  return inputs
}

export function dataset(split){
  const dir=join(out,split)
  const manifest=JSON.parse(readFileSync(join(dir,'manifest.json'),'utf8'))
  assert.equal(manifest.version,version)
  assert.equal(manifest.split,split)
  assert.deepEqual(manifest.rates,rates)
  for(const [name,sha] of Object.entries(manifest.files))assert.equal(digest(readFileSync(join(dir,name),'utf8')),sha,'Changed '+name)
  for(const [name,sha] of Object.entries(manifest.code))assert.equal(digest(readFileSync(new URL(name,import.meta.url),'utf8').replaceAll('\r\n','\n')),sha,'Rebuild after changing '+name)
  const inputs=publicInputs(dir)
  const rows=parseLines(readFileSync(join(dir,'answers.jsonl'),'utf8'))
  assert.equal(rows.length,manifest.pairs)
  assert.equal(inputs.size,2*manifest.pairs)
  assert.equal(new Set(rows.flatMap(r=>r.ids)).size,inputs.size)
  for(const {spec,ids,truth} of rows){
    assert.equal(spec.split,split)
    const [a,b]=ids.map(id=>inputs.get(id))
    assert.equal(a.world,b.world)
    for(const paths of truth)validatePaths(paths,a.world.bodies.filter(o=>o.dynamic).length)
  }
  return {inputs,rows,manifest}
}

export function predictions(text,inputs){
  const map=new Map()
  for(const {id,paths} of parseLines(text)){
    assert(inputs.has(id)&&!map.has(id),'Foreign or duplicate prediction')
    validatePaths(paths,inputs.get(id).world.bodies.filter(o=>o.dynamic).length)
    map.set(id,paths)
  }
  assert.equal(map.size,inputs.size,'Incomplete predictions')
  return map
}
