import { isMainThread } from 'node:worker_threads'
import { acrossWorlds } from './workers.mjs'
import { mkdirSync,writeFileSync } from 'node:fs'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import { sources,loadMesh,root,plans,shortCount,hash,Arena,observation } from './physics.mjs'
import { generate,winners,turns,enumerate,compressed } from './generate.mjs'

const nPairs=6

async function build(source){
  await R.init()
  const mesh=await loadMesh(source)
  const geometry=hash(mesh.vertices,mesh.indices,JSON.stringify(mesh.position))
  const {stats,pairs}=generate(mesh,source.id,nPairs)
  const replay=new Arena(mesh),empty=new Arena()
  const cases=[]
  try{
    for(const {twins,y,rows} of pairs){
      const flat=new Arena(mesh,y)
      try{
        assert.deepEqual(twins[0][0],twins[1][0])
        assert.deepEqual(twins[0][1].pos,twins[1][1].pos)
        assert(twins[0][1].vel.every((v,k)=>v===-twins[1][1].vel[k]))
        for(const [j,bodies] of twins.entries()){
          const hits=rows[j],wins=winners(hits)
          assert(wins.length>0)
          assert(wins.every(i=>i>=shortCount&&!rows[1-j][i]&&hits[i]>plans[i][1].tick))
          assert(bodies.every(b=>replay.clear(b.pos)))
          // Reverse plan order in a new world to catch simulator state leaking across branches.
          assert.deepEqual(plans.slice().reverse().map(p=>replay.run(bodies,p)).reverse(),hits)
          assert(wins.every(i=>!empty.run(bodies,plans[i])))
          const flatHits=enumerate(flat,bodies)
          const turnRequired=wins.every(turns)
          const timingRequired=!compressed.some(p=>replay.run(bodies,p))
          const meshRequired=wins.every(i=>!flatHits[i])
          cases.push({bodies,hits,flatHits,turnRequired,timingRequired,meshRequired})
        }
      }finally{flat.free()}
    }
  }finally{empty.free();replay.free()}
  const contract=observation(null,[])
  const digest=hash(JSON.stringify({geometry,contract,cases}))
  writeFileSync(new URL('private/'+source.id+'.json',root),JSON.stringify({geometry,digest,cases}))
  return {id:source.id,split:source.split,geometry,digest,triangles:mesh.indices.length/3,
    ...stats,pairs:pairs.length,cases:cases.length,wins:cases.reduce((n,c)=>n+winners(c.hits).length,0),
    turn:cases.filter(c=>c.turnRequired).length,timing:cases.filter(c=>c.timingRequired).length,
    mesh:cases.filter(c=>c.meshRequired).length,
    strict:cases.filter(c=>c.turnRequired&&c.timingRequired&&c.meshRequired).length}
}

const split=process.argv[2]??'all'
if(isMainThread){
  assert(['dev','test','all'].includes(split))
  mkdirSync(new URL('private/',root),{recursive:true})
  assert.equal(new Set(sources.map(s=>s.url)).size,sources.length)
  assert.equal(new Set(sources.map(s=>s.sha256.geometry_file)).size,sources.length)
}
const active=sources.filter(s=>split==='all'||s.split===split)
const summary=await acrossWorlds(import.meta.url,active,build,(s,r)=>{
  console.log(s.id,r.cases,'certified,',r.strict,'strict,',r.draws,'draws')
  return r
})
if(isMainThread){
  assert.equal(new Set(summary.map(s=>s.geometry)).size,summary.length)
  writeFileSync(new URL(split+'-summary.json',root),JSON.stringify(summary,null,2)+'\n')
}
