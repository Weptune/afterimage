// Auxiliary causal test. Take a start from another world in the same split,
// align cue supports by translation and keep every dynamic state bit identical.
import R from '@dimforge/rapier3d-compat'
import { readFileSync,writeFileSync } from 'node:fs'
import { Arena,loadMesh,root,sources,hash,plans,shortCount } from './physics.mjs'
import { winners,enumerate } from './generate.mjs'
import { isMainThread } from 'node:worker_threads'
import assert from 'node:assert/strict'
import { acrossWorlds } from './workers.mjs'

const read=id=>JSON.parse(readFileSync(new URL('private/'+id+'.json',root)))
async function swap(dst){
  await R.init()
  const mesh=await loadMesh(dst),anchors=read(dst.id).cases
  const pool=sources.filter(s=>s.split===dst.split&&s.id!==dst.id)
  let attempts=0
  const pairs=[]
  for(let i=0;i<anchors.length*6&&pairs.length<4;i++){
    for(const src of pool){
      const index=(i+pool.indexOf(src)*2)%anchors.length
      if(pairs.some(p=>p.src===src.id&&p.index===index))continue
      const {bodies,hits}=read(src.id).cases[index]
      const [cue,target]=bodies
      const j=(Math.floor(i/2)+pool.indexOf(src)+Math.floor(i/anchors.length))%6
      const base=anchors[2*j].bodies[0].pos
      const position=mesh.position.map((v,k)=>v+cue.pos[k]-base[k])
      const alternate={...mesh,position}
      const arena=new Arena(alternate)
      attempts++
      try{
        if(!bodies.every(o=>arena.clear(o.pos)))continue
        if(arena.ground(target.pos[0],target.pos[2],target.pos[1],1.75)===null)continue
        if(winners(hits).some(k=>arena.run(bodies,plans[k])))continue
        if(plans.slice(0,shortCount).some(p=>arena.run(bodies,p)))continue
        const other=enumerate(arena,bodies)
        if(!other.some(Boolean))continue
        assert(winners(other).every(k=>k>=shortCount&&!hits[k]&&other[k]>plans[k][1].tick))
        const fresh=new Arena(alternate)
        try{assert.deepEqual(plans.slice().reverse().map(p=>fresh.run(bodies,p)).reverse(),other)}
        finally{fresh.free()}
        pairs.push({src:src.id,index,dst:dst.id,position,hits:other})
        break
      }finally{arena.free()}
    }
  }
  return {attempts,pairs}
}

const results=await acrossWorlds(import.meta.url,sources,swap,(s,r)=>{
  console.log(s.id,r.pairs.length,'of',r.attempts,'swaps')
  return {id:s.id,...r}
},4)
if(isMainThread){
  const swaps=results.flatMap(r=>r.pairs)
  writeFileSync(new URL('private/swaps.json',root),JSON.stringify(swaps))
  const report=results.map(({id,attempts,pairs})=>({id,attempts,swaps:pairs.length,
    swapDigest:hash(JSON.stringify(pairs))}))
  writeFileSync(new URL('swap-summary.json',root),JSON.stringify(report,null,2)+'\n')
}
