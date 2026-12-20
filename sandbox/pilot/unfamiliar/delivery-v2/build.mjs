import { writeFileSync } from 'node:fs'
import { isMainThread } from 'node:worker_threads'
import R from '@dimforge/rapier3d-compat'
import { hash,sources } from '../physics.mjs'
import { acrossWorlds } from '../workers.mjs'
import { select } from './certify.mjs'
import { startsFor,readCache,summary,out,describe } from './dataset.mjs'

async function build(source){
  await R.init()
  const {id,split}=source
  const rows=(await startsFor(source)).map(start=>{
    const results=select(readCache(id,start),start)
    return {index:start.index,stateHash:hash(JSON.stringify(start.bodies)),...results}
  })
  writeFileSync(new URL(id+'-tasks.json',out),JSON.stringify(rows))
  return summary(id,split,rows)
}

const worlds=await acrossWorlds(import.meta.url,sources,build,(s,r)=>{
  console.log(s.id,r.tasks,'deliveries,',r.matched,'matched pairs')
  return r
},3)
if(isMainThread){
  await R.init()
  writeFileSync(new URL('manifest.json',out),JSON.stringify(describe(worlds),null,2)+'\n')
}
