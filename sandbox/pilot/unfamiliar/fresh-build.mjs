// One-time task certification. No planner or model participates.
import {isMainThread} from 'node:worker_threads'
import {existsSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import {CurrentArena,hz,hash} from './physics.mjs'
import {acrossWorlds} from './workers.mjs'
import {select} from './delivery-v2/certify.mjs'
import {actions,merged,simple,dist,rates,fingerprint} from './delivery-v2/actions.mjs'
import {load,read,doc,dir} from './fresh-data.mjs'

const easy=new Set(simple)
async function build(job){
  await R.init()
  const {id,name,j}=job
  const {mesh,bodies:states}=load(name)
  const bodies=states[j]
  const key=hash(fingerprint(),mesh.vertices,mesh.indices,JSON.stringify([mesh.position,bodies]))
  const file=id+'.task.json'
  if(existsSync(new URL(file,dir))){
    const saved=read(file,dir)
    assert.equal(saved.key,key)
    return saved
  }
  const traces=[],shortcuts=[]
  for(const [k,rate] of rates.entries()){
    const arena=new CurrentArena(mesh,undefined,rate/hz)
    try{
      assert(bodies.every(b=>arena.clear(b.pos)))
      traces.push(actions.map((plan,i)=>{
        if(k&&!easy.has(i)&&dist(traces[0][i].end,traces[0][0].end)<.25)return null
        const {hit,end}=arena.run(bodies,plan,true)
        return {hit,end}
      }))
      shortcuts.push(merged.map(p=>arena.run(bodies,p,true).end))
    }finally{arena.free()}
  }
  const chosen=select({traces,shortcuts},{mesh,bodies})
  const row={id,name,j,key,...chosen}
  writeFileSync(new URL(file,dir),JSON.stringify(row))
  return row
}
const scenes=read('scenes.json').filter(s=>!s.excluded)
const jobs=[0,1,2,3].flatMap(j=>scenes.map(({id:name})=>({name,j,id:name+'-'+j})))
const results=await acrossWorlds(import.meta.url,jobs,build,(_,row)=>{
  console.log(row.id,row.tasks.length,'goals')
  return row
},5)
if(isMainThread){
  const panel=results.map(({id,name,j,key,qualified,tasks})=>({id,name,j,key,qualified,
    goals:tasks.map(t=>t.goal),digest:hash(JSON.stringify(tasks))}))
  const path=new URL('panel.json',doc)
  if(existsSync(path))assert.deepEqual(read('panel.json'),panel)
  else writeFileSync(path,JSON.stringify(panel,null,2)+'\n')
  console.log('Panel locked',panel.length,'starts',panel.flatMap(s=>s.goals).length,'goals')
}
