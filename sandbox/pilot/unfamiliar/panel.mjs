import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { hash,horizon,loadMesh,observation,plans,root,shortCount,sources } from './physics.mjs'
import { turns,winners } from './generate.mjs'

const read=name=>JSON.parse(readFileSync(new URL('private/'+name+'.json',root)))
const lock=JSON.parse(readFileSync(new URL('panel.json',import.meta.url)))
export function checkPair(a,b){
  for(const row of [a,b]){
    assert.equal(row.length,plans.length)
    assert(row.every(t=>Number.isInteger(t)&&t>=0&&t<=horizon))
    assert(row.some(Boolean))
    assert(winners(row).every(i=>i>=shortCount&&row[i]>plans[i][1].tick))
  }
  assert(!a.some((hit,i)=>hit&&b[i]))
}

export async function panel(split){
  assert(['dev','test'].includes(split))
  assert.equal(new Set(lock.map(s=>s.geometry)).size,sources.length)
  const active=sources.filter(s=>s.split===split)
  const meshes=new Map(),records=new Map(),motion=[],geometry=[],delivery=[]
  const swaps=read('swaps')
  assert(swaps.every(s=>sources.some(w=>w.id===s.dst)))
  for(const source of active){
    const {id}=source,ref=lock.find(s=>s.id===id)
    assert.equal(ref.split,split)
    const mesh=await loadMesh(source)
    assert.equal(hash(mesh.vertices,mesh.indices,JSON.stringify(mesh.position)),ref.geometry)
    meshes.set(id,mesh)
    const {cases}=read(id)
    assert.equal(hash(JSON.stringify({geometry:ref.geometry,contract:observation(null,[]),cases})),ref.digest)
    assert.equal(cases.length,ref.cases)
    assert.equal(hash(JSON.stringify(swaps.filter(s=>s.dst===id))),ref.swapDigest)
    for(let i=0;i<cases.length;i+=2){
      const [a,b]=cases.slice(i,i+2)
      checkPair(a.hits,b.hits)
      const copy=structuredClone(a.bodies)
      copy[1].vel=copy[1].vel.map(v=>-v||0)
      assert.deepEqual(copy,b.bodies)
      assert(Math.hypot(...copy[1].vel)>.8)
      const pair=[a,b].map((c,j)=>{
        assert.equal(c.turnRequired,winners(c.hits).every(turns))
        assert.equal(c.meshRequired,winners(c.hits).every(k=>!c.flatHits[k]))
        const record={...c,id,mesh}
        records.set(id+'/'+(i+j),record)
        return record
      })
      motion.push(pair)
    }
    const tasks=read(id+'-delivery')
    assert.equal(hash(JSON.stringify(tasks)),ref.deliveryDigest)
    assert.equal(tasks.length,ref.delivery)
    for(const {index,goal,hits,meshRequired} of tasks){
      const base=cases[index]
      assert.equal(goal.atTick,horizon)
      assert.equal(goal.body,1)
      assert(hits.some(Boolean)&&winners(hits).every(i=>turns(i)&&base.hits[i]>plans[i][1].tick))
      delivery.push({id,mesh,bodies:base.bodies,goal,hits,meshRequired})
    }
  }
  for(const s of swaps.filter(s=>meshes.has(s.dst))){
    const a=records.get(s.src+'/'+s.index)
    assert(a&&s.src!==s.dst,'Cross-split or invalid swap')
    checkPair(a.hits,s.hits)
    const b={id:s.dst,mesh:{...meshes.get(s.dst),position:s.position},bodies:a.bodies,hits:s.hits}
    geometry.push([a,b])
  }
  return {motion,geometry,delivery}
}
