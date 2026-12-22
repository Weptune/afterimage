import assert from 'node:assert/strict'
import {scorePacket} from '../../src/guided-proposals.js'
import {hash,CurrentArena} from '../unfamiliar/physics.mjs'
import {placements} from '../unfamiliar/generate.mjs'
import {tasks,digest,evidence,read} from './panel.mjs'
import {intercepts} from './intercepts.mjs'

export function fresh(w,mesh,version){
  assert.equal(hash(mesh.vertices,mesh.indices,JSON.stringify(mesh.position)),w.geometry)
  const arena=new CurrentArena(mesh)
  try{
    const pairs=placements(arena,mesh,version+'/'+w.id,4)
    const patches=[pairs[0],pairs[2]].map(([a,b])=>({start:a.pos,goal:b.pos,velocity:b.vel,boxes:[]}))
    assert(patches.every(p=>w.patches.every(q=>digest(p.start)!==digest(q.start))))
    return tasks({...w,patches})
  }finally{arena.free()}
}

export async function alternative(t,b,probes,method,seed,rank){
  const learned=method!=='intercept'
  const packet=scorePacket(b,probes,{launches:intercepts(t)})
  const reply=await rank(learned?'generate':'score',(method==='diversity'?'diversity-':learned?'launch-':'miss-')+seed,packet)
  const launches=learned?reply.launches:packet.launches
  assert.equal(launches.length,96)
  const actions=launches.map((u,id)=>({id:id+19,vel:b.velocity(u)}))
  return {bank:{actions,launches},reply}
}

export async function extendWorlds(worlds){
  const {panel,load:loadExtra}=await import('../v2-imports/worlds.mjs')
  const manifest=read(new URL('../afterimage-v2-imports/worlds.json',evidence))
  for(const entry of panel.filter(s=>s.group==='new')){
    const {geometry}=manifest.worlds.find(w=>w.id===entry.id)
    worlds.push({id:entry.id,geometry,patches:[],split:'imported',gravity:9.81,friction:.3,bounce:.28,
      getMesh:()=>loadExtra(entry)})
  }
  assert.equal(worlds.length,23)
  assert.equal(new Set(worlds.map(w=>w.geometry)).size,23)
}
