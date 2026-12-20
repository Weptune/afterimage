import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import assert from 'node:assert/strict'
import {root,importGeometry,hash,CurrentArena,horizon,hz} from './physics.mjs'
import {placements} from './generate.mjs'
import {actions} from './delivery-v2/actions.mjs'
import {readState} from '../world-model-state.mjs'
import {initPhysics,Simulation} from '../../src/physics.js'
import {make,createView} from '../../src/world.js'

const doc=new URL('../../../docs/evidence/afterimage-fresh-delivery/',import.meta.url)
const dir=new URL('fresh-v1/',root)
const read=u=>JSON.parse(readFileSync(u))
const save=(file,data)=>writeFileSync(new URL(file,dir),data)
const old=new Set(read(new URL('panel.json',import.meta.url)).map(s=>s.geometry))
const {protocol}=read(new URL('freeze.json',doc))
await initPhysics()
function state(bodies){
  const items=bodies.map(b=>make(b.kind,b.pos,b))
  const scene={items,floor:false,gravity:9.81}
  const views=new Map(items.map(o=>[o.id,createView(o,new Map())]))
  const sim=new Simulation(scene,new Map(),views)
  try{return readState(scene,sim)}
  finally{
    sim.free()
    for(const v of views.values())v.traverse(m=>{m.geometry?.dispose();m.material?.dispose()})
  }
}

const panel=[]
const menu=JSON.stringify({hz,horizon,body:0,plans:actions})
assert.equal(actions.length,protocol.candidates)
assert.equal(hash(menu),hash(readFileSync(new URL('mesh-inputs/actions.json',root))))
save('actions.json',menu)
for(const {id,geometry_sha256,excluded} of read(new URL('sources.json',doc))){
  if(excluded){panel.push({id,excluded});continue}
  const bytes=readFileSync(new URL(id+'.gltf',dir))
  assert.equal(hash(bytes),geometry_sha256)
  const row={id}
  panel.push(row)
  let mesh
  try{mesh=await importGeometry([new File([bytes],id+'.gltf')])}
  catch(err){row.excluded='import: '+err.message;console.log(id,row.excluded);continue}
  const {vertices,indices,position,friction,bounce}=mesh
  row.geometry=hash(vertices,indices,JSON.stringify(position))
  assert(!old.has(row.geometry),'Previously evaluated geometry')
  old.add(row.geometry)
  row.triangles=indices.length/3
  const arena=new CurrentArena(mesh)
  let bodies
  try{
    const pairs=placements(arena,mesh,protocol.start_seed+id,8)
    bodies=[pairs[0],pairs[3],pairs[4],pairs[7]]
  }catch(err){row.excluded='placement: '+err.message;console.log(id,row.excluded);continue}
  finally{arena.free()}
  const meta=JSON.stringify({position,friction,bounce,bodies,states:bodies.map(state)})
  row.sha=hash(vertices,indices,meta)
  save(id+'.vertices',vertices)
  save(id+'.indices',indices)
  save(id+'.json',meta)
  console.log(id,row.triangles,'triangles')
}
const path=new URL('scenes.json',doc)
if(existsSync(path))assert.deepEqual(read(path),panel)
else writeFileSync(path,JSON.stringify(panel,null,2)+'\n')

