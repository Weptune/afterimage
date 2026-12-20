// Export geometry and initial states only. No goals, outcomes or selected actions.
import { mkdirSync,readFileSync,writeFileSync } from 'node:fs'
import { basename } from 'node:path'
import { sources,root,horizon,hz,importGeometry,CurrentArena,hash } from './physics.mjs'
import { placements } from './generate.mjs'
import { startsFor } from './delivery-v2/dataset.mjs'
import { actions } from './delivery-v2/actions.mjs'
import { readState } from '../world-model-state.mjs'
import { initPhysics,Simulation } from '../../src/physics.js'
import { make,createView } from '../../src/world.js'

await initPhysics()
const dir=new URL('mesh-inputs/',root)
mkdirSync(dir,{recursive:true})
function save(name,data){writeFileSync(new URL(name,dir),data)}
save('actions.json',JSON.stringify({hz,horizon,body:0,plans:actions}))
function exportStarts(id,starts){
  const {mesh}=starts[0]
  save(id+'.vertices',mesh.vertices)
  save(id+'.indices',mesh.indices)
  const states=starts.map(({bodies})=>{
    // Read the same primitive channels and principal inertia as the live editor.
    const items=bodies.map(b=>make(b.kind,b.pos,b))
    const scene={items,floor:false,gravity:9.81}
    const views=new Map(items.map(o=>[o.id,createView(o,new Map())]))
    const sim=new Simulation(scene,new Map(),views)
    try{return readState(scene,sim)}
    finally{
      sim.free()
      for(const v of views.values())v.traverse(m=>{m.geometry?.dispose();m.material?.dispose()})
    }
  })
  const {position,friction,bounce}=mesh
  save(id+'.json',JSON.stringify({position,friction,bounce,states}))
  console.log(id,mesh.indices.length/3,'triangles,',states.length,'initial states')
}

const path=process.argv[2]
if(path){
  if(!/\.(obj|stl|ply|gltf|glb)$/i.test(path))throw Error('Expected a supported collision mesh')
  const mesh=await importGeometry([new File([readFileSync(path)],basename(path))])
  const arena=new CurrentArena(mesh)
  try{
    const id=hash(mesh.vertices,mesh.indices,JSON.stringify(mesh.position))
    exportStarts('local',placements(arena,mesh,id,4).map(bodies=>({mesh,bodies})))
  }finally{arena.free()}
}else{
  for(const source of sources)exportStarts(source.id,await startsFor(source))
}
