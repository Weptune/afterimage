import {readFileSync} from 'node:fs'
import {basename} from 'node:path'
import {make} from '../../src/world.js'
import {emptySystems} from '../../src/systems.js'
import {CurrentArena,importGeometry,loadMesh,sources} from '../unfamiliar/physics.mjs'
import {placements} from '../unfamiliar/generate.mjs'
import {pack} from './arenas.mjs'
import {laws} from './protocol.mjs'

export function externalRoster(){
  // Cached scenes have been used before. A private mesh can replace them for
  // a fresh trial. No file names or paths enter predictor inputs.
  const files=process.env.DIVERSE_MESH?[process.env.DIVERSE_MESH]:['terraces','hall','quarters']
  return files.flatMap((asset,i)=>[...laws.base,...laws.novel].map(law=>({
    split:'external',cell:laws.base.includes(law)?'external-base':'external-novel',
    family:'import-'+i,source:'external/'+i,law,asset,seed:0
  })))
}

export async function external(spec){
  const source=sources.find(s=>s.id===spec.asset)
  const mesh=source?await loadMesh(source):await importGeometry([new File([readFileSync(spec.asset)],basename(spec.asset))])
  const arena=new CurrentArena(mesh)
  let start
  try{start=placements(arena,mesh,'diverse-v1/external',1)[0]}
  finally{arena.free()}
  const size=[0,1,2].map(k=>{
    let min=Infinity,max=-Infinity
    for(let j=k;j<mesh.vertices.length;j+=3){
      min=Math.min(min,mesh.vertices[j]);max=Math.max(max,mesh.vertices[j])
    }
    return Math.max(.0001,max-min)
  })
  // Put the support under the cue at y=0, matching the flat control.
  const y=start[0].pos[1]-.21
  for(const o of start)o.pos[1]-=y
  mesh.position[1]-=y
  const items=start.map((o,i)=>make('Ball',o.pos,{...o,id:String(i)}))
  items.push(make('Mesh',mesh.position,{id:'ground',size,color:null,dynamic:false,asset:'terrain',friction:mesh.friction,bounce:mesh.bounce}))
  return pack({name:'Arena',gravity:9.81,floor:false,items,systems:emptySystems()},new Map([['terrain',{...mesh,size}]]))
}
