// Re-create only the three geometry fixtures, without generating any evaluation panel.
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {join,basename} from 'node:path'
import assert from 'node:assert/strict'
import {importGeometry,hash} from '../unfamiliar/physics.mjs'
import {emptySystems} from '../../src/systems.js'

const [source,out]=process.argv.slice(2)
assert(source && out,'Expected an OBJ input folder and a separate output folder')
const manifest=JSON.parse(readFileSync(new URL('../../../docs/evidence/afterimage-general/external-sources.json',import.meta.url)))
mkdirSync(out,{recursive:true})
for(const id of ['bullet3-stadium','bullet3-sponza_closed','bullet3-samurai_monastry']){
  const entry=manifest.find(s=>s.id===id)
  const filename=basename(entry.file)
  const bytes=readFileSync(join(source,filename))
  assert.equal(hash(bytes),entry.sha256)
  const mesh=await importGeometry([new File([bytes],filename)])
  const v=mesh.vertices
  if(id==='bullet3-stadium'){
    for(let i=0;i<v.length;i+=3)[v[i+1],v[i+2]]=[v[i+2],-v[i+1]]
    let y=Infinity
    for(let i=1;i<v.length;i+=3)y=Math.min(y,v[i])
    mesh.position=[0,-y,0]
  }
  const lo=[Infinity,Infinity,Infinity],hi=lo.map(x=>-x)
  v.forEach((x,i)=>{lo[i%3]=Math.min(x,lo[i%3]);hi[i%3]=Math.max(x,hi[i%3])})
  const size=hi.map((x,i)=>Math.max(.001,x-lo[i]))
  const ground={kind:'Mesh',pos:mesh.position,rot:[0,0,0],size,dynamic:false,
    asset:'level',friction:.3,bounce:.28}
  const level={size,vertices:Array.from(v),indices:Array.from(mesh.indices)}
  const world={bodies:[ground],gravity:9.81,floor:false,systems:emptySystems(),meshes:{level}}
  writeFileSync(join(out,id+'-mesh.json'),JSON.stringify({world}),{flag:'wx'})
  console.log(id,mesh.indices.length/3)
}
