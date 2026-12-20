// Optional, unscored extension for a single user-supplied collision mesh.
import { basename } from 'node:path'
import { readFileSync,writeFileSync,mkdirSync } from 'node:fs'
import R from '@dimforge/rapier3d-compat'
import { importGeometry,hash,plans,root,shortCount,observation,CurrentArena } from './physics.mjs'
import { generate,winners } from './generate.mjs'
import { blind,motion } from './controls.mjs'

const [path,count='1']=process.argv.slice(2)
if(!path||!Number.isSafeInteger(+count)||+count<1||+count>100)
  throw Error('Usage: node pilot/unfamiliar/local.mjs path-to-collision-mesh [pairs from 1 to 100]')
if(!/\.(obj|stl|ply|gltf|glb)$/i.test(path))throw Error('Use OBJ, STL, PLY or self-contained geometry-only GLB/glTF.')
const data=readFileSync(path)
await R.init()
const mesh=await importGeometry([new File([data],basename(path))])
const id=hash(mesh.vertices,mesh.indices,JSON.stringify(mesh.position))
const {stats,pairs}=generate(mesh,id,+count,CurrentArena)
const controls={}
for(const [name,rank] of Object.entries({blind,motion})){
  const first=pairs.flatMap(({twins,rows})=>twins.map((b,j)=>
    rank(observation(mesh,b)).findIndex(i=>rows[j][i])))
  controls[name]=[1,7,16].map(k=>first.filter(i=>i>=0&&i<k).length)
}
const result={id,triangles:mesh.indices.length/3,stats,pairs:pairs.length,
  cases:pairs.length*2,plans:plans.length,shortCount,
  solutions:pairs.flatMap(p=>p.rows.map(row=>winners(row).length)),controls}
mkdirSync(new URL('local/',root),{recursive:true})
writeFileSync(new URL('local/'+id+'-'+count+'.json',root),JSON.stringify(result,null,2)+'\n')
console.log(result)
