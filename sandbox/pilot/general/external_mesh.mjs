// Import external triangle geometry. All exclusions are made before evaluating actions.
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import assert from 'node:assert/strict'
import {initPhysics} from '../../src/physics.js'
import {make} from '../../src/world.js'
import {emptySystems} from '../../src/systems.js'
import {importGeometry,hash,CurrentArena} from '../unfamiliar/physics.mjs'
import {placements} from '../unfamiliar/generate.mjs'
import {pack} from '../diverse/arenas.mjs'
import {random} from '../diverse/protocol.mjs'
import {simulate} from './rapier.mjs'
import {restore} from '../gen2/solver.mjs'

const base=new URL('../../test-output/general-v1/external-budget-v1/',import.meta.url)
const evidence=new URL('../../../docs/evidence/afterimage-general/',import.meta.url)
const read=url=>JSON.parse(readFileSync(url))
const prior=read(new URL('../afterimage-v2-imports/worlds.json',evidence)).worlds
const used=new Set(prior.map(x=>x.geometry))
const roster=read(new URL('external-sources.json',evidence))
const zUp=['bullet3-terrain','bullet3-stadium','bullet3-torus_with_plane']
const idOf=s=>'external-budget-v1/'+s
const store=(id,value)=>writeFileSync(new URL(id+'.json',base),JSON.stringify(value))

function arrange(id,mesh,pair){
  const [a,b]=pair
  const lo=[Infinity,Infinity,Infinity],hi=lo.map(x=>-x)
  mesh.vertices.forEach((v,i)=>{lo[i%3]=Math.min(lo[i%3],v);hi[i%3]=Math.max(hi[i%3],v)})
  const size=hi.map((v,i)=>Math.max(.001,v-lo[i]))
  const assets=new Map([['level',{...mesh,size}]])
  const items=[make('Ball',a.pos,{id:'0',size:[.34,.34,.34],mass:1,friction:.18,bounce:.28}),
    make('Ball',b.pos,{id:'1',size:[.34,.34,.34],vel:b.vel,mass:.75,friction:.22,bounce:.32}),
    make('Mesh',mesh.position,{id:'ground',asset:'level',dynamic:false,size,friction:.3,bounce:.28})]
  return pack({name:id,items,gravity:9.81,floor:false,systems:emptySystems()},assets)
}

async function screen(s){
  const id=s.id
  const url=new URL(s.file.replace(/\.glb$/,'.gltf'),base)
  if(s.file.endsWith('.glb')){
    const bytes=readFileSync(new URL(s.file,base))
    const gltf=JSON.parse(bytes.subarray(20,20+bytes.readUInt32LE(12)))
    const unsupported=gltf.extensionsUsed?.find(k=>['KHR_draco_mesh_compression','EXT_meshopt_compression'].includes(k))
    if(unsupported)return {id,excluded:unsupported}
  }
  assert(existsSync(url),'Missing input geometry')
  const mesh=await importGeometry([new File([readFileSync(url)],url.pathname.split('/').at(-1))])
  const original=hash(mesh.vertices,mesh.indices,JSON.stringify(mesh.position))
  if(used.has(original))return {id,excluded:'Previously imported or duplicate geometry'}
  used.add(original)
  if(zUp.includes(id)){
    const v=mesh.vertices
    for(let i=0;i<v.length;i+=3)[v[i+1],v[i+2]]=[v[i+2],-v[i+1]]
    let y=Infinity
    for(let i=1;i<v.length;i+=3)y=Math.min(y,v[i])
    mesh.position=[0,-y,0]
  }
  const arena=new CurrentArena(mesh)
  try{
    const starts=placements(arena,mesh,idOf(id),8).filter((p,i)=>i%2===0)
    const a=arrange(id,mesh,starts[0])
    const geometry=hash(mesh.vertices,mesh.indices,JSON.stringify(mesh.position))
    if(original!==geometry){
      assert(!used.has(geometry),'Duplicate oriented geometry')
      used.add(geometry)
    }
    store(id+'-mesh',{world:a.world,starts})
    return {id,geometry,original,zUp:zUp.includes(id),triangles:mesh.indices.length/3,starts:starts.map(([a,b])=>[a.pos,b.pos])}
  }finally{arena.free()}
}

await initPhysics()
if(process.argv.includes('--screen')){
  const entries=[]
  for(const s of roster.filter(x=>!x.file.endsWith('.xml'))){
    let result
    try{result=await screen(s)}catch(e){result={id:s.id,excluded:e.message}}
    console.log(s.id,result.triangles??result.excluded)
    entries.push(result)
  }
  store('mesh-check',entries)
}

function spatialSignature(world){
  const a=world.meshes.level.vertices,points=new Set()
  for(let i=0;i<a.length;i+=3)points.add(a.slice(i,i+3).map(x=>Math.round(x*1000)).join(','))
  return new Set(points)
}
function actions(id,i,a,b){
  const rng=random(idOf(id)+'/plan/'+i)
  const angle=Math.atan2(b.pos[2]-a.pos[2],b.pos[0]-a.pos[0])
  return Array.from({length:14},(_,j)=>{
    const theta=angle+1.15*(rng()-.5)
    const speed=1.4+2.9*rng()
    const u=[[0,speed*Math.cos(theta),j%3===1?1.5+rng():.35*rng(),speed*Math.sin(theta)]]
    if(j%2)u.push([60,2.6*rng()-1.3,rng(),2.6*rng()-1.3])
    return u
  })
}
const settings=[
  [{mass:.72},{mass:1.58}],
  [{quadraticDrag:.04},{quadraticDrag:.5}],
  [{bounce:.06,friction:.9},{bounce:.95,friction:.12}],
  [{shear:-6},{shear:6}]
]
if(process.argv.includes('--generate')){
  const unique=[],entries=read(new URL('mesh-check.json',base))
  for(const e of entries.filter(s=>!s.excluded)){
    const {world}=read(new URL(e.id+'-mesh.json',base))
    const vertices=spatialSignature(world)
    const duplicate=unique.find(x=>x.vertices.size===vertices.size&&[...vertices].every(p=>x.vertices.has(p)))
    if(duplicate)e.excluded='Same normalized vertex set as '+duplicate.id
    else unique.push({id:e.id,vertices})
  }
  store('mesh-panel',entries)
  for(const e of entries.filter(s=>!s.excluded)){
    const {world,starts}=read(new URL(e.id+'-mesh.json',base))
    world.meshes.terrain=world.meshes.level
    delete world.meshes.level
    world.bodies[2].asset='terrain'
    const out=[]
    for(const [i,[a,b]] of starts.entries()){
      Object.assign(world.bodies[0],{pos:a.pos})
      Object.assign(world.bodies[1],{pos:b.pos,vel:b.vel})
      const arena=restore(world)
      const plans=actions(e.id,i,a,b)
      for(const [side,physics] of settings[i].entries()){
        const seconds=i%2?3:1.5
        const run=simulate(arena,physics,seconds)
        const demos=plans.slice(0,2).map(plan=>run(plan,true))
        const tests=plans.slice(2).map(plan=>run(plan,false))
        assert.deepEqual(run(plans.at(-1),false),tests.at(-1))
        out.push({start:i,side,seconds,plans,demos,tests})
      }
    }
    store(e.id+'-rows',out)
    console.log(e.id,out.length)
  }
}
