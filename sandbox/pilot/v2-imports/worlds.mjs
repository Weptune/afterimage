import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {initPhysics} from '../../src/physics.js'
import {make} from '../../src/world.js'
import {loadMesh,importGeometry,hash,root,sources,CurrentArena} from '../unfamiliar/physics.mjs'
import {placements} from '../unfamiliar/generate.mjs'
import {random,digest} from '../diverse/protocol.mjs'
import {layout} from '../gen2-data/design.mjs'
import {arena} from '../diverse/arenas.mjs'

const here=fileURLToPath(new URL('.',import.meta.url))
export const doc=resolve(here,'../../../docs/evidence/afterimage-v2-imports')
export const cache=resolve(here,'../../test-output/v2-imports')
export const json=p=>JSON.parse(readFileSync(p))
export const write=(name,obj)=>writeFileSync(join(doc,name),JSON.stringify(obj,null,2)+'\n')
const previous=resolve(doc,'../afterimage-fresh-delivery')
const extra=json(join(doc,'sources.json'))
export const panel=[
  ...extra.filter(x=>!x.excluded).map(s=>({...s,group:'new'})),
  ...sources.map(s=>({...s,group:'archive-1'})),
  ...json(join(previous,'sources.json')).filter(s=>!s.excluded).map(s=>({...s,group:'archive-2'}))]
export async function load(s){
  if(s.group==='archive-1')return loadMesh(s)
  const name=s.id+'.gltf'
  const bytes=readFileSync(s.group==='new'?join(cache,name):new URL('fresh-v1/'+name,root))
  assert.equal(hash(bytes),s.geometry??s.geometry_sha256)
  return importGeometry([new File([bytes],name)])
}
function geom(m){return hash(m.vertices,m.indices,JSON.stringify(m.position))}
export function build(mesh,entry,index){
  const [a,b]=entry.starts[index]
  const id=entry.id
  const rand=random('v2-imports/actions/'+id+'/'+index)
  const variant=['solo','moving','contact'][index]
  const lo=[Infinity,Infinity,Infinity],hi=lo.map(x=>-x)
  mesh.vertices.forEach((v,i)=>{lo[i%3]=Math.min(lo[i%3],v);hi[i%3]=Math.max(hi[i%3],v)})
  const size=hi.map((v,i)=>Math.max(.001,v-lo[i]))
  const assets=new Map([['level',{...mesh,size}]])
  const ground=make('Mesh',mesh.position,{id:'level',asset:'level',dynamic:false,size,friction:mesh.friction,bounce:mesh.bounce})
  const [x,y,z]=a.pos
  const theta=Math.atan2(b.pos[2]-z,b.pos[0]-x)+(index===2?entry.turn:0)
  const vec=(length,up,offset=0)=>[length*Math.cos(theta+offset),up,length*Math.sin(theta+offset)]
  const actor=make(index===1?'Box':'Ball',[x,y+(index===0?.48:index===1?.1:.04),z],
    {id:'actor',size:index===1?[.2,.2,.2]:[.34,.34,.34],friction:.18,bounce:.28})
  const items=[actor]
  if(index===1)items.unshift(make('Cylinder',b.pos,{id:'crossing',size:[.2,.21,.2],vel:b.vel,mass:.75}))
  if(index===2){
    // Two unsupported targets fall alongside the ball. Discard interpenetrating
    // placements by initial clearance only, before any test impulse is applied.
    const a=new CurrentArena(mesh)
    try{
      for(const [k,len] of [.55,1.04].entries()){
        const v=vec(len,0)
        const pos=actor.pos.map((p,i)=>p+v[i])
        if(!a.clear(pos))throw Error('obstructed contact start')
        items.push(make(k?'Box':'Ball',pos,{id:'target'+k,size:k?[.19,.19,.19]:[.31,.31,.31],mass:k?.7:.5}))
      }
    }finally{a.free()}
  }
  const world={name:id,items:[...items,ground],gravity:9.81,floor:false}
  const body=items.indexOf(actor)
  const plan=(h,u,angle)=>[{body,frame:0,impulse:vec(h,u,angle)}]
  const demo=plan(2.7+rand()*.65,index===2?.1:1.3,.13+rand()*.12)
  const actions=[plan(3.65,index===2?.02:.3,0),plan(2.25,1.35,-.43),plan(2.95,.3,.48),
    [...plan(2.05,1.1,-.2),{frame:6,body,impulse:vec(1.2,.45,1.15)}]]
  return {variant,world,assets,actor,body,demo,actions}
}
export async function checked(entry){
  const m=await load(panel.find(x=>x.id===entry.id))
  assert.equal(geom(m),entry.geometry)
  return m
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  await initPhysics()
  const seen=new Set()
  const train=json(resolve(cache,'../gen2-data-v1/train/d24p0/manifest.json'))
  const trainMeshes=new Set()
  for(let i=0;i<240;i++){
    const a=await arena(layout('train',i))
    assert.equal(a.geometry,train.blocks['b'+Math.floor(i/120)+'-r0'].geometry[i%120])
    const asset=[...a.assets.values()][0]
    trainMeshes.add(digest([[...asset.vertices],[...asset.indices]]))
  }
  const worlds=[]
  for(const s of panel){
    const mesh=await load(s)
    assert(!trainMeshes.has(digest([[...mesh.vertices],[...mesh.indices]])))
    const geometry=geom(mesh)
    assert(!seen.has(geometry))
    seen.add(geometry)
    const ar=new CurrentArena(mesh)
    const row={id:s.id,group:s.group,url:s.url,geometry,triangles:mesh.indices.length/3,starts:[]}
    try{
      const pairs=placements(ar,mesh,'v2-imports/1/'+s.id,32)
      const raised=([x,y,z],h)=>ar.clear([x,y+h,z])
      for(const [k,h] of [.48,.1,.04].entries()){
        outer:for(let j=k%2;j<pairs.length;j+=2){
          const p=pairs[j][0].pos
          if(!raised(p,h)||row.starts.some(([i])=>i.pos===p))continue
          if(k===2){
            const heading=Math.atan2(pairs[j][1].pos[2]-p[2],pairs[j][1].pos[0]-p[0])
            for(let i=0;i<16;i++){
              const turn=i*Math.PI/8
              if([.55,1.04].every(d=>ar.clear([p[0]+d*Math.cos(heading+turn),p[1]+h,p[2]+d*Math.sin(heading+turn)]))){
                row.turn=turn
                row.starts.push(pairs[j])
                break outer
              }
            }
          }else{row.starts.push(pairs[j]);break}
        }
        assert(row.starts[k],s.id+' '+k)
      }
      build(mesh,row,2)
      worlds.push(row)
      console.log(s.id,row.triangles)
    }finally{ar.free()}
  }
  const manifest={trained:trainMeshes.size,worlds}
  if(existsSync(join(doc,'worlds.json')))assert.deepEqual(JSON.parse(JSON.stringify(manifest)),json(join(doc,'worlds.json')))
  else write('worlds.json',manifest)
}
