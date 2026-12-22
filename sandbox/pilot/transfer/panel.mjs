// Scene construction is independent of all candidate outcomes and checkpoints.
import assert from 'node:assert/strict'
import {readFileSync,mkdirSync,writeFileSync} from 'node:fs'
import {initPhysics} from '../../src/physics.js'
import {hash,root,loadMesh,sources,importGeometry,CurrentArena} from '../unfamiliar/physics.mjs'
import {placements} from '../unfamiliar/generate.mjs'

export const cache=new URL('../../test-output/transfer/',import.meta.url)
export const evidence=new URL('../../../docs/evidence/afterimage-cross-engine/',import.meta.url)
export const read=url=>JSON.parse(readFileSync(url))
export const digest=obj=>hash(JSON.stringify(obj))
export const write=(url,obj)=>writeFileSync(url,JSON.stringify(obj,null,2)+'\n')
const extra=read(new URL('../afterimage-fresh-delivery/sources.json',evidence)).filter(x=>!x.excluded)
export const controls={seconds:1,count:24,min:.4,max:6.6,spread:65,down:-.5,up:4.5}
export const seeds=[12071,22147,33113]
export const engines=['mujoco','rapier']
export function random(key){
  let x=parseInt(hash('paired-v1/'+key).slice(0,8),16)
  return ()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296}
}
export async function meshFor(id){
  const entry=sources.find(x=>x.id===id)
  if(entry)return loadMesh(entry)
  const data=readFileSync(new URL('fresh-v1/'+id+'.gltf',root))
  assert.equal(hash(data),extra.find(x=>x.id===id).geometry_sha256)
  return importGeometry([new File([data],id+'.gltf')])
}
const box=(pos,size)=>({pos,size})
const round=x=>Math.round(x*1e6)/1e6
export function generated(split,i){
  const id=split+'-'+i,r=random(id)
  const start=[-1.4,.21,r()-.5],goal=[.55+r()*1.15,.26+.48*r(),r()-.5]
  const boxes=[box([0,-.1,0],[10,.2,10])]
  const kind=['open','gate','hurdle','baffle'][i%4]
  const mid=(start[2]+goal[2])*.5
  if(kind==='gate'){
    const gap=.61+r()*.65
    for(const side of [-1,1])boxes.push(box([-.2,.56,mid+side*(1+gap/2)],[.22,1.12,2]))
  }
  if(kind==='hurdle'){
    const h=.12+.48*r()
    boxes.push(box([-.22,h/2,mid],[.24,h,2.6]))
  }
  if(kind==='baffle')boxes.push(box([-.15,.48,mid+(r()>.5?1:-1)*(.25+.36*r())],[.35,.96,.94]))
  // Both signs of transverse target motion stay in the same split.
  return {id,kind,split,patches:[{boxes,start,goal,velocity:[0,0,.55+r()*.7]}],
    gravity:round(7+5*r()),friction:round(.08+.39*r()),bounce:round(.12+.44*r())}
}

// Both engines receive identical box dimensions. Full triangles are a separate
// Rapier-only stress test. Do not treat convex hulls as equivalent to a room.
function patch(arena,pair){
  const [a,b]=pair,start=a.pos,goal=b.pos,center=start.map((x,i)=>(x+goal[i])/2)
  const boxes=[],cell=.4,base=start[1]-.21,bottom=base-1.25
  for(let i=-7;i<=7;i++){
    let left=-7,last=null
    const x=center[0]+i*cell
    for(let j=-7;j<=8;j++){
      const z=center[2]+j*cell
      const hit=j===8?null:arena.ground(x,z,base+.85,1.95)
      let h=hit===null?null:base+Math.round((hit-base)*20)/20
      // Cap only cells overlapping an initial sphere. Never move the bodies
      // or reject a start based on the outcome of a trial.
      for(const p of [start,goal])if(h!==null&&Math.abs(x-p[0])<=cell/2+.18&&Math.abs(z-p[2])<=cell/2+.18)
        h=Math.min(h,p[1]-.19)
      if(h!==last){
        if(last!==null)boxes.push(box([x,(last+bottom)/2,center[2]+(left+j-1)*cell/2],
          [cell,last-bottom,(j-left)*cell]))
        left=j
        last=h
      }
    }
  }
  assert(boxes.length>0)
  return {boxes,start,goal,velocity:b.vel}
}

export function tasks(world){
  const output=[]
  for(const [j,p] of world.patches.entries()){
    for(const sign of [-1,1]){
      const velocity=p.velocity.map(v=>v*sign)
      for(const kind of ['hit','near','push']){
        const rules=kind==='near'?[{kind:'near',target:1,value:.65}]:[{kind:'hit',target:1}]
        if(kind==='push')rules.push({kind:'move',targets:[1],count:1,value:.6})
        const angle=Math.atan2(p.goal[2]-p.start[2],p.goal[0]-p.start[0])*180/Math.PI
        output.push({key:[world.id,j,sign,kind].join('/'),id:world.id,split:world.split,kind,
          start:p.start,target:p.goal,velocity,boxes:p.boxes,gravity:world.gravity,
          friction:world.friction,bounce:world.bounce,goal:{actor:0,rules},
          params:{...controls,heading:angle}})
      }
    }
  }
  return output
}

export async function build(){
  await initPhysics()
  const worlds=[]
  for(const [split,n] of [['train',64],['validation',8],['paired',24]])
    for(let i=0;i<n;i++)worlds.push(generated(split,i))
  const geometries=new Set()
  for(const {id} of [...sources,...extra]){
    const mesh=await meshFor(id)
    const geometry=hash(mesh.vertices,mesh.indices,JSON.stringify(mesh.position))
    assert(!geometries.has(geometry))
    geometries.add(geometry)
    const arena=new CurrentArena(mesh)
    try{
      const pairs=placements(arena,mesh,'cross-engine-launch-v1/'+id,4)
      const patches=[pairs[0],pairs[2]].map(pair=>patch(arena,pair))
      worlds.push({id,kind:'import',split:['terraces','lounge'].includes(id)?'preview':'imported',
        geometry,triangles:mesh.indices.length/3,patches,gravity:9.81,friction:.3,bounce:.28})
    }finally{arena.free()}
  }
  const seen=new Set()
  for(const w of worlds)for(const p of w.patches){
    const key=digest([p.start,p.goal,p.boxes])
    assert(!seen.has(key))
    seen.add(key)
  }
  assert.equal(geometries.size,20)
  assert.equal(new Set(worlds.map(w=>w.id)).size,worlds.length)
  const manifest={version:1,controls,seeds,engines,probes:7,candidates:4096,checks:16,replay:1,
    worlds:worlds.map(w=>({id:w.id,kind:w.kind,split:w.split,geometry:w.geometry,
      triangles:w.triangles,cases:tasks(w).length,sha256:digest(tasks(w))}))}
  mkdirSync(cache,{recursive:true})
  mkdirSync(evidence,{recursive:true})
  const lock=new URL('manifest.json',evidence)
  if(process.argv.includes('--freeze')){
    writeFileSync(lock,JSON.stringify(manifest,null,2)+'\n',{flag:'wx'})
  }else assert.deepEqual(JSON.parse(JSON.stringify(manifest)),read(lock))
  writeFileSync(new URL('worlds.json',cache),JSON.stringify(worlds))
  console.log('Verified',worlds.length,'worlds',worlds.flatMap(tasks).length,'paired requests')
}

export function load(){
  const worlds=read(new URL('worlds.json',cache))
  const manifest=read(new URL('manifest.json',evidence))
  assert.equal(manifest.worlds.length,worlds.length)
  for(const [i,w] of worlds.entries()){
    const lock=manifest.worlds[i]
    assert.equal(w.geometry,lock.geometry)
    assert.equal(w.split,lock.split)
    assert.equal(digest(tasks(w)),lock.sha256)
  }
  return worlds
}
if(process.argv.includes('--build'))await build()
