import {isRound,ROLL} from './solids.js'
import {decide,group as things} from './understand.js'
import * as T from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js'
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js'
import { MTLLoader } from 'three/addons/loaders/MTLLoader.js'
import { STLLoader } from 'three/addons/loaders/STLLoader.js'
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js'
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js'
import { ColladaLoader } from 'three/addons/loaders/ColladaLoader.js'
import { ThreeMFLoader } from 'three/addons/loaders/3MFLoader.js'
import { draco } from './draco.js'
import { make,shapes } from './world.js'

export const formats=['glb','gltf','obj','fbx','stl','ply','dae','3mf']
export const ext=name=>name.toLowerCase().split('.').pop()
export const stem=name=>name.replace(/\.[^.]+$/,'').slice(0,80)
const positive=x=>Number.isFinite(x)&&x>0&&x<=10000
const triple=a=>Array.isArray(a)&&a.length===3&&a.every(x=>Number.isFinite(x)&&Math.abs(x)<=10000)
const maxBytes=128*1024**2
const rgb=c=>typeof c==='string'&&/^#[\da-f]{6}$/i.test(c)

export function validate(scene,assets) {
  const ids=new Set()
  if(!(typeof scene.name==='string'&&Number.isFinite(scene.gravity)&&Math.abs(scene.gravity)<=100&&typeof scene.floor==='boolean'&&Array.isArray(scene.items)&&scene.items.length<=1500))throw Error('Invalid world settings or more than 1,500 bodies.')
  for(const i of scene.items){
    if(typeof i.id!=='string'||!i.id||ids.has(i.id)||typeof i.name!=='string'||typeof i.dynamic!=='boolean'
      ||typeof i.kind!=='string'||(i.detail!==undefined&&typeof i.detail!=='string')
      ||!(i.kind==='Mesh' ? assets.has(i.asset) : Object.hasOwn(shapes,i.kind)&&!i.asset)
      ||!(rgb(i.color)||(i.kind==='Mesh'&&i.color===null))||![i.pos,i.rot,i.vel,i.size].every(triple)
      ||!i.size.every(positive)||![i.friction,i.bounce].every(x=>Number.isFinite(x)&&x>=0&&x<=1)
      ||!positive(i.mass)||i.drag!==undefined&&!(Number.isFinite(i.drag)&&i.drag>=0&&i.drag<=20)||i.spread!==undefined&&!(Number.isFinite(i.spread)&&i.spread>=.02&&i.spread<=3)||i.cavity!==undefined&&(!triple(i.cavity)||i.cavity.some(v=>Math.abs(v)>1))||i.kind==='Ball'&&new Set(i.size).size!==1
      ||['Cylinder','Cone'].includes(i.kind)&&i.size[0]!==i.size[2]) throw Error('Invalid rigid body in world.')
    ids.add(i.id)
  }
}

// Keep referenced buffers and textures local. Unrelated selected files never enter a save.
async function parse(files) {
  const [file]=files, suffix=ext(file.name)
  const manager=new T.LoadingManager()
  const used=new Set([file]), urls=new Map(),missing=new Set()
  manager.setURLModifier(url=>{
    if(/^(blob:|data:)/i.test(url))return url
    const name=decodeURIComponent(url.split(/[?#]/)[0]).split(/[\\/]/).pop()
    const match=files.find(f=>f.name===name)
    if(!match){missing.add(name);throw Error('Select '+name+' alongside the model. External URLs are disabled.')}
    used.add(match)
    if(!urls.has(match))urls.set(match,URL.createObjectURL(match))
    return urls.get(match)
  })
  manager.onError=url=>missing.add(url.slice(0,80))
  let root, geometry
  try {
    const bytes=await file.arrayBuffer()
    const text=()=>new TextDecoder().decode(bytes)
    switch(suffix){
      case 'glb':case 'gltf': {
        root=(await new GLTFLoader(manager).setMeshoptDecoder(MeshoptDecoder).setDRACOLoader(draco).parseAsync(bytes,'')).scene
        break
      }
      case 'obj': {
        const loader=new OBJLoader(manager)
        const mtl=files.find(f=>ext(f.name)==='mtl')
        if(mtl){used.add(mtl);loader.setMaterials(new MTLLoader(manager).parse(await mtl.text(),''))}
        root=loader.parse(text());break
      }
      case 'fbx':root=new FBXLoader(manager).parse(bytes,'');break
      case 'dae':root=new ColladaLoader(manager).parse(text(),'').scene;break
      case '3mf':root=new ThreeMFLoader(manager).parse(bytes);break
      case 'stl':geometry=new STLLoader().parse(bytes);break
      case 'ply':geometry=new PLYLoader().parse(bytes);break
      default:throw Error('Unsupported model format.')
    }
    if(geometry){
      if(suffix==='ply'&&!geometry.index)throw Error('PLY needs triangular faces. Point clouds cannot collide.')
      root=new T.Mesh(geometry,new T.MeshStandardMaterial({color:geometry.attributes.color?0xffffff:0xb1c2df,vertexColors:!!geometry.attributes.color}))
    }
    if(missing.size)throw Error('Missing or unreadable resource. Include '+[...missing][0]+' with the model.')
    return {root,files:[...used]}
  }finally{
    for(const url of urls.values())URL.revokeObjectURL(url)
  }
}

// Bake hierarchy transforms into the triangles once. The same points drive rendering and collision.
export async function unpack(files,split){
  if(files.reduce((sum,f)=>sum+f.size,0)>maxBytes)throw Error('Keep each import under 128 MiB.')
  const parsed=await parse(files)
  const meshes=[]
  let total=0
  parsed.root.updateMatrixWorld(true)
  parsed.root.traverseVisible(o=>{
    if(!o.isMesh||!o.geometry.attributes.position?.count)return
    const count=o.isInstancedMesh?o.count:1
    const g=o.geometry
    total+=count*(g.index?.count??g.attributes.position.count)
    // Things collide through simplified shapes, so only drawing has to cope with the detail.
    if(total>(split==='things'?12e6:3e6))throw Error('This model exceeds '+(split==='things'?'four million':'one million')+' triangles. Simplify it before import.')
    for(let j=0;j<count;j++){
      const matrix=o.matrixWorld.clone()
      if(o.isInstancedMesh){
        const inst=new T.Matrix4()
        o.getMatrixAt(j,inst)
        matrix.multiply(inst)
      }
      const geo=g.clone()
      const p=geo.attributes.position
      const verts=new T.Float32BufferAttribute(new Float32Array(p.count*3),3)
      for(let i=0;i<p.count;i++)verts.setXYZ(i,p.getX(i),p.getY(i),p.getZ(i))
      geo.setAttribute('position',verts)
      geo.applyMatrix4(matrix)
      if(matrix.determinant()<0){
        const idx=geo.index?Array.from(geo.index.array):Array.from({length:p.count},(_,k)=>k)
        for(let k=0;k<idx.length;k+=3)[idx[k],idx[k+1]]=[idx[k+1],idx[k]]
        geo.setIndex(idx)
      }
      if(!geo.attributes.normal)geo.computeVertexNormals()
      const mesh=new T.Mesh(geo,o.material)
      mesh.name=o.name||o.parent?.name||stem(files[0].name)
      mesh.castShadow=mesh.receiveShadow=true
      const path=[]
      for(let n=o;n&&n!==parsed.root;n=n.parent)path.push({name:n.name,id:n.uuid+(n===o&&o.isInstancedMesh?j:''),
        primitives:n!==o&&n.children.length>1&&n.children.every(c=>c.isMesh&&c.name.startsWith(n.children[0].name.replace(/_\d+$/,'')))})
      mesh.userData={path}
      meshes.push(mesh)
    }
  })
  if(!meshes.length)throw Error('No visible triangle meshes found.')
  if(split&&meshes.length>1500)throw Error('More than 1,500 parts. Import as one object instead.')
  const sorted=split==='things'?things(meshes,stem(files[0].name)):(split?meshes.map(m=>[m]):[meshes]).map(m=>({name:m[0].name,meshes:m}))
  const parts=sorted.map(({name,meshes:group,frame})=>{
    const model=new T.Group()
    model.add(...group)
    const bounds=new T.Box3().setFromObject(model)
    const center=bounds.getCenter(new T.Vector3())
    const size=bounds.getSize(new T.Vector3()).toArray().map(n=>Math.max(n,.0001))
    const vertices=[], indices=[]
    for(const mesh of group){
      const g=mesh.geometry
      g.translate(-center.x,-center.y,-center.z)
      const offset=vertices.length/3
      for(const val of g.attributes.position.array)vertices.push(val)
      if(g.index)for(const i of g.index.array)indices.push(offset+i)
      else for(let i=0;i<g.attributes.position.count;i++)indices.push(offset+i)
    }
    if(indices.length%3||indices.some(i=>i>=vertices.length/3)||!vertices.every(Number.isFinite))throw Error('Invalid triangles in model.')
    return {model,name,...(frame?{frame}:{}),center,size,vertices:new Float32Array(vertices),indices:new Uint32Array(indices)}
  })
  return {parts,split,files:parsed.files}
}

export function place(source,mode,unit,origin){
  const bounds=new T.Box3()
  for(const p of source.parts)bounds.union(new T.Box3().setFromCenterAndSize(p.center,new T.Vector3(...p.size)))
  const extent=bounds.getSize(new T.Vector3())
  const scale=unit==='fit'?(mode==='world'?10:1.6)/Math.max(...extent.toArray()):Number(unit)
  const ref=bounds.getCenter(new T.Vector3())
  ref.y=bounds.min.y
  return source.parts.map((part,i)=>{
    const pos=part.center.clone().sub(ref).multiplyScalar(scale).add(origin)
    const size=part.size.map(n=>Math.max(.0001,n*scale))
    const thin=Math.min(...size)<.002
    const id=crypto.randomUUID()
    return {asset:{...part,source,i},item:make('Mesh',pos.toArray(),{name:part.name.slice(0,80),size,
      asset:id,color:null,dynamic:mode==='object'&&!thin,box:false})}
  })
}

// Place a scene that has been read into things. Returns what was decided with the bodies.
export async function placeThings(source,format,unit,tick){
  const found=await decide(source.parts,format,unit,tick)
  const entries=place(source,'world',found.unit,new T.Vector3())
  entries.forEach(({item},i)=>{
    const t=found.things[i]
    Object.assign(item,{name:t.name,dynamic:t.moves,mass:t.mass,...(t.moves?{pieces:true}:{}),...(isRound(source.parts[i])?{drag:ROLL}:{}),...(t.flat?{box:true}:{}),...(t.cavity?{cavity:t.cavity}:{})})
  })
  return {entries,found}
}

async function encode(file) {
  if(typeof FileReader!=='undefined')return new Promise((resolve,reject)=>{
    const r=new FileReader()
    r.onload=()=>resolve({name:file.name,type:file.type,data:r.result.split(',')[1]})
    r.onerror=reject
    r.readAsDataURL(file)
  })
  const bytes=new Uint8Array(await file.arrayBuffer()), chunks=[]
  for(let i=0;i<bytes.length;i+=32768)chunks.push(String.fromCharCode(...bytes.subarray(i,i+32768)))
  return {name:file.name,type:file.type,data:btoa(chunks.join(''))}
}

export async function serialize(scene,assets){
  validate(scene,assets)
  return JSON.stringify({afterimage:1,scene,...await packAssets(scene,assets)})
}

export async function packAssets(scene,assets){
  const sources=[],mapping=new Map(),refs=[]
  for(const id of new Set(scene.items.map(i=>i.asset).filter(Boolean))){
    const {source,i}=assets.get(id)
    if(!mapping.has(source)){
      mapping.set(source,sources.length)
      sources.push({split:source.split,files:await Promise.all(source.files.map(encode))})
    }
    refs.push({id,source:mapping.get(source),i})
  }
  return {sources,refs}
}

export async function deserialize(file){
  const {afterimage,scene,sources,refs}=JSON.parse(await file.text())
  if(afterimage!==1||!Array.isArray(sources)||!Array.isArray(refs))throw Error('Expected an Afterimage world.')
  const assets=await unpackAssets({sources,refs})
  validate(scene,assets)
  return {scene,assets}
}

export async function unpackAssets({sources,refs}){
  if(!Array.isArray(sources)||!Array.isArray(refs)||sources.length>1500||refs.length>1500)
    throw Error('Invalid asset table.')
  const assets=new Map(),ids=new Set(),referenced=new Set()
  for(const r of refs){
    if(typeof r?.id!=='string'||!r.id||ids.has(r.id)||!Number.isInteger(r.source)||!sources[r.source])
      throw Error('Invalid or duplicate asset reference.')
    ids.add(r.id)
    referenced.add(r.source)
  }
  if(referenced.size!==sources.length)throw Error('Unreferenced asset source.')
  for(const [index,entry] of sources.entries()){
    if(!Array.isArray(entry?.files)||!entry.files.length||typeof entry.split!=='boolean'&&entry.split!=='things'||
      entry.files.some(f=>typeof f?.name!=='string'||typeof f.data!=='string')||
      entry.files.reduce((n,f)=>n+Math.floor(f.data.length*3/4),0)>maxBytes+entry.files.length*2)
      throw Error('Invalid or oversized embedded asset.')
    const files=entry.files.map(f=>new File([Uint8Array.from(atob(f.data),c=>c.charCodeAt(0))],f.name,{type:f.type}))
    const source=await unpack(files,entry.split)
    for(const {id,i} of refs.filter(r=>r.source===index)){
      if(!Number.isInteger(i)||!source.parts[i])throw Error('Missing saved part.')
      assets.set(id,{...source.parts[i],source,i})
    }
  }
  return assets
}
