import {Vector3} from 'three'
import {ext,formats,place,stem,unpack} from './import.js'
import {readDocument,validate} from './document.js'
import {readMJCF} from './mjcf.js'
import {emptyContext} from './context.js'
import {frames} from './coordinates.js'
import {describe,readWorld,project,report} from './interchange.js'
import {nativeSource} from './mujoco-package.js'

// Trusted application modules register readers. Uploaded data cannot install code.
export function registry(){
  const readers=new Map(),names=new Set()
  function register(adapter){
    const {id,extensions,read}=adapter
    if(typeof id!=='string'||!id||names.has(id)||typeof read!=='function'||!Array.isArray(extensions)||
      !extensions.length||new Set(extensions).size!==extensions.length||
      extensions.some(k=>typeof k!=='string'||!/^[a-z0-9]+$/.test(k)||readers.has(k)))
      throw Error('Invalid or duplicate importer registration.')
    names.add(id)
    for(const k of extensions)readers.set(k,adapter)
  }
  function roots(files){
    return Array.from(files).filter(f=>readers.has(ext(f.name)))
  }
  function adapter(file){return readers.get(ext(file.name))}
  async function read(files,options={}){
    const list=Array.from(files),file=options.root??roots(list)[0]
    const reader=file&&adapter(file)
    if(!reader||!list.includes(file))throw Error('Unsupported source. Select a saved world, a supported mesh or simple MuJoCo XML.')
    const companions=list.filter(f=>f!==file&&(!reader.placement||!adapter(f)))
    if(!options.root&&roots(list).length!==1)throw Error('Choose one main file.')
    const {world,assets=new Map()}=await reader.read(file,companions,options)
    if(!(assets instanceof Map))throw Error('Expected a local asset map.')
    return {assets,world,report:{...report(world),adapter:reader.id}}
  }
  async function open(files,options={}){
    const packet=await read(files,options)
    return {...packet,scene:project(packet.world,packet.assets)}
  }
  return {register,roots,adapter,read,open}
}

const tag=(scene,items,kind,name,warning,extra={})=>{
  const context=scene.context??=emptyContext()
  const id=crypto.randomUUID()
  context.sources.push({id,kind,name,...extra})
  if(!context.warnings.includes(warning))context.warnings.push(warning)
  items.forEach((item,k)=>item.link={source:id,key:String(k)})
}
export const importers=registry()
importers.register({
  id:'document',extensions:['afterimage','json','aiworld'],
  async read(file){
    const data=JSON.parse(await file.text())
    if(data?.world||ext(file.name)==='aiworld')return readWorld(data)
    if(data?.format==='afterimage-clip-1')throw Error('Use V2 Compare → Open clip in the matching world.')
    const {scene,assets}=await readDocument(data)
    return {world:describe(scene),assets}
  }
})
importers.register({
  id:'mjcf',extensions:['xml','mjcf'],
  async read(file,companions,options){
    if(options.native)return nativeSource(file,companions)
    const scene=readMJCF(await file.text())
    tag(scene,scene.items,'mjcf',file.name,'MJCF converted to Rapier. Review contacts, mass and launch speed.',
      {frame:frames.mjcf})
    return {world:describe(scene)}
  }
})
importers.register({
  id:'mesh',extensions:formats,placement:true,
  async read(file,companions,{mode='world',unit='1',split=true,origin=new Vector3(),base}){
    if(!['world','object'].includes(mode)||unit!=='fit'&&!(Number.isFinite(+unit)&&+unit>0))
      throw Error('Invalid import mode or scale.')
    if(mode==='object'&&!base)throw Error('Adding an object requires a destination scene.')
    const source=await unpack([file,...companions],split)
    const entries=place(source,mode,unit,origin)
    const scene=mode==='object'?structuredClone(base.scene):{name:stem(file.name),items:[],floor:true,gravity:9.81}
    const assets=new Map(mode==='object'?base.assets:[])
    const items=entries.map(e=>e.item)
    for(const {asset,item} of entries)assets.set(item.asset,asset)
    scene.items.push(...items)
    tag(scene,items,ext(file.name),file.name,
      'Mesh transforms baked. Original scripts, animations, joints and physics are omitted.',
      {extensions:{placement:{mode,unit,split,origin:origin.toArray()}}})
    validate(scene,assets)
    return {world:describe(scene),assets}
  }
})
