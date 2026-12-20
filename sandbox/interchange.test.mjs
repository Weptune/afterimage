import assert from 'node:assert/strict'
import {readFileSync,readdirSync} from 'node:fs'
import {Quaternion,Vector3} from 'three'
import {coordinates,frames,orientation,degrees} from './src/coordinates.js'
import {registry,importers} from './src/importers.js'
import {describe,project,serializeWorld} from './src/interchange.js'
import {deserialize,serialize} from './src/document.js'
import {embeddedClip} from './src/context.js'
import {removeBody} from './src/systems.js'
import {initPhysics} from './src/physics.js'
import {rollout} from './src/v2.js'

globalThis.ProgressEvent??=class extends Event{constructor(type,props){super(type);Object.assign(this,props)}}
const file=name=>new File([readFileSync('examples/'+name)],name)
const assets=new Map()
const original=JSON.parse(await file('Parcel.aiworld').text())
const open=data=>importers.open([new File([JSON.stringify(data)],'roundtrip.aiworld')])
const near=(a,b)=>assert(a.every((v,i)=>Math.abs(v-b[i])<1e-8),JSON.stringify([a,b]))
assert.deepEqual(coordinates(frames.unreal).position([100,200,300]),[2,3,-1])
assert.deepEqual(coordinates(frames.ros).position([1,2,3]),[-2,3,-1])
assert.deepEqual(coordinates(frames.optical).position([1,2,3]),[1,-2,-3])
assert.deepEqual(coordinates(frames.unity).angular([1,2,3]),[-1,-2,3])
assert.deepEqual(coordinates(frames.mjcf).size([1,2,3]),[1,3,2])
assert.throws(()=>coordinates({metres:1,axes:['x','-x','z']}),/perpendicular/)
for(const angle of [89.99,-89.99,90,-90]){
  const q=orientation([10,angle,34])
  near(orientation(degrees(q)),q)
}
for(const f of Object.values(frames)){
  const c=coordinates(f),q=orientation([28,-47,33]),p=[2,-1,4]
  const rotate=(v,Q)=>new Vector3(...v).applyQuaternion(new Quaternion(...Q)).toArray()
  near(c.position(rotate(p,q)),rotate(c.position(p),c.rotation(q)))
}
const local=registry()
const reader={id:'external',extensions:['rig'],read:async(root,companions)=>{
  assert.equal(companions[0].name,'capture.dat')
  return {world:JSON.parse(await root.text())}
}}
local.register(reader)
assert.throws(()=>local.register({...reader,id:'conflict'}),/duplicate/)
const custom=await local.open([new File([],'capture.dat'),new File([JSON.stringify(original.world)],'Sample.RIG')])
assert.equal(custom.report.adapter,'external')
assert.equal(custom.report.passive,3)
assert.equal(custom.report.tracks,3)
await assert.rejects(importers.open([new File([],'project.unity')]),/Unsupported/)
await assert.rejects(importers.open([file('Parcel.aiworld'),file('bank.afterimage')]),/one main/)
const requires=structuredClone(original)
requires.world.context.requires=['unreal.blueprints']
assert.deepEqual((await importers.read([new File([JSON.stringify(requires)],'test.aiworld')])).report.requires,['unreal.blueprints'])
await assert.rejects(open(requires),/external runtime/)
for(const [mutate,message] of [
  [w=>w.version++,/version/],[w=>w.space='left',/coordinate/],[w=>w.gravity[0]=2,/vertical/],
  [w=>w.entities[0].shape.kind='Mesh',/reference/],[w=>w.entities[0].orientation[0]=1,/quaternion/],
  [w=>w.entities[1].id='ball',/duplicate/],[w=>w.entities[1].link.parent='missing',/Missing parent/],
  [w=>w.context.nodes[0].link={parent:'camera'},/Cyclic/],[w=>w.entities[0].link.confidence=5,/confidence/],
  [w=>w.context.tracks[0].samples[1].time=0,/timestamp/],[w=>w.context.actions[0].entity='foo',/record/],
  [w=>w.context.actions[0].unit='meters',/impulse/],[w=>w.context.tracks[1].samples[0].value.pop(),/XYZ/],
  [w=>w.context.sources[0].id='level',/duplicate/],[w=>w.entities[0].body.drive='unrecognized',/Unknown/]
]){
  const d=structuredClone(original)
  mutate(d.world)
  await assert.rejects(open(d),message)
}

await initPhysics()
const {scene}=await open(original)
assert.deepEqual(JSON.parse(await serializeWorld(scene,assets)),original)
const saved=await serialize(scene,assets)
assert.equal(JSON.parse(saved).afterimage,3)
assert.deepEqual((await deserialize(new Blob([saved]))).scene,scene)
const clip=embeddedClip(scene)
assert.deepEqual(clip.observed,rollout(scene,assets,scene.items[0],[{frame:0,body:clip.actor,impulse:clip.impulse}],clip).trajectory)
scene.items.reverse()
assert.equal(embeddedClip(scene).actor,1)
assert.deepEqual(embeddedClip(scene).observed[0][1],clip.observed[0][0])
removeBody(scene,'ball')
assert.equal(embeddedClip(scene),undefined)
assert.equal(scene.context.actions.length,0)
assert.equal(scene.context.tracks.length,2)
await serializeWorld(scene,assets)

for(const name of readdirSync('examples').filter(n=>n.endsWith('.afterimage'))){
  const loaded=await importers.open([file(name)])
  const copy=await open(JSON.parse(await serializeWorld(loaded.scene,loaded.assets)))
  assert.deepEqual(copy.scene.systems,loaded.scene.systems)
  assert.equal(copy.assets.size,loaded.assets.size)
  for(const [id,a] of copy.assets){
    assert.deepEqual(a.vertices,loaded.assets.get(id).vertices)
    assert.deepEqual(a.indices,loaded.assets.get(id).indices)
  }
  const actor=loaded.scene.items.find(o=>o.dynamic)
  if(actor){
    const path=s=>rollout(s.scene,s.assets,s.scene.items.find(o=>o.id===actor.id),[]).trajectory
    assert.deepEqual(path(copy),path(loaded),name)
  }
}
const obj=new File(['o ramp\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n'],'test.obj')
const mesh=await importers.open([obj],{mode:'object',base:custom})
assert.equal(custom.scene.items.length,2)
assert.equal(mesh.assets.size,1)
assert.equal(mesh.scene.items.length,3)
assert.deepEqual(mesh.scene.context.tracks,custom.scene.context.tracks)
assert.equal(project(describe(mesh.scene),mesh.assets).items[2].kind,'Mesh')
console.log('World interchange passed. Frames, IDs, bad inputs, custom adapter, recordings, legacy assets and replay parity.')
