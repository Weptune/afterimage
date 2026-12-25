// Opening someone's scene: a room arrives as things that can move, whether or not its parts have names.
import assert from 'node:assert/strict'
import * as T from 'three'
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js'
import {initPhysics} from './src/physics.js'
import {unpack,placeThings,serialize,deserialize} from './src/import.js'
import {kindOf,words} from './src/understand.js'
import {settle} from './src/settle.js'

const box=(w,h,d,x,y,z)=>new T.BoxGeometry(w,h,d).toNonIndexed().translate(x,y,z)
const lathe=(p,x,y,z)=>new T.LatheGeometry(p.map(q=>new T.Vector2(...q)),24).toNonIndexed().translate(x,y,z)
const legs=(w,d,h,t,x,z)=>[[-1,-1],[1,-1],[-1,1],[1,1]].map(([a,b])=>box(t,h,t,x+a*(w/2-t),h/2,z+b*(d/2-t)))
const G=.02 // the floor's top
const lift=(list,y=G)=>list.map(g=>g.translate(0,y,0))
export const room=()=>[
  ['Floor',[box(5,.1,4,0,G-.05,0)]],['Wall_North',[box(5,2.5,.1,0,1.25,-2.05)]],['Wall_West',[box(.1,2.5,4,-2.55,1.25,0)]],
  ['Table',lift([box(1.4,.05,.8,0,.735,0),...legs(1.4,.8,.71,.06,0,0)])],
  ['Chair',lift([box(.45,.04,.45,.2,.46,.75),box(.45,.5,.04,.2,.73,.955),...legs(.45,.45,.44,.04,.2,.75)])],
  ['Mug',lift([lathe([[0,0],[.04,0],[.045,.1],[.04,.1],[.036,.006],[0,.006]],.4,.76,.1)])],
  ['Bowl',lift([lathe([[0,0],[.12,0],[.24,.14],[.23,.14],[.11,.012],[0,.012]],-.3,.76,0)])],
  ['Football',lift([new T.SphereGeometry(.11,24,16).toNonIndexed().translate(1.6,.11,.6)])],
  ['Pendant_Lamp',lift([lathe([[0,0],[.2,0],[.05,.2],[0,.2]],0,1.7,0)])],
]
// A small GLB writer. nodes: [name, geometry, parent name or null]
export function glb(nodes,scale=1){
  const bin=[],views=[],accessors=[],meshes=[],list=[];let at=0
  for(const [name,g,parent] of nodes){
    const node={...(name?{name}:{})}
    if(g){
      const p=new Float32Array(g.attributes.position.array).map(v=>v*scale),lo=[1e9,1e9,1e9],hi=[-1e9,-1e9,-1e9]
      p.forEach((v,i)=>{lo[i%3]=Math.min(lo[i%3],v);hi[i%3]=Math.max(hi[i%3],v)})
      views.push({buffer:0,byteOffset:at,byteLength:p.byteLength});accessors.push({bufferView:views.length-1,componentType:5126,count:p.length/3,type:'VEC3',min:lo,max:hi})
      bin.push(Buffer.from(p.buffer));at+=p.byteLength
      meshes.push({primitives:[{attributes:{POSITION:accessors.length-1}}]});node.mesh=meshes.length-1
    }
    list.push(node);if(parent)(list.find(n=>n.name===parent).children??=[]).push(list.length-1)
  }
  const kids=new Set(list.flatMap(n=>n.children??[]))
  const text=JSON.stringify({asset:{version:'2.0'},scene:0,scenes:[{nodes:list.map((_,i)=>i).filter(i=>!kids.has(i))}],nodes:list,meshes,accessors,bufferViews:views,buffers:[{byteLength:at}]})
  const json=Buffer.from(text.padEnd(Math.ceil(text.length/4)*4)),w=(...n)=>Buffer.from(new Uint32Array(n).buffer)
  return Buffer.concat([w(0x46546c67,2,28+json.length+at,json.length,0x4e4f534a),json,w(at,0x004e4942),...bin])
}
const file=b=>new File([b],'room.glb')
export async function open(data,name='room.glb',unit='auto'){
  const source=await unpack([new File([data],name)],'things'),{entries,found}=placeThings(source,name.split('.').pop(),unit)
  const assets=new Map(entries.map(e=>[e.item.asset,e.asset])),scene={name:'Room',items:entries.map(e=>e.item),floor:true,gravity:9.81}
  const held=settle(scene,assets)
  return {scene,assets,found,held}
}
const moving=r=>r.scene.items.filter(i=>i.dynamic).map(i=>i.name).sort()

assert.deepEqual(words('SM_CoffeeTable_LOD0.002'),['coffee','table'])
assert.equal(kindOf('Bottles_03').word,'bottle')
assert.equal(kindOf('Wall-North').fixed,true)
await initPhysics()

// One node per part, grouped under named parents, as most editors export.
const parts=room().flatMap(([name,list])=>list.length===1?[[name,list[0],null]]:[[name,null,null],...list.map((g,i)=>[name+(i?'_leg_'+i:'_top'),g,name])])
const named=await open(glb(parts))
console.log(named.scene.items.map(i=>i.name+(i.dynamic?' *'+i.mass:'')).join(', '),named.held,named.found.unitFrom)
assert.equal(named.scene.items.length,9)
assert.deepEqual(moving(named),['Bowl','Chair','Football','Mug','Table'])
assert.deepEqual(named.held.map(h=>h.name),['Pendant lamp'])
assert(named.scene.items.find(i=>i.name==='Mug').pieces,'the mug stays open')

// The same room as one mesh with no names at all.
const merged=await open(glb([['',mergeGeometries(room().flatMap(([,l])=>l)),null]]))
console.log(merged.scene.items.map(i=>i.name+(i.dynamic?' *'+i.mass:'')).join(', '),merged.held)
assert.equal(merged.scene.items.length,8,'the two walls share a corner')
assert.deepEqual(moving(merged),['Ball','Chair','Container','Container 2','Table'])

// In centimetres and in inches. Sizes come out the same.
for(const k of [100,39.3701]){
  const r=await open(glb(parts,k)),ball=r.scene.items.find(i=>i.name==='Football')
  assert(Math.abs(ball.size[0]-.22)<.002,k+' '+r.found.unitName+' '+ball.size[0])
  assert.deepEqual(moving(r),moving(named))
}
// A saved copy opens as the same things.
const again=await deserialize(new File([await serialize(named.scene,named.assets)],'x.afterimage'))
assert.deepEqual(again.scene.items,named.scene.items)
for(const i of named.scene.items)assert.deepEqual(again.assets.get(i.asset).vertices,named.assets.get(i.asset).vertices)
// The planner's background worker gets the shapes without the 3D models, and sees the same physics.
{
  const {bare}=await import('./src/physics.js'),{prepare}=await import('./src/plan-search.js'),{compileScenario}=await import('./src/scenario.js'),{simulate}=await import('./src/branches.js')
  const at=n=>named.scene.items.findIndex(i=>i.name===n),{goal}=compileScenario('Get the ball into the bowl',{engine:'rapier',world:named.scene,actor:at('Football')})
  assert.equal(goal.rules[0].target,at('Bowl'))
  const T=.55,a=named.scene.items[at('Football')].pos,b=named.scene.items[at('Bowl')].pos,ends=[]
  for(const assets of [named.assets,structuredClone(bare(named.assets))]){
    const f={...prepare(named.scene,at('Football'),goal,assets),goal};let ok=0
    for(const dx of [-.06,-.03,0,.03,.06])for(const time of [T,.65,.75,.85]){
      const r=simulate(f,{id:1,vel:[(b[0]+dx-a[0])/time,(b[1]+.05-a[1])/time+4.905*time,(b[2]-a[2])/time]},3);ok+=r.score.pass;ends.push(r.end)
    }
    assert(ok>=4,'a lob can land in the bowl and stay there: '+ok)
  }
  assert.deepEqual(ends.slice(0,20),ends.slice(20))
}
console.log('Scene reading passed')
