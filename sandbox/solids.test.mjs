// Imported objects that move keep their real shape: a table has space under it and a cup can be filled.
import assert from 'node:assert/strict'
import * as T from 'three'
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js'
import {convexPieces} from './src/solids.js'
import {initPhysics} from './src/physics.js'
import {Simulation} from './src/runtime.js'
import {createView,make} from './src/world.js'
import {freeze,simulate} from './src/branches.js'
import {compileScenario} from './src/scenario.js'
import {prepare,replayPlan} from './src/plan-search.js'

const box=(w,h,d,x,y,z)=>new T.BoxGeometry(w,h,d).toNonIndexed().translate(x,y,z)
const lathe=p=>new T.LatheGeometry(p.map(q=>new T.Vector2(...q)),24).toNonIndexed()
export const models={
  ball:new T.SphereGeometry(.1,24,16).toNonIndexed(),
  table:mergeGeometries([box(1.4,.05,.8,0,.73,0),...[[-.65,-.35],[.65,-.35],[-.65,.35],[.65,.35]].map(([x,z])=>box(.06,.71,.06,x,.355,z))]),
  bowl:lathe([[0,0],[.12,0],[.24,.14],[.23,.14],[.11,.012],[0,.012]]),
  cup:lathe([[0,0],[.04,0],[.045,.1],[.04,.1],[.036,.006],[0,.006]]),
}
// An asset as the importer makes it: centred on its own box.
export function asset(g){
  g=g.clone();g.computeBoundingBox()
  const c=g.boundingBox.getCenter(new T.Vector3()),size=g.boundingBox.getSize(new T.Vector3()).toArray();g.translate(-c.x,-c.y,-c.z)
  const vertices=new Float32Array(g.attributes.position.array),model=new T.Group();model.add(new T.Mesh(g,new T.MeshStandardMaterial()))
  return {model,size,vertices,indices:Uint32Array.from({length:vertices.length/3},(_,i)=>i)}
}
const shape=g=>{const a=asset(g);return convexPieces(a.vertices,a.indices)}
assert.equal(shape(models.table).pieces.length>=5,true,'the top and each leg')
assert.equal(shape(models.ball).pieces.length,1)
for(const k of ['table','bowl','cup']){
  const r=shape(models[k])
  assert(r.before>.5,k+' is mostly empty inside its hull')
  assert(r.filled<.03&&r.pieces.length<=16,k+' '+r.filled+' '+r.pieces.length)
}
await initPhysics()
const thing=(id,name,pos,extra={})=>make('Mesh',pos,{name,size:asset(models[id]).size,asset:id,color:null,dynamic:true,box:false,mass:1,...extra})
const run=(items,goal,vel,seconds,substeps=1)=>{
  const assets=new Map(Object.entries(models).map(([k,g])=>[k,asset(g)])),scene={name:'t',gravity:9.81,floor:true,items}
  const sim=new Simulation(scene,assets,new Map(items.map(o=>[o.id,createView(o,assets)])))
  const f=freeze(sim,scene,0);sim.free()
  f.goal=compileScenario(goal,{engine:'rapier',world:scene,actor:0}).goal
  const a=simulate(f,{id:1,vel},seconds,false,substeps)
  // The planner follows the same contacts.
  const b=replayPlan({...prepare(scene,0,f.goal,assets)},{pushes:[{vel,at:0}],seconds},{substeps})
  assert.deepEqual(b.score.tests.map(t=>t.pass),a.score.tests.map(t=>t.pass))
  return a
}
const small=pos=>make('Ball',pos,{name:'Ball',size:[.1,.1,.1],mass:.05,dynamic:true,bounce:.1})
for(const s of [1,2,4]){
  // Dropped into a bowl that is free to move, the ball stays inside. On a solid hull it would rest on top.
  const drop=extra=>run([small([0,.6,0]),thing('bowl','Bowl',[0,.071,0],extra)],'Finish within 5 cm of the bowl',[0,0,0],3,s)
  // Its rim is at least 14 cm up.
  const inside=drop({pieces:true}),above=drop({})
  assert(inside.score.pass&&inside.score.finish[1]<.12,'ball stays in the bowl '+inside.score.finish)
  assert(above.score.finish[1]>.14||!above.score.pass,'the old solid shape cannot be filled '+above.score.finish)
  // Rolled under a table without touching it.
  const under=extra=>run([small([-2,.051,0]),thing('table','Table',[0,.3776,0],extra)],'Travel at least 3 m without touching the table',[3,0,0],3,s)
  assert.equal(under({pieces:true}).score.pass,true,'there is space under the table')
  assert.equal(under({}).score.pass,false)
  // Any leg counts as the table.
  assert.equal(run([small([-2,.051,.33]),thing('table','Table',[0,.3776,0],{pieces:true,mass:20})],'Hit the table',[3,0,0],2,s).score.pass,true,'a leg is part of the table')
}
console.log('Solid pieces passed')
