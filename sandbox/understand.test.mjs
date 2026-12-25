// Opening someone's scene: a room arrives as things that can move, whether or not its parts have names.
import assert from 'node:assert/strict'
import * as T from 'three'
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js'
import {initPhysics} from './src/physics.js'
import {unpack,placeThings,serialize,deserialize,validate} from './src/import.js'
import {ROLL} from './src/solids.js'
import {describe,project} from './src/interchange.js'
import {kindOf,words} from './src/understand.js'
import {settle} from './src/settle.js'

import {glb,open,room} from './understand.lib.mjs'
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
{ // Next to a thing means next to its surface, and a ball in an opened scene comes to rest.
  const {prepare}=await import('./src/plan-search.js'),{compileScenario}=await import('./src/scenario.js'),{simulate}=await import('./src/branches.js'),{describe:say}=await import('./src/language.js')
  const {scene,assets}=named,at=n=>scene.items.findIndex(o=>o.name===n),ball=at('Football')
  const goal=text=>compileScenario(text,{engine:'rapier',world:scene,actor:ball}).goal,near=goal('Finish within 15 cm of the table').rules[0]
  assert.equal(near.edge,true)
  assert.match(say(near,scene.items),/surface to surface/)
  assert.equal(scene.items[ball].drag,ROLL)
  const run=vel=>{const g=goal('Finish within 15 cm of the table');return simulate({...prepare(scene,ball,g,assets),goal:g},{id:1,vel},6)}
  const away=run([0,0,-1]),still=run([0,0,0])
  // The football's surface starts about 79 cm from the table top's edge, and 1.6 m from the table's middle.
  const legs=Number(still.score.tests[0].detail.split(' ')[0])
  assert(legs>.7&&legs<1.1,still.score.tests[0].detail)
  assert(away.distance>.9&&away.distance<1.6,'a push of 1 m/s rolls '+away.distance.toFixed(2)+' m')
  // The forecast must accept every property an opened scene can have. When it refused drag, the search quietly
  // went back to the slower planner.
  const {standIn,notCovered,Forecaster}=await import('./src/world-model.js'),{worldFingerprint}=await import('./src/counterfactual.js')
  const stand=standIn(scene,assets,goal('Finish within 15 cm of the table'),ball)
  assert.equal(notCovered(stand.world,goal('Finish within 15 cm of the table')),null)
  const guess=new Forecaster(stand.world,ball,goal('Finish within 15 cm of the table'),null,{owner:stand.owner,real:scene}).run([0,0,-1],6)
  assert(Math.abs(guess.distance-away.distance)<.15,'the forecast rolls '+guess.distance.toFixed(2)+' m, Rapier '+away.distance.toFixed(2)+' m')
  // Saved answers belong to one world. Another drag is another world.
  const other=structuredClone(scene);other.items[ball].drag=.5
  assert.notEqual(worldFingerprint(other),worldFingerprint(scene))
  const back=project(describe(scene),assets)
  assert.equal(back.items[ball].drag,ROLL)
  assert.throws(()=>validate({...scene,items:[{...scene.items[ball],drag:-1}]},assets))
}
{ // Small detailed pieces, set down by eye a little inside their board, all stand and can all move.
  const spin=(p,x,y,z)=>new T.LatheGeometry(p.map(q=>new T.Vector2(...q)),64).toNonIndexed().translate(x,y,z)
  const piece=(h,r)=>[[0,0],[r,0],[r,.1*h],[.6*r,.2*h],[.35*r,.35*h],[.3*r,.6*h],[.55*r,.68*h],[.5*r,.8*h],[.3*r,.95*h],[0,h]]
  const nodes=[['Chessboard',spin([[0,0],[.29,0],[.3,.008],[.29,.02],[0,.02]],0,0,0)]]
  for(const [side,z] of [['W',.16],['B',-.16]]){
    nodes.push(['King_'+side,spin(piece(.1,.02),0,.0185,z)])
    for(let n=1;n<5;n++)nodes.push(['Pawn_Body_'+side+n,spin(piece(.05,.014),-.125+.05*n,.0175,z*.7)])
  }
  const {scene,assets,held}=await open(glb(nodes)),{Simulation}=await import('./src/runtime.js'),{createView}=await import('./src/world.js')
  assert.deepEqual(held,[])
  assert.deepEqual(moving({scene}),['Black king','Black pawn 1','Black pawn 2','Black pawn 3','Black pawn 4','Chessboard','White king','White pawn 1','White pawn 2','White pawn 3','White pawn 4'])
  const sim=new Simulation(scene,assets,new Map(scene.items.map(o=>[o.id,createView(o,assets)])))
  for(let t=0;t<240;t++)sim.step()
  for(const o of scene.items)assert(2*Math.acos(Math.min(1,Math.abs(sim.bodies.get(o.id).rotation().w)))<.02||o.name==='Chessboard',o.name+' tips over by itself')
  sim.free()
}
{ // A whole room exported as one object, with a mesh per material and nothing named, is still a room.
  const all=room().flatMap(([,list])=>list.map(g=>g.clone())),paint=[0,1,2].map(k=>mergeGeometries(all.filter((_,i)=>i%3===k)))
  const r=await open(glb([['mesh308615427',null,null],...paint.map((g,i)=>['mesh308615427_'+(i+1),g,'mesh308615427'])]))
  assert(r.scene.items.length>=8,'one lump is no use: '+r.scene.items.length)
  assert(moving(r).length>=5,'things in it can move: '+moving(r))
  // On a hill there is no single floor height. The ball goes on the ground there, not under it.
  const hill=new T.PlaneGeometry(12,12,24,24).rotateX(-Math.PI/2),q=hill.attributes.position
  for(let i=0;i<q.count;i++)q.setY(i,3+.6*Math.sin(q.getX(i)*.5)*Math.cos(q.getZ(i)*.4))
  const at=(x,z)=>3+.6*Math.sin(x*.5)*Math.cos(z*.4),box=(x,z)=>new T.BoxGeometry(.4,.5,.4).toNonIndexed().translate(x,at(x,z)+.2,z)
  const camp=await open(glb([['Camp',mergeGeometries([hill.toNonIndexed(),box(0,0),box(1,.8),box(-1.2,.5),box(.4,-1.5),box(2.2,-1),box(-2.5,-1.2),box(3,1.6),box(-1,2.4)])]])),{ballFor}=await import('./src/opened.js')
  assert(camp.scene.items.length===9,'eight boxes on a hill: '+camp.scene.items.length)
  const b=ballFor(camp.scene,camp.assets),bottom=Math.min(...Array.from({length:q.count},(_,i)=>q.getY(i)))
  assert(Math.abs(b.pos[1]-b.size[1]/2-(at(b.pos[0],b.pos[2])-bottom))<.05,'the ball is on the hill: '+b.pos)
}
console.log('Scene reading passed')
