import { strict as assert } from 'node:assert'
import { mkdirSync, readFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { chromium } from 'playwright'
import { zipSync, strToU8 } from 'three/addons/libs/fflate.module.js'
import { initPhysics,Simulation } from './src/physics.js'
import { sample, createView } from './src/world.js'
import { validate } from './src/import.js'

await initPhysics()
function simulate(world){
  const assets=new Map()
  const views=new Map(world.items.map(i=>[i.id,createView(i,assets)]))
  const sim=new Simulation(world,assets,views)
  return {sim,views}
}
const scene=sample()
validate(scene,new Map())
const {sim}=simulate(scene)
for(let i=0;i<300;i++)sim.step()
const bodies=[...sim.bodies.values()]
assert(bodies.slice(3,11).every(b=>b.translation().y<.59))
assert(bodies.at(-1).translation().y<1.7)
sim.seek(60)
assert(Math.abs(bodies[0].translation().x+3.87)<.08)
sim.step()
assert.equal(sim.frames.length,62)
sim.free()
console.log('Cascade, rewind and branch passed')

mkdirSync('test-output',{recursive:true})
const browser=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
try {
  const page=await browser.newPage({viewport:{width:1440,height:900},acceptDownloads:true})
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,350))})
  page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('Unexpected network request')})
  page.setDefaultTimeout(12000)
  await page.goto(pathToFileURL('dist/Afterimage.html').href)
  const el=s=>page.locator(s)
  const click=s=>el(s).click()
  const count=async n=>assert.equal(Number(await el('#count').innerText()),n)
  const load=async files=>{await el('#picker').setInputFiles(files)}
  const fill=async (sel,value)=>{await el(sel).fill(String(value));await el(sel).press('Enter');await el(sel).blur()}
  const saved=async()=>{
    const dl=page.waitForEvent('download')
    await click('#save')
    const f=await dl
    return readFileSync(await f.path())
  }
  const file=(name,raw,type='application/octet-stream')=>({name,mimeType:type,buffer:Buffer.from(raw)})
  const open=async files=>{
    await load(files)
    await click('#confirmImport')
    await page.waitForFunction(()=>!document.querySelector('#modal').open||!document.querySelector('#error').hidden)
    if(await el('#modal').isVisible())throw Error(files[0].name+' '+await el('#error').textContent())
    await el('#modal').waitFor({state:'hidden'})
  }
  await el('#boot').waitFor({state:'hidden'})
  await count(17)
  await page.waitForTimeout(800)
  await page.screenshot({path:'test-output/sandbox.png'})
  await click('#play')
  await page.waitForFunction(()=>parseFloat(document.querySelector('#time').textContent)>.45)
  await click('#play')
  await el('#scrub').press('Home')
  assert.equal(await el('#time').innerText(),'0.00 s')
  await click('#step')
  assert.equal(await el('#time').innerText(),'0.02 s')
  await click('#keep')
  await click('#undo')
  await click('#worldMenu')
  await click('[data-scene=empty]')
  await count(0)
  await el('#shapes button').nth(1).dragTo(el('#viewport'),{targetPosition:{x:442,y:420}})
  await count(1)
  await fill('[data-vector="pos"][data-i="1"]',2)
  await fill('[data-key="mass"]',3)
  await click('#clone')
  await count(2)
  await click('#delete')
  await count(1)
  await click('#undo')
  await count(2)
  await click('#redo')
  await count(1)
  await click('#home')
  const before=JSON.parse(await saved())
  assert.equal(before.scene.items[0].mass,3)
  assert.equal(before.scene.items[0].pos[1],2)
  const vp=await el('#viewport').boundingBox()
  const x=vp.x+vp.width/2,y=vp.y+vp.height/2
  await page.mouse.move(x,y)
  await page.mouse.down()
  await page.mouse.move(x+70,y+24,{steps:5})
  await page.mouse.up()
  const moved=JSON.parse(await saved())
  assert.notDeepEqual(moved.scene.items[0].pos,before.scene.items[0].pos)
  await click('#undo')
  await click('[data-mode=translate]')
  await click('[data-mode=rotate]')
  await click('[data-mode=scale]')
  await click('[data-mode=select]')
  await click('#worldTab')
  await fill('[data-key="gravity"]',4)
  await click('#objectTab')
  await click('#play')
  await page.waitForFunction(()=>parseFloat(document.querySelector('#time').textContent)>.5)
  await click('#play')
  await click('#keep')
  const after=JSON.parse(await saved())
  assert.equal(after.scene.gravity,4)
  assert(after.scene.items[0].pos[1]<1.6)
  console.log('Offline play, scrubbing, dragging, editing, gravity, undo and saving passed')

  const obj=file('arena.obj','o deck\nv -2 0 -2\nv 2 0 -2\nv 2 0 2\nv -2 0 2\nf 1 4 3 2\no wall\nv -2 1 -2\nv 2 1 -2\nf 1 2 6 5')
  await open([obj])
  await count(2)
  await click('#step')
  await click('#reset')
  const bytes=await saved()
  const data=JSON.parse(bytes)
  assert.equal(data.sources.length,1)
  assert.equal(data.refs.length,2)
  await click('#undo')
  await count(1)
  await load([file('scene.afterimage',bytes)])
  await el('#name').waitFor()
  await page.waitForFunction(()=>document.querySelector('#count').textContent==='2')
  assert.deepEqual(JSON.parse(await saved()).scene.items.map(i=>i.pos),data.scene.items.map(i=>i.pos))
  await click('#inspectCollider')
  assert(await el('#inspectCollider').isChecked())
  await click('#inspectCollider')
  // A falling ball must land on an imported deck a meter above the built-in floor.
  await el('#tree .pick').first().click()
  await fill('[data-vector="pos"][data-i="1"]',1)
  await el('#shapes button').nth(1).click()
  await fill('[data-vector="pos"][data-i="1"]',2.8)
  await fill('[aria-label="Bounce"]',0)
  await click('#play')
  await page.waitForFunction(()=>parseFloat(document.querySelector('#time').textContent)>1)
  await click('#play')
  const landing=parseFloat((await el('#livePosition').textContent()).split('/')[1])
  assert(Math.abs(landing-1.5)<.04,'Unexpected landing height '+landing)
  await click('#reset')
  console.log('Falling ball collided with the imported elevated OBJ deck')
  const points=Buffer.from(new Float32Array([0,0,0,1,0,0,0,1,0,0,0,1]).buffer)
  const indices=Buffer.from([0,2,1,0,1,3,1,2,3,0,3,2])
  const bin=Buffer.concat([points,indices])
  const doc={asset:{version:'2.0'},scene:0,scenes:[{nodes:[0,1]}],nodes:[{name:'A',mesh:0},{name:'B',mesh:0,translation:[3,0,0]}],
    buffers:[{byteLength:60,uri:'mesh.bin'}],bufferViews:[{buffer:0,byteLength:48},{buffer:0,byteOffset:48,byteLength:12}],
    accessors:[{bufferView:0,componentType:5126,count:4,type:'VEC3',min:[0,0,0],max:[1,1,1]},{bufferView:1,componentType:5121,count:12,type:'SCALAR'}],
    meshes:[{primitives:[{attributes:{POSITION:0},indices:1}]}]}
  await open([file('two.gltf',JSON.stringify(doc)),file('mesh.bin',bin)])
  const multi=JSON.parse(await saved())
  assert.equal(multi.sources[0].files.length,2)
  assert.equal(multi.scene.items[1].pos[0]-multi.scene.items[0].pos[0],3)
  delete doc.buffers[0].uri
  const json=JSON.stringify(doc)
  const chunk=Buffer.from(json.padEnd(Math.ceil(json.length/4)*4))
  const words=(...ints)=>Buffer.from(new Uint32Array(ints).buffer)
  const glb=Buffer.concat([words(0x46546c67,2,28+chunk.length+60,chunk.length,0x4e4f534a),chunk,words(60,0x004e4942),bin])
  await load([file('two.glb',glb)])
  await click('#asObject')
  await click('#confirmImport')
  await el('#modal').waitFor({state:'hidden'})
  await count(3)
  await click('#step')
  assert.equal(await el('#time').innerText(),'0.02 s')
  await click('#reset')
  await open([file('face.stl','solid face\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid face')])
  await count(1)
  await open([file('face.ply','ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n')])
  await count(1)
  await open([file('face.dae',`<COLLADA version="1.4.1" xmlns="http://www.collada.org/2005/11/COLLADASchema">
    <asset><unit meter="1"/><up_axis>Y_UP</up_axis></asset>
    <library_geometries><geometry id="g"><mesh>
      <source id="p"><float_array id="a" count="9">0 0 0 1 0 0 0 1 0</float_array>
      <technique_common><accessor source="#a" count="3" stride="3"/></technique_common></source>
      <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
      <triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
    </mesh></geometry></library_geometries>
    <library_visual_scenes><visual_scene id="scene"><node id="n"><instance_geometry url="#g"/></node></visual_scene></library_visual_scenes>
    <scene><instance_visual_scene url="#scene"/></scene></COLLADA>`)])
  await count(1)
  const model=zipSync({
    '_rels/.rels':strToU8('<Relationships><Relationship Target="/3D/3dmodel.model" Id="r1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'),
    '3D/3dmodel.model':strToU8(`<model unit="meter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
      <resources><object id="1" type="model"><mesh><vertices><vertex x="0" y="0" z="0"/>
      <vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/></vertices>
      <triangles><triangle v1="0" v2="1" v3="2"/></triangles></mesh></object></resources>
      <build><item objectid="1"/></build></model>`)
  })
  await open([file('face.3mf',model)])
  await count(1)
  await open([file('face.fbx',`; FBX 7.4.0 project file
FBXHeaderExtension:  {
\tFBXVersion: 7400
}
Objects:  {
\tGeometry: 1, "Geometry::Triangle", "Mesh" {
\t\tVertices: *9 {
\t\t\ta: 0,0,0,1,0,0,0,1,0
\t\t}
\t\tPolygonVertexIndex: *3 {
\t\t\ta: 0,1,-3
\t\t}
\t}
\tModel: 2, "Model::Triangle", "Mesh" {
\t\tVersion: 232
\t}
}
Connections:  {
\tC: "OO",1,2
\tC: "OO",2,0
}`)])
  await count(1)
  console.log('Collada, 3MF and FBX geometry imports passed')
  await load([file('blocks.xml',readFileSync('../docs/evidence/afterimage-world-search/blocks.xml'))])
  await page.waitForFunction(()=>document.querySelector('#count').textContent==='4')
  const xml=JSON.parse(await saved()).scene
  assert.equal(xml.items[0].kind,'Ball')
  assert.equal(xml.items[0].mass,.45)
  assert.equal(xml.items[0].dynamic,true)
  assert.equal(xml.items[1].size[1],.32)
  assert.equal(xml.floor,true)
  await click('#step')
  await click('#reset')
  console.log('Prior MuJoCo blocks scene imported as playable Rapier bodies')
  await load([file('broken.glb','invalid')])
  await click('#confirmImport')
  await el('#error').waitFor()
  await click('#close')
  await count(4)
  assert.deepEqual(errors,[])
  console.log('OBJ, glTF with companion file, GLB convex collision, STL, PLY, world round trip and failed import passed')
}finally{
  await browser.close()
}
