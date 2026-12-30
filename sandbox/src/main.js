import {drawEffects,keepEffects} from './effects.js'
import * as T from 'three'
import { initPhysics, rad } from './physics.js'
import { FilmPanel } from './film-panel.js'
import { Simulation } from './runtime.js'
import { pendulum, pin } from './mechanism.js'
import { dropSystem, emptySystems, removeBody } from './systems.js'
import { shapes, make, sample, thumbnail } from './world.js'
import { Viewport } from './viewport.js'
import { keepPlan } from './plan-view.js'
import { Explorer } from './explore.js'
import { setupBuilder } from './builder.js'
import { showcase } from './showcase.js'
import { studies } from './vault.js'
import { Comparison } from './compare.js'
import { HiddenPanel } from './hidden-panel.js'
import { LearnPanel } from './learn-panel.js'
import slide from '../examples/Slide.afterimage'
import bank from '../examples/bank.afterimage'
import windowShot from '../examples/window.afterimage'
import relay from '../examples/relay.afterimage'
import parcel from '../examples/Parcel.aiworld'
import sorter from '../examples/Sorter.xml'
import halfCheetah from '../examples/half_cheetah_sac/half_cheetah.xml'
import {openNative} from './mujoco.js'
import {runtime as nativeRuntime} from './mujoco-package.js'
import {project} from './interchange.js'
import { importers } from './importers.js'
import { ROLL } from './solids.js'
import { compileScenario } from './scenario.js'
import { ballFor, correct, foundIn, ideas, report, thrower } from './opened.js'
import { serializeWorld } from './interchange.js'
import { $, icon, toast, dialog, escape, num, inspector, clamp, normalize } from './ui.js'
import { validate, serialize } from './document.js'

const canvas=$('viewport')
let app, world=sample(), selected=world.items[0].id, mode='select', tab='object'
let sim, explorer, comparison, nativePanel, hiddenPanel, running=false, grab, drag, accumulator=0, last=0, busy=false
const past=[],future=[]
const historyGoals=new WeakMap()
const item=()=>world.items.find(i=>i.id===selected)
const clone=structuredClone
function select(id){
  selected=id
  $('editorGoal').placeholder=exampleGoal()
  if(id)tab='object'
  for(const row of $('tree').children)row.classList.toggle('selected',row.dataset.id===selected)
  app.select(id,mode,sim)
  panel()
}
function list(){
  const q=$('filter').value.trim().toLowerCase()
  const tree=$('tree')
  const scroll=tree.scrollTop
  tree.replaceChildren()
  $('count').textContent=world.items.length
  for(const i of world.items){
    if(!i.name.toLowerCase().includes(q))continue
    const row=document.createElement('div')
    row.className='row'+(selected===i.id?' selected':'')
    row.dataset.id=i.id
    row.innerHTML='<button class="pick"><b class="swatch" style="background:'+(i.color||'#a4afbf')+'"></b><span>'+escape(i.name)+'</span></button>'+
      (i.dynamic?'':'<span title="Fixed">'+icon('Lock',13)+'</span>')+'<button class="small focus" title="Focus">'+icon('Focus')+'</button>'
    row.firstChild.onclick=()=>select(i.id)
    row.firstChild.ondblclick=()=>app.fit(i.id)
    row.lastChild.onclick=()=>{select(i.id);app.fit(i.id)}
    tree.append(row)
  }
  tree.scrollTop=scroll
}
function panel(){
  const box=$('inspector')
  const scroll=box.scrollTop
  box.innerHTML=inspector(world,item(),tab,sim)
  if(sim){
    for(const node of box.querySelectorAll('input,select,#clone,#delete'))node.disabled=true
  }
  box.scrollTop=scroll
  updateCollider()
  live()
}
let inspectCollider=false
function updateCollider(){
  try{app.showCollider(inspectCollider?item():null)}
  catch(e){inspectCollider=false;toast('Unable to display collider. '+e.message)}
  if($('inspectCollider'))$('inspectCollider').checked=inspectCollider
}
function live(){
  if(!sim||!$('liveSpeed'))return
  const b=sim.bodies.get(selected),v=b.linvel(),p=b.translation()
  $('liveSpeed').textContent=Math.hypot(v.x,v.y,v.z).toFixed(2)+' m/s'
  $('livePosition').textContent='XYZ    '+[p.x,p.y,p.z].map(x=>x.toFixed(2)).join('  /  ')+' m'
}
function clock(){
  $('time').textContent=((sim?sim.cursor+sim.offset:0)/60).toFixed(2)+' s'
  $('scrub').max=sim?sim.frames.length-1:0
  $('scrub').value=sim?.cursor||0
  $('scrub').disabled=!sim
  live()
}
function refresh(){
  app.update(world,selected,mode,sim)
  $('editorPrompt').hidden=!!sim
  $('buildWorld').disabled=!!sim||busy
  $('editorGoal').placeholder=exampleGoal()
  $('title').textContent=world.name
  $('play').innerHTML=icon(running?'Pause':'Play')+(running?'Pause':'Play')
  $('play').disabled=busy
  $('reset').disabled=!sim
  $('undo').disabled=!!sim||!past.length
  $('redo').disabled=!!sim||!future.length
  $('keep').hidden=!sim||running
  $('state').classList.toggle('live',running)
  $('state').lastChild.textContent=running?'Playing':sim?'Paused':'Edit mode'
  $('hint').lastChild.textContent=running?'Drag to throw · Scroll to zoom':'Drag to orbit · Scroll to zoom'
  $('tip').textContent=running?'Space to pause':sim?'Scrub to rewind':'Space to play'
  $('gravityHint').innerHTML=icon('MoveDown')+' Gravity '+world.gravity+' m/s²'
  $('grid').classList.toggle('active',app.grid.visible)
  for(const b of document.querySelectorAll('[data-mode]')){
    b.disabled=!!sim
    b.classList.toggle('active',mode===b.dataset.mode)
  }
  for(const b of $('shapes').children)b.disabled=!!sim
  list();panel();clock()
}
function prune(){
  const alive=new Set([world,...past,...future].flatMap(w=>w.items.map(i=>i.asset)))
  for(const [id,asset] of app.assets)if(!alive.has(id)){
    asset.model.traverse(m=>{
      if(!m.isMesh)return
      m.geometry.dispose()
      for(const material of [m.material].flat()){
        for(const key in material)if(material[key]?.isTexture)material[key].dispose()
        material.dispose()
      }
    })
    app.assets.delete(id)
  }
}
function commit(before,goal=$('editorGoal').value){
  historyGoals.set(before,goal)
  past.push(before)
  if(past.length>55)past.shift()
  future.length=0
  refresh()
  prune()
}
function editable(){
  if(explorer||comparison||nativePanel||hiddenPanel||learnPanel)return false
  if(sim)toast('Reset or keep the paused pose to edit the world.')
  return !sim&&!busy
}
function change(fn){
  if(!editable())return
  const before=clone(world),prev=selected
  try{fn();validate(world,app.assets);commit(before)}
  catch(e){world=before;selected=prev;refresh();toast(e.message)}
}
function travel(from,to){
  if(!editable()||!from.length)return
  historyGoals.set(world,$('editorGoal').value)
  to.push(world)
  const previous=world
  world=from.pop()
  $('editorGoal').value=historyGoals.get(world)??''
  if(!item())selected=initialActor(world)
  refresh()
  if(previous.name!==world.name||!previous.items.some(i=>i.id===selected))app.fit()
}
function initialActor(scene){
  const id=scene.context?.extensions?.builder?.actor
  return scene.items.find(o=>o.dynamic&&o.id===id)?.id??scene.items[0]?.id
}
function replace(next){
  if(sim)reset()
  const previousGoal=$('editorGoal').value
  const goal=next.context?.extensions?.builder?.goal
  $('editorGoal').value=typeof goal==='string'&&goal.length<=320?goal:''
  $('filter').value=''
  const before=world
  world=next
  selected=initialActor(next)
  mode='select'
  tab=selected?'object':'world'
  commit(before,previousGoal)
  app.fit()
}
function add(kind,point){
  const pos=point?point.toArray():[app.controls.target.x,0,app.controls.target.z]
  const i=make(kind,pos)
  if(kind==='Ball'&&foundIn(world))i.drag=ROLL
  // A click stacks above the current layout. A drop uses the surface under the pointer.
  if(!point){
    for(const node of app.group.children){
      const b=new T.Box3().setFromObject(node)
      if(b.min.x<=pos[0]+i.size[0]/2&&b.max.x>=pos[0]-i.size[0]/2&&
         b.min.z<=pos[2]+i.size[2]/2&&b.max.z>=pos[2]-i.size[2]/2)pos[1]=Math.max(pos[1],b.max.y)
    }
  }
  pos[1]+=i.size[1]/2+.006
  change(()=>{world.items.push(i);selected=i.id;tab='object'})
  $('tree').scrollTop=$('tree').scrollHeight
}
function cloneSelected(){
  if(!item())return
  change(()=>{
    const i=clone(item())
    delete i.link
    i.id=crypto.randomUUID()
    i.name+=' copy'
    i.pos[2]+=i.size[2]+.15
    world.items.push(i)
    selected=i.id
  })
}
function remove(){
  if(item())change(()=>{removeBody(world,selected);selected=null})
}

function start(){
  if(!sim){
    try{
      sim=new Simulation(world,app.assets,app.views)
    }catch(e){toast(e.message);return false}
  }
  return true
}
function pause(){
  running=false
  grab=null
  accumulator=0
  refresh()
}
function toggle(){
  if(busy||drag)return
  if(running)return pause()
  if(start()){
    running=true
    last=performance.now()
    refresh()
  }
}
function reset(){
  sim?.free()
  sim=null
  pause()
}
function keep(){
  if(!sim||running)return
  const next=clone(world)
  for(const i of next.items){
    const view=app.views.get(i.id)
    i.pos=view.position.toArray()
    i.rot=[view.rotation.x/rad,view.rotation.y/rad,view.rotation.z/rad]
    i.vel=[0,0,0]
    delete i.spin
  }
  keepEffects(next,sim.motion?.effects?.state)
  try{validate(next,app.assets)}catch(e){return toast(e.message)}
  const old=world
  reset()
  world=next
  commit(old)
}
function frame(t){
  nativePanel?.tick(t)
  comparison?.tick(t)
  explorer?.tick(t)
  if(running){
    accumulator+=Math.min(.1,(t-last)/1000)*Number($('speed').value)
    while(accumulator>=1/60){sim.step(grab);accumulator-=1/60}
    sim.sync(app.views)
    clock()
    app.dirty=true
  }
  last=t
  app.draw()
  requestAnimationFrame(frame)
}

function modeSelect(next){
  if(!editable())return
  mode=next
  refresh()
}
function finishedTransform(before){
  if(!item()||!before)return
  const view=app.views.get(selected),i=item()
  i.pos=view.position.toArray()
  i.rot=[view.rotation.x/rad,view.rotation.y/rad,view.rotation.z/rad]
  const s=view.scale.clone().multiply(view.userData.base).toArray()
  const axis=s.reduce((best,n,k)=>Math.abs(n-i.size[k])>Math.abs(s[best]-i.size[best])?k:best,0)
  i.size=s.map(n=>Math.max(.001,n))
  normalize(i,axis)
  try{validate(world,app.assets);commit(before)}
  catch(e){world=before;refresh();toast(e.message)}
}
function pointers(){
  let original
  const g=app.gizmo
  g.addEventListener('mouseDown',()=>{original=clone(world)})
  g.addEventListener('mouseUp',()=>{finishedTransform(original);original=null})
  g.addEventListener('objectChange',()=>{
    const o=g.object
    if(!o)return
    const read={pos:o.position.toArray(),size:o.scale.clone().multiply(o.userData.base).toArray(),rot:o.rotation.toArray().slice(0,3).map(x=>x/rad)}
    for(const input of document.querySelectorAll('[data-vector]:not([data-field])'))if(read[input.dataset.vector])input.value=num(read[input.dataset.vector][input.dataset.i])
  })
  canvas.addEventListener('pointerdown',e=>{
    if(explorer||comparison||nativePanel||hiddenPanel||e.button!==0||e.shiftKey||busy||drag)return
    if(g.object){
      const rect=canvas.getBoundingClientRect()
      g.pointerHover({x:2*(e.clientX-rect.left)/rect.width-1,y:1-2*(e.clientY-rect.top)/rect.height,button:e.button})
      if(g.axis)return
    }
    const hit=app.hits(e)
    if(!hit){select(null);return}
    select(hit.id)
    if(sim&&(!item().dynamic||!running))return
    if(!sim&&mode!=='select')return
    e.stopImmediatePropagation()
    canvas.setPointerCapture(e.pointerId)
    const view=app.views.get(hit.id)
    const normal=sim||e.altKey?app.camera.getWorldDirection(new T.Vector3()):new T.Vector3(0,1,0)
    drag={id:hit.id,pid:e.pointerId,x:e.clientX,y:e.clientY,plane:new T.Plane().setFromNormalAndCoplanarPoint(normal,hit.point),
      offset:view.position.clone().sub(hit.point),before:sim?null:clone(world)}
    canvas.style.cursor='grabbing'
  },true)
  canvas.addEventListener('pointermove',e=>{
    if(!drag||drag.pid!==e.pointerId)return
    e.stopImmediatePropagation()
    if(!drag.moved&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<3)return
    drag.moved=true
    app.hits(e)
    const p=app.ray.ray.intersectPlane(drag.plane,new T.Vector3())
    if(!p)return
    p.add(drag.offset)
    if(sim){grab={id:drag.id,target:p};return}
    const o=app.views.get(drag.id)
    o.position.copy(p)
    if(world.floor){
      const bottom=new T.Box3().setFromObject(o).min.y
      if(bottom<0)o.position.y-=bottom
    }
    for(const input of document.querySelectorAll('[data-vector="pos"]'))input.value=num(o.position.getComponent(+input.dataset.i))
    app.dirty=true
  },true)
  const release=e=>{
    if(!drag||drag.pid!==e.pointerId)return
    const old=drag
    drag=grab=null
    canvas.style.cursor=''
    if(canvas.hasPointerCapture(e.pointerId))canvas.releasePointerCapture(e.pointerId)
    if(old.moved&&!sim)finishedTransform(old.before)
  }
  for(const name of ['pointerup','lostpointercapture','pointercancel'])canvas.addEventListener(name,release,true)
  for(const kind of Object.keys(shapes)){
    const b=document.createElement('button')
    b.innerHTML=thumbnail(kind)+kind
    b.draggable=true
    b.title='Drag into world or click to add'
    b.onclick=()=>add(kind)
    b.ondragstart=e=>{e.dataTransfer.setData('application/x-afterimage',kind);e.dataTransfer.effectAllowed='copy'}
    $('shapes').append(b)
  }
  document.addEventListener('dragover',e=>{
    e.preventDefault()
    if(e.dataTransfer.types.includes('Files'))$('drop').hidden=false
  })
  document.addEventListener('dragleave',e=>{if(!e.relatedTarget)$('drop').hidden=true})
  document.addEventListener('drop',e=>{
    e.preventDefault()
    $('drop').hidden=true
    if($('modal').open||!editable())return
    const kind=e.dataTransfer.getData('application/x-afterimage')
    const point=e.target===canvas?app.point(e):null
    if(Object.hasOwn(shapes,kind)&&point)add(kind,point)
    else if(e.dataTransfer.files.length)openFiles([...e.dataTransfer.files],point)
  })
}
function connectionDialog(){
  if(!editable())return
  const body=item()?.dynamic?item():world.items.find(o=>o.dynamic)
  if(!body||world.items.length<2)return toast('Add two objects, including one dynamic body.')
  dialog('Connect bodies',
    '<label class="line">Moving body<select id="bodyA"></select></label>'+
    '<label class="line">Connect to<select id="bodyB"></select></label>'+
    '<label class="line">Behavior<select id="behavior"><option value="hinge">Hinge</option><option value="free">Free pivot</option><option value="follow">Follow position</option></select></label>'+
    '<label class="line" id="pointRow">Pivot on moving body<select id="point"><option value="1">Top</option><option value="0">Center</option><option value="-1">Bottom</option></select></label>'+
    '<label class="line" id="axisRow">Axis<select id="linkAxis"><option value="0">X</option><option value="1">Y</option><option value="2" selected>Z</option></select></label>'+
    '<label class="line" id="limitRow">Max acceleration (m/s²)<input id="limit" type="number" value="20" min=".01" max="10000"></label>'+
    '<p class="note" id="linkNote"></p><p class="error" id="linkError" hidden></p><button class="primary" id="addLink">Connect</button>')
  const options=items=>items.map(o=>new Option('#'+(world.items.indexOf(o)+1)+' · '+o.name,o.id))
  $('bodyA').replaceChildren(...options(world.items.filter(o=>o.dynamic)))
  $('bodyA').value=body.id
  $('bodyA').onchange=()=>$('bodyB').replaceChildren(...options(world.items.filter(o=>o.id!==$('bodyA').value)))
  $('bodyA').onchange()
  $('behavior').onchange=()=>{
    const kind=$('behavior').value
    $('pointRow').hidden=kind==='follow'
    $('axisRow').hidden=kind==='free'
    $('limitRow').hidden=kind!=='follow'
    $('linkNote').textContent=kind==='follow'?'A feedback controller accelerates the moving body toward the target along one world axis.':
      'Position both objects before connecting them. The pivot uses local Y. Connected bodies ignore mutual collisions.'+
      (kind==='hinge'?' Both local hinge axes must point the same way.':'')
  }
  $('behavior').onchange()
  $('addLink').onclick=()=>{
    const a=world.items.find(o=>o.id===$('bodyA').value),b=world.items.find(o=>o.id===$('bodyB').value)
    const kind=$('behavior').value,axis=$('linkAxis').value
    try{
      const systems=clone(world.systems??emptySystems())
      if(kind==='follow')systems.agents.push({id:crypto.randomUUID(),type:'follow',body:a.id,target:b.id,axis:Number(axis),limit:$('limit').valueAsNumber})
      else systems.joints.push(pin(a,b,kind==='free'?'free':axis,Number($('point').value)))
      validate({...world,systems},app.assets)
      $('modal').close()
      change(()=>world.systems=systems)
    }catch(e){$('linkError').hidden=false;$('linkError').textContent=e.message}
  }
}
function inspectorEvents(){
  $('inspector').onkeydown=e=>{
    if(e.key==='Enter'&&e.target.matches('input'))e.target.blur()
  }
  $('inspector').oninput=e=>{
    const n=e.target
    if(n.type==='range')n.nextElementSibling.value=n.value
  }
  $('inspector').onchange=e=>{
    const n=e.target
    if(n.id==='inspectCollider'){inspectCollider=n.checked;updateCollider();return}
    change(()=>{
      const i=item()
      if(n.dataset.zone!==undefined)world.systems.fields[n.dataset.zone].enabled=n.checked
      if(n.dataset.patrol!==undefined){
        const ag=world.systems.agents[Number(n.dataset.patrol)]
        if(ag&&ag.type==='patrol'&&n.dataset.prop){
          ag[n.dataset.prop]=clamp(n.valueAsNumber,Number(n.min),Number(n.max))
        }
      }
      if(n.dataset.effect)world.systems[n.dataset.effect][n.dataset.index][n.dataset.prop]=clamp(n.valueAsNumber,Number(n.min),Number(n.max)),drawEffects(world)
      if(n.id==='sceneName')world.name=n.value.trim()||'Untitled world'
      if(n.id==='ground')world.floor=n.checked
      if(n.id==='name')i.name=n.value.trim()||i.kind
      if(n.id==='box')i.box=n.value==='box'
      if(n.id==='inside'){if(n.value==='1')delete i.spread;else i.spread=+n.value}
      if(n.type==='color')i.color=n.value
      if(n.dataset.key){
        const obj=n.dataset.key==='gravity'?world:i
        obj[n.dataset.key]=clamp(n.valueAsNumber,Number(n.min),Number(n.max))
      }
      if(n.dataset.vector){
        const k=Number(n.dataset.i)
        const owner=n.dataset.field===undefined?i:world.systems.fields[n.dataset.field]
        if(n.dataset.vector==='spin')owner.spin??=[0,0,0]
        owner[n.dataset.vector][k]=n.valueAsNumber
        if(n.dataset.vector==='spin'&&owner.spin.every(v=>v===0))delete owner.spin
        if(owner===i&&n.dataset.vector==='size')normalize(i,k)
      }
    })
  }
  $('inspector').onclick=e=>{
    const b=e.target.closest('button')
    if(!b)return
    if(b.id==='delete')remove()
    if(b.id==='exportWorld')save(world,true)
    if(b.id==='connectBodies')connectionDialog()
    if(b.id==='reviewGuesses'&&!sim){showFound(world,foundIn(world));$('guesses').open=true}
    if(b.dataset.drop)change(()=>{
      dropSystem(world,b.dataset.drop,Number(b.dataset.index))
      if(Object.values(world.systems).every(rows=>!rows.length))delete world.systems
    })
    if(b.id==='addZone')change(()=>{
      world.systems??=emptySystems()
      world.systems.fields.push({id:crypto.randomUUID(),type:'acceleration',enabled:true,
        center:[...(item()?.pos??[0,1,0])],size:[2,2,2],acceleration:[10,0,0]})
    })
    if(b.id==='clone')cloneSelected()
    if(b.id==='focusObject')app.fit(selected)
    if(b.id==='dynamic'||b.id==='fixed')change(()=>item().dynamic=b.id==='dynamic')
    if(b.dataset.color||b.id==='original')change(()=>item().color=b.dataset.color||null)
    if(b.id==='kick'&&sim){
      const body=sim.bodies.get(selected)
      body.applyImpulse({x:0,y:body.mass()*5,z:0},true)
      if(!running)toggle()
    }
  }
  $('objectTab').onclick=()=>{tab='object';panel()}
  $('worldTab').onclick=$('gravityHint').onclick=()=>{tab='world';panel()}
}

function chooseFiles(native){
  if(!editable())return
  const p=$('picker')
  p.value=''
  p.accept=native?'.afterimage,.aiworld,.json':''
  p.multiple=!native
  p.click()
}
function closeNative(){
  nativePanel.free()
  nativePanel=null
  refresh()
  app.fit()
}
async function restore(file,files=[file],native=false,demo=false){
  busy=true
  try{
    const loaded=await importers.read(files,{root:file,native})
    if(loaded.report.requires.includes(nativeRuntime)){
      nativePanel=await openNative(app,loaded,closeNative,demo)
      return true
    }
    loaded.scene=project(loaded.world,loaded.assets)
    const ids=new Map()
    for(const [id,a] of loaded.assets){
      const fresh=crypto.randomUUID()
      ids.set(id,fresh);app.assets.set(fresh,a)
    }
    for(const item of loaded.scene.items)if(item.asset)item.asset=ids.get(item.asset)
    const futRevs=loaded.scene.context?.extensions?.futures?.revisions
    if(Array.isArray(futRevs)){
      for(const rev of futRevs)for(const item of rev?.world?.items??[])if(item.asset&&ids.has(item.asset))item.asset=ids.get(item.asset)
    }
    replace(loaded.scene)
    toast(loaded.report.warnings.length?'Opened '+world.name+' · Review import notes in World.':'Opened '+world.name)
    return true
  }catch(e){toast('Could not open world. '+e.message)}
  finally{busy=false;if(!nativePanel)refresh()}
}
function nativeDemo(){
  const file=new File([sorter],'Sorter.xml')
  return restore(file,[file],true,true)
}
function nativeAgentDemo(){
  const file=new File([halfCheetah],'half_cheetah.xml')
  return restore(file,[file],true,'agent')
}
function chooseModel(files,models){
  dialog('Open native MuJoCo','<label>Root MJCF<select id="mjRoot"></select></label>'+
    '<p class="note">Select the main model. Relative includes, meshes and textures must be in the selected files. Only open trusted models. Scripts and plugins are excluded.</p>'+
    '<button id="mjOpen" class="primary">Open in MuJoCo</button>')
  $('mjRoot').replaceChildren(...models.map((f,i)=>new Option(f.webkitRelativePath||f.name,i)))
  $('mjOpen').onclick=()=>{
    const root=models[+$('mjRoot').value]
    $('modal').close()
    restore(root,files,true)
  }
}
function openFiles(files,point){
  if(!files.length||busy)return
  if(isFilm(files[0]))return openFilm(files[0])
  const roots=importers.roots(files)
  const models=roots.filter(f=>importers.adapter(f).id==='mjcf')
  if(models.length&&location.protocol==='http:'){
    if(models.length>1)return chooseModel(files,models)
    return restore(models[0],files,true)
  }
  if(!roots.length)return toast('Unsupported source. Choose .aiworld, .afterimage, a supported mesh or simple MuJoCo XML.')
  if(roots.some(f=>!importers.adapter(f).placement)){
    if(roots.length>1)return toast('Choose a single world file or model with its companion assets.')
    return restore(roots[0],files)
  }
  dialog('Import 3D scene',
    '<label>Model<select id="fileRoot">'+roots.map((f,i)=>'<option value="'+i+'">'+escape(f.name)+'</option>').join('')+'</select></label>'+
    '<div class="switch"><button id="asWorld">Open world</button><button id="asObject">Add object</button></div>'+
    '<p class="note" id="importDescription"></p>'+
    '<label class="line" id="thingsLine">Work out what can move<input type="checkbox" id="things"></label>'+
    '<label class="line">Units<select id="units"><option value="auto">Work out from the model</option><option value="1">Meters</option><option value="fit">Fit to scene</option><option value=".01">Centimeters</option><option value=".001">Millimeters</option><option value=".0254">Inches</option></select></label>'+
    '<label class="line" id="splitLine">Separate mesh parts<input type="checkbox" id="split"></label>'+
    '<p class="note">Scripts, animation, joints and original physics are skipped.</p>'+
    '<p id="error" class="error" hidden></p><button class="primary" id="confirmImport">Import</button>')
  let choice
  function choose(m){
    choice=m
    const scenery=m==='world'
    $('asWorld').classList.toggle('active',scenery)
    $('asObject').classList.toggle('active',!scenery)
    $('split').checked=scenery
    $('thingsLine').hidden=!scenery
    $('things').checked=scenery
    kind()
  }
  function kind(){
    const scenery=choice==='world',things=scenery&&$('things').checked
    $('splitLine').hidden=things
    $('units').querySelector('[value=auto]').hidden=!things
    $('units').value=things?'auto':scenery?'1':'fit'
    $('importDescription').textContent=things?'Finds the separate things in the model, decides which can move and holds the rest still. Undo restores the current layout.':
      scenery?'Replace this layout with fixed scenery. Each mesh uses triangle collisions. Undo restores the current layout.':'Place a movable model in this scene. It keeps its real shape, so a cup stays open. Very thin parts start fixed.'
  }
  $('things').onchange=kind
  choose(point?'object':'world')
  $('asWorld').onclick=()=>choose('world')
  $('asObject').onclick=()=>choose('object')
  $('confirmImport').onclick=async()=>{
    const file=roots[+$('fileRoot').value]
    const mode=choice,unit=$('units').value,split=mode==='world'&&$('things').checked?'things':$('split').checked
    let shown=0
    busy=true
    $('error').hidden=true
    for(const b of $('dialogContent').querySelectorAll('button,select,input'))b.disabled=true
    $('confirmImport').textContent=split==='things'?'Finding what can move…':'Reading model…'
    await new Promise(r=>setTimeout(r,30))
    try{
      const origin=mode==='world'?new T.Vector3():point||new T.Vector3(app.controls.target.x,
        Math.max(0,new T.Box3().setFromObject(app.group).max.y)+.15,app.controls.target.z)
      const {scene:next,assets}=await importers.open(files,{root:file,mode,unit,split,origin,
        base:{scene:world,assets:app.assets},
        // Give the page a moment to draw, but not after every small step.
        onProgress:text=>{
          const now=performance.now()
          if(now-shown<120)return
          shown=now
          $('confirmImport').textContent=text
          return new Promise(r=>setTimeout(r,0))
        }})
      if(!$('modal').open)return
      const first=mode==='world'?0:world.items.length
      const count=next.items.length-first
      for(const [id,asset] of assets)app.assets.set(id,asset)
      $('modal').close()
      if(mode==='world')replace(next)
      else{
        const before=world
        world=next
        selected=next.items[first].id
        tab='object'
        commit(before)
        app.fit()
      }
      const found=foundIn(next)
      if(mode==='world'&&found)return requestAnimationFrame(()=>showFound(next,found))
      toast('Imported '+count+' '+(count===1?'body':'bodies')+' · Check scale and collision settings')
    }catch(e){
      $('error').textContent=e.message||'Cannot read this model.'
      $('error').hidden=false
    }finally{
      busy=false
      for(const b of $('dialogContent').querySelectorAll('button,select,input'))b.disabled=false
      $('confirmImport').textContent='Import'
      $('play').disabled=false
    }
  }
}
// Say what was found in a model and offer goals that fit it.
const longest=o=>Number(Math.max(...o.size).toPrecision(3))
// The guesses behind a scene read from a model, ready to be corrected.
function guesses(scene){
  const known=thrower(scene,app.assets)??scene.items.find(o=>o.dynamic)??scene.items[0]
  return '<details id="guesses"><summary>Correct my guesses</summary><form id="guessForm">'+
    '<label class="line">Longest side of<select id="guessThing">'+scene.items.slice(0,300).map(o=>'<option value="'+o.id+'"'+(o===known?' selected':'')+'>'+escape(o.name)+'</option>').join('')+'</select></label>'+
    '<label class="line">in metres<input id="guessLong" type="number" min="0.001" step="any" required value="'+longest(known)+'"></label>'+
    '<p class="note">Everything else keeps its proportion to it. Weights change with size.</p>'+
    '<div class="guessList"><table><thead><tr><th>Thing</th><th>Can move</th><th>Weight, kg</th></tr></thead><tbody>'+
    scene.items.slice(0,300).map(o=>{const kg=Number(o.mass.toPrecision(3));return '<tr data-thing="'+o.id+'"><td>'+escape(o.name)+'</td><td><input type="checkbox" aria-label="'+escape(o.name)+' can move" data-was="'+(o.dynamic?1:0)+'"'+(o.dynamic?' checked':'')+'></td><td><input type="number" aria-label="Weight of '+escape(o.name)+' in kilograms" min="0.001" max="10000" step="any" required data-was="'+kg+'" value="'+kg+'"></td></tr>'}).join('')+
    '</tbody></table></div><p class="error" id="guessError" hidden></p><button class="outline" type="submit">Apply</button></form></details>'
}
// The selection we made in a scene with nothing to throw. Launching that very thing is rarely what someone wants:
// "knock the king off the board" is not about throwing the king.
let unasked=null
function addBall(ball){
  const before=world
  world=clone(world);world.items.push(ball)
  selected=ball.id;unasked=null;commit(before)
}
function showFound(scene,found){
  let actor=thrower(scene,app.assets)
  const spare=actor?null:ballFor(scene,app.assets)
  const goals=ideas(spare?{...scene,items:[...scene.items,spare]}:scene,actor??spare)
  dialog(scene.name,report(scene,found).map(t=>'<p>'+escape(t)+'</p>').join('')+
    (goals.length?'<h3>Try one</h3>'+goals.map((g,i)=>'<button class="outline" data-idea="'+i+'">'+escape(g)+'</button>').join('')+
      (spare?'<p class="note">Nothing here is easy to throw, so this adds a ball.</p>':''):'')+
    '<form id="foundAskForm" style="display:flex;gap:6px;margin:10px 0 6px"><input id="foundAskInput" type="text" maxlength="320" placeholder="Or ask your own goal, or &quot;What could happen?&quot;" style="flex:1"><button type="submit" class="primary">Explore futures</button></form>'+
    guesses(scene)+
    '<button class="outline" id="foundClose">Look around in editor</button>')
  $('guessForm').onsubmit=e=>{
    e.preventDefault()
    const things={},long=Number($('guessLong').value),id=$('guessThing').value
    for(const row of $('guessForm').querySelectorAll('[data-thing]')){
      const [move,mass]=row.querySelectorAll('input')
      if(move.checked!==(move.dataset.was==='1'))(things[row.dataset.thing]??={}).dynamic=move.checked
      if(mass.value!==mass.dataset.was)(things[row.dataset.thing]??={}).mass=Number(mass.value)
    }
    try{
      const was=Math.max(...world.items.find(o=>o.id===id).size),next=correct(world,{things,size:Math.abs(long-Number(was.toPrecision(3)))>1e-9?{id,long}:undefined}),before=world
      world=next;commit(before);app.fit()
      showFound(world,foundIn(world))
    }catch(error){$('guessError').textContent=error.message;$('guessError').hidden=false}
  }
  $('guessThing').onchange=()=>{$('guessLong').value=longest(world.items.find(o=>o.id===$('guessThing').value))}
  $('foundClose').onclick=()=>$('modal').close()
  const pick=actor??scene.items.find(o=>o.dynamic)
  if(pick){selected=pick.id;tab='object';refresh()}
  unasked=actor?null:selected
  for(const b of $('dialogContent').querySelectorAll('[data-idea]'))b.onclick=()=>{
    $('modal').close()
    if(spare){addBall(spare);actor=spare}
    selected=actor.id;tab='object';refresh()
    $('editorGoal').value=goals[+b.dataset.idea]
    explore()
    if(!explorer)return
    $('goalText').value=goals[+b.dataset.idea]
    $('goalText').dispatchEvent(new Event('input'))
    if(!$('runBatch').disabled)$('experiment').requestSubmit()
  }
  if($('foundAskForm'))$('foundAskForm').onsubmit=e=>{
    e.preventDefault()
    const ask=$('foundAskInput').value.trim()||'What could happen?'
    $('modal').close()
    if(spare){addBall(spare);actor=spare}
    if(actor){selected=actor.id;tab='object';refresh()}
    $('editorGoal').value=ask
    explore()
    if(!explorer)return
    explorer.futures?.handleFollowUp(ask)
  }
}
async function save(scene=world,portable=false){
  if(busy)return
  const snapshot=clone(scene)
  const builder=snapshot.context?.extensions?.builder
  if(typeof builder?.source==='string'&&typeof builder.goal==='string'){
    builder.goal=$(explorer?'goalText':'editorGoal').value
    builder.actor=explorer?explorer.actor.id:item()?.dynamic?selected:builder.actor
  }
  try{
    const blob=new Blob([await (portable?serializeWorld:serialize)(snapshot,app.assets)],{type:'application/json'})
    const a=document.createElement('a')
    a.download=snapshot.name.replace(/[^a-zA-Z0-9-_]+/g,'-')+(portable?'.aiworld':'.afterimage')
    a.href=URL.createObjectURL(blob)
    a.click()
    setTimeout(()=>URL.revokeObjectURL(a.href),30000)
    toast(portable?'Exported portable world and embedded assets.':sim?'Saved the starting layout. Pause and keep a pose to save it instead.':'Saved world with its assets')
  }catch(e){toast(e.message)}
}
const challenges={bank,relay,window:windowShot}
async function sceneChallenge(key){
  if(!editable())return
  // The example files also support ordinary playback. Start search from rest.
  const data=JSON.parse(challenges[key])
  const cue=data.scene.items.find(o=>o.name==='Cue')
  cue.vel=[0,0,0]
  if(!await restore(new File([JSON.stringify(data)],key+'.afterimage')))return
  explore()
  if(!explorer)return
  $('customLimits').checked=true
  const settings={amount:16,horizon:2,strategy:'scene',minSpeed:4,maxSpeed:16,
    heading:0,spread:40,lowY:0,highY:key==='window'?9:0}
  for(const [id,value] of Object.entries(settings))$(id).value=value
  $('goalText').value=key==='relay'?'Hit Goal via Relay':'Hit Goal without touching Barrier'
  $('goalText').dispatchEvent(new Event('input'))
  $('firstMode').click()
  $('experiment').requestSubmit()
}
async function slideChallenge(guided=false){
  if(!editable()||!await restore(new File([slide],'Slide.afterimage')))return
  explore()
  if(!explorer)return
  $('amount').value='512'
  $('horizon').value='4'
  if(guided){
    $('goalText').value='Hit the end bumper without touching obstacle 1'
    if(guided==='learned'||guided==='adaptive'){
      $('amount').value=guided==='adaptive'?'16':'32'
      $('strategy').value=guided==='adaptive'?'hybrid':'learned'
    }
    if(guided==='gpu'){
      $('amount').value='32'
      $('strategy').value='gpu'
    }
    $('goalText').dispatchEvent(new Event('input'))
    if(guided==='adaptive')$('firstMode').click()
    $('experiment').requestSubmit()
    return
  }
  $('maxSpeed').value='10'
  $('highY').value='5'
  $('ranking').value='variety'
  $('hit').value=String(world.items.findIndex(i=>i.name==='End_bumper'))
  $('avoid').value=String(world.items.findIndex(i=>i.name==='Obstacle_1'))
  $('experiment').requestSubmit()
}
function exampleGoal(){
  const actor=item()?.dynamic?item():world.items.find(o=>o.dynamic)
  if(!actor)return 'Add a movable object to search for a launch'
  const others=world.items.filter(o=>o!==actor)
  if(world.systems?.joints.length&&others.some(o=>o.kind==='Domino'&&o.dynamic))return 'Knock over all the dominoes'
  const target=others.find(o=>/bumper|target|goal/i.test(o.name))
  if(target){
    const avoid=others.find(o=>o!==target&&/obstacle|domino/i.test(o.name))
    const ref=o=>world.items.filter(i=>i.name===o.name).length===1?o.name.replaceAll('_',' '):'#'+(world.items.indexOf(o)+1)
    return 'Hit '+ref(target)+(avoid?' without touching '+ref(avoid):'')
  }
  return others.length?'Hit #'+(world.items.indexOf(others[0])+1):'Travel 5 m and rise 1 m'
}
// In an opened scene a ball is thrown unless someone clearly chose something else. With nothing selected, or with
// the king selected to change its weight, "knock the king off the board" must not end in throwing the king.
function aimWithBall(){
  const text=$('editorGoal').value.trim(),at=world.items.findIndex(i=>i.id===selected),one=world.items[at]
  let ball=thrower(world,app.assets)
  const about=actor=>{try{return compileScenario(text,{engine:'rapier',world,actor}).goal.rules.some(r=>[r.target,r.subject,...(r.targets??[]),...(r.subjects??[])].includes(at))}catch{return null}}
  if(one?.dynamic&&selected!==unasked){
    const told=text.toLowerCase().match(/^(?:throw|toss|launch|fling|flick|roll|slide|drop) (?:the )?(.*)/)?.[1]?.startsWith(one.name.toLowerCase())
    if(told||!text||about(at)===false||ball&&!about(world.items.indexOf(ball)))return
  }
  if(!ball){
    ball=ballFor(world,app.assets)
    if(!ball)return
    addBall(ball);toast('Added a ball to throw. Select another object first to launch that instead.')
  }
  selected=ball.id
}
function explore(){
  if(!editable()||drag||app.gizmo.dragging)return
  if(foundIn(world))aimWithBall()
  if(!world.items.some(i=>i.dynamic))return toast('Add a ball or make an object dynamic before exploring.')
  const id=selected
  explorer=new Explorer(app,world,id,launch=>{
    $('editorGoal').value=$('goalText').value
    explorer.free()
    explorer=null
    if(launch){
      change(()=>{
        selected=launch.actor
        item().vel=[...launch.vel]
        tab='object'
      })
      toast('Launch applied. Press Space to play or Undo to restore.')
    }else refresh()
    app.fit()
  },save,(modWorld,goalText,opts={})=>{
    explorer.free()
    explorer=null
    if(opts.openFilm){openFilm();return}
    replace(modWorld)
    if(opts.actorId&&world.items.some(i=>i.id===opts.actorId&&i.dynamic))selected=opts.actorId
    if(goalText!=null)$('editorGoal').value=goalText
    explore()
    if(!explorer)return
    if(opts.horizon)$('horizon').value=String(opts.horizon)
    if(opts.amount)$('amount').value=String(opts.amount)
    if(opts.customLimits){
      $('customLimits').checked=true
      for(const [k,v] of Object.entries(opts.limits||{}))$(k).value=String(v)
    }
    $('goalText').value=$('editorGoal').value
    $('goalText').dispatchEvent(new Event('input'))
    if(opts.plan)keepPlan(explorer,opts.plan)
    else if(opts.autoRun&&!$('runBatch').disabled)$('experiment').requestSubmit()
    else $('goalText').focus()
  })
}
function openPendulum(){
  replace(pendulum())
  app.fit(null,new T.Vector3(.35,.54,1).normalize())
  tab='world'
  panel()
  $('inspector').scrollTop=0
  toast('Press Space to play. Reset and switch off the zone to compare.')
}
let learnPanel=null,learnWorkerUrl
function openLearn(){
  if(!editable()||drag||app.gizmo.dragging)return
  if(foundIn(world))aimWithBall()
  if(!world.items.some(o=>o.dynamic))return toast('Add a ball or make an object dynamic first.')
  learnPanel=new LearnPanel(app,world,selected,{
    close(){learnPanel.free();learnPanel=null;refresh();app.fit()},
    replace(next,id){replace(next);if(world.items.some(i=>i.id===id))selected=id;tab='world';refresh();toast('Added to this world. It is an ordinary part of the scene now: edit it, switch it off, or undo.')},
    worker:()=>new Worker(learnWorkerUrl??=URL.createObjectURL(new Blob([__FUTURE_WORKER__],{type:'text/javascript'}))),
    film:()=>openFilm(),
  })
}
let filmPanel=null
function openFilm(file){
  filmPanel?.free()
  filmPanel=new FilmPanel({
    worker:()=>new Worker(learnWorkerUrl??=URL.createObjectURL(new Blob([__FUTURE_WORKER__],{type:'text/javascript'}))),
    close(){filmPanel=null},
    async open(next){
      if(learnPanel){learnPanel.close()}
      replace(next);selected=next.items[0].id;tab='world';refresh();app.fit()
      toast('This world was learned from your video. Press Space to play it, or change anything in it.')
    },
  },file)
}
const isFilm=f=>/^video\//.test(f.type)||/\.(mp4|m4v|mov|webm|mkv)$/i.test(f.name)
function openHidden(){
  if(!editable()||drag||app.gizmo.dragging)return
  hiddenPanel=new HiddenPanel(app,()=>{
    hiddenPanel.free()
    hiddenPanel=null
    refresh()
    app.fit()
  })
}
function actions(){
  $('hiddenBtn').onclick=()=>openHidden()
  $('learnBtn').onclick=()=>openLearn()
  $('compare').onclick=()=>{
    if(!editable()||drag||app.gizmo.dragging)return
    if(!world.items.some(o=>o.dynamic))return toast('Add a ball or make an imported object dynamic to record a demonstration.')
    comparison=new Comparison(app,world,selected,()=>{
      comparison.free()
      comparison=null
      refresh()
      app.fit()
    },scene=>save(scene,true))
  }
  function openPrompt(run){
    const text=$('editorGoal').value.trim()
    explore()
    if(!explorer)return
    if(!text&&!run&&explorer.futures?.store?.branchOrder?.length)return
    if(/^(?:what could happen|show me what could happen|explore(?: all)?(?: futures| outcomes| possibilities)?)\??$/i.test(text)){
      $('goalText').value=''
      $('goalText').dispatchEvent(new Event('input'))
      $('amount').value='256'
      if(run&&!$('runBatch').disabled)$('experiment').requestSubmit()
      return
    }
    $('goalText').value=text
    $('goalText').dispatchEvent(new Event('input'))
    if(run&&text&&!$('runBatch').disabled)$('experiment').requestSubmit()
    else $('goalText').focus()
  }
  const build=setupBuilder((plan,search)=>{
    replace(plan.world)
    if(search){
      $('amount').value='256'
      $('horizon').value=String(plan.seconds)
      openPrompt(true)
    }
  })
  $('buildWorld').onclick=()=>{
    if(!editable()||drag||app.gizmo.dragging)return
    const meta=world.context?.extensions?.builder
    const source=meta?.source
    if(typeof source==='string'&&source.length<=16000){
      build(Number.isInteger(meta.seed)?{source,seed:meta.seed}:source)
    }else build(null)
  }
  $('editorPrompt').onsubmit=e=>{e.preventDefault();openPrompt(true)}
  $('tryPrompt').onclick=()=>{
    if(!world.items.some(o=>o.dynamic))return toast('Add a ball or make an object dynamic before exploring.')
    $('editorGoal').value=exampleGoal()
    $('editorGoal').focus()
  }
  $('explore').onclick=()=>openPrompt(false)
  $('play').onclick=toggle
  $('step').onclick=()=>{
    if(!busy&&start()){
      running=false
      sim.step()
      sim.sync(app.views)
      pause()
    }
  }
  $('scrub').oninput=e=>{
    if(!sim)return
    const n=Number(e.target.value)
    sim.seek(n)
    sim.sync(app.views)
    pause()
  }
  $('keep').onclick=keep
  $('reset').onclick=reset
  $('search').onclick=()=>{
    const f=$('filter')
    f.hidden=!f.hidden
    if(f.hidden){f.value='';list()}else f.focus()
  }
  $('filter').oninput=list
  $('undo').onclick=()=>travel(past,future)
  $('redo').onclick=()=>travel(future,past)
  $('home').onclick=()=>nativePanel?nativePanel.fit():hiddenPanel?hiddenPanel.fit():learnPanel?learnPanel.frame():app.fit()
  let axis=0
  $('axis').onclick=()=>{
    const angles=[new T.Vector3(0,1,.0001).normalize(),new T.Vector3(0,0,1),new T.Vector3(1,0,0),undefined]
    const dir=angles[axis++%4]
    if(nativePanel)nativePanel.fit(dir)
    else app.fit(null,dir)
  }
  $('grid').onclick=()=>{
    app.grid.visible=!app.grid.visible
    app.dirty=true
    $('grid').classList.toggle('active',app.grid.visible)
  }
  for(const b of document.querySelectorAll('[data-mode]'))b.onclick=()=>modeSelect(b.dataset.mode)
  $('picker').onchange=e=>openFiles([...e.target.files])
  $('mjFolder').onchange=e=>{
    const files=[...e.target.files].filter(f=>/\.(xml|mjcf|stl|obj|msh|png|jpg|jpeg|bmp|bin|hfield|vtu|ply|webp)$/i.test(f.name))
    const models=files.filter(f=>importers.adapter(f)?.id==='mjcf')
    if(!models.length)return toast('Choose a folder containing MJCF XML.')
    chooseModel(files,models)
  }
  $('openWorld').onclick=()=>chooseFiles(true)
  $('import').onclick=()=>{
    if(!editable())return
    const live=location.protocol==='http:'
    dialog('Import a world','<p>Choose a scene or drop files onto the viewport.</p><p><b>GLB, glTF, OBJ, FBX, STL, PLY, DAE, 3MF</b></p><p class="note">Select companion files together with the model. Files stay on this computer.</p>'+
      '<button class="primary" id="browse">Choose files</button><button class="outline" id="native">Open .aiworld or .afterimage</button>'+
      (live?'<p><b>Native MuJoCo</b> · Choose trusted MJCF files above or select a dedicated model folder with its assets.</p><button class="outline" id="mjBrowse">Choose model folder</button><button class="outline" id="mjExample">Try the sweep arm</button><button class="outline" id="mjAgentExample">Try HalfCheetah + SAC agent</button>':
      '<p><b>Offline MJCF</b> · Simple primitives use Rapier. Start the local server for native MuJoCo.</p>'))
    if(live){
      $('mjBrowse').onclick=()=>{$('modal').close();$('mjFolder').value='';$('mjFolder').click()}
      $('mjExample').onclick=()=>{$('modal').close();nativeDemo()}
      $('mjAgentExample').onclick=()=>{$('modal').close();nativeAgentDemo()}
    }
    $('browse').onclick=()=>{$('modal').close();chooseFiles(false)}
    $('native').onclick=()=>{$('modal').close();chooseFiles(true)}
  }
  $('save').onclick=()=>save()
  $('worldMenu').onclick=()=>{
    if(!editable())return
    dialog('Choose a scene','<p>Switch layouts or start fresh. Undo brings the previous scene back.</p>'+
      '<button class="sample" data-scene="pendulum">'+icon('Waypoints',20)+'Pendulum relay · Hinge and field</button>'+
      [['bank','Waypoints','Scene-aware · Bank shot'],['adaptive','Waypoints','Adaptive search · Find one'],['goal','Waypoints','Goal search · Find the bumper'],['hybrid','Waypoints','Neural search · Compare paths'],['empty','Plus','Empty world'],['cascade','Shapes','Kinetic cascade'],['stack','Layers','Tower test'],['slide','Waypoints','Slide challenge · 512 launches']].map(([k,i,n])=>
      '<button class="sample" data-scene="'+k+'">'+icon(i,20)+n+'</button>').join(''))
    for(const b of document.querySelectorAll('[data-scene]'))b.onclick=()=>{
      $('modal').close()
      if(Object.hasOwn(challenges,b.dataset.scene))return sceneChallenge(b.dataset.scene)
      if(b.dataset.scene==='goal')return slideChallenge(true)
      if(b.dataset.scene==='adaptive')return slideChallenge('adaptive')
      if(b.dataset.scene==='hybrid')return slideChallenge('learned')
      if(b.dataset.scene==='slide')return slideChallenge()
      if(b.dataset.scene==='pendulum')return openPendulum()
      replace(sample(b.dataset.scene))
    }
  }
  $('help').onclick=()=>dialog('Sandbox controls',[
    ['Orbit / zoom','Drag background / scroll'],['Pan','Right drag'],['Move on ground','Drag an object'],['Move in camera plane','Alt + drag'],['Select / move / rotate / scale','Q / W / E / R'],['Focus / frame scene','F / H'],['Play or pause','Space'],['Reset / step','Backspace / .'],['Throw during play','Drag and release'],['Duplicate / delete','Ctrl D / Delete'],['Undo / redo','Ctrl Z / Ctrl Shift Z'],['Save world','Ctrl S']
  ].map(([k,v])=>'<div class="line"><span>'+k+'</span><b>'+v+'</b></div>').join('')+'<p class="note">Scrub recent motion and press Play to branch. Save world stores the starting layout. Use pose as start to keep a paused arrangement. All files stay on this device.</p>')
  document.addEventListener('keydown',e=>{
    if($('modal').open||$('builder').open||$('cfDialog').open||busy||drag||e.target.matches('input,select,textarea'))return
    const k=e.key.toLowerCase()
    if(hiddenPanel){
      if(k==='escape')$('hidExit').click()
      if(k==='h')hiddenPanel.fit()
      return
    }
    if(learnPanel){
      if(k==='escape')$('learnExit').click()
      if(k===' '){e.preventDefault();if(!e.repeat)$('learnPlay').click()}
      if(k==='h')learnPanel.frame()
      return
    }
    if(nativePanel){
      if(k==='escape')closeNative()
      if(k===' '){e.preventDefault();nativePanel.toggle()}
      if(k==='h')nativePanel.fit()
      return
    }
    if(comparison){
      if(k==='escape')$('v2Exit').click()
      if(k===' '){e.preventDefault();if(!e.repeat)comparison.toggle()}
      if(k==='h')comparison.fit()
      return
    }
    if(explorer){
      if(k==='escape')$('exitLab').click()
      if(k===' '){e.preventDefault();if(!e.repeat)explorer.toggle()}
      if(k==='h')app.fit()
      return
    }
    const fn=e.metaKey||e.ctrlKey?{z:()=>$(e.shiftKey?'redo':'undo').click(),y:()=>$('redo').click(),d:cloneSelected,s:()=>save()}[k]:
      {' ':toggle,'.':()=>$('step').click(),backspace:reset,delete:remove,q:()=>modeSelect('select'),w:()=>modeSelect('translate'),
        e:()=>modeSelect('rotate'),r:()=>modeSelect('scale'),f:()=>app.fit(selected),h:()=>app.fit(),g:()=>$('grid').click(),escape:()=>select(null),'?':()=>$('help').click()}[k]
    if(fn){e.preventDefault();if(!e.repeat||k==='.')fn()}
  })
  document.addEventListener('visibilitychange',()=>{
    if(document.hidden&&running)pause()
    if(document.hidden&&explorer)explorer.play(false)
    if(document.hidden&&comparison)comparison.play(false)
    if(document.hidden&&nativePanel)nativePanel.play(false)
  })
}

async function boot(){
  await initPhysics()
  const [route,example]=location.hash.split('/')
  const study=studies.find(s=>s.id===example)||studies[0]
  const builder=route==='#build'||(!route&&document.body.dataset.start==='build')
  if(!builder&&(route==='#showcase'||(!route&&document.body.dataset.start)))return showcase(study)
  if(route==='#vault'){
    world=study.create()
    selected=world.items[0].id
    $('editorGoal').value=study.mission
  }
  app=new Viewport(canvas,$('axis'))
  pointers()
  inspectorEvents()
  actions()
  refresh()
  app.fit()
  $('boot').hidden=true
  requestAnimationFrame(frame)
  if(builder)$('buildWorld').click()
  if(location.hash==='#mujoco')await nativeDemo()
  if(location.hash==='#parcel'&&await restore(new File([parcel],'Parcel.aiworld'))){
    $('worldTab').click()
    $('worldData').scrollIntoView({block:'center'})
  }
  if(location.hash==='#v2'&&await restore(new File([bank],'bank.afterimage'))){
    $('compare').click()
    $('v2Effect').value='drag'
    $('v2Record').click()
    $('v2Run').click()
  }
  if(location.hash==='#compare')$('compare').click()
  if(location.hash==='#hidden')openHidden()
  if(location.hash==='#learn')openLearn()
  if(location.hash==='#film')openFilm()
  if(location.hash==='#pendulum')openPendulum()
  if(location.hash==='#slide')await slideChallenge()
  if(location.hash==='#goal')await slideChallenge(true)
  if(location.hash==='#hybrid')await slideChallenge('learned')
  if(location.hash==='#adaptive')await slideChallenge('adaptive')
  if(location.hash==='#gpu')await slideChallenge('gpu')
  if(Object.hasOwn(challenges,location.hash.slice(1)))await sceneChallenge(location.hash.slice(1))
}
boot().catch(e=>{
  console.error(e)
  $('boot').textContent='Could not start. Enable WebGL 2 and WebAssembly in your browser. '+e.message
})
