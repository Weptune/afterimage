import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {createView} from './world.js'
import {buildPrompt,starters,proceduralStarters} from './world-prompt.js'
import {$} from './ui.js'

// Render only when the scene, camera or panel changes. No simulation or
// mutation of the live editor happens while the dialog is open.
function preview(){
  const canvas=$('buildCanvas')
  const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:true})
  renderer.setPixelRatio(Math.min(devicePixelRatio,2))
  renderer.shadowMap.enabled=true
  renderer.shadowMap.type=T.PCFShadowMap
  const scene=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,.01,800)
  const orbit=new OrbitControls(camera,canvas)
  orbit.enablePan=orbit.enableZoom=false
  orbit.maxPolarAngle=Math.PI*.49
  const sun=new T.DirectionalLight(0xfff6df,2.2)
  sun.castShadow=true
  sun.shadow.mapSize.set(1024,1024)
  sun.shadow.bias=-.0002
  const objects=new T.Group()
  scene.add(objects,sun,sun.target,new T.HemisphereLight(0xffffff,0xfaf2e5,1.95))
  const floor=new T.Mesh(new T.PlaneGeometry(400,400),new T.ShadowMaterial({opacity:.21}))
  floor.receiveShadow=true
  floor.rotation.x=-Math.PI/2
  const grid=new T.GridHelper(300,300,0xc2c2b8,0xc2c2b8)
  grid.material.transparent=true
  grid.material.opacity=.48
  grid.position.y=-.003
  scene.add(grid,floor)
  let span=0,height=0
  function draw(){
    if(!canvas.clientWidth||!span)return
    const aspect=canvas.clientWidth/canvas.clientHeight
    const h=Math.max(height*.85,span*.62/aspect)
    Object.assign(camera,{left:-h*aspect,right:h*aspect,top:h,bottom:-h})
    camera.updateProjectionMatrix()
    renderer.setSize(canvas.clientWidth,canvas.clientHeight,false)
    renderer.render(scene,camera)
  }
  orbit.addEventListener('change',draw)
  const observer=new ResizeObserver(draw)
  observer.observe(canvas)
  function clear(){
    span=0
    objects.traverse(node=>{node.geometry?.dispose();node.material?.dispose()})
    objects.clear()
    renderer.renderLists.dispose()
    renderer.clear()
  }
  function show(world){
    clear()
    const assets=new Map()
    for(const o of world.items)objects.add(createView(o,assets))
    const box=new T.Box3().setFromObject(objects)
    const center=box.getCenter(new T.Vector3()),s=box.getSize(new T.Vector3())
    const radius=s.length()
    sun.target.position.copy(center)
    sun.position.copy(center).addScaledVector(new T.Vector3(-1,2,1),radius)
    const light=sun.shadow.camera
    Object.assign(light,{left:-radius,right:radius,top:radius,bottom:-radius,far:5*radius})
    light.updateProjectionMatrix()
    orbit.target.copy(center)
    camera.position.copy(center).addScaledVector(new T.Vector3(-.45,.48,1),radius*2)
    orbit.update()
    span=Math.max(radius,3)
    height=Math.max(2,s.y+.42*s.z+.18*s.x)
    draw()
  }
  return {show,clear}
}

export function setupBuilder(apply){
  const dialog=$('builder'),input=$('worldText'),run=$('buildRun'),edit=$('buildEdit')
  const seedInput=$('buildSeed'),reroll=$('buildReroll')
  const modePrompt=$('buildModePrompt'),modeJson=$('buildModeJson')
  const procBox=$('buildProcExamples'),classicBox=$('buildExamples')
  let view,plan,timer,lastPromptText=''
  const getSeed=()=>Math.max(1,Math.min(999999,Math.trunc(Number(seedInput?.value)||1)))
  const setModeUi=isJson=>{
    input.classList.toggle('json',isJson)
    if(modePrompt)modePrompt.setAttribute('aria-pressed',String(!isJson))
    if(modeJson)modeJson.setAttribute('aria-pressed',String(isJson))
  }
  function update(){
    clearTimeout(timer)
    plan=null
    const txt=input.value.trim()
    const isJson=txt.startsWith('{')
    setModeUi(isJson)
    if(!isJson&&txt)lastPromptText=input.value
    for(const [i,button] of Array.from(classicBox.children).entries())
      button.setAttribute('aria-pressed',String(input.value===starters[i][1]))
    if(procBox){
      for(const [i,button] of Array.from(procBox.children).entries())
        button.setAttribute('aria-pressed',String(input.value===proceduralStarters[i][1]))
    }
    try{
      const next=buildPrompt(input.value,getSeed())
      canvasVisible(true)
      view.show(next.world)
      const {items,gravity,systems}=next.world
      const parts=[items.length+' '+(items.length===1?'body':'bodies')]
      if(systems?.joints.length)parts.push(systems.joints.length+' '+(systems.joints.length===1?'joint':'joints'))
      if(systems?.fields.length)parts.push(systems.fields.length+' '+(systems.fields.length===1?'field':'fields'))
      if(systems?.agents.length)parts.push(systems.agents.length+' '+(systems.agents.length===1?'mover':'movers'))
      parts.push(gravity+' m/s²')
      $('buildStats').textContent=parts.join('  /  ')
      $('buildActor').textContent='Launch '+items[next.actor].name+'   /   '+(next.suggested?'Suggested goal':'Goal checks')
      $('buildRules').textContent=next.lines.join('  ·  ')
      plan=next
    }catch(e){
      view.clear()
      $('buildError').textContent=e.message
      $('buildActor').textContent='Preview paused'
      $('buildRules').textContent='Edit the description, blueprint JSON or choose an example.'
    }
    $('buildError').hidden=!!plan
    canvasVisible(!!plan)
    run.disabled=edit.disabled=!plan
  }
  function canvasVisible(on){
    for(const id of ['buildCanvas','buildStats','orbitHint'])$(id).hidden=!on
  }
  function fill(text){
    input.value=text
    update()
    input.focus()
    input.setSelectionRange(0,0)
  }
  if(procBox){
    for(const [name,text] of proceduralStarters){
      const button=document.createElement('button')
      button.type='button'
      button.textContent=name
      button.onclick=()=>fill(text)
      procBox.append(button)
    }
  }
  for(const [name,text] of starters){
    const button=document.createElement('button')
    button.type='button'
    button.textContent=name
    button.onclick=()=>fill(text)
    classicBox.append(button)
  }
  if(seedInput){
    seedInput.oninput=()=>update()
  }
  if(reroll){
    reroll.onclick=()=>{
      if(seedInput)seedInput.value=String((getSeed()%999)+1)
      if(input.value.trim().startsWith('{')){
        try{
          const bp=JSON.parse(input.value)
          bp.seed=getSeed()
          input.value=JSON.stringify(bp,null,2)
        }catch{}
      }
      update()
    }
  }
  if(modePrompt){
    modePrompt.onclick=()=>{
      if(input.value.trim().startsWith('{')){
        fill(lastPromptText||proceduralStarters[0][1])
      }
    }
  }
  if(modeJson){
    modeJson.onclick=()=>{
      if(input.value.trim().startsWith('{'))return
      if(plan?.blueprint){
        input.value=JSON.stringify(plan.blueprint,null,2)
      }else{
        const samplePlan=buildPrompt(proceduralStarters[0][1],getSeed())
        input.value=JSON.stringify(samplePlan.blueprint,null,2)
      }
      update()
    }
  }
  input.oninput=()=>{
    plan=null
    run.disabled=edit.disabled=true
    clearTimeout(timer)
    timer=setTimeout(update,140)
  }
  input.onkeydown=e=>{
    if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)&&!e.isComposing){
      e.preventDefault()
      update()
      run.click()
    }
  }
  function accept(search){
    if(!plan)return
    const next=plan
    dialog.close()
    apply(next,search)
  }
  edit.onclick=()=>accept(false)
  run.onclick=()=>accept(true)
  $('buildClose').onclick=()=>dialog.close()
  dialog.onclose=()=>{
    if(dialog.open)return
    clearTimeout(timer)
    view?.clear()
    plan=null
  }
  return source=>{
    dialog.showModal()
    view??=preview()
    if(source&&typeof source==='object'){
      if(seedInput&&Number.isInteger(source.seed))seedInput.value=String(source.seed)
      fill(source.source||input.value||starters[0][1])
    }else{
      fill(source||input.value||starters[0][1])
    }
  }
}
