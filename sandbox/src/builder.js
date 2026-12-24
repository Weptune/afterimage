import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {createView} from './world.js'
import {Simulation} from './runtime.js'
import {buildPrompt,starters,proceduralStarters,sceneExamples,extractInlineSeed,MAX_SEED} from './world-prompt.js'
import {buildAiAssistantPrompt,buildAiRepairPrompt,extractAssistantPayload} from './scene-writers.js'
import {renderHighlightedSentenceHtml} from './claims.js'
import {preflightRapier} from './preflight.js'
import {$,escape} from './ui.js'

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
  const procBox=$('buildProcExamples'),classicBox=$('buildExamples'),sceneExSel=$('buildSceneExamples')
  const covBox=$('buildCoverage'),acceptWrap=$('buildAcceptWrap'),acceptChk=$('buildAcceptPartial'),settlePill=$('buildSettleStatus'),settleWarn=$('buildSettleWarn')
  const confirmChecksWrap=$('buildConfirmChecksWrap'),confirmChecksChk=$('buildConfirmChecks')
  const copyAiBtn=$('buildCopyAi'),copyRepairBtn=$('buildCopyRepair'),copyNote=$('buildCopyNote')
  const reqBanner=$('buildRequestBanner'),reqTextEl=$('buildRequestText'),clearReqBtn=$('buildClearRequest')
  let view,plan,timer,lastPromptText='',lastJsonText='',lastErrorMsg='',activeRequestPrompt=''
  let settleWorker=null,settleWorkerUrl=null,settleJobId=0,settleState='idle'
  function syncRequestBanner(showForJson){
    if(!reqBanner||!reqTextEl)return
    const show=Boolean(showForJson&&activeRequestPrompt)
    reqBanner.hidden=!show
    if(!show)return
    if(plan?.claimReport){
      reqTextEl.innerHTML=renderHighlightedSentenceHtml(plan.claimReport,escape)
    }else{
      reqTextEl.textContent=activeRequestPrompt
    }
  }
  function showCopyStatus(msg){
    if(!copyNote)return
    copyNote.textContent=msg
    clearTimeout(copyNote._t)
    copyNote._t=setTimeout(()=>{copyNote.textContent=''},2600)
  }
  function copyText(txt,label){
    const fallback=()=>{
      try{
        const ta=document.createElement('textarea')
        ta.value=txt
        ta.setAttribute('readonly','')
        ta.style.cssText='position:fixed;left:-9999px;top:0;opacity:0'
        document.body.appendChild(ta)
        ta.select()
        const ok=document.execCommand('copy')
        ta.remove()
        return ok
      }catch{return false}
    }
    if(navigator.clipboard?.writeText){
      navigator.clipboard.writeText(txt).then(
        ()=>showCopyStatus(label),
        ()=>showCopyStatus(fallback()?label:'Copy failed — select text manually')
      )
    }else{
      showCopyStatus(fallback()?label:'Copy failed — select text manually')
    }
    if(copyAiBtn)copyAiBtn.dataset.lastCopied=txt
  }
  function syncRepairButton(){
    if(!copyRepairBtn)return
    const hasErr=Boolean(lastErrorMsg)||settleState==='fail'||Boolean(plan?.coverage?.hasUnbuilt)||Boolean(plan?.needsGoalChecks)
    copyRepairBtn.hidden=!hasErr
  }
  const getSeed=()=>Math.max(1,Math.min(MAX_SEED,Math.trunc(Number(seedInput?.value)||1)))
  const setSeedVal=n=>{if(seedInput)seedInput.value=String(Math.max(1,Math.min(MAX_SEED,Math.trunc(Number(n)||1))))}
  function stopSettleWorker(){
    settleJobId++
    if(settleWorker){settleWorker.terminate();settleWorker=null}
  }
  function syncBuildButtons(){
    const needsChecks=Boolean(plan?.needsGoalChecks)
    const needsAccept=!needsChecks&&(Boolean(plan?.coverage?.hasUnbuilt)||settleState==='fail')
    const needsConfirmChecks=!needsChecks&&plan?.goalSource==='assistant_checks'
    if(acceptWrap){
      acceptWrap.hidden=!plan||!needsAccept
      if(!needsAccept&&acceptChk)acceptChk.checked=false
    }
    if(confirmChecksWrap){
      confirmChecksWrap.hidden=!plan||!needsConfirmChecks
      if(!needsConfirmChecks&&confirmChecksChk)confirmChecksChk.checked=false
    }
    const ready=Boolean(plan)&&(settleState==='ok'||settleState==='fail')
    edit.disabled=!ready
    run.disabled=!ready||needsChecks||(needsAccept&&!acceptChk?.checked)||(needsConfirmChecks&&!confirmChecksChk?.checked)
  }
  function clearCoverageUi(){
    if(covBox){covBox.innerHTML='';covBox.hidden=true}
    if(acceptWrap)acceptWrap.hidden=true
    if(acceptChk)acceptChk.checked=false
    if(confirmChecksWrap)confirmChecksWrap.hidden=true
    if(confirmChecksChk)confirmChecksChk.checked=false
  }
  function paintCoverage(cov,claimRep=null){
    if(!covBox)return
    if(!cov||!cov.items?.length){
      clearCoverageUi()
      return
    }
    covBox.hidden=false
    if(claimRep){
      const rows=[]
      if(!claimRep.hasClaims){
        rows.push('<div class="claimRow unchecked"><b>Not checked:</b> This answer was not checked against your sentence. Click <b>Copy repair prompt</b> to ask your assistant for a verifiable <code>claims</code> list.</div>')
      }
      for(const c of cov.items){
        if(!claimRep.hasClaims&&c.kind==='info')continue
        const cls=c.status==='built'?'yes':c.status==='assumed'?'assumed':c.status==='unchecked'?'unchecked':'no'
        const prefix=c.kind==='claim'?'':(c.status==='built'?'<b>yes:</b> ':c.status==='assumed'?'<b>assumed:</b> ':c.status==='unchecked'?'<b>unchecked:</b> ':'<b>no:</b> ')
        const bodyText=(c.kind==='goal'&&c.detail)?(c.detail.toLowerCase().startsWith(c.text.toLowerCase())?c.detail:c.text+' — '+c.detail):c.text
        rows.push('<div class="claimRow '+cls+'" title="'+escape(c.detail||'')+'">'+prefix+escape(bodyText)+'</div>')
      }
      covBox.innerHTML='<div class="claimList">'+rows.join('')+'</div>'
      return
    }
    covBox.innerHTML=cov.items.map(c=>{
      const label=c.status==='built'?'built':c.status==='assumed'?'assumed':c.status==='unchecked'?'unchecked':'not understood'
      return '<span class="covChip '+c.status+'" title="'+escape(c.detail||'')+'"><b>'+label+':</b> '+escape(c.text)+'</span>'
    }).join('')
  }
  function runWorkerSettle(next){
    stopSettleWorker()
    const jobId=settleJobId
    settleState='checking'
    if(settlePill){settlePill.textContent='Checking 2 s settle…';settlePill.className='settlePill checking'}
    if(settleWarn){settleWarn.hidden=true;settleWarn.textContent=''}
    syncBuildButtons()
    const assets=new Map()
    const views=new Map(next.world.items.map(o=>[o.id,createView(o,assets)]))
    const sim=new Simulation(next.world,assets,views)
    let bytes,allHandles,dynamic,rules
    try{
      bytes=sim.world.takeSnapshot()
      allHandles=next.world.items.map(o=>sim.bodies.get(o.id).handle)
      dynamic=next.world.items.flatMap((o,index)=>{
        if(!o.dynamic)return []
        const b=sim.bodies.get(o.id),p=b.translation(),q=b.rotation()
        return [{index,id:o.id,name:o.name,handle:b.handle,pos:[p.x,p.y,p.z],rot:[q.x,q.y,q.z,q.w]}]
      })
      rules=sim.rules
    }finally{sim.free()}
    if(!settleWorkerUrl)settleWorkerUrl=URL.createObjectURL(new Blob([__FUTURE_WORKER__],{type:'text/javascript'}))
    settleWorker=new Worker(settleWorkerUrl)
    settleWorker.onmessage=({data})=>{
      if(jobId!==settleJobId||!data.settleDone)return
      stopSettleWorker()
      if(data.issues?.length){
        settleState='fail'
        const msg='2 s settle test failed: '+data.issues[0].fix
        lastErrorMsg=msg
        if(settlePill){settlePill.textContent='2 s settle failed';settlePill.className='settlePill fail'}
        if(settleWarn){settleWarn.textContent=msg;settleWarn.hidden=false}
        syncRepairButton()
        syncBuildButtons()
      }else{
        settleState='ok'
        lastErrorMsg=''
        if(settlePill){settlePill.textContent='✓ Preflight & 2 s settle';settlePill.className='settlePill ok'}
        if(settleWarn){settleWarn.hidden=true;settleWarn.textContent=''}
        syncRepairButton()
        syncBuildButtons()
      }
    }
    settleWorker.postMessage({
      settleCheck:{
        jobId,bytes,allHandles,dynamic,rules,
        expectMotionIds:next.expectMotionIds?[...next.expectMotionIds]:[],
        seconds:2,
      },
    })
  }
  const setModeUi=(isJson,canJson)=>{
    input.classList.toggle('json',isJson)
    if(modePrompt)modePrompt.setAttribute('aria-pressed',String(!isJson))
    if(modeJson){
      modeJson.setAttribute('aria-pressed',String(isJson))
      modeJson.disabled=!isJson&&!canJson
      modeJson.title=!isJson&&!canJson?'Blueprint JSON is available for procedural worlds':'Inspect or edit the compiled Blueprint JSON'
    }
  }
  function syncSourceSeed(nextSeed){
    const txt=input.value.trim()
    if(txt.startsWith('{')){
      try{
        const bp=JSON.parse(input.value)
        bp.seed=nextSeed
        input.value=JSON.stringify(bp,null,2)
        lastJsonText=input.value
      }catch{}
      return
    }
    if(extractInlineSeed(input.value)!==null){
      input.value=input.value.replace(/((?:,\s*|\s+)seed\s+)\d+\b/i,'$1'+nextSeed)
    }
  }
  function update(){
    clearTimeout(timer)
    stopSettleWorker()
    plan=null
    lastErrorMsg=''
    settleState='idle'
    clearCoverageUi()
    if(settleWarn){settleWarn.hidden=true;settleWarn.textContent=''}
    if(settlePill){settlePill.textContent='';settlePill.className='settlePill'}
    syncRepairButton()
    const txt=input.value.trim()
    const extracted=extractAssistantPayload(txt)
    const isJson=Boolean(extracted)||txt.startsWith('{')||txt.startsWith('```')
    if(isJson){
      lastJsonText=input.value
    }else if(txt){
      if(input.value!==lastPromptText)lastJsonText=''
      lastPromptText=input.value
      activeRequestPrompt=txt
    }else{
      activeRequestPrompt=''
    }
    syncRequestBanner(isJson)
    // Single effective seed: sync #buildSeed directly from JSON or inline prompt seed before compiling!
    let effectiveSeed=getSeed()
    if(isJson){
      const parsed=extracted?.parsed
      if(Number.isInteger(parsed?.seed)&&parsed.seed>=1&&parsed.seed<=MAX_SEED){
        effectiveSeed=parsed.seed
        setSeedVal(effectiveSeed)
      }
    }else{
      const inlineSeed=extractInlineSeed(txt)
      if(inlineSeed!==null&&Number.isInteger(inlineSeed)&&inlineSeed>=1&&inlineSeed>=1&&inlineSeed<=MAX_SEED){
        effectiveSeed=inlineSeed
        setSeedVal(effectiveSeed)
      }
    }
    for(const [i,button] of Array.from(classicBox.children).entries())
      button.setAttribute('aria-pressed',String(input.value===starters[i][1]))
    if(procBox){
      for(const [i,button] of Array.from(procBox.children).entries())
        button.setAttribute('aria-pressed',String(input.value===proceduralStarters[i][1]))
    }
    try{
      const next=buildPrompt(input.value,effectiveSeed,{comparePrompt:isJson?activeRequestPrompt:''})
      // Run exact Rapier collider preflight before enabling Build!
      const rapierIssues=preflightRapier(next.world,{tol:0.006})
      if(rapierIssues.length){
        const top=rapierIssues[0]
        throw Error('Physics preflight conflict: '+top.a+' overlaps '+top.b+' by '+(top.depth*100).toFixed(1)+' cm ('+top.kind+').')
      }
      if(Number.isInteger(next.seed))setSeedVal(next.seed)
      setModeUi(isJson,Boolean(next.blueprint||next.scene||lastJsonText))
      const isFixed=!next.blueprint||Boolean(next.variation?.fixed)
      if(reroll){
        reroll.disabled=isFixed
        reroll.title=isFixed?'Fixed layout — no seeded parameters vary':'Reroll seed ('+(next.variation?.parameters?.join(', ')||'layout')+')'
      }
      if(seedInput)seedInput.disabled=isFixed
      canvasVisible(true)
      view.show(next.world)
      const {items,gravity,systems}=next.world
      const parts=[items.length+' '+(items.length===1?'body':'bodies')]
      if(systems?.joints.length)parts.push(systems.joints.length+' '+(systems.joints.length===1?'joint':'joints'))
      if(systems?.fields.length)parts.push(systems.fields.length+' '+(systems.fields.length===1?'field':'fields'))
      if(systems?.agents.length)parts.push(systems.agents.length+' '+(systems.agents.length===1?'mover':'movers'))
      parts.push(gravity+' m/s²')
      $('buildStats').textContent=parts.join('  /  ')
      const notes=[...(next.defaults??[]),...(next.assumptions??[]),...(next.warnings??[])]
      const noteStr=notes.length?'   /   '+notes.join(' · '):''
      $('buildActor').textContent='Launch '+items[next.actor].name+'   /   '+(next.needsGoalChecks?'Needs goal checks':next.goalSource==='assistant_checks'?'Assistant-written checks (confirm below)':next.suggested?'Suggested goal':'Goal checks')+noteStr
      $('buildRules').textContent=next.needsGoalChecks
        ?('You asked: '+next.goal+' · Needs goal_checks: '+next.goalError+' (click Copy repair prompt to add goal_checks)')
        :('You asked: '+next.goal+' · Afterimage will check: '+next.lines.join(' · '))
      plan=next
      syncRequestBanner(isJson)
      paintCoverage(next.coverage,next.claimReport)
      $('buildError').hidden=true
      syncRepairButton()
      runWorkerSettle(next)
    }catch(e){
      setModeUi(isJson,Boolean(lastJsonText))
      view.clear()
      clearCoverageUi()
      lastErrorMsg=e.message
      $('buildError').textContent=e.message
      $('buildError').hidden=false
      $('buildActor').textContent='Preview paused'
      $('buildRules').textContent='Edit the description, paste afterimage-scene JSON, or start from an example.'
      if(settlePill){settlePill.textContent='Invalid';settlePill.className='settlePill fail'}
      canvasVisible(false)
      syncRepairButton()
      syncBuildButtons()
    }
  }
  function canvasVisible(on){
    for(const id of ['buildCanvas','buildStats','orbitHint'])$(id).hidden=!on
  }
  function fill(text,{clearRequest=false}={}){
    lastJsonText=''
    if(clearRequest)activeRequestPrompt=''
    input.value=text
    update()
    input.focus()
    input.setSelectionRange(0,0)
  }
  if(clearReqBtn){
    clearReqBtn.onclick=()=>{
      activeRequestPrompt=''
      syncRequestBanner(false)
      update()
    }
  }
  if(copyAiBtn){
    copyAiBtn.onclick=()=>{
      const raw=input.value.trim()
      const isJ=Boolean(extractAssistantPayload(raw))||raw.startsWith('{')||raw.startsWith('```')
      const promptSrc=isJ?(activeRequestPrompt||lastPromptText||''):raw
      copyText(buildAiAssistantPrompt(promptSrc),'Copied instructions + 3 examples — paste into any AI assistant, then Ctrl+V the reply here!')
      input.focus()
      input.select()
    }
  }
  if(copyRepairBtn){
    copyRepairBtn.onclick=()=>{
      const promptSrc=activeRequestPrompt||lastPromptText||''
      const raw=input.value.trim()
      const ext=extractAssistantPayload(raw)
      const jsonSrc=ext?ext.jsonText:(raw.startsWith('{')?raw:(plan?.scene?JSON.stringify(plan.scene,null,2):''))
      const covMisses=(plan?.coverage?.items||[])
        .filter(c=>c.status==='not_understood'||(plan?.claimReport&&!plan.claimReport.hasClaims&&c.kind==='info'))
        .map(c=>c.text+(c.detail&&!c.text.includes(c.detail)?': '+c.detail:''))
      const goalErr=plan?.needsGoalChecks?['Needs goal_checks — built-in parser could not read "'+plan.goal+'": '+plan.goalError+' Add a structured goal_checks array matching the user goal while keeping "goal" verbatim.']:[]
      const allErrs=[...(lastErrorMsg?[lastErrorMsg]:[]),...goalErr,...covMisses]
      copyText(buildAiRepairPrompt(promptSrc,jsonSrc,allErrs.join('\n')),'Copied repair prompt — paste back into your AI assistant, then Ctrl+V the fix here!')
      input.focus()
      input.select()
    }
  }
  if(sceneExSel){
    for(const ex of sceneExamples){
      const opt=document.createElement('option')
      opt.value=ex.id
      opt.textContent=ex.name
      sceneExSel.append(opt)
    }
    sceneExSel.onchange=()=>{
      const ex=sceneExamples.find(x=>x.id===sceneExSel.value)
      if(!ex)return
      sceneExSel.value=''
      fill(JSON.stringify(ex.spec,null,2),{clearRequest:true})
    }
  }
  if(acceptChk)acceptChk.onchange=()=>syncBuildButtons()
  if(confirmChecksChk)confirmChecksChk.onchange=()=>syncBuildButtons()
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
    seedInput.oninput=()=>{
      const nextSeed=getSeed()
      syncSourceSeed(nextSeed)
      update()
    }
  }
  if(reroll){
    reroll.onclick=()=>{
      const cur=getSeed()
      const nextSeed=cur>=MAX_SEED?1:cur+1
      setSeedVal(nextSeed)
      syncSourceSeed(nextSeed)
      update()
    }
  }
  if(modePrompt){
    modePrompt.onclick=()=>{
      if(input.value.trim().startsWith('{')){
        lastJsonText=input.value
        input.value=lastPromptText||proceduralStarters[0][1]
        update()
      }
    }
  }
  if(modeJson){
    modeJson.onclick=()=>{
      if(input.value.trim().startsWith('{'))return
      if(lastJsonText&&lastJsonText.trim().startsWith('{')){
        input.value=lastJsonText
        update()
        return
      }
      const jsonSrc=plan?.blueprint||plan?.scene
      if(!jsonSrc)return
      input.value=JSON.stringify(jsonSrc,null,2)
      lastJsonText=input.value
      update()
    }
  }
  input.oninput=()=>{
    plan=null
    run.disabled=edit.disabled=true
    clearTimeout(timer)
    const t=input.value.trim()
    if(t.startsWith('{')||t.startsWith('```')){update();return}
    timer=setTimeout(update,140)
  }
  input.onpaste=()=>{
    clearTimeout(timer)
    timer=setTimeout(update,0)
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
    stopSettleWorker()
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
