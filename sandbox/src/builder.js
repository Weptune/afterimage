import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {createView} from './world.js'
import {Simulation} from './runtime.js'
import {buildPrompt,starters,proceduralStarters,sceneExamples,extractInlineSeed,MAX_SEED} from './world-prompt.js'
import {buildAiAssistantPrompt,buildAiRepairPrompt,extractAssistantPayload} from './scene-writers.js'
import {renderHighlightedSentenceHtml} from './claims.js'
import {preflightRapier} from './preflight.js'
import {setupFront,setupAnswers,showForecast,featured} from './showcase.js'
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
  const dialog=$('builder'),input=$('worldText'),answer=$('answerText'),run=$('buildRun'),edit=$('buildEdit')
  const seedInput=$('buildSeed'),reroll=$('buildReroll')
  const modePrompt=$('buildModePrompt'),modeJson=$('buildModeJson')
  const procBox=$('buildProcExamples'),classicBox=$('buildExamples'),sceneExSel=$('buildSceneExamples')
  const covBox=$('buildCoverage'),acceptWrap=$('buildAcceptWrap'),acceptChk=$('buildAcceptPartial'),settlePill=$('buildSettleStatus'),settleWarn=$('buildSettleWarn')
  const confirmChecksWrap=$('buildConfirmChecksWrap'),confirmChecksChk=$('buildConfirmChecks')
  const copyAiBtn=$('buildCopyAi'),copyRepairBtn=$('buildCopyRepair'),copyNote=$('buildCopyNote')
  const reqBanner=$('buildRequestBanner'),reqTextEl=$('buildRequestText'),clearReqBtn=$('buildClearRequest')
  let view,plan,timer,lastJsonText='',lastErrorMsg='',activeRequestPrompt='',copied=false,settleIssue=null,aside='',lastBuilt,eager=false,mine=false
  let settleWorker=null,settleWorkerUrl=null,settleJobId=0,settleState='idle'
  function syncRequestBanner(showForJson){
    const show=Boolean(showForJson&&activeRequestPrompt&&mine)
    reqBanner.hidden=!show
    if(!show)return
    if(plan?.claimReport)reqTextEl.innerHTML=renderHighlightedSentenceHtml(plan.claimReport,escape)
    else reqTextEl.textContent=activeRequestPrompt
  }
  const answering=()=>Boolean(answer.value.trim())
  // Which step needs the person now. Later steps stay quiet until then.
  function syncSteps(){
    const sentence=Boolean(input.value.trim()),pasted=answering()
    const ready=Boolean(plan)&&copyRepairBtn.hidden
    const step=!sentence&&!pasted?1:pasted?(ready?3:2):plan&&!copied?3:2
    for(const n of [1,2,3]){
      const node=$('buildStep'+n)
      node.dataset.state=n===step?'current':n<step?'done':'quiet'
      if(n===step)node.setAttribute('aria-current','step')
      else node.removeAttribute('aria-current')
    }
    $('buildStep2').classList.toggle('closed',!sentence&&!pasted)
    $('buildStep3').classList.toggle('closed',!plan)
    $('buildStep2').classList.toggle('skip',Boolean(plan)&&!pasted&&!copied)
    copyAiBtn.classList.toggle('primary',step===2&&!pasted&&!copied)
    copyAiBtn.classList.toggle('outline',!(step===2&&!pasted&&!copied))
    $('buildStep2Note').textContent=pasted?'':
      plan&&!copied?'You can skip this one. Afterimage understood your sentence by itself.':
      'Any AI assistant can write this scene. Copy the request, paste it into ChatGPT, Claude or Gemini, then bring the whole answer back here.'
    $('buildStep2Note').hidden=pasted
    $('buildAside').hidden=!aside||pasted
    $('buildEmpty').hidden=Boolean(plan)
    $('buildEmpty').textContent=sentence||pasted?'No preview yet.':'Your scene appears here.'
  }
  function showCopyStatus(msg){
    if(!copyNote)return
    copyNote.textContent=msg
    clearTimeout(copyNote._t)
    copyNote._t=setTimeout(()=>{copyNote.textContent=''},9000)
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
        ()=>showCopyStatus(fallback()?label:'Could not copy. Allow clipboard access and try again.')
      )
    }else{
      showCopyStatus(fallback()?label:'Could not copy. Allow clipboard access and try again.')
    }
    if(copyAiBtn)copyAiBtn.dataset.lastCopied=txt
  }
  function syncRepairButton(){
    const hasErr=Boolean(lastErrorMsg)||settleState==='fail'||Boolean(plan?.coverage?.hasUnbuilt)||Boolean(plan?.needsGoalChecks)
    // A sentence has nothing to repair yet. Its way forward is the request in step 2.
    copyRepairBtn.hidden=!hasErr||!answering()
    syncSteps()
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
    $('buildPlain').textContent=!plan?'':settleState==='checking'?'Checking that nothing moves before the throw…':
      needsChecks||needsAccept?'':plan.claimReport?.notChecked.length&&!needsConfirmChecks?'Ready, but Afterimage could not check everything. Step 2 lists what.':
      needsConfirmChecks?'Your assistant wrote the test below. Check that it matches what you asked.':'Ready.'
    syncSteps()
  }
  function clearCoverageUi(){
    covBox.innerHTML=''
    covBox.hidden=true
    acceptWrap.hidden=confirmChecksWrap.hidden=true
    acceptChk.checked=confirmChecksChk.checked=false
  }
  // One row per problem: the person's own words, then what is wrong with them.
  const problem=(words,text,cls='no')=>'<div class="claimRow '+cls+'">'+(words?'<q>'+escape(words)+'</q>':'')+'<span>'+escape(text)+'</span></div>'
  const plainly=text=>{
    const t=text.replace(/^Goal contradiction: /,'').replace('goal_checks checks','the answer tests for').replace(/ \(add a "relation"\)/g,'')
    return t[0].toUpperCase()+t.slice(1)
  }
  const settleText=i=>i.kind==='fell'?'Falls '+(i.drop*100).toFixed(0)+' cm before anything is thrown. It needs something under it.':
    i.kind==='drifted'?'Slides '+(i.drift*100).toFixed(0)+' cm by itself before anything is thrown.':
    i.kind==='tilted'?'Tips over by itself ('+i.tiltDeg.toFixed(0)+'°) before anything is thrown.':'Flies apart before anything is thrown. Parts probably overlap.'
  function paintCoverage(cov,claimRep=null){
    const bad=[],notes=[],good=[]
    if(settleIssue)bad.push(problem(settleIssue.name,settleText(settleIssue)))
    if(plan?.needsGoalChecks)bad.push(problem(plan.goal,'The answer does not say how to test this goal.'))
    if(claimRep){
      if(!claimRep.hasClaims)notes.push(problem('','This answer was not checked against your sentence. The repair request asks your assistant for what is missing.','unchecked'))
      for(const c of claimRep.claims){
        if(c.ok)good.push(c.phrase)
        else bad.push(problem(c.phrase,plainly(c.reasons.join('. '))))
      }
      const left=[...new Set([...claimRep.uncoveredNumbers,...claimRep.uncoveredWords])]
      if(left.length)bad.push(problem(left.join(', '),'Nothing shows that this is in the scene.'))
      for(const g of claimRep.goalContradictions)bad.push(problem(claimRep.goalText,plainly(g)))
      const goal=claimRep.goalCheck
      if(claimRep.hasClaims)for(const c of claimRep.unchecked)notes.push(problem(c.phrase,'Not checked: '+c.reasons.join('. '),'unchecked'))
      if(goal.status==='unchecked'&&!plan?.needsGoalChecks)notes.push(problem(claimRep.goalText,'Not checked: '+goal.detail,'unchecked'))
      if(goal.status==='none')notes.push(problem('','Your sentence has no goal. The answer chose: '+goal.lines.join(', ')+'.','assumed'))
      for(const r of claimRep.remarks)notes.push(problem('',r,'assumed'))
    }else for(const c of cov?.items??[]){
      if(c.status==='built')good.push(c.text)
      else if(c.status==='assumed')notes.push(problem('','Assumed: '+c.text,'assumed'))
      // The goal has its own line above, so one note about the missing comparison is enough.
      else if(c.status==='unchecked'){if(c.kind!=='goal')notes.push(problem('',c.text+'. You have not written one here.','unchecked'))}
      else bad.push(problem(c.text,c.detail||'Not in the scene.'))
    }
    const title=bad.length?'<p class="matchTitle">'+(bad.length===1?'One thing does not match what you asked':bad.length+' things do not match what you asked')+'</p>':''
    covBox.innerHTML=title+bad.join('')+notes.join('')+
      (good.length?'<details'+(bad.length?'':' class="allGood"')+'><summary>'+good.length+(bad.length?' other ':' ')+(good.length===1?'part':'parts')+' of your description checked, '+(good.length===1?'it matches':'all match')+'</summary><ul>'+good.map(g=>'<li>'+escape(g)+'</li>').join('')+'</ul></details>':'')
    covBox.hidden=!covBox.innerHTML
  }
  // Show the sentence with the words the reader stumbled on underlined.
  function paintError(sentence,message){
    const box=$('buildErrorWords')
    const quoted=[...message.matchAll(/[“"]([^”"]+)[”"]/g)].map(m=>m[1]).filter(q=>sentence.toLowerCase().includes(q.toLowerCase()))
    const word=quoted.sort((a,b)=>a.length-b.length)[0]
    box.hidden=!word
    if(!word)return
    const at=sentence.toLowerCase().indexOf(word.toLowerCase())
    box.innerHTML=escape(sentence.slice(0,at))+'<u class="uncovWord">'+escape(sentence.slice(at,at+word.length))+'</u>'+escape(sentence.slice(at+word.length))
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
        settleIssue=data.issues[0]
        paintCoverage(next.coverage,next.claimReport)
        syncRepairButton()
        syncBuildButtons()
      }else{
        settleState='ok'
        lastErrorMsg=''
        if(settlePill){settlePill.textContent='✓ Preflight & 2 s settle';settlePill.className='settlePill ok'}
        if(settleWarn){settleWarn.hidden=true;settleWarn.textContent=''}
        syncRepairButton()
        syncBuildButtons()
        if(eager&&!run.disabled)run.click()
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
    modePrompt.setAttribute('aria-pressed',String(!isJson))
    modeJson.setAttribute('aria-pressed',String(isJson))
    modeJson.disabled=!isJson&&!canJson
    modeJson.title=modeJson.disabled?'This world has no JSON form':'Read or edit this world as JSON'
    $('matchSlot'+(isJson?2:3)).append($('buildMatch'))
  }
  function syncSourceSeed(nextSeed){
    if(answering()){
      try{
        const bp=JSON.parse(answer.value)
        bp.seed=nextSeed
        answer.value=lastJsonText=JSON.stringify(bp,null,2)
      }catch{}
    }else if(extractInlineSeed(input.value)!==null){
      input.value=input.value.replace(/((?:,\s*|\s+)seed\s+)\d+\b/i,'$1'+nextSeed)
    }
  }
  const looksPasted=t=>/^(\{|```)/.test(t)&&t.length>40||Boolean(extractAssistantPayload(t))
  function update(){
    clearTimeout(timer)
    stopSettleWorker()
    plan=null
    lastErrorMsg=''
    settleState='idle'
    settleIssue=null
    eager=false
    showForecast(null)
    $('buildErrorBox').hidden=true
    clearCoverageUi()
    if(settleWarn){settleWarn.hidden=true;settleWarn.textContent=''}
    if(settlePill){settlePill.textContent='';settlePill.className='settlePill'}
    syncRepairButton()
    // An answer pasted into the first box belongs in the second.
    if(looksPasted(input.value.trim())){
      answer.value=input.value
      input.value=mine?activeRequestPrompt:''
    }
    const isJson=answering()
    const txt=(isJson?answer:input).value.trim()
    const extracted=isJson?extractAssistantPayload(txt):null
    lastJsonText=isJson?answer.value:''
    if(isJson)aside=''
    activeRequestPrompt=input.value.trim()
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
      if(!txt)throw Error('')
      const next=buildPrompt(txt,effectiveSeed,{comparePrompt:isJson&&mine?activeRequestPrompt:''})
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
        reroll.disabled=reroll.hidden=isFixed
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
      $('buildRules').textContent='You asked: '+next.goal+' · '+(next.needsGoalChecks?'No test for this goal yet.':'Afterimage will check: '+next.lines.join(' · '))
      plan=next
      syncRequestBanner(isJson)
      paintCoverage(next.coverage,next.claimReport)
      syncRepairButton()
      runWorkerSettle(next)
      showForecast(next)
    }catch(e){
      setModeUi(isJson,Boolean(lastJsonText))
      view.clear()
      clearCoverageUi()
      lastErrorMsg=e.message
      reroll.hidden=true
      $('buildError').textContent=e.message&&(isJson?'This answer cannot be built. '+e.message:e.message)
      $('buildErrorBox').hidden=!e.message
      $(isJson?'matchSlot2':'worldText')[isJson?'prepend':'after']($('buildErrorBox'))
      paintError(isJson?'':txt,e.message)
      $('buildActor').textContent=$('buildRules').textContent=''
      if(settlePill){settlePill.textContent='Invalid';settlePill.className='settlePill fail'}
      canvasVisible(false)
      syncRepairButton()
      syncBuildButtons()
    }
  }
  function canvasVisible(on){
    for(const id of ['buildCanvas','orbitHint'])$(id).hidden=!on
  }
  // Only words the person wrote, or asked an assistant about, are held against an answer.
  const samples=new Set([...starters,...proceduralStarters].map(s=>s[1]))
  function fill(text,{clearRequest=false,sample=''}={}){
    copied=false
    if(clearRequest||!looksPasted(text.trim()))mine=Boolean(text)&&!looksPasted(text.trim())&&!samples.has(text)
    answer.value=aside=''
    if(clearRequest)activeRequestPrompt=''
    input.value=text
    if(sample){answer.value=text;input.value=sample}
    update()
    input.focus()
    input.setSelectionRange(0,0)
    $('builder').querySelector('.buildInput').scrollTop=0
  }
  if(clearReqBtn){
    clearReqBtn.onclick=()=>{
      input.value=activeRequestPrompt=''
      update()
    }
  }
  $('buildAside').onclick=()=>{
    answer.value=aside
    update()
  }
  copyAiBtn.onclick=()=>{
    copyText(buildAiAssistantPrompt(activeRequestPrompt),'Copied. Paste it to your assistant, then paste the answer below.')
    copied=mine=true
    syncSteps()
    answer.focus()
    answer.select()
  }
  if(copyRepairBtn){
    copyRepairBtn.onclick=()=>{
      const promptSrc=activeRequestPrompt
      const raw=answer.value.trim()
      const ext=extractAssistantPayload(raw)
      const jsonSrc=ext?ext.jsonText:(raw.startsWith('{')?raw:(plan?.scene?JSON.stringify(plan.scene,null,2):''))
      const covMisses=(plan?.coverage?.items||[])
        .filter(c=>c.status==='not_understood'||(plan?.claimReport&&!plan.claimReport.hasClaims&&c.kind==='info'))
        .map(c=>c.text+(c.detail&&!c.text.includes(c.detail)?': '+c.detail:''))
      const goalErr=plan?.needsGoalChecks?['Needs goal_checks — built-in parser could not read "'+plan.goal+'": '+plan.goalError+' Add a structured goal_checks array matching the user goal while keeping "goal" verbatim.']:[]
      const allErrs=[...(lastErrorMsg?[lastErrorMsg]:[]),...goalErr,...covMisses]
      copyText(buildAiRepairPrompt(promptSrc,jsonSrc,allErrs.join('\n')),'Copied. Paste it to your assistant, then paste the new answer here.')
      answer.focus()
      answer.select()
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
  for(const {name,text,source} of featured){
    const button=document.createElement('button')
    button.type='button'
    button.textContent=name
    button.onclick=()=>fill(source,{clearRequest:true,sample:text})
    $('buildNew').append(button)
  }
  $('buildNew').hidden=!featured.length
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
  modePrompt.onclick=()=>{
    if(!answering())return
    const json=answer.value
    answer.value=''
    if(!input.value.trim())input.value=proceduralStarters[0][1]
    update()
    lastJsonText=json
    setModeUi(false,true)
  }
  modeJson.onclick=()=>{
    if(answering())return
    const source=plan?.blueprint||plan?.scene
    if(!lastJsonText&&!source)return
    answer.value=lastJsonText||JSON.stringify(source,null,2)
    update()
  }
  function edited(box){
    plan=null
    run.disabled=edit.disabled=true
    clearTimeout(timer)
    syncSteps()
    // One paste can arrive as several input events, so wait for the last of them.
    timer=setTimeout(update,looksPasted(box.value.trim())?0:140)
  }
  for(const box of [input,answer]){
    box.oninput=()=>{
      if(box===input){
        copied=false
        // An answer belongs to the sentence it was written for.
        if(!looksPasted(input.value.trim())){
          mine=true
          if(answering()){aside=answer.value;answer.value=''}
        }
      }else if(!mine)input.value=''
      edited(box)
    }
    box.onpaste=()=>{
      clearTimeout(timer)
      timer=setTimeout(update,0)
    }
    box.onkeydown=e=>{
      if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)&&!e.isComposing){
        e.preventDefault()
        if(!run.disabled)return run.click()
        // The scene still has to pass its check. Go as soon as it does.
        update()
        eager=true
      }
    }
  }
  for(const [button,box] of [['buildMoreWorlds','buildMoreBox'],['buildDetailsBtn','buildDetails']])$(button).onclick=()=>{
    const open=$(box).hidden
    $(box).hidden=!open
    $(button).setAttribute('aria-expanded',String(open))
  }
  function accept(search){
    if(!plan)return
    const next=plan
    lastBuilt=next.world.context?.extensions?.builder?.source
    dialog.close()
    use(next,search)
  }
  const answers=setupAnswers()
  function use(next,search){
    front.leave()
    if(search)answers.expect()
    apply(next,search)
  }
  const front=setupFront({
    describe:()=>open(''),
    begin:text=>use(buildPrompt(text,1),true),
  })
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
  function open(source){
    dialog.showModal()
    view??=preview()
    const text=typeof source==='object'&&source?source.source:source
    if(Number.isInteger(source?.seed))seedInput.value=String(source.seed)
    // Reopening the world built from the last answer keeps the sentence it was checked against.
    const same=text!=null&&text===lastBuilt
    fill(text??input.value,{clearRequest:!same})
  }
  return open
}
