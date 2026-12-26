import * as T from 'three'
import {Line2} from 'three/addons/lines/Line2.js'
import {LineGeometry} from 'three/addons/lines/LineGeometry.js'
import {LineMaterial} from 'three/addons/lines/LineMaterial.js'
import {Viewport} from './viewport.js'
import {Simulation} from './runtime.js'
import {Pool} from './pool.js'
import {freeze,launches,sameOutcome,simulate,checkSensitivity} from './branches.js'
import {parseGoal,describe} from './language.js'
import {compileScenario} from './scenario.js'
import {automaticLimits,planner,bestFirst} from './planner.js'
import {buildPrompt,starters,proceduralStarters,sceneExamples} from './world-prompt.js'
import {buildInterventions,prepareSingleIntervention,finalizeInterventionRun} from './counterfactual.js'
import {defaultFlipParams,searchParameterFlips,applyParamValue} from './flip-search.js'
import {Explorer} from './explore.js'
import {EFFECT_SCENES} from './scene-examples-effects.js'
import {openPlan} from './plan-view.js'
import {studies} from './vault.js'
import {studio} from './studio.js'
import {$,icon,escape} from './ui.js'
import {foundIn} from './opened.js'
import {bare} from './physics.js'

const orange=0xec4815
const templates=[
  ['originalShot','Original'],['bestShot','Best match'],
  ['pathsAll','All paths'],['pathsGoal','Matches'],['pathsSolo','Solo']
]
const switches=items=>'<div class="switcher">'+items.map(([id,label])=>'<button id="'+id+'" aria-pressed="false" disabled>'+label+'</button>').join('')+'</div>'

// Draw precise simulation samples, trimming the cloud at its first contact or
// closest approach to the far end. The selected replay keeps its actual poses.
function paint(app,layer,rows,chosen,mode,bank){
  // Bank shots must show the leg after the cushion, up to the second contact.
  function endOf(row){
    const hit=row.hits[bank?1:0]
    return hit?Math.ceil(hit[1]/4)*3:row.path.length-3
  }
  for(const o of layer.children){o.geometry.dispose();o.material.dispose()}
  layer.clear()
  const lines=[],colors=[]
  for(const row of rows){
    if(row.id===chosen?.id||mode==='solo'||mode==='matches'&&!row.score.pass)continue
    const p=row.path
    const tint=new T.Color(row.score.pass?(bank?0xffda75:orange):(bank?0xceeada:0x496677))
    const end=endOf(row)
    for(let i=3;i<=end;i+=3){
      lines.push(...p.subarray(i-3,i+3))
      for(let k=0;k<2;k++)colors.push(tint.r,tint.g,tint.b)
      if(p[i]>5.6||Math.abs(p[i+2])>3.8)break
    }
  }
  if(lines.length){
    const g=new T.BufferGeometry()
    g.setAttribute('position',new T.Float32BufferAttribute(lines,3))
    g.setAttribute('color',new T.Float32BufferAttribute(colors,3))
    const material=new T.LineBasicMaterial({vertexColors:true,transparent:true,
      opacity:mode==='all'?.21:.45,depthWrite:false})
    layer.add(new T.LineSegments(g,material))
  }
  if(chosen){
    const p=chosen.path
    const end=endOf(chosen)+3
    for(const [width,opacity] of [[5,.76],[2.6,1]]){
      const g=new LineGeometry().setPositions(p.slice(0,end))
      const line=new Line2(g,new LineMaterial({color:width===5?0xffffff:chosen.score.pass?orange:0x272723,linewidth:width,
        transparent:true,opacity,depthWrite:false}))
      line.renderOrder=14-width
      layer.add(line)
    }
  }
  app.dirty=true
}

export function showcase(study){
  const {mission,sweep}=study
  const world=study.create()
  const brand='<div class="brand">'+document.querySelector('.brand').innerHTML+'</div>'
  const links=studies.map((s,i)=>'<a href="#showcase/'+s.id+'" '+(s===study?'aria-current="page"':'')+'><small>0'+(i+1)+'</small>'+s.create().name+'</a>').join('')
  document.title=world.name+' · Afterimage'
  document.body.className='showcase '+study.id
  document.body.innerHTML=`
    <div id="stage"><canvas id="viewport" aria-label="${world.name}. Drag to orbit, scroll to zoom."></canvas><div id="boot">Loading physics…</div></div>
    <div id="studioTop">${brand}
      <div id="studioActions"><button id="reframe" aria-label="Reset camera" title="Reset camera">${icon('Scan',18)}</button>
      <a href="#vault/${study.id}" target="_blank" rel="noopener">Edit scene ${icon('ArrowUpRight',16)}</a></div>
      <nav aria-label="Examples">${links}</nav>
    </div>
    <form id="director">
      <label for="request">Launch goal</label>
      <input id="request" aria-label="Launch goal" placeholder="Describe a shot…" required maxlength="220" autocomplete="off" spellcheck="false">
      <button type="button" id="examples" aria-label="Example prompts" title="Example prompts" aria-expanded="false">${icon('ChevronDown',20)}</button>
      <div id="suggestions" hidden>${[mission,...study.examples].map(q=>'<button type="button">'+q+'</button>').join('')}</div>
      <button id="solve">Simulate ${icon('ArrowUpRight',18)}</button>
    </form>
    <div hidden id="studioAlert" role="alert"></div>
    <div id="telemetry">
      <div id="totals"><strong id="tried">0</strong> futures <span></span><strong id="matchCount">0</strong> <span id="matchesLabel">matches</span></div>
      ${switches(templates.slice(2))}
      <div id="browseShots" hidden>
        <button id="prevShot" aria-label="Previous match">${icon('ChevronRight')}</button>
        <output id="shotNumber"></output>
        <button id="nextShot" aria-label="Next match">${icon('ChevronRight')}</button>
      </div>
    </div>
    <div id="console">
      <button id="playShot" aria-label="Play replay" disabled>${icon('Play')}</button>
      <output id="duration">0.00 s</output>
      <div id="studioTrack"><input id="timeline" type="range" aria-label="Replay time" min="0" max="${60*sweep.seconds}" step="1" value="0" disabled></div>
      <output id="length">${sweep.seconds}.00 s</output>
      ${switches(templates.slice(0,2))}
      <div id="status"><span id="verdict" role="status">Ready</span>
      <span id="moved" hidden><span id="movingCount">—</span> <span id="movedLabel"></span></span></div>
    </div>`
  window.addEventListener('hashchange',()=>location.reload())
  const app=new Viewport($('viewport'),document.createElement('div'))
  const {home,update}=studio(app,world,study)
  const layer=new T.Group()
  app.scene.add(layer)
  const sim=new Simulation(world,app.assets,app.views)
  const frozen=freeze(sim,world,0)
  frozen.includeEnd=true
  sim.free()
  $('boot').hidden=true
  let rows=[],passing=[],chosen=null,winner=null,pool,mode='all',playing=false,frame=0,started=0,query=''
  const duration=60*sweep.seconds
  const buttons=templates.map(([id])=>$(id))
  function pose(value){
    frame=Math.max(0,Math.min(value,duration))
    $('timeline').value=frame
    $('duration').textContent=(frame/60).toFixed(2)+' s'
    $('studioTrack').style.setProperty('--progress',100*frame/duration+'%')
    if(!chosen)return
    for(const [j,[index]] of frozen.dynamic.entries()){
      const view=app.views.get(world.items[index].id)
      const k=(frame*frozen.dynamic.length+j)*7
      view.position.fromArray(chosen.poses,k)
      view.quaternion.fromArray(chosen.poses,k+3)
    }
    app.dirty=true
  }
  function play(on){
    playing=on
    if(on&&frame===duration)pose(0)
    started=performance.now()-frame*1000/60
    $('playShot').innerHTML=icon(playing?'Pause':'Play',18)
    $('playShot').setAttribute('aria-label',playing?'Pause replay':'Play replay')
  }
  function show(next){
    mode=next
    for(const [i,b] of buttons.slice(2).entries())b.setAttribute('aria-pressed',mode===['all','matches','solo'][i])
    paint(app,layer,rows,chosen,mode,study.id==='bank')
  }
  const alert=text=>{
    $('studioAlert').hidden=false
    $('studioAlert').textContent=text
  }
  function choose(row,autoplay=false){
    play(false)
    $('timeline').disabled=$('playShot').disabled=true
    $('verdict').textContent='Checking replay'
    delete $('verdict').dataset.ok
    pool.replay(row,result=>{
      if(!sameOutcome(row,result))return alert('Replay differed from the sampled path. Run the search again.')
      chosen=result
      pose(0)
      show(mode)
      $('timeline').disabled=$('playShot').disabled=false
      $('movingCount').textContent=result.shifted
      $('movedLabel').textContent=result.shifted===1?'object moved':'objects moved'
      $('moved').hidden=false
      const index=passing.indexOf(row)
      $('browseShots').hidden=index<0||passing.length<2
      $('shotNumber').textContent=(index+1)+' / '+passing.length
      $('verdict').dataset.ok=result.score.pass
      $('verdict').textContent=result.score.pass?'Goal verified':'Goal missed'
      $('originalShot').setAttribute('aria-pressed',row.id===0)
      $('bestShot').setAttribute('aria-pressed',row.id===winner.id)
      play(autoplay)
      if(presenting)reveal()
    })
  }
  function run(){
    $('studioAlert').hidden=true
    try{
      const goal=parseGoal($('request').value,world,0)
      if(goal.actor!==0)throw Error('This scene launches the ball. Try “Hit the wall”.')
      frozen.goal=goal
      query=$('request').value
    }catch(e){alert(e.message);return}
    play(false)
    pose(0)
    pool?.free()
    rows=[]
    $('browseShots').hidden=true
    chosen=winner=null
    show('all')
    for(const b of buttons)b.disabled=true
    $('movingCount').textContent='—'
    $('moved').hidden=true
    $('matchesLabel').textContent='matches'
    $('tried').textContent=$('matchCount').textContent=0
    $('examples').disabled=$('solve').disabled=$('request').disabled=$('timeline').disabled=$('playShot').disabled=true
    $('verdict').textContent='Simulating…'
    delete $('verdict').dataset.ok
    let matches=0
    pool=new Pool(frozen,sweep.seconds,batch=>{
      rows.push(...batch)
      matches+=batch.filter(r=>r.score.pass).length
      $('tried').textContent=rows.length
      $('matchCount').textContent=matches
      $('matchesLabel').textContent=matches===1?'match':'matches'
      if(rows.length%32===0)show(mode)
    },()=>{
      $('examples').disabled=$('solve').disabled=$('request').disabled=false
      for(const b of buttons)b.disabled=false
      const target=frozen.goal.rules.find(r=>r.kind==='hit')?.target
      const direct=r=>Number(target!=null&&r.hits[0]?.[0]===target)
      // Break ties on direct hits by how far the stack actually falls.
      const drop=r=>frozen.dynamic.reduce((sum,[index],j)=>index===0?sum:
        sum+Math.max(0,frozen.initial[index][1]-r.end[7*j+1]),0)
      // Prefer a single initiating contact for the chain, and an
      // unobstructed two-contact bank over additional ricochets.
      const clean=r=>study.id==='chain'?Number(r.hits.length===1&&r.hits[0][0]===1):
        study.id==='bank'?Number(r.hits.length===2&&r.hits[0][0]===2&&r.hits[1][0]===1):0
      rows.sort((a,b)=>b.score.passed-a.score.passed||a.score.loss-b.score.loss||
        direct(b)-direct(a)||clean(b)-clean(a)||b.shifted-a.shifted||drop(b)-drop(a)||a.id-b.id)
      winner=rows[0]
      passing=rows.filter(r=>r.score.pass)
      $('bestShot').textContent=passing.length?'Best match':'Closest'
      choose(winner)
    },error=>{
      pool.free()
      $('examples').disabled=$('solve').disabled=$('request').disabled=false
      $('verdict').textContent='Stopped'
      alert(error)
    })
    pool.run(launches(sweep,world.items[0].vel))
  }
  $('reframe').onclick=home
  const compose=new URLSearchParams(location.search).has('compose')
  let presenting=!compose&&(document.body.dataset.start==='studies'||location.hash.startsWith('#showcase'))&&
    !matchMedia('(prefers-reduced-motion: reduce)').matches
  $('request').value=compose||presenting?'':mission
  const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms))
  async function introduce(){
    // Any interaction hands control back to the viewer immediately.
    const controller=new AbortController()
    const cancel=()=>{
      controller.abort()
      presenting=false
    }
    for(const event of ['keydown','pointerdown','input','wheel']){
      document.addEventListener(event,cancel,{capture:true,signal:controller.signal})
    }
    if(matchMedia('(pointer:fine)').matches)$('request').focus()
    const box=$('request')
    let typed=box.value
    for(const c of mission){
      await pause(c===' '?112:54)
      // Selecting or replacing the text also takes over, even without a key press.
      if(presenting&&(box.value!==typed||box.selectionStart!==box.selectionEnd))cancel()
      if(!presenting)return
      box.value=typed+=c
      box.setSelectionRange(typed.length,typed.length)
    }
    await pause(350)
    if(presenting)run()
  }
  async function reveal(){
    await pause(1050)
    if(!presenting)return
    show('matches')
    await pause(690)
    if(!presenting)return
    presenting=false
    show('solo')
    play(true)
  }
  function menu(open){
    $('suggestions').hidden=!open
    $('examples').setAttribute('aria-expanded',open)
  }
  $('examples').onclick=()=>menu($('suggestions').hidden)
  for(const btn of $('suggestions').children)btn.onclick=()=>{
    $('request').value=btn.textContent
    $('request').oninput()
    menu(false)
    $('request').focus()
  }
  document.addEventListener('click',e=>{if(!e.target.closest('#examples'))menu(false)})
  document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)})
  $('request').oninput=()=>{
    if(query&&$('request').value!==query)alert('Showing the last result. Simulate to update.')
    else $('studioAlert').hidden=true
  }
  $('director').onsubmit=e=>{e.preventDefault();run()}
  $('originalShot').onclick=()=>{show('solo');choose(rows.find(r=>r.id===0),true)}
  $('bestShot').onclick=()=>{show('solo');choose(winner,true)}
  function browse(delta){
    const index=passing.findIndex(r=>r.id===chosen.id)
    choose(passing[(index+delta+passing.length)%passing.length],true)
  }
  $('prevShot').onclick=()=>browse(-1)
  $('nextShot').onclick=()=>browse(1)
  $('pathsAll').onclick=()=>show('all')
  $('pathsGoal').onclick=()=>show('matches')
  $('pathsSolo').onclick=()=>show('solo')
  $('timeline').oninput=e=>{play(false);pose(Number(e.target.value))}
  $('playShot').onclick=()=>play(!playing)
  document.addEventListener('keydown',e=>{
    if(e.code==='Space'&&!e.repeat&&!e.target.matches('input,button')&&!$('playShot').disabled){
      e.preventDefault()
      play(!playing)
    }
  })
  function tick(t){
    if(playing){
      pose(Math.round((t-started)*.06))
      if(frame===duration)play(false)
    }
    if(app.dirty)update()
    app.draw()
    requestAnimationFrame(tick)
  }
  requestAnimationFrame(tick)
  if(presenting)introduce()
  else if(!compose)run()
}

const still=matchMedia('(prefers-reduced-motion: reduce)')
const nextFrame=()=>new Promise(done=>setTimeout(done,0))
function frozenWorld(app,world,actor,goal){
  const sim=new Simulation(world,app.assets,app.views)
  try{return Object.assign(freeze(sim,world,actor),{goal})}
  finally{sim.free()}
}

// The front page runs a real search on the first starter, then replays three
// throws from it. Every caption is read from the score of the replay it describes.
function liveExample(){
  const seconds=4,wallHeight=3
  const {world,goal:text,actor}=buildPrompt(starters[0][1],1)
  const wall=world.items.findIndex(o=>o.name==='Wall')
  const app=new Viewport($('liveCanvas'),document.createElement('div'))
  app.controls.enabled=false
  $('liveCanvas').style.touchAction='auto'
  app.grid.visible=false
  const layer=new T.Group()
  app.scene.add(layer)
  const shots=new Map()
  let raf=0,pool,shown=null,shownWorld=null,playing=false,frame=0,last=0,auto=!still.matches,ended=false
  const buttons=[...$('liveSteps').children]
  function fit(){
    const box=new T.Box3().setFromObject(app.group).expandByVector(new T.Vector3(.2,0,.4))
    box.max.y=Math.max(box.max.y,3.3)
    app.fit(null,new T.Vector3(-.2,.34,1).normalize(),box)
    const {target}=app.controls
    app.camera.position.sub(target).multiplyScalar(.84).add(target)
    app.controls.update()
  }
  function setWorld(next){
    if(shownWorld===next)return
    shownWorld=next
    app.update(next,null,'select',false)
  }
  function pose(n){
    frame=n
    const at=Math.min(Math.floor(n),shown.end),{poses,dynamic,world:w}=shown
    dynamic.forEach(([index],j)=>{
      const view=app.views.get(w.items[index].id),k=(at*dynamic.length+j)*7
      view.position.fromArray(poses,k)
      view.quaternion.fromArray(poses,k+3)
    })
    app.dirty=true
  }
  function play(on){
    playing=on
    $('livePause').textContent=on?'Pause':'Play'
  }
  function show(id){
    shown=shots.get(id)
    setWorld(shown.world)
    paint(app,layer,[],shown.row,'solo',false)
    for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.live===id))
    $('liveSays').textContent=shown.says
    $('liveSays').dataset.ok=String(shown.row.score.pass)
    pose(0)
  }
  function add(id,row,w,frozen,says){
    const full=simulate(frozen,{id:row.id,vel:row.vel},seconds,true)
    // Stop a second after the first hit, when the outcome is settled.
    const end=Math.min(seconds*60,full.hits[0]?Math.ceil(full.hits[0][1]/2)+60:seconds*60)
    shots.set(id,{row:full,world:w,poses:full.poses,dynamic:frozen.dynamic,end,says:says(full.score.pass)})
    return full
  }
  function finish(rows){
    pool.free()
    pool=null
    const frozen=frozenWorld(app,world,actor,checks)
    const tried=rows.filter(r=>r.id)
    const passing=tried.filter(r=>r.score.pass).sort(bestFirst)
    const steady=passing.slice(0,5).find(r=>{
      const full=simulate(frozen,{id:r.id,vel:r.vel},seconds,true)
      return !checkSensitivity(frozen,{...full,end:full.poses.slice(-7*frozen.dynamic.length)},seconds).some(t=>t.goalChanged)
    })
    const miss=tried.filter(r=>!r.score.pass&&r.hits.some(([i])=>i===wall)).sort(bestFirst)[0]
    if(!steady||!miss){
      $('liveSays').textContent='The example did not finish on this computer. Everything else still works.'
      return
    }
    const count='Tried '+tried.length+' throws just now and '+passing.length+' worked. '
    add('miss',miss,world,frozen,()=>'This throw hits the wall.')
    add('works',steady,world,frozen,()=>count+(steady===passing[0]?'This is the gentlest one.':'This is one of them.'))
    const tall=structuredClone(world),box=tall.items[wall]
    box.size[1]=wallHeight
    box.pos[1]=wallHeight/2
    add('taller',steady,tall,frozenWorld(app,tall,actor,checks),pass=>
      pass?'The same throw still works with a '+wallHeight+' m wall.':'The same throw no longer gets through.')
    for(const b of buttons)b.disabled=false
    $('livePause').disabled=false
    show(auto?'miss':'works')
    if(!auto)pose(shown.end)
    play(auto)
  }
  function tick(t){
    if(ended)return
    if(playing&&shown&&document.visibilityState==='visible'&&!document.querySelector('dialog[open]')){
      pose(frame+Math.min(6,(t-last)*.06))
      if(frame>shown.end+75){
        if(auto){
          const ids=[...shots.keys()]
          show(ids[(ids.findIndex(id=>shots.get(id)===shown)+1)%ids.length])
        }else play(false)
      }
    }
    last=t
    app.draw()
    raf=requestAnimationFrame(tick)
  }
  for(const b of buttons)b.onclick=()=>{
    auto=false
    show(b.dataset.live)
    play(true)
  }
  $('livePause').onclick=()=>{
    if(!playing&&frame>=shown.end)pose(0)
    play(!playing)
  }
  setWorld(world)
  fit()
  const resize=new ResizeObserver(fit)
  resize.observe($('liveCanvas'))
  raf=requestAnimationFrame(tick)
  const {goal:checks}=compileScenario(text,{engine:'rapier',world,actor})
  const plan=planner(world,checks,{...automaticLimits(world,checks,seconds),count:256,seconds})
  const rows=[]
  let round=0
  pool=new Pool(frozenWorld(app,world,actor,checks),seconds,batch=>{
    rows.push(...batch)
    $('liveSays').textContent='Trying throws… '+rows.length+' of 256'
    paint(app,layer,rows,null,'all',false)
  },()=>finish(rows),message=>{$('liveSays').textContent='The example could not run. '+message})
  pool.run(plan(0,[]),()=>round<2?plan(++round,rows):null)
  return ()=>{
    ended=true
    cancelAnimationFrame(raf)
    resize.disconnect()
    pool?.free()
    for(const b of [...buttons,$('livePause')])b.disabled=true
    app.renderer.dispose()
  }
}

// Ready-made worlds for the start page. The most striking come first, and an effect
// scene that is not named here still joins after them.
const scene=e=>({name:e.spec.name.split(' · ')[0],text:e.prompt,source:JSON.stringify(e.spec,null,2)})
const plain=([name,text])=>({name,text,source:text})
const example=id=>scene(sceneExamples.find(e=>e.id===id))
const lead=['pool_float','rope_wrecker','belt_and_pad','magnet_catch','button_gate']
const place=e=>(lead.indexOf(e.id)+1||lead.length+1)
export const featured=[...EFFECT_SCENES].sort((a,b)=>place(a)-place(b)).map(scene)
const picks=[...featured,plain(starters[1]),example('basketball_hoop')]
// The start page. Editor pages opened with a # address skip it.
export function setupFront({describe:describeWorld,begin}){
  const body=document.body,labs=$('labs')
  let stop=null
  function enter(){
    body.classList.add('front')
    scrollTo(0,0)
    if(!stop)stop=liveExample()
  }
  function leave(){
    body.classList.remove('front')
    stop?.()
    stop=null
  }
  $('frontStart').onclick=describeWorld
  $('frontEditor').onclick=leave
  $('frontList').replaceChildren(...picks.map(({name,text,source})=>{
    const li=document.createElement('li'),b=document.createElement('button')
    b.innerHTML='<b>'+escape(name)+'</b><span>'+escape(text)+'</span>'
    b.onclick=()=>begin(source)
    li.append(b)
    return li
  }))
  $('homeBtn').onclick=()=>{
    for(const id of ['exitLab','v2Exit','hidExit','mjClose'])if($(id).checkVisibility())$(id).click()
    if(!$('reset').disabled)$('reset').click()
    enter()
    $('frontStart').focus()
  }
  for(const id of ['labsBtn','frontLabs'])$(id).onclick=()=>labs.showModal()
  $('labsClose').onclick=()=>labs.close()
  // Labs tools act on the editor, so close the list before they start.
  for(const id of ['hiddenBtn','compare'])$(id).addEventListener('click',()=>{
    leave()
    if(labs.open)labs.close()
  },true)
  if(location.protocol!=='http:'){
    const link=$('labsMujoco')
    link.removeAttribute('href')
    link.setAttribute('aria-disabled','true')
  }
  // Editor shortcuts must not fire behind the start page or a dialog, or steal Space from a focused
  // button. This listener is added before the editor's own, so it can stop that one alone.
  document.addEventListener('keydown',e=>{
    if(body.classList.contains('front')||labs.open||$('designDialog').open||
      e.key===' '&&e.target.matches?.('button:focus-visible,summary,a'))e.stopImmediatePropagation()
  })
  if(body.classList.contains('front'))enter()
  return {leave}
}
// A failed start must be readable, not hidden behind the start page.
new MutationObserver(()=>{
  if($('boot')?.textContent.startsWith('Could not start'))document.body.classList.remove('front')
}).observe($('boot'),{childList:true})

// One plain question per kind of change. Order is by how much it says about a scene.
function questions(ex,row){
  const {world}=ex,actor=world.items.indexOf(ex.actor),name=ex.actor.name.toLowerCase()
  const meta=world.context?.extensions?.builder
  const written=Boolean(meta?.goalChecks?.length&&$('goalText').value.trim()===(meta.goal||'').trim())
  const usesOpening=ex.prompt.goal.rules.some(r=>r.apertures)
  const movable=row.hits.some(([i])=>i!==actor&&world.items[i]?.dynamic)
  const few=world.items.filter(o=>o.dynamic).length<=4
  const changes=new Map(buildInterventions(world,actor).map(v=>[v.id,v]))
  const mover=world.items.find(o=>o.id===world.systems?.agents?.[0]?.body)?.name.toLowerCase()
  const fields=world.systems?.fields?.filter(f=>f.enabled)??[]
  const list=[
    ['lock-pendulum','What if the pendulum could not swing?'],
    ['disable-agents','What if the '+(mover||'moving obstacle')+' stood still?'],
    ['disable-fields',fields.length===1&&/wind/i.test(meta?.source??'')?'What if the wind stopped?':'What if the push zones were off?'],
    !usesOpening&&!written&&['remove-doorway','What if the doorway wall were gone?'],
    Math.abs(world.gravity-1.62)>1e-4&&['gravity-moon','What if this were on the Moon?'],
    movable&&['mass-2x','What if the '+name+' were twice as heavy?'],
    few&&!fields.length&&['wind','How much side wind can it take?'],
    ['add-obstacle','What if a pillar stood in the way?'],
    movable&&['mass-0.5x','What if the '+name+' were half as heavy?'],
    few&&['gravity','How much can gravity change?']
  ].filter(Boolean)
  const params=new Map(defaultFlipParams(world,actor).map(p=>[p.id,p]))
  return list.flatMap(([id,ask])=>changes.has(id)?[{ask,change:changes.get(id)}]:
    ['wind','gravity'].includes(id)&&params.has(id)?[{ask,param:params.get(id)}]:[]).slice(0,3)
}
// Replay the saved throw in one changed world, off the main thread.
async function tryChange(ex,row,{change},onWorker){
  const {world}=ex,actor=world.items.indexOf(ex.actor),assets=ex.app.assets,seconds=Number($('horizon').value)
  const goal=ex.prompt.goal
  const text=$('goalText').value.trim()
  const url=URL.createObjectURL(new Blob([__FUTURE_WORKER__],{type:'text/javascript'}))
  const worker=new Worker(url)
  onWorker(()=>{worker.terminate();URL.revokeObjectURL(url)})
  const send=message=>new Promise((done,fail)=>{
    worker.onmessage=({data})=>data.error?fail(Error(data.error)):done(data)
    worker.onerror=e=>fail(Error(e.message))
    worker.postMessage(message)
  })
  const sel={id:row.id,vel:[...row.vel]}
  const spec=prepareSingleIntervention(world,actor,text,{goal},change,[],assets)
  if(spec.done)return spec.result
  const dynamicIndices=world.items.flatMap((o,i)=>o.dynamic?[i]:[])
  // A replay may be mid-swing. Its visible rotation is not the launch rotation.
  const base=await send({cfOrigRates:{frozen:ex.frozen,sel,seconds,actorIndex:actor,dynamicIndices}})
  const run=await send({cfInterventionRun:{ivId:change.id,origPath:base.origPath,modFrozen:spec.modFrozen,sel,testedPool:[],seconds}})
  return {...finalizeInterventionRun(spec,base.origRatePass,{...run,origTouchedMovable:base.origTouchedMovable}),
    missed:run.tests0.flatMap((t,i)=>t.pass?[]:[describe(goal.rules[i],world.items)+': '+lower(t.detail)])}
}
const lower=s=>s?s[0].toLowerCase()+s.slice(1):s
function changeAnswer(r){
  if(r.status==='UNAVAILABLE')return {text:'Cannot test this here. '+r.reason}
  if(r.status==='INVALIDATED')return {text:'The goal no longer makes sense in that world. '+r.reason}
  if(r.status==='TIMESTEP_SENSITIVE')return {text:'Too close to call. The result changes with smaller physics steps.',world:r.modifiedWorld}
  if(r.noEffect)return {ok:true,text:'No difference. It never touches anything that can move.',world:r.modifiedWorld}
  if(r.status==='SURVIVED')return {ok:true,text:'Still works.'+(r.pathShiftCm<1?' The path barely changes.':''),world:r.modifiedWorld}
  return {ok:false,text:'No longer works. '+(r.missed?.join('. ')||'It fails with smaller physics steps')+'.',world:r.modifiedWorld}
}
async function tryRange(ex,row,{param}){
  const {world}=ex,actor=world.items.indexOf(ex.actor)
  await nextFrame()
  await nextFrame()
  const r=searchParameterFlips(world,actor,$('goalText').value.trim(),{id:row.id,vel:[...row.vel]},Number($('horizon').value),param,ex.app.assets,{coarseSteps:13})
  const unit=' '+param.unit,what=param.id==='wind'?'side wind':'gravity'
  const flip=r.smallestFlip
  if(!flip)return {ok:true,text:'Still works everywhere from '+param.min+' to '+param.max+unit+' of '+what+'.'}
  if(!flip.confirmed3Rate)return {text:'It stops working somewhere between '+flip.lo+' and '+flip.hi+unit+' of '+what+'. Closer than that is too close to call.',
    world:applyParamValue(world,actor,param,flip.flipValue)}
  const kept=flip.flipValue===flip.hi?flip.lo:flip.hi
  return {text:'Still works at '+kept+unit+' of '+what+' and fails at '+flip.flipValue+unit+(param.id==='gravity'?' (now '+param.baseline+')':'')+'.',
    world:applyParamValue(world,actor,param,flip.flipValue)}
}

// Bigger tools for a result. Each opens its own window over the result it is about:
//   addAnswerTool({title, note, when, open(explorer)}) with when 'found', 'missed' or 'any'.
const tools=[{title:'Plan several pushes',note:'Look for two or three pushes, one after another.',when:'missed',open:(ex,again)=>openPlan(ex,again)},
  {title:'What should I change?',note:'Search for a small change that makes this work, makes it reliable or stops it.',
  when:'any',open:ex=>ex.openDesign()}]
export const addAnswerTool=tool=>tools.push(tool)
// A quick guess at the outcome, shown in step 3 before the real search. forecast(plan) resolves to
// one plain sentence or null. The page always labels it as a prediction.
let forecast=null
export const setForecast=fn=>{forecast=fn}
let guess=0
export async function showForecast(plan){
  const id=++guess,box=$('buildForecast')
  box.hidden=true
  if(!plan||!forecast)return
  try{
    const text=await forecast(plan)
    if(id!==guess||!text)return
    box.lastChild.textContent=text
    box.hidden=false
  }catch{}
}

// The short answer shown after "Find a way". It listens to the explorer rather than
// repeating its search, so the full result list is always one click behind it.
export function setupAnswers(){
  const body=document.body
  let fresh=false,wide=false,stops=[],sureOf=null,sureUrl
  const cancel=()=>{for(const stop of stops)stop();stops=[]}
  const after=(name,fn)=>{
    const own=Explorer.prototype[name]
    Explorer.prototype[name]=function(...args){
      const out=own.apply(this,args)
      fn(this,...args)
      return out
    }
  }
  const short=()=>body.classList.contains('guided')
  function searching(ex){
    cancel()
    $('answer').hidden=!ex.prompt.goal
    $('answerTitle').textContent='Ready to search'
    $('answerGo').hidden=false
    $('answerAsk').textContent=$('goalText').value.trim()
    $('answerChecks').replaceChildren()
    $('answerCount').textContent=''
    $('answerProgress').hidden=$('whatIf').hidden=$('answerTools').hidden=true
  }
  function solved(ex,row){
    // A manual sweep has no goal, so there is nothing to answer.
    if(!row.score)return
    $('answerGo').hidden=true
    const ok=row.score.pass,shaky=row.trials?.some(t=>t.goalChanged)
    const tried=ex.rows.filter(r=>r.id),count=tried.filter(r=>r.score.pass).length
    $('answerProgress').hidden=true
    $('answerTitle').textContent=!ok?(count?'This throw misses':'No way found yet'):shaky?'Found a way, but only just':'Found a way'
    $('answerChecks').innerHTML=(ok||count?'':'<li class="lead">The closest throw:</li>')+ex.prompt.goal.rules.map((r,i)=>{
      const t=row.score.tests[i]
      return '<li data-ok="'+t.pass+'"><b>'+(t.pass?'Yes':'No')+'</b><span>'+escape(describe(r,ex.world.items)+' ('+lower(t.detail)+')')+'</span></li>'
    }).join('')
    $('answerCount').textContent=!count?'None of '+tried.length+' throws worked. That does not prove it is impossible.':
      count+' of '+tried.length+' throws worked.'+(!ok?'':!row.trials?' This one could not be re-checked with smaller physics steps.':
        shaky?' This one changes when it is re-checked with smaller physics steps, so do not rely on it.':
        ' This one gives the same result when it is re-checked with smaller physics steps.')+
        (ex.rows.find(r=>r.id===0)?.score.pass?(ex.actor.vel.some(Boolean)?' The throw saved in this world works too.':' It also happens with no throw at all.'):'')
    if(ok&&ex.threw)$('answerCount').textContent+=' You asked for a roll or a push, but no level push worked, so this one leaves the ground.'
    offer(ex,row)
    offerTools(ex,ok)
    if(ok&&row.id&&foundIn(ex.world))sure(ex,row);else $('answerSteady').hidden=true
    if(short()&&$('trailMode').value!=='one'){
      $('trailMode').value='one'
      ex.paths()
    }
    if(fresh){
      fresh=false
      if(!still.matches&&!ex.playing)ex.toggle()
    }
  }
  // In an opened model the weights, grip and bounce are guesses. Say how much this throw depends on them, and offer one
  // that depends on them less. It runs beside the page and is dropped when something else is looked at.
  const seat=()=>(short()?$('answerCount'):$('evidence')).after($('answerSteady'))
  function sure(ex,row){
    seat()
    const box=$('answerSteady'),[text,button]=box.children,key=ex.world.items.length+'|'+$('goalText').value+'|'+row.vel.join()
    if(sureOf?.key===key&&sureOf.show)return sureOf.show()
    sureOf?.stop?.()
    const w=new Worker(sureUrl??=URL.createObjectURL(new Blob([__FUTURE_WORKER__],{type:'text/javascript'}))),mine=sureOf={key,stop:()=>w.terminate()}
    stops.push(()=>{if(!mine.show)w.terminate()})
    box.hidden=false;button.hidden=true;text.textContent='The weights here are guesses. Trying this throw with other ones…'
    w.onerror=()=>{box.hidden=true}
    w.onmessage=({data})=>{
      if(data.error){w.terminate();if(sureOf===mine)box.hidden=true;return}
      if(!data.learned)return
      w.terminate();if(sureOf!==mine)return
      const {draws,first,best}=data.learned
      mine.show=()=>{
        box.hidden=false
        text.textContent='The weights, grip and bounce here are guesses. With '+draws+' other sets of them, this throw '+(first===draws?'works every time.':first?'still works in '+first+'.':'never works.')+(best||first>=draws-1?'':' I found none that does clearly better.')
        button.hidden=!best
        if(!best)return
        button.textContent='Use a throw that works in '+best.holds+' of '+draws
        button.onclick=async()=>{
          button.disabled=true
          const was=$('runStatus').textContent,id=Math.max(...ex.rows.map(r=>r.id))+1,[next]=await ex.hunt([{id,vel:best.vel}])
          button.disabled=false
          $('runStatus').textContent=was
          if(!next)return
          ex.refresh();ex.pick(ex.rows.find(r=>r.id===id),true)
        }
      }
      mine.show()
    }
    w.postMessage({learn:{op:'steady',world:ex.world,assets:bare(ex.app.assets),actor:ex.world.items.findIndex(o=>o.id===ex.actor.id),goal:$('goalText').value.trim(),vel:[...row.vel],seconds:Number($('horizon').value)}})
  }
  function offer(ex,row){
    cancel()
    const list=row.score.pass?questions(ex,row):[]
    $('whatIf').hidden=!list.length
    $('whatIfList').replaceChildren(...list.map(q=>{
      const box=document.createElement('div'),ask=document.createElement('button'),out=document.createElement('p')
      box.className='whatIf'
      ask.className='outline'
      ask.textContent=q.ask
      out.setAttribute('role','status')
      out.hidden=true
      box.append(ask,out)
      ask.onclick=async()=>{
        ask.disabled=true
        box.querySelector('.whatIfMore')?.remove()
        out.hidden=false
        delete out.dataset.ok
        out.textContent='Replaying the throw…'
        const stale=()=>ex.chosen!==row||!ex.pool
        try{
          const found=q.param?await tryRange(ex,row,q):changeAnswer(await tryChange(ex,row,q,stop=>stops.push(stop)))
          if(stale())return
          out.textContent=found.text
          if(found.ok!=null)out.dataset.ok=String(found.ok)
          if(found.world)box.append(follow(ex,q,found))
        }catch(e){if(!stale())out.textContent='Could not test this. '+e.message}
        finally{ask.disabled=false}
      }
      return box
    }))
  }
  // For a plan shown without a search, such as the same pushes in a changed world.
  Explorer.prototype.offerTools=function(){offerTools(this,Boolean(this.plan?.pass))}
  function offerTools(ex,ok){
    const list=tools.filter(t=>t.when==='any'||t.when===(ok?'found':'missed'))
    $('answerTools').hidden=!list.length
    $('answerToolList').replaceChildren(...list.map(t=>{
      const b=document.createElement('button')
      b.className='outline'
      b.innerHTML='<b>'+escape(t.title)+'</b><span>'+escape(t.note)+'</span>'
      b.onclick=()=>{ex.play(false);t.open(ex,()=>offerTools(ex,ex.plan?ex.plan.pass:ok))}
      return b
    }))
  }
  function follow(ex,q,found){
    const row=document.createElement('div')
    row.className='whatIfMore'
    const button=(label,fn)=>{
      const b=document.createElement('button')
      b.textContent=label
      b.onclick=fn
      row.append(b)
    }
    button('Watch both',()=>{
      ex.openCounterfactual()
      ex.cfReplayData=null
      ex.openSideBySideReplay(found.world,q.ask,'world')
      if(still.matches)return
      const ready=setInterval(()=>{
        if(!$('cfDialog').open||$('cfReplayPane').hidden)return clearInterval(ready)
        if(!ex.cfReplayData)return
        clearInterval(ready)
        ex.drawCfReplayFrame(0)
        ex.toggleCfReplayPlay()
      },80)
    })
    if(found.ok===false&&ex.replan)button('Find a new way',()=>{
      expect()
      ex.replan(found.world,$('goalText').value.trim(),{actorId:ex.actor.id,horizon:$('horizon').value,amount:$('amount').value,autoRun:true})
    })
    return row
  }
  after('clear',searching)
  after('batch',ex=>{
    if(!ex.active)return
    $('answerGo').hidden=true
    $('answerTitle').textContent='Looking for a way…'
    $('answerProgress').hidden=false
    $('answerProgress').value=ex.rows.length/Number($('amount').value)
    $('answerCount').textContent=ex.rows.length+' throws tried'
  })
  after('present',solved)
  // The main replay would only play unseen behind the dialog.
  after('openCounterfactual',ex=>ex.play(false))
  after('error',(ex,message)=>{
    $('answer').hidden=false
    $('answerTitle').textContent='The search stopped'
    $('answerCount').textContent=message
  })
  // Leaving the explorer ends the short view. A new search in a changed world reopens it at once.
  after('free',()=>{
    cancel()
    setTimeout(()=>{if(!body.classList.contains('exploring'))body.classList.remove('guided','guidedOff')},0)
  })
  function expect(){
    fresh=true
    body.classList.toggle('guided',!wide)
    body.classList.toggle('guidedOff',wide)
  }
  function widen(on){
    wide=on
    body.classList.toggle('guided',!on)
    body.classList.toggle('guidedOff',on)
    $('trailMode').value=on?'top':'one'
    $('trailMode').onchange?.()
    seat()
    $(on?'answerBack':'answerAll').focus()
  }
  $('answerAll').onclick=()=>widen(true)
  $('answerGo').onclick=()=>$('experiment').requestSubmit()
  $('answerBack').onclick=()=>widen(false)
  $('answerEdit').onclick=()=>{
    $('exitLab').click()
    $('buildWorld').click()
  }
  // The dialog starts scoring other goals only when it opens on that tab.
  $('cfTabGoals').addEventListener('click',()=>{
    if(current&&!$('cfGoalTable').innerHTML)current.scheduleCfGoals()
  })
  let current=null
  after('connect',ex=>{current=ex})
  return {expect}
}
