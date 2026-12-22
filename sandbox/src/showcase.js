import * as T from 'three'
import {Line2} from 'three/addons/lines/Line2.js'
import {LineGeometry} from 'three/addons/lines/LineGeometry.js'
import {LineMaterial} from 'three/addons/lines/LineMaterial.js'
import {Viewport} from './viewport.js'
import {Simulation} from './runtime.js'
import {Pool} from './pool.js'
import {freeze,launches,sameOutcome} from './branches.js'
import {parseGoal} from './language.js'
import {studies} from './vault.js'
import {studio} from './studio.js'
import {$,icon} from './ui.js'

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
  const brand=document.querySelector('.brand').outerHTML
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
    for(const c of mission){
      await pause(c===' '?112:54)
      if(!presenting)return
      $('request').value+=c
      $('request').setSelectionRange($('request').value.length,$('request').value.length)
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
