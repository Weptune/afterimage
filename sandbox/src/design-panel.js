// "What should I change?" panel. The host page supplies the world and applies the answer:
//   setupDesignPanel(host, api) -> {refresh, stop, free}
//   api.get()                -> {world, actor, goal, launch:{id,vel}|null, seconds, assets}
//   api.apply(world, option) replaces the current world, api.undo() puts the old one back
//   api.worker()             optional: a Worker that answers {design:{...}} messages
import { designChange, designReplay, PROPERTIES } from './design-search.js'
import { ParallelStage3D } from './parallel-view3d.js'
import { escape, icon } from './ui.js'

const modes={
  fix:{tab:'Make it work',ask:'What should I change so that this launch makes this happen?',run:'Find a change',busy:'Looking for a small change'},
  robust:{tab:'Make it reliable',ask:'What should I change so that this still happens when the launch is a little off?',run:'Find a steadier setup',busy:'Looking for a steadier setup'},
  prevent:{tab:'Stop it',ask:'What should I change so that this no longer happens?',run:'Find what stops it',busy:'Looking for what stops it'},
}
const kinds={move:'Position',turn:'Angle',size:'Size',mass:'Weight',friction:'Grip',bounce:'Bounce',gravity:'Gravity',wind:'Wind'}
const template=`
<div class="dsTabs" role="group" aria-label="What are you after?">${Object.entries(modes).map(([k,m])=>`<button type="button" data-mode="${k}">${m.tab}</button>`).join('')}</div>
<p class="dsAsk"></p>
<p class="dsGoal"></p>
<p class="dsNote dsAction"></p>
<details class="dsAllow"><summary>What may change</summary>
  <div class="dsChips dsKinds"></div>
  <div class="dsChips dsParts"></div>
  <p class="dsNote dsHeld"></p>
</details>
<div class="dsRun"><button type="button" class="primary dsGo"></button><button type="button" class="outline dsStop" hidden>Stop</button></div>
<div class="dsBusy" hidden><progress max="1" value="0"></progress><span class="dsNote"></span></div>
<p class="dsStatus" role="status"></p>
<ul class="dsList"></ul>
<div class="dsView" hidden>
  <div class="dsPair">
    <figure><figcaption><b>Now</b><span class="dsNow"></span></figcaption><canvas width="440" height="250" aria-label="The world as it is, replayed"></canvas></figure>
    <figure><figcaption><b>With this change</b><span class="dsThen"></span></figcaption><canvas width="440" height="250" aria-label="The world with this change, replayed"></canvas></figure>
  </div>
  <div class="dsPlay"><button type="button" class="outline dsToggle"></button><input type="range" min="0" value="0" aria-label="Time in both replays"><output></output></div>
  <div class="dsActions"><button type="button" class="dark dsApply">Use this change</button><button type="button" class="outline dsUndo" hidden>Undo</button><span class="dsNote dsDone" role="status"></span></div>
</div>
<details class="dsMore" hidden><summary>What was searched</summary><div class="dsNote"></div></details>`

export function setupDesignPanel(host,api){
  host.classList.add('design')
  host.innerHTML=template
  const q=s=>host.querySelector(s),canvases=host.querySelectorAll('canvas')
  let mode='fix',state,result,chosen=null,applied=false,stage,replay,frame=0,raf=0,abort,worker,job=0
  const off={kinds:new Set(),parts:new Set()}

  function chips(box,list,set){
    box.replaceChildren(...list.map(([id,name])=>{
      const label=document.createElement('label'),input=document.createElement('input')
      input.type='checkbox'
      input.checked=!set.has(id)
      input.onchange=()=>{input.checked?set.delete(id):set.add(id);clear()}
      label.append(input,name)
      return label
    }))
  }
  function pause(){
    cancelAnimationFrame(raf)
    raf=0
    q('.dsToggle').innerHTML=icon('Play')+'Play'
  }
  function draw(k){
    frame=k
    stage?.setFrame(Math.round(k))
    q('.dsPlay input').value=String(Math.round(k))
    q('.dsPlay output').textContent=(k/60).toFixed(1)+' s'
  }
  function play(){
    if(raf)return pause()
    if(!replay)return
    q('.dsToggle').innerHTML=icon('Pause')+'Pause'
    if(frame>=replay.frames-1)frame=0
    let last=performance.now()
    const tick=t=>{
      draw(Math.min(replay.frames-1,frame+Math.max(0,t-last)*.06))
      last=t
      if(frame>=replay.frames-1)pause()
      else raf=requestAnimationFrame(tick)
    }
    raf=requestAnimationFrame(tick)
  }
  function clear(){
    halt()
    pause()
    result=replay=null
    chosen=null
    applied=false
    q('.dsList').replaceChildren()
    q('.dsStatus').textContent=''
    q('.dsView').hidden=q('.dsMore').hidden=true
  }
  function halt(){
    job++
    abort?.abort()
    worker?.terminate()
    worker=null
    q('.dsBusy').hidden=q('.dsStop').hidden=true
    q('.dsGo').hidden=false
  }
  function paint(){
    for(const b of host.querySelectorAll('[data-mode]'))b.setAttribute('aria-pressed',String(b.dataset.mode===mode))
    q('.dsAsk').textContent=modes[mode].ask
    q('.dsGo').textContent=modes[mode].run
    const goal=state?.goal?.trim(),ready=Boolean(goal&&state.launch)
    q('.dsGoal').textContent=goal?'“'+goal+'”':''
    const pushes=state?.launch?.pushes
    q('.dsAction').textContent=!ready?'':(pushes?'Tested with your '+pushes.length+' pushes at '+pushes.map(p=>p.at.toFixed(1)).join(', ')+' s':'Tested with the launch you picked')+', over '+Number(state.seconds.toFixed(1))+' s.'
    q('.dsGo').disabled=!ready
    if(!ready)q('.dsStatus').textContent=goal?'Pick a launch first.':'Say what should happen first.'
  }
  function refresh(){
    clear()
    state=api.get()
    off.parts.clear()
    if(state.works)mode='robust'
    else if(mode!=='fix')mode='fix'
    paint()
    const {world,actor}=state
    chips(q('.dsKinds'),PROPERTIES.map(p=>[p,kinds[p]]),off.kinds)
    chips(q('.dsParts'),world.items.flatMap((o,i)=>i===actor?[]:[[o.id,o.name.replaceAll('_',' ')]]),off.parts)
    q('.dsHeld').textContent='The launched object and whatever the goal names always stay where they are.'
  }
  function show(option,row){
    chosen=option
    for(const b of q('.dsList').querySelectorAll('button'))b.setAttribute('aria-pressed',String(b===row))
    pause()
    q('.dsView').hidden=false
    q('.dsUndo').hidden=!applied
    try{
      replay=designReplay(state.world,option,state.actor,state.goal,state.launch,state.seconds,state.assets)
      stage??=new ParallelStage3D(canvases[0],canvases[1])
      stage.load(replay,state.assets)
    }catch(e){q('.dsStatus').textContent='The 3D preview is not available here. '+e.message;return}
    const word=pass=>pass?'Happens':'Does not happen'
    q('.dsNow').textContent=word(replay.orig.pass)
    q('.dsThen').textContent=word(replay.mod.pass)
    q('.dsPlay input').max=String(replay.frames-1)
    draw(0)
    play()
  }
  const share=r=>r.passed+' of '+r.of
  function list(){
    const b=result.baseline.reliable
    q('.dsStatus').textContent=result.options.length
      ?(result.options.length===1?'One change does it.':result.options.length+' different changes do it.')+(result.stopped?' You stopped the search early.':'')
      :result.message
    q('.dsList').replaceChildren(...result.options.map(o=>{
      const li=document.createElement('li'),row=document.createElement('button')
      row.type='button'
      const steady=mode==='prevent'?'Also stops '+share(o.reliable)+' slightly different launches'
        :'Works for '+share(o.reliable)+' slightly different launches'+(b?', now '+b.passed:'')
      row.innerHTML='<strong>'+escape(o.sentence)+'</strong><span>'+(o.fragile?'<em>Only just works.</em> ':'')+escape(steady)+'</span>'
      row.onclick=()=>show(o,row)
      li.append(row)
      return li
    }))
    const s=result.searched,near=result.sensitive
    const line=(title,items)=>items.length?'<p><b>'+title+'</b> '+items.map(escape).join('; ')+'.</p>':''
    q('.dsMore').hidden=false
    q('.dsMore div').innerHTML=line('Tried:',s.ranges)+line('Not reached:',s.notReached)+line('Kept as is:',s.held)+
      line('Left out, because the answer changed when the physics ran in finer steps:',near.map(o=>o.sentence.replace(/\.$/,'')))+
      '<p>'+(s.pairs?'One change at a time, then two together. ':'One change at a time. ')+s.sims+' simulations. '+(s.note?s.note+' ':'')+'Every change shown gave the same answer at three physics step sizes.</p>'
    const first=q('.dsList button')
    if(first)show(result.options[0],first)
  }
  let started=0
  async function run(){
    started=performance.now()
    state=api.get()
    clear()
    paint()
    if(!state.goal?.trim()||!state.launch)return
    const id=job,{world,actor,goal,launch,seconds,assets}=state
    const options={mode,seconds,lock:[...off.parts],allow:{properties:PROPERTIES.filter(p=>!off.kinds.has(p))}}
    const progress=p=>{
      if(id!==job)return
      q('.dsBusy progress').value=p.done
      q('.dsBusy span').textContent=p.phase+(p.found?' · '+p.found+' found':'')
    }
    q('.dsGo').hidden=true
    q('.dsStop').hidden=q('.dsBusy').hidden=false
    progress({done:0,phase:modes[mode].busy})
    let answer,error
    try{
      // Imported meshes live on this thread only, so those worlds are searched here.
      const remote=!world.items.some(o=>o.asset)&&api.worker?.()
      if(remote)answer=await new Promise((done,fail)=>{
        worker=remote
        remote.onerror=e=>fail(Error(e.message||'The search could not start.'))
        remote.onmessage=({data})=>{
          if(data.jobId!==id)return
          if(data.designProgress)progress(data)
          else if(data.error)fail(Error(data.error))
          else if(data.designDone)done(data.result)
        }
        remote.postMessage({design:{jobId:id,world,actor,goal,launch,options}})
      })
      else{
        abort=new AbortController()
        answer=await designChange(world,actor,goal,launch,{...options,assets,signal:abort.signal,onProgress:progress})
      }
    }catch(e){error=e}
    if(id!==job)return
    halt()
    if(error){q('.dsStatus').textContent=error.message;return}
    result=answer
    list()
  }
  q('.dsGo').onclick=run
  // The second half of a double click lands on Stop.
  q('.dsStop').onclick=()=>{if(performance.now()-started<500)return;halt();q('.dsStatus').textContent='Stopped. Nothing was changed.'}
  q('.dsToggle').onclick=play
  q('.dsPlay input').oninput=e=>{pause();draw(Number(e.target.value))}
  for(const b of host.querySelectorAll('[data-mode]'))b.onclick=()=>{mode=b.dataset.mode;clear();paint()}
  function mark(on){
    applied=on
    q('.dsApply').disabled=on
    q('.dsUndo').hidden=!on
    for(const b of q('.dsList').querySelectorAll('button'))b.disabled=on
    q('.dsDone').textContent=on?'Applied to your world.':''
  }
  q('.dsApply').onclick=()=>{if(chosen&&!applied){const {world}=chosen;mark(true);api.apply(structuredClone(world),chosen)}}
  q('.dsUndo').onclick=()=>{if(applied){api.undo();mark(false)}}
  refresh()
  return {refresh,stop:halt,free(){halt();pause();stage?.dispose();stage=null;host.replaceChildren()}}
}
