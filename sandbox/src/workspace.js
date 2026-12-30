import {workspaceView} from './workspace-view.js'

const $=id=>document.getElementById(id)
const history=[]
let state=null,selected=null,previous=null,busy=false,raf=null,probing=false,fileMode='scene',addBlockMode=false

const view=workspaceView(xz=>{
  if(busy||!state)return
  if(addBlockMode){
    addBlockMode=false
    $('clickMode').setAttribute('aria-pressed','false')
    $('clickMode').textContent='Click floor: Move target'
    request('edit',{edits:{add_obstacle:{name:'Block '+(obstacles().length+1),pos_xz:xz,size:[0.44,0.70,0.54]},label:'Add obstacle'}})
  }else{
    request('edit',{edits:{goal_xz:xz,label:'Move goal'}})
  }
})

const dist=d=>Number(d).toFixed(2)+' m'
const warn=msg=>{$('error').textContent=msg;$('error').hidden=false}
$('error').onclick=()=>$('error').hidden=true

const actor=()=>state.world.entities.find(e=>e.dynamic)
const obstacles=()=>state.world.entities.filter(e=>!e.dynamic&&e.kind!=='goal_zone'&&e.kind!=='hazard_zone')

function horizonMs(){
  return Math.round(((state?.world?.global_properties?.seconds?.value)||2.4)*1000)
}
function stop(){cancelAnimationFrame(raf);raf=null;$('play').textContent='▶ Play'}
function seek(ms){
  const maxMs=horizonMs()
  $('time').max=maxMs
  $('time').value=ms
  $('clock').value=(ms/1000).toFixed(2)+' s'
  view.seek(ms/maxMs)
}
function play(){
  if(!state)return
  if(raf){stop();return}
  const maxMs=horizonMs()
  const t0=performance.now()-(+$('time').value%maxMs)
  $('play').textContent='Ⅱ Pause'
  function tick(t){
    const ms=Math.max(0,Math.min(t-t0,maxMs))
    seek(ms)
    if(ms<maxMs)raf=requestAnimationFrame(tick)
    else stop()
  }
  raf=requestAnimationFrame(tick)
}

function select(r,probe=false,force=false){
  if((busy&&!force)||!r)return
  stop()
  selected=r;probing=probe
  $('verdict').replaceChildren()
  $('verdict').className=''
  $('verLabel').hidden=true
  $('obsLabel').hidden=!probe
  $('verifyBtn').disabled=probe
  $('compareProbeBtn').textContent=probe?'Show routes':'Show probe'

  const prior=previous?.routes?.find(p=>p.id===r.id)
  const oldPath=probe?state.probe_prior:prior?.path
  const curPath=probe?state.observed?.actor_path:r.path
  const diff=oldPath&&curPath&&JSON.stringify(oldPath)!==JSON.stringify(curPath)
  $('prevLabel').hidden=!diff

  view.show([
    [curPath,probe?0x8b3fa8:0x007566,.032],
    ...(diff?[[oldPath,0xb5651d,.019]]:[]),
  ])
  seek(0)
  $('pick').value=r.id
  $('selection').textContent=probe
    ?'Observed probe trajectory'
    :`${r.id} · ${r.hazard?'Hazard hit':r.obstacle?'Obstacle hit':r.pred_pass?'Predicted PASS':'Outside target'} · ${dist(r.dist_m)} from target`
  $('selection').className=probe?'':r.pred_pass?'pass':'fail'
  $('routeInfo').textContent=probe
    ?`Recorded observation · ${(horizonMs()/1000).toFixed(1)} s`
    :`Launch vx/vz: ${r.action[0]} / ${r.action[2]} m/s · unc ±${Number(r.uncertainty_m||0).toFixed(2)} m · Δ-nom ${Math.round((r.invalid_prob||0)*100)}%`
  $('strip').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(!probe&&b.dataset.id===r.id)))
}

function render(){
  const {world,routes,support,backend_meta:bm,contenders,inference,observed,changes}=state
  const act=actor()
  $('sceneTitle').textContent=world.title
  $('branchBadge').textContent=`${world.active_branch_id.toUpperCase()} · ${world.revision.slice(4,12).toUpperCase()}`
  $('kindBadge').textContent=world.domain.toUpperCase().replace('_',' ')
  $('countBadge').textContent=`${routes.length} FUTURES`
  $('supportBadge').textContent=support.supported?'v6 IN ENVELOPE':'OUT OF ENVELOPE'
  $('supportBadge').className=support.supported?'ok':'warn'
  $('passCount').textContent=`${routes.filter(r=>r.pred_pass).length} predicted passes`
  $('obsCount').textContent=`${world.observations.length} ${world.observations.length===1?'observation':'observations'}`
  $('undoBtn').disabled=!history.length
  $('compareProbeBtn').hidden=!observed
  $('priorBtn').hidden=!previous

  // Support / OOD diagnostics callout
  const sb=$('supportBox')
  if(!support.supported){
    sb.hidden=false
    sb.className='callout'
    sb.textContent='Neural v6 abstained (outside support envelope): '+support.reasons.join(' ')
  }else if(bm.ood_warning){
    sb.hidden=false
    sb.className='callout'
    sb.textContent='OOD Guardrail: '+bm.ood_warning
  }else if(world.observations.length>0&&bm.backend==='neural_v6'&&bm.obs_self_fit_ratio!=null){
    sb.hidden=false
    sb.className='callout ok'
    const pct=Math.max(0,Math.round((1-bm.obs_self_fit_ratio)*100))
    sb.textContent=`Neural v6 explains ${pct}% of observed discrepancy (canonical yaw ${bm.canonical_yaw_deg??0}°, warm ${bm.revision_ms} ms on ${bm.device}).`
  }else{
    sb.hidden=true
  }

  // Contenders comparison
  const cb=$('contenders')
  cb.replaceChildren()
  if(contenders){
    for(const [k,lbl] of [['nominal','Nominal Rapier'],['analytical','Analytical spatial'],['neural_v6','Neural v6 (0.47M)']]){
      const c=contenders[k];if(!c)continue
      const b=document.createElement('button')
      b.type='button';b.dataset.contender=k
      b.setAttribute('aria-pressed',String(k===state.backend))
      const left=document.createElement('span')
      left.textContent=`${lbl} · ${c.id} (${dist(c.dist_m)})`
      const right=document.createElement('span')
      right.textContent=`${c.pass_count} pass · ${c.ms} ms${c.abstained?' · ABSTAIN':''}`
      b.append(left,right)
      b.onclick=()=>{
        $('backend').value=k
        request('replan')
      }
      cb.append(b)
    }
  }

  // Persistent Physical Memory display
  const ml=$('memoryList')
  ml.replaceChildren()
  for(const m of (world.physical_memory||[])){
    const ip=m.inferred_params||{}
    const d=document.createElement('div')
    d.className='mem-item'
    d.textContent=`Memory ${m.memory_id}: Δend=${dist(ip.end_error_m||0)} at (${Number(ip.trigger_x||0).toFixed(2)}, ${Number(ip.trigger_z||0).toFixed(2)}) · conf ${Math.round((m.confidence||0)*100)}%`
    ml.append(d)
  }

  $('explain').textContent=inference?.surprise_detected
    ?`Observed ${dist(inference.end_error_m)} discrepancy from nominal. ${changes?.newly_invalidated_ids?.length||0} routes invalidated, ${changes?.newly_rescued_ids?.length||0} rescued. Memory persists across edits and save/reopen.`
    :world.physical_memory.length
      ?'Persistent physical memory active — revising all 128 futures on edits and goal changes.'
      :'Test the recommended route in Rapier or run a probe to observe unexpected physics and revise all 128 futures.'

  const ck=bm.checkpoint_sha256&&bm.checkpoint_sha256!=='NONE'?` · ckpt ${bm.checkpoint_sha256.slice(0,8)}`:''
  $('modelBadge').textContent=`${bm.backend} (${bm.status||'ready'}${ck} · ${bm.revision_ms} ms)`

  // Populate editor form
  $('gx').value=state.goal.target_xz[0]
  $('gz').value=state.goal.target_xz[1]
  $('mass').value=act?.properties?.mass_kg?.value??1.0
  $('fric').value=world.global_properties?.floor_friction?.value??0.21
  const obsSel=$('obsSelect')
  const prevSel=obsSel.value
  obsSel.replaceChildren()
  const obsList=obstacles()
  for(const o of obsList){
    obsSel.append(new Option(`${o.name} (${o.entity_id})`,o.entity_id))
  }
  if(obsList.some(o=>o.entity_id===prevSel))obsSel.value=prevSel
  syncObstacleInputs()

  // Candidate strip & dropdown
  $('strip').replaceChildren()
  $('pick').replaceChildren()
  for(const [i,r] of routes.entries()){
    $('pick').append(new Option(`${r.id} · ${dist(r.dist_m)}${r.pred_pass?' ✓':''}`,r.id))
    if(i<8){
      const b=document.createElement('button'),sm=document.createElement('small')
      b.dataset.id=r.id;b.textContent=r.id;sm.textContent=dist(r.dist_m)
      b.append(sm);b.onclick=()=>select(r)
      $('strip').append(b)
    }
  }

  view.layout(world)
  view.showFan(routes)
  select(routes[0],false,true)
}

function syncObstacleInputs(){
  if(!state)return
  const o=obstacles().find(x=>x.entity_id===$('obsSelect').value)
  $('ox').disabled=$('oz').disabled=!o
  if(o){
    $('ox').value=Number(o.pose[0]).toFixed(2)
    $('oz').value=Number(o.pose[2]).toFixed(2)
  }else{
    $('ox').value='';$('oz').value=''
  }
}

async function callApi(payload){
  const res=await fetch('/api/workspace',{
    method:'POST',
    headers:{'Content-Type':'application/json','x-afterimage':'workspace'},
    body:JSON.stringify(payload),
  })
  const data=await res.json().catch(()=>({error:'Invalid JSON response from workspace server.'}))
  if(!res.ok||data.error)throw Error(data.error||'Workspace request failed.')
  return data
}

async function request(op,extra={}){
  if(busy)return
  busy=true
  $('loading').hidden=false
  $('error').hidden=true
  try{
    const payload={
      op,
      backend:$('backend').value,
      anomaly:$('anomaly').value,
      ...(state&&op!=='start'&&op!=='import_scene'?{world:state.world}:{}),
      ...extra,
    }
    const data=await callApi(payload)
    if(state&&(op==='observe'||op==='edit'||op==='replan')){
      history.push(structuredClone(state))
      previous=state
    }else if(op==='start'||op==='import_scene'){
      history.length=0
      previous=null
      if(data.anomaly&&$('anomaly'))$('anomaly').value=data.anomaly
    }
    state=data
    render()
  }catch(err){
    warn(err.message||String(err))
  }finally{
    busy=false
    $('loading').hidden=true
  }
}

async function verifySelected(){
  if(busy||!state||!selected||probing)return
  busy=true
  $('loading').hidden=false
  $('error').hidden=true
  try{
    const data=await callApi({
      op:'verify',
      world:state.world,
      backend:state.backend,
      anomaly:state.anomaly,
      reference:true,
      ticket:{
        action_id:selected.id,
        action:selected.action,
        bound_digest:state.bound_digest,
      },
    })
    const v=$('verdict')
    v.className=data.verified_pass?'pass':'fail'
    v.replaceChildren()
    const title=document.createElement('strong')
    title.textContent=`${selected.id} · Rapier ${data.anomaly} · ${data.verified_pass?'VERIFIED PASS':data.rate_agreed?'VERIFIED FAIL':'RATE SENSITIVE'}`
    v.append(title)
    for(const r of data.rates){
      const line=document.createElement('div')
      line.textContent=`${r.hz} Hz · ${dist(r.distance_m)}${r.hazard?' · hazard hit':''}${r.obstacle?' · obstacle hit':''}`
      v.append(line)
    }
    const learnBtn=document.createElement('button')
    learnBtn.className='solid full'
    learnBtn.id='learnFromRunBtn'
    learnBtn.textContent='Learn from this run & revise futures'
    learnBtn.onclick=()=>request('observe',{
      observation:{
        label:`Verified run ${selected.id}`,
        action:selected.action,
        actor_path:data.actual_path,
        timestamps:data.actual_timestamps,
        source_kind:'simulator_probe',
      },
    })
    v.append(learnBtn)

    $('verLabel').hidden=false
    view.show([
      [data.actual_path,0x1855b5,.032],
      [selected.path,0x007566,.020],
    ])
    seek(0)
  }catch(err){
    warn(err.message||String(err))
  }finally{
    busy=false
    $('loading').hidden=true
  }
}

function downloadJson(obj,filename){
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}))
  a.download=filename
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1500)
}

// Wire controls
$('starter').onchange=()=>request('start',{scene_id:$('starter').value})
$('reset').onclick=()=>request('start',{scene_id:$('starter').value})
$('backend').onchange=()=>request('replan')
$('anomaly').onchange=()=>request('replan')
$('verifyBtn').onclick=verifySelected
$('probeBtn').onclick=()=>request('observe')
$('compareProbeBtn').onclick=()=>select(selected,!probing)
$('play').onclick=play
$('time').oninput=e=>{stop();seek(+e.target.value)}
$('overhead').onclick=()=>view.fit(true)
$('fit').onclick=()=>view.fit(false)
$('fanBtn').onclick=e=>e.target.setAttribute('aria-pressed',String(view.toggleFan()))
$('memBtn').onclick=e=>e.target.setAttribute('aria-pressed',String(view.toggleMemory()))
$('pick').onchange=e=>{const r=state.routes.find(x=>x.id===e.target.value);if(r)select(r)}
$('bestBtn').onclick=()=>state&&select(state.routes[0])
$('priorBtn').onclick=()=>{if(!previous||!state)return;const r=state.routes.find(x=>x.id===previous.routes[0].id);if(r)select(r)}
$('obsSelect').onchange=syncObstacleInputs

$('clickMode').onclick=e=>{
  addBlockMode=!addBlockMode
  e.target.setAttribute('aria-pressed',String(addBlockMode))
  e.target.textContent=addBlockMode?'Click floor: Drop obstacle':'Click floor: Move target'
}
$('addObsBtn').onclick=()=>{
  addBlockMode=true
  $('clickMode').setAttribute('aria-pressed','true')
  $('clickMode').textContent='Click floor: Drop obstacle'
}
$('undoBtn').onclick=()=>{
  if(!history.length||busy)return
  previous=state
  state=history.pop()
  render()
}
$('editor').onsubmit=e=>{
  e.preventDefault()
  const edits={
    goal_xz:[+$('gx').value,+$('gz').value],
    mass_kg:+$('mass').value,
    floor_friction:+$('fric').value,
    label:'Manual scene edit',
  }
  const oid=$('obsSelect').value
  if(oid&&$('ox').value!==''&&$('oz').value!==''){
    edits.move_obstacle={entity_id:oid,pos_xz:[+$('ox').value,+$('oz').value]}
  }
  request('edit',{edits})
}

$('saveWorld').onclick=()=>state&&downloadJson(state.world,`${state.world.world_id}.aiworld`)
$('exportScene').onclick=()=>state&&downloadJson(state.portable_scene,`${state.world.world_id}-scene.json`)
$('importScene').onclick=()=>{fileMode='scene';$('fileInput').value='';$('fileInput').click()}
$('importTrackBtn').onclick=()=>{fileMode='track';$('fileInput').value='';$('fileInput').click()}
$('fileInput').onchange=async e=>{
  const f=e.target.files?.[0];if(!f)return
  try{
    const txt=await f.text()
    const parsed=JSON.parse(txt)
    if(fileMode==='track'){
      await request('observe',{observation:parsed})
    }else{
      await request('import_scene',{data:parsed})
    }
  }catch(err){
    warn('Import failed: '+(err.message||String(err)))
  }
}

// Boot initial scene
request('start',{scene_id:'corridor_split',anomaly:'rough_patch'})
