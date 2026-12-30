import {workspaceView} from './workspace-view.js'
import {ext} from './import.js'
import {MODEL_FORMATS,extractGlbToWorkspaceImport,buildSceneFromImportedGlb,parseWorkspaceObjective} from './glb-bridge.js'

const $=id=>document.getElementById(id)
const sessionId='tab_'+(crypto?.randomUUID?.()||Math.random().toString(36).slice(2,12))
const history=[]
let state=null,selected=null,previous=null,importedGlb=null,lastVerifyByAction={},busy=false,raf=null,probing=false,fileMode='scene',addBlockMode=false,lastClickMs=null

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

function formatContactsShort(events){
  if(!events||!events.length)return ''
  return events.map(c=>`${c.label} (${c.entity_id}) @ ${Number(c.time_s).toFixed(2)}s [${c.category}]`).join('; ')
}

function select(r,probe=false,force=false){
  if((busy&&!force)||!r)return
  stop()
  selected=r;probing=probe
  $('verdict').replaceChildren()
  $('verdict').className=''
  $('verLabel').hidden=true
  $('obsLabel').hidden=!probe
  const nativeOk=state?.native_support?.supported!==false
  $('verifyBtn').disabled=probe||!nativeOk
  $('compareProbeBtn').textContent=probe?'Show routes':'Show probe'

  const priorTop=previous?.routes?.[0]
  const priorSame=previous?.routes?.find(p=>p.id===r.id)
  const oldPath=probe?state.probe_prior:(priorTop&&priorTop.id!==r.id?priorTop.path:priorSame?.path)
  const curPath=probe?state.observed?.actor_path:r.path
  const diff=oldPath&&curPath&&JSON.stringify(oldPath)!==JSON.stringify(curPath)
  $('prevLabel').hidden=!diff
  $('prevLabel').textContent=probe?'Nominal prior':(priorTop&&priorTop.id!==r.id?`Prior (${priorTop.id})`:'Prior')

  view.show([
    [curPath,probe?0x8b3fa8:0x007566,.032],
    ...(diff?[[oldPath,0xb5651d,.019]]:[]),
  ])
  seek(0)
  $('pick').value=r.id
  const cNote=r.contact_events?.length?(' · '+formatContactsShort(r.contact_events)):''
  $('selection').textContent=probe
    ?'Observed probe trajectory'
    :`${r.id} · ${r.hazard?'Hazard hit':r.obstacle?'Obstacle hit':r.pred_pass?'Predicted PASS':'Outside target'} · ${dist(r.dist_m)} from target${r.wall_hit?' · wall rebound (permitted)':''}`
  $('selection').className=probe?'':r.pred_pass?'pass':'fail'
  $('routeInfo').textContent=probe
    ?`Recorded observation · ${(horizonMs()/1000).toFixed(1)} s`
    :`Launch vx/vz: ${r.action[0]} / ${r.action[2]} m/s · unc ±${Number(r.uncertainty_m||0).toFixed(2)} m · src: ${r.contact_check_source||'native'}${cNote}`
  $('strip').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(!probe&&b.dataset.id===r.id)))
}

function renderInspector(){
  const box=$('objectInspector')
  box.replaceChildren()
  if(importedGlb){
    $('importMeta').textContent=`${importedGlb.sourceFileName} · ${importedGlb.parts.length} parts (${importedGlb.unitFrom})`
    for(const p of importedGlb.parts){
      const row=document.createElement('div')
      row.className='insp-row'
      const nm=document.createElement('span')
      nm.className='iname';nm.title=p.rawName;nm.textContent=p.name
      const meta=document.createElement('span')
      meta.className='imeta'
      meta.textContent=p.role==='floor'?'floor':`${p.kind} · ${p.mass} kg (assumed)`
      const sel=document.createElement('select')
      sel.setAttribute('aria-label',`Role for ${p.name}`)
      for(const [val,lbl] of [['actor','Actor'],['goal','Target'],['obstacle','Obstacle'],['wall','Wall'],['hazard','Avoid'],['floor','Floor']]){
        sel.append(new Option(lbl,val))
      }
      sel.value=p.role
      sel.onchange=async()=>{
        const next=sel.value
        if(next==='actor'){
          for(const q of importedGlb.parts)if(q.role==='actor')q.role='obstacle'
        }else if(next==='goal'){
          for(const q of importedGlb.parts)if(q.role==='goal')q.role='obstacle'
        }
        p.role=next
        const scenePayload=buildSceneFromImportedGlb(importedGlb,{anomaly:$('anomaly').value})
        await request('import_scene',{data:scenePayload,anomaly:$('anomaly').value,keepGlb:true})
      }
      row.append(nm,meta,sel)
      box.append(row)
    }
    return
  }
  $('importMeta').textContent=`${state.world.entities.length} entities`
  for(const e of state.world.entities){
    const row=document.createElement('div')
    row.className='insp-row'
    const nm=document.createElement('span')
    nm.className='iname';nm.textContent=e.name
    const meta=document.createElement('span')
    meta.className='imeta'
    if(e.dynamic){
      const mp=e.properties?.mass_kg
      meta.textContent=`${e.kind} · ${mp?.value??1} kg (${mp?.status||'known'})`
      const tag=document.createElement('span');tag.className='pill';tag.textContent='Actor'
      row.append(nm,meta,tag)
    }else if(e.kind==='goal_zone'){
      meta.textContent=`r=${e.properties?.radius_m?.value??.55} m`
      const tag=document.createElement('span');tag.className='pill';tag.textContent='Target'
      row.append(nm,meta,tag)
    }else{
      const curRole=e.kind==='hazard_zone'?'hazard':(e.tags||[]).includes('wall')?'wall':'obstacle'
      meta.textContent=`${e.entity_id}`
      const sel=document.createElement('select')
      sel.setAttribute('aria-label',`Role for ${e.name}`)
      for(const [val,lbl] of [['obstacle','Obstacle'],['wall','Wall'],['hazard','Avoid']]){
        sel.append(new Option(lbl,val))
      }
      sel.value=curRole
      sel.onchange=()=>request('edit',{edits:{set_entity_role:{entity_id:e.entity_id,role:sel.value},label:`Set ${e.name} -> ${sel.value}`}})
      row.append(nm,meta,sel)
    }
    box.append(row)
  }
}

function render(){
  const {world,routes,native_support:ns,support,backend_meta:bm,telemetry:tel,contenders,evidence_summary:ev,inference,observed,changes,evidence_cleared_notice:clr}=state
  const act=actor()
  $('sceneTitle').textContent=world.title
  $('branchBadge').textContent=`${world.active_branch_id.toUpperCase()} · ${world.revision.slice(4,12).toUpperCase()}`
  $('kindBadge').textContent=importedGlb?`IMPORTED ${importedGlb.format.toUpperCase()}`:world.domain.toUpperCase().replace('_',' ')
  $('countBadge').textContent=`${routes.length} FUTURES`

  const nativeOk=ns?.supported!==false
  $('nativeBadge').textContent=nativeOk?'NATIVE RAPIER READY':'PREVIEW ONLY (VERIFY BLOCKED)'
  $('nativeBadge').className=nativeOk?'ok':'warn'
  $('supportBadge').textContent=support.supported?'v6 IN ENVELOPE':'v6 ABSTAINED'
  $('supportBadge').className=support.supported?'ok':'warn'

  const nb=$('nativeBlockBox')
  if(!nativeOk){
    nb.hidden=false
    nb.textContent='Native verification blocked: '+(ns.reasons||[]).join(' ')+' '+(ns.preview_note||'')
    $('verifyBtn').textContent='Verification blocked (unsupported physics)'
  }else{
    nb.hidden=true
    $('verifyBtn').textContent='Verify in native Rapier (120 & 240 Hz)'
  }

  $('passCount').textContent=`${routes.filter(r=>r.pred_pass).length} predicted passes`
  const clickTxt=lastClickMs!=null?`Click→UI ${Math.round(lastClickMs)} ms`:''
  const cacheTxt=tel?` · Server ${tel.server_total_ms} ms · Model ${tel.active_revision_ms} ms · ${tel.sim_calls} sims${tel.nominal_cache_hit&&tel.revision_cache_hit?' (cached)':''}`:''
  $('timingBadge').textContent=(clickTxt+cacheTxt).replace(/^ · /,'')

  $('obsCount').textContent=`${world.observations.length} ${world.observations.length===1?'observation':'observations'}`
  $('undoBtn').disabled=!history.length
  $('compareProbeBtn').hidden=!observed
  $('priorBtn').hidden=!previous

  const cc=$('comparisonCard')
  if(previous&&previous.routes?.length&&routes.length){
    const pTop=previous.routes[0],cTop=routes[0]
    const pVer=lastVerifyByAction[pTop.id]
    cc.hidden=false
    cc.replaceChildren()
    const c1=document.createElement('div')
    c1.className='compare-col prior'
    c1.innerHTML=`<strong>Prior choice (${previous.backend})</strong>${pTop.id} · pred ${dist(pTop.dist_m)}${pVer?` · Rapier ${dist(pVer.dist)} (${pVer.pass?'PASS':'FAIL'})`:''}`
    const c2=document.createElement('div')
    c2.className='compare-col current'
    c2.innerHTML=`<strong>Current choice (${state.backend})</strong>${cTop.id} · pred ${dist(cTop.dist_m)} · ${cTop.pred_pass?'PRED PASS':'PRED FAIL'}`
    cc.append(c1,c2)
  }else{
    cc.hidden=true
  }

  const cn=$('clearedNotice')
  if(clr){cn.hidden=false;cn.textContent=clr}else{cn.hidden=true}

  const sb=$('supportBox')
  if(!support.supported){
    sb.hidden=false
    sb.className='callout'
    sb.textContent='Neural v6 abstained (outside neural envelope): '+support.reasons.join(' ')+(nativeOk?' Native Rapier verification remains available.':'')
  }else if(world.observations.length>0&&bm.backend==='neural_v6'&&bm.in_sample_obs_fit_ratio!=null){
    sb.hidden=false
    sb.className='callout info-note'
    const pct=Math.max(0,Math.round((1-bm.in_sample_obs_fit_ratio)*100))
    sb.textContent=`In-sample observation fit: ${pct}% (diagnostic on observed clip only — does not detect OOD physics or certify untried actions; canonical yaw ${bm.canonical_yaw_deg??0}°, model ${bm.revision_ms} ms on ${bm.device}).`
  }else{
    sb.hidden=true
  }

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
      b.onclick=()=>{$('backend').value=k;request('replan')}
      cb.append(b)
    }
  }

  const eb=$('evidenceBox')
  const used=ev?.active_observations_used_for_inference||[]
  eb.replaceChildren()
  const hdr=document.createElement('strong')
  hdr.textContent=`Evidence used for inference (${used.length} of ${world.observations.length} obs)`
  eb.append(hdr)
  if(used.length){
    for(const u of used){
      const row=document.createElement('div')
      row.textContent=`• ${u.label} [${u.source_kind}] vx=${u.action[0]} vz=${u.action[2]}`
      eb.append(row)
    }
  }else{
    const row=document.createElement('div')
    row.textContent='None yet — all models currently use nominal Rapier trajectories.'
    eb.append(row)
  }

  const ml=$('memoryList')
  ml.replaceChildren()
  for(const m of (world.physical_memory||[])){
    const ip=m.inferred_params||{}
    const d=document.createElement('div')
    d.className='mem-item'
    d.textContent=`Visual pin ${m.memory_id} (display only): Δend=${dist(ip.end_error_m||0)} at (${Number(ip.trigger_x||0).toFixed(2)}, ${Number(ip.trigger_z||0).toFixed(2)})`
    ml.append(d)
  }

  $('explain').textContent=inference?.surprise_detected
    ?`Observed ${dist(inference.end_error_m)} discrepancy from nominal. ${changes?.newly_invalidated_ids?.length||0} routes invalidated, ${changes?.newly_rescued_ids?.length||0} rescued. Observations persist across target moves & scene edits.`
    :used.length
      ?'Using stored observations to revise all 128 futures. Move the target to rescore instantly with 0 simulator & 0 neural calls.'
      :'Drag in a .glb file or use a scene above, test an action in Rapier, then learn from discrepancies to revise all 128 futures.'

  const ck=bm.checkpoint_sha256&&bm.checkpoint_sha256!=='NONE'?` · ckpt ${bm.checkpoint_sha256.slice(0,8)}`:''
  $('modelBadge').textContent=`${bm.backend} (${bm.status||'ready'}${ck} · model ${bm.revision_ms_this_request??bm.revision_ms} ms)`

  if(state.anomaly&&$('anomaly').value!==state.anomaly)$('anomaly').value=state.anomaly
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
  renderInspector()

  $('strip').replaceChildren()
  $('pick').replaceChildren()
  for(const [i,r] of routes.entries()){
    $('pick').append(new Option(`${r.id} · ${dist(r.dist_m)}${r.pred_pass?' ✓':r.obstacle?' ×':''}`,r.id))
    if(i<8){
      const b=document.createElement('button'),sm=document.createElement('small')
      b.dataset.id=r.id;b.textContent=r.id;sm.textContent=dist(r.dist_m)
      b.append(sm);b.onclick=()=>select(r)
      $('strip').append(b)
    }
  }

  view.layout(world,importedGlb)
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
    body:JSON.stringify({session_id:sessionId,...payload}),
  })
  const data=await res.json().catch(()=>({error:'Invalid JSON response from workspace server.'}))
  if(!res.ok||data.error)throw Error(data.error||'Workspace request failed.')
  return data
}

async function request(op,extra={}){
  if(busy)return
  busy=true
  const tClick=performance.now()
  $('loading').hidden=false
  $('error').hidden=true
  const {keepGlb,...apiExtra}=extra
  try{
    if((op==='start'||op==='import_scene')&&!keepGlb)importedGlb=null
    const payload={
      op,
      backend:$('backend').value,
      ...(op==='import_scene'&&apiExtra.anomaly===undefined?{}:{anomaly:apiExtra.anomaly??$('anomaly').value}),
      ...(state&&op!=='start'&&op!=='import_scene'?{world:state.world}:{}),
      ...apiExtra,
    }
    const data=await callApi(payload)
    lastClickMs=performance.now()-tClick
    if(state&&(op==='observe'||op==='edit'||op==='replan')){
      history.push(structuredClone(state))
      previous=state
    }else if(op==='start'||op==='import_scene'){
      history.length=0
      previous=null
      lastVerifyByAction={}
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

async function importFiles(files){
  const list=Array.from(files||[])
  if(!list.length)return
  const suffix=ext(list[0].name)
  if(fileMode==='track'){
    try{
      const parsed=JSON.parse(await list[0].text())
      await request('observe',{observation:parsed})
    }catch(err){warn('Track import failed: '+(err.message||String(err)))}
    return
  }
  if(MODEL_FORMATS.has(suffix)){
    if(busy)return
    $('loading').textContent=`Unpacking ${list[0].name} & estimating physics…`
    $('loading').hidden=false
    $('error').hidden=true
    try{
      const imp=await extractGlbToWorkspaceImport(list)
      importedGlb=imp
      const scenePayload=buildSceneFromImportedGlb(imp,{anomaly:'none'})
      $('loading').textContent='Simulating 128 futures…'
      $('promptStatus').hidden=true
      await request('import_scene',{data:scenePayload,anomaly:'none',keepGlb:true})
    }catch(err){
      $('loading').hidden=true
      $('loading').textContent='Simulating 128 futures…'
      warn('3D model import failed: '+(err.message||String(err)))
    }
    return
  }
  try{
    const parsed=JSON.parse(await list[0].text())
    $('promptStatus').hidden=true
    await request('import_scene',{data:parsed})
  }catch(err){
    warn('Scene import failed: '+(err.message||String(err)))
  }
}

async function loadBundledGlb(url,filename){
  try{
    const res=await fetch(url)
    if(!res.ok)throw Error(`Could not fetch ${url} (${res.status})`)
    const buf=await res.arrayBuffer()
    const file=new File([buf],filename,{type:'model/gltf-binary'})
    fileMode='scene'
    await importFiles([file])
  }catch(err){
    warn(err.message||String(err))
  }
}

async function verifySelected(){
  if(busy||!state||!selected||probing)return
  busy=true
  const tClick=performance.now()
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
    const clickMs=Math.round(performance.now()-tClick)
    const v=$('verdict')
    v.replaceChildren()
    if(data.verification_blocked){
      v.className='fail'
      const title=document.createElement('strong')
      title.textContent=`${selected.id} · VERIFICATION BLOCKED (unsupported physics)`
      v.append(title)
      for(const reason of (data.reasons||[])){
        const line=document.createElement('div')
        line.textContent=reason
        v.append(line)
      }
      return
    }
    lastVerifyByAction[selected.id]={dist:data.rates[0].distance_m,pass:data.verified_pass}
    v.className=data.verified_pass?'pass':'fail'
    const title=document.createElement('strong')
    title.textContent=`${selected.id} · Rapier ${data.anomaly} · ${data.verified_pass?'VERIFIED PASS':data.rate_agreed?'VERIFIED FAIL':'RATE SENSITIVE'} (${clickMs} ms · ${data.telemetry?.sim_calls??2} checks)`
    v.append(title)
    for(const r of data.rates){
      const line=document.createElement('div')
      line.textContent=`${r.hz} Hz · ${dist(r.distance_m)}${r.hazard?' · HAZARD HIT':''}${r.obstacle?' · OBSTACLE HIT':''}${r.wall_hit?' · wall rebound (permitted)':''}`
      v.append(line)
      for(const c of (r.contact_events||[])){
        const cl=document.createElement('div')
        cl.className='contact-line'+(c.category==='rebound_wall'?' wall':'')
        cl.textContent=`↳ ${c.category}: ${c.label} (${c.entity_id}) at ${Number(c.time_s).toFixed(3)} s`
        v.append(cl)
      }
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

// Natural-language objective submission
$('promptForm').onsubmit=async e=>{
  e.preventDefault()
  if(!state||busy)return
  const parsed=parseWorkspaceObjective($('promptInput').value,state.world,importedGlb)
  if(!parsed.ok){warn(parsed.error);return}
  $('promptStatus').hidden=false
  $('promptStatus').textContent='Parsed objective: '+parsed.summary
  if(importedGlb&&(parsed.actorId||parsed.goalPart)){
    if(parsed.actorId){
      for(const p of importedGlb.parts)if(p.role==='actor')p.role='obstacle'
      const ap=importedGlb.parts.find(p=>p.id===parsed.actorId)
      if(ap)ap.role='actor'
    }
    if(parsed.goalPart){
      for(const p of importedGlb.parts)if(p.role==='goal')p.role='obstacle'
      const gp=importedGlb.parts.find(p=>p.id===parsed.goalPart.id)
      if(gp)gp.role='goal'
    }
    for(const aid of parsed.avoidIds){
      const hp=importedGlb.parts.find(p=>p.id===aid)
      if(hp&&hp.role!=='actor'&&hp.role!=='goal')hp.role='hazard'
    }
    const scenePayload=buildSceneFromImportedGlb(importedGlb,{
      goalXZ:parsed.goalXz||undefined,
      goalLabel:parsed.goalPart?.name,
      anomaly:$('anomaly').value,
    })
    await request('import_scene',{data:scenePayload,anomaly:$('anomaly').value,keepGlb:true})
    return
  }
  const edits={label:'Objective prompt'}
  if(parsed.goalXz)edits.goal_xz=parsed.goalXz
  if(parsed.goalPart)edits.goal_label=parsed.goalPart.name
  if(parsed.avoidIds.length){
    edits.set_entity_role=parsed.avoidIds
      .filter(id=>state.world.entities.some(en=>en.entity_id===id&&!en.dynamic&&en.kind!=='goal_zone'))
      .map(id=>({entity_id:id,role:'hazard'}))
  }
  await request('edit',{edits})
}

// Drag & Drop 3D / .aiworld onto viewport
const viewEl=$('view')
viewEl.addEventListener('dragover',e=>{e.preventDefault();$('dropOverlay').hidden=false})
viewEl.addEventListener('dragleave',e=>{if(!viewEl.contains(e.relatedTarget))$('dropOverlay').hidden=true})
viewEl.addEventListener('drop',async e=>{
  e.preventDefault()
  $('dropOverlay').hidden=true
  fileMode='scene'
  await importFiles(e.dataTransfer?.files)
})

function handleStarterChange(){
  const val=$('starter').value
  $('promptStatus').hidden=true
  if(val==='glb_tabletop_room')return loadBundledGlb('/examples/Tabletop-room.glb','Tabletop-room.glb')
  if(val==='glb_tabletop_alt')return loadBundledGlb('/examples/Tabletop-room-alt.glb','Tabletop-room-alt.glb')
  return request('start',{scene_id:val})
}

$('starter').onchange=handleStarterChange
$('reset').onclick=handleStarterChange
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
$('colBtn').onclick=e=>e.target.setAttribute('aria-pressed',String(view.toggleColliders()))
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
  const act=actor()
  const curMass=act?.properties?.mass_kg?.value??1.0
  const curFric=state.world.global_properties?.floor_friction?.value??0.21
  const edits={
    goal_xz:[+$('gx').value,+$('gz').value],
    label:'Manual scene edit',
  }
  if(Math.abs(+$('mass').value-curMass)>1e-6){
    edits.mass_kg=+$('mass').value
    const ga=importedGlb?.parts?.find(p=>p.role==='actor')
    if(ga)ga.mass=+$('mass').value
  }
  if(Math.abs(+$('fric').value-curFric)>1e-6)edits.floor_friction=+$('fric').value
  const oid=$('obsSelect').value
  const obsObj=obstacles().find(x=>x.entity_id===oid)
  if(obsObj&&$('ox').value!==''&&$('oz').value!==''){
    if(Math.abs(+$('ox').value-obsObj.pose[0])>1e-3||Math.abs(+$('oz').value-obsObj.pose[2])>1e-3){
      edits.move_obstacle={entity_id:oid,pos_xz:[+$('ox').value,+$('oz').value]}
      const gp=importedGlb?.parts?.find(p=>p.id===oid)
      if(gp){gp.pos[0]=+$('ox').value;gp.pos[2]=+$('oz').value}
    }
  }
  request('edit',{edits})
}

$('saveWorld').onclick=()=>state&&downloadJson(state.world,`${state.world.world_id}.aiworld`)
$('exportScene').onclick=()=>state&&downloadJson(state.portable_scene,`${state.world.world_id}-scene.json`)
$('importScene').onclick=()=>{fileMode='scene';$('fileInput').value='';$('fileInput').click()}
$('importTrackBtn').onclick=()=>{fileMode='track';$('fileInput').value='';$('fileInput').click()}
$('fileInput').onchange=async e=>{await importFiles(e.target.files)}

request('start',{scene_id:'corridor_split',anomaly:'rough_patch'})
