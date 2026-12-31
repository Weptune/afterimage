import {workspaceView} from './workspace-view.js'
import {ext} from './import.js'
import {
  MODEL_FORMATS,
  extractGlbToWorkspaceImport,
  buildSceneFromImportedGlb,
  addStandardTestActor,
  isPartValidActorSize,
  parseWorkspaceObjective,
} from './glb-bridge.js'
import {
  calibrateTablePlane,
  calibrationReceiptPayload,
  computePrefixSliceBounds,
  decodeLocalVideo,
  trackPrefixBlind,
  trackAndProjectVideo,
  auditVideoCompatibility,
  buildFlatTableSceneFromVideo,
  drawVideoOverlay,
} from './workspace-video.js'

const $=id=>document.getElementById(id)
const sessionId='tab_'+(crypto?.randomUUID?.()||Math.random().toString(36).slice(2,12))
const history=[]
let state=null,selected=null,previous=null,importedGlb=null,pendingGlb=null,lastVerifyByAction={},lastComparison=null,busy=false,raf=null,probing=false,fileMode='scene',addBlockMode=false,lastClickMs=null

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

const actor=()=>state?.world?.entities?.find(e=>e.dynamic)
const obstacles=()=>state?.world?.entities?.filter(e=>!e.dynamic&&e.kind!=='goal_zone'&&e.kind!=='hazard_zone')||[]

function invalidateComparison(){
  lastComparison=null
  const panel=$('compareAllPanel')
  if(panel){panel.hidden=true;panel.replaceChildren()}
}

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

function predicateShortLabel(pred){
  if(pred==='center_inside_box')return 'CENTER IN BOX'
  if(pred==='footprint_inside_box')return 'FULL FOOTPRINT'
  if(pred==='contain_in_vessel')return 'VESSEL CONTAINMENT (DECLINED)'
  return 'CENTER PROXIMITY'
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
  const approxFootNote=(r.predicate==='footprint_inside_box'&&r.footprint_exact===false)?' · approx footprint (orientation unpredicted — verify in Rapier)':''
  const overhangNote=r.predicate==='footprint_inside_box'&&r.overhang_m>0?` · overhang ${dist(r.overhang_m)}`:''
  const failTag=r.floor_exit
    ?'Left floor slab'
    :r.hazard
      ?'Hazard hit'
      :r.obstacle
        ?'Obstacle hit'
        :r.predicate==='contain_in_vessel'
          ?'Vessel containment declined'
          :r.pred_pass
            ?'Predicted PASS'
            :'Outside target'
  $('selection').textContent=probe
    ?'Observed probe trajectory'
    :`${r.id} · ${failTag} · ${dist(r.dist_m)} from target${overhangNote}${approxFootNote}${r.wall_hit?' · wall rebound (permitted)':''}`
  $('selection').className=probe?'':r.pred_pass?'pass':'fail'
  $('routeInfo').textContent=probe
    ?`Recorded observation · ${(horizonMs()/1000).toFixed(1)} s`
    :`Launch vx/vz: ${r.action[0]} / ${r.action[2]} m/s · unc ±${Number(r.uncertainty_m||0).toFixed(2)} m · src: ${r.contact_check_source||'native'}${cNote}`
  $('strip').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(!probe&&b.dataset.id===r.id)))
}

function renderSimplifications(list){
  const sb=$('simplificationsBox')
  sb.replaceChildren()
  if(!list||!list.length){sb.hidden=true;return}
  sb.hidden=false
  const h=document.createElement('strong')
  h.textContent='Scene simplifications & solver limits'
  const ul=document.createElement('ul')
  for(const item of list){
    const li=document.createElement('li')
    li.textContent=item
    ul.append(li)
  }
  sb.append(h,ul)
}

function renderActorSetupMode(imp){
  $('sceneTitle').textContent=imp.title
  $('branchBadge').textContent='IMPORT PREVIEW · SELECT ACTOR'
  $('kindBadge').textContent=`IMPORTED ${imp.format.toUpperCase()}`
  $('countBadge').textContent='PENDING ACTOR'
  $('predicateBadge').textContent='PRE-SIM SETUP'
  $('predicateBadge').className='warn'
  $('nativeBadge').textContent='SELECT ACTOR FIRST'
  $('nativeBadge').className='warn'
  $('supportBadge').textContent='AWAITING ACTOR'
  $('supportBadge').className='warn'
  $('verifyBtn').disabled=true
  $('compareAllBtn').disabled=true
  $('verdict').replaceChildren();$('verdict').className=''
  $('comparisonCard').hidden=true
  $('supportBox').hidden=true
  $('nativeBlockBox').hidden=true
  $('clearedNotice').hidden=true
  $('predicateInfo').textContent='Select an actor or place a standard test actor before simulating.'
  $('predicateInfo').className='predicate-bar warn'
  $('selection').textContent='Awaiting actor selection'
  $('selection').className=''
  $('strip').replaceChildren()
  $('contenders').replaceChildren()
  $('passCount').textContent='0 predicted passes'
  const aside=document.querySelector('aside')
  if(aside)aside.scrollTop=0

  const box=$('actorSetupBox')
  box.hidden=false
  box.replaceChildren()
  const hdr=document.createElement('strong')
  hdr.textContent='Actor selection required before simulating'
  const p=document.createElement('div')
  p.textContent=imp.actorSelectionReason||'Select a valid movable part (<= 5.0 m) below or place a standard test actor on the floor.'
  const btn=document.createElement('button')
  btn.type='button';btn.id='placeTestActorSetupBtn';btn.className='solid full'
  btn.textContent='+ Place standard test actor (0.36 m box, 1.0 kg) & simulate'
  btn.onclick=async()=>{
    addStandardTestActor(imp)
    pendingGlb=null
    importedGlb=imp
    box.hidden=true
    const payload=buildSceneFromImportedGlb(imp,{anomaly:'none'})
    await request('import_scene',{data:payload,anomaly:'none',keepGlb:true})
  }
  box.append(hdr,p,btn)
  renderSimplifications(imp.simplifications)
  renderInspector(imp)
  view.previewGlb(imp)
}

function renderInspector(glbOverride=null){
  const box=$('objectInspector')
  box.replaceChildren()
  const glb=glbOverride||importedGlb
  $('addTestActorBtn').hidden=!glb
  $('upAxisSelect').hidden=!glb?.sourceFiles
  if(glb?.sourceFiles)$('upAxisSelect').value=glb.upAxis||'y'
  if(glb){
    $('importMeta').textContent=`${glb.sourceFileName} · ${glb.parts.length} parts (${glb.unitFrom})`
    for(const p of glb.parts){
      const row=document.createElement('div')
      row.className='insp-row'
      const nm=document.createElement('span')
      nm.className='iname';nm.title=`${p.rawName} (${p.size.join(' x ')} m)`;nm.textContent=p.name
      const meta=document.createElement('span')
      meta.className='imeta'
      const validAct=isPartValidActorSize(p)
      meta.textContent=p.role==='floor'
        ?'floor'
        :p.role==='excluded'
          ?'visual only (excluded)'
          :`${p.kind} · ${p.mass} kg${p.isUserAdded?' (added)':' (assumed)'}${!validAct?' · >5m':''}`
      const sel=document.createElement('select')
      sel.setAttribute('aria-label',`Role for ${p.name}`)
      for(const [val,lbl] of [['actor','Actor'],['goal','Target'],['obstacle','Obstacle'],['wall','Wall'],['hazard','Avoid'],['excluded','Exclude (vis)'],['floor','Floor']]){
        const opt=new Option(lbl,val)
        if(val==='actor'&&!validAct)opt.disabled=true
        sel.append(opt)
      }
      sel.value=p.role
      sel.onchange=async()=>{
        const next=sel.value
        if(next==='actor'){
          if(!isPartValidActorSize(p)){
            warn(`'${p.name}' exceeds 5.0 m simulator actor limit. Pick a smaller part or place a standard test actor.`)
            sel.value=p.role
            return
          }
          for(const q of glb.parts)if(q.role==='actor')q.role='obstacle'
          p.role='actor'
          glb.needsActorSelection=false
          pendingGlb=null
          importedGlb=glb
          $('actorSetupBox').hidden=true
          const scenePayload=buildSceneFromImportedGlb(glb,{anomaly:$('anomaly').value})
          await request('import_scene',{data:scenePayload,anomaly:$('anomaly').value,keepGlb:true})
          return
        }
        if(next==='goal'){
          for(const q of glb.parts)if(q.role==='goal')q.role='obstacle'
          p.role='goal'
          if(pendingGlb){renderActorSetupMode(glb);return}
          // Goal-only update on existing world preserves learned observations when possible!
          await request('edit',{edits:{
            goal_xz:[p.pos[0],p.pos[2]],
            goal_radius_m:Number(Math.max(0.08,Math.max(p.size[0],p.size[2])*0.5).toFixed(4)),
            goal_half_extents_xz:[Number(Math.max(0.08,p.size[0]*0.5).toFixed(4)),Number(Math.max(0.08,p.size[2]*0.5).toFixed(4))],
            goal_is_vessel:Boolean(p.isVessel),
            goal_predicate:p.isVessel?'contain_in_vessel':'center_near',
            goal_label:p.name,
            label:`Target -> ${p.name}`,
          }})
          return
        }
        p.role=next
        if(pendingGlb){renderActorSetupMode(glb);return}
        if(state&&state.world.entities.some(en=>en.entity_id===p.id&&!en.dynamic&&en.kind!=='goal_zone')&&(next==='obstacle'||next==='wall'||next==='hazard')){
          await request('edit',{edits:{set_entity_role:{entity_id:p.id,role:next},label:`Set ${p.name} -> ${next}`}})
        }else{
          const scenePayload=buildSceneFromImportedGlb(glb,{anomaly:$('anomaly').value})
          await request('import_scene',{data:scenePayload,anomaly:$('anomaly').value,keepGlb:true})
        }
      }
      row.append(nm,meta,sel)
      box.append(row)
    }
    return
  }
  if(!state)return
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

function renderComparisonPanel(){
  const panel=$('compareAllPanel')
  panel.replaceChildren()
  if(!lastComparison||!state||lastComparison.bound_digest!==state.bound_digest){
    panel.hidden=true
    return
  }
  panel.hidden=false
  const hdr=document.createElement('div')
  hdr.className='cmp-head'
  hdr.textContent=`3-Planner Verification (${lastComparison.anomaly} · ${lastComparison.observation_count} obs · ${lastComparison.unique_actions_replayed.length} unique action${lastComparison.unique_actions_replayed.length===1?'':'s'})`
  panel.append(hdr)
  if(lastComparison.verification_blocked){
    const blk=document.createElement('div')
    blk.className='cmp-sub'
    blk.textContent='Verification blocked: '+(lastComparison.block_reasons||[]).join(' ')
    panel.append(blk)
  }
  const labels={nominal:'Nominal Rapier',analytical:'Analytical spatial',neural_v6:'Neural v6 (0.47M)'}
  for(const row of lastComparison.comparisons){
    const isAbstained=Boolean(row.abstained||row.verdict_summary==='ABSTAINED')
    const isPass=!isAbstained&&(row.verdict_summary==='PASS'||row.verdict_summary==='TIE_PASS')
    const isWarn=isAbstained||row.verdict_summary==='BLOCKED'||row.verdict_summary==='RATE_SENSITIVE'
    const div=document.createElement('div')
    div.className='cmp-row '+(isPass?'pass':isWarn?'warn':'fail')
    const head=document.createElement('div')
    head.className='cmp-head'
    const left=document.createElement('span')
    const tieTxt=(!isAbstained&&row.tied_with?.length)?` (tied w/ ${row.tied_with.join(', ')})`:''
    left.textContent=`${labels[row.backend]||row.backend} · ${isAbstained?'fallback '+row.action_id:row.action_id}${tieTxt}`
    const badge=document.createElement('span')
    badge.className='cmp-badge '+(isAbstained?'abstain':isPass?'pass':isWarn?'':'fail')
    badge.textContent=isAbstained?'ABSTAINED (fallback only)':row.verdict_summary.replace('_',' ')
    head.append(left,badge)

    const predLine=document.createElement('div')
    predLine.className='cmp-sub'
    predLine.textContent=isAbstained
      ?`Model did not produce a neural prediction (abstained); nominal fallback ${row.action_id} pred ${dist(row.predicted.dist_m)}.`
      :`Predicted: ${dist(row.predicted.dist_m)} · ${row.predicted.pred_pass?'pred PASS':'pred FAIL'}${row.predicted.obstacle?' · obs':''}${row.predicted.hazard?' · haz':''}${row.predicted.floor_exit?' · floor exit':''}`
    div.append(head,predLine)

    if(row.measured){
      const r120=row.measured.rates[0],r240=row.measured.rates[1]
      const measLine=document.createElement('div')
      measLine.className='cmp-sub'
      const flags=[]
      if(r120.obstacle||r240.obstacle)flags.push('OBSTACLE')
      if(r120.hazard||r240.hazard)flags.push('HAZARD')
      if(r120.floor_exit||r240.floor_exit)flags.push('FLOOR EXIT')
      if(r120.overhang_m>0||r240.overhang_m>0)flags.push(`overhang ${dist(Math.max(r120.overhang_m,r240.overhang_m))}`)
      const prefix=isAbstained?'Fallback nominal Rapier: ':'Measured Rapier: '
      measLine.textContent=`${prefix}120 Hz ${dist(r120.distance_m)} (${r120.passed?'PASS':'FAIL'}) · 240 Hz ${dist(r240.distance_m)} (${r240.passed?'PASS':'FAIL'})${flags.length?' · '+flags.join(', '):''}`
      div.append(measLine)
    }
    if(row.abstained&&row.abstention_reason){
      const absLine=document.createElement('div')
      absLine.className='cmp-sub'
      absLine.textContent=`Reason: ${row.abstention_reason}`
      div.append(absLine)
    }
    panel.append(div)
  }
}

function render(){
  const {world,routes,goal,native_support:ns,support,backend_meta:bm,telemetry:tel,contenders,evidence_summary:ev,inference,observed,changes,evidence_cleared_notice:clr,simplifications}=state
  const act=actor()
  $('actorSetupBox').hidden=true
  $('sceneTitle').textContent=world.title
  $('branchBadge').textContent=`${world.active_branch_id.toUpperCase()} · ${world.revision.slice(4,12).toUpperCase()}`
  $('kindBadge').textContent=importedGlb?`IMPORTED ${importedGlb.format.toUpperCase()}`:world.domain.toUpperCase().replace('_',' ')
  $('countBadge').textContent=`${routes.length} FUTURES`

  const pred=goal?.predicate||'center_near'
  $('predicateBadge').textContent=predicateShortLabel(pred)
  $('predicateBadge').className=pred==='contain_in_vessel'?'warn':'ok'
  $('predicateInfo').textContent=goal?.predicate_description||''
  $('predicateInfo').className='predicate-bar'+(pred==='contain_in_vessel'?' warn':'')
  if($('goalPredicate')&&pred!=='contain_in_vessel'){
    $('goalPredicate').value=pred
  }

  const nativeOk=ns?.supported!==false
  const pf=state.preflight||ns?.preflight||null
  $('nativeBadge').textContent=nativeOk
    ?'NATIVE RAPIER READY'
    :ns?.status==='blocked_preflight_overlap'
      ?'PREFLIGHT OVERLAP (BLOCKED)'
      :(ns?.status==='blocked_unsupported_predicate'?'CONTAINMENT DECLINED':'PREVIEW ONLY (VERIFY BLOCKED)')
  $('nativeBadge').className=nativeOk?'ok':'warn'
  $('supportBadge').textContent=(support.supported&&!bm?.abstained)?'v6 IN ENVELOPE':'v6 ABSTAINED'
  $('supportBadge').className=(support.supported&&!bm?.abstained)?'ok':'warn'
  $('compareAllBtn').disabled=false

  // Preflight repair UI when actor overlaps a static solid collider!
  const pfb=$('preflightBox')
  pfb.replaceChildren()
  if(pf&&!pf.ok&&pf.overlapping_entities?.length){
    pfb.hidden=false
    const hdr=document.createElement('strong')
    hdr.textContent='Preflight repair required (actor inside static collider)'
    pfb.append(hdr)
    for(const ov of pf.overlapping_entities){
      const line=document.createElement('div')
      line.textContent=`Actor overlaps '${ov.name}' (${ov.size.join('x')} m) by (${ov.penetration_xz_m.join(', ')}) m.`
      const exBtn=document.createElement('button')
      exBtn.type='button';exBtn.className='solid full';exBtn.dataset.excludeId=ov.entity_id
      exBtn.textContent=`Exclude '${ov.name}' from solids (visual only)`
      exBtn.onclick=async()=>{
        if(importedGlb){
          const gp=importedGlb.parts.find(p=>p.id===ov.entity_id)
          if(gp)gp.role='excluded'
        }
        await request('edit',{edits:{remove_entity:ov.entity_id,label:`Exclude ${ov.name} (visual only)`}})
      }
      pfb.append(line,exBtn)
    }
    if(importedGlb?.sourceFiles){
      const flipBtn=document.createElement('button')
      flipBtn.type='button';flipBtn.className='full';flipBtn.id='flipUpAxisBtn'
      flipBtn.textContent=importedGlb.upAxis==='z'?'Switch to Y-up orientation':'Try Z-up → Y-up orientation'
      flipBtn.onclick=()=>reextractImportedGlb(importedGlb.upAxis==='z'?'y':'z')
      pfb.append(flipBtn)
    }
  }else{
    pfb.hidden=true
  }

  // Conspicuous retained-solids / empty-physics summary!
  const ssum=$('solidsSummary')
  if(pf){
    ssum.hidden=false
    const mods=pf.manual_changes?.length?` · ${pf.manual_changes.length} manual edit${pf.manual_changes.length===1?'':'s'}`:''
    if(pf.empty_physics_scene){
      ssum.className='solids-summary empty-warn'
      ssum.textContent=`EMPTY PHYSICS SCENE · 0 solid obstacles retained (${pf.omitted_shells_count} shell${pf.omitted_shells_count===1?'':'s'} omitted) · 0 hazards — open flat surface only${mods}`
    }else{
      ssum.className='solids-summary'
      ssum.textContent=`Physics solids: ${pf.retained_solids_count} retained${pf.omitted_shells_count?` (${pf.omitted_shells_count} shell${pf.omitted_shells_count===1?'':'s'} excluded)`:''} · ${pf.hazards_count} hazard${pf.hazards_count===1?'':'s'}${mods}`
    }
  }else{
    ssum.hidden=true
  }

  const nb=$('nativeBlockBox')
  nb.replaceChildren()
  if(!nativeOk){
    nb.hidden=false
    const msg=document.createElement('div')
    msg.textContent='Native verification blocked: '+(ns.reasons||[]).join(' ')+' '+(ns.preview_note||'')
    nb.append(msg)
    if(ns.can_accept_proximity){
      const acceptBtn=document.createElement('button')
      acceptBtn.type='button';acceptBtn.id='acceptProximityBtn';acceptBtn.className='solid full'
      acceptBtn.textContent=`Accept proximity objective instead (center within ${Number(goal.radius_m).toFixed(3)} m — NOT containment)`
      acceptBtn.onclick=()=>request('edit',{edits:{accept_proximity_override:true,label:'Accept center proximity (not vessel containment)'}})
      nb.append(acceptBtn)
    }
    $('verifyBtn').textContent=ns.can_accept_proximity?'Containment declined (accept proximity to verify)':'Verification blocked (unsupported physics)'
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
  }else if(bm.backend==='neural_v6'&&bm.abstained&&bm.abstention_reason){
    sb.hidden=false
    sb.className='callout'
    sb.textContent='Neural v6 abstained: '+bm.abstention_reason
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
  renderComparisonPanel()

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
    ?`Observed ${dist(inference.end_error_m)} discrepancy from nominal. ${changes?.newly_invalidated_ids?.length||0} routes invalidated, ${changes?.newly_rescued_ids?.length||0} rescued. Observations persist across target moves & prompts.`
    :used.length
      ?'Using stored observations to revise all 128 futures. Move the target or re-prompt to rescore instantly with 0 simulator & 0 neural calls.'
      :'Drag in a .glb file or use a scene above, test an action in Rapier, then learn from discrepancies to revise all 128 futures.'

  const ck=bm.checkpoint_sha256&&bm.checkpoint_sha256!=='NONE'?` · ckpt ${bm.checkpoint_sha256.slice(0,8)}`:''
  $('modelBadge').textContent=`${bm.backend} (${bm.status||'ready'}${ck} · model ${bm.revision_ms_this_request??bm.revision_ms} ms)`

  if(state.anomaly&&$('anomaly').value!==state.anomaly)$('anomaly').value=state.anomaly
  $('gx').value=state.goal.target_xz[0]
  $('gz').value=state.goal.target_xz[1]
  $('ax').value=act?Number(act.pose[0]).toFixed(3):0
  $('az').value=act?Number(act.pose[2]).toFixed(3):0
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
  renderSimplifications(simplifications)
  renderInspector()

  $('strip').replaceChildren()
  $('pick').replaceChildren()
  for(const [i,r] of routes.entries()){
    $('pick').append(new Option(`${r.id} · ${dist(r.dist_m)}${r.pred_pass?' ✓':r.floor_exit?' ↓':r.obstacle?' ×':''}`,r.id))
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
    if((op==='start'||op==='import_scene')&&!keepGlb){importedGlb=null;pendingGlb=null}
    const payload={
      op,
      backend:$('backend').value,
      ...((op==='import_scene'||op==='start')&&apiExtra.anomaly===undefined?{}:{anomaly:apiExtra.anomaly??$('anomaly').value}),
      ...(state&&op!=='start'&&op!=='import_scene'?{world:state.world}:{}),
      ...apiExtra,
    }
    const data=await callApi(payload)
    lastClickMs=performance.now()-tClick
    invalidateComparison()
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
    return true
  }catch(err){
    warn(err.message||String(err))
    return false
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
    $('promptStatus').hidden=true
    $('promptResolveBox').hidden=true
    $('promptInput').value=''
    invalidateComparison()
    try{
      const imp=await extractGlbToWorkspaceImport(list)
      if(imp.needsActorSelection){
        pendingGlb=imp
        importedGlb=imp
        state=null
        $('loading').hidden=true
        $('loading').textContent='Simulating 128 futures…'
        renderActorSetupMode(imp)
        return
      }
      pendingGlb=null
      importedGlb=imp
      const scenePayload=buildSceneFromImportedGlb(imp,{anomaly:'none'})
      $('loading').textContent='Simulating 128 futures…'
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
    $('promptResolveBox').hidden=true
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
      title.textContent=`${selected.id} · VERIFICATION BLOCKED (${data.status==='blocked_unsupported_predicate'?'containment declined':'unsupported physics'})`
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
    title.textContent=`${selected.id} · ${predicateShortLabel(data.goal_predicate)} · Rapier ${data.anomaly} · ${data.verified_pass?'VERIFIED PASS':data.rate_agreed?'VERIFIED FAIL':'RATE SENSITIVE'} (${clickMs} ms · ${data.telemetry?.sim_calls??2} checks)`
    v.append(title)
    for(const r of data.rates){
      const line=document.createElement('div')
      const ovTxt=r.predicate==='footprint_inside_box'&&r.overhang_m>0?` · OVERHANG ${dist(r.overhang_m)}`:''
      line.textContent=`${r.hz} Hz · ${dist(r.distance_m)}${ovTxt}${r.floor_exit?' · FLOOR EXIT':''}${r.hazard?' · HAZARD HIT':''}${r.obstacle?' · OBSTACLE HIT':''}${r.wall_hit?' · wall rebound (permitted)':''}`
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

async function compareAllPlanners(){
  if(busy||!state)return
  busy=true
  $('loading').textContent='Replaying all 3 planners at 120 & 240 Hz…'
  $('loading').hidden=false
  $('error').hidden=true
  try{
    const data=await callApi({
      op:'compare_planners',
      world:state.world,
      backend:state.backend,
      anomaly:state.anomaly,
      reference:true,
    })
    lastComparison=data
    renderComparisonPanel()
  }catch(err){
    warn(err.message||String(err))
  }finally{
    busy=false
    $('loading').hidden=true
    $('loading').textContent='Simulating 128 futures…'
  }
}

function downloadJson(obj,filename){
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}))
  a.download=filename
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1500)
}

// State-preserving Natural-Language Objective Submission (NEVER resets learned observations!)
$('promptForm').onsubmit=async e=>{
  e.preventDefault()
  if(!state||busy)return
  const rb=$('promptResolveBox')
  rb.hidden=true
  rb.replaceChildren()

  const parsed=parseWorkspaceObjective($('promptInput').value,state.world,importedGlb)
  if(!parsed.ok){
    rb.hidden=false
    const hdr=document.createElement('strong')
    hdr.textContent='Objective paused — unresolved or ambiguous reference'
    const msg=document.createElement('div')
    msg.textContent=parsed.error
    rb.append(hdr,msg)
    $('promptStatus').hidden=true
    return
  }

  // Check whether actor actually changed relative to current active actor
  const curActor=actor()
  const glbCurActor=importedGlb?.parts?.find(p=>p.role==='actor')
  const actorChanged=Boolean(
    parsed.actorId &&
    parsed.actorId!==curActor?.entity_id &&
    parsed.actorId!==glbCurActor?.id &&
    parsed.actorPart?.name?.toLowerCase()!==curActor?.name?.toLowerCase()
  )

  // Only rebuild scene via import_scene if user explicitly switched to a DIFFERENT dynamic actor!
  if(importedGlb&&actorChanged){
    const targetAct=importedGlb.parts.find(p=>p.id===parsed.actorId)
    if(targetAct&&!isPartValidActorSize(targetAct)){
      rb.hidden=false
      rb.textContent=`Cannot switch actor to '${targetAct.name}': dimensions exceed 5.0 m simulator limit.`
      return
    }
    for(const p of importedGlb.parts)if(p.role==='actor')p.role='obstacle'
    if(targetAct)targetAct.role='actor'
    if(parsed.goalPart){
      for(const p of importedGlb.parts)if(p.role==='goal')p.role='obstacle'
      const gp=importedGlb.parts.find(p=>p.id===parsed.goalPart.id)
      if(gp)gp.role='goal'
    }
    for(const aid of parsed.avoidIds){
      const hp=importedGlb.parts.find(p=>p.id===aid)
      if(hp&&hp.role!=='actor'&&hp.role!=='goal')hp.role='hazard'
    }
    $('promptStatus').hidden=false
    $('promptStatus').textContent='Actor changed — rebuilt scene: '+parsed.summary
    const scenePayload=buildSceneFromImportedGlb(importedGlb,{
      goalXZ:parsed.goalXz||undefined,
      goalRadiusM:parsed.goalRadiusM||undefined,
      goalHalfExtentsXZ:parsed.goalHalfExtentsXZ||undefined,
      goalPredicate:parsed.goalPredicate||undefined,
      isVessel:parsed.isVesselTarget,
      goalLabel:parsed.goalPart?.name,
      anomaly:$('anomaly').value,
    })
    await request('import_scene',{data:scenePayload,anomaly:$('anomaly').value,keepGlb:true})
    return
  }

  // Compute exact incremental edits against current live world (preserving observations, mass, friction, obstacles!)
  const edits={label:'Objective prompt'}
  const curGoal=state.goal
  let goalChanged=false
  let avoidChanged=false

  if(parsed.goalXz){
    const dx=Math.abs(parsed.goalXz[0]-curGoal.target_xz[0])
    const dz=Math.abs(parsed.goalXz[1]-curGoal.target_xz[1])
    if(dx>1e-4||dz>1e-4){edits.goal_xz=parsed.goalXz;goalChanged=true}
  }
  if(parsed.goalRadiusM!=null&&Math.abs(parsed.goalRadiusM-curGoal.radius_m)>1e-4){
    edits.goal_radius_m=parsed.goalRadiusM;goalChanged=true
  }
  if(parsed.goalHalfExtentsXZ&&curGoal.half_extents_xz){
    if(Math.abs(parsed.goalHalfExtentsXZ[0]-curGoal.half_extents_xz[0])>1e-4||Math.abs(parsed.goalHalfExtentsXZ[1]-curGoal.half_extents_xz[1])>1e-4){
      edits.goal_half_extents_xz=parsed.goalHalfExtentsXZ;goalChanged=true
    }
  }
  if(parsed.goalPart&&parsed.goalPart.name!==curGoal.label){
    edits.goal_label=parsed.goalPart.name;goalChanged=true
  }
  if(parsed.goalPart&&Boolean(parsed.isVesselTarget)!==Boolean(curGoal.is_vessel)){
    edits.goal_is_vessel=Boolean(parsed.isVesselTarget);goalChanged=true
  }
  if(parsed.goalPredicate&&parsed.goalPredicate!==curGoal.predicate){
    edits.goal_predicate=parsed.goalPredicate;goalChanged=true
  }

  // Keep importedGlb goal metadata in sync without resetting scene!
  if(importedGlb&&parsed.goalPart){
    for(const p of importedGlb.parts)if(p.role==='goal')p.role='obstacle'
    const gp=importedGlb.parts.find(p=>p.id===parsed.goalPart.id)
    if(gp)gp.role='goal'
  }

  const roleChanges=[]
  for(const aid of parsed.avoidIds){
    const ent=state.world.entities.find(en=>en.entity_id===aid&&!en.dynamic&&en.kind!=='goal_zone')
    if(ent&&ent.kind!=='hazard_zone'){
      roleChanges.push({entity_id:aid,role:'hazard'})
      avoidChanged=true
    }
    if(importedGlb){
      const hp=importedGlb.parts.find(p=>p.id===aid)
      if(hp&&hp.role!=='actor'&&hp.role!=='goal')hp.role='hazard'
    }
  }
  if(roleChanges.length)edits.set_entity_role=roleChanges

  // Unchanged prompt -> EXACT NO-OP (0 server calls, 0 sims, 0 neural calls, all learned evidence retained!)
  if(!goalChanged&&!avoidChanged){
    $('promptStatus').hidden=false
    $('promptStatus').textContent=`Unchanged objective (kept ${state.world.observations.length} obs, 0 sims, 0 neural calls): ${parsed.summary}`
    return
  }

  $('promptStatus').hidden=false
  $('promptStatus').textContent='Updated objective (preserved learned state): '+parsed.summary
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
  $('promptResolveBox').hidden=true
  $('promptInput').value=''
  if(val==='glb_tabletop_room')return loadBundledGlb('/examples/Tabletop-room.glb','Tabletop-room.glb')
  if(val==='glb_tabletop_alt')return loadBundledGlb('/examples/Tabletop-room-alt.glb','Tabletop-room-alt.glb')
  if(val==='rotated_workshop_cwneg')return request('start',{scene_id:'rotated_workshop',anomaly:'crosswind_neg'})
  return request('start',{scene_id:val})
}

async function reextractImportedGlb(upAxis){
  const glb=pendingGlb||importedGlb
  if(!glb?.sourceFiles||busy)return
  $('loading').textContent=`Re-orienting ${glb.sourceFileName} (${upAxis.toUpperCase()}-up)…`
  $('loading').hidden=false
  $('error').hidden=true
  invalidateComparison()
  try{
    const imp=await extractGlbToWorkspaceImport(glb.sourceFiles,{upAxis})
    if(imp.needsActorSelection){
      pendingGlb=imp
      importedGlb=imp
      state=null
      $('loading').hidden=true
      $('loading').textContent='Simulating 128 futures…'
      renderActorSetupMode(imp)
      return
    }
    pendingGlb=null
    importedGlb=imp
    const payload=buildSceneFromImportedGlb(imp,{anomaly:$('anomaly').value||'none'})
    $('loading').textContent='Simulating 128 futures…'
    await request('import_scene',{data:payload,anomaly:$('anomaly').value||'none',keepGlb:true})
  }catch(err){
    $('loading').hidden=true
    $('loading').textContent='Simulating 128 futures…'
    warn('Re-orient failed: '+(err.message||String(err)))
  }
}

$('upAxisSelect').onchange=e=>reextractImportedGlb(e.target.value)

$('addTestActorBtn').onclick=async()=>{
  const glb=pendingGlb||importedGlb
  if(!glb||busy)return
  addStandardTestActor(glb)
  pendingGlb=null
  importedGlb=glb
  $('actorSetupBox').hidden=true
  const payload=buildSceneFromImportedGlb(glb,{anomaly:$('anomaly').value||'none'})
  await request('import_scene',{data:payload,anomaly:$('anomaly').value||'none',keepGlb:true})
}

$('starter').onchange=handleStarterChange
$('reset').onclick=handleStarterChange
$('backend').onchange=()=>request('replan')
$('anomaly').onchange=()=>request('replan')
$('verifyBtn').onclick=verifySelected
$('compareAllBtn').onclick=compareAllPlanners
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
  invalidateComparison()
  previous=state
  state=history.pop()
  render()
}
$('editor').onsubmit=e=>{
  e.preventDefault()
  if(!state)return
  const act=actor()
  const curMass=act?.properties?.mass_kg?.value??1.0
  const curFric=state.world.global_properties?.floor_friction?.value??0.21
  const edits={
    goal_xz:[+$('gx').value,+$('gz').value],
    label:'Manual scene edit',
  }
  if(act&&(Math.abs(+$('ax').value-act.pose[0])>1e-3||Math.abs(+$('az').value-act.pose[2])>1e-3)){
    edits.move_actor=[+$('ax').value,+$('az').value]
    const ga=importedGlb?.parts?.find(p=>p.role==='actor')
    if(ga){ga.pos[0]=+$('ax').value;ga.pos[2]=+$('az').value}
  }
  const selPred=$('goalPredicate').value
  if(selPred&&selPred!==state.goal?.predicate&&state.goal?.predicate!=='contain_in_vessel'){
    edits.goal_predicate=selPred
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

// ---------------------------------------------------------------------------
// Fixed-Camera Tabletop Video Observation Modal (Local-Only Browser Pipeline)
// ---------------------------------------------------------------------------
const vidState={
  mode:'corner',
  decoded1:null,
  decoded2:null,
  activeClip:1,
  cornersPx:[],
  checkMarkPx:null,
  seed1:null,
  seed2:null,
  releaseIdx1:0,
  releaseIdx2:0,
  calib1:null,
  tracked1:null,
  scene1:null,
  sourceKind1:null,
  settingsSig1:null,
  clip1NominalPath3D:null,
  frozen:null,
  prefix2:null,
  tracked2:null,
  clip2OverlayPaths:[],
  lastClip2Commit:null,
  lastClip2Score:null,
  clip2PreviewedBeforeCommit:false,
  revealDone:false,
  playRaf:null,
  busy:false,
}

const VID_SETUP_INPUT_IDS=['vidW','vidD','vidAxis','vidForwardAxis','vidCheckX','vidCheckZ','vidShape','vidMass','vidSx','vidSy','vidSz','vidFric','vidHorizon','vidSourceKind','vidVx1','vidVz1']
function vidSettingsSignature(){
  return JSON.stringify(VID_SETUP_INPUT_IDS.map(id=>$(id)?.value??''))
}
function vidInvalidateStaleSetup(reason='Setup changed — re-run Step 1 & Step 2 to update calibration and frozen evidence.'){
  if(!vidState.tracked1&&!vidState.frozen&&!vidState.lastClip2Commit)return
  vidStopPlay()
  vidState.calib1=null
  vidState.tracked1=null
  vidState.scene1=null
  vidState.sourceKind1=null
  vidState.settingsSig1=null
  vidState.clip1NominalPath3D=null
  vidState.frozen=null
  vidState.prefix2=null
  vidState.tracked2=null
  vidState.lastClip2Commit=null
  vidState.lastClip2Score=null
  vidState.clip2OverlayPaths=[]
  vidState.clip2PreviewedBeforeCommit=false
  $('vidSetupDetails').open=true
  $('vidClip1Summary').hidden=true
  $('vidClip2FrozenBox').hidden=true
  $('vidClip2Results').hidden=true
  $('vidClip2Input').disabled=true
  $('vidVx2').disabled=true
  $('vidVz2').disabled=true
  $('vidFrozenBanner').textContent=reason
  vidUpdateCornerButton()
}
for(const id of VID_SETUP_INPUT_IDS){
  $(id).addEventListener('change',()=>vidInvalidateStaleSetup())
}

function vidClip2ScrubLimit(){
  if(!vidState.decoded2)return 0
  const maxAll=Math.max(0,vidState.decoded2.frames.length-1)
  if($('vidBlindMode').checked&&!vidState.lastClip2Commit){
    const {cutoffIdx}=computePrefixSliceBounds(vidState.decoded2.timestamps,vidState.releaseIdx2)
    return Math.min(maxAll,cutoffIdx)
  }
  return maxAll
}

function vidStopPlay(){
  if(vidState.playRaf){cancelAnimationFrame(vidState.playRaf);vidState.playRaf=null}
}

function vidShowError(msg){
  const el=$('vidError')
  if(!msg){el.hidden=true;el.textContent='';return}
  el.hidden=false
  el.textContent=msg
}

function vidReadActorSpec(){
  return {
    name:'Tracked Object',
    kind:$('vidShape').value||'Box',
    size:[+$('vidSx').value,+$('vidSy').value,+$('vidSz').value],
    mass:+$('vidMass').value,
    floorFriction:+$('vidFric').value,
  }
}

function vidReadOptionalVel(vxId,vzId){
  const vxS=$(vxId).value.trim(),vzS=$(vzId).value.trim()
  if(vxS===''&&vzS==='')return null
  const vx=Number(vxS),vz=Number(vzS)
  if(!Number.isFinite(vx)||!Number.isFinite(vz))throw Error('Optional launch velocity vx and vz must both be finite numbers (or both blank).')
  return [vx,vz]
}

function vidReadOptionalCheckPoint(){
  if(!vidState.checkMarkPx)return null
  const xS=$('vidCheckX').value.trim(),zS=$('vidCheckZ').value.trim()
  if(xS===''||zS==='')throw Error('5th check mark clicked on canvas — also enter its true physical X and Z coordinates in metres (or click Reset).')
  const wx=Number(xS),wz=Number(zS)
  if(!Number.isFinite(wx)||!Number.isFinite(wz))throw Error('5th check mark X and Z must be finite metres.')
  return {px:vidState.checkMarkPx,worldM:[wx,wz]}
}

function vidUpdateCornerButton(){
  $('vidModeCorner').textContent=`Click 4 corners (${vidState.cornersPx.length}/4)`
  $('vidModeCorner').setAttribute('aria-pressed',String(vidState.mode==='corner'))
  $('vidModeCheck').setAttribute('aria-pressed',String(vidState.mode==='check'))
  $('vidModeCheck').textContent=vidState.checkMarkPx?'5th check (set)':'5th check mark'
  $('vidModeSeed').setAttribute('aria-pressed',String(vidState.mode==='seed'))
  const hasActiveDec=Boolean(vidState.activeClip===2?vidState.decoded2:vidState.decoded1)
  $('vidSetReleaseBtn').disabled=!hasActiveDec||vidState.busy
  $('vidTrack1Btn').disabled=!vidState.decoded1||vidState.cornersPx.length!==4||vidState.busy
  $('vidFreeze1Btn').disabled=!vidState.tracked1||!vidState.calib1||vidState.busy
  $('vidFreeze2Btn').disabled=!vidState.frozen||!vidState.decoded2||vidState.busy
  $('vidPlayReveal2Btn').disabled=!vidState.lastClip2Commit||!vidState.decoded2||vidState.busy
}

function vidRedraw(frameIdx=null,{measuredVisibleCount=null,bannerText=null}={}){
  const dec=vidState.activeClip===2&&vidState.decoded2?vidState.decoded2:vidState.decoded1
  if(!dec)return
  const isC2=vidState.activeClip===2&&vidState.decoded2
  const maxIdx=isC2?vidClip2ScrubLimit():Math.max(0,dec.frames.length-1)
  const idx=frameIdx!=null?frameIdx:(+$('vidScrub').value||0)
  const clamped=Math.max(0,Math.min(maxIdx,idx))
  $('vidScrub').max=maxIdx
  $('vidScrub').value=clamped
  const relIdx=isC2?vidState.releaseIdx2:vidState.releaseIdx1
  if(isC2&&!vidState.lastClip2Commit){
    const {cutoffIdx}=computePrefixSliceBounds(dec.timestamps,vidState.releaseIdx2)
    if(clamped>cutoffIdx)vidState.clip2PreviewedBeforeCommit=true
  }
  const blindLockNote=(isC2&&$('vidBlindMode').checked&&!vidState.lastClip2Commit)?' · BLIND LOCKED':''
  const fpsNote=dec.effectiveFps?` · ~${dec.effectiveFps} fps`:''
  $('vidFrameInfo').textContent=`Clip ${vidState.activeClip} · frame ${clamped+1}/${dec.frames.length} · ${dec.timestamps[clamped].toFixed(2)} s (rel #${relIdx+1}${fpsNote}${blindLockNote})`

  const measuredPx=isC2?vidState.tracked2?.trackedPx:vidState.tracked1?.trackedPx
  const prefixPx=isC2?vidState.prefix2?.prefixPx:null
  const calib=isC2?vidState.frozen?.calib:vidState.calib1
  const modelPaths3D=isC2
    ?vidState.clip2OverlayPaths
    :(vidState.clip1NominalPath3D?[{path:vidState.clip1NominalPath3D,color:'#00a88f',label:'Nominal'}]:[])
  const seed=isC2?vidState.seed2:vidState.seed1
  const autoBanner=bannerText||(isC2&&vidState.lastClip2Commit&&!vidState.tracked2
    ?`PAUSED AT RELEASE (t=${vidState.prefix2.prefixCutoffS.toFixed(2)} s) · BLIND FORECAST FROZEN${vidState.clip2PreviewedBeforeCommit?' (PREVIEWED)':''}`
    :null)
  drawVideoOverlay($('vidCanvas'),dec,clamped,{
    cornersPx:vidState.cornersPx,
    checkMarkPx:vidState.checkMarkPx,
    calib,
    measuredPx,
    measuredVisibleCount,
    prefixPx,
    modelPaths3D,
    seed,
    bannerText:autoBanner,
  })
}

$('observeVideoBtn').onclick=()=>{
  vidShowError('')
  $('videoModal').showModal()
  vidUpdateCornerButton()
  vidRedraw()
}
$('vidCloseBtn').onclick=()=>{vidStopPlay();$('videoModal').close()}
$('vidModeCorner').onclick=()=>{vidStopPlay();vidState.mode='corner';vidState.activeClip=1;vidUpdateCornerButton();vidRedraw()}
$('vidModeCheck').onclick=()=>{vidStopPlay();vidState.mode='check';vidState.activeClip=1;vidUpdateCornerButton();vidRedraw()}
$('vidModeSeed').onclick=()=>{vidStopPlay();vidState.mode='seed';vidUpdateCornerButton()}
$('vidSetReleaseBtn').onclick=()=>{
  const cur=+$('vidScrub').value||0
  if(vidState.activeClip===2&&vidState.decoded2){
    vidState.releaseIdx2=cur
    vidState.prefix2=null
    vidState.lastClip2Commit=null
    vidState.lastClip2Score=null
    vidState.tracked2=null
    vidState.clip2OverlayPaths=[]
    $('vidClip2FrozenBox').hidden=true
    $('vidClip2Results').hidden=true
    $('vidRelease2Info').hidden=false
    $('vidRelease2Info').textContent=`Release frame set to #${cur+1} (t=${vidState.decoded2.timestamps[cur].toFixed(2)} s). Prefix window is fixed 0.25 s from release.`
  }else if(vidState.decoded1){
    vidState.releaseIdx1=cur
  }
  vidUpdateCornerButton()
  vidRedraw(cur)
}
$('vidResetCorners').onclick=()=>{
  vidStopPlay()
  vidState.activeClip=1
  vidState.mode='corner'
  vidState.cornersPx=[]
  vidState.checkMarkPx=null
  vidState.calib1=null
  vidState.tracked1=null
  vidState.clip1NominalPath3D=null
  vidState.frozen=null
  vidState.decoded2=null
  vidState.prefix2=null
  vidState.tracked2=null
  vidState.lastClip2Commit=null
  vidState.lastClip2Score=null
  vidState.clip2OverlayPaths=[]
  vidState.releaseIdx1=0
  vidState.releaseIdx2=0
  $('vidSetupDetails').open=true
  $('vidClip1Summary').hidden=true
  $('vidClip2FrozenBox').hidden=true
  $('vidClip2Results').hidden=true
  $('vidRelease2Info').hidden=true
  $('vidClip2Input').value=''
  $('vidClip2Input').disabled=true
  $('vidVx2').disabled=true
  $('vidVz2').disabled=true
  $('vidFrozenBanner').textContent='Complete Step 1 (calibrate & freeze Clip 1) to unlock blind Clip 2 prediction.'
  vidState.clip2PreviewedBeforeCommit=false
  vidShowError('')
  vidUpdateCornerButton()
  vidRedraw()
}
$('vidBlindMode').onchange=()=>vidRedraw()
$('vidScrub').oninput=e=>{vidStopPlay();vidRedraw(+e.target.value)}

$('vidCanvas').onclick=e=>{
  const dec=vidState.activeClip===2&&vidState.decoded2?vidState.decoded2:vidState.decoded1
  if(!dec||vidState.busy)return
  const rect=$('vidCanvas').getBoundingClientRect()
  const x=((e.clientX-rect.left)/Math.max(1,rect.width))*dec.W
  const y=((e.clientY-rect.top)/Math.max(1,rect.height))*dec.H
  if(vidState.mode==='corner'&&vidState.activeClip===1){
    if(vidState.cornersPx.length>=4)vidState.cornersPx=[]
    vidState.cornersPx.push([x,y])
    vidShowError('')
    vidUpdateCornerButton()
    vidRedraw()
  }else if(vidState.mode==='check'&&vidState.activeClip===1){
    vidState.checkMarkPx=[x,y]
    vidShowError('')
    vidUpdateCornerButton()
    vidRedraw()
  }else if(vidState.mode==='seed'){
    const s={i:+$('vidScrub').value||0,x,y}
    if(vidState.activeClip===2)vidState.seed2=s
    else vidState.seed1=s
    vidRedraw()
  }
}

$('vidClip1Input').onchange=async e=>{
  const file=e.target.files?.[0]
  if(!file)return
  vidStopPlay()
  vidShowError('')
  vidState.busy=true
  vidState.decoded1=null
  vidUpdateCornerButton()
  $('vidFrameInfo').textContent=`Decoding ${file.name} locally…`
  try{
    vidState.decoded1=await decodeLocalVideo(file)
    vidState.activeClip=1
    vidState.seed1=null
    vidState.releaseIdx1=0
    vidState.calib1=null
    vidState.tracked1=null
    vidState.scene1=null
    vidState.clip1NominalPath3D=null
    vidState.frozen=null
    vidState.decoded2=null
    vidState.prefix2=null
    vidState.tracked2=null
    vidState.lastClip2Commit=null
    vidState.lastClip2Score=null
    vidState.clip2OverlayPaths=[]
    $('vidClip1Summary').hidden=true
    $('vidClip2FrozenBox').hidden=true
    $('vidClip2Results').hidden=true
    $('vidRelease2Info').hidden=true
    $('vidClip2Input').value=''
    $('vidClip2Input').disabled=true
    $('vidVx2').disabled=true
    $('vidVz2').disabled=true
    $('vidFrozenBanner').textContent='Apply & freeze Clip 1 first to lock homography & post-observation inference.'
    vidRedraw(0)
  }catch(err){
    vidShowError(err.message||String(err))
  }finally{
    vidState.busy=false
    vidUpdateCornerButton()
  }
}

$('vidTrack1Btn').onclick=async()=>{
  if(!vidState.decoded1||vidState.busy)return
  vidStopPlay()
  vidShowError('')
  vidState.busy=true
  vidUpdateCornerButton()
  const sum=$('vidClip1Summary')
  sum.hidden=true
  sum.replaceChildren()
  try{
    const dec=vidState.decoded1
    const checkPoint=vidReadOptionalCheckPoint()
    const calib=calibrateTablePlane(vidState.cornersPx,{
      widthM:+$('vidW').value,
      depthM:+$('vidD').value,
      axisMap:$('vidAxis').value,
      forwardAxis:$('vidForwardAxis').value||'+x',
      imgW:dec.W,
      imgH:dec.H,
      checkPoint,
    })
    const actorSpec=vidReadActorSpec()
    const overrideVel=vidReadOptionalVel('vidVx1','vidVz1')
    const forecastHorizonS=+$('vidHorizon').value||2.4
    $('vidFrameInfo').textContent='Tracking Clip 1 locally…'
    const tracked=await trackAndProjectVideo(dec,calib,actorSpec,{
      releaseIdx:vidState.releaseIdx1,
      seed:vidState.seed1,
      overrideVel,
    })
    const sourceKind=$('vidSourceKind').value||'recorded_video_homography'
    const scene1=buildFlatTableSceneFromVideo(calib,actorSpec,tracked,{sourceKind,forecastHorizonS})
    const audit=auditVideoCompatibility(calib,actorSpec,tracked,{forecastHorizonS})

    // Preview Nominal Rapier prediction on Clip 1's launch so user sees Measured vs Nominal immediately!
    const pred1=await callApi({
      op:'predict_single_action',
      world:scene1,
      action:tracked.velEst.vel,
      start_pos_xz:tracked.startXZ,
      calibration:calibrationReceiptPayload(calib),
      source_kind:sourceKind,
      anomaly:'none',
    })
    const nomPath=pred1.committed?.predictions?.nominal?.actor_path||null
    const nomEnd=nomPath?.at(-1)
    const measEnd=tracked.actorPath3D.at(-1)
    const endDiff=nomEnd&&measEnd?Math.hypot(measEnd[0]-nomEnd[0],measEnd[2]-nomEnd[2]):null

    vidState.calib1=calib
    vidState.tracked1=tracked
    vidState.scene1=scene1
    vidState.sourceKind1=sourceKind
    vidState.settingsSig1=vidSettingsSignature()
    vidState.clip1NominalPath3D=nomPath
    vidState.activeClip=1

    sum.hidden=false
    const lines=[
      `Surface: ${calib.widthM.toFixed(2)} x ${calib.depthM.toFixed(2)} m · table forward ${calib.forwardAxis} (${calib.tableYawDeg}°) · 4-corner algebraic consistency ${calib.numericalConsistencyPx} px`,
      calib.calibrationStatusLabel,
      `Source frames: ${dec.frames.length} distinct (~${dec.effectiveFps} fps, ${dec.timingSource}, ${dec.duplicateSeeksSkipped} duplicate seeks skipped)`,
      `Tracking: ${(tracked.metrics.trackingConfidence*100).toFixed(0)}% conf · ${tracked.metrics.trackedFrames}/${tracked.metrics.totalActiveFrames} frames · observed ${tracked.metrics.durationS.toFixed(2)} s (horizon ${forecastHorizonS.toFixed(2)} s)`,
      `Launch v0: [${tracked.velEst.vel[0].toFixed(2)}, ${tracked.velEst.vel[2].toFixed(2)}] m/s (${tracked.velEst.speedMps.toFixed(2)} m/s) · ${tracked.velEst.label}`,
      endDiff!=null?`Measured vs. Nominal Clip 1 endpoint delta: ${endDiff.toFixed(3)} m`:null,
      audit.v6Compatible
        ?'Compatibility audit: IN ENVELOPE for frozen v6 (nominal, analytical, & neural_v6 eligible).'
        :'Compatibility audit: FROZEN v6 WILL ABSTAIN (not auto-scaled) — '+audit.issues.join(' '),
      ...audit.warnings.filter(w=>w!==calib.calibrationStatusLabel),
    ].filter(Boolean)
    for(const t of lines){
      const d=document.createElement('div')
      d.textContent=t
      sum.append(d)
    }
    vidRedraw(dec.frames.length-1)
  }catch(err){
    vidState.calib1=null
    vidState.tracked1=null
    vidState.clip1NominalPath3D=null
    vidShowError(err.message||String(err))
  }finally{
    vidState.busy=false
    vidUpdateCornerButton()
  }
}

$('vidFreeze1Btn').onclick=async()=>{
  if(!vidState.tracked1||!vidState.calib1||!vidState.scene1||vidState.busy)return
  if(vidState.settingsSig1&&vidState.settingsSig1!==vidSettingsSignature()){
    vidInvalidateStaleSetup('Setup settings changed after tracking Clip 1 — re-run Step 1 before freezing.')
    return
  }
  vidStopPlay()
  vidShowError('')
  vidState.busy=true
  vidUpdateCornerButton()
  try{
    const sourceKind=vidState.sourceKind1||'unknown'
    const okImp=await request('import_scene',{data:vidState.scene1,anomaly:'none'})
    if(!okImp||!state)throw Error('Failed to import calibrated video tabletop scene.')
    const okObs=await request('observe',{
      anomaly:'none',
      observation:{
        label:`Video Clip 1 (${vidState.decoded1.fileName})`,
        action:vidState.tracked1.velEst.vel,
        actor_path:vidState.tracked1.actorPath3D,
        timestamps:vidState.tracked1.timestamps,
        source_kind:sourceKind,
      },
    })
    if(!okObs||!state)throw Error('Failed to apply Clip 1 observation to workspace.')

    // Freeze ONE consistent settings snapshot + collapse Step 1 setup so the forecast takes center stage!
    vidState.frozen={
      calib:structuredClone(vidState.calib1),
      actorSpec:vidReadActorSpec(),
      worldSnapshot:structuredClone(state.world),
      sourceKind,
      settingsSig:vidState.settingsSig1,
      scenePayload:structuredClone(vidState.scene1),
      emptyBg:vidState.tracked1.emptyScene?new Uint8ClampedArray(vidState.tracked1.emptyScene):null,
    }
    $('vidSetupDetails').open=false
    $('vidClip2Input').disabled=false
    $('vidVx2').disabled=false
    $('vidVz2').disabled=false
    const chkTag=vidState.calib1.physicalCalibrationChecked
      ?`5th-mark spot check ${(vidState.calib1.physicalCheckErrM*100).toFixed(1)} cm`
      :'5th-mark UNCHECKED'
    $('vidFrozenBanner').textContent=`FROZEN after Clip 1 (rev ${state.world.revision.slice(4,12)} · ${state.world.observations.length} obs · table ${vidState.calib1.forwardAxis} · ${chkTag} · ${sourceKind}). Load held-out Clip 2.`
  }catch(err){
    vidShowError(err.message||String(err))
  }finally{
    vidState.busy=false
    vidUpdateCornerButton()
  }
}

$('vidClip2Input').onchange=async e=>{
  const file=e.target.files?.[0]
  if(!file||!vidState.frozen)return
  vidStopPlay()
  vidShowError('')
  vidState.busy=true
  vidState.decoded2=null
  vidUpdateCornerButton()
  $('vidFrameInfo').textContent=`Decoding Clip 2 (${file.name}) locally…`
  try{
    vidState.decoded2=await decodeLocalVideo(file)
    vidState.activeClip=2
    vidState.seed2=null
    vidState.releaseIdx2=0
    vidState.prefix2=null
    vidState.tracked2=null
    vidState.clip2OverlayPaths=[]
    vidState.lastClip2Commit=null
    vidState.lastClip2Score=null
    vidState.clip2PreviewedBeforeCommit=false
    vidState.revealDone=false
    $('vidClip2FrozenBox').hidden=true
    $('vidClip2Results').hidden=true
    $('vidRelease2Info').hidden=false
    $('vidRelease2Info').textContent=`Loaded ${file.name} (${vidState.decoded2.frames.length} distinct source frames, ~${vidState.decoded2.effectiveFps} fps, ${vidState.decoded2.duration.toFixed(2)} s). Click 3a to pause & freeze blind forecast.`
    vidRedraw(0)
  }catch(err){
    vidShowError(err.message||String(err))
  }finally{
    vidState.busy=false
    vidUpdateCornerButton()
  }
}

// STEP 3A: Strictly prefix-only blind forecast — freezes prediction_digest BEFORE any suffix frames are tracked!
$('vidFreeze2Btn').onclick=async()=>{
  if(!vidState.frozen||!vidState.decoded2||vidState.busy)return
  vidStopPlay()
  vidShowError('')
  vidState.busy=true
  vidUpdateCornerButton()
  const fbox=$('vidClip2FrozenBox')
  fbox.hidden=true
  fbox.replaceChildren()
  $('vidClip2Results').hidden=true
  try{
    const {calib,actorSpec,worldSnapshot,sourceKind,emptyBg}=vidState.frozen
    const dec2=vidState.decoded2
    const overrideVel=vidReadOptionalVel('vidVx2','vidVz2')
    $('vidFrameInfo').textContent='Tracking fixed 0.25 s release prefix ONLY (blind to suffix)…'

    // ONLY prefix frames [releaseIdx2 .. cutoffIdx2] enter trackPrefixBlind — ZERO suffix pixels read!
    const prefix2=await trackPrefixBlind(dec2,calib,actorSpec,{
      releaseIdx:vidState.releaseIdx2,
      emptyBg,
      seed:vidState.seed2,
      overrideVel,
    })

    // Freeze & commit nominal, analytical, and neural_v6 forecasts BEFORE suffix tracking or reveal!
    const predResp=await callApi({
      op:'predict_single_action',
      world:worldSnapshot,
      action:prefix2.velEst.vel,
      start_pos_xz:prefix2.startXZ,
      prefix_cutoff_s:prefix2.prefixCutoffS,
      calibration:calibrationReceiptPayload(calib),
      source_kind:sourceKind,
      previewed_before_commit:vidState.clip2PreviewedBeforeCommit,
      anomaly:'none',
    })

    vidState.prefix2=prefix2
    vidState.tracked2=null
    vidState.lastClip2Commit=predResp
    vidState.lastClip2Score=null
    vidState.revealDone=false

    const preds=predResp.committed.predictions
    const clip1Rep=predResp.committed.baseline_clip1_replay
    const natRep=predResp.committed.native_revised_replay
    vidState.clip2OverlayPaths=[
      {
        path:preds.nominal.valid_actor_path||preds.nominal.actor_path,
        color:'#00a88f',
        label:preds.nominal.predicted_fall?'Nominal (fall)':'Nominal',
      },
      {
        path:preds.analytical.physically_valid?preds.analytical.actor_path:(preds.analytical.valid_actor_path||[]),
        color:'#d97706',
        label:'Analytical',
        dashed:true,
        invalidated:!preds.analytical.physically_valid,
        invalidTimeS:preds.analytical.first_invalid_time_s,
      },
      ...(!preds.neural_v6.abstained?[{
        path:preds.neural_v6.physically_valid?preds.neural_v6.actor_path:(preds.neural_v6.valid_actor_path||[]),
        color:'#2563eb',
        label:'Neural v6',
        invalidated:!preds.neural_v6.physically_valid,
        invalidTimeS:preds.neural_v6.first_invalid_time_s,
      }]:[]),
      ...(clip1Rep?[{path:clip1Rep.actor_path,color:'#64748b',label:'Clip 1 replay',dashed:true}]:[]),
      ...(natRep?[{path:natRep.actor_path,color:'#059669',label:'Native replay',dashed:true}]:[]),
    ]
    vidState.activeClip=2
    // Pause directly on the release-prefix cutoff frame with all frozen valid paths drawn on the unseen video!
    vidRedraw(prefix2.cutoffIdx,{measuredVisibleCount:0})

    fbox.hidden=false
    const v6Status=preds.neural_v6.abstained
      ?`Neural v6: ABSTAINED (${preds.neural_v6.abstention_reason||'out of envelope'})`
      :(!preds.neural_v6.physically_valid
        ?`Neural v6: INVALIDATED at t=${preds.neural_v6.first_invalid_time_s} s (${preds.neural_v6.invalidity_code})`
        :'Neural v6: FORECAST COMMITTED (ready for blind reveal)')
    for(const line of [
      `BLIND FORECAST FROZEN · digest ${predResp.prediction_digest.slice(0,12)} (suffix NOT yet tracked${vidState.clip2PreviewedBeforeCommit?' · PREVIEWED BEFORE COMMIT':''})`,
      `Prefix cutoff: frame ${prefix2.cutoffIdx+1}/${dec2.frames.length} (t=${prefix2.prefixCutoffS.toFixed(2)} s, ${prefix2.prefixFrameCount} distinct frames from rel #${prefix2.releaseIdx+1})`,
      `Frozen launch v0: [${prefix2.velEst.vel[0].toFixed(2)}, ${prefix2.velEst.vel[2].toFixed(2)}] m/s · ${prefix2.velEst.label}`,
      v6Status,
      natRep?`Separate native Rapier replay available (+${natRep.extra_sim_calls} sim, ${natRep.replay_ms} ms)`:null,
      'Press 3b. ▶ Play & reveal to watch Clip 2 unfold and score ONLY unseen future samples (t > cutoff).',
    ].filter(Boolean)){
      const d=document.createElement('div');d.textContent=line;fbox.append(d)
    }
    fbox.scrollIntoView({behavior:'instant',block:'nearest'})
  }catch(err){
    vidShowError(err.message||String(err))
  }finally{
    vidState.busy=false
    vidUpdateCornerButton()
  }
}

// STEP 3B: Reveal suffix AFTER forecast is frozen, animate live playback, and score ONLY unseen future samples!
$('vidPlayReveal2Btn').onclick=async()=>{
  if(!vidState.frozen||!vidState.decoded2||!vidState.lastClip2Commit||!vidState.prefix2||vidState.busy)return
  vidStopPlay()
  vidShowError('')
  vidState.busy=true
  vidUpdateCornerButton()
  const box=$('vidClip2Results')
  box.hidden=true
  box.replaceChildren()
  try{
    const {calib,actorSpec,worldSnapshot,sourceKind,emptyBg}=vidState.frozen
    const dec2=vidState.decoded2
    const predResp=vidState.lastClip2Commit
    const prefix2=vidState.prefix2

    $('vidFrameInfo').textContent='Tracking unseen Clip 2 suffix & scoring frozen receipt…'
    const tracked2=await trackAndProjectVideo(dec2,calib,actorSpec,{
      releaseIdx:prefix2.releaseIdx,
      prebuiltPrefix:prefix2,
      emptyBg,
      seed:vidState.seed2,
    })
    vidState.tracked2=tracked2

    const scoreResp=await callApi({
      op:'score_heldout_clip',
      world:worldSnapshot,
      committed:predResp.committed,
      prediction_digest:predResp.prediction_digest,
      calibration:calibrationReceiptPayload(calib),
      measured_path:tracked2.actorPath3D,
      measured_timestamps:tracked2.timestamps,
      source_kind:sourceKind,
    })
    vidState.lastClip2Score=scoreResp

    // Animate Clip 2 playback from the release-prefix cutoff to the end with frozen forecasts overlaid!
    const startF=prefix2.cutoffIdx
    const endF=dec2.frames.length-1
    await new Promise(resolve=>{
      const tAnim0=performance.now()
      const totalAnimMs=Math.min(1200,Math.max(350,(endF-startF)*18))
      const step=now=>{
        const frac=endF<=startF?1:Math.min(1,(now-tAnim0)/totalAnimMs)
        const curF=Math.round(startF+frac*(endF-startF))
        const curRelT=dec2.timestamps[curF]-dec2.timestamps[prefix2.releaseIdx]
        let visCnt=0
        for(let i=0;i<tracked2.timestamps.length;i++)if(tracked2.timestamps[i]<=curRelT+1e-4)visCnt=i+1
        vidRedraw(curF,{
          measuredVisibleCount:visCnt,
          bannerText:frac<1?`REVEALING REALITY · t=${curRelT.toFixed(2)} s (frozen forecast overlaid)`:'REVEAL COMPLETE · SCORED ON UNSEEN FUTURE INTERVAL',
        })
        if(frac<1){
          vidState.playRaf=requestAnimationFrame(step)
        }else{
          vidState.playRaf=null
          resolve()
        }
      }
      vidState.playRaf=requestAnimationFrame(step)
    })
    vidState.revealDone=true

    // Render honest unseen-interval comparison results!
    box.hidden=false
    const scope=document.createElement('div')
    scope.className='vid-scope-tag'+(scoreResp.is_synthetic?'':' real')
    scope.textContent=scoreResp.validation_scope_label+(scoreResp.previewed_before_commit?' · PREVIEWED BEFORE COMMITMENT':'')
    box.append(scope)

    const meta=document.createElement('div')
    meta.className='vid-meta'
    const ivTxt=scoreResp.scored_interval_s
      ?`unseen interval (${scoreResp.scored_interval_s[0].toFixed(2)}..${scoreResp.scored_interval_s[1].toFixed(2)} s, > cutoff ${scoreResp.prefix_cutoff_s.toFixed(2)} s)`
      :`cutoff ${scoreResp.prefix_cutoff_s.toFixed(2)} s`
    meta.textContent=`Receipt ${scoreResp.prediction_digest.slice(0,12)} · ${ivTxt} · Best valid model: ${scoreResp.best_non_abstained_backend||'none'}`
    box.append(meta)

    if(scoreResp.no_future_samples){
      const nf=document.createElement('div')
      nf.className='callout'
      nf.textContent=scoreResp.no_future_samples_note||'No unseen future samples remain after the release prefix cutoff.'
      box.append(nf)
    }else{
      const labels={nominal:'Nominal Rapier',analytical:'Analytical spatial',neural_v6:'Neural v6 (0.47M)'}
      const eligible=scoreResp.scores.filter(s=>!s.abstained&&s.physically_valid!==false&&s.endpoint_err_m!=null)
      const bestErr=eligible.length?Math.min(...eligible.map(s=>s.endpoint_err_m)):null
      const tiedBest=bestErr!=null&&eligible.filter(s=>Math.abs(s.endpoint_err_m-bestErr)<1e-4).length>1
      for(const sc of scoreResp.scores){
        const isInvalid=sc.physically_valid===false
        const isBest=!sc.abstained&&!isInvalid&&sc.endpoint_err_m!=null&&bestErr!=null&&Math.abs(sc.endpoint_err_m-bestErr)<1e-4
        const row=document.createElement('div')
        row.className='cmp-row '+(isInvalid?'fail':sc.abstained?'warn':(isBest?'pass':''))
        const head=document.createElement('div')
        head.className='cmp-head'
        const nm=document.createElement('span')
        nm.textContent=(labels[sc.backend]||sc.backend)+(sc.predicted_fall?' (native fall)':'')
        const badge=document.createElement('span')
        badge.className='cmp-badge '+(isInvalid?'inv':sc.abstained?'abstain':(isBest?'pass':''))
        badge.textContent=isInvalid
          ?`INVALIDATED @ ${Number(sc.first_invalid_time_s||0).toFixed(2)}s`
          :sc.abstained
            ?'ABSTAINED (fallback only)'
            :(isBest?(tiedBest?'TIED LOWEST':'LOWEST VALID'):'EVALUATED')
        head.append(nm,badge)
        const sub=document.createElement('div')
        sub.className='cmp-sub'
        sub.textContent=isInvalid
          ?`Excluded from winner (${sc.invalidity_reason||sc.invalidity_code}) · raw XZ diag err ${sc.raw_endpoint_err_m} m`
          :sc.abstained
            ?`Abstained (${sc.abstention_reason||'out of envelope'}) · nominal fallback end err ${sc.raw_endpoint_err_m} m`
            :`Unseen endpoint err: ${sc.endpoint_err_m} m · Mean path err: ${sc.mean_traj_err_m} m · Max err: ${sc.max_traj_err_m} m (${sc.overlap_s} s, ${sc.overlap_samples} unseen pts)`
        row.append(head,sub)
        box.append(row)
      }

      const c1Rep=scoreResp.baseline_clip1_replay_score
      if(c1Rep){
        const r=document.createElement('div')
        r.className='cmp-row baseline'
        r.innerHTML=`<div class="cmp-head"><span>${c1Rep.label}</span><span class="cmp-badge">BASELINE</span></div><div class="cmp-sub">Unseen endpoint err: ${c1Rep.endpoint_err_m} m · Mean path err: ${c1Rep.mean_traj_err_m} m · Max err: ${c1Rep.max_traj_err_m} m (${c1Rep.overlap_samples} unseen pts)</div>`
        box.append(r)
      }

      const natRep=scoreResp.native_revised_replay_score
      if(natRep){
        const r=document.createElement('div')
        r.className='cmp-row replay-sep'
        r.innerHTML=`<div class="cmp-head"><span>${natRep.label}</span><span class="cmp-badge pass">+${natRep.extra_sim_calls} SIM · ${natRep.replay_ms} ms</span></div><div class="cmp-sub">Physically consistent native Rapier replay · Unseen endpoint err: ${natRep.endpoint_err_m} m · Mean path err: ${natRep.mean_traj_err_m} m (${natRep.predicted_fall?'predicted fall':'stays on table'})</div>`
        box.append(r)
      }
    }
    box.scrollIntoView({behavior:'instant',block:'nearest'})
  }catch(err){
    vidShowError(err.message||String(err))
  }finally{
    vidState.busy=false
    vidUpdateCornerButton()
  }
}

window.__afterimageVideo=vidState

request('start',{scene_id:'corridor_split',anomaly:'rough_patch'})
