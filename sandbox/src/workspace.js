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
import {
  analyzeVideoAutomatic,
  trackAutoPrefixBlind,
  trackSequenceWithTemplate,
  parseVideoQuestion,
  drawAutoVideoOverlay,
} from './workspace-auto-video.js'
import { watch } from './track.js'
import { applyHomography } from './workspace-video.js'

const VIDEO_FORMATS=new Set(['mp4','webm','mov','mkv','m4v'])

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
  if(VIDEO_FORMATS.has(suffix)){
    vidSetAdvancedMode(false)
    $('videoModal').showModal()
    await autoLoadVideoFile(list[0])
    return
  }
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
  inferredAssumption:null,
  editedAssumption:null,
  whatIfReplay:null,
  frozen:null,
  prefix2:null,
  tracked2:null,
  clip2OverlayPaths:[],
  lastClip2Commit:null,
  lastClip2Score:null,
  clip2PreviewedBeforeCommit:false,
  clip2ExposureReason:null,
  exposedClips:{},
  revealDone:false,
  playRaf:null,
  busy:false,
}

function vidClipKey(dec){
  if(!dec)return null
  // Stable content identity strictly from original local bytes SHA-256 (independent of filename/WxH/frames).
  return dec.contentSha256||dec.clipFingerprint||null
}
function vidIsInEvidence(sha){
  if(!sha||!vidState.frozen)return false
  const digs=vidState.frozen.evidenceClipDigests||[]
  return digs.includes(sha)
}
function vidFmtErr(m){
  if(m==null||!Number.isFinite(Number(m)))return '—'
  const v=Number(m)
  return v<1.0?`${(v*100).toFixed(1)} cm`:`${v.toFixed(2)} m`
}
function vidEnsureClipRecord(key){
  if(!key)return null
  if(!vidState.exposedClips[key]){
    vidState.exposedClips[key]={
      exposed:false,
      reason:null,
      firstCommit:null,
      firstScore:null,
      firstPrefix:null,
      attemptCount:0,
    }
  }
  return vidState.exposedClips[key]
}
function vidMarkClipExposed(key,reason){
  const rec=vidEnsureClipRecord(key)
  if(!rec)return
  if(!rec.exposed){
    rec.exposed=true
    rec.reason=reason
  }
  if(vidClipKey(vidState.decoded2)===key){
    vidState.clip2PreviewedBeforeCommit=true
    if(!vidState.clip2ExposureReason)vidState.clip2ExposureReason=reason
  }
}
function vidAssumptionsMatch(a,b){
  if(!a||!b)return !a&&!b
  if(Boolean(a.enabled!==false)!==Boolean(b.enabled!==false))return false
  if(Math.abs(Number(a.extra_decel||0)-Number(b.extra_decel||0))>1e-3)return false
  const ba=a.box||[],bb=b.box||[]
  if(ba.length!==4||bb.length!==4)return false
  return ba.every((v,i)=>Math.abs(Number(v)-Number(bb[i]))<=1e-3)
}
function vidReadAssumptionEditor(){
  if(!vidState.inferredAssumption)return null
  const x0=Number($('vidAsmX0').value),x1=Number($('vidAsmX1').value)
  const z0=Number($('vidAsmZ0').value),z1=Number($('vidAsmZ1').value)
  const decel=Number($('vidAsmDecel').value)
  const enabled=$('vidAsmEnabled').checked
  if(![x0,x1,z0,z1,decel].every(Number.isFinite))return null
  if(x1<=x0+0.02||z1<=z0+0.02)return null
  const key=vidClipKey(vidState.decoded2)
  const rec=key?vidState.exposedClips[key]:null
  const afterReveal=Boolean(vidState.revealDone||rec?.exposed||vidIsInEvidence(key))
  const cand={
    kind:'localized_rough_strip',
    enabled,
    box:[Number(x0.toFixed(3)),Number(x1.toFixed(3)),Number(z0.toFixed(3)),Number(z1.toFixed(3))],
    extra_decel:Number(Math.max(0,Math.min(20,decel)).toFixed(3)),
    edited_after_reveal:afterReveal,
    source:'user_edited',
  }
  return vidAssumptionsMatch(cand,vidState.inferredAssumption)?null:cand
}
function vidBuildDisagreementCard(disagree){
  if(!disagree||!disagree.has_disagreement||!Array.isArray(disagree.outcomes)||disagree.outcomes.length<2)return null
  const card=document.createElement('div')
  card.className='vid-disagree'
  card.id='vidDisagreementCard'
  const head=document.createElement('div')
  head.className='vid-disagree-head'
  head.textContent=disagree.headline
  const grid=document.createElement('div')
  grid.className='vid-disagree-grid'
  for(const o of disagree.outcomes){
    const c=document.createElement('div')
    c.className='vid-outcome-card '+(o.predicted_fall?'fall':'stop')
    const t=document.createElement('div');t.className='vid-outcome-title';t.textContent=o.title
    const v=document.createElement('div');v.className='vid-outcome-verdict';v.textContent=o.verdict
    const a=document.createElement('div');a.className='vid-outcome-asm';a.textContent=o.assumption
    c.append(t,v,a)
    grid.append(c)
  }
  const foot=document.createElement('div')
  foot.className='vid-disagree-foot'
  foot.textContent=`Depends on: ${disagree.depends_on}`
  card.append(head,grid,foot)
  return card
}
function vidBuildTechDisclosure(summaryText,lines){
  const det=document.createElement('details')
  det.className='vid-tech-details'
  const sum=document.createElement('summary')
  sum.textContent=summaryText
  det.append(sum)
  for(const line of lines.filter(Boolean)){
    const d=document.createElement('div')
    d.textContent=line
    det.append(d)
  }
  return det
}
function vidSyncAssumptionUI(asm){
  const box=$('vidAssumptionBox')
  if(!asm){
    box.hidden=true
    $('vidWhatIfResult').hidden=true
    return
  }
  box.hidden=false
  const b=asm.box||[0,1,0,1]
  $('vidAsmEnabled').checked=asm.enabled!==false
  $('vidAsmX0').value=Number(b[0]).toFixed(3)
  $('vidAsmX1').value=Number(b[1]).toFixed(3)
  $('vidAsmZ0').value=Number(b[2]).toFixed(3)
  $('vidAsmZ1').value=Number(b[3]).toFixed(3)
  $('vidAsmDecel').value=Number(asm.extra_decel||0).toFixed(3)
  const ob=asm.observed_slowdown_box
  const obsTxt=ob?`Observed Clip 1 slowdown: X=[${ob[0]}..${ob[1]}], Z=[${ob[2]}..${ob[3]}] m`:''
  const pad=asm.assumed_padding_m??0.65
  $('vidAssumptionMeta').textContent=
    `Inferred from Clip 1: +${Number(asm.extra_decel).toFixed(2)} m/s² · Assumed box X=[${b[0]}..${b[1]}], Z=[${b[2]}..${b[3]}] m (±${pad} m unvisited padding). ${obsTxt}`
}
function vidRenderFirstReceipt(){
  const el=$('vidFirstReceiptBox')
  const key=vidClipKey(vidState.decoded2)
  const rec=key?vidState.exposedClips[key]:null
  if(!rec||!rec.firstCommit){
    el.hidden=true
    el.replaceChildren()
    return
  }
  el.hidden=false
  el.replaceChildren()
  const fc=rec.firstCommit
  const fs=rec.firstScore
  const vSrc=fc.committed?.launch_velocity_source==='manual_override'?'manual velocity':'measured 0.25 s prefix'
  const hdr=document.createElement('strong')
  hdr.textContent=`Preserved First Attempt · digest ${fc.prediction_digest.slice(0,12)} (${fc.committed?.attempt_kind==='blind_first_attempt'?'BLIND FIRST ATTEMPT':'PREVIEWED'} · ${vSrc})`
  el.append(hdr)
  const pre=fc.committed?.pre_reveal_recommendation
  if(pre){
    const d1=document.createElement('div')
    d1.textContent=`Selected before reveal: ${pre.primary_backend}${pre.primary_predicted_fall?' (native fall)':''} · v0=[${fc.committed.action[0].toFixed(2)}, ${fc.committed.action[2].toFixed(2)}] m/s`
    el.append(d1)
  }
  if(fs&&!fs.no_future_samples){
    const parts=fs.scores.map(s=>`${s.backend}: ${s.physically_valid===false?'INVALID':s.abstained?'ABSTAINED':`${s.endpoint_err_m} m`}`)
    if(fs.baseline_clip1_replay_score)parts.push(`clip1_replay: ${fs.baseline_clip1_replay_score.endpoint_err_m} m`)
    if(fs.native_revised_replay_score)parts.push(`inferred_patch: ${fs.native_revised_replay_score.endpoint_err_m} m`)
    const d2=document.createElement('div')
    d2.textContent=`First scores (${fs.common_samples} shared pts, to ${fs.common_final_time_s} s): ${parts.join(' · ')}`
    el.append(d2)
  }
}

const VID_SETUP_INPUT_IDS=['vidW','vidD','vidAxis','vidForwardAxis','vidCheckX','vidCheckZ','vidShape','vidMass','vidSx','vidSy','vidSz','vidFric','vidHorizon','vidSourceKind','vidVx1','vidVz1']
function vidSettingsSignature(){
  return JSON.stringify(VID_SETUP_INPUT_IDS.map(id=>$(id)?.value??''))
}
function vidInvalidateStaleSetup(reason='Setup changed — re-run Step 1 & Step 2 to update calibration and frozen evidence.'){
  if(!vidState.tracked1&&!vidState.frozen&&!vidState.lastClip2Commit)return
  vidStopPlay()
  const key=vidClipKey(vidState.decoded2)
  if(key&&(vidState.revealDone||vidState.lastClip2Score))vidMarkClipExposed(key,'calibration_or_setup_edited_after_exposure')
  vidState.calib1=null
  vidState.tracked1=null
  vidState.scene1=null
  vidState.sourceKind1=null
  vidState.settingsSig1=null
  vidState.clip1NominalPath3D=null
  vidState.inferredAssumption=null
  vidState.editedAssumption=null
  vidState.whatIfReplay=null
  vidState.frozen=null
  vidState.prefix2=null
  vidState.tracked2=null
  vidState.lastClip2Commit=null
  vidState.lastClip2Score=null
  vidState.clip2OverlayPaths=[]
  $('vidSetupDetails').open=true
  $('vidAssumptionBox').hidden=true
  $('vidWhatIfResult').hidden=true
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
  const key2=vidClipKey(vidState.decoded2)
  const rec2=key2?vidState.exposedClips[key2]:null
  const inEv=vidIsInEvidence(key2)
  const isExploratory=Boolean(rec2?.exposed||rec2?.firstCommit||vidState.clip2PreviewedBeforeCommit)
  $('vidFreeze2Btn').textContent=inEv
    ?'3a. Run reconstruction (NOT held-out)'
    :(isExploratory?'3a. Run exploratory rerun (NOT blind)':'3a. Freeze blind forecast (pause)')
  $('vidPlayReveal2Btn').disabled=!vidState.lastClip2Commit||!vidState.decoded2||vidState.busy
  $('vidAsmReplayBtn').disabled=!vidState.frozen||!vidState.inferredAssumption||!vidState.prefix2||vidState.busy
  $('vidAsmFreezeBtn').disabled=!vidState.frozen||!vidState.inferredAssumption||!vidState.editedAssumption||vidState.busy
}

function vidRebuildClip2OverlayPaths(){
  const predResp=vidState.lastClip2Commit
  if(!predResp){vidState.clip2OverlayPaths=[];return}
  const preds=predResp.committed.predictions
  const clip1Rep=predResp.committed.baseline_clip1_replay
  const natRep=predResp.committed.native_revised_replay
  const edRep=predResp.committed.edited_assumption_replay
  const wiRep=vidState.whatIfReplay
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
    ...(natRep?[{path:natRep.actor_path,color:'#059669',label:'Inferred patch',dashed:true}]:[]),
    ...(edRep?[{path:edRep.actor_path,color:'#7c3aed',label:'Edited what-if',dashed:false}]:[]),
    ...(wiRep?[{path:wiRep.actor_path,color:'#7c3aed',label:'Edited what-if',dashed:false}]:[]),
  ]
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
  if(isC2){
    const {cutoffIdx}=computePrefixSliceBounds(dec.timestamps,vidState.releaseIdx2)
    // ALWAYS record clip exposure if user views any frame past cutoff (before OR after a commit!)
    if(clamped>cutoffIdx){
      const key=vidClipKey(dec)
      vidMarkClipExposed(key,vidState.lastClip2Commit?'viewed_after_commit':'scrubbed_past_prefix')
      vidUpdateCornerButton()
    }
  }
  const blindLockNote=(isC2&&$('vidBlindMode').checked&&!vidState.lastClip2Commit)?' · BLIND LOCKED':''
  const fpsNote=dec.effectiveFps?` · ~${dec.effectiveFps} fps`:''
  $('vidFrameInfo').textContent=`Clip ${vidState.activeClip} · frame ${clamped+1}/${dec.frames.length} · ${dec.timestamps[clamped].toFixed(2)} s (rel #${relIdx+1}${fpsNote}${blindLockNote})`

  const measuredPx=isC2?vidState.tracked2?.trackedPx:vidState.tracked1?.trackedPx
  const prefixPx=isC2?vidState.prefix2?.prefixPx:null
  const calib=isC2?vidState.frozen?.calib:vidState.calib1
  const clip1TrackWorldXZ=vidState.frozen?.clip1TrackWorldXZ||(vidState.tracked1?.actorPath3D?.map(p=>[p[0],p[2]])||null)
  const modelPaths3D=isC2
    ?vidState.clip2OverlayPaths
    :(vidState.clip1NominalPath3D?[{path:vidState.clip1NominalPath3D,color:'#00a88f',label:'Nominal'}]:[])
  const seed=isC2?vidState.seed2:vidState.seed1
  const isExp=vidState.lastClip2Commit?.committed?.attempt_kind==='exploratory_rerun'
  const isRecon=vidState.lastClip2Commit?.committed?.attempt_kind==='evidence_reconstruction'
  const autoBanner=bannerText||(isC2&&vidState.lastClip2Commit&&!vidState.tracked2
    ?(isRecon
      ?`IN-SAMPLE RECONSTRUCTION (ALREADY IN EVIDENCE · t=${vidState.prefix2.prefixCutoffS.toFixed(2)} s)`
      :(isExp
        ?`EXPLORATORY RERUN (NOT BLIND · t=${vidState.prefix2.prefixCutoffS.toFixed(2)} s)`
        :`PAUSED AT RELEASE (t=${vidState.prefix2.prefixCutoffS.toFixed(2)} s) · BLIND FORECAST FROZEN`))
    :null)
  drawVideoOverlay($('vidCanvas'),dec,clamped,{
    cornersPx:vidState.cornersPx,
    checkMarkPx:vidState.checkMarkPx,
    calib,
    clip1TrackWorldXZ,
    inferredAssumption:vidState.inferredAssumption,
    editedAssumption:vidState.editedAssumption,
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
  if(autoState.advancedMode)vidRedraw()
  else autoRedraw()
}
$('vidToggleAdvancedBtn').onclick=()=>vidSetAdvancedMode(!autoState.advancedMode)
$('vidCloseBtn').onclick=()=>{vidStopPlay();autoStopPlay();$('videoModal').close()}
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
  vidState.inferredAssumption=null
  vidState.editedAssumption=null
  vidState.whatIfReplay=null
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
  $('vidAssumptionBox').hidden=true
  $('vidWhatIfResult').hidden=true
  $('vidFirstReceiptBox').hidden=true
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
  vidState.clip2ExposureReason=null
  vidShowError('')
  vidUpdateCornerButton()
  vidRedraw()
}
$('vidClip2Input').addEventListener('click',e=>{e.target.value=''})
$('vidBlindMode').onchange=()=>vidRedraw()
$('vidScrub').oninput=e=>{
  vidStopPlay();autoStopPlay()
  if(autoState.advancedMode)vidRedraw(+e.target.value)
  else autoRedraw(+e.target.value)
}

$('vidCanvas').onclick=e=>{
  if(!autoState.advancedMode){
    if(autoState.ambiguousCandidates&&autoState.decoded&&!autoState.busy){
      const rect=$('vidCanvas').getBoundingClientRect()
      const x=((e.clientX-rect.left)/Math.max(1,rect.width))*autoState.decoded.W
      const y=((e.clientY-rect.top)/Math.max(1,rect.height))*autoState.decoded.H
      let best=autoState.ambiguousCandidates[0],bestD=1e9
      for(const c of autoState.ambiguousCandidates){
        const d=Math.hypot(x-c.cx,y-c.cy)
        if(d<bestD){bestD=d;best=c}
      }
      autoState.requiredInputs=1
      autoFinishAnalysis(best.seed)
    }
    return
  }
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
    // Mark EVERY loaded Clip 1 as exposed in the unified session registry so swapping Clip 1
    // later can never allow a previously seen recording to pass as a blind Clip 2!
    vidMarkClipExposed(vidClipKey(vidState.decoded1),'loaded_as_demonstration_clip1')
    vidState.activeClip=1
    vidState.seed1=null
    vidState.releaseIdx1=0
    vidState.calib1=null
    vidState.tracked1=null
    vidState.scene1=null
    vidState.clip1NominalPath3D=null
    vidState.inferredAssumption=null
    vidState.editedAssumption=null
    vidState.whatIfReplay=null
    vidState.frozen=null
    vidState.decoded2=null
    vidState.prefix2=null
    vidState.tracked2=null
    vidState.lastClip2Commit=null
    vidState.lastClip2Score=null
    vidState.clip2OverlayPaths=[]
    $('vidAssumptionBox').hidden=true
    $('vidWhatIfResult').hidden=true
    $('vidFirstReceiptBox').hidden=true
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
    const clip1Sha=vidClipKey(vidState.decoded1)
    const okObs=await request('observe',{
      anomaly:'none',
      observation:{
        label:`Video Clip 1 (${vidState.decoded1.fileName})`,
        action:vidState.tracked1.velEst.vel,
        actor_path:vidState.tracked1.actorPath3D,
        timestamps:vidState.tracked1.timestamps,
        source_kind:sourceKind,
        recording_content_sha256:clip1Sha,
      },
    })
    if(!okObs||!state)throw Error('Failed to apply Clip 1 observation to workspace.')

    // Freeze ONE consistent settings snapshot + bind Clip 1 byte-SHA256 to evidence + collapse Step 1 setup!
    vidState.inferredAssumption=state.inferred_assumption?structuredClone(state.inferred_assumption):null
    vidState.editedAssumption=null
    vidState.whatIfReplay=null
    vidState.frozen={
      calib:structuredClone(vidState.calib1),
      actorSpec:vidReadActorSpec(),
      worldSnapshot:structuredClone(state.world),
      sourceKind,
      settingsSig:vidState.settingsSig1,
      scenePayload:structuredClone(vidState.scene1),
      clip1TrackWorldXZ:vidState.tracked1.actorPath3D.map(p=>[p[0],p[2]]),
      evidenceClipDigests:clip1Sha?[clip1Sha]:[],
      inferredAssumption:vidState.inferredAssumption?structuredClone(vidState.inferredAssumption):null,
      committedEditedAssumption:null,
      emptyBg:vidState.tracked1.emptyScene?new Uint8ClampedArray(vidState.tracked1.emptyScene):null,
    }
    vidSyncAssumptionUI(vidState.inferredAssumption)
    $('vidAsmFreezeNote').hidden=true
    $('vidSetupDetails').open=false
    $('vidClip2Input').disabled=false
    $('vidVx2').disabled=false
    $('vidVz2').disabled=false
    const chkTag=vidState.calib1.physicalCalibrationChecked
      ?`5th-mark spot check ${(vidState.calib1.physicalCheckErrM*100).toFixed(1)} cm`
      :'5th-mark UNCHECKED'
    $('vidFrozenBanner').textContent=`FROZEN after Clip 1 (${state.world.observations.length} obs · table ${vidState.calib1.forwardAxis} · ${chkTag} · ${sourceKind}). Load a new held-out clip to predict blindly.`
    vidRedraw()
  }catch(err){
    vidShowError(err.message||String(err))
  }finally{
    vidState.busy=false
    vidUpdateCornerButton()
  }
}

for(const id of ['vidAsmEnabled','vidAsmX0','vidAsmX1','vidAsmZ0','vidAsmZ1','vidAsmDecel']){
  $(id).addEventListener('input',()=>{
    vidState.editedAssumption=vidReadAssumptionEditor()
    vidState.whatIfReplay=null
    vidRebuildClip2OverlayPaths()
    vidUpdateCornerButton()
    vidRedraw()
  })
}
$('vidAsmResetBtn').onclick=()=>{
  if(!vidState.inferredAssumption)return
  vidState.editedAssumption=null
  vidState.whatIfReplay=null
  if(vidState.frozen)vidState.frozen.committedEditedAssumption=null
  vidSyncAssumptionUI(vidState.inferredAssumption)
  $('vidAsmFreezeNote').hidden=true
  $('vidWhatIfResult').hidden=true
  vidRebuildClip2OverlayPaths()
  vidUpdateCornerButton()
  vidRedraw()
}
$('vidAsmFreezeBtn').onclick=()=>{
  if(!vidState.frozen||!vidState.editedAssumption)return
  vidState.frozen.committedEditedAssumption={
    ...structuredClone(vidState.editedAssumption),
    edited_after_reveal:false,
    source:'user_frozen_for_next_clip',
  }
  const b=vidState.editedAssumption.box
  const note=$('vidAsmFreezeNote')
  note.hidden=false
  note.textContent=vidState.editedAssumption.enabled===false
    ?'Frozen for next unseen clip: rough patch OFF (already-revealed clips remain post-reveal what-ifs).'
    :`Frozen for next unseen clip: X=[${b[0]}..${b[1]}], Z=[${b[2]}..${b[3]}] m, +${vidState.editedAssumption.extra_decel} m/s² (already-revealed clips remain post-reveal what-ifs).`
  vidUpdateCornerButton()
}
$('vidAsmReplayBtn').onclick=async()=>{
  if(!vidState.frozen||!vidState.prefix2||!vidState.inferredAssumption||vidState.busy)return
  vidStopPlay()
  vidShowError('')
  vidState.busy=true
  vidUpdateCornerButton()
  const out=$('vidWhatIfResult')
  out.hidden=true
  out.replaceChildren()
  try{
    const asm=vidReadAssumptionEditor()||{...structuredClone(vidState.inferredAssumption),edited_after_reveal:Boolean(vidState.revealDone)}
    const key2=vidClipKey(vidState.decoded2)
    const rec2=key2?vidState.exposedClips[key2]:null
    const editedAfterRev=Boolean(vidState.revealDone||rec2?.exposed||vidIsInEvidence(key2)||vidState.tracked2)
    asm.edited_after_reveal=editedAfterRev
    vidState.editedAssumption=vidAssumptionsMatch(asm,vidState.inferredAssumption)?null:asm
    const payload={
      op:'replay_assumption_whatif',
      world:vidState.frozen.worldSnapshot,
      action:vidState.prefix2.velEst.vel,
      start_pos_xz:vidState.prefix2.startXZ,
      assumption:asm,
      edited_after_reveal:editedAfterRev,
      prefix_cutoff_s:vidState.prefix2.prefixCutoffS,
    }
    if(vidState.tracked2){
      payload.measured_path=vidState.tracked2.actorPath3D
      payload.measured_timestamps=vidState.tracked2.timestamps
      if(vidState.lastClip2Score?.common_interval_s)payload.common_interval_s=vidState.lastClip2Score.common_interval_s
    }
    const wi=await callApi(payload)
    vidState.whatIfReplay=wi
    vidRebuildClip2OverlayPaths()
    vidRedraw()
    out.hidden=false
    const tag=editedAfterRev?'POST-REVEAL WHAT-IF (NOT BLIND)':'PRE-REVEAL WHAT-IF'
    const b=asm.box
    const lines=[
      `${tag} · +${wi.extra_sim_calls} sim (${wi.replay_ms} ms) · ${asm.enabled===false?'patch OFF':`X=[${b[0]}..${b[1]}], Z=[${b[2]}..${b[3]}] m, +${asm.extra_decel} m/s²`}`,
      wi.score
        ?`Shared-mask error (${wi.score.overlap_samples} pts): endpoint ${vidFmtErr(wi.score.endpoint_err_m)} · mean ${vidFmtErr(wi.score.mean_traj_err_m)} (${wi.predicted_fall?'predicted fall':'stays on table'})`
        :`Trajectory computed (${wi.predicted_fall?'predicted fall':'stays on table'}) — preserved first blind receipt unchanged.`,
    ]
    for(const t of lines){const d=document.createElement('div');d.textContent=t;out.append(d)}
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
    const key2=vidClipKey(vidState.decoded2)
    const rec2=vidEnsureClipRecord(key2)
    const inEv=vidIsInEvidence(key2)
    vidState.activeClip=2
    vidState.seed2=null
    vidState.releaseIdx2=0
    vidState.prefix2=null
    vidState.tracked2=null
    vidState.whatIfReplay=null
    vidState.clip2OverlayPaths=[]
    vidState.lastClip2Commit=null
    vidState.lastClip2Score=null
    vidState.clip2PreviewedBeforeCommit=Boolean(rec2.exposed||inEv)
    vidState.clip2ExposureReason=inEv?'recording_already_in_evidence':rec2.reason
    vidState.revealDone=false
    $('vidClip2FrozenBox').hidden=true
    $('vidClip2Results').hidden=true
    $('vidWhatIfResult').hidden=true
    $('vidRelease2Info').hidden=false
    const expNote=inEv
      ?' · ALREADY IN CLIP 1 EVIDENCE (exact-copy session check) — running this produces an IN-SAMPLE RECONSTRUCTION, NOT a blind test.'
      :(rec2.exposed
        ?` · ALREADY EXPOSED IN THIS SESSION (exact-copy check · ${rec2.reason}) — any new run is an EXPLORATORY RERUN (NOT BLIND).`
        :' Click 3a to pause & freeze blind forecast.')
    $('vidRelease2Info').textContent=`Loaded ${file.name} (${vidState.decoded2.frames.length} distinct source frames, ~${vidState.decoded2.effectiveFps} fps, ${vidState.decoded2.duration.toFixed(2)} s).${expNote}`
    vidRenderFirstReceipt()
    vidRedraw(0)
  }catch(err){
    vidShowError(err.message||String(err))
  }finally{
    vidState.busy=false
    vidUpdateCornerButton()
  }
}

// STEP 3A: Strictly prefix-only forecast — blind ONLY on first unexposed held-out clip!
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
    const {calib,actorSpec,worldSnapshot,sourceKind,emptyBg,committedEditedAssumption}=vidState.frozen
    const dec2=vidState.decoded2
    const key2=vidClipKey(dec2)
    const rec2=vidEnsureClipRecord(key2)
    const inEv=vidIsInEvidence(key2)
    const overrideVel=vidReadOptionalVel('vidVx2','vidVz2')
    const rawEditedAsm=vidReadAssumptionEditor()
    vidState.editedAssumption=rawEditedAsm
    vidState.whatIfReplay=null

    const isExposed=Boolean(rec2.exposed||vidState.clip2PreviewedBeforeCommit||vidState.revealDone||inEv)
    const hasPriorAttempt=Boolean(rec2.firstCommit)
    let exploratoryReason=null
    let attemptKind='blind_first_attempt'
    if(inEv){
      attemptKind='evidence_reconstruction'
      exploratoryReason='recording_already_in_evidence'
    }else if(isExposed){
      attemptKind='exploratory_rerun'
      exploratoryReason=rec2.reason||vidState.clip2ExposureReason||'clip_already_revealed_or_previewed'
    }else if(hasPriorAttempt){
      attemptKind='exploratory_rerun'
      exploratoryReason='repeat_attempt_on_same_clip'
    }
    const launchVelocitySource=overrideVel?'manual_override':'measured_prefix'

    // For a genuinely unseen clip, honor either a frozen edited assumption or a pre-reveal editor edit!
    const asmForCommit=(!isExposed&&committedEditedAssumption)
      ?{...structuredClone(committedEditedAssumption),edited_after_reveal:false}
      :(rawEditedAsm?{...rawEditedAsm,edited_after_reveal:Boolean(isExposed)}:null)

    $('vidFrameInfo').textContent=attemptKind==='blind_first_attempt'
      ?'Tracking fixed 0.25 s release prefix ONLY (blind to suffix)…'
      :(attemptKind==='evidence_reconstruction'
        ?'Running in-sample reconstruction on Clip 1 recording (NOT held-out)…'
        :'Running exploratory rerun on Clip 2 prefix (NOT blind — first receipt preserved)…')

    // ONLY prefix frames [releaseIdx2 .. cutoffIdx2] enter trackPrefixBlind — ZERO suffix pixels read!
    const prefix2=await trackPrefixBlind(dec2,calib,actorSpec,{
      releaseIdx:vidState.releaseIdx2,
      emptyBg,
      seed:vidState.seed2,
      overrideVel,
    })

    // Freeze & commit nominal, analytical, neural_v6, Clip-1 replay, and inferred-patch replay!
    const predResp=await callApi({
      op:'predict_single_action',
      world:worldSnapshot,
      action:prefix2.velEst.vel,
      start_pos_xz:prefix2.startXZ,
      prefix_cutoff_s:prefix2.prefixCutoffS,
      calibration:calibrationReceiptPayload(calib),
      source_kind:sourceKind,
      recording_content_sha256:key2,
      attempt_kind:attemptKind,
      exploratory_reason:exploratoryReason,
      launch_velocity_source:launchVelocitySource,
      previewed_before_commit:Boolean(isExposed),
      edited_assumption:asmForCommit,
      anomaly:'none',
    })

    vidState.prefix2=prefix2
    vidState.tracked2=null
    vidState.lastClip2Commit=predResp
    vidState.lastClip2Score=null
    vidState.revealDone=false
    rec2.attemptCount+=1
    if(!rec2.firstCommit&&!inEv){
      rec2.firstCommit=structuredClone(predResp)
      rec2.firstPrefix=structuredClone(prefix2)
    }

    vidRebuildClip2OverlayPaths()
    vidState.activeClip=2
    vidRenderFirstReceipt()
    // Pause directly on the release-prefix cutoff frame with all frozen valid paths drawn!
    vidRedraw(prefix2.cutoffIdx,{measuredVisibleCount:0})

    const preds=predResp.committed.predictions
    const natRep=predResp.committed.native_revised_replay
    const edRep=predResp.committed.edited_assumption_replay
    const preRec=predResp.committed.pre_reveal_recommendation
    const disagree=predResp.committed.consequential_disagreement
    const ak=predResp.committed.attempt_kind
    fbox.hidden=false

    const statusTag=document.createElement('div')
    statusTag.className='vid-scope-tag '+(ak==='blind_first_attempt'?'real':'exploratory')
    statusTag.textContent=ak==='evidence_reconstruction'
      ?'IN-SAMPLE RECONSTRUCTION (ALREADY IN CLIP 1 EVIDENCE — NOT BLIND)'
      :(ak==='exploratory_rerun'
        ?`EXPLORATORY RERUN (NOT BLIND · ${predResp.committed.exploratory_reason||'exposed'})`
        :'BLIND FORECAST FROZEN — Ready to play & reveal')
    fbox.append(statusTag)

    const pLabels={nominal:'Nominal physics',analytical:'Analytical correction',neural_v6:'Neural v6 (0.47M)'}
    const vSrcShort=launchVelocitySource==='manual_override'?'manual velocity':'measured 0.25 s prefix'
    const mainLine=document.createElement('div')
    mainLine.textContent=`Selected before reveal: ${pLabels[preRec?.primary_backend]||preRec?.primary_backend}${preRec?.primary_predicted_fall?' (predicts fall)':''} · Launch ${prefix2.velEst.speedMps.toFixed(2)} m/s (${vSrcShort})`
    fbox.append(mainLine)

    // Make consequential disagreement immediately visible & plain-English before reveal!
    const dCard=vidBuildDisagreementCard(disagree)
    if(dCard)fbox.append(dCard)

    const cta=document.createElement('div')
    cta.className='vid-meta'
    cta.textContent='Press 3b. ▶ Play & reveal to watch the real slide unfold against the frozen paths.'
    fbox.append(cta)

    // Tuck receipt digest, prefix clock, and raw invalidation details behind a clean disclosure!
    const v6Status=preds.neural_v6.abstained
      ?`Neural v6: ABSTAINED (${preds.neural_v6.abstention_reason||'out of envelope'})`
      :(!preds.neural_v6.physically_valid
        ?`Neural v6: INVALIDATED at t=${preds.neural_v6.first_invalid_time_s} s (${preds.neural_v6.invalidity_code})`
        :'Neural v6: physically valid & committed')
    fbox.append(vidBuildTechDisclosure('Technical details (receipt, prefix clock & diagnostics)',[
      `Receipt digest: ${predResp.prediction_digest.slice(0,12)} · content SHA-256: ${(key2||'n/a').slice(0,12)} (exact-copy session check)`,
      `Prefix cutoff: frame ${prefix2.cutoffIdx+1}/${dec2.frames.length} (t=${prefix2.prefixCutoffS.toFixed(2)} s, ${prefix2.prefixFrameCount} distinct frames from rel #${prefix2.releaseIdx+1})`,
      `Launch v0 [${launchVelocitySource}]: [${prefix2.velEst.vel[0].toFixed(2)}, ${prefix2.velEst.vel[2].toFixed(2)}] m/s · ${prefix2.velEst.label}`,
      preRec?`Pre-reveal priority note: ${preRec.note}`:null,
      v6Status,
      natRep?`Inferred patch replay: +${natRep.extra_sim_calls} sim (${natRep.replay_ms} ms)`:null,
      edRep?`${edRep.label}: +${edRep.extra_sim_calls} sim (${edRep.replay_ms} ms)`:null,
    ]))
    fbox.scrollIntoView({behavior:'instant',block:'nearest'})
  }catch(err){
    vidShowError(err.message||String(err))
  }finally{
    vidState.busy=false
    vidUpdateCornerButton()
  }
}

// STEP 3B: Reveal suffix AFTER forecast is frozen, mark clip permanently exposed, and score on ONE shared mask!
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
    const key2=vidClipKey(dec2)
    const rec2=vidEnsureClipRecord(key2)
    const predResp=vidState.lastClip2Commit
    const prefix2=vidState.prefix2

    // Permanently mark clip exposed in this session the instant suffix reveal begins!
    vidMarkClipExposed(key2,vidIsInEvidence(key2)?'recording_already_in_evidence':'revealed')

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
    if(!rec2.firstScore&&rec2.firstCommit?.prediction_digest===predResp.prediction_digest){
      rec2.firstScore=structuredClone(scoreResp)
    }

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
          bannerText:frac<1?`REVEALING REALITY · t=${curRelT.toFixed(2)} s (frozen forecast overlaid)`:'REVEAL COMPLETE · SCORED ON SHARED POST-PREFIX MASK',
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
    vidRenderFirstReceipt()

    // Render clean, scannable single-screen results with technical diagnostics tucked behind disclosure!
    box.hidden=false
    const ak=scoreResp.attempt_kind
    const isNonBlind=ak!=='blind_first_attempt'
    const vSrcBadge=scoreResp.launch_velocity_source==='manual_override'?'Manual velocity':'Measured prefix'
    const akLabel=ak==='evidence_reconstruction'
      ?'IN-SAMPLE RECONSTRUCTION (ALREADY IN EVIDENCE)'
      :(ak==='exploratory_rerun'
        ?`EXPLORATORY RERUN (NOT BLIND · ${scoreResp.exploratory_reason||'exposed'})`
        :'BLIND FIRST ATTEMPT')
    const scope=document.createElement('div')
    scope.className='vid-scope-tag'+(isNonBlind?' exploratory':(scoreResp.is_synthetic?'':' real'))
    scope.textContent=`${scoreResp.validation_scope_label} · ${akLabel} · ${vSrcBadge}`
    box.append(scope)

    const labels={nominal:'Nominal Rapier',analytical:'Analytical spatial',neural_v6:'Neural v6 (0.47M)'}
    const pre=scoreResp.pre_reveal_recommendation
    const preScoreObj=pre?scoreResp.scores.find(s=>s.backend===pre.primary_backend):null
    const preErrTxt=preScoreObj
      ?(preScoreObj.physically_valid===false?'invalidated':preScoreObj.abstained?'abstained':vidFmtErr(preScoreObj.endpoint_err_m))
      :'—'
    const lo=scoreResp.lowest_overall_observed
    const strip=document.createElement('div')
    strip.className='vid-headline-strip'
    strip.innerHTML=
      `<div class="vid-headline-box"><span class="k">Selected before reveal</span><span class="v">${labels[pre?.primary_backend]||pre?.primary_backend||'—'}${pre?.primary_predicted_fall?' (fall)':''} · ${preErrTxt}</span></div>`+
      `<div class="vid-headline-box"><span class="k">Closest after reveal (${scoreResp.common_samples} shared pts)</span><span class="v">${lo?`${lo.label} · ${vidFmtErr(lo.endpoint_err_m)}`:'None valid'}</span></div>`
    box.append(strip)

    const techLines=[
      `Receipt: ${scoreResp.prediction_digest.slice(0,12)} · content SHA-256: ${(scoreResp.recording_content_sha256||'n/a').slice(0,12)}`,
      scoreResp.common_interval_s
        ?`Shared post-prefix mask: ${scoreResp.common_samples} samples, t=${scoreResp.common_interval_s[0].toFixed(3)}..${scoreResp.common_interval_s[1].toFixed(3)} s (> cutoff ${scoreResp.prefix_cutoff_s.toFixed(3)} s)`
        :`Cutoff: ${scoreResp.prefix_cutoff_s.toFixed(3)} s`,
    ]

    if(scoreResp.no_future_samples){
      const nf=document.createElement('div')
      nf.className='callout'
      nf.textContent=scoreResp.no_future_samples_note||'No unseen future samples remain after the release prefix cutoff.'
      box.append(nf)
    }else{
      const loId=scoreResp.lowest_overall_observed?.id||null
      const loErr=scoreResp.lowest_overall_observed?.endpoint_err_m??null
      const bestPrim=scoreResp.best_primary_backend||null
      const validPrimCnt=Number(scoreResp.valid_primary_count||0)

      for(const sc of scoreResp.scores){
        const isInvalid=sc.physically_valid===false
        const isLowestOverall=!sc.abstained&&!isInvalid&&loId===sc.backend
        const isBestPrim=!sc.abstained&&!isInvalid&&bestPrim===sc.backend
        const row=document.createElement('div')
        row.className='cmp-row '+(isInvalid?'fail':sc.abstained?'warn':(isLowestOverall?'pass':''))
        const head=document.createElement('div')
        head.className='cmp-head'
        const nm=document.createElement('span')
        nm.textContent=(labels[sc.backend]||sc.backend)+(sc.predicted_fall?' (native fall)':'')
        const badge=document.createElement('span')
        badge.className='cmp-badge '+(isInvalid?'inv':sc.abstained?'abstain':(isLowestOverall?'pass':''))
        badge.textContent=isInvalid
          ?`INVALIDATED @ ${Number(sc.first_invalid_time_s||0).toFixed(2)}s`
          :sc.abstained
            ?'ABSTAINED'
            :isLowestOverall
              ?'LOWEST OBSERVED'
              :(isBestPrim
                ?(validPrimCnt<=1?'ONLY VALID PRIMARY':'BEST PRIMARY (0 extra sim)')
                :'EVALUATED')
        head.append(nm,badge)
        const sub=document.createElement('div')
        sub.className='cmp-sub'
        sub.textContent=isInvalid
          ?`Excluded from rankings — ${sc.invalidity_code==='inherited_fall_while_supported'?'predicted vertical fall through solid table':(sc.invalidity_code||'physically inconsistent')}`
          :sc.abstained
            ?`Excluded from rankings — outside trained envelope`
            :`Endpoint ${vidFmtErr(sc.endpoint_err_m)} · Mean ${vidFmtErr(sc.mean_traj_err_m)}`
        row.append(head,sub)
        box.append(row)

        techLines.push(
          `${sc.backend}: valid=${sc.physically_valid} abstained=${sc.abstained} common(${sc.overlap_samples} pts)=${sc.endpoint_err_m ?? 'null'}/${sc.mean_traj_err_m ?? 'null'} m` +
          (isInvalid?` raw_xz=${sc.raw_endpoint_err_m} m (${sc.invalidity_reason||sc.invalidity_code})`:'') +
          (sc.abstained?` reason=${sc.abstention_reason} fallback_end=${sc.raw_endpoint_err_m} m`:'') +
          (sc.full_overlap_endpoint_err_m!=null?` full(${sc.full_overlap_samples} pts to ${sc.full_overlap_t_max}s)=${sc.full_overlap_endpoint_err_m} m`:'')
        )
      }

      const c1Rep=scoreResp.baseline_clip1_replay_score
      if(c1Rep){
        const isLo=loId==='baseline_clip1_replay'||(loErr!=null&&Math.abs(c1Rep.endpoint_err_m-loErr)<1e-4)
        const r=document.createElement('div')
        r.className='cmp-row baseline'+(isLo?' pass':'')
        r.innerHTML=`<div class="cmp-head"><span>${c1Rep.label}</span><span class="cmp-badge ${isLo?'pass':''}">${isLo?'LOWEST OBSERVED · BASELINE':'BASELINE (0 sim)'}</span></div><div class="cmp-sub">Endpoint ${vidFmtErr(c1Rep.endpoint_err_m)} · Mean ${vidFmtErr(c1Rep.mean_traj_err_m)}</div>`
        box.append(r)
        techLines.push(`clip1_replay: common(${c1Rep.overlap_samples} pts)=${c1Rep.endpoint_err_m}/${c1Rep.mean_traj_err_m} m max=${c1Rep.max_traj_err_m} m`)
      }

      const natRep=scoreResp.native_revised_replay_score
      if(natRep){
        const isLo=loId==='native_revised_replay'||(loErr!=null&&Math.abs(natRep.endpoint_err_m-loErr)<1e-4)
        const r=document.createElement('div')
        r.className='cmp-row replay-sep'+(isLo?' pass':'')
        r.innerHTML=`<div class="cmp-head"><span>${natRep.label}</span><span class="cmp-badge ${isLo?'pass':''}">${isLo?'LOWEST OBSERVED · ':''}+${natRep.extra_sim_calls} SIM</span></div><div class="cmp-sub">Endpoint ${vidFmtErr(natRep.endpoint_err_m)} · Mean ${vidFmtErr(natRep.mean_traj_err_m)} · ${natRep.predicted_fall?'predicts fall':'stops on table'}</div>`
        box.append(r)
        techLines.push(
          `inferred_patch_replay: +${natRep.extra_sim_calls} sim (${natRep.replay_ms} ms) common(${natRep.overlap_samples} pts)=${natRep.endpoint_err_m}/${natRep.mean_traj_err_m} m` +
          (natRep.full_overlap_endpoint_err_m!=null?` full(${natRep.full_overlap_samples} pts)=${natRep.full_overlap_endpoint_err_m} m`:'')
        )
      }

      const edRep=scoreResp.edited_assumption_replay_score
      if(edRep){
        const isLo=!edRep.edited_after_reveal&&(loId==='edited_assumption_replay'||(loErr!=null&&Math.abs(edRep.endpoint_err_m-loErr)<1e-4))
        const r=document.createElement('div')
        r.className='cmp-row whatif'+(isLo?' pass':'')
        const bTxt=edRep.edited_after_reveal
          ?`POST-REVEAL WHAT-IF (NOT BLIND) · +${edRep.extra_sim_calls} SIM`
          :`${isLo?'LOWEST OBSERVED · ':''}FROZEN EDIT (PRE-REVEAL) · +${edRep.extra_sim_calls} SIM`
        r.innerHTML=`<div class="cmp-head"><span>${edRep.label}</span><span class="cmp-badge ${edRep.edited_after_reveal?'exploratory':(isLo?'pass':'whatif')}">${bTxt}</span></div><div class="cmp-sub">Endpoint ${vidFmtErr(edRep.endpoint_err_m)} · Mean ${vidFmtErr(edRep.mean_traj_err_m)} · ${edRep.predicted_fall?'predicts fall':'stops on table'}</div>`
        box.append(r)
        techLines.push(`edited_assumption_replay: after_reveal=${edRep.edited_after_reveal} +${edRep.extra_sim_calls} sim (${edRep.replay_ms} ms) common(${edRep.overlap_samples} pts)=${edRep.endpoint_err_m}/${edRep.mean_traj_err_m} m`)
      }
    }
    box.append(vidBuildTechDisclosure('Technical details (receipt, shared time mask & raw diagnostics)',techLines))
    box.scrollIntoView({behavior:'instant',block:'nearest'})
  }catch(err){
    vidShowError(err.message||String(err))
  }finally{
    vidState.busy=false
    vidUpdateCornerButton()
  }
}

// ---------------------------------------------------------------------------
// Zero-Configuration Automatic Video Experience ("One video. One question.")
// Strictly independent of manual form inputs (#vidW, #vidD, #vidMass, #vidFric).
// ---------------------------------------------------------------------------
const autoState={
  advancedMode:false,
  busy:false,
  tDropStart:null,
  elapsedToFirstPreviewMs:null,
  requiredInputs:0,
  decoded:null,
  analysis:null,
  ambiguousCandidates:null,
  ambiguousBg:null,
  lastQuestion:null,
  lastRejectedQuestion:null,
  lastResult:null,
  originalQuestionResult:null,
  lastClip2Check:null,
  overlayView:'original',
  playRaf:null,
  playTimeS:null,
}

function autoStopPlay(){
  if(autoState.playRaf){cancelAnimationFrame(autoState.playRaf);autoState.playRaf=null}
}

function vidSetAdvancedMode(on){
  vidStopPlay();autoStopPlay()
  autoState.advancedMode=Boolean(on)
  $('vidToggleAdvancedBtn').setAttribute('aria-pressed',String(autoState.advancedMode))
  $('vidToggleAdvancedBtn').textContent=autoState.advancedMode?'← Simple auto mode':'Advanced inspector'
  $('vidAutoPanel').hidden=autoState.advancedMode
  $('vidAdvancedPanel').hidden=!autoState.advancedMode
  $('vidManualCanvasControls').hidden=!autoState.advancedMode
  $('vidAutoLegend').hidden=autoState.advancedMode
  $('vidAdvancedLegend').hidden=!autoState.advancedMode
  $('vidModeScope').textContent=autoState.advancedMode
    ?'Advanced inspector: manual 4-corner metric calibration, 5th-mark check, editable surface bounds, frozen v6 / Rapier comparison, and strict 2-clip blind review receipts.'
    :'Drop one local video of a sliding object and ask a what-if question. Afterimage tracks the motion, infers plausible surface explanations, and plays the possibilities right over your clip.'
  if(autoState.advancedMode)vidRedraw()
  else autoRedraw()
}

function autoActiveOverlaySource(){
  if(autoState.overlayView==='clip2'&&autoState.lastClip2Check?.predResp){
    return {
      resp:autoState.lastClip2Check.predResp,
      measuredClip2Px:autoState.lastClip2Check.measuredClip2Px||null,
      measuredClip2TerminalState:autoState.lastClip2Check.observed_terminal_state||null,
      isClip2:true,
    }
  }
  return {
    resp:autoState.originalQuestionResult||autoState.lastResult,
    measuredClip2Px:null,
    measuredClip2TerminalState:null,
    isClip2:false,
  }
}

function autoRedraw(frameIdx=null,{playTimeS=null,measuredClip2Px=undefined,measuredClip2TerminalState=undefined,bannerText=null}={}){
  const dec=autoState.decoded
  if(!dec)return
  const maxIdx=Math.max(0,dec.frames.length-1)
  const idx=frameIdx!=null?frameIdx:(+$('vidScrub').value||0)
  const clamped=Math.max(0,Math.min(maxIdx,idx))
  $('vidScrub').max=maxIdx
  $('vidScrub').value=clamped
  const active=autoActiveOverlaySource()
  const resp=active.resp
  const c2Px=measuredClip2Px!==undefined?measuredClip2Px:active.measuredClip2Px
  const c2Term=measuredClip2TerminalState!==undefined?measuredClip2TerminalState:active.measuredClip2TerminalState
  const fpsNote=dec.effectiveFps?` · ~${dec.effectiveFps} fps`:''
  $('vidFrameInfo').textContent=playTimeS!=null
    ?`Simulating future · t = ${playTimeS.toFixed(2)} s`
    :`${dec.fileName} · frame ${clamped+1}/${dec.frames.length} · ${dec.timestamps[clamped].toFixed(2)} s${fpsNote}`
  drawAutoVideoOverlay($('vidCanvas'),dec,clamped,{
    bg:autoState.analysis?.bg||autoState.ambiguousBg||null,
    ambiguousCandidates:autoState.ambiguousCandidates,
    plane:autoState.analysis?.plane||null,
    observedPx:autoState.analysis?.trackedPx||null,
    slowdownPlaneXZ:resp?.inferred_summary?.observed_slowdown_points_xz||null,
    forecasts:resp?.displayed_forecasts||[],
    playTimeS,
    measuredClip2Px:c2Px,
    measuredClip2TerminalState:c2Term,
    bannerText,
  })
}

async function autoPlayForecast(){
  const active=autoActiveOverlaySource()
  const resp=active.resp
  if(!autoState.decoded||!resp?.displayed_forecasts?.length)return
  autoStopPlay()
  const horizon=Number(resp.horizon_s||2.0)
  const durMs=Math.min(1500,Math.max(450,horizon*400))
  await new Promise(resolve=>{
    const t0=performance.now()
    const step=now=>{
      const frac=Math.min(1,(now-t0)/durMs)
      const pt=frac*horizon
      autoState.playTimeS=pt
      autoRedraw(autoState.analysis?.releaseIdx||0,{
        playTimeS:pt,
        bannerText:frac<1
          ?`${resp.intervention_label} · t = ${pt.toFixed(2)} s`
          :`${resp.intervention_label} · ${resp.plane_mode==='plane_relative'?'relative plane':'relative preview'}`,
      })
      if(frac<1){
        autoState.playRaf=requestAnimationFrame(step)
      }else{
        autoState.playRaf=null
        resolve()
      }
    }
    autoState.playRaf=requestAnimationFrame(step)
  })
}

function autoRenderOutcomeCard(resp,q,{isPrevious=false}={}){
  const out=$('vidAutoOutcomeBox')
  out.hidden=false
  out.replaceChildren()

  if(isPrevious){
    const pb=document.createElement('div')
    pb.className='vid-prev-banner'
    pb.textContent=`Previous result (unchanged) — showing last supported question: "${q?.rawQuestion||resp.intervention_label}"`
    out.append(pb)
  }

  const head=document.createElement('div')
  head.className='vid-auto-headline'
  head.textContent=resp.headline
  out.append(head)

  const note=document.createElement('div')
  note.className='vid-meta'
  note.textContent=resp.explanation_note
  out.append(note)

  if(resp.poor_fit_limitation&&resp.poor_fit_note){
    const pf=document.createElement('div')
    pf.className='vid-scope-tag exploratory'
    pf.textContent=resp.poor_fit_note
    out.append(pf)
  }

  if(resp.displayed_forecasts.length>=2){
    const grid=document.createElement('div')
    grid.className='vid-disagree-grid'
    for(const f of resp.displayed_forecasts){
      const c=document.createElement('div')
      const cls=f.terminal_state==='edge_exit'?'fall':(f.terminal_state==='still_moving'?'moving':'stop')
      c.className='vid-outcome-card '+cls
      const t=document.createElement('div');t.className='vid-outcome-title';t.textContent=f.title
      const v=document.createElement('div');v.className='vid-outcome-verdict';v.textContent=f.verdict
      const a=document.createElement('div');a.className='vid-outcome-asm';a.textContent=f.assumption
      c.append(t,v,a)
      grid.append(c)
    }
    out.append(grid)
  }

  if(resp.metric_scale_prompt){
    const mp=document.createElement('div')
    mp.className='vid-scope-tag'
    mp.textContent=resp.metric_scale_prompt
    out.append(mp)
  }

  if(resp.needs_extra_observation&&resp.extra_observation_hint){
    const hint=document.createElement('div')
    hint.className='vid-meta'
    hint.style.color='#0f766e'
    hint.style.fontWeight='600'
    hint.textContent=resp.extra_observation_hint
    out.append(hint)
  }

  const an=autoState.analysis
  const inf=resp.inferred_summary||{}
  const sp=inf.internal_split_track_check||{}
  const diagLines=(resp.diagnostic_explanations||[]).map(
    d=>`Excluded diagnostic (${d.id}): ${d.rejection_reason||'failed Clip 1 evidence compatibility'}`
  )
  const compatLines=(resp.all_explanations||[]).map(
    e=>`Compatible (${e.id}): Clip 1 mean ${(e.obs_mean_err_frac*100).toFixed(1)}% / end ${(e.obs_end_err_frac*100).toFixed(1)}% -> ${e.terminal_state} @ ${e.sim_duration_s}s`
  )
  out.append(vidBuildTechDisclosure('What Afterimage inferred (method, fit & limits)',[
    `Forecasting method: ${resp.forecasting_method||'planar_2d_relative_kinematics'} (Neural v6: ${inf.neural_v6_status||'not_used_in_relative_mode_scale_unknown'})`,
    `Applied intervention: speed ×${resp.intervention_applied?.speed_scale ?? 1} · angle ${resp.intervention_applied?.angle_delta_deg ?? 0}° · friction ×${resp.intervention_applied?.friction_scale ?? 1}`,
    `Surface geometry: ${an?.plane?.mode||'unknown'} (${an?.plane?.reason||''}) · scale known: ${resp.scale_known?'yes':'no (relative only)'}`,
    `Observed clip: ${an?.trackedPx?.length||0} frames, ${(an?.durationS||0).toFixed(2)} s, release #${(an?.releaseIdx||0)+1}, auto-finished duration ${resp.horizon_s} s (cap ${resp.max_sim_s||12} s)`,
    `Inferred slowdown: ${inf.has_local_slowdown?`localized rough zone (base ${inf.a_base}, extra +${inf.a_extra} ${resp.units}/s²)`:`uniform resistance (${inf.a_uniform} ${resp.units}/s²)`}`,
    ...compatLines,
    ...diagLines,
    `Internal split-track check (t=${sp.split_time_s} s): early-uniform err ${sp.early_uniform_forward_err}, full-uniform ${sp.full_uniform_fit_err}, piecewise ${sp.piecewise_local_fit_err} (${sp.note})`,
    `Friction telemetry: ${autoState.requiredInputs} user input(s), ${autoState.elapsedToFirstPreviewMs??0} ms to first preview`,
  ]))
}

async function autoRunQuestion(questionText,{animate=true,allowDefault=false}={}){
  if(!autoState.analysis||autoState.busy)return
  autoStopPlay()
  vidShowError('')
  autoState.busy=true
  $('vidAutoAskBtn').disabled=true
  $('vidAutoReplayBtn').disabled=true
  try{
    const q=parseVideoQuestion(questionText,{allowDefault})
    const interpEl=$('vidAutoInterp')
    const unsupEl=$('vidAutoUnsupportedBox')
    $('vidAutoQuestionInput').value=q.rawQuestion
    document.querySelectorAll('.vid-q-chip').forEach(btn=>{
      btn.classList.toggle('active',q.supported&&btn.dataset.q===q.rawQuestion)
    })

    // Show parsed interpretation BEFORE simulation/replay!
    interpEl.hidden=false
    if(!q.supported){
      autoState.lastRejectedQuestion=q
      interpEl.textContent=`Unsupported question: "${q.rawQuestion}" (no simulation run)`
      unsupEl.hidden=false
      unsupEl.replaceChildren()
      const msg=document.createElement('div')
      msg.textContent=q.reason
      unsupEl.append(msg)
      if(q.suggestedAlternative){
        const altRow=document.createElement('div')
        altRow.className='row'
        const altBtn=document.createElement('button')
        altBtn.type='button'
        altBtn.className='small solid'
        altBtn.textContent=`Try: "${q.suggestedAlternative}"`
        altBtn.onclick=()=>autoRunQuestion(q.suggestedAlternative,{animate:true,allowDefault:false})
        altRow.append(altBtn)
        unsupEl.append(altRow)
      }
      // Preserve existing previous result and visibly label it as previous so user is never misled!
      if(autoState.originalQuestionResult){
        autoState.overlayView='original'
        autoRenderOutcomeCard(autoState.originalQuestionResult,autoState.lastQuestion,{isPrevious:true})
      }
      return
    }

    autoState.lastRejectedQuestion=null
    autoState.lastQuestion=q
    autoState.overlayView='original'
    unsupEl.hidden=true
    unsupEl.replaceChildren()
    interpEl.textContent=`Interpreted as: ${q.interpretation}`

    const an=autoState.analysis
    const resp=await callApi({
      op:'auto_explore_video',
      obs_path_xz:an.trackedPlaneXZ,
      obs_timestamps:an.timestamps,
      obs_start_xz:an.startPlaneXZ,
      obs_raw_prefix_vel_xz:an.rawPrefixVelXZ,
      plane_mode:an.plane.mode,
      plane_bounds:[an.plane.widthUnits,an.plane.depthUnits],
      scale_known:Boolean(an.plane.scaleKnown),
      intervention:{
        speed_scale:q.speedScale,
        angle_delta_deg:q.angleDeltaDeg,
        friction_scale:q.frictionScale,
        asks_metric_units:q.asksMetricUnits,
        label:q.label,
      },
    })
    autoState.lastResult=resp
    autoState.originalQuestionResult=resp
    if(autoState.elapsedToFirstPreviewMs==null&&autoState.tDropStart!=null){
      autoState.elapsedToFirstPreviewMs=Math.round(performance.now()-autoState.tDropStart)
    }

    autoRenderOutcomeCard(resp,q,{isPrevious:false})

    const hasForecasts=Array.isArray(resp.displayed_forecasts)&&resp.displayed_forecasts.length>0
    $('vidAutoReplayBtn').disabled=!hasForecasts
    $('vidAutoClip2Box').hidden=false
    if(animate&&hasForecasts){
      await autoPlayForecast()
    }else{
      autoRedraw(an.releaseIdx,{
        playTimeS:hasForecasts?resp.horizon_s:null,
        bannerText:hasForecasts?`${resp.intervention_label} · ready`:'No compatible flat-surface fit for this clip',
      })
    }
  }catch(err){
    vidShowError(err.message||String(err))
  }finally{
    autoState.busy=false
    $('vidAutoAskBtn').disabled=false
    $('vidAutoReplayBtn').disabled=!(autoState.originalQuestionResult?.displayed_forecasts?.length)
  }
}

async function autoFinishAnalysis(selectedSeed=null){
  if(!autoState.decoded)return
  autoState.busy=true
  vidShowError('')
  $('vidAutoAmbigBox').hidden=true
  $('vidAutoStatus').hidden=false
  $('vidAutoStatus').textContent='Tracking motion & inferring plausible surface physics…'
  try{
    const an=await analyzeVideoAutomatic(autoState.decoded,{selectedSeed})
    if(an.status==='ambiguous_object'){
      autoState.ambiguousCandidates=an.candidates
      autoState.ambiguousBg=an.bg
      autoState.analysis=null
      $('vidAutoAmbigBox').hidden=false
      $('vidAutoAmbigText').textContent=an.reason
      $('vidAutoStatus').textContent='Tap one of the highlighted moving objects (#1, #2…) on the video.'
      autoRedraw(an.candidates[0]?.firstFrameIdx||0,{bannerText:'TAP THE OBJECT YOU WANT TO SIMULATE'})
      return
    }
    autoState.ambiguousCandidates=null
    autoState.ambiguousBg=null
    autoState.analysis=an
    const planeTag=an.plane.mode==='plane_relative'
      ?'Relative tabletop plane detected (metres not assumed)'
      :'Image-space relative preview (table edges not visible)'
    $('vidAutoStatus').textContent=`Tracked ${an.trackedPx.length} frames automatically · ${planeTag}`
    $('vidAutoQuestionBox').hidden=false
    autoState.busy=false
    await autoRunQuestion($('vidAutoQuestionInput').value||'What if I slide it 20% faster?',{animate:true,allowDefault:true})
  }catch(err){
    vidShowError(err.message||String(err))
    $('vidAutoStatus').textContent='Could not analyze this video automatically.'
  }finally{
    autoState.busy=false
  }
}

async function autoLoadVideoFile(file){
  if(!file)return
  vidStopPlay();autoStopPlay()
  vidShowError('')
  autoState.busy=true
  autoState.tDropStart=performance.now()
  autoState.elapsedToFirstPreviewMs=null
  autoState.requiredInputs=0
  autoState.decoded=null
  autoState.analysis=null
  autoState.ambiguousCandidates=null
  autoState.lastQuestion=null
  autoState.lastRejectedQuestion=null
  autoState.lastResult=null
  autoState.originalQuestionResult=null
  autoState.lastClip2Check=null
  autoState.overlayView='original'
  $('vidAutoQuestionBox').hidden=true
  $('vidAutoInterp').hidden=true
  $('vidAutoUnsupportedBox').hidden=true
  $('vidAutoOutcomeBox').hidden=true
  $('vidAutoClip2Box').hidden=true
  $('vidAutoClip2Result').hidden=true
  $('vidAutoClip2Input').value=''
  $('vidAutoAmbigBox').hidden=true
  $('vidAutoStatus').hidden=false
  $('vidAutoStatus').textContent=`Reading ${file.name} locally…`
  try{
    autoState.decoded=await decodeLocalVideo(file)
    // Record EVERY loaded Clip 1 in the unified session exposure registry!
    vidMarkClipExposed(vidClipKey(autoState.decoded),'loaded_as_demonstration_clip1')
    autoState.busy=false
    await autoFinishAnalysis(null)
  }catch(err){
    autoState.busy=false
    vidShowError(err.message||String(err))
    $('vidAutoStatus').textContent='Failed to decode video locally.'
  }
}

async function autoCheckClip2(file){
  if(!file||!autoState.analysis||autoState.busy)return
  autoStopPlay()
  vidShowError('')
  autoState.busy=true
  const out=$('vidAutoClip2Result')
  out.hidden=true
  out.replaceChildren()
  try{
    const an=autoState.analysis
    const dec2=await decodeLocalVideo(file)
    const sha2=vidClipKey(dec2)
    const isSameAsClip1=sha2===an.contentSha256
    const priorRec=sha2?vidState.exposedClips[sha2]:null
    const alreadySeen=Boolean(priorRec?.exposed)
    const exposureReason=isSameAsClip1
      ?'same_clip_as_current_clip1'
      :(alreadySeen?(priorRec.reason||'seen_earlier_in_session'):null)
    const attemptKind=isSameAsClip1?'evidence_reconstruction':(alreadySeen?'exploratory_rerun':'blind_first_attempt')

    // Strictly causal forward-only prefix scan using Clip 1's appearance template + frame-0 camera alignment!
    const pref2=await trackAutoPrefixBlind(dec2,an.plane,an.bg,{
      template:an.template||null,
      clip1StartPx:an.clip1StartPx||null,
      excludeBox:an.excludeBox||null,
    })

    // Freeze matched-launch forecasts BEFORE revealing or tracking Clip 2 suffix!
    const predResp=await callApi({
      op:'auto_explore_video',
      obs_path_xz:an.trackedPlaneXZ,
      obs_timestamps:an.timestamps,
      obs_start_xz:an.startPlaneXZ,
      obs_raw_prefix_vel_xz:an.rawPrefixVelXZ,
      plane_mode:an.plane.mode,
      plane_bounds:[an.plane.widthUnits,an.plane.depthUnits],
      scale_known:Boolean(an.plane.scaleKnown),
      query_start_xz:pref2.startPlaneXZ,
      query_vel_xz:pref2.rawPrefixVelXZ,
      intervention:{speed_scale:1.0,angle_delta_deg:0.0,friction_scale:1.0,label:`Matched launch (${file.name})`},
    })
    const preselectedId=predResp.best_supported_id||predResp.all_explanations?.[0]?.id||null
    const preselectedObj=(predResp.all_explanations||[]).find(e=>e.id===preselectedId)||null

    // Mark clip exposed in unified session registry BEFORE revealing suffix!
    vidMarkClipExposed(sha2,isSameAsClip1?'rechecked_as_clip2_same_as_clip1':'revealed_in_auto_clip2_check')

    // Track full Clip 2 trajectory AFTER matched-launch forecasts are frozen using Clip 1's appearance template!
    const fullFrames=dec2.frames.slice(pref2.releaseIdx)
    const fullTsAbs=dec2.timestamps.slice(pref2.releaseIdx)
    let rawPoints2=null,trackMeanConf2=1.0,trackMinConf2=1.0,trackedFrac2=1.0
    if(an.template&&an.template.norm>=80&&pref2.releaseRawPt){
      const t2=trackSequenceWithTemplate(fullFrames,dec2.W,dec2.H,an.template,0,pref2.releaseRawPt.x,pref2.releaseRawPt.y)
      rawPoints2=t2.points
      trackMeanConf2=t2.meanConf
      trackMinConf2=t2.minConf
      trackedFrac2=t2.trackedFrac
    }else{
      const got2=await watch(async i=>fullFrames[i],fullFrames.length,dec2.W,dec2.H,{empty:an.bg,tell:()=>{}})
      rawPoints2=got2.points
    }
    const trackingLost=Boolean(trackMeanConf2<0.52||trackedFrac2<0.45)

    const alignedDx=pref2.camShift?.applied?pref2.camShift.dx:0
    const alignedDy=pref2.camShift?.applied?pref2.camShift.dy:0
    const measXZ=[],measTs=[],measPx=[]
    for(let i=0;i<rawPoints2.length;i++){
      const p=rawPoints2[i]
      if(!p)continue
      const ax=p.x-alignedDx
      const ay=p.y-alignedDy
      const wp=applyHomography(an.plane.H_px_to_plane,[ax,ay])
      if(!wp||!Number.isFinite(wp[0])||!Number.isFinite(wp[1]))continue
      measXZ.push(wp)
      measTs.push(Number((fullTsAbs[i]-pref2.tRelease).toFixed(4)))
      measPx.push([ax,ay])
    }

    // Determine observed Clip 2 terminal state SEPARATELY from last common sample error!
    let obsTerminalState='unknown',obsFinalSpeed=0
    const obsEndT=measTs.at(-1)||0
    if(measXZ.length>=3){
      let j=measXZ.length-2
      while(j>0&&obsEndT-measTs[j]<0.12)j--
      const dtTail=Math.max(1e-3,obsEndT-measTs[j])
      obsFinalSpeed=Math.hypot(measXZ.at(-1)[0]-measXZ[j][0],measXZ.at(-1)[1]-measXZ[j][1])/dtTail
      const ex=measXZ.at(-1)[0],ez=measXZ.at(-1)[1]
      const nearEdge=an.plane.mode!=='image_relative'&&(
        ex<0.02*an.plane.widthUnits||ex>0.98*an.plane.widthUnits||
        ez<0.02*an.plane.depthUnits||ez>0.98*an.plane.depthUnits
      )
      if(nearEdge&&obsFinalSpeed>0.03*an.plane.widthUnits)obsTerminalState='edge_exit'
      else if(obsFinalSpeed<=0.03*an.plane.widthUnits)obsTerminalState='rest'
      else obsTerminalState='still_moving'
    }

    // Score ONLY evidence-compatible explanations on ONE exact shared post-prefix time mask (withheld if object lost!)
    const exps=(predResp.all_explanations||[]).filter(e=>e.evidence_compatible===true)
    const tCommonHi=exps.length?Math.min(obsEndT,...exps.map(e=>e.timestamps.at(-1)||0)):0
    const maskIdx=[]
    for(let i=0;i<measTs.length;i++){
      if(measTs[i]>pref2.prefixCutoffS+1e-6&&measTs[i]<=tCommonHi+1e-6)maskIdx.push(i)
    }
    const scorable=!trackingLost&&maskIdx.length>0&&exps.length>0
    const unscorableReason=trackingLost
      ?`Lost visual lock on the object during Clip 2 (template confidence ${(trackMeanConf2*100).toFixed(0)}%, tracked ${(trackedFrac2*100).toFixed(0)}%) — score withheld.`
      :(!exps.length
        ?'No flat-surface model fit Clip 1 closely enough to score Clip 2 as a compatible forecast.'
        :`No common post-prefix time window after t = ${pref2.prefixCutoffS.toFixed(2)} s.`)
    const commonEndT=scorable?measTs[maskIdx.at(-1)]:null
    const truncatedBeforeClipEnd=Boolean(scorable&&commonEndT!=null&&obsEndT-commonEndT>0.05)

    const interpXZ=(path,ts,t)=>{
      if(t<=ts[0])return path[0]
      if(t>=ts.at(-1))return path.at(-1)
      let lo=0,hi=ts.length-1
      while(hi-lo>1){const m=(lo+hi)>>1;if(ts[m]<=t)lo=m;else hi=m}
      const a=(t-ts[lo])/Math.max(1e-6,ts[hi]-ts[lo])
      return [path[lo][0]+a*(path[hi][0]-path[lo][0]),path[lo][1]+a*(path[hi][1]-path[lo][1])]
    }
    const scored=scorable?exps.map(e=>{
      let sumE=0,endE=0
      for(const mi of maskIdx){
        const p=interpXZ(e.path_xz,e.timestamps,measTs[mi])
        const d=Math.hypot(measXZ[mi][0]-p[0],measXZ[mi][1]-p[1])
        sumE+=d;endE=d
      }
      const meanE=sumE/maskIdx.length
      return {
        id:e.id,title:e.title,predicted_fall:e.predicted_fall,terminal_state:e.terminal_state,
        is_preselected:e.id===preselectedId,
        end_frac:Number((endE/Math.max(1e-4,an.plane.widthUnits)).toFixed(4)),
        mean_frac:Number((meanE/Math.max(1e-4,an.plane.widthUnits)).toFixed(4)),
        samples:maskIdx.length,
      }
    }).sort((a,b)=>a.end_frac-b.end_frac):[]

    const preselectedScore=scored.find(s=>s.id===preselectedId)||null
    const closestScore=scored[0]||null

    // Separate check: did Clip 2's actual launch speed meet the original question's speed premise?
    const v1Spd=Math.hypot(an.rawPrefixVelXZ[0],an.rawPrefixVelXZ[1])
    const v2Spd=Math.hypot(pref2.rawPrefixVelXZ[0],pref2.rawPrefixVelXZ[1])
    const actualSpeedRatio=v1Spd>1e-5?Number((v2Spd/v1Spd).toFixed(3)):null
    const askedSpeedScale=autoState.lastQuestion?.speedScale??null
    let speedPremiseMet=null,premiseSummary=null
    if(actualSpeedRatio!=null&&askedSpeedScale!=null){
      const relDiff=Math.abs(actualSpeedRatio-askedSpeedScale)/Math.max(0.1,askedSpeedScale)
      speedPremiseMet=relDiff<=0.12
      const askedPct=Math.round((askedSpeedScale-1)*100)
      const actPct=Math.round((actualSpeedRatio-1)*100)
      const fmtPct=p=>p===0?'same speed':(p>0?`+${p}%`:`${p}%`)
      premiseSummary=speedPremiseMet
        ?`Original speed premise met: asked for ${fmtPct(askedPct)} (×${askedSpeedScale.toFixed(2)}), Clip 2 launched at ${fmtPct(actPct)} (×${actualSpeedRatio.toFixed(2)}).`
        :`Original speed premise not met: asked for ${fmtPct(askedPct)} (×${askedSpeedScale.toFixed(2)}), but Clip 2 launched at ${fmtPct(actPct)} (×${actualSpeedRatio.toFixed(2)}). Matched-launch score below uses Clip 2's actual launch.`
    }

    // Separate check: observed stop vs preselected predicted stop AND repeat-Clip-1-displacement baseline!
    let observedVsPredictedStopFrac=null
    if(!trackingLost&&obsTerminalState==='rest'&&preselectedObj?.terminal_state==='rest'&&measXZ.length&&preselectedObj.end_xz){
      const dStop=Math.hypot(measXZ.at(-1)[0]-preselectedObj.end_xz[0],measXZ.at(-1)[1]-preselectedObj.end_xz[1])
      observedVsPredictedStopFrac=Number((dStop/Math.max(1e-4,an.plane.widthUnits)).toFixed(4))
    }
    let repeatDispStopFrac=null,repeatDispEndXZ=null
    if(!trackingLost&&an.trackedPlaneXZ.length>=2&&measXZ.length>=2){
      const c1Start=an.trackedPlaneXZ[0],c1End=an.trackedPlaneXZ.at(-1)
      repeatDispEndXZ=[
        Number((pref2.startPlaneXZ[0]+(c1End[0]-c1Start[0])).toFixed(5)),
        Number((pref2.startPlaneXZ[1]+(c1End[1]-c1Start[1])).toFixed(5)),
      ]
      const dRep=Math.hypot(measXZ.at(-1)[0]-repeatDispEndXZ[0],measXZ.at(-1)[1]-repeatDispEndXZ[1])
      repeatDispStopFrac=Number((dRep/Math.max(1e-4,an.plane.widthUnits)).toFixed(4))
    }

    // NEVER overwrite autoState.originalQuestionResult / autoState.lastResult!
    autoState.lastClip2Check={
      fileName:file.name,
      contentSha256:sha2,
      attempt_kind:attemptKind,
      exposure_reason:exposureReason,
      scorable,
      tracking_lost:trackingLost,
      track_mean_conf:trackMeanConf2,
      track_min_conf:trackMinConf2,
      tracked_frac:trackedFrac2,
      cam_shift:pref2.camShift,
      shared_samples:maskIdx.length,
      release_idx:pref2.releaseIdx,
      cutoff_idx:pref2.cutoffIdx,
      prefix_cutoff_s:pref2.prefixCutoffS,
      max_frame_index_read:pref2.maxFrameIndexRead,
      delayed_release_used:Boolean(pref2.delayedReleaseUsed),
      measured_launch_vel_xz:pref2.rawPrefixVelXZ,
      measured_start_xz:pref2.startPlaneXZ,
      actual_speed_ratio_vs_clip1:actualSpeedRatio,
      asked_speed_scale:askedSpeedScale,
      speed_premise_met:speedPremiseMet,
      premise_summary:premiseSummary,
      observed_vs_predicted_stop_frac:observedVsPredictedStopFrac,
      repeat_displacement_stop_frac:repeatDispStopFrac,
      repeat_displacement_end_xz:repeatDispEndXZ,
      common_end_s:commonEndT,
      observed_end_s:Number(obsEndT.toFixed(3)),
      truncated_before_clip_end:truncatedBeforeClipEnd,
      observed_terminal_state:obsTerminalState,
      observed_final_speed_units_s:Number(obsFinalSpeed.toFixed(4)),
      preselected_id:preselectedId,
      preselected_score:preselectedScore,
      closest_after_reveal:closestScore,
      pre_reveal_decision_mode:predResp.decision_mode,
      pre_reveal_headline:predResp.headline,
      original_question_preserved:autoState.lastQuestion?.rawQuestion||null,
      predResp,
      measuredClip2Px:measPx,
      scored,
    }
    autoState.overlayView='clip2'
    autoRedraw(an.releaseIdx,{
      playTimeS:predResp.horizon_s,
      measuredClip2Px:measPx,
      measuredClip2TerminalState:obsTerminalState,
      bannerText:`MATCHED-LAUNCH CLIP 2 CHECK · ${attemptKind==='blind_first_attempt'?'BLIND':'NOT BLIND'}`,
    })

    out.hidden=false
    const tag=document.createElement('div')
    tag.className='vid-scope-tag '+(attemptKind==='blind_first_attempt'?'real':'exploratory')
    tag.textContent=attemptKind==='evidence_reconstruction'
      ?'IN-SAMPLE RECONSTRUCTION (current Clip 1 recording — NOT held-out)'
      :(attemptKind==='exploratory_rerun'
        ?`NOT BLIND · ALREADY SEEN IN THIS SESSION (${exposureReason||'prior exposure'})`
        :'BLIND 2ND-CLIP CHECK (strictly causal prefix-only scan)')
    out.append(tag)

    const camAlignTxt=pref2.camShift?.applied
      ?` Camera aligned by (${pref2.camShift.dx.toFixed(1)}, ${pref2.camShift.dy.toFixed(1)}) px from frame 0.`
      :''
    const scopeNote=document.createElement('div')
    scopeNote.className='vid-meta'
    scopeNote.textContent=
      `Matched-launch check: re-forecasted from Clip 2's ${pref2.prefixCutoffS.toFixed(2)} s release prefix ` +
      `(separate from your original "${autoState.lastQuestion?.rawQuestion||'what-if'}" forecast).` +
      (pref2.delayedReleaseUsed?` Delayed release detected at frame #${pref2.releaseIdx+1}; scoring excludes frames <= #${pref2.cutoffIdx+1}.`:'') +
      camAlignTxt
    out.append(scopeNote)

    const toggleRow=document.createElement('div')
    toggleRow.className='vid-overlay-toggle'
    const btnOrig=document.createElement('button')
    btnOrig.type='button';btnOrig.className='small';btnOrig.textContent='View original forecast'
    const btnC2=document.createElement('button')
    btnC2.type='button';btnC2.className='small solid';btnC2.textContent='View Clip 2 check'
    const syncToggle=()=>{
      const isOrig=autoState.overlayView==='original'
      btnOrig.classList.toggle('solid',isOrig)
      btnC2.classList.toggle('solid',!isOrig)
    }
    btnOrig.onclick=()=>{
      autoState.overlayView='original';syncToggle()
      const orig=autoState.originalQuestionResult
      if(orig)autoRedraw(an.releaseIdx,{playTimeS:orig.horizon_s,bannerText:`Original forecast: ${orig.intervention_label}`})
    }
    btnC2.onclick=()=>{
      autoState.overlayView='clip2';syncToggle()
      autoRedraw(an.releaseIdx,{playTimeS:predResp.horizon_s,measuredClip2Px:measPx,bannerText:`MATCHED-LAUNCH CLIP 2 CHECK · ${attemptKind==='blind_first_attempt'?'BLIND':'NOT BLIND'}`})
    }
    toggleRow.append(btnOrig,btnC2)
    out.append(toggleRow)

    const obsLabel=obsTerminalState==='rest'?'Came to rest on table':(obsTerminalState==='edge_exit'?'Reached/exited table edge':'Still moving when Clip 2 ended')
    const stopSepTxt=observedVsPredictedStopFrac!=null
      ?` · Observed vs. predicted stop: ${(observedVsPredictedStopFrac*100).toFixed(1)}% of table width`
      :''
    const preDiv=document.createElement('div')
    preDiv.className='vid-meta'
    preDiv.textContent=`Observed Clip 2 outcome: ${obsLabel} (t=${obsEndT.toFixed(2)} s)${stopSepTxt}. Frozen before reveal: ${predResp.headline}`
    out.append(preDiv)

    if(premiseSummary){
      const pmDiv=document.createElement('div')
      pmDiv.className='vid-meta'
      pmDiv.style.fontWeight='600'
      pmDiv.style.color=speedPremiseMet?'#0f766e':'#92400e'
      pmDiv.textContent=premiseSummary
      out.append(pmDiv)
    }

    if(!scorable){
      const un=document.createElement('div')
      un.className='callout'
      un.textContent=`Unscorable — ${unscorableReason}`
      out.append(un)
    }else{
      const strip=document.createElement('div')
      strip.className='vid-headline-strip'
      strip.innerHTML=
        `<div class="vid-headline-box"><span class="k">Preselected before reveal</span><span class="v">${preselectedObj?.title||preselectedId||'—'} · ${preselectedScore?(preselectedScore.end_frac*100).toFixed(1)+'%':'—'}</span></div>`+
        `<div class="vid-headline-box"><span class="k">Closest after reveal (${maskIdx.length} pts to ${commonEndT.toFixed(2)} s)</span><span class="v">${closestScore?`${closestScore.title} · ${(closestScore.end_frac*100).toFixed(1)}%`:'—'}</span></div>`
      out.append(strip)

      if(truncatedBeforeClipEnd){
        const tr=document.createElement('div')
        tr.className='vid-meta'
        tr.textContent=`Note: scored at last common sample t=${commonEndT.toFixed(2)} s (earlier than Clip 2 end t=${obsEndT.toFixed(2)} s).`
        out.append(tr)
      }

      for(let i=0;i<scored.length;i++){
        const s=scored[i]
        const r=document.createElement('div')
        r.className='cmp-row'+(i===0?' pass':'')
        const bTxt=s.is_preselected&&i===0?'PRESELECTED · CLOSEST':(s.is_preselected?'PRESELECTED':(i===0?'CLOSEST AFTER REVEAL':'EVALUATED'))
        r.innerHTML=`<div class="cmp-head"><span>${s.title} (${s.terminal_state})</span><span class="cmp-badge ${i===0?'pass':''}">${bTxt}</span></div><div class="cmp-sub">Last common sample diff: ${(s.end_frac*100).toFixed(1)}% of width · Mean: ${(s.mean_frac*100).toFixed(1)}% (${s.samples} shared pts)</div>`
        out.append(r)
      }
      if(repeatDispStopFrac!=null){
        const br=document.createElement('div')
        br.className='cmp-row baseline'
        br.innerHTML=`<div class="cmp-head"><span>Repeat Clip 1 displacement</span><span class="cmp-badge">BASELINE (0 physics)</span></div><div class="cmp-sub">Final stop diff: ${(repeatDispStopFrac*100).toFixed(1)}% of width (translates Clip 1's observed travel to Clip 2's start)</div>`
        out.append(br)
      }
    }
  }catch(err){
    vidShowError(err.message||String(err))
  }finally{
    autoState.busy=false
  }
}

$('vidAutoFileInput').onchange=async e=>{
  const f=e.target.files?.[0]
  if(f)await autoLoadVideoFile(f)
}
$('vidAutoFileInput').addEventListener('click',e=>{e.target.value=''})
const dz=$('vidAutoDropZone')
dz.addEventListener('dragover',e=>{e.preventDefault();dz.classList.add('over')})
dz.addEventListener('dragleave',()=>dz.classList.remove('over'))
dz.addEventListener('drop',async e=>{
  e.preventDefault();dz.classList.remove('over')
  const f=e.dataTransfer?.files?.[0]
  if(f)await autoLoadVideoFile(f)
})
$('vidAutoQuestionForm').onsubmit=async e=>{
  e.preventDefault()
  await autoRunQuestion($('vidAutoQuestionInput').value,{animate:true,allowDefault:false})
}
document.querySelectorAll('.vid-q-chip').forEach(btn=>{
  btn.onclick=()=>autoRunQuestion(btn.dataset.q,{animate:true,allowDefault:false})
})
$('vidAutoReplayBtn').onclick=()=>autoPlayForecast()
$('vidAutoClip2Input').onchange=async e=>{
  const f=e.target.files?.[0]
  if(f)await autoCheckClip2(f)
}
$('vidAutoClip2Input').addEventListener('click',e=>{e.target.value=''})

window.__afterimageVideo=vidState
window.__afterimageAuto=autoState

request('start',{scene_id:'corridor_split',anomaly:'rough_patch'})
