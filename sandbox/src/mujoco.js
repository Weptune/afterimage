import {$,escape} from './ui.js'
import {nativePackage,nativeRequest,portable} from './mujoco-package.js'
import {NativeView} from './mujoco-view.js'
import {ScenarioPanel} from './scenario-panel.js'
import {MuJoCoFuturesCapabilities} from './futures-backend.js'
import {FUTURES_SESSION_FORMAT,FUTURES_SESSION_VERSION,EPISTEMIC_LABELS} from './futures-store.js'

const fixed=n=>Number(n.toFixed(4)).toString()
function rows(el,names){
  const targets=names.map(name=>{
    const line=document.createElement('div')
    line.className='line'
    line.innerHTML='<span>'+escape(name)+'</span><b></b>'
    return line
  })
  $(el).replaceChildren(...(targets.length?targets:['None']))
  return values=>targets.forEach((t,i)=>t.lastChild.textContent=values[i])
}
function options(id,entries){
  $(id).replaceChildren(...entries.map(([name,value])=>new Option(name,String(value))))
}
const choices=list=>list.map((s,i)=>[s,i])
const interval=m=>Math.max(1,Math.round(1/(60*m.dt)))

// A resumed clip can start midway through a held action. Both endpoints
// remain selectable even if neither falls on a policy decision.
function handoverTicks(audit){
  const {frame_skip:skip=1,phase_offset:phase=0}=audit.controller_spec
  const ticks=[0]
  for(let t=skip-phase;t<audit.steps;t+=skip)ticks.push(t)
  ticks.push(audit.steps)
  return ticks
}

export async function openNative(app,packet,exit,demo){
  const pkg=nativePackage(packet)
  const info=await nativeRequest({
    op:'open',root:pkg.root,files:pkg.files,
    ...(pkg.calibration?{calibration:pkg.calibration}:{}),
    ...(pkg.external_policy?{external_policy:pkg.external_policy}:{})
  })
  const request=(op,params={})=>nativeRequest({op,session:info.session,...params})
  try{
    let result=info
    const m=info.model
    const stride=interval(m)
    if(demo===true||pkg.key!==undefined||pkg.noise_seed!==undefined)
      result=await request('reset',{key:demo===true?0:(pkg.key??-1),...(pkg.noise_seed!==undefined&&pkg.noise_seed!==null?{noise_seed:pkg.noise_seed}:{})})
    let policyProv=null
    if(pkg.ctrl?.length){
      if(!Array.isArray(pkg.ctrl)||pkg.ctrl.length>30000)throw Error('Invalid native control log.')
      result=await request('run',{start:0,steps:pkg.ctrl.length,stride:Math.max(stride,Math.ceil(pkg.ctrl.length/1800)),
        controller:{mode:'direct',values:pkg.ctrl[0],schedule:pkg.ctrl.map((values,tick)=>({tick,values}))}})
      const restored=await request('restore_policy',{
        ...(pkg.controller_recipe?{controller_recipe:pkg.controller_recipe}:{}),
        ...(pkg.policy_provenance?{policy_provenance:pkg.policy_provenance}:{}),
        ...(pkg.external_policy?{external_policy:pkg.external_policy}:{})
      })
      policyProv=restored.policy_provenance||null
      result={...result,...(restored.frames?.length?{frames:restored.frames}:{}),policy_provenance:policyProv}
    }
    if(pkg.final){
      const f=result.frames.at(-1)
      for(const key of ['qpos','qvel','act']){
        const expected=pkg.final[key]
        if(!Array.isArray(expected)||expected.length!==f[key].length||
          f[key].some((x,i)=>!Number.isFinite(expected[i])||Math.abs(x-expected[i])>1e-9))
          throw Error('Saved run differs from this MuJoCo replay. Check engine version and model files.')
      }
    }
    const panel=new NativePanel(app,packet,info,request,exit)
    panel.start(result,demo,{policyProv,savedAudit:pkg.audit||null,noiseSeed:pkg.noise_seed??null})
    if(pkg.scenario&&result.verification){
      $('mjClose').disabled=true
      try{await panel.scenario.restore(pkg.scenario)}
      finally{$('mjClose').disabled=false}
    }
    if(pkg.audit&&policyProv?.available&&policyProv?.verified){
      await panel.restoreSavedAudit(pkg.audit)
    }
    return panel
  }catch(e){
    request('close').catch(()=>{})
    throw e
  }
}

class NativePanel{
  constructor(app,packet,info,request,exit){
    this.packet=packet
    this.info=info
    this.request=request
    this.model=info.model
    this.view=new NativeView(app,info.model)
    this.abort=new AbortController()
    this.exit=exit
  }
  start(result,demo,opts={}){
    const m=this.model
    this.view.show()
    document.body.classList.add('native')
    const on=(id,event,fn)=>$(id).addEventListener(event,fn,{signal:this.abort.signal})
    const click=(id,fn)=>on(id,'click',fn)
    $('mjTitle').textContent=this.info.name
    $('mjInfo').textContent='v'+m.version+' · '+fixed(m.dt*1000)+' ms step · '+m.tendons+' tendons'
    $('mjCounts').innerHTML=[['Bodies',m.bodies.length-1],['Joints',m.joints.length],['Actuators',m.actuators.length],
      ['Sensors',m.sensors.length]].map(([label,n])=>'<div class="line">'+label+'<b>'+n+'</b></div>').join('')
    this.joints=rows('mjJoints',m.joints.map(j=>j.name+' · '+j.kind))
    this.forces=rows('mjForces',m.actuators.map(a=>a.name))
    this.sensors=rows('mjSensors',m.sensors.map(s=>s.name))
    options('mjKey',[['Default pose',-1],...choices(m.keys)])
    options('mjFocus',[['Whole model',-1],...choices(m.bodies.map(b=>b.name)).slice(1)])
    const dynBodies=m.bodies.map((b,i)=>({b,i})).filter(({b,i})=>i>0&&b.mass>0)
    options('mjAuditBody',dynBodies.length?dynBodies.map(({b,i})=>[b.name+' ('+fixed(b.mass)+' kg)',i]):[['No dynamic body',-1]])
    if(dynBodies.length){
      const pref=dynBodies.find(({i})=>m.driven?.includes(i))||dynBodies[0]
      $('mjAuditBody').value=String(pref.i)
    }
    const groups=[...new Set(m.geoms.map(g=>g.group))].sort()
    options('mjGroup',[['All',-1],...groups.map(k=>['Group '+k,k])])
    $('mjKey').value=String(result.key)
    const availPols=this.info.available_policies||[]
    this.availablePolicies=availPols
    this.noiseSeed=opts.noiseSeed??result.noise_seed??null
    if($('mjSeedWrap')){
      $('mjSeedWrap').hidden=!(availPols.length||this.noiseSeed!==null)
      if($('mjStartSeed')){
        const sVal=this.noiseSeed!==null?String(this.noiseSeed):''
        if(sVal&&![...$('mjStartSeed').options].some(o=>o.value===sVal))
          $('mjStartSeed').add(new Option('Seed '+sVal+' · paired start',sVal))
        $('mjStartSeed').value=sVal
      }
    }
    options('mjLearnedPolicy',availPols.length?availPols.map(p=>[p.name,p.policy_id]):[['None compatible','']])
    const settings=nativePackage(this.packet).settings
    const stored=settings&&['direct','pd','learned'].includes(settings.mode)&&
      (settings.mode==='learned'||(Array.isArray(settings.values)&&
      settings.values.length===m.actuators.length&&settings.values.every(Number.isFinite)&&
      [settings.kp,settings.kd].every(Number.isFinite)))
    const restoredLearned=opts.policyProv?.recipe?.mode==='learned'&&availPols.some(p=>p.policy_id===opts.policyProv.recipe.policy_id)
    $('mjMode').options[1].disabled=!m.actuators.some(a=>a.motor!==null)
    $('mjMode').options[2].disabled=!m.actuators.length
    $('mjMode').disabled=!m.actuators.length
    if(demo==='agent'&&availPols.length)$('mjMode').value='learned'
    else if(restoredLearned){$('mjMode').value='learned';$('mjLearnedPolicy').value=opts.policyProv.recipe.policy_id}
    else if(demo===true)$('mjMode').value='pd'
    else if(stored&&(settings.mode!=='learned'||availPols.length)){
      $('mjMode').value=settings.mode
      if(settings.mode==='learned'&&settings.policy_id&&availPols.some(p=>p.policy_id===settings.policy_id))
        $('mjLearnedPolicy').value=settings.policy_id
    }else $('mjMode').value='direct'
    $('mjKp').value=stored&&Number.isFinite(settings.kp)?settings.kp:42
    $('mjKd').value=stored&&Number.isFinite(settings.kd)?settings.kd:9
    $('mjDuration').value=demo==='agent'?2.5:demo===true?2.4:2
    $('mjSchedule').value=''
    $('mjScheduleBox').open=false
    $('mjScheduleBox').hidden=!m.actuators.length||$('mjMode').value==='learned'
    this.loadedRecording=null
    this.loadedHeldout=null
    this.pendingFitId=null
    this.pendingFitDigest=null
    this.lastHiddenRes=null
    this.activeEvidenceId=null
    this._clearHiddenP=null
    this.riskNonce=0
    this.acceptedPlan=null
    this.policyProvenance=opts.policyProv||result.policy_provenance||null
    this.activeAudit=null
    this.activeSweep=null
    this.activeHandoverSweep=null
    this.activeHandoverTick=null
    this.activeStability=null
    this.auditNonce=0
    this.auditTab='compare'
    this.auditViewMode='reactive'
    this.originalFrames=null
    this.activeBranch='original'
    if($('mjAuditDock'))$('mjAuditDock').hidden=true
    document.body.classList.remove('audit-open')
    this.invalidateAuditDerived()
    this.update(result)
    this.scenario=new ScenarioPanel(this,demo)
    this.controls(demo===true?[.72,0,0,.012]:(stored&&settings.mode!=='learned')?settings.values:null)
    on('mjLearnedPolicy','change',()=>{this.invalidateAuditDerived();this.syncLearnedMeta()})
    if($('mjLoadPolicy'))click('mjLoadPolicy',()=>{$('mjPolicyFile').value='';$('mjPolicyFile').click()})
    if($('mjPolicyFile'))on('mjPolicyFile','change',e=>this.loadExternalPolicyFiles(e.target.files))
    if($('mjLearnedErr')){
      if(this.info.external_policy_error){
        $('mjLearnedErr').textContent='Saved external policy incompatible: '+this.info.external_policy_error
        $('mjLearnedErr').hidden=false
      }else{
        $('mjLearnedErr').hidden=true
        $('mjLearnedErr').textContent=''
      }
    }
    this.fit()
    this.status(result.verification?'Replayed the saved native control log. Scrub to branch.':
      'Adjust controls, then simulate. Scrub to branch from a recorded state.')
    click('mjRun',()=>this.simulate(false))
    click('mjStep',()=>this.simulate(true))
    click('mjReset',()=>this.reset())
    click('mjClose',()=>this.exit())
    click('mjPlay',()=>this.toggle())
    click('mjSave',()=>this.save())
    click('mjLoadRec',()=>{$('mjRecFile').value='';$('mjRecFile').click()})
    on('mjRecFile','change',e=>this.loadRecordingFile(e.target.files?.[0],1))
    click('mjLoadClip2Btn',()=>{$('mjRecFile2').value='';$('mjRecFile2').click()})
    on('mjRecFile2','change',e=>this.loadRecordingFile(e.target.files?.[0],2))
    click('mjExportRec',()=>this.exportTimelineRecording())
    click('mjDemoShift',()=>this.loadDemoFixture('shift'))
    click('mjDemoTether',()=>this.loadDemoFixture('tether'))
    click('mjFitBtn',()=>this.fitRecording())
    click('mjApplyFitBtn',()=>this.applyFit())
    click('mjHiddenBtn',()=>this.checkHidden())
    click('mjExportTestBtn',()=>this.exportTestControls())
    click('mjConfBtn',()=>this.checkPlanConfidence())
    click('mjAuditRun',()=>this.runAudit())
    click('mjAuditSweep',()=>this.runAuditSweep())
    click('mjAuditHoSweep',()=>this.runAuditHandoverSweep())
    click('mjAuditFit',()=>{if(this.activeAudit)this.view.fitAudit(this.activeAudit);else this.fit()})
    click('mjAuditStabBtn',()=>this.runAuditStability('sidebar'))
    click('mjAuditDockStab',()=>this.runAuditStability('dock'))
    click('mjAuditExport',()=>this.exportAuditJson())
    click('mjAuditExit',()=>this.exitAuditView())
    if($('mjStartSeed'))on('mjStartSeed','change',()=>this.reset())
    if($('mjHandoverSlider')){
      on('mjHandoverSlider','input',()=>this.syncHandoverReadout())
      on('mjHandoverSlider','change',()=>{
        if(this.activeAudit)this.runAudit(null,this.handoverTicks[+$('mjHandoverSlider').value])
      })
    }
    for(const btn of document.querySelectorAll('#mjAuditHandoverBar .auditHoPresets button')){
      btn.addEventListener('click',()=>{
        if(!this.activeAudit)return
        this.runAudit(null,Number(btn.dataset.tick))
      },{signal:this.abort.signal})
    }
    for(const btn of document.querySelectorAll('#mjAuditDock .auditDockTabs button')){
      btn.addEventListener('click',()=>this.selectAuditTab(btn.dataset.tab),{signal:this.abort.signal})
    }
    on('mjAuditBody','change',()=>{this.invalidateAuditDerived();this.syncAuditScaleUI()})
    on('mjAuditScale','input',()=>{
      $('mjAuditScaleNum').value=Number($('mjAuditScale').value).toFixed(2)
      this.onAuditScaleEdited()
    })
    on('mjAuditScaleNum','input',()=>{
      const v=Number($('mjAuditScaleNum').value)
      if(Number.isFinite(v)&&v>=0.25&&v<=5.0)$('mjAuditScale').value=String(v)
      this.onAuditScaleEdited()
    })
    for(const btn of document.querySelectorAll('#mjAuditBox .auditPresets button')){
      btn.addEventListener('click',()=>{
        $('mjAuditScale').value=btn.dataset.scale
        $('mjAuditScaleNum').value=Number(btn.dataset.scale).toFixed(2)
        this.onAuditScaleEdited()
      },{signal:this.abort.signal})
    }
    on('mjBranch','change',()=>this.switchBranch($('mjBranch').value))
    on('mjTrackBody','change',()=>{if(this.lastHiddenRes)this.recheckTrackedBody()})
    this.updateBranches([{id:'original',label:'Original model',active:true}])
    this.resetHiddenUI()
    this.syncAuditScaleUI()
    this.syncAuditPolicyUI()
    on('mjKey','change',()=>this.reset())
    on('mjMode','change',()=>{this.invalidatePlanRisk();this.invalidateAuditDerived();this.controls();$('mjSchedule').value=''})
    on('mjSeek','input',()=>{this.play(false);this.invalidatePlanRisk();this.seek(+$('mjSeek').value)})
    on('mjSchedule','input',()=>{this.invalidatePlanRisk();this.invalidateAuditDerived()})
    on('mjKp','input',()=>{this.invalidatePlanRisk();this.invalidateAuditDerived()})
    on('mjKd','input',()=>{this.invalidatePlanRisk();this.invalidateAuditDerived()})
    on('mjDuration','input',()=>{this.invalidatePlanRisk();this.invalidateAuditDerived()})
    on('mjFocus','change',()=>this.fit())
    on('mjGroup','change',()=>{
      const group=+$('mjGroup').value
      for(const {g,mesh} of this.view.parts)mesh.visible=group===-1||g.group===group
      this.view.app.dirty=true
    })
    window.addEventListener('pagehide',()=>this.closeSession(),{signal:this.abort.signal})
    $('mjPanel').scrollTop=$('mjMonitor').scrollTop=0
  }
  selectedLearnedPolicy(){
    const id=$('mjLearnedPolicy')?.value
    return (this.availablePolicies||[]).find(p=>p.policy_id===id)||null
  }
  syncLearnedMeta(){
    const el=$('mjLearnedMeta')
    if(!el)return
    const p=this.selectedLearnedPolicy()
    if(!p){
      el.textContent='No compatible frozen policy loaded for this model. Click "Load policy…" to attach an external .aipolicy.json bundle or policy_spec.json + .npz pair.'
      return
    }
    const sha=(p.weights_sha256||'').slice(0,12)
    const tag=p.source_kind==='external'?'External · ':''
    el.textContent=tag+p.algorithm+' · '+p.architecture+' · '+p.obs_dim+' obs → '+p.act_dim+' act · '+
      p.control_hz+' Hz (skip '+p.frame_skip+') · '+(p.source?.license||'Custom')+' · SHA-256 '+sha+'…'
  }
  loadExternalPolicyFiles(fileList){
    const files=[...(fileList||[])]
    if(!files.length)return
    const errEl=$('mjLearnedErr')
    const showErr=msg=>{
      if(errEl){errEl.textContent=msg;errEl.hidden=false}
      this.status(msg,true)
    }
    const clearErr=()=>{if(errEl){errEl.textContent='';errEl.hidden=true}}
    const readText=f=>new Promise((res,rej)=>{const r=new FileReader();r.onload=()=>res(String(r.result||''));r.onerror=()=>rej(Error('Could not read '+f.name));r.readAsText(f)})
    const readB64=f=>new Promise((res,rej)=>{const r=new FileReader();r.onload=()=>res(String(r.result||'').split(',')[1]||'');r.onerror=()=>rej(Error('Could not read '+f.name));r.readAsDataURL(f)})
    this.task(async()=>{
      clearErr()
      const jsonFile=files.find(f=>/\.json$/i.test(f.name))
      const npzFile=files.find(f=>/\.npz$/i.test(f.name))
      if(!jsonFile)return showErr('Select either a self-contained .aipolicy.json bundle or both policy_spec.json and its matching .npz weights file.')
      let parsed
      try{parsed=JSON.parse(await readText(jsonFile))}
      catch{return showErr('Invalid policy JSON in '+jsonFile.name+'.')}
      const payload=npzFile
        ?{policy_spec:parsed.spec||parsed.policy_spec||parsed,weights_npz_b64:await readB64(npzFile)}
        :parsed
      let res
      try{res=await this.request('load_policy',{policy:payload})}
      catch(e){return showErr('Incompatible policy: '+e.message)}
      if(this.closed)return
      if(!res.ok||!res.compatible){
        return showErr('Incompatible policy: '+(res.error||'Model channel or weight contract mismatch.'))
      }
      this.availablePolicies=res.available_policies||[]
      options('mjLearnedPolicy',this.availablePolicies.length?this.availablePolicies.map(p=>[p.name,p.policy_id]):[['None compatible','']])
      $('mjMode').value='learned'
      $('mjLearnedPolicy').value=res.policy.policy_id
      this.controls()
      this.invalidateAuditDerived()
      this.syncLearnedMeta()
      this.status('Loaded external policy "'+res.policy.name+'" ('+res.policy.obs_dim+' obs → '+res.policy.act_dim+' act, '+res.policy.control_hz+' Hz, SHA-256 '+(res.policy.weights_sha256||'').slice(0,12)+'…).')
    })
  }
  controls(preset){
    const m=this.model,mode=$('mjMode').value,pd=mode==='pd',learned=mode==='learned'
    $('mjGains').hidden=!pd
    if($('mjLearnedBox'))$('mjLearnedBox').hidden=!learned
    $('mjScheduleBox').hidden=!m.actuators.length||learned
    if(learned)this.syncLearnedMeta()
    $('mjNote').textContent=!m.actuators.length?'Passive dynamics. No actuators in this model.':learned?
      'Frozen deterministic policy runs locally in pure NumPy float64 at its fixed control period. Commands are recorded for independent native replay.':pd?
      'Joint targets use radians or metres. PD runs every physics step. Other channels use direct controls.':
      'Commands use the model’s actuator units and control limits.'
    $('mjActTitle').textContent=learned?'Actuators · '+m.actuators.length+' (driven by frozen policy)':'Actuators · '+m.actuators.length
    const frame=this.frames[this.index]
    this.inputs=m.actuators.map((a,i)=>{
      const joint=pd&&a.motor!==null?m.joints[a.motor]:null
      const initial=preset?.[i]??(joint?frame.qpos[joint.q]:frame.ctrl[i])
      const limits=joint?joint.limits:a.limits
      const [lo,hi]=limits??[Math.min(-1,initial),Math.max(1,initial)]
      const label=document.createElement('label')
      label.innerHTML=escape(a.name)+(joint?' · '+(joint.kind==='slide'?'m':'rad'):' · ctrl')+
        '<div class="mjInput"><input type="range" step="any"><input type="number" step="any"></div>'
      const [slider,input]=label.querySelectorAll('input')
      slider.min=lo;slider.max=hi
      input.setAttribute('aria-label',a.name)
      if(limits){input.min=lo;input.max=hi}
      slider.value=input.value=initial
      slider.disabled=input.disabled=learned
      slider.oninput=()=>{input.value=slider.value;this.invalidatePlanRisk()}
      input.oninput=()=>{slider.value=input.value;this.invalidatePlanRisk()}
      return {label,input}
    })
    $('mjControls').replaceChildren(...this.inputs.map(x=>x.label))
  }
  status(message,error=false){
    $('mjStatus').textContent=message
    $('mjStatus').classList.toggle('bad',error)
  }
  syncHiddenButtons(){
    const hasRec=Boolean(this.loadedRecording)
    const hasClip1=Boolean(this.lastHiddenRes&&this.lastHiddenRes.n_clips===1)
    $('mjFitBtn').disabled=!hasRec
    $('mjApplyFitBtn').disabled=!this.pendingFitId
    $('mjHiddenBtn').disabled=!hasRec
    $('mjLoadClip2Btn').disabled=!hasClip1
    $('mjExportTestBtn').disabled=!hasClip1
    const canAudit=Boolean(this.policyProvenance?.available&&this.policyProvenance?.verified&&+$('mjAuditBody').value>0)
    $('mjAuditRun').disabled=!canAudit
    $('mjAuditSweep').disabled=!canAudit
    $('mjAuditStabBtn').disabled=!canAudit
    $('mjAuditDockStab').disabled=!canAudit
    $('mjAuditExport').disabled=!this.activeAudit
  }
  getAuditScale(){
    const v=Number($('mjAuditScaleNum')?.value)
    if(!Number.isFinite(v)||v<0.05||v>20)throw Error('Mass scale must be between 0.05× and 20×.')
    return v
  }
  syncAuditScaleUI(){
    const raw=Number($('mjAuditScaleNum')?.value||$('mjAuditScale')?.value||1.5)
    const sc=Number.isFinite(raw)?raw:1.5
    const bid=+$('mjAuditBody')?.value
    const body=this.model?.bodies?.[bid]
    if($('mjAuditMassReadout')){
      $('mjAuditMassReadout').textContent=body&&body.mass>0
        ?body.name+': '+fixed(body.mass)+' kg → '+fixed(body.mass*sc)+' kg ('+sc.toFixed(2)+'×)'
        :'Scale: '+sc.toFixed(2)+'×'
    }
    for(const btn of document.querySelectorAll('#mjAuditBox .auditPresets button'))
      btn.classList.toggle('active',Math.abs(Number(btn.dataset.scale)-sc)<1e-6)
    this.updateAuditDockHeader()
  }
  onAuditScaleEdited(){
    this.auditNonce=(this.auditNonce||0)+1
    this.syncAuditScaleUI()
  }
  auditMatchesCurrentInputs(){
    if(!this.activeAudit)return false
    const iv=this.activeAudit.intervention
    const liveBody=+$('mjAuditBody')?.value
    const liveScale=Number($('mjAuditScaleNum')?.value)
    if(!Number.isFinite(liveScale)||liveBody!==iv.body_id||Math.abs(liveScale-iv.scale)>1e-6)return false
    const liveRules=this.scenario?.parsed?.goal?.rules||[]
    const curRules=this.activeAudit.rules||[]
    return JSON.stringify(liveRules)===JSON.stringify(curRules)
  }
  updateAuditDockHeader(){
    if(!this.activeAudit||!$('mjAuditDockSub'))return
    const iv=this.activeAudit.intervention
    const base=iv.body_name+' · '+iv.base_mass_kg.toFixed(2)+' → '+iv.intervened_mass_kg.toFixed(2)+' kg ('+iv.scale.toFixed(2)+'×)'
    if(!this.auditMatchesCurrentInputs()){
      const liveScale=Number($('mjAuditScaleNum')?.value)
      const tag=Number.isFinite(liveScale)?' · sidebar edited ('+liveScale.toFixed(2)+'×) — re-run updates':' · inputs edited — re-run updates'
      $('mjAuditDockSub').textContent=base+tag
    }else{
      $('mjAuditDockSub').textContent=base
    }
  }
  invalidateAuditDerived(){
    this.auditNonce=(this.auditNonce||0)+1
    this.activeSweep=null
    this.activeHandoverSweep=null
    this.activeStability=null
    if($('mjAuditSweepOut'))$('mjAuditSweepOut').replaceChildren()
    if($('mjAuditSweepMeta'))$('mjAuditSweepMeta').replaceChildren()
    if($('mjAuditHoOut'))$('mjAuditHoOut').replaceChildren()
    if($('mjAuditHoMeta'))$('mjAuditHoMeta').replaceChildren()
    if($('mjAuditHoCohort'))$('mjAuditHoCohort').hidden=true
    if($('mjAuditStabOut'))$('mjAuditStabOut').textContent='Click "Check stability" to evaluate 1×, 2×, and 4× physics substeps at the frozen controller update period.'
    if($('mjAuditStabBadge')){
      $('mjAuditStabBadge').className='auditPill neutral'
      $('mjAuditStabBadge').textContent='Stability: not checked'
    }
    this.updateAuditDockHeader()
  }
  selectAuditTab(tab){
    this.auditTab=tab
    $('mjAuditPaneCompare').hidden=tab!=='compare'
    if($('mjAuditPaneHandover'))$('mjAuditPaneHandover').hidden=tab!=='handover'
    $('mjAuditPaneSweep').hidden=tab!=='sweep'
    $('mjAuditPaneStab').hidden=tab!=='stability'
    for(const btn of document.querySelectorAll('#mjAuditDock .auditDockTabs button'))
      btn.classList.toggle('active',btn.dataset.tab===tab)
  }
  syncHandoverReadout(){
    const a=this.activeAudit
    if(!a||!$('mjHandoverSlider'))return
    const tk=this.handoverTicks[+$('mjHandoverSlider').value]
    const ms=Math.round(tk*a.dt*1000)
    const label=tk===0?'0 ms (full feedback)':tk>=a.steps?ms+' ms (fixed replay)':ms+' ms'
    $('mjHandoverVal').textContent=label
    $('mjHandoverSlider').setAttribute('aria-valuetext',label)
    for(const btn of document.querySelectorAll('#mjAuditHandoverBar .auditHoPresets button'))
      btn.classList.toggle('active',Number(btn.dataset.tick)===tk)
  }
  syncAuditPolicyUI(){
    const el=$('mjAuditPolicy')
    const p=this.policyProvenance
    if(p?.available&&p?.verified&&p?.recipe){
      const r=p.recipe
      const isLearned=r.mode==='learned'
      const isPd=r.mode==='pd'
      const scopeTag=p.recording_consistency==='trajectory_consistent'?'trajectory-consistent on reopen':'live captured'
      el.className='auditPolicy note '+((isPd||isLearned)?'ok':'')
      if(isLearned){
        const src=p.source_identity||{}
        const sha=(src.weights_sha256||r.weights_sha256||'').slice(0,8)
        el.textContent='Verified frozen AI policy ('+(src.policy_name||r.policy_id)+' · '+(src.control_hz||'')+' Hz · SHA-256 '+sha+'… · '+scopeTag+', steps '+p.start_tick+'–'+(p.start_tick+p.steps)+').'
      }else if(isPd){
        el.textContent='Verified PD policy (Kp '+fixed(r.kp)+', Kd '+fixed(r.kd)+' · '+scopeTag+', steps '+p.start_tick+'–'+(p.start_tick+p.steps)+'). Ready for open-loop vs reactive audit.'
      }else{
        el.textContent='Verified direct open-loop controls ('+scopeTag+', steps '+p.start_tick+'–'+(p.start_tick+p.steps)+'). No feedback loop (direct rerun matches fixed replay).'
      }
    }else if(p?.reason){
      el.className='auditPolicy note warn'
      el.textContent='Replay only: '+p.reason
    }else{
      el.className='auditPolicy note'
      el.textContent='Simulate with a controller first to capture a verified baseline policy.'
    }
    this.syncHiddenButtons()
  }
  async restoreSavedAudit(saved){
    if(!saved?.intervention)return
    try{
      $('mjAuditBody').value=String(saved.intervention.body_id)
      const sc=Number(saved.intervention.scale)
      if(sc>=0.25&&sc<=5.0)$('mjAuditScale').value=String(sc)
      $('mjAuditScaleNum').value=sc.toFixed(2)
      this.syncAuditScaleUI()
      const ht=saved.handover_tick!==undefined&&saved.handover_tick!==null?Number(saved.handover_tick):null
      const res=await this.request('audit_counterfactual',{
        start:saved.start_tick,steps:saved.steps,
        intervention:{kind:saved.intervention.kind||'body_mass_scale',body_id:saved.intervention.body_id,scale:sc},
        stride:interval(this.model),
        ...(ht!==null?{handover_tick:ht}:{}),
        ...(saved.rules?.length?{rules:saved.rules}:{}),
        ...(saved.prompt?{prompt:saved.prompt}:{})
      })
      if(!this.closed)this.applyAuditResult(res,res.runs.handover?'handover':'reactive')
    }catch(e){
      if(!this.closed)this.status('Restored replay; could not rerun saved audit: '+e.message,true)
    }
  }
  runAudit(overrideScale=null,overrideHandoverTick=undefined){
    this.task(async()=>{
      if(overrideScale!==null){
        if(overrideScale>=0.25&&overrideScale<=5.0)$('mjAuditScale').value=String(overrideScale)
        $('mjAuditScaleNum').value=Number(overrideScale).toFixed(2)
        this.syncAuditScaleUI()
      }
      const nonce=++this.auditNonce
      const bodyId=+$('mjAuditBody').value
      const scale=this.getAuditScale()
      if(!(bodyId>0))throw Error('Choose a dynamic body to intervene on.')
      const parsed=this.scenario?.parsed
      const ht=overrideHandoverTick!==undefined?overrideHandoverTick:this.activeHandoverTick
      const hoTag=ht!==null&&ht!==undefined?' · handover '+Math.round(ht*this.model.dt*1000)+' ms':''
      this.status('Running synchronized audit ('+scale.toFixed(2)+'× mass'+hoTag+')…')
      const res=await this.request('audit_counterfactual',{
        intervention:{kind:'body_mass_scale',body_id:bodyId,scale},
        stride:interval(this.model),
        ...(ht!==null&&ht!==undefined?{handover_tick:ht}:{}),
        ...(parsed?{rules:parsed.goal.rules,prompt:$('mjPrompt').value.trim()}:{})
      })
      if(this.closed||nonce!==this.auditNonce)return
      this.activeHandoverTick=ht!==undefined?ht:null
      this.activeStability=null
      $('mjAuditStabBadge').className='auditPill neutral'
      $('mjAuditStabBadge').textContent='Stability: not checked'
      $('mjAuditStabOut').textContent='Click "Check stability" to evaluate 1×, 2×, and 4× physics substeps at the frozen controller update period.'
      this.applyAuditResult(res,res.runs.handover?'handover':'reactive')
      this.selectAuditTab('compare')
      const d=res.divergence
      this.status('Counterfactual audit ready in '+Math.round(res.timings_ms.total)+' ms · '+
        (res.handover
          ?'handover @ '+Math.round(res.handover.ms)+' ms ('+(res.handover.goal_ok===null?'unscored':res.handover.goal_ok?'PASS':'FAIL')+').'
          :!res.controller_spec.reactive
            ?'open-loop direct controls (no feedback reaction).'
            :d.first_control_tick_vs_original!==null
              ?'controller reacted at tick '+d.first_control_tick_vs_original+' ('+d.first_control_ms_vs_original+' ms).'
              :'identical commands (no intervention divergence).'))
    })
  }
  runAuditHandoverSweep(){
    this.task(async()=>{
      const nonce=this.auditNonce
      const bodyId=+$('mjAuditBody').value
      const scale=this.getAuditScale()
      if(!(bodyId>0))throw Error('Choose a dynamic body first.')
      const parsed=this.scenario?.parsed
      this.status('Sweeping feedback handover delays ('+scale.toFixed(2)+'× mass)…')
      const res=await this.request('audit_handover_sweep',{
        intervention:{kind:'body_mass_scale',body_id:bodyId,scale},
        ...(parsed?{rules:parsed.goal.rules}:{})
      })
      if(this.closed||nonce!==this.auditNonce)return
      this.activeHandoverSweep=res
      $('mjAuditDock').hidden=false
      document.body.classList.add('audit-open')
      this.renderHandoverSweep(res)
      this.selectAuditTab('handover')
      this.status('Handover sweep finished in '+Math.round(res.elapsed_ms)+' ms across '+res.rows.length+' decision times. Click any row to inspect.')
    })
  }
  runAuditSweep(){
    this.task(async()=>{
      const nonce=this.auditNonce
      const bodyId=+$('mjAuditBody').value
      if(!(bodyId>0))throw Error('Choose a dynamic body to sweep.')
      const parsed=this.scenario?.parsed
      this.status('Running discrete Mass sweep across all 4 outcome regimes…')
      const res=await this.request('audit_sweep',{
        body_id:bodyId,
        ...(parsed?{rules:parsed.goal.rules}:{})
      })
      if(this.closed||nonce!==this.auditNonce)return
      this.activeSweep=res
      $('mjAuditDock').hidden=false
      this.renderAuditSweep(res)
      this.selectAuditTab('sweep')
      this.status('Mass sweep finished in '+Math.round(res.elapsed_ms)+' ms across '+res.rows.length+' scales. Click any row to inspect.')
    })
  }
  runAuditStability(_source='sidebar'){
    this.task(async()=>{
      const nonce=++this.auditNonce
      const bodyId=+$('mjAuditBody').value
      const scale=this.getAuditScale()
      if(!(bodyId>0))throw Error('Choose a dynamic body first.')
      const parsed=this.scenario?.parsed
      const rules=parsed?parsed.goal.rules:undefined
      const prompt=parsed?$('mjPrompt').value.trim():undefined
      // Bind comparison and stability strictly to the exact same audit identity:
      // if no comparison exists yet or sidebar/goal inputs changed, recompute the matching comparison first!
      if(!this.activeAudit||!this.auditMatchesCurrentInputs()){
        this.status('Updating comparison to '+scale.toFixed(2)+'× mass before checking stability…')
        const audRes=await this.request('audit_counterfactual',{
          intervention:{kind:'body_mass_scale',body_id:bodyId,scale},
          stride:interval(this.model),
          ...(this.activeHandoverTick!=null?{handover_tick:this.activeHandoverTick}:{}),
          ...(rules?{rules,prompt}:{})
        })
        if(this.closed||nonce!==this.auditNonce)return
        this.activeStability=null
        this.applyAuditResult(audRes,audRes.runs.handover?'handover':'reactive')
      }
      const bound=this.activeAudit
      const iv=bound.intervention
      const ht=bound.handover?.tick??null
      this.status('Checking numerical stability for '+iv.body_name+' ('+iv.scale.toFixed(2)+'×'+(ht!==null?' · handover '+Math.round(ht*bound.dt*1000)+' ms':'')+') across 1×, 2×, and 4× substeps…')
      const res=await this.request('audit_stability',{
        start:bound.start_tick,steps:bound.steps,
        intervention:{kind:'body_mass_scale',body_id:iv.body_id,scale:iv.scale},
        ...(ht!==null?{handover_tick:ht}:{}),
        ...(bound.rules?.length?{rules:bound.rules}:{})
      })
      if(this.closed||nonce!==this.auditNonce)return
      if(bound.audit_identity?.key&&res.audit_identity?.key&&bound.audit_identity.key!==res.audit_identity.key){
        throw Error('Stability result did not match active comparison identity; discarded.')
      }
      this.activeStability=res
      $('mjAuditDock').hidden=false
      this.renderAuditStability(res)
      this.selectAuditTab('stability')
      const agreeTxt=res.agreement_count!==null?res.agreement_count+'/'+res.total_settings+' settings agree':'raw measurements only (no goal)'
      this.status('Numerical stability ('+iv.scale.toFixed(2)+'×): '+res.status+' ('+agreeTxt+' in '+Math.round(res.elapsed_ms)+' ms).')
    })
  }
  applyAuditResult(res,viewMode='reactive'){
    if(!this.originalFrames)this.originalFrames=this.frames
    this.activeAudit=res
    this.activeHandoverTick=res.handover?.tick??null
    this.auditViewMode=res.runs[viewMode]?viewMode:'reactive'
    $('mjAuditDock').hidden=false
    document.body.classList.add('audit-open')
    this.updateAuditDockHeader()
    const runKeys=Object.keys(res.runs)
    const allRepOk=runKeys.every(k=>res.runs[k].verification.ok)
    $('mjAuditReplayBadge').className='auditPill '+(allRepOk?'replay':'sensitive')
    $('mjAuditReplayBadge').textContent=allRepOk?'Replay: PASSED':'Replay: MISMATCH'
    if($('mjAuditHandoverBar')){
      const showHo=Boolean(res.controller_spec?.reactive)
      $('mjAuditHandoverBar').hidden=!showHo
      if(showHo){
        const ticks=this.handoverTicks=handoverTicks(res)
        $('mjHandoverSlider').max=String(ticks.length-1)
        $('mjHandoverSlider').value=String(ticks.indexOf(res.handover?.tick??0))
        const seen=new Set()
        for(const btn of document.querySelectorAll('#mjAuditHandoverBar .auditHoPresets button')){
          const target=Number(btn.dataset.hoMs)/(res.dt*1000)
          const tick=ticks.reduce((best,t)=>Math.abs(t-target)<Math.abs(best-target)?t:best)
          btn.hidden=seen.has(tick)
          seen.add(tick)
          btn.dataset.tick=String(tick)
          btn.textContent=Math.round(tick*res.dt*1000)+' ms'
        }
        this.syncHandoverReadout()
      }
    }
    this.view.showAuditPaths(res)
    this.renderAuditCards()
    this.renderAuditDivergence()
    this.renderAuditPlot(0)
    this.switchAuditPlaybackRun(this.auditViewMode,true)
    this.view.fitAudit(res)
    this.syncHiddenButtons()
  }
  switchAuditPlaybackRun(mode,jumpEnd=false){
    if(!this.activeAudit?.runs?.[mode])return
    this.auditViewMode=mode
    const frames=this.activeAudit.runs[mode].frames
    if(frames?.length){
      const prevIdx=jumpEnd?frames.length-1:Math.min(this.index,frames.length-1)
      this.frames=frames
      $('mjSeek').max=frames.length-1
      $('mjSeek').disabled=$('mjPlay').disabled=frames.length<2
      this.play(false)
      this.seek(prevIdx)
    }
    for(const el of document.querySelectorAll('#mjAuditCards .auditCard'))
      el.classList.toggle('active',el.dataset.run===mode)
  }
  exitAuditView(quiet=false){
    const curAbsTick=this.frames?.[this.index]?.abs_tick??this.frames?.[this.index]?.tick??0
    this.activeAudit=null
    this.activeHandoverTick=null
    this.view.clearPaths()
    $('mjAuditDock').hidden=true
    document.body.classList.remove('audit-open')
    if(this.originalFrames){
      this.frames=this.originalFrames
      this.originalFrames=null
      $('mjSeek').max=this.frames.length-1
      $('mjSeek').disabled=$('mjPlay').disabled=this.frames.length<2
      // Restore the closest frame matching the absolute timeline tick!
      let bestIdx=0,bestDist=Infinity
      for(let i=0;i<this.frames.length;i++){
        const dist=Math.abs((this.frames[i].tick??0)-curAbsTick)
        if(dist<bestDist){bestDist=dist;bestIdx=i}
      }
      this.play(false)
      this.seek(bestIdx)
    }
    this.syncHiddenButtons()
    if(!quiet)this.status('Returned to untouched original branch timeline (step '+(this.frames?.[this.index]?.tick??0)+').')
  }
  renderAuditCards(){
    const a=this.activeAudit
    if(!a)return
    const box=$('mjAuditCards')
    const unit=a.plot.primary_q_unit||'m'
    const isReact=Boolean(a.controller_spec?.reactive)
    const fmtVal=r=>{
      const r0=a.rules?.[0],v0=r.goal?.rows?.[0]?.value
      if(r0&&typeof v0==='number'){
        if(r0.kind==='topple')return v0.toFixed(1)+'° tilt'
        if(r0.kind==='joint')return unit==='m'?(v0*100).toFixed(2)+' cm':(v0*180/Math.PI).toFixed(1)+'°'
        if(['move','displace','near','reach','stayNear','still'].includes(r0.kind))return Math.abs(v0)>=1?v0.toFixed(2)+' m':(v0*100).toFixed(1)+' cm'
      }
      return unit==='m'?(r.final_primary*100).toFixed(2)+' cm':(r.final_primary*180/Math.PI).toFixed(1)+'°'
    }
    const items=[
      {key:'original',cls:'orig',title:'Original',sub:'1.00× world'},
      {key:'fixed_replay',cls:'fixed',title:'Fixed replay',sub:a.intervention.scale.toFixed(2)+'× · same u'},
      {key:'reactive',cls:'react',title:isReact?'Full feedback':'Direct rerun',sub:a.intervention.scale.toFixed(2)+'× · '+(isReact?'closed-loop':'open-loop')},
      ...(a.runs.handover?[{key:'handover',cls:'ho',title:'Handover @ '+Math.round(a.handover.ms)+' ms',sub:a.intervention.scale.toFixed(2)+'× · '+a.handover.decisions+' steps'}]:[]),
    ]
    box.replaceChildren(...items.map(it=>{
      const r=a.runs[it.key]
      const btn=document.createElement('button')
      btn.type='button'
      btn.className='auditCard '+it.cls+(this.auditViewMode===it.key?' active':'')
      btn.dataset.run=it.key
      const gBadge=r.goal
        ?'<span class="auditBadge '+(r.goal.ok?'pass':'fail')+'">'+(r.goal.ok?'PASS':'FAIL')+'</span>'
        :'<span class="auditBadge neutral">No goal</span>'
      const repBadge='<span class="auditBadge replay">'+(r.verification.ok?'Replay ✓':'Replay ×')+'</span>'
      const dlBadge=r.deadline?.classification==='missed_deadline_late_recovery'
        ?'<span class="auditBadge warn">Late +'+Math.round(r.deadline.late_by_ms)+' ms</span>'
        :r.deadline?.classification==='transient_overshoot'
          ?'<span class="auditBadge warn">Overshoot</span>':''
      btn.innerHTML='<div class="auditCardTitle">'+escape(it.title)+'</div>'+
        '<div class="auditCardSub">'+escape(it.sub)+'</div>'+
        '<div class="auditCardVal">'+escape(fmtVal(r))+'</div>'+
        '<div class="auditBadges">'+gBadge+repBadge+dlBadge+'</div>'
      btn.onclick=()=>this.switchAuditPlaybackRun(it.key,false)
      return btn
    }))
  }
  renderAuditDivergence(){
    const a=this.activeAudit
    if(!a)return
    const d=a.divergence,box=$('mjAuditDivergence'),spec=a.controller_spec
    const isReact=Boolean(spec.reactive)
    const isLearned=spec.mode==='learned'
    const fmtM=(tk,ms)=>tk===null?'None':'t='+ms+' ms (tick '+tk+')'
    const satO=a.runs.original.saturation,satR=a.runs.reactive.saturation
    const obsNames=isLearned
      ?(spec.observation_dim+' state channels every '+spec.frame_skip+' ticks ('+spec.control_hz+' Hz)')
      :(spec.observations_used.map(o=>o.joint_name+' (q,v)').join(', ')||'None (open-loop direct schedule)')
    const regimeMsg={
      reactive_rescues:'Reactive '+(isLearned?'AI policy':'controller')+' compensates and rescues the goal where Fixed Replay fails.',
      reactive_regresses:'Reactive feedback worsens the outcome where Fixed Replay passes.',
      both_pass:'Both Fixed Replay and Reactive satisfy the goal at this intervention.',
      both_fail:'Both Fixed Replay and Reactive fail at this intervention.',
      unscored:'Add a typed goal prompt to classify pass/fail flips.',
    }[a.regime]||''
    const dlNote=a.runs.reactive.deadline?.classification==='missed_deadline_late_recovery'
      ?'<div class="note"><b>Deadline check:</b> '+escape(a.runs.reactive.deadline.summary)+'</div>'
      :(a.runs.reactive.deadline?.summary?'<div class="note">'+escape(a.runs.reactive.deadline.summary)+'</div>':'')
    // Per-drive saturation summary (distinguishing active PD/learned drives from resting direct channels!)
    const activeDrives=satR.drives?.filter(dr=>(dr.controlled_mode==='pd'||dr.controlled_mode==='learned')&&dr.saturated_ticks>0)||[]
    const dirDrives=satR.drives?.filter(dr=>dr.controlled_mode==='direct'&&dr.saturated_ticks>0)||[]
    const satLabel=isLearned?'Policy actuators saturated':'PD drives saturated'
    const satTxt=isReact
      ?satLabel+': '+satO.pd_motors_saturated_ticks+' (orig) / '+satR.pd_motors_saturated_ticks+' (reactive) of '+satR.total_ticks+' ticks'+
        (activeDrives.length?' ['+activeDrives.map(x=>x.name+': '+x.saturated_ticks).join(', ')+']':'')+
        (dirDrives.length?' · Direct channel at bound: '+dirDrives.map(x=>x.name+' '+x.saturated_ticks+'/'+x.total_ticks).join(', '):'')
      :'Direct channels saturated: '+satO.any_actuator_saturated_ticks+'/'+satO.total_ticks+' ticks'
    const physShift=d.first_body_1mm_tick_vs_original!==null
      ?'Body ≥1 mm shift: tick '+d.first_body_1mm_tick_vs_original+' ('+d.first_body_1mm_ms_vs_original+' ms) · max '+
        (d.max_body_shift_fixed_vs_original_m*1000).toFixed(1)+' mm'
      :'Max body shift: '+(d.max_body_shift_fixed_vs_original_m*1000).toFixed(2)+' mm'
    const firstColLbl=isLearned?'Obs diverges':'Physical state'
    const firstColVal=isLearned?fmtM(d.first_observation_tick_vs_original,d.first_observation_ms_vs_original):fmtM(d.first_physical_state_tick_vs_original,d.first_physical_state_ms_vs_original)
    const agentMeta=isLearned
      ?'<div class="note"><b>'+escape(spec.policy_name)+'</b> · '+escape(spec.architecture)+' · '+(a.timings_ms?.inference?.toFixed(1)||'0.0')+' ms inference · SHA-256 '+escape((spec.weights_sha256||'').slice(0,10))+'…</div>'
      :''
    box.innerHTML='<div class="auditMilestones">'+
      '<div class="auditMile"><span>'+firstColLbl+'</span><b>'+escape(firstColVal)+'</b></div>'+
      '<div class="auditMile"><span>'+(isReact?'Policy reacts':'Policy reaction')+'</span><b>'+escape(isReact?fmtM(d.first_control_tick_vs_original,d.first_control_ms_vs_original):'N/A (open-loop)')+'</b></div>'+
      '<div class="auditMile"><span>Paths diverge</span><b>'+escape(isReact?fmtM(d.first_position_tick_vs_fixed,d.first_position_ms_vs_fixed):'None (identical u)')+'</b></div>'+
      '</div>'+
      '<div><b>'+escape(isReact?regimeMsg:'Open-loop direct schedule: no policy observations or feedback reaction.')+'</b></div>'+
      agentMeta+dlNote+
      '<div class="note">Observes: '+escape(obsNames)+' · '+escape(physShift)+'</div>'+
      '<div class="note">'+escape(satTxt)+' · num tol '+a.tolerance.toExponential(0)+'</div>'
  }
  renderAuditPlot(curRelTick=0){
    const a=this.activeAudit
    if(!a?.plot?.state_ticks?.length)return
    const p=a.plot,d=a.divergence,box=$('mjAuditPlot')
    const W=440,H1=114,H2=86,padL=38,padR=10,padT=15,padB=12
    const maxT=Math.max(1,a.steps)
    const sx=tk=>padL+(tk/maxT)*(W-padL-padR)
    const mkPoly=(ticks,vals,lo,hi,y0,h)=>{
      const span=Math.max(1e-6,hi-lo)
      return ticks.map((tk,i)=>sx(tk).toFixed(1)+','+(y0+h-((vals[i]-lo)/span)*h).toFixed(1)).join(' ')
    }
    const allQ=[...p.original_q,...p.fixed_q,...p.reactive_q,...(p.handover_q||[]),...(p.goal_target!==null?[p.goal_target]:[]),...(p.goal_band||[])]
    let qLo=Math.min(...allQ),qHi=Math.max(...allQ)
    if(qHi-qLo<1e-4){qLo-=0.05;qHi+=0.05}
    else{const m=(qHi-qLo)*0.08;qLo-=m;qHi+=m}
    const allU=[...p.original_u,...p.reactive_u,...(p.handover_u||[]),...(p.primary_u_range||[])]
    let uLo=allU.length?Math.min(...allU):-1,uHi=allU.length?Math.max(...allU):1
    if(uHi-uLo<1e-4){uLo-=0.5;uHi+=0.5}
    const qY=padT,qH=H1-padT-padB
    const uY=H1+padT,uH=H2-padT-padB
    const syQ=v=>(qY+qH-((v-qLo)/Math.max(1e-6,qHi-qLo))*qH).toFixed(1)
    const syU=v=>(uY+uH-((v-uLo)/Math.max(1e-6,uHi-uLo))*uH).toFixed(1)
    const curX=sx(Math.min(maxT,Math.max(0,curRelTick))).toFixed(1)
    const goalBandSvg=p.goal_band
      ?'<rect x="'+padL+'" y="'+syQ(p.goal_band[1])+'" width="'+(W-padL-padR)+'" height="'+Math.max(1,Number(syQ(p.goal_band[0]))-Number(syQ(p.goal_band[1]))).toFixed(1)+'" fill="#10b981" opacity="0.12"/>'
      :''
    const goalLineSvg=p.goal_target!==null
      ?'<line x1="'+padL+'" y1="'+syQ(p.goal_target)+'" x2="'+(W-padR)+'" y2="'+syQ(p.goal_target)+'" stroke="#059669" stroke-width="1.1" stroke-dasharray="4,3"/>'+
       '<text x="'+(W-padR-2)+'" y="'+(Number(syQ(p.goal_target))-3).toFixed(1)+'" text-anchor="end" font-size="8.5" fill="#047857">goal '+p.goal_target.toFixed(p.primary_q_unit==='deg'?0:2)+' '+escape(p.primary_q_unit)+'</text>'
      :''
    const reactMarker=d.first_control_tick_vs_original!==null
      ?'<line x1="'+sx(d.first_control_tick_vs_original).toFixed(1)+'" y1="'+qY+'" x2="'+sx(d.first_control_tick_vs_original).toFixed(1)+'" y2="'+(uY+uH)+'" stroke="#0f766e" stroke-width="1.1" stroke-dasharray="3,2" opacity="0.75"/>'+
       '<text x="'+(sx(d.first_control_tick_vs_original)+3).toFixed(1)+'" y="'+(qY+9)+'" font-size="8.5" fill="#0f766e">reacts t'+d.first_control_tick_vs_original+'</text>'
      :''
    const hoMarker=p.handover_tick!==undefined&&p.handover_tick!==null
      ?'<line x1="'+sx(p.handover_tick).toFixed(1)+'" y1="'+qY+'" x2="'+sx(p.handover_tick).toFixed(1)+'" y2="'+(uY+uH)+'" stroke="#7c3aed" stroke-width="1.4" stroke-dasharray="4,2"/>'+
       '<text x="'+(sx(p.handover_tick)+(p.handover_tick>maxT*0.75?-3:3)).toFixed(1)+'" y="'+(qY+20)+'" text-anchor="'+(p.handover_tick>maxT*0.75?'end':'start')+'" font-size="8.5" font-weight="600" fill="#6d28d9">handover '+Math.round(p.handover_ms)+' ms</text>'
      :''
    const limLines=p.primary_u_range?p.primary_u_range.map(lv=>
      '<line x1="'+padL+'" y1="'+syU(lv)+'" x2="'+(W-padR)+'" y2="'+syU(lv)+'" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,2"/>'
    ).join(''):''
    const qUnitTag=p.primary_q_unit?' ('+p.primary_q_unit+')':''
    const svg='<svg viewBox="0 0 '+W+' '+(H1+H2)+'" class="auditPlotSvg" aria-label="Synchronized state and command traces">'+
      goalBandSvg+goalLineSvg+
      '<text x="'+(padL+2)+'" y="'+(qY-4)+'" font-size="8.5" font-weight="600" fill="#334155">'+escape(p.primary_q_label+qUnitTag)+'</text>'+
      '<text x="'+(padL-4)+'" y="'+(qY+7)+'" text-anchor="end" font-size="8" fill="#94a3b8">'+qHi.toFixed(1)+'</text>'+
      '<text x="'+(padL-4)+'" y="'+(qY+qH)+'" text-anchor="end" font-size="8" fill="#94a3b8">'+qLo.toFixed(1)+'</text>'+
      '<line x1="'+padL+'" y1="'+(qY+qH)+'" x2="'+(W-padR)+'" y2="'+(qY+qH)+'" stroke="#e2e8f0" stroke-width="1"/>'+
      reactMarker+hoMarker+
      '<polyline fill="none" stroke="#334155" stroke-width="1.5" opacity="0.65" points="'+mkPoly(p.state_ticks,p.original_q,qLo,qHi,qY,qH)+'"/>'+
      '<polyline fill="none" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="4,2" points="'+mkPoly(p.state_ticks,p.fixed_q,qLo,qHi,qY,qH)+'"/>'+
      '<polyline fill="none" stroke="#0f766e" stroke-width="2.0" points="'+mkPoly(p.state_ticks,p.reactive_q,qLo,qHi,qY,qH)+'"/>'+
      (p.handover_q?'<polyline fill="none" stroke="#7c3aed" stroke-width="2.4" points="'+mkPoly(p.state_ticks,p.handover_q,qLo,qHi,qY,qH)+'"/>':'')+
      '<text x="'+(padL+2)+'" y="'+(uY-4)+'" font-size="8.5" font-weight="600" fill="#334155">u: '+escape(p.primary_u_label)+'</text>'+
      '<text x="'+(padL-4)+'" y="'+(uY+7)+'" text-anchor="end" font-size="8" fill="#94a3b8">'+uHi.toFixed(1)+'</text>'+
      '<text x="'+(padL-4)+'" y="'+(uY+uH)+'" text-anchor="end" font-size="8" fill="#94a3b8">'+uLo.toFixed(1)+'</text>'+
      '<line x1="'+padL+'" y1="'+(uY+uH)+'" x2="'+(W-padR)+'" y2="'+(uY+uH)+'" stroke="#e2e8f0" stroke-width="1"/>'+
      limLines+
      (p.ctrl_ticks.length?'<polyline fill="none" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="3,2" points="'+mkPoly(p.ctrl_ticks,p.original_u,uLo,uHi,uY,uH)+'"/>'+
      '<polyline fill="none" stroke="#0f766e" stroke-width="1.7" points="'+mkPoly(p.ctrl_ticks,p.reactive_u,uLo,uHi,uY,uH)+'"/>'+
      (p.handover_u?'<polyline fill="none" stroke="#7c3aed" stroke-width="2.1" points="'+mkPoly(p.ctrl_ticks,p.handover_u,uLo,uHi,uY,uH)+'"/>':''):'')+
      '<line id="mjAuditCursor" x1="'+curX+'" y1="2" x2="'+curX+'" y2="'+(H1+H2-4)+'" stroke="#315dea" stroke-width="1.5"/>'+
      '</svg>'
    box.innerHTML='<div class="auditPlotLegend"><span><i style="background:#334155"></i>Original</span><span><i style="background:#dc2626"></i>Fixed replay</span><span><i style="background:#0f766e"></i>'+(a.controller_spec.reactive?'Full feedback':'Direct rerun')+'</span>'+(p.handover_q?'<span><i style="background:#7c3aed"></i>Handover @ '+Math.round(p.handover_ms)+' ms</span>':'')+'</div>'+svg
  }
  renderHandoverSweep(res){
    const meta=$('mjAuditHoMeta'),box=$('mjAuditHoOut'),coh=$('mjAuditHoCohort')
    const nPass=res.rows.filter(r=>r.goal_ok===true).length
    const nFail=res.rows.filter(r=>r.goal_ok===false).length
    meta.innerHTML='<span class="auditBadge pass">Pass: '+nPass+'</span>'+
      '<span class="auditBadge fail">Fail: '+nFail+'</span>'+
      (res.non_monotonic?'<span class="auditBadge warn">Non-monotonic</span>':'')+
      '<span class="note">'+escape(res.note)+'</span>'
    const badge=ok=>ok===null?'—':(ok?'<span class="auditBadge pass">PASS</span>':'<span class="auditBadge fail">FAIL</span>')
    const rowsHtml=res.rows.map(r=>'<tr class="pick" data-ho-tick="'+r.handover_tick+'">'+
      '<td><b>'+Math.round(r.handover_ms)+' ms</b> ('+r.decisions+' steps)</td>'+
      '<td>'+badge(r.goal_ok)+'</td>'+
      '<td>'+r.primary_value.toFixed(3)+'</td>'+
      '<td>'+(r.first_ctrl_tick_vs_fixed!==null?'t'+r.first_ctrl_tick_vs_fixed:'—')+'</td>'+
      '<td>'+(r.replay_ok?'✓':'×')+'</td></tr>').join('')
    box.innerHTML='<table><thead><tr><th>Handover delay</th><th>Goal</th><th>Final value</th><th>First diff vs fixed</th><th>Replay</th></tr></thead><tbody>'+rowsHtml+'</tbody></table>'
    for(const tr of box.querySelectorAll('tr.pick'))
      tr.onclick=()=>this.runAudit(null,Number(tr.dataset.hoTick))
    // Exploratory 32-start multi-rate context for HalfCheetah-v3 SAC at 1.5x torso mass (explicitly labeled non-preregistered)
    const isHc15=this.policyProvenance?.recipe?.policy_id==='sb3-sac-halfcheetah-v3'&&res.intervention?.body_id===1&&Math.abs((res.intervention?.scale||0)-1.5)<1e-3
    if(coh){
      coh.hidden=!isHc15
      if(isHc15){
        coh.innerHTML='<b>32-start exploratory cohort context (HalfCheetah-v3 SAC · 1.5× torso · 8 m in 2.5 s)</b>'+
          '<div class="note">Seeds 0–31 across 100 / 200 / 400 Hz at the frozen 20 Hz policy clock. Both handover log protocols are shown: freshly rematched commands at each rate vs. the same 100 Hz recorded log. The full stability badge also checks the other columns (and can be STABLE on a consistently failed case). Seed 21 illustrates a stable contrast; Seed 0 illustrates sensitivity. Neither is a general cutoff.</div>'+
          '<table><thead><tr><th>Handover</th><th>Rematched (100/200/400 Hz)</th><th>Same 100 Hz log (100/200/400 Hz)</th><th>All rates (rematched / same)</th><th>All rates (both)</th></tr></thead><tbody>'+
          '<tr><td>0 ms / 350 ms</td><td>32, 32, 32</td><td>32, 32, 32</td><td>32/32 · 32/32</td><td>32/32</td></tr>'+
          '<tr><td>750 ms</td><td>22, 19, 22</td><td>22, 19, 14</td><td>12/32 · 9/32</td><td><b>5/32</b></td></tr>'+
          '<tr><td>1000 ms</td><td>11, 7, 10</td><td>11, 3, 3</td><td>2/32 · 1/32</td><td><b>0/32</b></td></tr>'+
          '<tr><td>1250 ms / 2500 ms</td><td>0, 0, 0</td><td>0, 0, 0</td><td>0/32 · 0/32</td><td>0/32</td></tr>'+
          '</tbody></table>'
      }
    }
  }
  renderAuditSweep(res){
    const meta=$('mjAuditSweepMeta'),box=$('mjAuditSweepOut')
    const c=res.regime_counts||{}
    meta.innerHTML='<span class="auditBadge pass">Both pass: '+(c.both_pass||0)+'</span>'+
      '<span class="auditBadge replay">Reactive rescues: '+(c.reactive_rescues||0)+'</span>'+
      '<span class="auditBadge warn">Reactive regresses: '+(c.reactive_regresses||0)+'</span>'+
      '<span class="auditBadge fail">Both fail: '+(c.both_fail||0)+'</span>'+
      ((res.non_monotonic_fixed||res.non_monotonic_reactive)?'<span class="note">Non-monotonic pass/fail regions detected — do not extrapolate between sampled scales.</span>':'')
    const badge=ok=>ok===null?'—':(ok?'<span class="auditBadge pass">PASS</span>':'<span class="auditBadge fail">FAIL</span>')
    const regLbl={both_pass:'Both pass',both_fail:'Both fail',reactive_rescues:'Reactive rescues',reactive_regresses:'Reactive regresses',unscored:'Unscored'}
    const rowsHtml=res.rows.map(r=>{
      const cls=r.regime==='reactive_rescues'?'reg-rescue':r.regime==='reactive_regresses'?'reg-regress':''
      return '<tr class="pick '+cls+'" data-scale="'+r.scale+'">'+
        '<td><b>'+r.scale.toFixed(2)+'×</b> ('+r.mass_kg.toFixed(2)+' kg)</td>'+
        '<td>'+badge(r.fixed_ok)+'</td>'+
        '<td>'+badge(r.reactive_ok)+'</td>'+
        '<td>'+escape(regLbl[r.regime]||r.regime)+'</td>'+
        '<td>'+(r.first_ctrl_tick!==null?'t'+r.first_ctrl_tick:'—')+'</td>'+
        '<td>'+(r.fixed_replay_ok&&r.reactive_replay_ok?'✓':'×')+'</td></tr>'
    }).join('')
    box.innerHTML='<table><thead><tr><th>Mass scale</th><th>Fixed</th><th>Reactive</th><th>Regime</th><th>React</th><th>Replay</th></tr></thead><tbody>'+rowsHtml+'</tbody></table>'
    for(const tr of box.querySelectorAll('tr.pick'))
      tr.onclick=()=>this.runAudit(Number(tr.dataset.scale))
  }
  renderAuditStability(res){
    const badge=$('mjAuditStabBadge')
    const cls=res.status==='STABLE'?'stable':res.status==='UNSCORED'?'neutral':'sensitive'
    badge.className='auditPill '+cls
    badge.textContent=res.agreement_count!==null
      ?'Stability: '+res.status+' ('+res.agreement_count+'/'+res.total_settings+')'
      :'Stability: '+res.status
    const box=$('mjAuditStabOut')
    const b=ok=>ok===null?'—':(ok?'<span class="auditBadge pass">PASS</span>':'<span class="auditBadge fail">FAIL</span>')
    const warnTxt=res.warnings?.length?' · '+escape(res.warnings.join(' ')):''
    let banner=''
    if(res.status==='STABLE'){
      const boxCls=res.warnings?.length?'auditWarnBox':'auditOkBox'
      banner='<div class="'+boxCls+'"><b>Numerical stability: STABLE ('+res.agreement_count+'/'+res.total_settings+' settings agree)</b> · Fixed '+res.control_hz+' Hz controller period across 1×/2×/4× physics substeps.'+warnTxt+'</div>'
    }else if(res.status==='UNSCORED'){
      banner='<div class="auditWarnBox"><b>Numerical stability: UNSCORED</b>'+warnTxt+'</div>'
    }else{
      const sameTxt=res.same_log_agreement_count!==null&&res.same_log_agreement_count!==res.agreement_count
        ?' (same-log '+res.same_log_agreement_count+'/'+res.total_settings+')':''
      banner='<div class="auditWarnBox"><b>Numerical stability: '+escape(res.status)+' ('+(res.agreement_count??0)+'/'+res.total_settings+' settings agree'+sameTxt+')</b>'+warnTxt+'</div>'
    }
    const hasHo=res.handover_tick!==undefined&&res.handover_tick!==null
    const hoLbl=hasHo?'Handover @ '+Math.round(res.handover_ms)+' ms':''
    const rows=res.settings.map(s=>{
      const allRep=s.baseline.replay_ok&&s.fixed_same_log.replay_ok&&s.fixed_rematched.replay_ok&&s.reactive.replay_ok&&
        (!hasHo||(s.handover_rematched?.replay_ok&&s.handover_same_log?.replay_ok))
      return '<tr>'+
        '<td><b>'+s.physics_hz+' Hz</b> ('+s.substeps+'× sub)</td>'+
        '<td>'+b(s.baseline.ok)+' <span class="muted">('+s.baseline.primary_value+')</span></td>'+
        '<td>'+b(s.fixed_same_log.ok)+' <span class="muted">('+s.fixed_same_log.primary_value+')</span></td>'+
        '<td>'+b(s.fixed_rematched.ok)+' <span class="muted">('+s.fixed_rematched.primary_value+')</span></td>'+
        '<td>'+b(s.reactive.ok)+' <span class="muted">('+s.reactive.primary_value+')</span></td>'+
        (hasHo?'<td>'+b(s.handover_rematched.ok)+' <span class="muted">('+s.handover_rematched.primary_value+')</span></td>'+
               '<td>'+b(s.handover_same_log.ok)+' <span class="muted">('+s.handover_same_log.primary_value+')</span></td>':'')+
        '<td>'+(allRep?'✓':'×')+'</td></tr>'
    }).join('')
    box.innerHTML=banner+
      '<table><thead><tr><th>Physics rate</th><th>Unmodified (1.0×)</th><th>Fixed (1× log)</th><th>Fixed (rematched)</th><th>Full feedback</th>'+
      (hasHo?'<th>'+escape(hoLbl)+' (matched)</th><th>'+escape(hoLbl)+' (1× log)</th>':'')+
      '<th>Replay</th></tr></thead><tbody>'+rows+'</tbody></table>'+
      '<div class="note" style="padding:6px 8px">'+escape(res.disclaimer)+'</div>'
  }
  exportAuditJson(){
    if(!this.activeAudit)return
    const curKey=this.activeAudit.audit_identity?.key||null
    const matchedStab=(this.activeStability&&curKey&&this.activeStability.audit_identity?.key===curKey)?this.activeStability:null
    const matchedSweep=(this.activeSweep&&this.activeSweep.branch===this.activeAudit.branch&&this.activeSweep.model_version===this.activeAudit.model_version&&this.activeSweep.body_id===this.activeAudit.intervention?.body_id)?this.activeSweep:null
    const matchedHoSweep=(this.activeHandoverSweep&&this.activeHandoverSweep.branch===this.activeAudit.branch&&this.activeHandoverSweep.model_version===this.activeAudit.model_version&&this.activeHandoverSweep.intervention?.body_id===this.activeAudit.intervention?.body_id&&Math.abs((this.activeHandoverSweep.intervention?.scale||0)-(this.activeAudit.intervention?.scale||0))<1e-6)?this.activeHandoverSweep:null
    const payload={
      ...this.activeAudit,
      export_scope:matchedStab?'comparison_and_stability':'comparison_only',
      stability:matchedStab,
      stability_warnings:matchedStab?(matchedStab.warnings||[]):[],
      sweep:matchedSweep,
      handover_sweep:matchedHoSweep,
    }
    this.downloadJson(this.info.name.replace(/[^a-zA-Z0-9-_]+/g,'-')+'-counterfactual-audit.json',payload)
    this.status(matchedStab
      ?'Exported full-resolution counterfactual audit JSON (comparison + matching stability & warnings).'
      :'Exported comparison-only counterfactual audit JSON (stability not checked for this setting).')
  }
  async task(fn){
    if(this.waiting)return
    this.waiting=true
    this.play(false)
    const disabled=[...document.querySelectorAll('#mjPanel :is(input,button,select,textarea),#mjScenario :is(input,select,button):not(#mjStop),#mjAuditBox :is(button,select,input),#mjAuditDock button,#mjHiddenBox :is(button,select),#mjSave,#mjPlay,#mjSeek')].filter(e=>!e.disabled)
    disabled.forEach(e=>e.disabled=true)
    try{await fn()}catch(e){if(!this.closed)this.status(e.message,true)}
    finally{
      this.waiting=false
      if(!this.closed){
        disabled.forEach(e=>e.disabled=false)
        $('mjPlay').disabled=$('mjSeek').disabled=this.frames.length<2
        this.syncHiddenButtons()
      }
    }
  }
  invalidatePlanRisk(){
    this.riskNonce=(this.riskNonce||0)+1
    this.acceptedPlan=null
    $('mjConfidence').hidden=true
  }
  resetHiddenUI(){
    this.riskNonce=(this.riskNonce||0)+1
    this.pendingFitId=null
    this.pendingFitDigest=null
    this.lastHiddenRes=null
    this.activeEvidenceId=null
    this.view.clearPaths()
    this.syncHiddenButtons()
    $('mjFitInfo').hidden=true
    $('mjHiddenRung').textContent=''
    $('mjTrackWrap').hidden=true
    $('mjHiddenList').replaceChildren()
    $('mjConfidence').hidden=true
    $('mjRecSource').textContent=this.loadedRecording
      ?'Loaded: '+this.loadedRecording.source+' ('+this.loadedRecording.ticks.length+' samples, key '+this.loadedRecording.key+
        (this.loadedRecording.version===2&&this.loadedRecording.control_encoding==='dense'?', dense ctrl':'')+')'
      :'No recording loaded. Load a recording JSON to fit or check hidden effects.'
  }
  updateBranches(branches=[]){
    const sel=$('mjBranch')
    sel.replaceChildren(...branches.map(b=>new Option(b.label+(b.controls?' · '+b.controls+' steps':''),b.id)))
    const active=branches.find(b=>b.active)
    if(active){sel.value=active.id;this.activeBranch=active.id}
  }
  downloadJson(filename,obj){
    const a=document.createElement('a')
    a.download=filename
    a.href=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}))
    a.click()
    setTimeout(()=>URL.revokeObjectURL(a.href),30000)
  }
  clearWorkerHidden(){
    this._clearHiddenP=this.request('clear_hidden').catch(()=>{})
    return this._clearHiddenP
  }
  async loadRecordingFile(file,slot){
    if(!file)return
    try{
      const raw=JSON.parse(await file.text())
      if(!raw||typeof raw!=='object'||raw.format!=='afterimage-mujoco-recording'||![1,2].includes(raw.version))
        throw Error('Unsupported recording file. Expected format "afterimage-mujoco-recording" v1 or v2.')
      if(slot===1){
        this.loadedRecording=raw
        this.loadedHeldout=null
        this.resetHiddenUI()
        this.clearWorkerHidden()
        this.status('Loaded Clip 1 recording ('+raw.source+', '+raw.ticks.length+' samples). Fit preview and Check hidden are enabled.')
      }else{
        this.runHiddenTest(raw)
      }
    }catch(e){
      if(slot===1){
        this.loadedRecording=null
        this.resetHiddenUI()
        this.clearWorkerHidden()
      }
      this.status('Invalid recording JSON: '+e.message,true)
    }
  }
  exportTimelineRecording(){
    this.task(async()=>{
      const res=await this.request('export_recording',{samples:18})
      if(this.closed)return
      this.downloadJson(this.info.name.replace(/[^a-zA-Z0-9-_]+/g,'-')+'-recording.json',res.recording)
      this.status('Exported lossless v2 recording ('+res.recording.ctrl.length+' control steps, '+res.recording.ticks.length+' samples).')
    })
  }
  loadDemoFixture(kind){
    this.task(async()=>{
      this.status('Generating isolated synthetic '+kind+' fixture on a copy…')
      const res=await this.request('export_demo_fixture',{kind})
      if(this.closed)return
      this.loadedRecording=res.recording
      this.loadedHeldout=res.heldout_recording
      this.resetHiddenUI()
      await this.request('clear_hidden').catch(()=>{})
      this.status('Loaded isolated synthetic fixture ('+res.recording.source+'). Model and timeline unchanged.')
    })
  }
  renderHidden(res){
    this.lastHiddenRes=res
    this.activeEvidenceId=res.evidence_id||null
    const sepMm=res.tracked_body?.all_bodies_max_sep_m!=null?(res.tracked_body.all_bodies_max_sep_m*1000).toFixed(1)+' mm sep':''
    const clipTag=res.n_clips===2?' · 2 clips':' · 1 clip'
    $('mjHiddenRung').textContent=res.rung_label+clipTag+(res.tracked_body?' · '+res.tracked_body.name:'')+(sepMm?' ('+sepMm+')':'')
    if(res.available_bodies?.length){
      $('mjTrackWrap').hidden=false
      options('mjTrackBody',res.available_bodies.map(b=>[b.name,b.id]))
      if(res.tracked_body)$('mjTrackBody').value=String(res.tracked_body.id)
    }
    const box=$('mjHiddenList')
    box.replaceChildren(...res.explanations.map(e=>{
      const d=document.createElement('div')
      d.className='mjHyp'+(e.ruled_out?' ruled-out':'')
      d.dataset.id=e.id
      d.innerHTML='<div class="mjHypTop"><span class="mjHypDot" style="background:'+escape(e.color)+'"></span>'+
        '<span title="'+escape(e.label)+'">'+escape(e.label)+'</span><b>'+(e.prob*100).toFixed(1)+'%</b></div>'+
        '<div class="note">'+escape(e.detail)+'</div>'
      return d
    }))
    this.view.showPaths(res.explanations,res.observed_path_mj||null)
    if(res.plan_confidence)this.renderConfidence(res.plan_confidence)
  }
  renderConfidence(c){
    const box=$('mjConfidence')
    box.hidden=false
    const bad=Boolean(c.replay_mismatch||!c.native_replay?.ok||c.should_abstain)
    box.className=bad?'warn':'ok'
    const srcLabel=c.evaluated_source==='accepted_plan'?'Accepted plan':'Edited controls'
    const natTxt=c.native_replay?.ok?'Native replay: PASS':'Native replay: FAIL'
    const dis=c.model_disagreement?c.model_disagreement.n_pass+'/'+c.model_disagreement.n_total+' alternatives pass':''
    const brk=c.breaking_assumption?'<div>'+escape(c.breaking_assumption.message)+'</div>':''
    box.innerHTML='<div><b>'+escape(srcLabel)+' · '+escape(natTxt)+'</b></div>'+
      '<div>'+escape(dis)+' · '+escape(c.evidence_quality)+'</div>'+
      '<div>'+escape(c.recommendation)+'</div>'+brk
  }
  currentRecipeAndMeta(){
    const start=this.frames[this.index].tick
    if(this.acceptedPlan&&this.acceptedPlan.start===start)
      return {start,steps:this.acceptedPlan.steps,recipe:this.acceptedPlan.recipe,evaluated_source:'accepted_plan'}
    const steps=Math.max(1,Math.round($('mjDuration').valueAsNumber/this.model.dt))
    const recipe={mode:$('mjMode').value,values:this.inputs.map(x=>x.input.valueAsNumber),
      kp:$('mjKp').valueAsNumber,kd:$('mjKd').valueAsNumber,schedule:JSON.parse($('mjSchedule').value.trim()||'[]')}
    return {start,steps,recipe,evaluated_source:'edited_controls'}
  }
  fitRecording(){
    this.task(async()=>{
      if(!this.loadedRecording)throw Error('Load a recording JSON first.')
      this.status('Previewing physical parameter fit on a copy (live model unchanged)…')
      const q={recording:this.loadedRecording,...(this.loadedHeldout?{heldout_recording:this.loadedHeldout}:{})}
      const res=await this.request('fit_recording',q)
      if(this.closed)return
      this.pendingFitId=res.fit_id
      this.pendingFitDigest=res.source?.digest||null
      const f=res.fit
      const ho=f.heldout_evaluated?' · held-out '+f.heldout_rms_before_mm.toFixed(2)+'→'+f.heldout_rms_after_mm.toFixed(2)+' mm':' · training-clip only'
      $('mjFitInfo').hidden=false
      $('mjFitInfo').textContent='Preview ('+res.source.source+'): train '+f.train_rms_before_mm.toFixed(2)+' → '+
        f.train_rms_after_mm.toFixed(2)+' mm in '+Math.round(f.fit_ms)+' ms · g×'+f.gravity_scale+' · fric×'+f.friction_scale+ho
      $('mjApplyFitBtn').disabled=false
      this.status('Fit preview ready ('+Math.round(f.fit_ms)+' ms). Live model and timeline preserved; click "Apply branch" to branch.')
    })
  }
  applyFit(){
    this.task(async()=>{
      if(!this.pendingFitId)throw Error('Run Fit preview first.')
      this.exitAuditView(true)
      const res=await this.request('apply_fit',{fit_id:this.pendingFitId,...(this.pendingFitDigest?{recording_digest:this.pendingFitDigest}:{})})
      if(this.closed)return
      this.pendingFitId=null
      this.pendingFitDigest=null
      this.acceptedPlan=null
      this.policyProvenance=null
      this.updateBranches(res.branches)
      this.resetHiddenUI()
      this.invalidateAuditDerived()
      this.update(res)
      this.syncAuditPolicyUI()
      this.status('Applied fit to new branch "'+res.branch_label+'". Original branch and controls preserved.')
    })
  }
  switchBranch(branch){
    this.task(async()=>{
      this.exitAuditView(true)
      const res=await this.request('switch_branch',{branch})
      if(this.closed)return
      this.acceptedPlan=null
      this.policyProvenance=res.policy_provenance||null
      this.updateBranches(res.branches)
      this.resetHiddenUI()
      this.invalidateAuditDerived()
      this.update(res)
      this.syncAuditPolicyUI()
      this.status('Switched to branch "'+res.branch_label+'" ('+res.controls_count+' recorded steps restored).')
    })
  }
  checkHidden(){
    this.task(async()=>{
      if(!this.loadedRecording)throw Error('Load a recording JSON first.')
      if(this._clearHiddenP)await this._clearHiddenP
      this.status('Checking surviving hidden explanations for '+this.loadedRecording.source+'…')
      const parsed=this.scenario?.parsed
      const q={recording:this.loadedRecording,selector:'new_ground'}
      if(parsed){
        const meta=this.currentRecipeAndMeta()
        q.rules=parsed.goal.rules;q.steps=meta.steps;q.start=meta.start;q.recipe=meta.recipe
      }
      const res=await this.request('check_hidden',q)
      if(this.closed)return
      this.renderHidden(res)
      $('mjLoadClip2Btn').disabled=false
      $('mjExportTestBtn').disabled=false
      this.status('Found '+res.explanations.length+' surviving explanations ('+Math.round(res.elapsed_ms)+' ms). Export test controls or load Clip 2.')
    })
  }
  recheckTrackedBody(){
    if(!this.lastHiddenRes||!this.activeEvidenceId)return
    const tb=+$('mjTrackBody').value
    this.task(async()=>{
      const res=await this.request('retrack_hidden',{track_body:tb,evidence_id:this.activeEvidenceId})
      if(this.closed)return
      this.renderHidden(res)
      this.syncHiddenButtons()
    })
  }
  exportTestControls(){
    if(!this.lastHiddenRes?.test_action)return
    this.downloadJson(this.info.name.replace(/[^a-zA-Z0-9-_]+/g,'-')+'-test-action.json',{
      format:'afterimage-test-action',version:1,model_name:this.info.name,
      key:this.key,test_action:this.lastHiddenRes.test_action
    })
    this.status('Exported full-precision suggested test controls. Execute externally and load Clip 2.')
  }
  runHiddenTest(clip2Recording){
    this.task(async()=>{
      if(!clip2Recording)throw Error('Load a Clip 2 recording JSON.')
      this.status('Comparing Clip 2 recording against original Clip 1 hypotheses…')
      const parsed=this.scenario?.parsed
      const q={recording:clip2Recording,...(this.activeEvidenceId?{evidence_id:this.activeEvidenceId}:{})}
      if($('mjTrackBody').value)q.track_body=+$('mjTrackBody').value
      if(parsed){
        const meta=this.currentRecipeAndMeta()
        q.rules=parsed.goal.rules;q.steps=meta.steps;q.start=meta.start;q.recipe=meta.recipe
      }
      const res=await this.request('run_hidden_test',q)
      if(this.closed)return
      this.renderHidden(res)
      // Encoder supports 1 or 2 clips: disable 3rd clip cleanly!
      this.syncHiddenButtons()
      this.status(res.verdict_message)
    })
  }
  checkPlanConfidence(){
    this.task(async()=>{
      const parsed=this.scenario?.parsed
      if(!parsed)throw Error('Enter a goal prompt first.')
      if(this._clearHiddenP)await this._clearHiddenP
      const nonce=this.riskNonce
      const meta=this.currentRecipeAndMeta()
      this.status('Checking '+meta.evaluated_source.replace('_',' ')+' on step '+meta.start+'…')
      const conf=await this.request('plan_confidence',{
        rules:parsed.goal.rules,steps:meta.steps,start:meta.start,
        recipe:meta.recipe,evaluated_source:meta.evaluated_source,
        ...(this.activeEvidenceId?{evidence_id:this.activeEvidenceId}:{})
      })
      if(this.closed||nonce!==this.riskNonce)return
      this.renderConfidence(conf)
      this.status(conf.recommendation)
    })
  }
  reset(){
    this.task(async()=>{
      this.exitAuditView(true)
      const seedStr=$('mjStartSeed')?.value??''
      const noise_seed=seedStr!==''?Number(seedStr):null
      let result
      try{result=await this.request('reset',{key:+$('mjKey').value,...(noise_seed!==null?{noise_seed}:{})})}
      catch(e){$('mjKey').value=String(this.key);throw e}
      if(this.closed)return
      this.noiseSeed=noise_seed
      this.acceptedPlan=null
      this.policyProvenance=null
      if(result.branches)this.updateBranches(result.branches)
      this.resetHiddenUI()
      this.invalidateAuditDerived()
      this.update(result)
      this.syncAuditPolicyUI()
      this.status(noise_seed!==null?'Reset to paired start Seed '+noise_seed+'. Controller settings retained.':'Reset to the selected native state. Controller settings retained.')
    })
  }
  simulate(single){
    this.task(async()=>{
      this.exitAuditView(true)
      const m=this.model
      const steps=single?1:Math.max(1,Math.round($('mjDuration').valueAsNumber/m.dt))
      if(!single&&$('mjDuration').valueAsNumber<=0||!Number.isFinite(steps))throw Error('Choose a positive duration.')
      const mode=$('mjMode').value
      let controller
      if(mode==='learned'){
        const pol=this.selectedLearnedPolicy()
        if(!pol)throw Error('No compatible frozen policy selected.')
        controller={mode:'learned',policy_id:pol.policy_id,weights_sha256:pol.weights_sha256,frame_skip:pol.frame_skip,
          ...(pol.spec_sha256?{spec_sha256:pol.spec_sha256}:{})}
      }else{
        const values=this.inputs.map(({input})=>{
          if(!Number.isFinite(input.valueAsNumber)||input.min&&input.valueAsNumber<+input.min||
            input.max&&input.valueAsNumber>+input.max)throw Error('Check the actuator values and limits.')
          return input.valueAsNumber
        })
        controller={mode,values,kp:$('mjKp').valueAsNumber,kd:$('mjKd').valueAsNumber,
          schedule:single?[]:JSON.parse($('mjSchedule').value.trim()||'[]')}
      }
      const start=this.frames[this.index].tick
      this.status('Simulating and verifying against a fresh MuJoCo state…')
      const result=await this.request('run',{controller,start,steps,stride:interval(m)})
      if(this.closed)return
      if(result.policy_provenance)this.policyProvenance=result.policy_provenance
      this.invalidateAuditDerived()
      this.update(result,single?result.frames.length-1:this.index)
      this.syncAuditPolicyUI()
      this.status(steps+' new steps · '+Math.round(result.ms)+' ms before verification · Changed commands replace the future from the cursor.')
      if(!single)this.play(true)
    })
  }
  update(result,index=0){
    this.verifiedScenario=null
    this.invalidatePlanRisk()
    this.scenario?.clear()
    this.originalFrames=null
    this.frames=result.frames
    this.key=result.key
    if(result.policy_provenance)this.policyProvenance=result.policy_provenance
    $('mjSeek').max=this.frames.length-1
    $('mjSeek').disabled=$('mjPlay').disabled=this.frames.length<2
    const v=result.verification
    $('mjCheck').className=v?(v.ok?'good':'bad'):''
    $('mjCheck').textContent=v?(v.ok?'Replay verified':'Replay mismatch')+' · '+v.ticks+' steps · '+v.samples+
      ' samples · max error '+Math.max(...Object.values(v.maxError)).toExponential(1)+' · '+v.contactMismatches+
      ' contact count mismatches':'Each run is replayed from the initial state with its recorded controls.'
    this.play(false)
    this.seek(index)
    if($('mjAuditPolicy'))this.syncAuditPolicyUI()
  }
  seek(index){
    this.index=index
    const f=this.frames[index],m=this.model
    this.view.pose(f)
    $('mjSeek').value=index
    $('mjTime').textContent=f.time.toFixed(3)+' s'
    const isReact=Boolean(this.activeAudit?.controller_spec?.reactive)
    const modeTag=this.activeAudit
      ?' · '+(this.auditViewMode==='original'?'Original (1.00×)':this.auditViewMode==='fixed_replay'?'Fixed replay ('+this.activeAudit.intervention.scale.toFixed(2)+'×)':this.auditViewMode==='handover'?'Handover @ '+Math.round(this.activeAudit.handover.ms)+' ms ('+this.activeAudit.intervention.scale.toFixed(2)+'×)':(isReact?'Full feedback':'Direct rerun')+' ('+this.activeAudit.intervention.scale.toFixed(2)+'×)')
      :''
    $('mjBadge').textContent='Step '+f.tick+' · '+f.contacts+' contacts'+modeTag
    if(this.activeAudit){
      const cur=$('mjAuditCursor')
      if(cur){
        const rel=f.rel_tick??Math.max(0,f.tick-this.activeAudit.start_tick)
        const sx=(38+(Math.min(this.activeAudit.steps,Math.max(0,rel))/Math.max(1,this.activeAudit.steps))*(440-38-10)).toFixed(1)
        cur.setAttribute('x1',sx);cur.setAttribute('x2',sx)
      }
    }
    this.forces(f.force.map(fixed))
    this.sensors(m.sensors.map(s=>f.sensors.slice(s.start,s.start+s.size).map(fixed).join('  ')))
    this.joints(m.joints.map(j=>f.qpos.slice(j.q,j.q+(j.kind==='free'?7:j.kind==='ball'?4:1)).map(fixed).join('  ')))
  }
  fit(dir){this.view.fit(+$('mjFocus').value,dir)}
  toggle(){if(!this.waiting&&this.frames.length>1)this.play(!this.playing)}
  play(value){
    if(value&&this.index===this.frames.length-1)this.seek(0)
    this.playing=value
    if(value){this.clock=this.frames[this.index].time;this.last=performance.now()}
    $('mjPlay').textContent=value?'Pause':'Play'
  }
  tick(t){
    if(!this.playing)return
    this.clock+=Math.max(0,t-this.last)*.001*Number($('mjRate').value)
    this.last=t
    let i=this.index
    while(i<this.frames.length-1&&this.frames[i+1].time<=this.clock)i++
    if(i!==this.index)this.seek(i)
    if(i===this.frames.length-1)this.play(false)
  }
  save(){
    this.task(async()=>{
      const trace=await this.request('trace')
      if(this.closed)return
      if(this.verifiedScenario)trace.scenario=this.verifiedScenario
      const origFrames=this.originalFrames||this.frames
      const {qpos,qvel,act}=origFrames.at(-1)
      trace.final={qpos,qvel,act}
      trace.settings={mode:$('mjMode').value,values:this.inputs.map(({input})=>input.valueAsNumber),
        kp:$('mjKp').valueAsNumber,kd:$('mjKd').valueAsNumber,
        ...($('mjMode').value==='learned'&&this.selectedLearnedPolicy()?{policy_id:this.selectedLearnedPolicy().policy_id}:{})}
      const data=portable(this.packet,this.info,origFrames[0],trace)
      // Attach shared Futures metadata envelope alongside native MuJoCo provenance (keeps all native fields intact).
      const parsed=JSON.parse(data)
      parsed.world.context.extensions.futures={
        format:FUTURES_SESSION_FORMAT,
        version:FUTURES_SESSION_VERSION,
        engine:'mujoco',
        capabilities:MuJoCoFuturesCapabilities,
        exportedAt:new Date().toISOString(),
        controllerMode:$('mjMode').value,
        reactivePolicy:Boolean(this.activeAudit?.controller_spec?.reactive||$('mjMode').value!=='direct'),
        activeBranch:this.activeBranch||'original',
        branches:[
          {
            id:'mj_original',
            parentId:null,
            label:'Original ('+$('mjMode').value+')',
            engine:'mujoco',
            epistemicLabel:origFrames.length>1?EPISTEMIC_LABELS.VERIFIED_IN_MODEL:EPISTEMIC_LABELS.SIMULATED,
            timebase:{hz:Math.round(1/this.model.dt),displayHz:60},
            steps:trace.ctrl?.length??0,
            goalText:this.verifiedScenario?.prompt??'',
          },
          ...(this.activeAudit?['fixed_replay','reactive'].map(k=>({
            id:'mj_'+k,
            parentId:'mj_original',
            label:k==='fixed_replay'?'Fixed command replay ('+this.activeAudit.intervention.scale.toFixed(2)+'×)':'Reactive closed-loop ('+this.activeAudit.intervention.scale.toFixed(2)+'×)',
            engine:'mujoco',
            editKind:k==='fixed_replay'?'fixed_command_replay':'reactive_policy_rerun',
            epistemicLabel:EPISTEMIC_LABELS.VERIFIED_IN_MODEL,
            regime:this.activeAudit.regime,
            goalOk:this.activeAudit.runs[k]?.goal?.ok??null,
          })):[]),
        ],
      }
      const a=document.createElement('a')
      a.href=URL.createObjectURL(new Blob([JSON.stringify(parsed)],{type:'application/json'}))
      a.download=this.info.name.replace(/[^a-zA-Z0-9-_]+/g,'-')+'.aiworld'
      a.click()
      setTimeout(()=>URL.revokeObjectURL(a.href),30000)
      this.status('Saved the MJCF, dependencies, start state and complete control log.'+
        (trace.scenario?' Included the verified prompt for this timeline.':''))
    })
  }
  closeSession(){this.request('close').catch(()=>{})}
  free(){
    this.closed=true
    this.abort.abort()
    this.closeSession()
    this.view.free()
    if($('mjAuditDock'))$('mjAuditDock').hidden=true
    document.body.classList.remove('audit-open')
    document.body.classList.remove('native')
  }
}
