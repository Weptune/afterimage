import {warehouseView} from './warehouse-view.js'

const $=id=>document.getElementById(id)
const view=warehouseView(bay=>request('edit',{bay}))
const history=[]
let state,selected,previous,simulation=true,busy=false,epoch=0,raf,reading,probing=false
const dist=d=>d.toFixed(2)+' m'
const mass=()=>entities().pkg_01.properties.mass_kg.value
const entities=()=>Object.fromEntries(state.world.entities.map(e=>[e.entity_id,e]))
const start=()=>request('start')
const warn=message=>{$('error').textContent=message;$('error').hidden=false}
$('error').onclick=()=>$('error').hidden=true

function stop(){cancelAnimationFrame(raf);raf=null;$('play').textContent='▶ Play'}
function seek(n){$('time').value=n;$('clock').value=(n/1000).toFixed(2)+' s';view.seek(n/2000)}
function play(){
  if(!state)return
  if(raf){stop();return}
  const t0=performance.now()-(+$('time').value%2000)
  $('play').textContent='Ⅱ Pause'
  function tick(t){
    const ms=Math.max(0,Math.min(t-t0,2000))
    seek(ms)
    if(ms<2000)raf=requestAnimationFrame(tick)
    else stop()
  }
  raf=requestAnimationFrame(tick)
}
function select(r,probe=false){
  if(busy||!r)return
  stop()
  epoch++
  selected=r;probing=probe
  $('verdict').replaceChildren()
  $('verifiedLabel').hidden=true
  $('observedLabel').hidden=!probe
  document.querySelector('.legend span').hidden=probe
  $('verify').disabled=probe
  $('compare').textContent=probe?'Show routes':'Show probe'
  const prior=previous?.routes.find(p=>p.id===r.id)
  const old=probe?state.probe_prior:prior?.path
  const now=probe?state.observed.actor_path:r.path
  const diff=old&&JSON.stringify(old)!==JSON.stringify(now)
  $('prevLabel').hidden=!diff
  view.show([[now,probe?0x98499a:0x007566,.031],...(diff?[[old,0xa55c20,.019]]:[])])
  seek(0)
  $('pick').value=r.id
  $('selection').textContent=probe?'Probe · observed motion':r.id+'  /  '+(r.hazard?'Glass crate contact':r.obstacle?'Barrier contact':r.pred_pass?'Predicted delivery':'Outside bay')+'  ·  '+dist(r.dist_m)+' from centre'
  $('selection').className=probe?'':r.pred_pass?'pass':'fail'
  $('routeInfo').textContent=probe?'Recorded probe · 2 s':('Command X / Z   '+r.action[0]+' / '+r.action[2]+' m/s'+($('backend')?.value==='neural'&&r.uncertainty_m!=null?('  ·  scale ±'+Number(r.uncertainty_m).toFixed(2)+' m · Δ-nom '+Math.round((r.invalid_prob||0)*100)+'%'+(r.approx_clearance?' · approx swept':'')):''))
  $('strip').querySelectorAll('button').forEach(btn=>btn.setAttribute('aria-pressed',String(!probe&&btn.dataset.id===r.id)))
}
function display(){
  const {world,routes,observed,inference,changes}=state
  const e=entities(),p=e.conv_01.properties
  $('kind').textContent=simulation?'SYNTHETIC WAREHOUSE':'IMPORTED SESSION'
  $('count').textContent=routes.length+' FUTURES'
  $('passCount').textContent=routes.filter(r=>r.pred_pass).length+' predicted deliveries'
  $('obsCount').textContent=world.observations.length+(world.observations.length===1?' track':' tracks')
  $('branch').textContent=(world.active_branch_id==='main'?'BASE':'BRANCH')+'  /  '+world.revision.slice(4,12).toUpperCase()
  $('mass').value=mass()
  ;[$('bx').value,$('bz').value]=[e.barrier_01.pose[0],e.barrier_01.pose[2]]
  ;[$('gx').value,$('gz').value]=state.goal.target_xz
  $('params').replaceChildren()
  for(const [key,label,unit] of [['belt_accel_x','Drive',' m/s²'],['belt_drift_z','Drift',' m/s²'],['load_sensitivity','Load response','']]){
    const v=p[key],d=document.createElement('div')
    const name=document.createElement('span'),val=document.createElement('span')
    name.textContent=label
    val.textContent=(v.status==='uncertain'?'Unknown':Number(v.value).toFixed(2)+unit+' · '+v.status)
    d.append(name,val);$('params').append(d)
  }
  const mem=world.physical_memory.find(m=>m.mechanism_signature==='belt_at_mass_v2')
  const about=mem&&p.load_sensitivity.status!=='inferred'?' Calibrated at '+mem.latent_context[2]+' kg only. A different mass needs another test.':''
  $('explain').textContent=(inference?.surprise_detected?
    dist(inference.end_error_m)+' probe error. '+changes.newly_invalidated_ids.length+' routes lost, '+changes.newly_rescued_ids.length+' gained. '+changes.new_collision_risk_ids.length+' new collision risks.':
    inference?'Track agrees within 5 cm at the endpoint.':mem?'Using the stored conveyor fit.':simulation?'Test the delivery above to see how the simulated belt changes its path. Use that run or launch a separate probe.':'Import a two-second parcel track to estimate the belt response.')+about
  const bm=state.backend_meta||{backend:'analytical',scenario:'standard'}
  const cBox=$('contenders')
  if(cBox){
    cBox.replaceChildren()
    if(state.contenders){
      cBox.hidden=false
      const hdr=document.createElement('div')
      hdr.style.cssText='font-size:11px;opacity:.72;margin:4px 0 3px;font-weight:600'
      hdr.textContent='Same-evidence comparison (click to switch & test):'
      cBox.append(hdr)
      for(const [k,lbl] of [['nominal','Nominal'],['analytical','Analytical'],['neural','Neural 5M']]){
        const c=state.contenders[k];if(!c)continue
        const b=document.createElement('button')
        b.type='button';b.dataset.contender=k
        b.style.cssText='display:flex;justify-content:space-between;width:100%;margin:2px 0;padding:4px 7px;font-size:11px;text-align:left'
        const isAct=(k===bm.backend)
        b.setAttribute('aria-pressed',String(isAct))
        const left=document.createElement('span')
        left.textContent=lbl+' · '+c.id+' ('+dist(c.dist_m)+')'
        const right=document.createElement('span')
        const tag=c.pred_pass?'PRED PASS':'PRED FAIL'
        const sub=k==='neural'?(c.neural_status==='trained_checkpoint'?(' · '+c.ms+'ms'):' · '+c.neural_status):k==='analytical'&&c.fit_status&&c.fit_status!=='fitted'?(' · '+c.fit_status):''
        right.textContent=tag+sub
        b.append(left,right)
        b.onclick=()=>{
          if(k==='nominal'){select(state.routes.find(r=>r.id===c.id)||state.routes[0]);return}
          if($('backend'))$('backend').value=k
          request('replan')
        }
        cBox.append(b)
      }
    }else{cBox.hidden=true}
  }
  const fitRep=bm.fit_report
  if(fitRep&&fitRep.fit_status==='failed'){
    $('explain').textContent='Analytical fit failed on stored tracks ('+(fitRep.failed?.[0]?.reason||'incompatible')+'). Prior estimate unchanged.'
  }else if(fitRep&&fitRep.fit_status==='partial'){
    $('explain').textContent='Partial analytical fit ('+fitRep.fitted_count+' fitted, '+fitRep.failed.length+' skipped: '+(fitRep.failed?.[0]?.reason||'')+').'
  }
  const ckShort=bm.checkpoint_sha256&&bm.checkpoint_sha256!=='NONE'?' · ckpt '+bm.checkpoint_sha256.slice(0,8):''
  if($('modeBadge'))$('modeBadge').textContent=bm.backend==='neural'?('Local · Neural 5M ('+(bm.neural_status||'uninitialized')+' · '+(bm.device||'cpu')+ckShort+(bm.revision_ms!=null?' · '+bm.revision_ms+' ms':'')+')'):'Local · analytical model'
  const canReplayFitted=simulation||bm.backend==='analytical'
  $('verify').disabled=!canReplayFitted
  $('verify').textContent=simulation?'Test in reference simulation':bm.backend==='neural'?'Reference sim required for neural':'Replay in fitted model'
  $('scope').textContent=bm.backend==='neural'?(bm.neural_status==='trained_checkpoint'?'Within-family test · Learned 5.47M model revising 256 futures from raw tracks (swept clearance approx; Δ-nom = prob nominal path shifted/flipped contact). Persistent worker; checks replay at 50 & 100 Hz.':'Neural 5M backend: '+(bm.neural_status||'no weights loaded')+' (falls back to nominal).'):simulation?'The sample uses a separate simulated belt. Checks replay at 50 and 100 Hz. Persistent local worker.':'Checks replay the current analytical estimates at 50 and 100 Hz. A simulated pass cannot certify the physical machine.'
  $('probe').hidden=!simulation
  $('compare').hidden=!observed
  $('undo').disabled=!history.length
  $('heavy').disabled=mass()>5||e.barrier_01.pose[0]>8.05||e.barrier_01.pose[2]>3.25
  $('export').disabled=!world.observations.length
  $('prior').hidden=!previous
  $('strip').replaceChildren()
  $('pick').replaceChildren()
  for(const [i,r] of routes.entries()){
    const opt=new Option(r.id+' · '+dist(r.dist_m)+(r.hazard||r.obstacle?' ×':''),r.id)
    $('pick').append(opt)
    if(i<8){
      const b=document.createElement('button'),label=document.createElement('small')
      b.dataset.id=r.id;b.textContent=r.id;label.textContent=dist(r.dist_m)
      b.append(label);b.onclick=()=>select(r)
      $('strip').append(b)
    }
  }
  view.layout(world.entities);view.showFan(routes)
  select(routes[0])
}
function verified(data){
  const bound=data.bound_digest||data.ticket.forecast_digest
  if(data.ticket.action_id!==selected.id||data.ticket.world_revision!==state.world.revision||bound!==state.digest)throw Error('Selection changed. Check again.')
  const verdict=$('verdict')
  verdict.className=data.verified_pass?'pass':'fail'
  const title=document.createElement('strong')
  const predNote=data.predicted_pass_before_verify===false?' (forecast predicted FAIL)':''
  title.textContent=selected.id+' · '+(data.reference?'Reference':'Fitted model')+' · '+(data.verified_pass?'PASS':data.rates[0].passed!==data.rates[1].passed?'RATE SENSITIVE':'FAIL')+predNote
  verdict.replaceChildren(title)
  for(const r of data.rates){
    const line=document.createElement('div')
    line.textContent=r.hz+' Hz · '+dist(r.distance)+' from centre'+(r.hazard?' · crate hit':'')+(r.obstacle?' · barrier hit':'')
    verdict.append(line)
  }
  if(data.reference){
    const button=document.createElement('button')
    button.className='solid full'
    button.textContent='Learn from this run'
    button.id='useTrial'
    const path=data.rates[0].path
    button.onclick=()=>request('use_trial',{id:data.ticket.action_id,digest:bound,
      recording:{action:data.ticket.action,actor_path:path,mass_kg:mass(),timestamps:path.map((_,i)=>i/10)}})
    verdict.append(button)
  }
  $('verifiedLabel').hidden=false
  $('prevLabel').hidden=true
  view.show([[data.rates[0].path,0x315dcb,.026],[selected.path,0x007566,.018]])
  seek(0);play()
}
async function request(op,extra={}){
  if(busy||(!state&&!['start','open'].includes(op)))return
  const token=++epoch
  busy=true;stop()
  $('error').hidden=true
  const old=state
  $('loading').textContent=op==='verify'?'Replaying at 50 and 100 Hz…':['probe','observe'].includes(op)?'Fitting belt response…':'Simulating 256 routes…'
  $('loading').hidden=false
  document.querySelector('aside').inert=true
  document.querySelector('.routes').inert=true
  try{
    const backend=$('backend')?.value||'analytical',scenario=$('scenario')?.value||'standard'
    const res=await fetch('/api/warehouse',{method:'POST',headers:{'Content-Type':'application/json','x-afterimage':'warehouse'},
      body:JSON.stringify({op,backend,scenario,...(op==='start'?{}:{world:state?.snapshot}),...extra})})
    const data=await res.json()
    if(!res.ok||data.error)throw Error(data.error||'Warehouse unavailable')
    if(token!==epoch)return
    busy=false
    if(op==='verify'){verified(data);return}
    if(op==='start'||op==='open'){
      previous=null;history.length=0;simulation=op==='start'
    }else{
      history.push({state:old,simulation})
      if(history.length>16)history.shift()
      previous=old
      if(op==='observe')simulation=false
    }
    data.world=JSON.parse(data.snapshot)
    state=data
    display()
    if(op==='probe'||op==='observe'){select(selected,true);play()}
    if(op==='use_trial')play()
  }catch(err){console.error(err);warn(err.message)}
  finally{
    busy=false
    $('loading').hidden=true
    document.querySelector('aside').inert=false
    document.querySelector('.routes').inert=false
  }
}
function download(name,data){
  const url=URL.createObjectURL(new Blob([typeof data==='string'?data:JSON.stringify(data,null,2)],{type:'application/json'}))
  const a=document.createElement('a');a.href=url;a.download=name;a.click()
  setTimeout(()=>URL.revokeObjectURL(url),5000)
}
function load(op){if(!busy){reading=op;$('file').value='';$('file').click()}}
$('file').onchange=async()=>{
  try{
    const f=$('file').files[0];if(!f)return
    if(f.size>2*1024*1024)throw Error('File exceeds 2 MiB')
    const text=await f.text()
    await request(reading,reading==='open'?{world:text}:{recording:JSON.parse(text)})
  }catch(e){warn(e.message)}
}
$('start').onclick=start
$('open').onclick=()=>load('open')
$('save').onclick=()=>state&&download('warehouse.aiworld.json',state.snapshot)
$('import').onclick=()=>load('observe')
$('export').onclick=()=>{
  const o=state?.world.observations.at(-1)
  if(o)download('warehouse-track.json',o)
}
$('probe').onclick=()=>request('probe')
$('compare').onclick=()=>select(selected,!probing)
$('verify').onclick=()=>selected&&request('verify',{id:selected.id,digest:state.digest,reference:simulation})
$('undo').onclick=()=>{
  if(!history.length||busy)return
  const last=history.pop();state=last.state;simulation=last.simulation;previous=history.at(-1)?.state
  display()
}
$('pick').onchange=ev=>select(state.routes.find(r=>r.id===ev.target.value))
$('best').onclick=()=>select(state.routes[0])
$('prior').onclick=()=>select(state.routes.find(r=>r.id===previous.routes[0].id))
$('fit').onclick=()=>view.fit()
$('overhead').onclick=()=>view.fit(true)
$('fan').onclick=()=>{$('fan').setAttribute('aria-pressed',String(view.toggle()))}
$('time').oninput=ev=>{stop();seek(+ev.target.value)}
$('play').onclick=play
$('editor').onsubmit=ev=>{
  ev.preventDefault()
  request('edit',{mass:+$('mass').value,barrier:[+$('bx').value,+$('bz').value],bay:[+$('gx').value,+$('gz').value]})
}
$('heavy').onclick=()=>request('edit',{mass:mass()*2,barrier:[+(entities().barrier_01.pose[0]+.45).toFixed(3),+(entities().barrier_01.pose[2]+.25).toFixed(3)]})
if($('backend'))$('backend').onchange=()=>request('replan')
if($('scenario'))$('scenario').onchange=()=>request('start')
start()
