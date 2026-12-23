import { Simulation } from './runtime.js'
import { applyPose } from './world.js'
import { $, icon, toast, dialog, escape } from './ui.js'
import { freeze, launches, sameOutcome, rank, route, matches, deviation } from './branches.js'
import { Pool,releaseSlot } from './pool.js'
import { Trails } from './trails.js'
import { GoalPanel } from './goal-panel.js'
import { RapierBackend,localProposals } from './proposal.js'
import { previewLaunches,checkPlan,findFirst,screenReason } from './gpu-screen.js'
import { guidedStart,scorePacket,selectGuided } from './guided-proposals.js'
import { defaultAlternativeObjectives,prepareObjectiveComparison,buildObjectiveEntry,finalizeObjectiveComparison,buildInterventions,prepareSingleIntervention,finalizeInterventionRun,worldFingerprint,remapGoalText } from './counterfactual.js'
import { compileScenario } from './scenario.js'
import { describe as describeWorld } from './interchange.js'
import { preflightRapier } from './preflight.js'

const val=id=>Number($(id).value)
const label=id=>id===0?'Original':'#'+String(id).padStart(3,'0')
const option=(title,value)=>new Option(title,String(value))
const fixed=x=>Number(x.toFixed(2))
const speed=r=>Math.hypot(...r.vel).toFixed(2)
const probeCount=n=>n+(n===1?' probe':' probes')

function miniature(path){
  const points=[]
  for(let k=0;k<path.length;k+=3)points.push([path[k],path[k+2]*.68-path[k+1]*.85])
  const xs=points.map(p=>p[0]),ys=points.map(p=>p[1])
  const x=Math.min(...xs),y=Math.min(...ys),w=Math.max(...xs)-x,h=Math.max(...ys)-y
  const scale=Math.min(35/Math.max(.01,w),24/Math.max(.01,h))
  const pts=points.map(([u,v])=>[21+(u-x-w/2)*scale,16+(v-y-h/2)*scale].map(n=>n.toFixed(1)))
  return '<svg class="route" viewBox="0 0 43 32" aria-hidden="true"><polyline points="'+pts.join(' ')+
    '" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>'+
    '<circle cx="'+pts.at(-1)[0]+'" cy="'+pts.at(-1)[1]+'" r="2.4" fill="currentColor"/></svg>'
}

export class Explorer {
  constructor(app,world,selected,exit,download,replan=null){
    this.app=app
    this.world=world
    this.exit=exit
    this.download=download
    this.replan=replan
    this.trails=new Trails(app,r=>this.pick(r,true))
    this.slot={}
    this.rows=[]
    this.cfGoalCache=new Map()
    this.cfWorkers=new Set()
    this.cfJobId=0
    const dynamic=world.items.map((o,i)=>o.dynamic?option(o.name+' · #'+(i+1),i):null).filter(Boolean)
    $('actor').replaceChildren(...dynamic)
    const i=world.items.findIndex(o=>o.id===selected&&o.dynamic)
    if(i>=0)$('actor').value=String(i)
    document.body.classList.add('exploring')
    $('worldMenu').disabled=true
    app.showCollider(null)
    app.resize()
    this.prompt=new GoalPanel(world,app.assets,()=>this.goalChanged())
    this.connect()
    this.sourceChanged()
    app.fit()
  }
  get actor(){return this.world.items[val('actor')]}
  restore(){
    for(const o of this.world.items)if(o.dynamic)applyPose(this.app.views.get(o.id),o)
    this.app.dirty=true
  }
  connect(){
    $('exitLab').onclick=()=>this.exit()
    $('actor').onchange=()=>this.sourceChanged()
    $('settings').onchange=e=>{
      if(!['actor','goalText','examples','addName'].includes(e.target.id))this.goalChanged()
    }
    $('experiment').onsubmit=e=>{e.preventDefault();this.run()}
    $('cancelBatch').onclick=()=>{
      this.proposalRequest?.abort()
      this.pool.cancel()
      this.finish(true)
    }
    $('watch').onclick=()=>this.toggle()
    $('checkStep').onclick=()=>{
      const row=this.chosen
      if(!row||!this.pool||!this.preview)return
      $('checkStep').disabled=true
      const report=$('stepReport')
      report.hidden=false
      report.textContent='Replaying at 240 and 480 Hz…'
      this.pool.check({...row,end:this.preview.slice(-7*this.frozen.dynamic.length)},trials=>{
        if(this.chosen!==row)return
        if(!trials){
          report.textContent='Precision check unavailable.'
          $('checkStep').disabled=false
          return
        }
        row.trials=trials
        this.showSensitivity(trials)
        this.prompt.evidence(row,true)
        this.cards()
      })
    }
    $('seek').oninput=()=>{this.play(false);this.pose(val('seek'))}
    $('baseline').onclick=()=>{
      const original=this.rows.find(r=>r.id===0)
      if(!original)return
      if(this.chosen?.id===0&&this.previous)this.pick(this.previous,true)
      else this.pick(original,true)
    }
    $('openCf').onclick=()=>this.openCounterfactual()
    $('cfClose').onclick=()=>{this.cancelCf();$('cfDialog').close()}
    $('cfDialog').oncancel=()=>this.cancelCf()
    $('cfTabGoals').onclick=()=>this.setCfTab('goals')
    $('cfTabWorld').onclick=()=>this.setCfTab('world')
    $('cfAllowSwap').onchange=()=>this.scheduleCfGoals()
    $('cfAddGoalForm').onsubmit=e=>{
      e.preventDefault()
      const extra=$('cfExtraGoal').value.trim()
      if(!extra||!this.cfObjectives)return
      if(!this.cfObjectives.some(g=>g.toLowerCase()===extra.toLowerCase()))this.cfObjectives.push(extra)
      $('cfExtraGoal').value=''
      this.scheduleCfGoals()
    }
    const exportCf=()=>{
      const payload=this.cfExportPayload?.()||this.cfReport
      if(!payload)return
      const blob=new Blob([JSON.stringify(payload,null,2)],{type:'application/json'})
      const a=document.createElement('a')
      a.href=URL.createObjectURL(blob)
      a.download='afterimage-counterfactual-comparison.json'
      a.click()
      setTimeout(()=>URL.revokeObjectURL(a.href),1500)
    }
    $('cfExportJson').onclick=exportCf
    $('cfExportAll').onclick=exportCf
    $('fitPaths').onclick=()=>this.trails.fit()
    $('ghost').onclick=()=>{
      this.ghost=!this.ghost
      $('ghost').setAttribute('aria-pressed',String(this.ghost))
      this.paths()
    }
    $('trailMode').onchange=()=>this.paths()
    $('showForecast').onchange=()=>this.paths()
    $('applyLaunch').onclick=()=>{
      if(this.preview)this.exit({actor:this.actor.id,vel:this.chosen.vel})
    }
    $('saveFuture').onclick=()=>{
      if(!this.preview)return
      const copy=structuredClone(this.world)
      copy.items[val('actor')].vel=[...this.chosen.vel]
      copy.name=(copy.name.slice(0,60)+' · '+label(this.chosen.id))
      this.download(copy)
    }
    for(const id of ['ranking','hit','avoid','moves','goalShow'])$(id).onchange=()=>this.filter()
    $('pinned').onclick=()=>{
      this.starsOnly=!this.starsOnly
      $('pinned').setAttribute('aria-pressed',String(this.starsOnly))
      this.filter()
    }
    $('resultList').onclick=e=>{
      const b=e.target.closest('button')
      if(!b)return
      const id=Number(b.dataset.id)
      if(b.classList.contains('pin')){
        if(this.stars.has(id))this.stars.delete(id)
        else this.stars.add(id)
        if(this.starsOnly)this.filter()
        else this.cards()
      }else if(b.id==='moreResults'){
        this.limit+=50
        this.cards()
      }else this.pick(this.rows.find(r=>r.id===id),true)
    }
    $('labHelp').onclick=()=>dialog('Explore futures',
      '<p><b>Find one</b> checks the original and then tries the highest-ranked launch. It stops on a successful change or at your limit. Each result is re-simulated for replay. <b>Explore all</b> uses the full budget to compare alternatives and find slower launches.</p>'+
      '<p>For a ball aimed at one fixed target with an optional fixed obstacle, choose a search method. Geometry ranks likely flight paths. Neural uses a network trained on two-second ball flights. Geometry + neural reranks the best 16 geometry candidates and alternates the two rankings. Both see simplified bounds for the named objects. The dashed teal path is the network prediction. All results and solid paths use the full physics scene.</p>'+
      '<p>Describe a goal and press <b>Find actions</b>. Use object names or insert a # number. The local parser shows the tests it understands. Try “hit #4 then hit #6”, “move #3 by 20 cm”, “finish within 2 m of #5” or “travel 5 m”. Leave the goal empty for a manual search.</p>'+
      '<p>Goals use three rounds of launches, refining the best attempts. Hit order uses first touches. Knock over means tilted at least 60° at the end. A finish near an object means centers within 1 m. A suggested launch can include motion from gravity or other bodies. Check the original too.</p>'+
      '<p>Keep the scene fixed and give one dynamic object a range of initial velocities. The count includes one unchanged launch. Sampling repeats exactly with the same settings.</p>'+
      '<p><b>Must hit / Avoid</b> check direct contact with the launch object. The built-in floor is ignored. Distinct routes prioritizes different orders of first contact, then different landing areas.</p>'+
      '<p><b>Moved</b> counts other dynamic bodies ending at least 5 cm from their start. Gravity or other motion can also move them. Distance is horizontal displacement, height is the rise above launch. Most divergent ranks the largest separation from the original path at the same time.</p>'+
      '<p>Overlay the original in purple with the comparison icon beside All paths. The small diagrams show each path independently scaled. The dot marks the end.</p>'+
      '<p>Choose a path or result to replay it. Click a contact to jump to it. Star favorites within this batch. Use launch copies velocity into the editor, where Undo restores it. Download saves a playable world.</p>'+
      '<p class="note">Simulation counts describe this sweep, not real-world probabilities. Change a launch setting to clear the current batch. Hit and ranking filters reuse it.</p>')
  }
  sourceChanged(){
    const [x,y,z]=this.actor.vel
    const speed=Math.hypot(x,z)
    $('minSpeed').value=0
    $('maxSpeed').value=Math.min(1000,Math.max(5,fixed(speed*1.5)))
    $('heading').value=Math.round(Math.atan2(z,x)*180/Math.PI)
    $('spread').value=32
    $('lowY').value=Math.max(-1000,Math.min(0,y))
    $('highY').value=Math.min(1000,Math.max(3,fixed(y+1)))
    for(const filter of ['hit','avoid','moves']){
      const node=$(filter)
      node.replaceChildren(option(filter==='avoid'?'None':'Any',-1))
      this.world.items.forEach((item,i)=>{
        if(item!==this.actor&&(filter!=='moves'||item.dynamic))node.add(option(item.name+' · '+(i+1),i))
      })
    }
    $('movesLabel').hidden=$('moves').options.length===1
    this.prompt.examples(val('actor'))
    this.goalChanged()
  }
  goalChanged(){
    const actor=this.prompt.update()
    if(actor!=null&&actor!==val('actor')){
      $('actor').value=String(actor)
      return this.sourceChanged()
    }
    this.clear()
  }
  progress(active){
    this.active=active
    $('goalShow').disabled=$('pinned').disabled=active&&this.adaptive
    $('settings').disabled=active
    $('runBatch').hidden=active
    $('cancelBatch').hidden=!active
    $('batchProgress').hidden=!active
  }
  play(on){
    this.playing=on
    this.last=performance.now()
    $('watch').innerHTML=icon(on?'Pause':'Play')
  }
  showSensitivity(trials){
    const report=$('stepReport')
    const drift=Math.max(...trials.map(t=>t.drift))
    const endpoint=Math.max(...trials.map(t=>t.endpoint))
    const changes=[]
    if(trials.some(t=>t.goalChanged))changes.push('goal result')
    if(trials.some(t=>t.contactsChanged))changes.push('first contacts')
    if(trials.some(t=>t.movedChanged))changes.push('objects moved')
    report.classList.toggle('warning',!!changes.length)
    report.hidden=false
    report.textContent=(changes.length?'Timestep changed '+changes.join(', ')+'.':'Outcome checks agree.')+
      ' 240 and 480 Hz vs 120 Hz · max path shift '+(drift*100).toFixed(1)+
      ' cm · max final position shift across bodies '+(endpoint*100).toFixed(1)+' cm.'
  }
  clearPreview(){
    this.pool?.stopCheck()
    this.play(false)
    this.restore()
    this.preview=this.chosen=null
    this.prompt.evidence(null)
    this.previous=null
    $('watch').disabled=$('seek').disabled=true
    $('seek').value=0
    $('replayTime').textContent='0.00 s'
    $('applyPanel').hidden=true
    $('events').textContent='Choose a result or click its path to replay.'
    $('baseline').textContent='Compare original launch'
  }
  clear(){
    this.proposalRequest?.abort()
    this.proposalRequest=null
    this.probes=0
    this.proposalLabel=''
    this.previewed=null
    this.prompt.previews=null
    clearTimeout(this.pendingDraw)
    this.pendingDraw=null
    this.pool?.free()
    this.pool=null
    this.frozen=null
    this.adaptive=!!this.prompt.goal&&this.prompt.first
    this.awaitingReplay=false
    this.rows=[]
    this.ranked=[]
    this.cfGoalCache.clear()
    this.cancelCf()
    this.ghost=false
    $('ghost').setAttribute('aria-pressed','false')
    this.stars=new Set()
    this.starsOnly=false
    this.limit=50
    $('pinned').setAttribute('aria-pressed','false')
    $('trailMode').value=this.prompt.goal?'top':'all'
    this.progress(false)
    this.clearPreview()
    this.trails.clear()
    this.app.select(this.actor.id,'select',false)
    $('runStatus').textContent=this.prompt.goal?'Three rounds of physics search, including the original.':'Leave the goal blank for a manual sweep. Runs locally.'
    delete $('runStatus').dataset.success
    if(this.adaptive)$('runStatus').textContent='Stops on the first solution. The limit includes the original launch.'
    if(this.prompt.method==='gpu')$('runStatus').textContent='Previews are approximate and stay unchecked until Rapier replays them.'
    if(this.prompt.method==='proposal')$('runStatus').textContent='Untrained · 4,096 proposals. Trials include probes and the original. Only native results are shown.'
    if(this.prompt.method==='guidedFrozen')$('runStatus').textContent='Guided launches and probes first. The frozen scorer ranks refinements for native checks.'
    $('pathHint').textContent=this.prompt.goal?'Search for a launch that meets your goal':'Describe a goal or set launch ranges'
    $('events').textContent='Select a result to inspect the full scene in motion.'
    this.cards()
  }
  run(){
    if(this.active||$('runBatch').disabled)return
    let base
    try{
      this.clear()
      this.startTime=performance.now()
      const seconds=val('horizon')
      const params={count:val('amount'),min:val('minSpeed'),max:val('maxSpeed'),
        heading:val('heading'),spread:val('spread'),down:val('lowY'),up:val('highY'),seconds}
      this.round=0
      base=new Simulation(this.world,this.app.assets,this.app.views)
      this.frozen=freeze(base,this.world,val('actor'))
      this.frozen.goal=this.prompt.goal
      this.app.select(null,'select',false)
      this.pool=new Pool(this.frozen,seconds,rows=>this.batch(rows),()=>this.finish(false),err=>this.error(err),this.adaptive?this.slot:null)
      this.progress(true)
      $('batchProgress').max=params.count
      $('batchProgress').value=0
      $('runStatus').textContent='Starting '+this.pool.count+' local worker'+(this.pool.count===1?'':'s')+'…'
      $('pathHint').textContent='Simulating '+params.count+' futures'
      if(['proposal','guidedFrozen'].includes(this.prompt.method)){
        this.runProposals({...params,...this.prompt.limits})
        return
      }
      if(this.prompt.method==='gpu'){
        this.runPreview({...params,...this.prompt.limits})
        return
      }
      if(this.adaptive){
        $('pathHint').textContent='Searching for a solution'
        this.pool.runFirst(this.actor.vel,()=>this.prompt.plan(params),this.rows)
        return
      }
      const plan=this.prompt.goal?this.prompt.plan(params):null
      const actions=plan?plan(0,[]):launches(params,this.actor.vel)
      this.pool.run(actions,()=>plan&&this.round<2?plan(++this.round,this.rows):null)
    }catch(e){this.error(e.message)}
    finally{base?.free()}
  }
  // Preview thousands of launches on the GPU, then let Rapier decide about a few.
  // Any problem with the preview leaves an ordinary guided search.
  async runPreview(params){
    const {pool,world}=this,{goal}=this.prompt,request=this.proposalRequest=new AbortController()
    const active=()=>!request.signal.aborted&&this.pool===pool
    let found=null,reason=screenReason(world,goal,this.app.assets)
    if(this.adaptive){
      $('pathHint').textContent='Trying guided launches while the GPU previews more'
      try{
        const result=await findFirst(world,goal,this.app.assets,params,{reason,signal:request.signal,
          check:actions=>new Promise(resolve=>pool.probe(actions,rows=>{
            this.batch(rows)
            resolve(rows)
          })),
          onPreview:(found,previews)=>{
            this.showPreviews(found,previews)
            $('pathHint').textContent='Unchecked previews · dashed. Checking the best in Rapier'
          }})
        if(!active())return
        if(!result.previews)this.previewed=result.reason?{reason:result.reason}:{early:true}
        this.finish(false)
      }catch(e){if(active())this.error(e.message)}
      return
    }
    if(!reason){
      $('runStatus').textContent='Previewing launches on the GPU…'
      $('pathHint').textContent='Previewing launches'
      try{found=await previewLaunches(world,goal,this.app.assets,params,request.signal)}
      catch(e){reason=e.message}
      if(!active())return
    }
    try{
      let plan
      if(found){
        const checks=checkPlan(world,goal,params,found.rows)
        plan=checks.plan
        this.showPreviews(found,checks.previews)
        $('pathHint').textContent='Unchecked previews · dashed. Checking '+params.count+' in Rapier'
      }else{
        this.previewed={reason}
        plan=this.prompt.plan(params)
        $('pathHint').textContent='Searching with guided physics'
      }
      pool.run(plan(0,[]),()=>this.round<2?plan(++this.round,this.rows):null)
    }catch(e){this.error(e.message)}
  }
  showPreviews(found,previews){
    const likely=found.rows.filter(r=>r.id&&r.score.pass)
    this.previewed={count:found.rows.length,likely:likely.length,device:found.device}
    this.prompt.previews=previews
    this.trails.preview(likely.length?likely.slice(0,200):[...previews.values()].slice(0,40))
  }
  previewSummary(){
    const {count,likely,device,reason,early}=this.previewed
    if(early)return 'Guided physics found it before the GPU preview was needed'
    if(reason)return 'Guided physics, no GPU preview ('+reason.replace(/\.$/,'')+')'
    // Only launches the preview called successful count towards its hit rate.
    const checked=this.rows.filter(r=>this.prompt.previews?.get(r.id)?.score.pass)
    const confirmed=checked.filter(r=>r.score.pass).length
    return count.toLocaleString('en')+' previews on '+device+' · '+likely+' promising · Rapier confirmed '+confirmed+' of '+checked.length+' checked'
  }
  runProposals(params){
    const backend=new RapierBackend(this.world,this.prompt.goal,params)
    const pool=this.pool,request=this.proposalRequest=new AbortController()
    const guided=this.prompt.method==='guidedFrozen'?guidedStart(backend):null
    const first=guided?.first??[{id:0,vel:[...this.actor.vel]}]
    const probes=(guided?.probes??backend.probeActions()).map((a,i)=>({...a,id:first.length+i,probe:true}))
    this.proposalLabel=guided?'Guided search':'Probe search'
    $('runStatus').textContent=guided?'Trying guided launches and probes…':'Checking probes in Rapier…'
    $('pathHint').textContent='Testing launches from the original scene'
    pool.probe([...first,...probes],async rows=>{
      try{
        const measured=rows.slice(first.length)
        this.probes=measured.length
        this.batch(rows)
        if(this.adaptive&&rows.some(r=>r.id&&r.score.pass))return this.finish(false)
        const bank=guided?.bank(rows)
        if(bank&&!bank.actions.length)return this.finish(false)
        const packet=guided?scorePacket(backend,measured,bank):
          backend.packet(measured.map((r,id)=>({...r,id})))
        $('runStatus').textContent=guided?'Ranking guided refinements…':'Ranking 4,096 launches locally…'
        const reply=await localProposals(packet,request.signal)
        if(request.signal.aborted||this.pool!==pool)return
        const actions=guided?selectGuided(bank,guided.limit,reply):
          backend.actions(reply).slice(1).map((a,i)=>({...a,id:rows.length+i}))
        this.proposalLabel=guided?'Frozen scorer · '+bank.actions.length+' candidates':'4,096 proposals'
        $('pathHint').textContent='Checking shortlisted launches in Rapier'
        pool.run(actions)
      }catch(e){
        if(request.signal.aborted||this.pool!==pool)return
        if(!this.rows.length)return this.error(e.message)
        this.finish(true)
        $('runStatus').textContent='Ranking unavailable. Kept '+this.rows.length+' native results.'
        toast(e.message)
      }
    })
  }
  error(message){
    this.clear()
    $('runStatus').textContent='Search stopped. '+message
    toast(message)
  }
  batch(rows){
    this.rows.push(...rows)
    $('batchProgress').value=this.rows.length
    if(this.proposalLabel){
      $('runStatus').textContent=this.rows.length+' simulated including '+probeCount(this.probes)
      if(this.adaptive)return
    }else if(this.adaptive){
      $('runStatus').textContent=this.rows.length+' / '+val('amount')+' checked · searching'
      return
    }else{
      $('runStatus').textContent=this.rows.length+' / '+val('amount')+' simulated · '+(this.prompt.goal?['Exploring','Refining','Fine tuning'][this.round]:this.pool.count+' workers')
    }
    if(this.pendingDraw===null)this.pendingDraw=setTimeout(()=>{
      this.pendingDraw=null
      this.refresh()
    },240)
  }
  finish(stopped){
    clearTimeout(this.pendingDraw)
    this.pendingDraw=null
    this.elapsed=(performance.now()-this.startTime)/1000
    this.progress(false)
    $('runStatus').textContent=(stopped?'Stopped · ':'')+this.rows.length+' futures in '+this.elapsed.toFixed(2)+' s · '+this.pool.count+' local worker'+(this.pool.count===1?'':'s')
    if(this.previewed)$('runStatus').textContent=(stopped?'Stopped · ':'')+this.previewSummary()+' · '+this.elapsed.toFixed(2)+' s'
    if(this.proposalLabel)$('runStatus').textContent=(stopped?'Stopped · ':'')+this.proposalLabel+' · '+this.rows.length+' checked including '+probeCount(this.probes)+' · '+this.elapsed.toFixed(2)+' s'
    if(stopped&&!this.rows.length){
      this.clear()
      $('runStatus').textContent='Stopped before the first batch completed.'
      return
    }
    this.refresh()
    if(this.adaptive&&!stopped){
      this.awaitingReplay=true
      $('runStatus').textContent='Checking replay…'
    }
    if(this.ranked.length&&(!this.chosen||stopped||this.prompt.goal&&!this.ranked.includes(this.chosen))){
      // Preserve the search budget and nominal rankings. Only the initial
      // selection in a generated scene gets additional replay checks.
      const review=!stopped&&!this.adaptive&&this.world.context?.extensions?.builder?.source&&this.ranked[0].score?.pass
      this.pick(this.ranked[0],false,review?1:0)
    }else if(stopped)this.clearPreview()
  }
  filter(){
    this.limit=50
    $('resultList').scrollTop=0
    this.clearPreview()
    this.refresh()
    if(this.ranked.length&&!this.active)this.pick(this.ranked[0],false)
  }
  refresh(){
    const original=this.rows.find(r=>r.id===0)
    if(original)for(const r of this.rows)r.deviation??=deviation(r.path,original.path)
    const starred=r=>!this.starsOnly||this.stars.has(r.id)
    if(this.prompt.goal)this.ranked=this.prompt.results(this.rows).filter(starred)
    else{
      const valid=this.rows.filter(r=>matches(r,val('hit'),val('avoid'),val('moves'))&&starred(r))
      this.ranked=rank(valid,$('ranking').value,Math.max(.1,...this.actor.size))
    }
    this.cards()
    this.paths()
  }
  paths(){
    const original=this.ghost&&this.chosen?.id!==0?this.rows.find(r=>r.id===0):null
    const prediction=this.prompt.prediction(this.chosen)
    this.trails.draw(this.ranked,this.chosen,$('trailMode').value,original,prediction)
    if(this.rows.length)$('pathHint').textContent=this.trails.rows.length?
      (this.chosen?label(this.chosen.id)+' in orange · ':'')+(original?'Original in purple':this.trails.rows.length+' visible path'+(this.trails.rows.length!==1?'s':'')):
      'No visible paths'
  }
  cards(){
    const items=this.ranked, list=$('resultList'), scroll=list.scrollTop
    $('matches').textContent=items.length
    $('baseline').disabled=!this.rows.some(r=>r.id===0)
    $('openCf').disabled=this.active||!this.prompt.goal||this.rows.length<2
    $('ghost').disabled=$('baseline').disabled
    $('ranking').querySelector('[value=deviation]').disabled=$('baseline').disabled&&this.rows.length>0
    if(this.prompt.goal&&!this.rows.length)this.prompt.results([])
    const summary=this.prompt.goal?items.length+' shown':items.length+' / '+this.rows.length+' matches'
    $('resultSummary').textContent=summary+' · '+new Set(items.map(route)).size+' routes'
    if(!items.length){
      list.innerHTML='<p class="note">'+(!this.rows.length?'Run a search to see different ways this scene can unfold.':this.starsOnly?'No starred matches. Clear the star filter to see all results.':'No matching paths yet. Change the filters or widen the launch range.')+'</p>'
      return
    }
    list.innerHTML=items.slice(0,this.limit).map(r=>{
      const passLabel=r.trials?.some(t=>t.goalChanged)?'Timestep sensitive':r.trials?'3 rates passed':'Goal met'
      const info=r.score?(r.score.pass?passLabel:r.score.passed+'/'+r.score.tests.length+' met')+' · '+r.hits.length+' hit · '+r.distance.toFixed(1)+' m':
        ($('movesLabel').hidden?'':r.shifted+' moved · ')+r.hits.length+' hit · '+r.distance.toFixed(1)+' m'
      const contacts=r.hits.map(([i])=>this.world.items[i].name.replaceAll('_',' '))
      let heading=contacts.length===0?'No contact':contacts.length===1?contacts[0]:contacts[0]+' → '+contacts.at(-1)
      if($('ranking').value==='high')heading=r.height.toFixed(2)+' m rise'
      if($('ranking').value==='deviation')heading=(r.deviation??0).toFixed(2)+' m apart'
      if(r.score)heading=speed(r)+' m/s'
      r.plot??=miniature(r.path)
      return '<div class="outcome'+(this.chosen?.id===r.id?' current':'')+'"><button class="choose" data-id="'+r.id+'" title="'+escape(contacts.join(' → ')||'No contact')+'"><strong><b>'+label(r.id)+'</b><em>'+escape(heading)+'</em></strong><span>'+info+'</span>'+r.plot+'</button>'+
        '<button class="pin" title="Star '+label(r.id)+'" aria-pressed="'+this.stars.has(r.id)+'" data-id="'+r.id+'">'+icon('Star',15)+'</button></div>'
    }).join('')+(items.length>this.limit?'<button id="moreResults">Show more</button>':'')
    list.scrollTop=scroll
  }
  pick(row,autoplay,review=0){
    if(!row||!this.pool)return
    this.pool.stopCheck()
    $('checkStep').disabled=true
    $('stepReport').hidden=true
    if(row.id===0&&this.chosen?.id!==0)this.previous=this.chosen
    $('baseline').textContent=row.id===0&&this.previous?'Return to '+label(this.previous.id):'Compare original launch'
    this.chosen=row
    this.prompt.evidence(row)
    this.preview=null
    this.play(false)
    this.restore()
    this.cards()
    this.paths()
    $('applyPanel').hidden=false
    $('applyLaunch').disabled=$('saveFuture').disabled=true
    $('launchId').textContent=label(row.id)+' · '+speed(row)+' m/s'
    $('components').textContent='X, Y, Z   '+row.vel.map(n=>n.toFixed(2)).join(' / ')+' m/s'
    $('watch').disabled=$('seek').disabled=true
    $('seek').value=0
    $('replayTime').textContent='0.00 s'
    $('events').textContent='Checking replay against the sampled path…'
    this.pool.replay(row,result=>{
      if(this.chosen!==row)return
      if(!sameOutcome(row,result)){
        if(this.awaitingReplay)$('runStatus').textContent='Replay check failed.'
        this.awaitingReplay=false
        $('evidence').replaceChildren()
        $('events').textContent='Replay differed from the sample. This launch cannot be applied.'
        return
      }
      if(!review||row.trials)return this.present(row,result,autoplay,review)
      $('events').textContent='Checking launch '+review+' of up to 5 at 240 and 480 Hz…'
      const end=result.poses.slice(-7*this.frozen.dynamic.length)
      this.pool.check({...row,end},trials=>{
        if(this.chosen!==row)return
        if(trials)row.trials=trials
        const next=this.ranked[review]
        if(trials?.some(t=>t.goalChanged)&&review<5&&next?.score?.pass)
          return this.pick(next,false,review+1)
        this.present(row,result,autoplay,review)
      })
    })
  }
  present(row,result,autoplay,review){
    this.preview=result.poses
    if(row.trials){
      this.showSensitivity(row.trials)
      this.cards()
    }
    else $('checkStep').disabled=false
    this.prompt.evidence(row,true,review)
    $('watch').disabled=$('seek').disabled=false
    $('applyLaunch').disabled=$('saveFuture').disabled=false
    $('seek').max=val('horizon')*60
    $('events').textContent=row.hits.length?'First contacts   ':'No other objects hit'
    for(const [index,tick] of row.hits){
      const b=document.createElement('button')
      b.textContent=(tick/120).toFixed(2)+'s · '+this.world.items[index].name
      b.onclick=()=>{this.play(false);this.pose(Math.ceil(tick/2))}
      $('events').append(b)
    }
    this.pose(0)
    this.play(autoplay)
    if(this.awaitingReplay){
      this.awaitingReplay=false
      const ms=performance.now()-this.startTime
      $('runStatus').dataset.success=String(row.score.pass)
      $('runStatus').textContent=(row.score.pass?'Verified':'Limit reached')+' · '+(this.previewed?this.previewSummary()+' · ':this.proposalLabel?this.proposalLabel+' · '+probeCount(this.probes)+' · ':'')+this.rows.length+' / '+val('amount')+
        ' futures · '+Math.round(ms)+' ms incl. replay'
    }
  }
  pose(n){
    if(!this.preview)return
    this.frame=n
    const k=Math.floor(n)
    let j=k*this.frozen.dynamic.length*7
    for(const [index] of this.frozen.dynamic){
      const node=this.app.views.get(this.world.items[index].id)
      node.position.fromArray(this.preview,j)
      node.quaternion.fromArray(this.preview,j+3)
      j+=7
    }
    this.app.dirty=true
    $('seek').value=k
    $('replayTime').textContent=(k/60).toFixed(2)+' s'
  }
  toggle(){
    if(!this.preview)return
    if(this.frame>=Number($('seek').max))this.pose(0)
    this.play(!this.playing)
  }
  tick(time){
    if(!this.playing)return
    const end=Number($('seek').max)
    this.pose(Math.min(end,this.frame+Math.max(0,time-this.last)*.06*val('replayRate')))
    this.last=time
    if(this.frame>=end)this.play(false)
  }
  cancelCf(){
    this.cfJobId++
    clearTimeout(this.cfTimer)
    this.cfTimer=null
    for(const w of this.cfWorkers)w.terminate()
    this.cfWorkers.clear()
  }
  cfWorker(){
    if(!this.cfWorkerUrl){
      this.cfWorkerUrl=URL.createObjectURL(new Blob([__FUTURE_WORKER__],{type:'text/javascript'}))
    }
    const w=new Worker(this.cfWorkerUrl)
    this.cfWorkers.add(w)
    return w
  }
  setCfTab(which){
    const isGoals=which==='goals'
    $('cfTabGoals').setAttribute('aria-pressed',String(isGoals))
    $('cfTabWorld').setAttribute('aria-pressed',String(!isGoals))
    $('cfGoalsPane').hidden=!isGoals
    $('cfWorldPane').hidden=isGoals
    if(!isGoals&&!this.cfWorldDone){
      $('cfWorldProgress').hidden=false
      $('cfWorldProgress').textContent='Preparing counterfactual interventions…'
      $('cfWorldTable').innerHTML=''
      clearTimeout(this.cfTimer)
      this.cfTimer=setTimeout(()=>this.renderCfInterventions(),0)
    }
  }
  openCounterfactual(){
    if(!this.rows.length||!this.prompt.goal)return
    this.cancelCf()
    this.cfObjectives=defaultAlternativeObjectives(this.world,val('actor'),$('goalText').value.trim())
    this.cfWorldDone=false
    this.cfReport=null
    this.cfInterventions=null
    $('cfAllowSwap').checked=false
    $('cfSub').textContent=this.world.name+' · '+($('goalText').value.trim()||'Current goal')
    $('cfPoolLabel').textContent='Preparing '+this.rows.filter(r=>r.id!==0).length+' velocities…'
    $('cfGoalProgress').hidden=false
    $('cfGoalProgress').textContent='Starting local worker pool…'
    $('cfGoalTable').innerHTML=''
    $('cfDialog').showModal()
    this.setCfTab('goals')
    this.scheduleCfGoals()
  }
  scheduleCfGoals(){
    $('cfGoalProgress').hidden=false
    $('cfGoalProgress').textContent='Updating comparison…'
    clearTimeout(this.cfTimer)
    this.cfTimer=setTimeout(()=>this.renderCfGoals(),0)
  }
  cfExportPayload(){
    if(!this.cfReport&&!this.cfInterventions)return null
    const base=this.cfReport||{}
    return {
      format:'afterimage-counterfactual-comparison',
      version:1,
      worldFingerprint:base.worldFingerprint||this.cfInterventions?.worldFingerprint||worldFingerprint(this.world),
      poolFingerprint:base.poolFingerprint||null,
      worldName:this.world.name,
      baselineWorld:describeWorld(this.world),
      actorId:this.actor.id,
      actorIndex:val('actor'),
      actorName:this.actor.name,
      horizon:val('horizon'),
      items:this.world.items.map(o=>({id:o.id,name:o.name,dynamic:o.dynamic,mass:o.mass})),
      ...(this.cfReport?{
        mode:this.cfReport.mode,
        allowActorSwap:this.cfReport.allowActorSwap,
        poolSize:this.cfReport.poolSize,
        seconds:this.cfReport.seconds,
        comparisons:this.cfReport.comparisons,
        velocities:this.cfReport.velocities,
      }:{}),
      ...(this.cfInterventions?{interventions:{
        goal:this.cfInterventions.goal,
        selectedId:this.cfInterventions.selectedId,
        selectedVel:this.cfInterventions.selectedVel,
        selectedRatesHz:this.cfInterventions.selectedRatesHz,
        poolRateHz:this.cfInterventions.poolRateHz,
        originalRates:this.cfInterventions.originalRates,
        testedPoolSize:this.cfInterventions.testedPoolSize,
        testedPoolIds:this.cfInterventions.testedPoolIds,
        results:this.cfInterventions.results.map(({modifiedWorld,...rest})=>rest),
      }}:{}),
    }
  }
  paintCfGoals(rep,pendingGoals=new Set()){
    this.cfReport=rep
    $('cfPoolLabel').textContent=rep.note
    const rowsHtml=rep.comparisons.map((c,idx)=>{
      if(pendingGoals.has(c.goal)){
        return '<tr><td><b>'+escape(c.goal)+'</b></td><td class="cfNum">…</td><td class="cfNum">…</td><td class="cfDetail">Simulating in background worker…</td><td class="cfAct"></td></tr>'
      }
      const delta=idx===0?'Base goal':c.error?'—':(c.droppedFromBase?'−'+c.droppedFromBase+' dropped':'0 dropped')+(c.gainedOverBase?', +'+c.gainedOverBase:'')
      const actorBadge=c.actorSwapped&&!c.error?'<div class="cfRates">Actor swapped → '+escape(c.actorName)+' (same velocity)</div>':''
      const detail=c.error?escape(c.error):
        (c.samplePassDetail?'Pass: '+escape(c.samplePassDetail):'0 passing in this pool')+
        (c.sampleDropId?'<br><b>Dropped #'+c.sampleDropId+':</b> '+escape(c.sampleDropDetail):'')
      return '<tr><td><b>'+escape(c.goal)+'</b>'+actorBadge+'</td><td class="cfNum">'+(c.error?'—':c.passCount+' / '+c.total)+
        '</td><td class="cfNum">'+escape(delta)+'</td><td class="cfDetail">'+detail+'</td><td class="cfAct">'+
        (!c.error&&idx>0?'<button type="button" class="outline" data-fresh-goal="'+escape(c.goal)+'">Fresh search</button>':'')+
        '</td></tr>'
    }).join('')
    $('cfGoalTable').innerHTML='<table class="cfTable"><thead><tr><th>Objective</th><th>Same-pool pass</th><th>Vs base</th><th>Evidence</th><th>Fresh search</th></tr></thead><tbody>'+rowsHtml+'</tbody></table>'
    for(const b of $('cfGoalTable').querySelectorAll('[data-fresh-goal]')){
      b.onclick=()=>{
        this.cancelCf()
        $('cfDialog').close()
        $('goalText').value=b.dataset.freshGoal
        $('goalText').dispatchEvent(new Event('input'))
        if(!$('runBatch').disabled)$('experiment').requestSubmit()
      }
    }
  }
  renderCfGoals(){
    this.cancelCf()
    const jobId=this.cfJobId
    const seconds=val('horizon'), actorIdx=val('actor'), allowActorSwap=$('cfAllowSwap').checked
    const prep=prepareObjectiveComparison(this.world,actorIdx,this.rows,this.cfObjectives,seconds,this.app.assets,{
      allowActorSwap,cache:this.cfGoalCache,
    })
    const {baseMeta,pool,entries,tasks}=prep
    if(!tasks.length){
      $('cfGoalProgress').hidden=true
      this.paintCfGoals(finalizeObjectiveComparison(baseMeta,entries))
      return
    }
    const pendingSet=new Set(tasks.flatMap(t=>t.slots.map(s=>s.goal)))
    const placeholder=entries.map((e,i)=>e||{goal:this.cfObjectives[i],error:null,passCount:null,passIds:[],rows:[]})
    this.paintCfGoals(finalizeObjectiveComparison(baseMeta,placeholder),pendingSet)
    const workerCount=Math.max(1,Math.min(4,navigator.hardwareConcurrency||4))
    const chunkSize=Math.max(8,Math.ceil(pool.length/(workerCount*2)))
    const queue=[]
    const accum=tasks.map(t=>({task:t,done:0,buckets:t.slots.map(()=>[])}))
    for(let ti=0;ti<tasks.length;ti++){
      for(let off=0;off<pool.length;off+=chunkSize){
        queue.push({ti,chunk:pool.slice(off,off+chunkSize)})
      }
    }
    const totalChunks=queue.length
    let finishedChunks=0
    $('cfGoalProgress').hidden=false
    $('cfGoalProgress').textContent='Scoring '+pendingSet.size+' objective'+(pendingSet.size===1?'':'s')+' across '+pool.length+' velocities in '+workerCount+' local workers… (0%)'
    const nextChunk=w=>{
      if(jobId!==this.cfJobId)return
      const item=queue.shift()
      if(!item){
        w.terminate()
        this.cfWorkers.delete(w)
        return
      }
      const {task}=accum[item.ti]
      w.postMessage({
        cfScoreBatch:{
          jobId,frozen:task.frozen,goals:task.slots.map(s=>s.comp.goal),
          actions:item.chunk,seconds,singleGoal:task.singleGoal,
        },
      })
      w._ti=item.ti
    }
    for(let k=0;k<Math.min(workerCount,queue.length);k++){
      const w=this.cfWorker()
      w.onmessage=({data})=>{
        if(jobId!==this.cfJobId)return
        if(data.error){
          $('cfGoalProgress').textContent='Worker error: '+data.error
          this.cancelCf()
          return
        }
        if(!data.cfScoreDone)return
        const acc=accum[w._ti]
        for(let gi=0;gi<acc.buckets.length;gi++)acc.buckets[gi].push(...data.resultsByGoal[gi])
        acc.done+=data.resultsByGoal[0].length
        finishedChunks++
        const pct=Math.round((finishedChunks/totalChunks)*100)
        $('cfGoalProgress').textContent='Scoring '+pendingSet.size+' objective'+(pendingSet.size===1?'':'s')+' across '+pool.length+' velocities… ('+pct+'%)'
        if(acc.done>=pool.length){
          for(let gi=0;gi<acc.task.slots.length;gi++){
            const slot=acc.task.slots[gi]
            acc.buckets[gi].sort((a,b)=>a.id-b.id)
            const entry=buildObjectiveEntry(slot,acc.buckets[gi])
            entries[slot.idx]=entry
            this.cfGoalCache.set(slot.cacheKey,entry)
            pendingSet.delete(slot.goal)
          }
          const cur=entries.map((e,i)=>e||{goal:this.cfObjectives[i],error:null,passCount:null,passIds:[],rows:[]})
          this.paintCfGoals(finalizeObjectiveComparison(baseMeta,cur),pendingSet)
        }
        if(finishedChunks>=totalChunks){
          $('cfGoalProgress').hidden=true
          this.cancelCf()
          return
        }
        nextChunk(w)
      }
      nextChunk(w)
    }
  }
  paintCfInterventions(rep){
    this.cfInterventions=rep
    const selObj=this.chosen??this.rows.find(r=>r.id===rep.selectedId)??{vel:rep.selectedVel}
    $('cfWorldLabel').textContent='Selected '+label(rep.selectedId)+' ('+speed(selObj)+' m/s) · Original 120/240/480 Hz: '+rep.originalRates.map(ok=>ok?'✓':'×').join(' / ')
    const rowsHtml=rep.results.map((r,idx)=>{
      if(r.pending){
        return '<tr><td><b>'+escape(r.label)+'</b><div class="cfRates">'+escape(r.summary)+'</div></td><td colspan="4" class="cfDetail">Simulating at 120 / 240 / 480 Hz in background worker…</td></tr>'
      }
      const rateStr=r.rates?r.rates.map((ok,k)=>([120,240,480][k]+'Hz '+(ok?'✓':'×'))).join(' · '):'Not simulated'
      const shift=r.pathShiftCm!=null?r.pathShiftCm.toFixed(1)+' cm':'—'
      const poolSurv=r.rates&&r.testedCount?r.survivedCount+' / '+r.testedCount+' (120 Hz)':r.testedCount===0&&r.rates?'0 nominal passes':'—'
      const blocked=Boolean(r.compileWarning)||r.status==='INVALIDATED'||r.status==='UNAVAILABLE'
      const replanBtn=!this.replan?'':
        r.status==='UNAVAILABLE'?'<button type="button" class="outline" disabled title="No legal placement for this intervention">Unavailable</button>':
        blocked?'<button type="button" class="outline" data-open-edit-iv="'+idx+'" title="Original objective no longer resolves; open modified world to choose a new goal">Edit goal…</button>':
        '<button type="button" class="outline" data-replan-iv="'+idx+'">Replan here</button>'
      return '<tr><td><b>'+escape(r.label)+'</b><div class="cfRates">'+escape(r.summary)+'</div></td>'+
        '<td><span class="cfTag '+r.status+'">'+r.status.replaceAll('_',' ')+'</span><div class="cfRates">'+rateStr+'</div></td>'+
        '<td class="cfNum">'+poolSurv+'<div class="cfRates">Δ '+shift+'</div></td>'+
        '<td class="cfDetail">'+escape(r.reason)+'</td><td class="cfAct">'+replanBtn+'</td></tr>'
    }).join('')
    $('cfWorldTable').innerHTML='<table class="cfTable"><thead><tr><th>Intervention</th><th>Selected launch</th><th>Pool subset</th><th>Why</th><th>Alternative</th></tr></thead><tbody>'+rowsHtml+'</tbody></table>'
    const goalText=$('goalText').value.trim()
    const replanOpts=autoRun=>({
      actorId:this.actor.id,
      horizon:val('horizon'),
      amount:$('amount').value,
      customLimits:$('customLimits').checked,
      limits:{
        minSpeed:$('minSpeed').value,maxSpeed:$('maxSpeed').value,
        heading:$('heading').value,spread:$('spread').value,
        lowY:$('lowY').value,highY:$('highY').value,
      },
      autoRun,
    })
    for(const b of $('cfWorldTable').querySelectorAll('[data-replan-iv]')){
      b.onclick=()=>{
        const entry=rep.results[Number(b.dataset.replanIv)]
        this.cancelCf()
        $('cfDialog').close()
        if(this.replan&&entry?.modifiedWorld){
          const nextGoal=remapGoalText(goalText,this.world,entry.modifiedWorld)
          this.replan(entry.modifiedWorld,nextGoal,replanOpts(true))
        }
      }
    }
    for(const b of $('cfWorldTable').querySelectorAll('[data-open-edit-iv]')){
      b.onclick=()=>{
        const entry=rep.results[Number(b.dataset.openEditIv)]
        this.cancelCf()
        $('cfDialog').close()
        if(this.replan&&entry?.modifiedWorld){
          // Remap #N references by stable body ID (replacing deleted ones with [removed: Name]) so numbers never shift silently!
          const remappedGoal=remapGoalText(goalText,this.world,entry.modifiedWorld)
          this.replan(entry.modifiedWorld,remappedGoal,replanOpts(false))
        }
      }
    }
  }
  renderCfInterventions(){
    this.cancelCf()
    this.cfWorldDone=true
    const jobId=this.cfJobId
    const seconds=val('horizon'), actorIdx=val('actor')
    const goalText=$('goalText').value.trim()
    const passing=this.rows.filter(r=>r.id!==0&&r.score?.pass).sort((a,b)=>a.id-b.id).slice(0,24)
    const testedPool=passing.map(a=>({id:a.id,vel:[...a.vel]}))
    const testedPoolIds=testedPool.map(a=>a.id)
    const sel=this.chosen!=null?this.chosen:(passing[0]??this.rows.find(r=>r.id!==0)??this.rows[0])
    const ivs=buildInterventions(this.world,actorIdx)
    const origComp=compileScenario(goalText,{engine:'rapier',world:this.world,actor:actorIdx})
    const sim=new Simulation(this.world,this.app.assets,this.app.views)
    let origFrozen
    try{
      origFrozen=freeze(sim,this.world,actorIdx)
      origFrozen.goal=origComp.goal
    }finally{sim.free()}
    $('cfWorldProgress').hidden=false
    $('cfWorldProgress').textContent='Checking baseline launch '+label(sel.id)+' at 120 / 240 / 480 Hz…'
    const w=this.cfWorker()
    const rep={
      mode:'counterfactual-interventions',
      worldFingerprint:worldFingerprint(this.world),
      worldName:this.world.name,
      actorId:this.actor.id,
      actorName:this.actor.name,
      goal:goalText,
      selectedId:sel.id,
      selectedVel:[...sel.vel],
      originalRates:[false,false,false],
      selectedRatesHz:[120,240,480],
      poolRateHz:120,
      testedPoolSize:testedPool.length,
      testedPoolIds,
      seconds,
      results:ivs.map(iv=>({id:iv.id,label:iv.label,summary:iv.summary,pending:true})),
    }
    let origRatePass=null, origPath=null, idx=0, curSpec=null
    let basePreflightIssues=null
    const stepNext=()=>{
      if(jobId!==this.cfJobId)return
      if(basePreflightIssues===null)basePreflightIssues=preflightRapier(this.world,{tol:.005,assets:this.app.assets})
      while(idx<ivs.length){
        const iv=ivs[idx]
        const prep=prepareSingleIntervention(this.world,actorIdx,goalText,origComp,iv,testedPoolIds,this.app.assets,basePreflightIssues)
        if(prep.done){
          rep.results[idx]={...prep.result,originalRates:origRatePass}
          idx++
          this.paintCfInterventions(rep)
          continue
        }
        curSpec=prep
        $('cfWorldProgress').textContent='Testing intervention '+(idx+1)+' of '+ivs.length+': '+iv.label+'…'
        w.postMessage({
          cfInterventionRun:{
            jobId,ivId:iv.id,origPath,modFrozen:prep.modFrozen,
            sel:{id:sel.id,vel:[...sel.vel]},testedPool,seconds,
          },
        })
        return
      }
      $('cfWorldProgress').hidden=true
      this.cancelCf()
    }
    w.onmessage=({data})=>{
      if(jobId!==this.cfJobId)return
      if(data.error){
        $('cfWorldProgress').textContent='Worker error: '+data.error
        this.cancelCf()
        return
      }
      if(data.cfOrigDone){
        origRatePass=data.origRatePass
        origPath=data.origPath
        rep.originalRates=origRatePass
        this.paintCfInterventions(rep)
        this.cfTimer=setTimeout(stepNext,0)
        return
      }
      if(data.cfIvDone&&curSpec){
        rep.results[idx]=finalizeInterventionRun(curSpec,origRatePass,data)
        idx++
        curSpec=null
        this.paintCfInterventions(rep)
        this.cfTimer=setTimeout(stepNext,0)
      }
    }
    w.postMessage({cfOrigRates:{jobId,frozen:origFrozen,sel:{id:sel.id,vel:[...sel.vel]},seconds}})
  }
  free(){
    this.cancelCf()
    if(this.cfWorkerUrl){URL.revokeObjectURL(this.cfWorkerUrl);this.cfWorkerUrl=null}
    this.proposalRequest?.abort()
    clearTimeout(this.pendingDraw)
    this.pool?.free()
    releaseSlot(this.slot)
    this.trails.free()
    this.restore()
    this.rows=this.ranked=[]
    this.preview=this.pool=this.frozen=this.chosen=this.previous=null
    $('events').replaceChildren()
    $('resultList').replaceChildren()
    document.body.classList.remove('exploring')
    $('worldMenu').disabled=false
    this.app.resize()
  }
}
