import {$} from './ui.js'
import {compileScenario,nativeNames} from './scenario.js'

const round=n=>String(+n.toFixed(4))

function measurement(model,r,v){
  if(v===null)return 'no contact'
  if(['touch','avoid'].includes(r.kind))return round(v)+' s'
  if(r.kind==='joint'&&model.joints[r.a].kind==='hinge')return round(v*180/Math.PI)+'°'
  return round(v)+(r.kind==='topple'?'°':r.kind==='sensor'?'':' m')
}

function examples(m,demo){
  const list=[]
  if(demo===true)list.push('Knock over the orange parcel without touching the blue parcel',
    'Tool touches orange parcel then orange parcel touches gold parcel',
    'Knock over the orange parcel and keep the blue parcel still')
  if(demo==='agent'||(m.bodies.some(b=>b.name==='torso')&&m.actuators.length===6&&m.joints[0]?.name==='rootx'))
    list.push('Move torso by at least 8 m along +X')
  const free=m.joints.find(j=>j.kind==='free'&&!m.driven.includes(j.body))
  if(free&&m.driven.length)list.push('Touch #'+free.body,'Move #'+free.body+' 10 cm')
  const joints=m.joints.filter(j=>['hinge','slide'].includes(j.kind))
  for(const j of joints.slice(0,4)){
    const angle=j.kind==='hinge'
    const target=j.limits?j.limits[0]*.3+j.limits[1]*.7:angle?Math.PI/4:.1
    list.push('Set joint '+j.name+' to '+(angle?round(target*180/Math.PI)+' degrees':round(target*100)+' cm'))
  }
  if(m.driven.length)list.push('Move #'+m.driven.at(-1)+' 5 cm')
  return list
}

export class ScenarioPanel{
  constructor(panel,demo){
    this.panel=panel
    const m=panel.model,names=nativeNames(m)
    this.context={model:m,names,engine:'mujoco'}
    const on=(id,event,fn)=>$(id).addEventListener(event,fn,{signal:panel.abort.signal})
    const input=$('mjPrompt'),pick=$('mjNames'),samples=$('mjExamples')
    const choices=examples(m,demo)
    samples.replaceChildren(new Option('Examples',''),...choices.map(s=>new Option(s,s)))
    pick.replaceChildren(new Option('Insert name',''),
      ...names.objects.map(o=>new Option(o.label,'#'+o.id)),
      ...names.points.map(x=>new Option(x.type+' '+x.name,x.type+' '+x.name)),
      ...m.joints.filter(j=>['slide','hinge'].includes(j.kind)).map(j=>new Option('joint '+j.name,'joint '+j.name)),
      ...m.sensors.filter(s=>s.size===1).map(s=>new Option('sensor '+s.name,'sensor '+s.name)))
    input.value=demo?choices[0]:''
    $('mjStop').hidden=true
    $('mjFind').hidden=false
    $('mjBudget').value=96
    $('mjStages').value=3
    $('mjStrategy').value='native'
    on('mjStrategy','change',()=>this.clear())
    on('mjExamples','change',()=>{
      if(!samples.value)return
      input.value=samples.value
      samples.value=''
      input.focus()
      this.clear()
    })
    on('mjNames','change',()=>{
      if(!pick.value)return
      const start=input.selectionStart,end=input.selectionEnd
      const prefix=start&&!/\s/.test(input.value[start-1])?' ':''
      input.setRangeText(prefix+pick.value+' ',start,end,'end')
      pick.value=''
      input.focus()
      this.clear()
    })
    on('mjPrompt','input',()=>this.clear())
    on('mjStop','click',()=>{
      this.cancel=true
      $('mjStop').disabled=true
      this.message('Stopping after the current batch…')
    })
    on('mjScenario','submit',e=>{
      e.preventDefault()
      if(!panel.waiting&&this.parsed)panel.task(()=>this.search())
    })
    this.clear()
  }
  message(text,state=''){
    $('mjSearchResult').textContent=text
    $('mjSearchResult').className=state
  }
  async restore({prompt,start}){
    const p=this.panel
    await p.task(async()=>{
      if(typeof prompt!=='string'||prompt.length>320)throw Error('Invalid saved prompt.')
      $('mjPrompt').value=prompt
      this.clear()
      if(!this.parsed)throw Error('The saved goal could not be interpreted. Only the motion was replayed.')
      $('mjFind').disabled=true
      this.message('Rechecking saved goal…')
      let check
      try{check=await p.request('check',{start,rules:this.parsed.goal.rules})}
      catch(e){this.message('Could not verify saved goal','bad');throw e}
      this.show(check.goal)
      if(!check.ok||!check.goal.ok){
        this.message('Saved goal failed replay','bad')
        return
      }
      p.verifiedScenario={prompt,start}
      $('mjDuration').value=(check.ticks-start)*p.model.dt
      this.message('Goal verified · saved run from step '+start,'good')
    })
    $('mjFind').disabled=!this.parsed
  }
  clear(){
    const text=$('mjPrompt').value.trim(),box=$('mjRules')
    this.parsed=null
    this.panel.invalidatePlanRisk?.()
    this.panel.invalidateAuditDerived?.()
    box.className=''
    this.message('Search starts at the cursor')
    this.method()
    try{
      if(!this.panel.model.actuators.length)throw Error('This model has no actuators to search. You can still simulate it.')
      if(text){
        this.parsed=compileScenario(text,this.context)
        this.show()
      }else box.textContent='Choose an example or name a body, joint, site, geom or sensor.'
    }catch(e){
      box.className='bad'
      box.textContent=e.message
    }
    $('mjFind').disabled=!this.parsed
  }
  method(r){
    const label=$('mjMethod'),strategy=$('mjStrategy').value
    label.hidden=strategy==='native'
    if(label.hidden)return
    if(strategy==='proposal'){
      const q=r?.proposal
      label.textContent=q?q.device.toUpperCase()+' · '+q.generated+' proposals · '+q.probes+' probes · '+r.tried+' trials including hold':
        'Untrained · 4,096 proposals. Use direct actuator controls, 3 stages and 2–129 trials. Native probes are extra.'
      return
    }
    const s=r?.screen
    if(!r){
      label.textContent=(strategy==='v2'?'Experimental · V2 estimates physical properties from held motion on CUDA. ':'Fast physics uses a larger timestep. ')+
        'Only shortlisted actions get a full MuJoCo test. This can miss solutions.'
    }else if(!s){
      label.textContent='Native evaluation only · No screening needed.'
    }else{
      label.textContent=(s.device?'V2 · '+s.device.replace('NVIDIA GeForce ','')+' · '+Math.round(s.modelMs)+' ms inference'+
        (s.loadMs>10?' · '+Math.round(s.loadMs)+' ms loading':''):'Fast physics')+
        ' · '+s.screened+' screened · '+r.tried+' native trials including hold'+
        (s.discardedUnstable?' · '+s.discardedUnstable+' unstable drafts':'')
    }
  }
  show(result){
    const {goal,lines}=this.parsed
    const m=this.panel.model
    $('mjRules').replaceChildren(...lines.map((line,i)=>{
      const item=document.createElement('div'),row=result?.rows[i]
      item.textContent=line
      if(row){
        item.className=row.ok?'good':'bad'
        item.textContent=(row.ok?'✓ ':'× ')+line+' · '+measurement(m,goal.rules[i],row.value)
      }
      return item
    }))
  }
  async search(){
    const begin=performance.now(),strategy=$('mjStrategy').value
    const elapsed=()=>Math.round(performance.now()-begin)+' ms total'
    const p=this.panel,m=p.model,index=p.index,start=p.frames[index].tick
    const seconds=$('mjDuration').valueAsNumber
    const steps=Math.max(1,Math.round(seconds/m.dt))
    const budget=$('mjBudget').valueAsNumber,stages=$('mjStages').valueAsNumber
    const mode=$('mjMode').value,kp=$('mjKp').valueAsNumber,kd=$('mjKd').valueAsNumber
    this.cancel=false
    $('mjStop').disabled=false
    $('mjStop').hidden=false
    $('mjFind').hidden=true
    this.show()
    this.method()
    this.message(strategy==='v2'?'Testing hold and preparing V2…':'Testing held controls…')
    p.status('Searching from step '+start+' · Only a verified result replaces the future.')
    let pending=false
    try{
      if(!(seconds>0))throw Error('Choose a positive duration.')
      // Keep the open-loop force-field variant confined to the benchmark.
      const q={start,steps,mode,kp,kd,budget,stages,strategy:strategy==='v2'?'properties':strategy,rules:this.parsed.goal.rules}
      pending=true
      let r=await p.request('plan',q)
      while(!r.done&&!this.cancel&&!p.closed){
        this.method(r)
        this.message(r.proposed+' / '+budget+' proposed · '+r.ms+' ms')
        this.show(r.best)
        r=await p.request('more')
      }
      if(p.closed)return
      if(this.cancel||!r.found){
        await p.request('stop')
        pending=false
        if(p.closed)return
        this.method(r)
        this.show(this.cancel?null:r.best)
        this.message((this.cancel?'Stopped':'No solution found')+' · '+elapsed(),this.cancel?'':'bad')
        p.status('Timeline unchanged.'+(!this.cancel&&r.best?' Checks show the closest trial. Try another duration or more stages.':'')+
          (r.unstable?' '+r.unstable+' unstable trials skipped.':''))
        return
      }
      $('mjStop').disabled=true
      this.message('Replaying from the initial state…')
      const out=await p.request('accept',{stride:Math.max(1,Math.round(1/(60*m.dt)))})
      const time=elapsed()
      pending=false
      if(p.closed)return
      p.update(out,index)
      p.verifiedScenario={prompt:$('mjPrompt').value,start}
      const recipe=out.recipe
      $('mjMode').value=recipe.mode
      p.controls(recipe.values)
      $('mjSchedule').value=recipe.schedule.length?JSON.stringify(recipe.schedule):''
      p.acceptedPlan={start,steps,recipe}
      this.show(out.verification.goal)
      this.method(r)
      this.message('Goal verified · '+(r.baseline?.ok?'held controls suffice · ':r.screen?'':r.tried+' trials · ')+time,'good')
      const count=1+recipe.schedule.length
      p.status('From step '+start+' for '+round(steps*m.dt)+' s · '+count+' control '+(count===1?'stage':'stages')+
        (r.baseline?.ok?'':' · '+(r.baseline?'Holding controls failed.':'Held controls were unstable.'))+
        (count===1?' See actuators.':' See actuators and Command sequence.'))
      p.play(true)
    }catch(e){
      if(!p.closed)this.message('Search failed','bad')
      throw e
    }finally{
      if(pending&&!p.closed)await p.request('stop').catch(()=>{})
      if(!p.closed){
        $('mjStop').hidden=true
        $('mjFind').hidden=false
      }
    }
  }
}

