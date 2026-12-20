import {$,escape} from './ui.js'
import {nativePackage,nativeRequest,portable} from './mujoco-package.js'
import {NativeView} from './mujoco-view.js'
import {ScenarioPanel} from './scenario-panel.js'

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

export async function openNative(app,packet,exit,demo){
  const pkg=nativePackage(packet)
  const info=await nativeRequest({op:'open',root:pkg.root,files:pkg.files})
  const request=(op,params={})=>nativeRequest({op,session:info.session,...params})
  try{
    let result=info
    const m=info.model
    const stride=interval(m)
    if(demo||pkg.key!==undefined)result=await request('reset',{key:demo?0:pkg.key})
    if(pkg.ctrl?.length){
      if(!Array.isArray(pkg.ctrl)||pkg.ctrl.length>30000)throw Error('Invalid native control log.')
      result=await request('run',{start:0,steps:pkg.ctrl.length,stride:Math.max(stride,Math.ceil(pkg.ctrl.length/1800)),
        controller:{mode:'direct',values:pkg.ctrl[0],schedule:pkg.ctrl.map((values,tick)=>({tick,values}))}})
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
    panel.start(result,demo)
    if(pkg.scenario&&result.verification){
      $('mjClose').disabled=true
      try{await panel.scenario.restore(pkg.scenario)}
      finally{$('mjClose').disabled=false}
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
  start(result,demo){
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
    const groups=[...new Set(m.geoms.map(g=>g.group))].sort()
    options('mjGroup',[['All',-1],...groups.map(k=>['Group '+k,k])])
    $('mjKey').value=String(result.key)
    const settings=nativePackage(this.packet).settings
    const stored=settings&&['direct','pd'].includes(settings.mode)&&Array.isArray(settings.values)&&
      settings.values.length===m.actuators.length&&settings.values.every(Number.isFinite)&&
      [settings.kp,settings.kd].every(Number.isFinite)
    $('mjMode').value=demo?'pd':stored?settings.mode:'direct'
    $('mjMode').options[1].disabled=!m.actuators.some(a=>a.motor!==null)
    $('mjMode').disabled=!m.actuators.length
    $('mjKp').value=stored?settings.kp:42
    $('mjKd').value=stored?settings.kd:9
    $('mjDuration').value=demo?2.4:2
    $('mjSchedule').value=''
    $('mjScheduleBox').open=false
    $('mjScheduleBox').hidden=!m.actuators.length
    this.update(result)
    this.scenario=new ScenarioPanel(this,demo)
    this.controls(demo?[.72,0,0,.012]:stored?settings.values:null)
    this.fit()
    this.status(result.verification?'Replayed the saved native control log. Scrub to branch.':
      'Adjust controls, then simulate. Scrub to branch from a recorded state.')
    click('mjRun',()=>this.simulate(false))
    click('mjStep',()=>this.simulate(true))
    click('mjReset',()=>this.reset())
    click('mjClose',()=>this.exit())
    click('mjPlay',()=>this.toggle())
    click('mjSave',()=>this.save())
    on('mjKey','change',()=>this.reset())
    on('mjMode','change',()=>{this.controls();$('mjSchedule').value=''})
    on('mjSeek','input',()=>{this.play(false);this.seek(+$('mjSeek').value)})
    on('mjFocus','change',()=>this.fit())
    on('mjGroup','change',()=>{
      const group=+$('mjGroup').value
      for(const {g,mesh} of this.view.parts)mesh.visible=group===-1||g.group===group
      this.view.app.dirty=true
    })
    window.addEventListener('pagehide',()=>this.closeSession(),{signal:this.abort.signal})
    $('mjPanel').scrollTop=$('mjMonitor').scrollTop=0
  }
  controls(preset){
    const m=this.model,pd=$('mjMode').value==='pd'
    $('mjGains').hidden=!pd
    $('mjNote').textContent=!m.actuators.length?'Passive dynamics. No actuators in this model.':pd?
      'Joint targets use radians or metres. PD runs every physics step. Other channels use direct controls.':
      'Commands use the model’s actuator units and control limits.'
    $('mjActTitle').textContent='Actuators · '+m.actuators.length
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
      slider.oninput=()=>input.value=slider.value
      input.oninput=()=>slider.value=input.value
      return {label,input}
    })
    $('mjControls').replaceChildren(...this.inputs.map(x=>x.label))
  }
  status(message,error=false){
    $('mjStatus').textContent=message
    $('mjStatus').classList.toggle('bad',error)
  }
  async task(fn){
    if(this.waiting)return
    this.waiting=true
    this.play(false)
    const disabled=[...document.querySelectorAll('#mjPanel :is(input,button,select,textarea),#mjScenario :is(input,select,button):not(#mjStop),#mjSave,#mjPlay,#mjSeek')].filter(e=>!e.disabled)
    disabled.forEach(e=>e.disabled=true)
    try{await fn()}catch(e){if(!this.closed)this.status(e.message,true)}
    finally{
      this.waiting=false
      if(!this.closed){
        disabled.forEach(e=>e.disabled=false)
        $('mjPlay').disabled=$('mjSeek').disabled=this.frames.length<2
      }
    }
  }
  reset(){
    this.task(async()=>{
      let result
      try{result=await this.request('reset',{key:+$('mjKey').value})}
      catch(e){$('mjKey').value=String(this.key);throw e}
      if(this.closed)return
      this.update(result)
      this.status('Reset to the selected native state. Controller settings retained.')
    })
  }
  simulate(single){
    this.task(async()=>{
      const m=this.model
      const steps=single?1:Math.max(1,Math.round($('mjDuration').valueAsNumber/m.dt))
      if(!single&&$('mjDuration').valueAsNumber<=0||!Number.isFinite(steps))throw Error('Choose a positive duration.')
      const values=this.inputs.map(({input})=>{
        if(!Number.isFinite(input.valueAsNumber)||input.min&&input.valueAsNumber<+input.min||
          input.max&&input.valueAsNumber>+input.max)throw Error('Check the actuator values and limits.')
        return input.valueAsNumber
      })
      const controller={mode:$('mjMode').value,values,kp:$('mjKp').valueAsNumber,kd:$('mjKd').valueAsNumber,
        schedule:single?[]:JSON.parse($('mjSchedule').value.trim()||'[]')}
      const start=this.frames[this.index].tick
      this.status('Simulating and verifying against a fresh MuJoCo state…')
      const result=await this.request('run',{controller,start,steps,stride:interval(m)})
      if(this.closed)return
      this.update(result,single?result.frames.length-1:this.index)
      this.status(steps+' new steps · '+Math.round(result.ms)+' ms before verification · Changed commands replace the future from the cursor.')
      if(!single)this.play(true)
    })
  }
  update(result,index=0){
    this.verifiedScenario=null
    this.scenario?.clear()
    this.frames=result.frames
    this.key=result.key
    $('mjSeek').max=this.frames.length-1
    $('mjSeek').disabled=$('mjPlay').disabled=this.frames.length<2
    const v=result.verification
    $('mjCheck').className=v?(v.ok?'good':'bad'):''
    $('mjCheck').textContent=v?(v.ok?'Replay verified':'Replay mismatch')+' · '+v.ticks+' steps · '+v.samples+
      ' samples · max error '+Math.max(...Object.values(v.maxError)).toExponential(1)+' · '+v.contactMismatches+
      ' contact count mismatches':'Each run is replayed from the initial state with its recorded controls.'
    this.play(false)
    this.seek(index)
  }
  seek(index){
    this.index=index
    const f=this.frames[index],m=this.model
    this.view.pose(f)
    $('mjSeek').value=index
    $('mjTime').textContent=f.time.toFixed(3)+' s'
    $('mjBadge').textContent='Step '+f.tick+' · '+f.contacts+' contacts'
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
      const {qpos,qvel,act}=this.frames.at(-1)
      trace.final={qpos,qvel,act}
      trace.settings={mode:$('mjMode').value,values:this.inputs.map(({input})=>input.valueAsNumber),
        kp:$('mjKp').valueAsNumber,kd:$('mjKd').valueAsNumber}
      const data=portable(this.packet,this.info,this.frames[0],trace)
      const a=document.createElement('a')
      a.href=URL.createObjectURL(new Blob([data],{type:'application/json'}))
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
    document.body.classList.remove('native')
  }
}
