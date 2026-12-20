import * as T from 'three'
import { Line2 } from 'three/addons/lines/Line2.js'
import { LineMaterial } from 'three/addons/lines/LineMaterial.js'
import { LineGeometry } from 'three/addons/lines/LineGeometry.js'
import { $,icon } from './ui.js'
import { steps,features,rollout,infer } from './v2.js'
import { applyPose } from './world.js'
import { recordedWorld, embeddedClip } from './context.js'

const keys=['v2Observed','v2Learned','v2Base']
const colors=[0x007762,0x5146e5,0xd96713]
function vector(id,label,values){
  $(id).innerHTML='<div class="v2Caption">'+label+' · N s</div><div class="v2Vector">'+
    values.map((v,i)=>'<label>'+'XYZ'[i]+'<input type="number" min="-1000" max="1000" step="any" value="'+v+'"></label>').join('')+'</div>'
}
function read(id){
  return Array.from($(id).querySelectorAll('input'),e=>{
    if(!Number.isFinite(e.valueAsNumber)||!e.validity.valid)throw Error('Set all three impulse values between −1000 and 1000.')
    return e.valueAsNumber
  })
}
function clipDistance(a,b){
  return a.path.at(-1).distanceTo(b.path.at(-1))
}
function line(path,index){
  const points=new LineGeometry().setPositions(path.flatMap(p=>p.toArray()))
  const material=new LineMaterial({color:colors[index],linewidth:index===0?3.8:3.1,dashed:index===0,
    dashSize:.13,gapSize:.085,depthTest:false,depthWrite:false,transparent:true,fog:false})
  const trace=new Line2(points,material)
  trace.computeLineDistances()
  trace.renderOrder=20-index
  const marker=new T.Mesh(new T.SphereGeometry(.085,16,12),
    new T.MeshBasicMaterial({color:colors[index],transparent:true,depthTest:false,depthWrite:false}))
  marker.renderOrder=25-index
  trace.add(marker)
  return {trace,marker}
}

export class Comparison{
  constructor(app,world,selected,close,exportWorld){
    this.app=app
    this.world=world
    this.moving=world.items.filter(i=>i.dynamic)
    this.lines=[]
    this.abort=new AbortController()
    this.branches=[]
    this.step=0
    this.generation=0
    document.body.classList.add('comparing')
    app.select(null,'select',true)
    app.showCollider(null)
    const on=(id,event,action)=>$(id).addEventListener(event,action,{signal:this.abort.signal})
    const click=(id,action)=>on(id,'click',action)
    const actor=$('v2Actor')
    actor.replaceChildren(...this.moving.map((i,j)=>new Option(i.name+' · #'+(world.items.indexOf(i)+1),String(j))))
    actor.selectedIndex=Math.max(0,this.moving.findIndex(i=>i.id===selected))
    $('v2Effect').value='none'
    $('v2Device').textContent='Connecting to local V2…'
    $('v2Speed').value='1'
    vector('v2Demo','Demo impulse',[4,1.5,0])
    vector('v2Push','Test impulse',[3,2,1])
    click('v2Exit',close)
    click('v2Record',()=>this.record())
    click('v2Replay',()=>{
      this.show([this.demo],true)
      this.status('Replaying the recorded impulse. Compare again to return to the test push.')
    })
    click('v2Save',()=>this.save())
    click('v2Bundle',()=>{
      try{exportWorld(recordedWorld(world,this.payload.plan,this.payload.observed,this.effect))}
      catch(e){this.status(e.message,true)}
    })
    click('v2Load',()=>$('v2File').click())
    const clip=embeddedClip(world)
    $('v2Embedded').hidden=!clip
    if(clip)click('v2Embedded',()=>this.openClip(clip))
    on('v2File','change',e=>this.load(e.target))
    click('v2Run',()=>this.compare())
    click('v2Fit',()=>this.fit())
    click('v2Play',()=>this.toggle())
    on('v2Scrub','input',()=>{this.play(false);this.seek(Number($('v2Scrub').value))})
    for(const id of ['v2Demo','v2Actor','v2Effect'])on(id,'input',()=>this.reset())
    on('v2Push','input',()=>{
      if(this.demo&&this.branches.length>1){
        this.show([this.demo],false)
        this.status('Test impulse changed. Compare again to update the forecasts.')
      }
    })
    keys.forEach((id,i)=>click(id,()=>{
      if(this.branches[i]){this.active=i;this.seek(this.step)}
    }))
    this.reset()
    this.ready=infer({op:'status'},this.abort.signal).then(info=>{
      if(!this.closed)this.device(info)
    }).catch(e=>{
      if(!this.closed)$('v2Device').textContent=e.message
    })
  }
  get actor(){return this.moving[Number($('v2Actor').value)]}
  get effect(){return $('v2Effect').value}
  device(info){
    $('v2Device').textContent='V2 · '+(info.parameters/1e6).toFixed(2)+'M · '+info.device.replace('NVIDIA GeForce ','')
    $('v2Device').title='Verified weights '+info.weights
  }
  status(text,error=false){
    $('v2Status').textContent=text
    $('v2Status').classList.toggle('v2Error',error)
  }
  clear(){
    this.play(false)
    for(const {trace,marker} of this.lines){
      this.app.scene.remove(trace)
      for(const obj of [trace,marker]){obj.geometry.dispose();obj.material.dispose()}
    }
    this.lines=[]
    this.branches=[]
    for(const i of this.world.items)applyPose(this.app.views.get(i.id),i)
    this.app.dirty=true
  }
  reset(){
    this.generation++
    this.clear()
    this.demo=this.model=this.payload=null
    $('v2Explain').textContent={
      none:'Both simulators know the authored settings. Conventional physics should match the reference.',
      wind:'Only the recorded object feels an extra 2.4 m/s² along +Z. The forecasts see its motion, without the wind setting.',
      drag:'Only the recorded object feels extra drag proportional to velocity. The forecasts do not receive its strength.'
    }[this.effect]
    for(const id of ['v2Play','v2Scrub','v2Fit','v2Run','v2Save','v2Replay','v2Bundle'])$(id).disabled=true
    $('v2Run').textContent='Compare forecasts'
    $('v2Scrub').value='0'
    $('v2Time').textContent='0.00 / 1.50 s'
    $('v2Metrics').hidden=$('v2Legend').hidden=true
    this.status('Push the object to record 18 tracked samples. The starting scene stays unchanged.')
  }
  plan(id){
    return [{frame:0,body:Number($('v2Actor').value),impulse:read(id)}]
  }
  record(saved){
    this.reset()
    try{
      const scene=features(this.world,this.app.assets,this.actor)
      const plan=this.plan('v2Demo')
      const demo=rollout(this.world,this.app.assets,this.actor,plan,{effect:this.effect})
      const nominal=this.effect==='none'?demo:rollout(this.world,this.app.assets,this.actor,plan)
      if(saved&&JSON.stringify(saved.observed)!==JSON.stringify(demo.trajectory))
        throw Error('This clip does not replay in this world. Check the scene, pose and body order.')
      this.demo=demo
      this.payload={op:'predict',scene,plan,observed:saved?.observed??demo.trajectory,nominal:nominal.trajectory}
      this.show([demo],true)
      $('v2Run').disabled=$('v2Save').disabled=$('v2Replay').disabled=$('v2Bundle').disabled=false
      this.status((saved?'Opened':'Recorded')+' 18 samples at 12 Hz. Change the test impulse to explore another future.')
    }catch(e){this.status(e.message,true)}
  }
  save(){
    const record={format:'afterimage-clip-1',actor:this.plan('v2Demo')[0].body,effect:this.effect,
      frames:18,fps:12,impulse:read('v2Demo'),observed:this.payload.observed}
    const a=document.createElement('a')
    a.href=URL.createObjectURL(new Blob([JSON.stringify(record)],{type:'application/json'}))
    a.download='Afterimage-demo.json'
    a.click()
    setTimeout(()=>URL.revokeObjectURL(a.href),1000)
  }
  async load(input){
    const file=input.files[0]
    input.value=''
    if(!file)return
    try{
      if(file.size>1024**2)throw Error('Clip exceeds 1 MiB.')
      const c=JSON.parse(await file.text())
      if(this.closed)return
      if(c.format!=='afterimage-clip-1'||c.frames!==18||c.fps!==12||!Number.isInteger(c.actor)||!this.moving[c.actor]||
         !['none','wind','drag'].includes(c.effect)||!Array.isArray(c.impulse)||c.impulse.length!==3||!c.impulse.every(Number.isFinite))
        throw Error('Choose an Afterimage demo JSON for this scene.')
      this.openClip(c)
    }catch(e){if(!this.closed)this.status(e.message,true)}
  }
  openClip(c){
    $('v2Actor').value=String(c.actor)
    $('v2Effect').value=c.effect
    vector('v2Demo','Demo impulse',c.impulse)
    this.record(c)
  }
  async compare(){
    const token=this.generation
    const run=$('v2Run')
    try{
      if(!this.demo||run.disabled)return
      read('v2Push')
      run.disabled=true
      run.textContent='Predicting…'
      this.status('Reading the demonstration on the local GPU…')
      await this.ready
      if(this.closed||token!==this.generation)return
      const cached=!!this.model
      const model=this.model??await infer(this.payload,this.abort.signal)
      if(this.closed||token!==this.generation)return
      this.device(model)
      this.model=model
      const plan=this.plan('v2Push')
      const launch=options=>rollout(this.world,this.app.assets,this.actor,plan,options)
      const conventional=launch({})
      const learned=launch({program:model.program})
      const reference=launch({effect:this.effect})
      this.show([reference,learned,conventional],true)
      $('v2LE').textContent=clipDistance(learned,reference).toFixed(3)+' m'
      $('v2BE').textContent=clipDistance(conventional,reference).toFixed(3)+' m'
      $('v2Timing').textContent=(cached?'Reused V2 program':'V2 inference')+' · '+model.ms+' ms'+(cached?' initially':'')+' · '+model.peakMiB+' MiB peak. Physics runs locally on the CPU.'
      this.status(JSON.stringify(plan)===JSON.stringify(this.payload.plan)?
        'Same push as the demonstration. Change the test impulse to test transfer.':
        'Select a path label to replay its full scene. Errors use the reference endpoint at 1.50 s.')
      $('v2Metrics').scrollIntoView({block:'nearest'})
    }catch(e){
      if(!this.closed&&token===this.generation)this.status(e.message,true)
    }finally{
      if(!this.closed&&token===this.generation){run.textContent='Compare forecasts';run.disabled=!this.demo}
    }
  }
  show(branches,start){
    this.clear()
    this.branches=branches
    this.active=0
    $('v2Legend').hidden=false
    $('v2Observed').textContent=branches.length>1?'Reference':'Recording'
    $('v2Metrics').hidden=branches.length===1
    keys.forEach((k,i)=>$(k).hidden=!branches[i])
    for(const id of ['v2Play','v2Scrub','v2Fit'])$(id).disabled=false
    this.lines=branches.map(({path},i)=>line(path,i))
    for(const {trace} of this.lines)this.app.scene.add(trace)
    this.seek(0)
    if(start){this.fit();this.play(true)}
  }
  fit(){
    if(!this.branches.length)return
    const bounds=new T.Box3().setFromPoints(this.branches.flatMap(r=>r.path)).expandByScalar(.55)
    this.app.fit(this.actor.id,undefined,bounds)
  }
  seek(k){
    this.step=k
    const frame=this.branches[this.active].frames[k]
    this.world.items.forEach((obj,i)=>{
      if(!obj.dynamic)return
      const node=this.app.views.get(obj.id)
      node.position.fromArray(frame,13*i)
      node.quaternion.fromArray(frame,13*i+3)
    })
    this.lines.forEach(({marker,trace},i)=>{
      marker.position.copy(this.branches[i].path[k])
      marker.visible=i!==this.active
      trace.material.opacity=i===this.active?1:.8
      $(keys[i]).setAttribute('aria-pressed',String(i===this.active))
    })
    $('v2Scrub').value=String(k)
    $('v2Time').textContent=(k/60).toFixed(2)+' / 1.50 s'
    this.app.dirty=true
  }
  toggle(){if(this.branches.length)this.play(!this.playing)}
  play(value){
    this.playing=value
    if(value){
      if(this.step===steps)this.seek(0)
      this.t=performance.now()
      this.cursor=this.step
    }
    $('v2Play').innerHTML=icon(value?'Pause':'Play')+(value?'Pause':'Play')
  }
  tick(t){
    if(!this.playing)return
    this.cursor+=Math.max(0,t-this.t)*.06*Number($('v2Speed').value)
    this.t=t
    this.seek(Math.min(steps,Math.floor(this.cursor)))
    if(this.step===steps)this.play(false)
  }
  free(){
    this.closed=true
    this.abort.abort()
    this.clear()
    document.body.classList.remove('comparing')
  }
}
