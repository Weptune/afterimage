import * as T from 'three'
import { Line2 } from 'three/addons/lines/Line2.js'
import { LineMaterial } from 'three/addons/lines/LineMaterial.js'
import { LineGeometry } from 'three/addons/lines/LineGeometry.js'
import { $, escape } from './ui.js'

async function callHidden(payload, signal){
  const res=await fetch('/api/hidden',{
    method:'POST',
    headers:{'Content-Type':'application/json','x-afterimage':'hidden'},
    body:JSON.stringify(payload),
    signal
  })
  const data=await res.json().catch(()=>({error:'Unexpected response from /api/hidden.'}))
  if(!res.ok||data.error)throw Error(data.error||'Local hidden-mechanism service unavailable.')
  return data
}

function makeLine(points, color, {width=3.2, dashed=false, opacity=0.92, order=20, markerRadius=0.058}={}){
  const flat=points.flat()
  const geom=new LineGeometry().setPositions(flat)
  const mat=new LineMaterial({
    color:new T.Color(color),
    linewidth:width,
    dashed,
    dashSize:0.09,
    gapSize:0.06,
    transparent:true,
    opacity,
    depthTest:false,
    depthWrite:false,
    fog:false
  })
  const line=new Line2(geom,mat)
  line.computeLineDistances()
  line.renderOrder=order
  let marker=null
  if(markerRadius>0&&points.length){
    const last=points[points.length-1]
    marker=new T.Mesh(
      new T.SphereGeometry(markerRadius,16,12),
      new T.MeshBasicMaterial({color:new T.Color(color),transparent:true,opacity,depthTest:false,depthWrite:false})
    )
    marker.position.set(last[0],last[1],last[2])
    marker.renderOrder=order+5
    line.add(marker)
  }
  return {line,mat,marker}
}

function disposeObject(obj){
  obj.traverse(node=>{
    if(node.geometry)node.geometry.dispose()
    if(node.material){
      for(const m of [node.material].flat())m.dispose()
    }
  })
}

export class HiddenPanel{
  constructor(app, close){
    this.app=app
    this.close=close
    this.abort=new AbortController()
    this.variant='tether'
    this.sessionId=null
    this.data=null
    this.tested=false
    this.anim=null
    this.pathMap=new Map()
    this.extraLines=[]
    this.prevGroupVis=app.group.visible
    this.prevZonesVis=app.zones.visible

    document.body.classList.add('hidden-mode')
    app.select(null,'select',true)
    app.showCollider(null)
    app.group.visible=false
    app.zones.visible=false

    this.stage=new T.Group()
    this.traces=new T.Group()
    this.stage.add(this.traces)
    this.buildStage()
    app.scene.add(this.stage)

    const on=(id,ev,fn)=>$(id).addEventListener(ev,fn,{signal:this.abort.signal})
    on('hidExit','click',()=>this.close())
    on('hidVarTether','click',()=>this.loadVariant('tether'))
    on('hidVarFree','click',()=>this.loadVariant('free'))
    on('hidRunTest','click',()=>this.runTest())
    on('hidReplayPlan','click',()=>this.replayPlan())
    on('hidResetDemo','click',()=>this.loadVariant(this.variant))

    this.loadVariant('tether')
  }

  buildStage(){
    // Clean minimalist track, start tick, Clip 1 reach tick, and green goal pad
    const track=new T.Mesh(
      new T.BoxGeometry(5.2,0.025,0.72),
      new T.MeshStandardMaterial({color:0xf3f4f0,roughness:0.86,metalness:0.02})
    )
    track.position.set(0.35,0.0125,0)
    track.receiveShadow=true
    this.stage.add(track)

    // Subtle start line (x = 0)
    const startMark=new T.Mesh(
      new T.BoxGeometry(0.02,0.03,0.64),
      new T.MeshStandardMaterial({color:0x94a3b8,roughness:0.6})
    )
    startMark.position.set(0,0.016,0)
    this.stage.add(startMark)

    // Green goal pad (x = 1.35 m, threshold >= 1.22 m)
    const goalPad=new T.Mesh(
      new T.CylinderGeometry(0.28,0.28,0.028,32),
      new T.MeshStandardMaterial({color:0x10b981,roughness:0.55,metalness:0.05})
    )
    goalPad.position.set(1.35,0.015,0)
    goalPad.receiveShadow=true
    this.stage.add(goalPad)

    const goalRing=new T.Mesh(
      new T.RingGeometry(0.29,0.34,36),
      new T.MeshBasicMaterial({color:0x059669,side:T.DoubleSide})
    )
    goalRing.rotation.x=-Math.PI/2
    goalRing.position.set(1.35,0.031,0)
    this.stage.add(goalRing)

    // Movable ball (radius 0.18 m matching MuJoCo XML)
    this.ball=new T.Mesh(
      new T.SphereGeometry(0.18,28,20),
      new T.MeshStandardMaterial({color:0xe8590c,roughness:0.35,metalness:0.08})
    )
    this.ball.castShadow=true
    this.ball.position.set(0,0.18,0)
    this.stage.add(this.ball)
  }

  fit(){
    const c=this.app.controls, cam=this.app.camera
    c.target.set(0.75,0.18,0)
    cam.position.set(0.75,1.85,3.25)
    c.update()
    this.app.dirty=true
  }

  status(msg, err=false){
    const el=$('hidStatus')
    el.textContent=msg
    el.classList.toggle('err',err)
  }

  clearTraces(){
    this.stopAnim()
    while(this.traces.children.length){
      const ch=this.traces.children[0]
      this.traces.remove(ch)
      disposeObject(ch)
    }
    this.pathMap.clear()
    this.extraLines=[]
    this.ball.position.set(0,0.18,0)
    this.app.dirty=true
  }

  stopAnim(){
    if(this.anim){cancelAnimationFrame(this.anim);this.anim=null}
  }

  animateBall(points, durationMs=650){
    this.stopAnim()
    if(!points||points.length<2)return
    const t0=performance.now()
    const step=now=>{
      if(this.closed)return
      const u=Math.min(1,(now-t0)/durationMs)
      const f=u*(points.length-1)
      const i=Math.max(0,Math.min(points.length-2,Math.floor(f)))
      const a=Math.max(0,Math.min(1,f-i))
      const p0=points[i], p1=points[i+1]
      if(!p0||!p1){this.anim=null;return}
      this.ball.position.set(
        p0[0]+(p1[0]-p0[0])*a,
        0.18,
        p0[2]+(p1[2]-p0[2])*a
      )
      this.app.dirty=true
      if(u<1)this.anim=requestAnimationFrame(step)
      else this.anim=null
    }
    this.anim=requestAnimationFrame(step)
  }

  setVariantButtons(v){
    $('hidVarTether').setAttribute('aria-pressed',String(v==='tether'))
    $('hidVarFree').setAttribute('aria-pressed',String(v==='free'))
  }

  async loadVariant(variant){
    this.variant=variant
    this.tested=false
    this.setVariantButtons(variant)
    this.clearTraces()
    $('hidRunTest').disabled=true
    $('hidReplayPlan').disabled=true
    $('hidList').innerHTML=''
    $('hidPlanCard').hidden=true
    this.status('Running Clip 1 and building surviving explanations…')
    try{
      const res=await callHidden({op:'demo_init',variant},this.abort.signal)
      if(this.closed)return
      this.sessionId=res.session_id
      this.data=res
      $('hidRung').textContent=res.rung_label
      $('hidTwinBadge').textContent='Clip 1 diff: '+res.twin_diff_m.toFixed(3)+' m (identical)'
      $('hidClipNote').textContent='Gentle push ended at x = '+res.clip1_end_x.toFixed(2)+' m. Both worlds look identical so far, leaving '+res.explanations.length+' explanations alive.'
      $('hidTestSummary').textContent='Goal-aware EIG push ('+res.test_action.mean_force_n.toFixed(1)+' N avg, '+res.test_action.duration_s.toFixed(2)+' s)'
      $('hidTestMeta').textContent='EIG '+res.test_action.eig_score.toFixed(2)+' · '+res.test_action.choose_ms.toFixed(0)+' ms'

      // Draw Clip 1 observed path (neutral dashed slate)
      const c1=makeLine(res.clip1_path,'#64748b',{width:2.6,dashed:true,opacity:0.85,order:15,markerRadius:0.04})
      this.traces.add(c1.line)
      this.extraLines.push(c1)

      // Draw predicted test path for every surviving explanation in its own distinct color
      for(let i=0;i<res.explanations.length;i++){
        const e=res.explanations[i]
        const obj=makeLine(e.path,e.color,{width:3.4,opacity:0.92,order:22+i,markerRadius:0.055})
        this.traces.add(obj.line)
        this.pathMap.set(e.id,obj)
      }

      this.renderList(res.explanations,false)
      this.renderPlan(res.plan,false)
      this.fit()
      this.animateBall(res.clip1_path,480)
      $('hidRunTest').disabled=false
      this.status('Ready. Click "Run suggested test" to separate the surviving paths.')
    }catch(e){
      if(this.closed||e.name==='AbortError')return
      this.status(e.message,true)
    }
  }

  async runTest(){
    if(!this.sessionId||this.tested)return
    $('hidRunTest').disabled=true
    this.status('Executing suggested test and updating beliefs…')
    try{
      const res=await callHidden({op:'run_test',session_id:this.sessionId},this.abort.signal)
      if(this.closed)return
      this.tested=true
      this.postData=res
      $('hidRung').textContent=res.rung_label

      // Fade ruled-out explanation paths and highlight the surviving explanation path!
      for(const e of res.explanations){
        const entry=this.pathMap.get(e.id)
        if(!entry)continue
        const faded=Boolean(e.ruled_out)
        entry.mat.opacity=faded?0.13:1.0
        entry.mat.linewidth=faded?1.8:4.4
        entry.mat.needsUpdate=true
        if(entry.marker){
          entry.marker.material.opacity=faded?0.14:1.0
          entry.marker.scale.setScalar(faded?0.72:1.15)
        }
      }

      // Draw actual observed test path (crisp dark dashed curve)
      const obs=makeLine(res.observed_test_path,'#111827',{width:3.8,dashed:true,opacity:0.95,order:45,markerRadius:0.05})
      this.traces.add(obs.line)
      this.extraLines.push(obs)

      // Draw updated goal-plan verified path (crisp emerald)
      const pl=makeLine(res.plan.path_true,'#059669',{width:3.6,dashed:false,opacity:0.92,order:40,markerRadius:0.06})
      this.traces.add(pl.line)
      this.extraLines.push(pl)

      this.renderList(res.explanations,true)
      this.renderPlan(res.plan,true)
      this.animateBall(res.observed_test_path,700)
      $('hidReplayPlan').disabled=false
      this.app.dirty=true
      this.status('Test complete ('+res.elapsed_ms.toFixed(0)+' ms). '+res.n_ruled_out+' explanations ruled out; plan updated.')
    }catch(e){
      if(this.closed||e.name==='AbortError')return
      $('hidRunTest').disabled=false
      this.status(e.message,true)
    }
  }

  replayPlan(){
    const path=this.postData?.plan?.path_true||this.data?.plan?.path_true
    if(path)this.animateBall(path,750)
  }

  renderList(explanations, afterTest){
    const box=$('hidList')
    box.replaceChildren()
    for(const e of explanations){
      const card=document.createElement('div')
      const pct=(e.prob*100).toFixed(1)+'%'
      const winner=afterTest&&!e.ruled_out&&e.prob>=0.5
      card.className='hidItem'+(e.ruled_out?' ruled-out':'')+(winner?' winner':'')
      card.dataset.id=e.id
      card.dataset.ruledOut=String(Boolean(e.ruled_out))
      card.innerHTML=
        '<div class="hidItemTop">'+
          '<span class="hidDot" style="background:'+escape(e.color)+'"></span>'+
          '<span class="hidLabel" title="'+escape(e.label)+'">'+escape(e.label)+'</span>'+
          '<span class="hidProb">'+pct+'</span>'+
        '</div>'+
        '<div class="hidBar"><i style="width:'+Math.max(1.5,e.prob*100).toFixed(1)+'%;background:'+escape(e.color)+'"></i></div>'+
        '<div class="hidDetail"><span>'+escape(e.detail)+'</span><span>end x = '+e.end_x.toFixed(2)+' m</span></div>'
      card.onmouseenter=()=>this.highlight(e.id)
      card.onmouseleave=()=>this.highlight(null)
      box.append(card)
    }
  }

  highlight(activeId){
    const list=this.postData?.explanations||this.data?.explanations||[]
    for(const e of list){
      const entry=this.pathMap.get(e.id)
      if(!entry)continue
      const baseOp=e.ruled_out?0.13:(this.tested?1.0:0.92)
      const baseW=e.ruled_out?1.8:(this.tested?4.4:3.4)
      if(!activeId){
        entry.mat.opacity=baseOp
        entry.mat.linewidth=baseW
      }else if(e.id===activeId){
        entry.mat.opacity=1.0
        entry.mat.linewidth=4.8
      }else{
        entry.mat.opacity=Math.min(baseOp,0.20)
        entry.mat.linewidth=2.0
      }
      entry.mat.needsUpdate=true
    }
    this.app.dirty=true
  }

  renderPlan(plan, afterTest){
    const card=$('hidPlanCard')
    card.hidden=false
    if(!afterTest){
      const abstain=plan.should_abstain!==false
      const breakMsg=plan.breaking_assumption?.message||'If a hidden tether exists beyond Clip 1, this naive push will fall short.'
      card.className=abstain?'warn':'ok'
      card.innerHTML=
        '<div class="hidPlanRow"><span>Current plan (untested)</span><span class="hidStatusPill '+(abstain?'warn':'ok')+'">'+(abstain?'Not sure · test first':'High confidence')+' ('+Math.round(plan.confidence*100)+'%)</span></div>'+
        '<div class="hidPlanRow"><span>Nominal push</span><b>'+plan.mean_force_n.toFixed(1)+' N</b></div>'+
        '<div class="hidPlanRow"><span>Predicted finish</span><b>x = '+plan.pred_end_x.toFixed(2)+' m</b></div>'+
        '<p>'+escape(breakMsg)+'</p>'
    }else{
      const ok=Boolean(plan.solved)
      card.className=ok?'ok':'warn'
      const changed=Math.abs(plan.mean_force_n-plan.prev_force_n)>0.8
      card.innerHTML=
        '<div class="hidPlanRow"><span>Updated plan</span><span class="hidStatusPill '+(ok?'ok':'warn')+'">'+(ok?'Goal met · '+Math.round((plan.confidence??1)*100)+'%':'Goal missed')+'</span></div>'+
        '<div class="hidPlanRow"><span>Push force</span><b>'+plan.prev_force_n.toFixed(1)+' N → '+plan.mean_force_n.toFixed(1)+' N</b></div>'+
        '<div class="hidPlanRow"><span>Verified finish</span><b>x = '+plan.true_end_x.toFixed(2)+' m (goal ≥ 1.22 m)</b></div>'+
        '<p>'+(changed
          ?'Plan adapted to overcome the discovered tether (naive push would have stopped at x = '+plan.prev_end_x.toFixed(2)+' m).'
          :'Clean physics confirmed. Original efficient push reaches the goal directly.')+'</p>'
    }
  }

  free(){
    this.closed=true
    this.stopAnim()
    this.abort.abort()
    this.clearTraces()
    this.app.scene.remove(this.stage)
    disposeObject(this.stage)
    this.app.group.visible=this.prevGroupVis
    this.app.zones.visible=this.prevZonesVis
    document.body.classList.remove('hidden-mode')
    this.app.dirty=true
  }
}
