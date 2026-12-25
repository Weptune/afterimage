import {bare} from './physics.js'
// "Plan several pushes": when no single throw works, look for two or more, one after another.
import * as T from 'three'
import { $,escape } from './ui.js'
import { describe } from './language.js'

const lower=s=>s.charAt(0).toLowerCase()+s.slice(1)
let live=null

export function stopPlan(){
  live?.worker.terminate()
  live?.stop.remove()
  live=null
}

// The answer text, the replay and the numbered pushes for one plan. It becomes the action that every
// other tool works on.
function present(ex,goal,result,row){
  const n=row.pushes.length,solved=result.solved,tests=row.score.tests
  $('answerTitle').textContent=result.kept?(solved?'The same pushes work here':'The same pushes do not work here'):solved?'Found a way in '+n+' push'+(n===1?'':'es'):'No plan found'
  $('answerChecks').innerHTML=(solved||result.kept?'':'<li class="lead">The closest plan:</li>')+goal.rules.map((r,i)=>!tests[i]?'':
    '<li data-ok="'+tests[i].pass+'"><b>'+(tests[i].pass?'Yes':'No')+'</b><span>'+escape(describe(r,ex.world.items)+' ('+lower(tests[i].detail)+')')+'</span></li>').join('')
  $('answerCount').textContent='Pushes at '+row.pushes.map(p=>p.at.toFixed(1)+' s').join(', ')+'. '+(solved?
    'The whole plan gives the same result when it is re-checked with smaller physics steps.'+
      (result.robustness?.tried?' '+result.robustness.passed+' of '+result.robustness.tried+' slightly different copies also work.':''):
    result.reason+(result.kept?'':' That does not prove it is impossible.'))
  ex.play(false)
  ex.frozen??={dynamic:row.dynamic}
  ex.preview=row.poses
  ex.setPlan({pushes:row.pushes,seconds:row.seconds,pass:solved,path:row.path,row:{...row,id:-1}})
  ex.paths()
  $('watch').disabled=$('seek').disabled=false
  ex.pose(0)
  ex.play(true)
}

// Replay the same pushes in the world the explorer now shows, for example after a suggested change.
export function keepPlan(ex,plan){
  stopPlan()
  const goal=ex.prompt.goal
  if(!goal)return
  const worker=ex.cfWorker(),job=live={worker,stop:{remove(){}}}
  $('answer').hidden=false
  $('answerGo').hidden=true
  $('answerTitle').textContent='Replaying the same pushes…'
  worker.onmessage=({data})=>{
    if(live!==job||!data.planDone)return
    stopPlan()
    if(data.error){$('answerTitle').textContent='Could not replay the pushes';$('answerCount').textContent=data.error;return}
    present(ex,goal,data.result,data.row)
    ex.offerTools?.()
  }
  worker.postMessage({plan:{world:structuredClone(ex.world),goal:structuredClone(goal),assets:bare(ex.app.assets),keep:plan}})
}

// A numbered arrow in the scene for every push, where the object is when it gets it.
export function pushMarks(app,pushes,path){
  const root=new T.Group(),made=[]
  pushes.forEach((p,i)=>{
    const k=Math.min(path.length/3-1,Math.round(p.at*30))*3,at=new T.Vector3(path[k],path[k+1],path[k+2]),v=new T.Vector3(...p.vel),speed=v.length()
    if(speed>.01){
      const length=Math.max(.9,Math.min(2.4,.5+.22*speed)),arrow=new T.ArrowHelper(v.normalize(),at,length,0x23211d,.3,.2)
      for(const part of [arrow.line,arrow.cone]){Object.assign(part.material,{depthTest:false,transparent:true,fog:false,toneMapped:false});part.renderOrder=9;made.push(part.material)}
      root.add(arrow)
    }
    const c=document.createElement('canvas'),g=c.getContext('2d')
    c.width=c.height=96
    g.fillStyle='#23211d';g.beginPath();g.arc(48,48,44,0,7);g.fill()
    g.fillStyle='#fff';g.font='600 56px Inter, system-ui, sans-serif';g.textAlign='center';g.textBaseline='middle';g.fillText(i+1,48,51)
    const map=new T.CanvasTexture(c),material=new T.SpriteMaterial({map,depthTest:false,transparent:true,fog:false,toneMapped:false,sizeAttenuation:false}),label=new T.Sprite(material)
    map.colorSpace=T.SRGBColorSpace
    label.scale.setScalar(.042)
    label.position.copy(at).y+=.75
    label.renderOrder=10
    made.push(map,material)
    root.add(label)
  })
  app.scene.add(root)
  app.dirty=true
  return {free(){app.scene.remove(root);root.traverse(o=>{if(o.isArrowHelper)o.dispose()});for(const m of made)m.dispose();app.dirty=true}}
}

export function openPlan(ex,done=()=>{}){
  stopPlan()
  const goal=ex.prompt.goal
  if(!goal)return
  const chosen=ex.chosen,worker=ex.cfWorker(),stop=document.createElement('button')
  const job=live={worker,stop}
  const current=()=>live===job&&ex.chosen===chosen&&ex.pool
  stop.className='outline'
  stop.id='planStop'
  stop.textContent='Stop looking'
  $('answerProgress').after(stop)
  $('whatIf').hidden=$('answerTools').hidden=true
  $('answerTitle').textContent='Looking for several pushes…'
  $('answerChecks').replaceChildren()
  $('answerCount').textContent='Trying two and three pushes in a row. This can take a minute.'
  $('answerProgress').hidden=false
  $('answerProgress').value=0
  const end=()=>{
    if(live!==job)return
    const shown=current()
    stopPlan()
    if(!shown)return
    $('answerProgress').hidden=true
    done()
  }
  stop.onclick=()=>{
    $('answerTitle').textContent='Stopped looking'
    $('answerCount').textContent='No plan was found in that time.'
    end()
  }
  worker.onerror=e=>{
    if(!current())return
    $('answerTitle').textContent='Could not plan in this world'
    $('answerCount').textContent=e.message||''
    end()
  }
  worker.onmessage=({data})=>{
    if(!current())return end()
    if(data.planProgress){
      const p=data.planProgress
      $('answerProgress').value=Math.min(1,p.elapsed/p.seconds)
      $('answerCount').textContent=p.rollouts+' pushes tried'+(p.remaining==null?'':'. Closest so far: '+p.remaining.toFixed(1)+' m of the way left')
      return
    }
    if(!data.planDone)return
    const {result,row,error}=data
    if(error){
      $('answerTitle').textContent='Could not plan in this world'
      $('answerCount').textContent=error
      return end()
    }
    if(!row){
      $('answerTitle').textContent='No plan found'
      $('answerCount').textContent=result.reason
      return end()
    }
    present(ex,goal,result,row)
    end()
  }
  worker.postMessage({plan:{world:structuredClone(ex.world),goal:structuredClone(goal),assets:bare(ex.app.assets),options:{maxPushes:3,seconds:60}}})
}
