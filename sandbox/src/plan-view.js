// "Plan several pushes": when no single throw works, look for two or more, one after another.
import { $,escape } from './ui.js'
import { describe } from './language.js'

const lower=s=>s.charAt(0).toLowerCase()+s.slice(1)
let live=null

export function stopPlan(){
  live?.worker.terminate()
  live?.stop.remove()
  live=null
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
  const end=preview=>{
    if(live!==job)return
    const shown=current()
    stopPlan()
    if(!shown)return
    $('answerProgress').hidden=true
    done(Boolean(preview))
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
    const n=result.pushes.length
    $('answerTitle').textContent=result.solved?'Found a way in '+n+' push'+(n===1?'':'es'):'No plan found'
    const tests=row?.score.tests??[]
    $('answerChecks').innerHTML=(result.solved||!row?'':'<li class="lead">The closest plan:</li>')+goal.rules.map((r,i)=>!tests[i]?'':
      '<li data-ok="'+tests[i].pass+'"><b>'+(tests[i].pass?'Yes':'No')+'</b><span>'+escape(describe(r,ex.world.items)+' ('+lower(tests[i].detail)+')')+'</span></li>').join('')
    const when=(row?.pushes??[]).map((p,i)=>(i?'':'Pushes at ')+p.at.toFixed(1)+' s').join(', ')
    $('answerCount').textContent=(when?when+'. ':'')+(result.solved?
      'The whole plan gives the same result when it is re-checked with smaller physics steps.'+
        (result.robustness?.tried?' '+result.robustness.passed+' of '+result.robustness.tried+' slightly different copies also work.':''):
      result.reason+' That does not prove it is impossible.')
    if(row){
      ex.play(false)
      ex.preview=row.poses
      ex.trails.draw([],{...row,id:-1},'one',null,null)
      $('seek').max=Math.round(row.seconds*60)
      $('watch').disabled=$('seek').disabled=false
      ex.pose(0)
      ex.play(true)
    }
    end(row)
  }
  worker.postMessage({plan:{world:structuredClone(ex.world),goal:structuredClone(goal),assets:ex.app.assets,options:{maxPushes:3,seconds:60}}})
}
