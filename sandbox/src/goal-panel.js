import { $,icon } from './ui.js'
import { vocabulary,describe } from './language.js'
import { compileScenario } from './scenario.js'
import { automaticLimits,levelPush,planner,bestFirst } from './planner.js'
import { eligible,shortlist,forecast } from './learned.js'
import { shotFrame } from './shot-features.js'
import { extended } from './systems.js'
import { screenReason } from './gpu-screen.js'

const name=(items,i)=>items[i].name.replaceAll('_',' ')
const input=$('goalText')

export class GoalPanel{
  constructor(world,assets,change){
    this.world=world
    this.assets=assets
    this.first=false
    for(const key of ['allMode','firstMode'])$(key).onclick=()=>{
      if(this.first===(key==='firstMode'))return
      this.first=key==='firstMode'
      change()
    }
    this.lookup=vocabulary(world,assets)
    input.value=''
    $('strategy').value='guided'
    $('showForecast').checked=true
    $('customLimits').checked=false
    $('addName').replaceChildren(new Option('Insert #',''),...world.items.map((o,i)=>new Option('#'+(i+1)+' · '+o.name,i+1)))
    input.oninput=change
    input.onkeydown=e=>{
      if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){
        e.preventDefault()
        if(!$('runBatch').disabled)$('experiment').requestSubmit()
      }
    }
    $('examples').onchange=e=>{
      if(!e.target.value)return
      input.value=e.target.value
      e.target.value=''
      change()
      input.focus()
    }
    $('addName').onchange=e=>{
      if(!e.target.value)return
      const before=input.value.slice(0,input.selectionStart)
      input.setRangeText((before&&!before.endsWith(' ')?' ':'')+'#'+e.target.value,input.selectionStart,input.selectionEnd,'end')
      e.target.value=''
      change()
      input.focus()
    }
    $('resetGoal').onclick=()=>{input.value='';change();input.focus()}
  }
  examples(actor){
    const items=this.world.items
    const ids=items.map((_,i)=>i).filter(i=>i!==actor)
    const ref=i=>{
      try{if(this.lookup(name(items,i))===i)return name(items,i)}catch{}
      return '#'+(i+1)
    }
    const target=ids.find(i=>/bumper|goal|target/i.test(items[i].name))??ids[0]
    const avoid=ids.find(i=>i!==target&&/obstacle|wall|domino/i.test(items[i].name))
    const dynamic=ids.find(i=>items[i].dynamic)
    const apertures=this.world.context?.extensions?.apertures??[]
    const paddle=ids.find(i=>items[i].dynamic&&/pendulum paddle/i.test(items[i].name))
    const examples=[]
    if(target!=null){
      if(apertures.length===1){
        const apName=apertures[0].name.toLowerCase()
        examples.push('Hit '+ref(target)+' through the '+apName+' without touching doorway walls')
        examples.push('Find every way to hit '+ref(target)+' without going through the '+apName)
      }else if(apertures.length>1){
        const multi=apertures[0].kind==='doorway'?'the doorways':'the maze'
        examples.push('Hit '+ref(target)+' through '+multi)
        examples.push('Find every way to hit '+ref(target)+' without going through '+multi)
      }
      examples.push('Hit '+ref(target)+(avoid!=null?' without touching '+ref(avoid):''))
      if(avoid!=null)examples.push('Hit '+ref(avoid)+' then hit '+ref(target))
      examples.push('Finish within 2 m of '+ref(target))
    }
    if(ids.some(i=>items[i].kind==='Domino'&&items[i].dynamic)){
      if(paddle!=null)examples.push('Knock over all the dominoes via '+ref(paddle))
      examples.push('Knock over all the dominoes')
    }
    if(dynamic!=null)examples.push('Move '+ref(dynamic)+' by at least 20 cm')
    examples.push('Travel at least 5 m and rise 1 m')
    $('examples').replaceChildren(new Option('Try a goal',''),...examples.map(t=>new Option(t,t)))
  }
  update(){
    const active=!!input.value.trim()
    const custom=$('customLimits').checked
    this.goal=null
    this.limits=null
    $('ranges').hidden=active&&!custom
    for(const n of $('ranges').querySelectorAll('input'))n.disabled=$('ranges').hidden
    $('limitToggle').hidden=!active
    $('resetGoal').hidden=!active
    $('interpretation').hidden=!active
    $('interpretation').classList.remove('invalid')
    $('runBatch').disabled=false
    $('runBatch').innerHTML=icon('Waypoints')+(active?'Find actions':'Run search')
    $('goalShow').value='best'
    if(active){
      try{
        const bMeta=this.world.context?.extensions?.builder
        const useStructured=Boolean(bMeta?.goalChecks?.length&&input.value.trim()===(bMeta.goal||'').trim())
        const {goal,lines}=compileScenario(input.value,{
          engine:'rapier',
          world:this.world,
          actor:Number($('actor').value),
          lookup:this.lookup,
          ...(useStructured?{goalChecks:bMeta.goalChecks}:{}),
        })
        const seconds=Number($('horizon').value)
        if(goal.rules.some(r=>r.deadline>seconds))throw Error('Increase the duration to cover the requested time.')
        this.goal=goal
        const display=['You asked: '+input.value.trim(),'Afterimage will check: '+lines.join(' · ')]
        this.level=false
        if(!custom){
          const p=this.limits=automaticLimits(this.world,goal,seconds)
          this.level=levelPush(input.value)
          if(this.level)p.down=p.up=0
          display.push('Auto · 360° · 0–'+p.max+' m/s · Y '+p.down+' to '+p.up)
        }
        $('interpretation').textContent=display.join('\n')
      }catch(e){
        $('interpretation').classList.add('invalid')
        $('interpretation').textContent=e.message
        $('runBatch').disabled=true
      }
    }
    $('goalResults').hidden=!this.goal
    $('searchMode').hidden=!this.goal
    $('firstMode').setAttribute('aria-pressed',String(this.first))
    $('allMode').setAttribute('aria-pressed',String(!this.first))
    $('budgetTitle').textContent=this.first&&this.goal?'Max futures':'Futures'
    if(this.first&&this.goal)$('runBatch').innerHTML=icon('Waypoints')+'Find one launch'
    const available=!extended(this.world)&&eligible(this.world,this.goal,Number($('horizon').value))
    const local=!!this.goal&&location.protocol==='http:'&&['localhost','127.0.0.1'].includes(location.hostname)
    $('strategyLabel').hidden=!available&&!local
    for(const o of $('strategy').options){
      o.disabled=['proposal','guidedFrozen','gpu'].includes(o.value)?!local:o.value!=='guided'&&!available
      o.hidden=o.disabled
    }
    if(this.goal&&$('strategy').selectedOptions[0]?.disabled)$('strategy').value='guided'
    this.method=this.goal?$('strategy').value:'guided'
    const proposal=['proposal','guidedFrozen'].includes(this.method)
    for(const o of $('amount').options)o.disabled=proposal&&+o.value>128
    if(proposal){
      if(+$('amount').value>128)$('amount').value='32'
      $('budgetTitle').textContent='Physics trials'
    }
    if(this.method==='gpu'){
      $('budgetTitle').textContent='Rapier checks'
      const reason=screenReason(this.world,this.goal,this.assets)
      if(reason)$('interpretation').textContent+='\nNo GPU preview: '+reason+'. Guided physics will run instead.'
    }
    this.previews=null
    $('forecastLabel').hidden=true
    this.frame=null
    $('filters').hidden=!!this.goal
    $('direction').hidden=!this.goal
    $('evidence').replaceChildren()
    return this.goal?.actor
  }
  plan(params){
    const p={...params,...this.limits}
    if(['guided','gpu'].includes(this.method))return planner(this.world,this.goal,p)
    if(['learned','hybrid','sceneHybrid'].includes(this.method))this.frame=shotFrame(this.world,this.goal)
    const proposed=shortlist(this.world,this.goal,p,this.method,this.first)
    return planner(this.world,this.goal,p,proposed)
  }
  prediction(row){
    if(this.previews){
      const preview=row&&this.previews.get(row.id)
      $('forecastLabel').hidden=!preview
      if(!preview)return null
      $('forecastName').textContent='GPU preview · unchecked'
      // Compare every sixth of a second, where the 12 and 30 Hz samples coincide.
      let error=0,n=0
      for(let a=6,b=15;a<preview.path.length;a+=6,b+=15,n++)
        error+=Math.hypot(...[0,1,2].map(k=>preview.path[a+k]-row.path[b+k]))
      $('modelError').textContent='Mean gap to Rapier '+(error/n).toFixed(2)+' m'
      return $('showForecast').checked?preview.path:null
    }
    $('forecastName').textContent='Neural path · first 2 s'
    $('forecastLabel').hidden=!row||!this.frame
    if(!row||!this.frame)return null
    const {path}=forecast(this.frame.features(row.vel))
    const points=[...this.world.items[this.goal.actor].pos]
    let error=0
    for(let i=0;i<8;i++){
      const point=this.frame.global(path.slice(i*3,i*3+3))
      points.push(...point)
      const j=Math.round((i+1)*30/4)*3
      error+=Math.hypot(...point.map((v,k)=>v-row.path[j+k]))/8
    }
    $('modelError').textContent='Mean position error '+error.toFixed(2)+' m'
    return $('showForecast').checked?new Float32Array(points):null
  }
  results(rows){
    const original=rows.find(r=>!r.id)
    const attempts=rows.filter(r=>r.id)
    const count=attempts.filter(r=>r.score.pass).length
    const view=$('goalShow').value
    $('goalStats').textContent=!rows.length?'Waiting for search':count?count+' of '+attempts.length+' launches succeeded':'No solution in '+attempts.length+' launches'
    if(this.first&&rows.length)$('goalStats').textContent=count?'Solution on attempt '+attempts.length:'No match in '+attempts.length+' attempts'
    if(rows.length&&this.world.context?.extensions?.builder?.source)$('goalStats').textContent+=' at 120 Hz'
    $('referenceStatus').textContent=original?(original.score.pass?'Original already meets the goal':'Original misses the goal'):
      'The original is checked separately.'
    $('goalShow').options[0].text=attempts.length&&!count?'Closest attempts':this.first?'First solution':'Solutions · lowest speed first'
    return attempts.filter(r=>view==='all'||(view==='miss'?!r.score.pass:!count||r.score.pass)).sort(bestFirst)
  }
  evidence(row,checked=false,review=0){
    const box=$('evidence')
    box.replaceChildren()
    if(!row||!this.goal)return
    const [x,y,z]=row.vel
    const horizontal=Math.hypot(x,z)
    $('direction').textContent=horizontal.toFixed(2)+' m/s horizontal · '+Math.round(Math.atan2(z,x)*180/Math.PI)+'° · '+y.toFixed(2)+' m/s vertical'
    const title=document.createElement('strong')
    title.textContent=(!row.id?'Original · ':row.probe?'Probe · ':'')+(row.score.pass?(checked?'Goal met · replay verified':'Goal met · checking replay'):'Goal unmet')
    title.className=row.score.pass?'met':'miss'
    box.append(title)
    this.goal.rules.forEach((r,i)=>{
      const t=row.score.tests[i]
      const line=document.createElement('div')
      const dot=document.createElement('b')
      dot.className=t.pass?'met':'miss'
      dot.textContent=t.pass?'✓':'×'
      line.append(dot,describe(r,this.world.items)+' · '+t.detail)
      box.append(line)
    })
    if(checked&&row.score.pass&&(row.trials||review)){
      const line=document.createElement('div')
      const sensitive=row.trials?.some(t=>t.goalChanged)
      line.className=!row.trials||sensitive?'miss':'met'
      line.textContent=(!row.trials?'Timestep check unavailable':sensitive?'Goal changes at finer timesteps':'Goal met at 120, 240 and 480 Hz')+
        (review>1?' · '+(review-1)+' slower '+(review===2?'launch failed':'launches failed')+' the check':'')
      box.append(line)
      if(!sensitive&&row.trials?.some(t=>t.contactsChanged||t.movedChanged)){
        const warning=document.createElement('div')
        warning.className='miss'
        warning.textContent='Contact or motion details vary by timestep.'
        box.append(warning)
      }
    }
  }
}
