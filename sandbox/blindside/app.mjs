import data from '../test-output/blindside/model.json'
import {loadModel,distance,nearest} from './model.mjs'
import {init,simulate} from './physics.mjs'
import {render} from './board.mjs'

const $=id=>document.getElementById(id)
const canvas=document.querySelector('canvas'), modes=[...document.querySelectorAll('[data-mode]')]
const {nominal,revise}=loadModel(data)
const s={data,nominal,goal:[5,0,2],radius:.45,mode:0,ready:false,fan:true}
let token=0,drag=false
function draw(){ render(canvas,s) }
function choose(){
  s.bank=s.mode===4?s.four:s.mode===3?s.three:nominal
  s.ids=[nearest(nominal,s.goal),nearest(s.mode?s.bank:(s.four||s.three||nominal),s.goal)]
}
const m=x=>x.toFixed(2)+' m'
function refresh(){
  const known=!!s.four, verified=s.result&&!s.anim
  const state=s.anim?.kind
  $('reveal').disabled=!known||!!s.anim
  $('reveal').setAttribute('aria-pressed',String(!!s.audit))
  $('reveal').textContent=s.audit?'Return to target':s.pending?'Checking '+s.pending+' / 128':'Reveal all 128'
  $('auditInfo').hidden=!s.audit
  $('targetSection').hidden=!!s.audit
  $('readout').hidden=!s.audit
  $('fan').disabled=!!s.audit
  const phase=state==='probe'?'Watching the fourth slide…':state==='verify'?'Testing both choices…':verified?'Drag the target to try again':known?'Test both shots':'Run probe'
  $('go').firstElementChild.textContent=verified?'Replay both shots':phase
  $('go').disabled=!s.ready||!!s.anim||!!s.audit
  $('step').textContent=verified?'03 / Result':known?'02 / Choose a target':'01 / Observe'
  $('headline').textContent=verified?'Which shot reached the ring?':known?'Move the target. Keep the evidence.':'Can one slide change 128 forecasts?'
  $('lead').textContent=verified?'Both shots ran in the same hidden wind. The larger miss at 120 and 240 Hz is shown.':known?'Each dot is a predicted finish. Drag the ring and the best shot updates instantly.':'A hidden crosswind can bend the puck’s path. Only the simulator knows its strength.'
  $('title').textContent=verified?s.result[1].label==='Hit'?(s.result[0].label==='Hit'?'Both choices worked':'The model found a hit'):s.result[1].label==='Sensitive'?'The two rates disagree':s.result[0].label==='Hit'?'Physics chose better':'Neither choice held up':known?'128 forecasts revised':'Send a probe through the wind'
  $('status').textContent=verified?'Each shot must finish inside the ring at both rates. Change the wind to start over.':known?'The probe finished '+m(s.shift)+' from its forecast. The model revised every path using its motion. Try a new goal or test both choices.':'Three earlier slides missed the windy patch. Watch what happens when the fourth crosses it.'
  $('plate').textContent=state==='probe'?'Slide 04   /   Observing':state==='verify'?'Replay   /   120 Hz':verified?'Measured   /   2.40 s':s.mode?'128 forecasts   /   '+s.mode+' slides':'128 forecasts   /   Still air'
  for (const b of modes){
    b.disabled=!!s.anim||!s.ready||(+b.dataset.mode===4&&!known)
    b.setAttribute('aria-pressed',String(s.mode===+b.dataset.mode))
  }
  $('alternate').textContent=s.mode===3?'Network on. The revealing slide is withheld.':s.mode===4?'Network on. All four slides supplied.':'Viewing physics only. Tests compare both choices.'
  if(s.audit){
    $('headline').textContent='How far off was each prediction?'
    $('lead').textContent='Each line connects a prediction to its simulated finish. Switch views to compare the same shots.'
    $('plate').textContent='128 shots   /   120 Hz'
    $('step').textContent='All destinations'
    $('title').textContent='Inspect individual shots'
    $('status').textContent='Point at any dot to inspect a path. White circles show the simulated finish. Shorter lines mean smaller errors.'
    $('go').firstElementChild.textContent='Return to target'
    $('go').disabled=false
    $('comparison').innerHTML=[nominal,s.three,s.four].map((bank,i)=>{
      const errors=bank.map((row,j)=>distance(row.at(-1),s.truth[j].at(-1))).sort((a,b)=>a-b)
      const name=['Physics','3 slides','4 slides'][i]
      return '<div class="score"><div><b>'+name+'</b><span>'+errors.filter(v=>v<=s.radius).length+' / 128 within 45 cm</span></div><div><strong>'+m((errors[63]+errors[64])/2)+'</strong><span>Median</span></div></div>'
    }).join('')
    const misses=s.bank.map((row,i)=>distance(row.at(-1),s.truth[i].at(-1)))
    $('auditInfo').textContent='Worst miss '+m(Math.max(...misses))+' · Shot '+(1+misses.indexOf(Math.max(...misses)))
  }
  $('rows').innerHTML=s.ids.map((id,i)=>{
    const bank=i?(s.mode?s.bank:(s.four||s.three)):nominal
    const v=verified?s.result[i]:null
    const label=i?'Model · '+(s.mode|| (known?4:3)):'Physics'
    return '<div class="score"><div><b style="color:var(--'+(i?'mint':'amber')+')">'+label+'</b><span>Shot '+String(id+1).padStart(3,'0')+'</span></div><div><strong>'+(v?m(v.error):bank?m(distance(bank[id].at(-1),s.goal)):'—')+'</strong><span>'+(v?v.label+' · measured':'Predicted offset')+'</span></div></div>'
  }).join('')
  draw()
}
function reset(){
  token++
  s.wind=Number($('wind').value)
  $('windValue').textContent=(s.wind>0?'+':'')+s.wind.toFixed(2)+' m/s²'
  Object.assign(s,{anim:null,mode:0,four:null,result:null,probe:null,truth:null,audit:false,pending:0,focus:null})
  choose();refresh()
}
function animate(kind,duration,done){
  const run=++token, start=performance.now()
  s.anim={kind,t:0}
  refresh()
  function frame(time){
    if(run!==token)return
    s.anim.t=Math.max(0,Math.min(1,(time-start)/duration))
    draw()
    if (s.anim.t<1) requestAnimationFrame(frame)
    else { s.anim=null;done();refresh() }
  }
  requestAnimationFrame(frame)
}
function probe(){
  s.probe=simulate(data.scene,data.probes[3],s.wind)
  s.shift=distance(s.probe.at(-1),data.refs[3].at(-1))
  animate('probe',2600,()=>{
    s.four=revise([...s.clips,s.probe])
    s.from=s.bank;s.mode=4;choose()
    animate('morph',1050,()=>{})
  })
}
function test(){
  if(!s.mode) {s.mode=4;choose()}
  s.result=s.ids.map(id=>{
    const run=hz=>simulate(data.scene,data.actions[id],s.wind,hz)
    const path=run(120), high=run(240)
    const errors=[path,high].map(p=>distance(p.at(-1),s.goal))
    const hits=errors.filter(v=>v<=s.radius).length
    return {path,error:Math.max(...errors),label:['Miss','Sensitive','Hit'][hits]}
  })
  animate('verify',2400,()=>{})
}
// Simulation outcomes are only available to the display after predictions are locked.
function reveal(){
  if(s.truth){s.audit=!s.audit;s.focus=null;refresh();return}
  const run=++token, paths=[]
  s.anim={kind:'audit',t:1}
  function batch(){
    if(run!==token)return
    for(let j=0;j<8&&paths.length<data.actions.length;j++){
      paths.push(simulate(data.scene,data.actions[paths.length],s.wind))
    }
    s.pending=paths.length
    if(paths.length<data.actions.length) requestAnimationFrame(batch)
    else Object.assign(s,{truth:paths,pending:0,anim:null,audit:true})
    refresh()
  }
  batch()
}
$('reveal').onclick=reveal
$('go').onclick=()=>s.audit?reveal():s.four?test():probe()
$('reset').onclick=()=>{s.goal=[5,0,2];$('wind').value=-2.55;reset()}
$('wind').oninput=reset
$('fan').onchange=()=>{s.fan=$('fan').checked;draw()}
for(const b of modes)b.onclick=()=>{s.mode=+b.dataset.mode;s.result=null;s.focus=null;choose();refresh()}
function move(x,z){
  if(s.anim||s.audit)return
  s.goal=[Math.max(.4,Math.min(8.8,x)),0,Math.max(-2.9,Math.min(s.view.top-1,z))]
  s.result=null;choose();refresh()
}
function pointer(e){
  const r=canvas.getBoundingClientRect(),v=s.view
  if(s.audit){
    const a=e.clientX-r.left,b=e.clientY-r.top
    const d=p=>Math.hypot(v.x+v.sx*p[0]-a,v.y-v.sy*p[2]-b)
    let min=Infinity
    s.bank.forEach((row,i)=>{
      const diff=Math.min(d(row.at(-1)),d(s.truth[i].at(-1)))
      if(diff<min){s.focus=i;min=diff}
    })
    const i=s.focus
    $('auditInfo').textContent='Shot '+(i+1)+'   ·   Prediction error '+m(distance(s.bank[i].at(-1),s.truth[i].at(-1)))+'   ·   White path = simulated'
    draw();return
  }
  move((e.clientX-r.left-v.x)/v.sx,(v.y-e.clientY+r.top)/v.sy)
}
canvas.onpointerdown=e=>{if(s.anim)return;drag=true;canvas.setPointerCapture(e.pointerId);pointer(e)}
canvas.onpointermove=e=>{if(drag||s.audit)pointer(e)}
canvas.onpointerleave=()=>{if(s.audit){s.focus=null;refresh()}}
canvas.onlostpointercapture=()=>{drag=false}
canvas.onkeydown=e=>{
  const d={ArrowDown:[0,-.1],ArrowUp:[0,.1],ArrowLeft:[-.1,0],ArrowRight:[.1,0]}[e.key]
  if(d){e.preventDefault();move(s.goal[0]+d[0],s.goal[2]+d[1])}
}
$('version').textContent='Dense small · '+data.params.toLocaleString('en-US')+' parameters · seed 137 · SHA-256 '+data.sha.slice(0,16)
reset()
new ResizeObserver(draw).observe(canvas)
init().then(()=>{
  // All three reference actions stay entirely outside the wind band.
  s.clips=data.probes.slice(0,3).map(a=>simulate(data.scene,a,0))
  s.three=revise(s.clips);s.ready=true
  $('engine').textContent='V6 · Local inference'
  reset()
}).catch(err=>{$('engine').textContent='Load failed';$('status').textContent=err.message;console.error(err)})
