import {effectLists} from './effects.js'
import { createElement, Lightbulb, Waypoints, ArrowLeft, Expand, Star, GitCompareArrows, ChevronDown, RotateCcw, StepForward, Import, Download, CircleHelp,
  Search,FolderOpen,Undo2,Redo2,MousePointer2,Move,Rotate3d,Scaling,Scan,Grid2x2,Mouse,Timer,
  X,Play,Pause,Copy,Trash2,Box,Layers,Focus,Globe,Lock,Plus,MoveDown,ArrowDownToLine,
  ArrowUpRight,ChevronRight,Shapes,Settings2 } from 'lucide'
import { palette,thumbnail } from './world.js'
import { report } from './interchange.js'

export const $=id=>document.getElementById(id)
const icons={Lightbulb,Waypoints,ArrowLeft,Expand,Star,GitCompareArrows,ChevronDown,RotateCcw,StepForward,Import,Download,CircleHelp,Search,FolderOpen,Undo2,
  Redo2,MousePointer2,Move,Rotate3d,Scaling,Scan,Grid2x2,Mouse,Timer,X,Play,Pause,Copy,Trash2,Box,
  Layers,Focus,Globe,Lock,Plus,MoveDown,ArrowDownToLine,ArrowUpRight,ChevronRight,Shapes,Settings2}
export const icon=(name,size=16)=>createElement(icons[name],{width:size,height:size,'stroke-width':1.8,'aria-hidden':'true'}).outerHTML
export const escape=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
export const num=n=>Number(n.toFixed(4))
export const clamp=(n,lo,hi)=>Math.max(lo,Math.min(hi,n))
export function normalize(item,axis=0){
  if(item.kind==='Ball')item.size.fill(item.size[axis])
  if(['Cylinder','Cone'].includes(item.kind))item.size[axis===2?0:2]=item.size[axis===2?2:0]
}
document.querySelectorAll('[data-icon]').forEach(el=>el.outerHTML=icon(el.dataset.icon))
let timer
export function toast(s){
  clearTimeout(timer)
  $('toast').textContent=s
  $('toast').hidden=false
  timer=setTimeout(()=>$('toast').hidden=true,4100)
}
export function dialog(title,content){
  $('modalTitle').textContent=title
  $('dialogContent').innerHTML=content
  $('modal').showModal()
}
$('close').onclick=()=>$('modal').close()
$('modal').onclick=e=>{if(e.target===$('modal')&&e.offsetX<0)$('modal').close()}

function vector(item,key,label,index){
  return '<div class="vector"><label>'+label+'</label><div class="fields">'+item[key].map((v,i)=>{
    const a='XYZ'[i]
    const owner=index===undefined?'':' data-field="'+index+'"'
    return '<div><b class="'+a.toLowerCase()+'">'+a+'</b><input aria-label="'+label+' '+a+'" data-vector="'+key+'"'+owner+' data-i="'+i+'" type="number" step="'+(key==='rot'?5:.1)+'" value="'+num(v)+'"></div>'
  }).join('')+'</div></div>'
}
const jointNames={hinge:'Hinge',ball:'Pivot',spherical:'Pivot',slider:'Slider',prismatic:'Slider',fixed:'Fixed joint'}
const near=(a,b)=>Math.abs(a-b)<.03*b
const capital=t=>String(t).charAt(0).toUpperCase()+String(t).slice(1)
const effectNames={links:o=>capital(o.type),water:()=>'Water',pushes:()=>'Learned push',surfaces:o=>({conveyor:'Conveyor belt',pad:'Launch pad'})[o.type]??capital(o.type)+' surface',magnets:o=>o.strength<0||o.force<0?'Repeller':'Magnet',triggers:()=>'Trigger'}
// What can be set on each, as [key, label, unit, lowest, highest, step].
const effectFields={
  links:o=>o.type==='rope'?[['length','Length','m',.01,1000,.1]]:[['stiffness','Stiffness','N/m',.000001,1000000,1],['restLength','Rest length','m',0,1000,.1]],
  water:()=>[['density','Density','kg/m³',1,25000,10],['drag','Drag','/s',0,20,.1]],
  magnets:()=>[['strength','Pull','N',-1000000,1000000,.1],['range','Reach','m',.01,1000,.1]],
  pushes:()=>[['slow','Slowing','/s',-20,100,.1],['turn','Swerve','/s',-100,100,.1],['rub','Rubbing','m/s²',0,100,.1],['air','Against the air','/m',0,100,.01]],
}
// Rounded for reading; small values keep their digits.
const brief=v=>String(Number(Number(v).toPrecision(4)))
function systemsPanel(world,sim){
  const s=world.systems
  const names=new Map(world.items.map((o,i)=>[o.id,'#'+(i+1)+' '+escape(o.name)]))
  const drop=(group,i)=>sim?'':'<button title="Remove" aria-label="Remove '+group+' '+(i+1)+'" data-drop="'+group+'" data-index="'+i+'">'+icon('Trash2',14)+'</button>'
  const row=(text,key,i)=>'<div class="line"><span style="overflow-wrap:anywhere">'+text+'</span>'+drop(key,i)+'</div>'
  const patrolField=(idx,prop,label,val,unit,lo,hi,step)=>
    '<label class="line">'+label+'<span class="value"><input aria-label="'+label+'" type="number" data-patrol="'+idx+'" data-prop="'+prop+'" value="'+num(val)+'" step="'+step+'" min="'+lo+'" max="'+hi+'">'+unit+'</span></label>'
  const links=s?s.joints.map((j,i)=>row('<b>'+(jointNames[j.type]??'Joint')+'</b> · '+names.get(j.a)+' / '+names.get(j.b),'joints',i)).join('')+
    effectLists.flatMap(list=>(s[list]??[]).map((o,i)=>'<div class="line"><span style="overflow-wrap:anywhere"><b>'+effectNames[list](o)+'</b>'+(o.name?' · '+escape(o.name):o.a&&names.get(o.a)?' · '+names.get(o.a)+' / '+names.get(o.b):'')+'</span>'+drop(list,i)+'</div>'+
      (sim?'':(effectFields[list]?.(o)??[]).filter(([k])=>o[k]!==undefined).map(([k,label,unit,lo,hi,step])=>
        '<label class="line">'+label+'<span class="value"><input aria-label="'+effectNames[list](o)+' '+(i+1)+' '+label.toLowerCase()+'" type="number" data-effect="'+list+'" data-index="'+i+'" data-prop="'+k+'" value="'+brief(o[k])+'" step="'+step+'" min="'+lo+'" max="'+hi+'">'+unit+'</span></label>').join('')))).join('')+
    s.agents.map((c,i)=>c.type==='patrol'
      ?row('<b>Patrol '+'XYZ'[c.axis]+'</b> · '+names.get(c.body)+' · ±'+num(c.amplitude)+' m @ '+num(c.frequency)+' Hz · φ='+num(c.phase)+' rad · '+num(c.limit)+' m/s²','agents',i)
      :row('<b>Follow '+'XYZ'[c.axis]+'</b> · '+names.get(c.body)+' → '+names.get(c.target)+' · '+c.limit+' m/s²','agents',i)).join(''):''
  const patrols=(s?.agents??[]).map((c,i)=>c.type!=='patrol'?'':
    '<section><div class="heading"><h3>Patrol '+(i+1)+' · '+names.get(c.body)+'</h3>'+drop('agents',i)+'</div>'+
    '<div class="line">Clock <b>t = step · dt ('+'XYZ'[c.axis]+' axis)</b></div>'+
    patrolField(i,'origin','Origin',c.origin,'m',-1000,1000,.1)+
    patrolField(i,'amplitude','Amplitude',c.amplitude,'m',.05,50,.1)+
    patrolField(i,'frequency','Frequency',c.frequency,'Hz',.05,5,.05)+
    patrolField(i,'phase','Phase',c.phase,'rad',-100,100,.1)+
    patrolField(i,'limit','Max accel',c.limit,'m/s²',1,10000,1)+
    '<p class="note">Sinusoidal drive: origin + amplitude · sin(2π · frequency · t + phase).</p></section>').join('')
  const fields=(s?.fields??[]).map((f,i)=>
    '<section><div class="heading"><h3>Acceleration zone '+(i+1)+'</h3>'+drop('fields',i)+'</div>'+
    '<label class="line">Enabled<input type="checkbox" data-zone="'+i+'" '+(f.enabled?'checked':'')+'></label>'+
    vector(f,'acceleration','Acceleration (m/s²)',i)+vector(f,'center','Center (m)',i)+vector(f,'size','Zone size (m)',i)+'</section>').join('')
  return '<section><h3>Mechanisms</h3>'+links+
    (sim?'':'<button class="outline" id="connectBodies">'+icon('Waypoints')+'Connect bodies</button>'+
    '<button class="outline" id="addZone">'+icon('Plus')+'Acceleration zone</button>')+
    '<p class="note">Zones accelerate moving bodies while their centers are inside the outline.</p></section>'+patrols+fields
}
function field(label,key,value,unit,lo,hi,step=.1){
  return '<label class="line">'+label+'<span class="value"><input aria-label="'+label+'" type="number" data-key="'+key+'" value="'+num(value)+'" step="'+step+'" min="'+lo+'" max="'+hi+'">'+unit+'</span></label>'
}
function slider(label,key,value){
  return '<label class="slider">'+label+'<input aria-label="'+label+' slider" type="range" min="0" max="1" step=".01" data-key="'+key+'" value="'+value+'"><input aria-label="'+label+'" type="number" min="0" max="1" step=".01" data-key="'+key+'" value="'+value+'"></label>'
}
function exchangePanel(world){
  const {sources,warnings,passive,tracks,actions}=report({entities:world.items,context:world.context})
  return '<section id="worldData"><h3>World data</h3>'+
    '<div class="line">Sources <b>'+escape([...new Set(sources)].join(', ')||'Editor')+'</b></div>'+
    '<div class="line">Passive nodes <b>'+passive+'</b></div>'+
    '<div class="line">Recorded tracks <b>'+tracks+'</b></div>'+
    '<div class="line">Recorded actions <b>'+actions+'</b></div>'+
    warnings.map(s=>'<p class="note">'+escape(s)+'</p>').join('')+
    '<button class="outline" id="exportWorld">'+icon('Download')+'Export .aiworld</button>'+
    '<p class="note">Portable starting state with local assets, source details and any recordings.</p></section>'
}
export function inspector(world,item,tab,sim){
  $('worldTab').classList.toggle('active',tab==='world')
  $('objectTab').classList.toggle('active',tab==='object')
  if(tab==='world')return (world.context?.sources?.some(s=>s.extensions?.placement?.found)?'<section><h3>Opened from a model</h3><p class="note">Sizes, weights and what can move were guessed.</p><button class="outline" id="reviewGuesses">Review the guesses</button></section>':'')+'<section><h3>World settings</h3><label>Scene name<input id="sceneName" maxlength="80" value="'+escape(world.name)+'"></label>'+
    field('Gravity','gravity',world.gravity,'m/s²',-100,100,.01)+
    '<label class="line">Ground plane<input type="checkbox" id="ground" '+(world.floor?'checked':'')+'></label>'+
    '<p class="note">Positive gravity pulls down along Y. Set it to zero for weightless motion.</p></section>'+
    systemsPanel(world,sim)+exchangePanel(world)+
    '<section><h3>Simulation</h3><div class="line">Bodies <b>'+world.items.length+'</b></div><div class="line">Moving bodies <b>'+world.items.filter(o=>o.dynamic).length+'</b></div><div class="line">Physics rate <b>120 Hz</b></div><div class="line">Engine <b>Rapier · local</b></div><p class="note">Reset before editing the starting world. Save world includes imported assets.</p></section>'
  if(!item)return '<section><h3>No selection</h3><p class="note">Select an object in the viewport or scene list to edit its properties.</p></section>'
  const title='<section class="objTitle">'+thumbnail(item.kind,item.color||'#90a0bb')+'<input id="name" maxlength="80" aria-label="Object name" value="'+escape(item.name)+'"><button id="clone" title="Duplicate (Ctrl D)">'+icon('Copy')+'</button><button id="delete" title="Delete (Del)">'+icon('Trash2')+'</button></section>'
  if(sim)return title+'<section><h3>Live properties</h3><div class="line">Body <b>'+(item.dynamic?'Dynamic':'Fixed')+'</b></div><div class="line">Speed <b id="liveSpeed"></b></div><p class="note" id="livePosition"></p>'+
    (item.dynamic?'<button class="outline" id="kick">'+icon('ArrowUpRight')+'Toss upward</button>':'')+
    '<p class="note">Grab a moving object to throw it. Reset to edit the original scene or pause and keep this pose.</p></section>'
  let collision={Box:'Box',Domino:'Box',Sphere:'Sphere',Ball:'Sphere',Cylinder:'Cylinder',Ramp:'Wedge',Cone:'Cone'}[item.kind]
  return title+
    '<section><div class="heading"><h3>Transform</h3><button id="focusObject" title="Focus (F)" style="height:18px;padding:0">'+icon('Focus',15)+'</button></div>'+
    vector(item,'pos','Position (m)')+vector(item,'rot','Rotation (°)')+vector(item,'size','Size (m)')+'</section>'+
    '<section><div class="heading"><h3>Appearance</h3>'+(item.asset?'<button style="height:18px;font-size:11px" id="original">Original</button>':'')+'</div><div class="palette">'+
    palette.map(c=>'<button title="'+c+'" data-color="'+c+'" style="background:'+c+'" class="'+(item.color===c?'chosen':'')+'"></button>').join('')+
    '<input aria-label="Custom color" type="color" value="'+(item.color||'#8a93a3')+'"></div></section>'+
    '<section><h3>Physics</h3><div class="switch"><button id="dynamic" class="'+(item.dynamic?'active':'')+'">'+icon('Box')+'Dynamic</button><button id="fixed" class="'+(!item.dynamic?'active':'')+'">'+icon('Lock')+'Fixed</button></div>'+
    (item.dynamic?field('Mass','mass',item.mass,'kg',.001,10000):'')+slider('Friction','friction',item.friction)+slider('Bounce','bounce',item.bounce)+(item.dynamic&&(item.drag!==undefined||item.kind==='Ball')?field('Rolling drag','drag',item.drag??.08,'/s',0,20,.1):'')+(item.dynamic&&!item.asset&&['Ball','Cylinder'].includes(item.kind)?'<label class="line">Inside<select id="inside">'+[['1','Solid'],[item.kind==='Ball'?'1.67':'2','Hollow'],['.05','Loose, like a drink']].map(([v,t])=>'<option value="'+v+'"'+(near(item.spread??1,+v)?' selected':'')+'>'+t+'</option>').join('')+([1,item.kind==='Ball'?1.67:2,.05].some(v=>near(item.spread??1,v))?'':'<option selected value="'+item.spread+'">Learned: '+Number(item.spread.toFixed(2))+' × solid</option>')+'</select></label>':'')+
    (item.asset?'<label class="line">Collider<select id="box"><option value="mesh">'+(item.pieces?'Real shape':item.dynamic?'Convex hull':'Triangles')+'</option><option value="box" '+(item.box?'selected':'')+'>Box</option></select></label>':'<div class="line">Collider <span>'+collision+'</span></div>')+
    '<label class="line">Show collider<input type="checkbox" id="inspectCollider"></label></section>'+
    (item.dynamic?'<section><h3>Launch</h3>'+vector(item,'vel','Start velocity (m/s)')+vector({spin:item.spin??[0,0,0]},'spin','Angular velocity (rad/s)')+'</section>':'')
}
