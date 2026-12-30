import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'
import {loadModel} from '../blindside/model.mjs'
import scenes from './scenes.json'
import {weights} from '../test-output/blindside/model.json'
const data={scenes,weights}
const $=id=>document.getElementById(id),tabs=[...document.querySelectorAll('nav button')],V=T.Vector3
const red=0xf24a0b,green=0x008262,blue=0x526f83,ivory=0xe3e2dc,black=0x282e30,steel=0x8a969b
const renderer=new T.WebGLRenderer({canvas:document.querySelector('canvas'),antialias:true,preserveDrawingBuffer:true})
renderer.setPixelRatio(1)
renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFSoftShadowMap
const scene=new T.Scene()
scene.background=new T.Color(0xf1f0eb)
const camera=new T.OrthographicCamera(-4,4,2,-2,.02,80)
const control=new OrbitControls(camera,renderer.domElement)
control.minPolarAngle=.01;control.maxPolarAngle=1.51
control.addEventListener('change',()=>renderer.render(scene,camera))
const sun=new T.DirectionalLight(0xfff6ed,2.18)
sun.position.set(-4.8,10,4.8);sun.castShadow=true;sun.shadow.mapSize.set(2048,2048)
Object.assign(sun.shadow.camera,{left:-7,right:7,top:7,bottom:-7,near:.1,far:34})
sun.shadow.bias=-.00015;sun.shadow.normalBias=.005
scene.add(sun,new T.HemisphereLight(0xffffff,0xf0e6d9,1.64))
const rim=new T.DirectionalLight(0xeaf4ff,.65);rim.position.set(4,2,-6);scene.add(rim)
let root,view,arm,box,config,policy,actor,rotor,arrows=[],joints,tracks,aim,oldPath,newPath,cloud,forecast,actual
function obj(g,c,x,y,z,p=root,shadow=true){
 const m=new T.Mesh(g,typeof c==='number'?new T.MeshStandardMaterial({color:c,roughness:.43,metalness:.06}):c)
 m.position.set(x,y,z);p.add(m);m.castShadow=shadow;m.receiveShadow=shadow;return m
}
function cube(x,y,z,l,h,w,c,r=.018,p=root,sh=true){return obj(r?new RoundedBoxGeometry(l,h,w,2,r):new T.BoxGeometry(l,h,w),c,x,y,z,p,sh)}
function cyl(x,y,z,r,d,c,p=root,sh=true){return obj(new T.CylinderGeometry(r,r,d,64),c,x,y,z,p,sh)}
function group(p=root){let m=new T.Group();p.add(m);return m}
function mat(c,a=1){return new T.MeshBasicMaterial({color:c,transparent:a<1,opacity:a,depthWrite:a===1})}
function ring(x,y,z,r,t,c,p=root){const m=obj(new T.TorusGeometry(r,t,12,96),c,x,y,z,p,false);m.rotation.x=Math.PI/2;return m}
function floor(){
 const c=document.createElement('canvas');c.width=c.height=256
 const g=c.getContext('2d');g.fillStyle='#eeede7';g.fillRect(0,0,256,256);g.fillStyle='#c5c4bd';g.beginPath();g.arc(128,128,3.45,0,Math.PI*2);g.fill()
 const tex=new T.CanvasTexture(c);tex.wrapS=tex.wrapT=T.RepeatWrapping;tex.repeat.set(80,80);tex.colorSpace=T.SRGBColorSpace;tex.anisotropy=4
 const f=obj(new T.PlaneGeometry(40,40),new T.MeshBasicMaterial({map:tex}),0,-.003,0,root,false)
 f.rotation.x=-Math.PI/2
 const shadow=obj(new T.PlaneGeometry(40,40),new T.ShadowMaterial({opacity:.22}),0,0,0,root,false)
 shadow.receiveShadow=true;shadow.rotation.x=-Math.PI/2
}
function resize(){
 const h=view*innerHeight/innerWidth
 Object.assign(camera,{left:-view/2,right:view/2,top:h/2,bottom:-h/2})
 camera.updateProjectionMatrix()
 renderer.setSize(innerWidth,innerHeight,false)
 renderer.render(scene,camera)
}
function cameraAt(span,target,dir){
 view=span;control.target.set(...target);camera.position.copy(control.target).add(new V(...dir).normalize().multiplyScalar(13))
 camera.zoom=1;resize();control.update()
}
function world(v){
 return arm?new V(4.5*v[0],4.5*v[2],-4.5*v[1]):new V(v[0],v[1],-v[2])
}
function marks(p,y,col){
 for(let i=-1;i<=1;i++)cube(i*.048,y,0,.026,.003,.117,col,.001,p,false).rotation.y=-.39
}
function tablet(){
 const [disc,post,rail]=config.scene.items
 for(const item of [post,rail]){
  const [x,y,z]=world(item.pos),[l,h,w]=item.size
  cube(x,y,z,l,h,w,0xd5d4cd,.021)
  for(const i of [-1,1])cyl(x+i*(l/2-.065),h+.003,z,.016,.005,steel)
 }
 actor=group()
 if(!box){
  cyl(0,0,0,.18,.27,red,actor)
  for(const i of [-1,1])cyl(0,i*.131,0,.177,.031,0xde3507,actor)
  cyl(0,.146,0,.161,.006,red,actor)
  ring(0,.15,0,.137,.004,0xffad78,actor)
  marks(actor,.152,mat(0xffffff))
  const fan=group();fan.position.set(2.23,.3,-2.82)
  cube(0,-.265,0,.96,.071,.38,black,.025,fan)
  for(let i=-1;i<=1;i++){
   const v=i*.37
   cube(v,.008,0,.368,.48,.26,0x39474f,.034,fan)
   cyl(v,.015,.135,.166,.02,black,fan).rotation.x=Math.PI/2
   ring(v,.015,.163,.156,.009,steel,fan).rotation.x=0
   const blades=group(fan);blades.position.set(v,.015,.156)
   for(let j=0;j<3;j++)cube(0,0,0,.285,.051,.014,steel,.006,blades,false).rotation.z=j*Math.PI/3
   cyl(v,.015,.173,.04,.018,red,fan).rotation.x=Math.PI/2
   arrows.push({blades})
  }
  for(let i=0;i<10;i++)for(let j=0;j<3;j++){
   const a=group()
   const m=mat(0x4c8297,.48)
   for(let d of [-1,1])cube(.024*d,0,0,.017,.007,.097,m,0,a,false).rotation.y=-.58*d
   a.position.set(1.2+i*.24,.027,-2)
   arrows.push({a,f:(i*.21+j/3)%1,m})
  }
 }else{
  cube(0,0,0,.36,.30,.36,0xf07520,.017,actor)
  for(let i of [-1,1]){
   cube(0,0,i*.125,.367,.309,.032,0x343531,.004,actor)
   cube(i*.18,.03,0,.003,.08,.11,ivory,0,actor)
  }
  marks(actor,.152,mat(0xfff8e8))
  cube(2.2,.002,-1.45,2.3,.004,2,0x59636a,.002,root,false)
  for(let i=0;i<52;i++)cube(1.072+i*.044,.008,-1.45,.016,.008,1.98,0x84909a,0,root,false)
  for(let i of [-1,1]){
   cube(2.2,.012,-1.45+i*.94,2.3,.002,.106,0x373e42,0,root,false)
   for(let j=0;j<16;j++)cube(1.12+j*.144,.016,-1.45+i*.94,.058,.003,.113,0xffba3a,0,root,false).rotation.y=-.41
  }
 }
 const p=world(config.goal)
 cyl(p.x,.005,p.z,.45,.007,mat(green,.13),root,false)
 ring(p.x,.016,p.z,.45,.027,green)
 ring(p.x,.019,p.z,.08,.012,green)
 for(let j=0;j<4;j++){
  const a=j*Math.PI*.5
  cube(p.x+Math.cos(a)*.45,.018,p.z+Math.sin(a)*.45,.205,.008,.024,green,0,root,false).rotation.y=-a
 }
 const ao=obj(new T.CircleGeometry(.21,42),mat(0x393327,.18),0,-.143,0,actor,false);ao.rotation.x=-Math.PI/2
 if(!box)cameraAt(8.10,[2.6,.05,-1.43],[.10,1.06,1])
 else cameraAt(8.5,[2.72,.0,-1.30],[.33,1.23,1])
}
function robot(){
 const scale=4.5
 const {l1,l2,obstacle}=config.scene
 cube(0,.065,0,1,.13,.91,0x384047,.05)
 cube(0,.155,0,.94,.10,.85,ivory,.034)
 for(const x of [-.39,.39])for(const z of [-.35,.35])cyl(x,.21,z,.035,.02,black)
 cyl(0,1.36,0,.23,2.4,ivory);cyl(0,.31,0,.285,.21,black)
 for(const y of [.45,2.38])cyl(0,y,0,.237,.048,red)
 const swivel=group();swivel.position.y=.62*scale
 const shoulder=group(swivel),elbow=group(shoulder);elbow.position.x=l1*scale
 const tip=group(elbow);tip.position.x=l2*scale
 joints=[swivel,shoulder,elbow]
 for(const [i,m] of [shoulder,elbow].entries()){
  const l=(i?l2:l1)*scale
  cube(l/2,0,0,l,.32,.31,0xdce0df,.083,m)
  cube(l/2,0,.151,l*.62,.14,.035,0x42484b,.014,m)
  cube(l*.58,0,.171,l*.25,.031,.006,red,.002,m)
  cyl(0,0,0,.24,.41,black,m).rotation.x=Math.PI/2
  for(const s of [-1,1]){
    cyl(0,0,s*.216,.206,.025,steel,m).rotation.x=Math.PI/2
    cyl(0,0,s*.234,.159,.022,black,m).rotation.x=Math.PI/2
    ring(0,0,s*.25,.131,.012,red,m).rotation.x=0
  }
 }
 obj(new T.SphereGeometry(.13,40,24),red,0,0,0,tip)
 const v=world(config.goal)
 const target=group();target.position.copy(v)
 ring(0,0,0,.32,.023,green,target)
 ring(0,0,0,.32,.012,green,target).rotation.x=0
 obj(new T.SphereGeometry(.32,40,24),mat(green,.12),0,0,0,target,false)
 const p=world(obstacle)
 cyl(p.x,p.y,p.z,obstacle[3]*scale,.7*scale,0xc9cdc7)
 cameraAt(7.62,[1.82,3.64,.72],[.29,.45,1])
}
let stage,run,when,now,progress=0,best,playing=false
const tasks=['Land the puck inside the ring','Slide the crate across the rough patch','Reach the green target with a weak motor']
$('presets').innerHTML=tasks.map(t=>'<option>'+t+'</option>').join('')
function groupClear(g){
 g.traverse(m=>{m.geometry?.dispose();m.material?.map?.dispose();m.material?.dispose()})
 g.clear()
}
function interp(row,frac){
 const stamps=config.first.timestamps,d=frac*stamps.at(-1)
 let i=0
 while(i<stamps.length-2&&stamps[i+1]<d)i++
 const u=(d-stamps[i])/(stamps[i+1]-stamps[i])
 return row[i].map((x,j)=>x+(row[i+1][j]-x)*u)
}
function pose(row,t){
 if(arm){
  const [a,b,c]=interp(row.q_path,t)
  joints[0].rotation.y=a;joints[1].rotation.z=-b;joints[2].rotation.z=-c
 }else actor.position.copy(world(interp(row.actor_path,t)))
}
function stroke(pts,c,w,alpha=1,limit=1){
 const p=pts.map(v=>world(v))
 if(!arm)for(const v of p)v.y=.035
 const curve=new T.CatmullRomCurve3(p)
 const tube=new T.TubeGeometry(curve,160,w,6,false)
 const mesh=obj(tube,mat(c,alpha),0,0,0,tracks,false)
 mesh.geometry.setDrawRange(0,Math.round(160*limit)*36)
 return mesh
}
function setPaths(idx){
 groupClear(tracks)
 const base=config.first.actor_path
 if(idx===1){
  stroke(base,blue,.021,.85)
  const last=world(base.at(-1))
  const b=arm?new T.SphereGeometry(.122,32,16):box?new T.BoxGeometry(.36,.30,.36):new T.CylinderGeometry(.18,.18,.30,48)
  obj(b,mat(blue,.35),...last,tracks,false)
  const l=new T.LineSegments(new T.EdgesGeometry(b,21),new T.LineBasicMaterial({color:blue,opacity:.63,transparent:true}))
  l.position.copy(last);tracks.add(l)
 }
 const current=idx?config.second:config.first
 newPath=stroke(current.actor_path,idx?red:blue,.019,1,0)
 const path=forecast[best]
 const points=path.map(v=>world(v))
 if(!arm)for(const v of points)v.y=.025
 const d=new T.LineDashedMaterial({color:0x4a615d,dashSize:.067,gapSize:.063,transparent:true,opacity:.85})
 const guide=new T.Line(new T.BufferGeometry().setFromPoints(points),d)
 guide.computeLineDistances();tracks.add(guide)
 const vs=[]
 for(const row of forecast){
  const pp=row.map(v=>world(v))
  if(!arm)for(const v of pp)v.y=.029
  for(let k=1;k<pp.length;k++)vs.push(...pp[k-1],...pp[k])
 }
 const g=new T.BufferGeometry()
 g.setAttribute('position',new T.Float32BufferAttribute(vs,3))
 cloud=new T.LineSegments(g,new T.LineBasicMaterial({color:idx?0x008466:0x415f79,transparent:true,opacity:.15,depthWrite:false}))
 tracks.add(cloud)
}
const distance=(v,g)=>Math.hypot(...v.map((n,i)=>!arm&&i===1?0:n-g[i]))
function choose(idx){
 const clips=config.practice_true.slice()
 if(idx)clips.push(config.first.actor_path)
 forecast=policy.revise(clips)
 best=forecast.reduce((id,path,i)=>distance(path.at(-1),config.goal)<distance(forecast[id].at(-1),config.goal)?i:id,0)
 if(best!==(idx?config.j:config.i))throw Error('The selected command does not match the replay.')
}
function msg(title,subtitle,col='#212320'){
 $('status').innerHTML='<span style="color:'+col+'">'+title+'</span><small>'+subtitle+'</small>'
}
function button(t){$('action').innerHTML=t+'<span>↗</span>'}
function controls(){
 $('first').disabled=stage<1;$('retry').disabled=stage<2
 for(const [i,tag] of ['first','retry'].entries())$(tag).setAttribute('aria-pressed',String(run===i))
 $('action').disabled=playing
 $('time').disabled=stage===0||playing
 $('play').disabled=stage===0
 $('play').textContent=playing?'Ⅱ':'▶'
}
function select(idx){
 playing=false;stage=0;run=-1;progress=0;arrows=[];cloud=null;newPath=null
 if(root){groupClear(root);scene.remove(root)}
 config=data.scenes[idx];arm=idx===2;box=idx===1
 policy=loadModel({...config,weights:data.weights})
 root=new T.Group();scene.add(root);tracks=group()
 floor();if(arm)robot();else tablet()
 for(const [j,tab] of tabs.entries())tab.setAttribute('aria-current',String(j===idx))
 $('goal').value=tasks[idx];$('speed').textContent=arm?'0.15× speed':'1× speed'
 $('rate').textContent=config.scene.seconds.toFixed(2)+' s'
 $('info').textContent='3 practice moves recorded'
 $('tag').textContent='V6  /  '+(arm?'MuJoCo':'Rapier')+' replay'
 button('Try it');msg('Ready',arm?'Motor limit hidden from model':box?'Extra friction hidden from model':'Wind hidden from model')
 controls();draw()
}
function start(idx,search=true){
 choose(idx)
 run=idx;stage=Math.max(stage,idx+1)
 actual=idx?config.second:config.first
 setPaths(idx)
 progress=0;playing=true;when=now
 aim=search?(idx?1.64:1.08):0
 controls();button(idx?'Retrying…':'Running…')
 $('info').textContent=idx?'Revising '+forecast.length+' paths from the miss':forecast.length+' possible moves'
 msg(idx?'Updating forecasts':'Choosing a move',idx?'4 observations':'3 observations')
 draw()
}
function done(){
 playing=false;controls()
 const err=[actual.end_pos,config.high[run]].map(v=>distance(v,config.goal))
 const pass=err.every(v=>v<=(arm?.071:.45))
 const label=v=>v<1?Math.round(v*100)+' cm':v.toFixed(2)+' m'
 $('info').textContent=run?'First try '+label(distance(config.first.end_pos,config.goal))+' off    /    Retry '+label(err[0])+' off':label(err[0])+' from center'
 msg(pass?(arm?'Target reached':'Inside the ring'):(arm?'Fell short':'Outside the ring'),arm?'Checked at 250 and 500 Hz':'Checked at 120 and 240 Hz',pass?'#007656':'#c74b16')
 button(run?'Replay':'Learn from miss')
}
function draw(){
 let elapsed=now-when
 if(playing){
  const duration=arm?(.38/.15):2.4
  progress=Math.min(1,Math.max(0,(elapsed-aim)/duration))
  if(progress===1)done()
  else if(progress>0){
   msg(run?'Retrying':'First try',run?'Using the revised forecast':'Using three practice moves')
   $('info').textContent=arm?(run?'New joint commands':'Original joint commands'):(run?'New push':'First push')+'   ·   '+Math.hypot(...config.actions[best]).toFixed(2)+' m/s'
  }
 }
 if(cloud){
  cloud.visible=playing&&elapsed<aim
  if(cloud.visible)cloud.material.opacity=Math.max(0,Math.min(1,elapsed*4,(aim-elapsed)*3))*(arm?.075:.26)
  newPath.geometry.setDrawRange(0,Math.round(160*progress)*36)
 }
 pose(run<0?config.first:actual,progress)
 for(const {a,m,f,blades} of arrows){
  if(blades){blades.rotation.z=-now*5;continue}
  const q=(now*.59+f)%1
  a.position.z=-2.5+q*2.02;m.opacity=.80*Math.sin(Math.PI*q)
 }
 $('clock').textContent=(progress*config.scene.seconds).toFixed(2)+' s'
 $('time').value=progress*1000
 $('time').style.background='linear-gradient(to right,#ed4914 '+progress*100+'%,#c6c5bd 0%)'
 renderer.render(scene,camera)
}
for(let j=0;j<tabs.length;j++)tabs[j].onclick=()=>select(j)
$('goal').oninput=()=>{const i=tasks.indexOf($('goal').value);if(i>=0&&config!==data.scenes[i])select(i)}
document.querySelector('form').onsubmit=ev=>{
 ev.preventDefault()
 if(!tasks.includes($('goal').value)){msg('Choose a preset','Pick one of the three recorded goals.');return}
 start(run===0?1:run===1?1:0,run<1)
}
$('play').onclick=()=>{if(playing){playing=false;controls();msg('Paused','Drag to scrub');button(run?'Replay':'Learn from miss')}else start(run,false)}
$('time').oninput=()=>{progress=$('time').value/1000;msg('Scrubbing','Recorded trajectory');draw()}
$('first').onclick=()=>start(0,false)
$('retry').onclick=()=>start(1,false)
window.onresize=resize
now=0;select(0)
function tick(t){now=t/1000;draw();requestAnimationFrame(tick)}
if(location.hash==='#capture'){
 window.seek=t=>{now=t;draw()}
}else requestAnimationFrame(tick)
