import * as T from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { ConvexGeometry } from 'three/addons/geometries/ConvexGeometry.js'
import { rad } from './physics.js'

export const palette=['#ff783d','#f0bb42','#26b5ac','#426cf4','#916de2','#ef5768','#343e56','#f4f5fc']
export const shapes={
  Box:[[.86,.86,.86],3], Ball:[[1,1,1],0], Cylinder:[[.8,1.08,.8],2],
  Cone:[[.94,1.12,.94],4], Ramp:[[2,.85,1.35],1], Domino:[[.22,1.43,.82],5]
}
export function make(kind,pos,options={}){
  const [size,index]=shapes[kind]||shapes.Box
  return {id:crypto.randomUUID(),kind,name:kind,pos,size:[...size],rot:[0,0,0],vel:[0,0,0],
    color:palette[index],dynamic:kind!=='Ramp',mass:1,friction:.55,bounce:kind==='Ball'?.48:.12,...options}
}
export function sample(key='cascade'){
  const items=[]
  const add=(...args)=>items.push(make(...args))
  const world={name:'Kinetic cascade',gravity:9.81,floor:true,items}
  if(key==='empty')return {...world,name:'Untitled world'}
  if(key==='stack'){
    world.name='Tower test'
    add('Ball',[-4,1,0],{mass:5,vel:[8,0,0]})
    for(let j=0;j<9;j++)for(let i=-1;i<=1;i++){
      add('Box',[j%2?i*.67:0,.21+j*.421,j%2?0:i*.67],{
        name:'Beam '+(items.length),rot:[0,j%2?90:0,0],size:[2,.42,.65],color:palette[[3,2,1][j%3]]})
    }
    return world
  }
  add('Ball',[-5.12,2.38,0],{name:'Launch ball',mass:.85,bounce:.12,size:[1.12,1.12,1.12]})
  add('Box',[-3.63,.985,0],{name:'Launch ramp',size:[4.6,.24,1.8],color:'#4166dc',dynamic:false,rot:[0,0,-23],detail:'track'})
  add('Box',[-5.36,.78,0],{name:'Ramp support',size:[.36,1.56,1.55],color:'#364568',dynamic:false})
  for(let i=0;i<8;i++)add('Domino',[-.64+i*.59,.755,0],{name:'Domino '+String(i+1).padStart(2,'0'),size:[.16,1.5,.94],
    mass:.58,friction:.71,bounce:.05,color:['#3757bf','#3a66da','#397aea','#328bdf','#239ed2','#1aafc6','#19b6b5','#28bfa6'][i]})
  for(let j=0;j<3;j++)for(let i=0;i<3-j;i++)add('Box',[4.85,.453+j*.906,(i-(2-j)/2)*.914],{
    name:'Target '+(items.length-10),size:[.9,.9,.9],mass:.07,friction:.28,color:['#ff8445','#ffac41','#ffcc57'][j]})
  return world
}

const mat=(color,metalness=.055,roughness=.37)=>new T.MeshStandardMaterial({color,metalness,roughness})
function child(root,geom,material,x=0,y=0,z=0){
  const m=new T.Mesh(geom,material)
  m.position.set(x,y,z)
  m.castShadow=m.receiveShadow=true
  root.add(m)
  return m
}
export function applyPose(view,item){
  delete view.userData.broken
  view.position.fromArray(item.pos)
  view.rotation.set(...item.rot.map(v=>v*rad),'XYZ')
  view.scale.fromArray(item.size).divide(view.userData.base)
  view.updateMatrixWorld(true)
}
// Ropes, springs and other effects are drawn from notes in item.detail. They work in
// world space and follow the live poses of both ends, whichever view shows them.
const Y=new T.Vector3(0,1,0),none=()=>{},speck=new T.Box3(new T.Vector3(),new T.Vector3())
function overlay(root,geometry,material,place){
  geometry.boundingBox=speck
  const m=new T.Mesh(geometry,material)
  m.frustumCulled=false
  m.raycast=none
  m.onBeforeRender=()=>{if(!place(m.matrixWorld))m.matrixWorld.makeScale(0,0,0)}
  root.add(m)
  return m
}
const span=(out,a,b,width)=>{
  const d=b.clone().sub(a),l=d.length()||1e-6
  out.compose(a.clone().add(b).multiplyScalar(.5),new T.Quaternion().setFromUnitVectors(Y,d.divideScalar(l)),new T.Vector3(width,l,width))
  return true
}
class Coil extends T.Curve{
  getPoint(t,p=new T.Vector3()){
    const e=Math.min(1,Math.min(t,1-t)*12),a=t*Math.PI*2*9
    return p.set(Math.cos(a)*e,t-.5,Math.sin(a)*e)
  }
}
function drawLink(root,n){
  const spring=n.k==='spring',parts=spring?1:10
  const material=mat(spring?'#6d7688':'#a5814f',spring?.5:0,.6)
  const geometry=spring?new T.TubeGeometry(new Coil,220,.16,6):new T.CylinderGeometry(1,1,1,8)
  const ends=()=>{
    const other=root.parent?.children.find(v=>v.userData.id===n.b)
    if(!other)return null
    const at=(v,p)=>new T.Vector3(...p).applyQuaternion(v.quaternion).add(v.position)
    return [at(root,n.p),at(other,n.q)]
  }
  for(let i=0;i<parts;i++)overlay(root,geometry,material,out=>{
    const e=ends()
    if(!e)return false
    const [a,b]=e,d=a.distanceTo(b)
    // The live player knows which links broke. A replay has poses only, so a rope
    // stretched past its length is taken as broken there.
    if(root.userData.broken?.has(n.i)||!spring&&d>n.l*1.03+.03)return false
    if(spring)return span(out,a,b,Math.min(.09,.09*n.l))
    const sag=Math.sqrt(Math.max(0,n.l*n.l-d*d))*.45
    const p=t=>a.clone().lerp(b,t).addScaledVector(Y,-sag*4*t*(1-t))
    return span(out,p(i/parts),p((i+1)/parts),Math.min(.022,.02*n.l))
  })
}
const at=(c,s)=>out=>{out.compose(new T.Vector3(...c),new T.Quaternion(),new T.Vector3(...s));return true}
function arrow(root,from,dir,length,color){
  const to=new T.Vector3(...dir).normalize(),turn=new T.Quaternion().setFromUnitVectors(Y,to)
  const put=(offset,size)=>out=>{
    const p=new T.Vector3(...from).addScaledVector(to,offset)
    out.compose(p,turn,size)
    return true
  }
  const material=new T.MeshBasicMaterial({color,transparent:true,opacity:.75,depthWrite:false})
  overlay(root,new T.CylinderGeometry(1,1,1,8),material,put(0,new T.Vector3(.025,length*.7,.025)))
  overlay(root,new T.ConeGeometry(1,1,12),material,put(length*.42,new T.Vector3(.08,length*.25,.08)))
}
function drawWater(root,n){
  // Air everywhere has nothing to draw.
  if(Math.min(...n.s)>1000)return
  const material=new T.MeshStandardMaterial({color:'#4aa3d8',transparent:true,opacity:.34,roughness:.12,metalness:.05,depthWrite:false})
  const m=overlay(root,new T.BoxGeometry(1,1,1),material,at(n.c,n.s.map(v=>v*.998)))
  m.renderOrder=6
  if(n.v?.some(x=>x))arrow(root,[n.c[0],n.c[1]+n.s[1]/2+.04,n.c[2]],n.v,Math.min(1.4,Math.max(n.s[0],n.s[2])*.3),'#1c6ea4')
}
// A thin layer over the part's own faces, moving with it.
function drawSurface(root,n){
  const [x,y,z]=n.s,round=root.userData.kind==='Ball'||root.userData.kind==='Cylinder'||root.userData.kind==='Cone'
  const color={conveyor:'#2f3540',bouncy:'#ffcf33',icy:'#bfe8ff',sticky:'#d06fb8',button:'#e2463c'}[n.k]
  const own=out=>{out.compose(root.position,root.quaternion,new T.Vector3(1,1,1));return true}
  const grow=.012,material=new T.MeshStandardMaterial({color,roughness:n.k==='icy'?.05:.7,transparent:true,opacity:n.k==='icy'?.6:.85})
  const box=round?new T.CylinderGeometry(x/2*1.01,x/2*1.01,.02,40):new T.BoxGeometry(x+grow,.02,z+grow)
  overlay(root,box.translate(0,y/2,0),material,own)
  if(n.k!=='conveyor')return
  // Chevrons show which way the belt runs.
  const d=new T.Vector3(...n.d),along=Math.abs(d.x)>.5?x:z,wide=Math.abs(d.x)>.5?z:x,count=Math.max(2,Math.min(16,Math.round(along/.45)))
  const turn=new T.Quaternion().setFromUnitVectors(new T.Vector3(1,0,0),d)
  const light=new T.MeshBasicMaterial({color:'#f2c230'})
  for(let i=0;i<count;i++)for(const side of [-1,1]){
    const g=new T.BoxGeometry(.05,.008,wide*.3).rotateY(side*.6).translate(((i+.5)/count-.5)*along,0,-side*wide*.12)
    overlay(root,g.applyQuaternion(turn).translate(0,y/2+.014,0),light,own)
  }
}
function drawMagnet(root,n){
  const material=new T.MeshBasicMaterial({color:n.push?'#e0663a':'#4a63d8',transparent:true,opacity:.3,depthWrite:false})
  for(const share of [.4,.7,1])overlay(root,new T.TorusGeometry(n.r*share,.014,6,64).rotateX(Math.PI/2),material,out=>{
    const p=n.c?new T.Vector3(...n.c):root.position
    out.makeTranslation(p.x,p.y,p.z)
    return true
  })
}
// Arrows on the floor show a push that was learned from recordings.
function drawPush(root,n){
  const size=l=>Math.hypot(l[2],l[3],l[4]),most=Math.max(1e-6,...n.l.map(size)),far=.9*n.r
  for(const l of n.l)if(size(l)>.12*most)arrow(root,[l[0],.02*n.r+.01,l[1]],l.slice(2),far*size(l)/most,'#0b7a63')
}
function drawZone(root,n){
  const material=new T.MeshBasicMaterial({color:'#e2463c',transparent:true,opacity:.14,depthWrite:false})
  overlay(root,new T.BoxGeometry(1,1,1),material,at(n.c,n.s)).renderOrder=5
}
function drawNotes(root,item){
  if(!item.detail?.startsWith('fx:'))return
  let notes
  try{notes=JSON.parse(item.detail.slice(3))}catch{return}
  for(const n of notes)if(n.k==='rope'||n.k==='spring')drawLink(root,n)
    else if(n.k==='water')drawWater(root,n)
    else if(n.k==='magnet')drawMagnet(root,n)
    else if(n.k==='zone')drawZone(root,n)
    else if(n.k==='push')drawPush(root,n)
    else drawSurface(root,n)
}
export function createView(item,assets){
  const root=new T.Group(), [x,y,z]=item.size
  const asset=assets.get(item.asset)
  root.userData={id:item.id,kind:item.kind,base:new T.Vector3(...(asset?.size||item.size))}
  if(asset){
    const model=asset.model.clone(true)
    if(item.color)model.traverse(c=>{if(c.isMesh)c.material=mat(item.color)})
    root.add(model)
  } else {
    const surface=mat(item.color)
    let geom
    switch(item.kind){
      case 'Ball':geom=new T.SphereGeometry(x/2,48,32);break
      case 'Cylinder':geom=new T.CylinderGeometry(x/2,x/2,y,48);break
      case 'Cone':geom=new T.ConeGeometry(x/2,y,48);break
      case 'Ramp':{
        const pts=[]
        for(const side of [-z/2,z/2])pts.push(new T.Vector3(-x/2,-y/2,side),new T.Vector3(-x/2,y/2,side),new T.Vector3(x/2,-y/2,side))
        geom=new ConvexGeometry(pts);break
      }
      default:geom=new RoundedBoxGeometry(x,y,z,2,Math.min(x,y,z)*.064)
    }
    child(root,geom,surface)
    if(item.detail==='track'){
      for(const side of [-1,1]){
        child(root,new T.BoxGeometry(x*.986,.006,z*.029),mat('#c3d5ff'),0,y/2,z*.423*side)
        for(let i=0;i<3;i++){
          child(root,new T.BoxGeometry(.049,.007,z*.19),mat('#eaf0ff'),x*(.04+i*.09),y/2,z*.08*side)
            .rotation.y=-side*.62
        }
      }
    }
  }
  drawNotes(root,item)
  applyPose(root,item)
  return root
}

export function thumbnail(kind,color=palette[shapes[kind]?.[1]??3]){
  const outline={
    Box:'<path d="M4 11 20 3l16 8v18l-16 9-16-9z"/><path fill="#fff" opacity=".27" d="m4 11 16-8 16 8-16 8z"/><path fill="#101838" opacity=".24" d="m20 19 16-8v18l-16 9z"/>',
    Domino:'<path d="m9 8 15-6 7 3v27l-15 6-7-3z"/><path fill="#fff" opacity=".26" d="m9 8 15-6 7 3-15 6z"/><path fill="#101838" opacity=".25" d="m9 8 7 3v27l-7-3z"/>',
    Ramp:'<path d="M3 13 17 6l20 19-14 8-20-7z"/><path fill="#101838" opacity=".18" d="m3 13 20 20-20-7z"/><path fill="#fff" opacity=".2" d="M3 13 17 6l20 19-14 8z"/>',
    Cylinder:'<path d="M7 10h26v20a13 6 0 0 1-26 0z"/><ellipse fill="'+color+'" cx="20" cy="10" rx="13" ry="6"/><ellipse fill="#fff" opacity=".28" cx="20" cy="10" rx="13" ry="6"/>',
    Ball:'<circle cx="20" cy="20" r="16"/>',
    Cone:'<path d="M20 3 5 30a15 6 0 0 0 30 0z"/>'
  }
  const id='t'+crypto.randomUUID(),tag=kind==='Ball'?'radialGradient':'linearGradient'
  return '<svg viewBox="0 0 40 41" width="29" height="29"><ellipse cx="20" cy="35" rx="15" ry="3" fill="#1a2b51" opacity=".09"/><defs><'+tag+' id="'+id+'" cx=".3" cy=".23" r=".79"><stop stop-color="'+color+'"/><stop stop-color="'+color+'" offset=".4"/><stop offset="1" stop-color="color-mix(in srgb,'+color+' 72%,#101838)"/></'+tag+'></defs><g fill="url(#'+id+')">'+(outline[kind]||outline.Box)+'</g></svg>'
}
