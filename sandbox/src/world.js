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
  view.position.fromArray(item.pos)
  view.rotation.set(...item.rot.map(v=>v*rad),'XYZ')
  view.scale.fromArray(item.size).divide(view.userData.base)
  view.updateMatrixWorld(true)
}
export function createView(item,assets){
  const root=new T.Group(), [x,y,z]=item.size
  const asset=assets.get(item.asset)
  root.userData={id:item.id,base:new T.Vector3(...(asset?.size||item.size))}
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
