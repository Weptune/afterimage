// Explicit, limited conversion to Rapier primitives. No MuJoCo runtime or code execution.
import { Quaternion, Vector3 } from 'three'
import { make } from './world.js'
import { coordinates, degrees, frames } from './coordinates.js'

function numbers(s,n){
  const values=s.trim().split(/\s+/).map(Number)
  if(!s.trim()||values.length!==n||!values.every(Number.isFinite))throw Error('Malformed MJCF numbers.')
  return values
}
const attrs=node=>Object.fromEntries(Array.from(node?.attributes||[],a=>[a.name,a.value]))
const unsupported=detail=>{throw Error('Unsupported MJCF feature: '+detail+'. Use free boxes, spheres and cylinders or import a mesh.')}
const basis=coordinates(frames.mjcf)
function rotation(a){
  if(a.axisangle||a.euler||a.xyaxes||a.zaxis||a.fromto)unsupported('orientation other than quat')
  const [w,x,y,z]=numbers(a.quat||'1 0 0 0',4)
  if(!Math.hypot(w,x,y,z))throw Error('Invalid MJCF quaternion.')
  return new Quaternion(x,y,z,w).normalize()
}

export function readMJCF(text){
  const doc=new DOMParser().parseFromString(text,'application/xml')
  const root=doc.documentElement
  const wb=root.querySelector(':scope > worldbody')
  if(root.tagName!=='mujoco'||!wb)throw Error('Expected a MuJoCo XML file with a worldbody.')
  const extra=root.querySelector('include, attach, plugin, composite, flexcomp, equality, tendon, actuator, default default, body body, frame, replicate, inertial')
  if(extra)unsupported(extra.tagName)
  const defaults=attrs(root.querySelector(':scope > default > geom'))
  const [gx,gy,gz]=numbers(root.querySelector('option')?.getAttribute('gravity')||'0 0 -9.81',3)
  if(gx||gy)unsupported('horizontal gravity')
  const scene={name:(root.getAttribute('model')||'MuJoCo world').slice(0,80),gravity:-gz,items:[],floor:false}
  for(const node of wb.children){
    if(['light','camera','site'].includes(node.tagName))continue
    const isBody=node.tagName==='body'
    if(!isBody&&node.tagName!=='geom')unsupported(node.tagName)
    const body=isBody?attrs(node):{}
    const joints=node.querySelectorAll('joint, freejoint')
    if(joints.length>1||joints.length&&joints[0].tagName!=='freejoint'&&joints[0].getAttribute('type')!=='free')unsupported('articulated joints')
    const geoms=isBody?Array.from(node.querySelectorAll('geom')):[node]
    if(geoms.length!==1||body.mocap)unsupported('composite or mocap body')
    const g={...defaults,...attrs(geoms[0])}
    if(g.class||body.childclass||g.contype||g.conaffinity)unsupported('classes or collision filters')
    const pos=new Vector3(...numbers(body.pos||'0 0 0',3))
    pos.add(new Vector3(...numbers(g.pos||'0 0 0',3)).applyQuaternion(rotation(body)))
    const position=basis.position(pos.toArray())
    const rot=degrees(basis.rotation(rotation(body).multiply(rotation(g)).toArray()))
    const type=g.type||'sphere'
    if(type==='plane'){
      if(position[1]||rot.some(a=>Math.abs(a)>1e-6)||joints.length)unsupported('offset or rotated plane')
      scene.floor=true
      continue
    }
    let kind,size,volume
    if(type==='box'){
      const [x,y,z]=numbers(g.size||'',3)
      kind='Box';size=[2*x,2*z,2*y];volume=8*x*y*z
    }else if(type==='sphere'){
      const [r]=numbers(g.size||'',1)
      kind='Ball';size=[2*r,2*r,2*r];volume=4*Math.PI*r**3/3
    }else if(type==='cylinder'){
      const [r,h]=numbers(g.size||'',2)
      kind='Cylinder';size=[2*r,2*h,2*r];volume=2*h*Math.PI*r*r
    }else unsupported(type)
    const color='#'+numbers(g.rgba||'.5 .6 .8 1',4).slice(0,3).map(c=>Math.round(255*c).toString(16).padStart(2,'0')).join('')
    const mass=g.mass?Number(g.mass):volume*Number(g.density||1000)
    const friction=Math.min(1,parseFloat(g.friction||'1'))
    scene.items.push(make(kind,position,{
      size,rot,mass,friction,bounce:0,color,dynamic:!!joints.length,name:body.name||g.name||kind
    }))
  }
  return scene
}
