// Each signed axis says where a positive source axis points in Afterimage.
// Unlike a point, a rotation axis is an axial vector under a reflection.
import {Euler,Quaternion,Matrix4} from 'three'

export const space='right-handed-y-up-m-kg-s-xyzw'
export const frames={
  canonical:{axes:['x','y','z'],metres:1},
  unity:{axes:['x','y','-z'],metres:1},
  unreal:{axes:['-z','x','y'],metres:.01},
  ros:{axes:['-z','-x','y'],metres:1},
  optical:{axes:['x','-y','-z'],metres:1},
  mjcf:{axes:['x','-z','y'],metres:1}
}
export function vector(a,n=3){
  return Array.isArray(a)&&a.length===n&&a.every(Number.isFinite)
}
export function quaternion(q){
  if(!vector(q,4)||Math.abs(Math.hypot(...q)-1)>1e-6)throw Error('Expected a unit quaternion [x,y,z,w].')
  return new Quaternion(...q).normalize()
}
export const orientation=angles=>new Quaternion().setFromEuler(new Euler(...angles.map(x=>x*Math.PI/180),'XYZ')).toArray()
export function degrees(q){
  // Avoid snapping near-vertical poses to gimbal lock during repeated imports.
  const m=new Matrix4().makeRotationFromQuaternion(quaternion(q)).elements
  const c=Math.hypot(m[0],m[4])
  const xyz=[c>1e-10?Math.atan2(-m[9],m[10]):Math.atan2(m[6],m[5]),
    Math.atan2(m[8],c),c>1e-10?Math.atan2(-m[4],m[0]):0]
  return xyz.map(x=>x*180/Math.PI||0)
}

export function coordinates({axes,metres}){
  if(!Array.isArray(axes)||axes.length!==3||!axes.every(a=>typeof a==='string'&&/^-?[xyz]$/.test(a))
    ||!Number.isFinite(metres)||metres<=0)throw Error('Invalid axes or metres per unit.')
  const order=axes.map(a=>'xyz'.indexOf(a.at(-1)))
  if(new Set(order).size!==3)throw Error('Source axes must be perpendicular.')
  const signs=axes.map(a=>a.startsWith('-')?-1:1)
  const parity=signs.reduce((a,b)=>a*b)*((order[0]+1)%3===order[1]?1:-1)
  function map(v,factor,signed=true){
    if(!vector(v))throw Error('Expected a finite 3D vector.')
    const out=[]
    order.forEach((k,i)=>out[k]=v[i]*factor*(signed?signs[i]:1)||0)
    if(!out.every(Number.isFinite))throw Error('Coordinate conversion overflow.')
    return out
  }
  return {
    reflected:parity<0,
    position:v=>map(v,metres),
    size:v=>map(v,metres,false),
    direction:v=>map(v,1),
    angular:v=>map(v,parity),
    rotation:q=>{
      const {x,y,z,w}=quaternion(q)
      return [...map([x,y,z],parity),w]
    }
  }
}
