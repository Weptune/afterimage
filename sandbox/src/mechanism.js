import { Euler, Vector3, Quaternion } from 'three'
import { make, sample } from './world.js'
import { emptySystems } from './systems.js'

const orientation=o=>new Euler(...o.rot.map(n=>n*Math.PI/180),'XYZ')
export function pin(a,b,axis,point){
  const pivot=new Vector3(0,point*a.size[1]/2,0).applyEuler(orientation(a)).add(new Vector3(...a.pos))
  const local=o=>pivot.clone().sub(new Vector3(...o.pos)).applyQuaternion(
    // The pivot is in meters in each rigid body's unscaled local frame.
    new Quaternion().setFromEuler(orientation(o)).invert()
  ).toArray()
  const joint={id:crypto.randomUUID(),a:a.id,b:b.id,anchorA:local(a),anchorB:local(b)}
  if(axis==='free')return {...joint,type:'spherical'}
  const dir=new Vector3().setComponent(Number(axis),1)
  if(dir.clone().applyEuler(orientation(a)).distanceTo(dir.clone().applyEuler(orientation(b)))>.001)
    throw Error('Align both local hinge axes first or choose a free pivot.')
  return {...joint,type:'hinge',axis:dir.toArray()}
}

export function pendulum(){
  const scene={...sample('empty'),name:'Pendulum relay',systems:emptySystems()}
  const add=(name,pos,size,color,props={})=>{
    const o=make('Box',pos,{name,size,color,dynamic:false,...props})
    scene.items.push(o)
    return o
  }
  add('Striker',[-4,.39,0],[1,.78,.84],'#ff7739',{dynamic:true,mass:3,friction:.13,bounce:.12})
  const arm=add('Paddle',[-1,1.65,0],[.32,2.9,1.05],'#3767e6',{dynamic:true,mass:2})
  const bar=add('Axle',[-1,3.1,0],[.38,.38,2.35],'#263858')
  for(const side of [-1,1]){
    add('Upright',[-1,1.5,side],[.26,3,.23],'#435578')
    add('Foot',[-1,.1,side],[1.45,.2,.36],'#263858')
    add('Hub',[-1,3.1,side*1.2],[.26,.26,.26],'#ffb84e',{kind:'Cylinder',rot:[90,0,0]})
  }
  const colors=['#1267c2','#147bc5','#108dbe','#0ea5b7','#16b9ac','#45c79b','#ffbc48','#ff893d']
  colors.forEach((color,i)=>add('Domino '+(i+1),[.44+i*.56,.7,0],[.16,1.4,.84],color,
    {kind:'Domino',dynamic:true,mass:.44,friction:.72,bounce:.03}))
  scene.systems.joints.push(pin(arm,bar,'2',1))
  scene.systems.fields.push({id:crypto.randomUUID(),type:'acceleration',enabled:true,
    center:[-3.5,.55,0],size:[2.35,1.1,1.25],acceleration:[14,0,0]})
  return scene
}
