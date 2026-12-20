import {Euler,Matrix4} from 'three'

// Work in a gravity-aligned frame with +X pointing from launch to goal.
// Project local bounding boxes onto the new axes. The solver retains true meshes.
export function shotFrame(scene,goal){
  const actor=scene.items[goal.actor]
  const target=scene.items[goal.rules.find(r=>r.kind==='hit').target]
  const avoid=scene.items[goal.rules.find(r=>r.kind==='avoid')?.target]
  const [x,y,z]=actor.pos
  const angle=Math.atan2(target.pos[2]-z,target.pos[0]-x)
  const c=Math.cos(angle),s=Math.sin(angle),g=scene.gravity,r=actor.size[0]/2
  const turn=([u,v,w])=>[u*c+w*s,v,w*c-u*s]
  const local=([u,v,w])=>turn([u-x,v-y,w-z])
  const global=([u,v,w])=>[x+u*c-w*s,y+v,z+w*c+u*s]
  function box(o){
    if(!o)return null
    const e=new Euler(...o.rot.map(x=>x*Math.PI/180),'XYZ')
    const m=new Matrix4().makeRotationY(angle).multiply(new Matrix4().makeRotationFromEuler(e)).elements
    const size=[0,1,2].map(i=>o.size.reduce((sum,d,j)=>sum+Math.abs(m[4*j+i])*d/2,0))
    return [...local(o.pos),...size,o.bounce]
  }
  const a=box(target),b=box(avoid)
  function features(vel){
    const [vx,vy,vz]=turn(vel)
    // Unobstructed ballistic clearance is a cheap prior. It does not see bounces.
    function relative(o){
      if(!o)return [0,0,0,0,0,0,0,2,5,5,5,5]
      let min=Infinity,t0=0,dy=0,dz=0
      for(let j=0;j<=64;j++){
        const t=j/32
        const dx=Math.abs(vx*t-o[0])-o[3],h=vy*t-.5*g*t*t-o[1],w=vz*t-o[2]
        const d=Math.max(0,dx)**2+Math.max(0,Math.abs(h)-o[4])**2+Math.max(0,Math.abs(w)-o[5])**2
        if(d<min){min=d;t0=t;dy=h;dz=w}
      }
      return [...o,t0,Math.min(5,Math.sqrt(min)-r),dy,dz,Math.min(5,Math.hypot(dy,dz))]
    }
    const dst=relative(a),barrier=relative(b)
    return {input:[g,y,r,actor.friction,actor.bounce,vx,vy,vz,...dst,...barrier],
      clearance:dst[8],blocked:barrier[8]<0&&barrier[7]<dst[7]}
  }
  return {local,global,features}
}
