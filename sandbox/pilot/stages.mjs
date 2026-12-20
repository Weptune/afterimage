import {make,sample} from '../src/world.js'
import {parseGoal} from '../src/language.js'
import {eligible} from '../src/learned.js'

export const motion=['crossing','movingGoal','freeFlight']
export const families=['bankFirst','relayFirst','aperture','shutters','replan',...motion]
export const methods=['scene','sceneHybrid']
export const indices=Array.from({length:64},(_,i)=>300+i)
export const problem=(family,index)=>{
  const seed=81000+1000*families.indexOf(family)+index
  const twins=motion.includes(family)
  let state=twins?seed-index%2:seed
  const u=(a,b)=>{
    state=(Math.imul(state,1664525)+1013904223)>>>0
    return a+(b-a)*state/4294967296
  }
  for(let i=0;i<10;i++)u(0,1)
  const scene=sample('empty'),items=scene.items
  scene.name=family+' '+seed
  scene.gravity=u(8.6,10.4)
  const sign=u(0,1)<.5?-1:1,r=u(.225,.30),y=r+.001
  const L=u(5.5,7.1),tail=u(2.7,3.9),rail=L*u(.15,.235)
  const p={min:4,max:16,heading:0,spread:44,down:0,up:0,seconds:2,count:16}
  const ball=(name,x,z,color)=>make('Ball',[x,y,z],{name,color,size:[2*r,2*r,2*r],friction:0,bounce:.97})
  const box=(name,x,h,z,w,height,depth,color='#ef5768')=>make('Box',[x,h,z],{
    name,size:[w,height,depth],color,bounce:.04,friction:0,dynamic:false})
  const cue=ball('Cue',0,0,'#426cf4')
  const relay=ball('Relay',L,0,'#f0bb42')
  const goal=box('Goal',L+tail,.5,0,.18,1,u(.78,1.55),'#ff783d')
  items.push(cue,goal,relay)
  let prompt='Hit Goal via Relay',second=null,gate=null,reference
  const addBank=(x,d,z)=>{
    const wall=box('Blocker',x+d*.5,1,z,.18,2,2*(rail*.58-r))
    const cushion=box('Rail',x+d*.5,.75,z+sign*(rail+r+.1),.88*d,1.5,.2,'#26b5ac')
    cushion.bounce=.99
    items.push(wall,cushion)
  }
  if(family==='bankFirst'){
    addBank(0,L-2*r,0)
    reference=[10,0,sign*10*2*rail/(L-2*r)]
  }else if(family==='relayFirst'){
    const z=sign*u(.05,.36)
    relay.pos=[tail,y,z]
    goal.pos[2]=z
    addBank(tail,L,z)
    const theta=Math.atan2(sign*2*rail,L-r-.09)
    reference=[10,0,10*(z-2*r*Math.sin(theta))/(tail-2*r*Math.cos(theta))]
  }else if(family==='aperture'){
    p.seconds=3
    const t=u(.84,1.18),gap=2*r+u(.14,.42),x=(L-2*r)/2
    const apex=y+scene.gravity*t*t/8
    gate={x,lo:apex-gap/2,hi:apex+gap/2}
    items.push(box('Sill',x,gate.lo/2,0,.18,gate.lo,2*L),
      box('Lintel',x,(gate.hi+8)/2,0,.18,8-gate.hi,2*L,'#26b5ac'))
    cue.bounce=.04
    p.up=8
    reference=[(L-2*r)/t,scene.gravity*t/2,0]
  }else if(family==='shutters'){
    // Two laterally sliding blocks briefly open a path in front of the goal.
    // The gap starts away from the centerline and traverses it during flight.
    const x=L+tail*.48,speed=u(4,5),t=u(.61,1.05),gap=2*r+u(.48,.84)
    const center=-sign*(speed*t-.5*.325*scene.gravity*t*t)
    gate={x,gap}
    for(const side of [-1,1]){
      const door=box(side<0?'Left':'Right',x,.4,center+side*(4+gap/2),.34,.8,8)
      Object.assign(door,{dynamic:true,mass:30,vel:[0,0,sign*speed],friction:0})
      items.push(door)
    }
    reference=[x/t,0,0]
  }else if(family==='replan'){
    // The same cue is re-launched from its *live* position at t=2s.
    // A bumper reverses its forward velocity. The relay is across the table.
    addBank(0,L,0)
    relay.pos=[L-.5,y,-sign*u(4.7,5.5)]
    goal.pos=[L-.5,.5,relay.pos[2]-sign*tail]
    goal.size=[u(1.1,1.8),1,.18]
    items.push(box('Bumper',L,.6,0,.18,1.2,1.6,'#916de2'))
    prompt='Hit Bumper without touching Blocker'
    second={prompt:'Hit Goal via Relay',p:{...p,heading:-sign*90,spread:85}}
    reference=[L,0,sign*L*2*rail/(L-r-.09)]
  }else if(twins){
    // Both variants have identical poses and target velocity. Only the
    // lateral velocity of the moving relay switches sign.
    const floating=family==='freeFlight'
    const radius=u(.32,.56)
    scene.floor=!floating
    scene.gravity=floating?u(1,15):u(6,13)
    relay.pos[0]=u(3,4.8)
    relay.vel=[u(-.35,.35),0,(index%2?1:-1)*u(.85,1.8)]
    relay.mass=u(.75,1.25)
    relay.bounce=u(.75,.99)
    goal.pos=[relay.pos[0]+tail,radius+.001,u(-.45,.45)]
    if(family!=='crossing'){
      Object.assign(goal,{kind:floating?'Ball':'Cylinder',size:[2*radius,2*radius,2*radius],
        dynamic:true,vel:[u(-.5,.5),0,u(-.95,.95)],mass:u(.7,2.2)})
    }
    if(floating)for(const item of items)item.pos[1]=4
    p.heading=Math.round(u(-179,179))
    reference=null
  }else throw Error(family)
  // The editor restricts relay targets to fixed objects. Keep the same
  // contact predicate for the benchmark-only dynamic-target stress test.
  const goalTest=goal.dynamic?{actor:0,rules:[{kind:'hit',target:1,via:2}]}:parseGoal(prompt,scene,0)
  const supported=eligible(scene,goalTest,p.seconds)
  if(!supported&&!goal.dynamic)throw Error('Unsupported goal')
  // Center the scene for interactive viewing.
  const offset=(L+tail)/2
  for(const o of items)o.pos[0]-=offset
  if(twins){
    const angle=p.heading*Math.PI/180,c=Math.cos(angle),s=Math.sin(angle)
    const rotate=([x,y,z])=>[x*c-z*s,y,z*c+x*s]
    for(const o of items){o.pos=rotate(o.pos);o.vel=rotate(o.vel);o.rot[1]=-p.heading}
  }
  if(gate)gate.x-=offset
  return {family,seed,scene,goal:goalTest,p,prompt,second,gate,reference,supported,assets:new Map()}
}

