import R from '@dimforge/rapier3d-compat'
// Ropes, springs, motors, breakable joints, water, surfaces, magnets and triggers.
// Everything here acts through bodies (impulses, velocities, body types) and keeps
// its state in plain data. A restored snapshot therefore replays without solver
// handles, and the same rules run live, in workers and in Node.

export const effectLists=['links','water','surfaces','magnets','pushes','triggers']
// Joint loads are averaged over a fixed physical time. A rigid hit has no finite
// peak force, so a per-step reading would grow as the timestep shrinks.
export const LOAD_WINDOW=1/60
const SETTLE=.04

const clamp=(x,lo,hi)=>Math.max(lo,Math.min(hi,x))
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]]
const add=(a,b,s=1)=>[a[0]+s*b[0],a[1]+s*b[1],a[2]+s*b[2]]
const scale=(a,s)=>[a[0]*s,a[1]*s,a[2]*s]
const len=a=>Math.hypot(a[0],a[1],a[2])
const arr=v=>[v.x,v.y,v.z]
const vec=a=>({x:a[0],y:a[1],z:a[2]})
const mul=(p,q)=>[p[3]*q[0]+p[0]*q[3]+p[1]*q[2]-p[2]*q[1],p[3]*q[1]-p[0]*q[2]+p[1]*q[3]+p[2]*q[0],
  p[3]*q[2]+p[0]*q[1]-p[1]*q[0]+p[2]*q[3],p[3]*q[3]-p[0]*q[0]-p[1]*q[1]-p[2]*q[2]]
const conj=q=>[-q[0],-q[1],-q[2],q[3]]
export function turn(q,v){
  const u=[q[0],q[1],q[2]],t=scale(cross(u,v),2)
  return add(add(v,t,q[3]),cross(u,t))
}
const rotation=b=>{const q=b.rotation();return [q.x,q.y,q.z,q.w]}
const axes=[[1,0,0],[0,1,0],[0,0,1]]
function basis(n){
  const s=Math.abs(n[0])<.6?axes[0]:axes[1],t=cross(n,s),l=len(t)
  const u=scale(t,1/l)
  return [u,cross(n,u)]
}
// Rotation of `a` relative to `b` about their shared axis.
export function hingeAngle(qa,qb,axisA,axisB,refA,refB){
  const n=turn(qb,axisB),u=turn(qb,refB),v=turn(qa,refA)
  return Math.atan2(dot(n,cross(u,v)),dot(u,v))
}

export const usesOwnSolver=(j,triggers=[])=>j.breakForce!==undefined||j.breakTorque!==undefined||j.axisB!==undefined||
  triggers.some(t=>t.do.some(d=>d.action==='break'&&d.target===j.id))

// Reference frames are fixed by the authored pose, so limits are measured from it.
export function jointFrame(j,qa,qb){
  const axisA=j.axis??[0,1,0],axisB=j.axisB??axisA
  const refB=basis(axisB)[0]
  return {axisA,axisB,refB,refA:turn(conj(qa),turn(qb,refB)),rel:mul(conj(qb),qa)}
}

// Joints that never break use Rapier's own solver. The others get an inert joint,
// which only stops the two bodies colliding, and are held by the impulses below.
export function createJoint(world,j,a,b,triggers){
  const A=vec(j.anchorA),B=vec(j.anchorB),axis=j.axis&&vec(j.axis)
  const own=usesOwnSolver(j,triggers)
  let data
  if(own)data=R.JointData.generic(A,B,{x:1,y:0,z:0},0)
  else if(j.type==='hinge')data=R.JointData.revolute(A,B,axis)
  else if(j.type==='spherical')data=R.JointData.spherical(A,B)
  else if(j.type==='fixed'){
    const inverse=q=>({x:-q.x,y:-q.y,z:-q.z,w:q.w})
    data=R.JointData.fixed(A,inverse(a.rotation()),B,inverse(b.rotation()))
  }else{
    data=R.JointData.prismatic(A,B,axis)
    if(j.limits)Object.assign(data,{limitsEnabled:true,limits:[...j.limits]})
  }
  const joint=world.createImpulseJoint(data,a,b,true)
  joint.setContactsEnabled(false)
  if(!own&&j.type==='hinge'&&j.limits){
    const ref=basis(j.axis)[0],zero=hingeAngle(rotation(a),rotation(b),j.axis,j.axis,ref,ref)
    joint.setLimits(zero+j.limits[0],zero+j.limits[1])
  }
}

const num=(v,lo,hi)=>Number.isFinite(v)&&v>=lo&&v<=hi
const maybe=(v,lo,hi)=>v===undefined||num(v,lo,hi)
const point=v=>Array.isArray(v)&&v.length===3&&v.every(n=>num(n,-10000,10000))
const need=(ok,why)=>{if(!ok)throw Error(why)}
const keys=(o,allowed,label)=>{for(const k of Object.keys(o))need(allowed.includes(k),'Unknown '+label+' setting "'+k+'".')}

export function validateJoint(j,a,b){
  const range=j.type==='hinge'?Math.PI:1000
  need(j.limits===undefined||['hinge','slider'].includes(j.type)&&Array.isArray(j.limits)&&j.limits.length===2&&
    j.limits.every(v=>num(v,-range,range))&&j.limits[0]<=0&&j.limits[1]>=0&&j.limits[0]<j.limits[1],
    'Joint limits need a hinge or slider and a range [low, high] that includes the starting pose (0).')
  if(j.motor!==undefined){
    need(j.motor&&['hinge','slider'].includes(j.type),'Only hinges and sliders can have a motor.')
    keys(j.motor,['speed','maxForce','on'],'motor')
    need(num(j.motor.speed,-200,200)&&num(j.motor.maxForce,1e-6,1e6)&&(j.motor.on===undefined||typeof j.motor.on==='boolean'),
      'A motor needs a speed and a positive maximum force or torque.')
  }
  need(maybe(j.breakForce,1e-6,1e9)&&maybe(j.breakTorque,1e-6,1e9),'Break limits must be positive (N, or N·m for torque).')
}

export function validateEffects(scene,bodies){
  const s=scene.systems
  for(const l of s.links??[]){
    keys(l,['id','name','type','a','b','anchorA','anchorB','length','restLength','stiffness','damping','breakForce'],'link')
    const a=bodies.get(l.a),b=bodies.get(l.b)
    need(a&&b&&a!==b&&(a.dynamic||b.dynamic),'A rope or spring needs two different bodies, including one dynamic body.')
    need(point(l.anchorA)&&point(l.anchorB),'A rope or spring needs two local attachment points.')
    need(l.type==='rope'?num(l.length,.01,1000):l.type==='spring'&&num(l.restLength,0,1000)&&num(l.stiffness,1e-6,1e6)&&maybe(l.damping,0,1e5),
      'Expected a rope with a length, or a spring with stiffness (N/m) and rest length (m).')
    need(maybe(l.breakForce,1e-6,1e9),'Break limits must be positive (N).')
  }
  const flag=o=>o.on===undefined||typeof o.on==='boolean'
  const zone=o=>point(o.center)&&Array.isArray(o.size)&&o.size.length===3&&o.size.every(n=>num(n,1e-3,10000))
  for(const w of s.water??[]){
    keys(w,['id','name','center','size','density','drag','current','on'],'water')
    need(zone(w)&&num(w.density,1,25000)&&maybe(w.drag,0,20)&&(w.current===undefined||point(w.current)&&len(w.current)<=50)&&flag(w),
      'Water needs a box (center, size), a density in kg/m³, and may have drag and a current in m/s.')
  }
  const dressed=new Set()
  for(const f of s.surfaces??[]){
    keys(f,['id','type','part','speed','direction','launch','restitution','grip','strength','on'],'surface')
    const o=bodies.get(f.part)
    need(o&&flag(f),'A surface needs an existing part.')
    need(!dressed.has(f.part),'Give each part one kind of surface.')
    dressed.add(f.part)
    const ok={conveyor:()=>!o.dynamic&&num(f.speed,-50,50)&&point(f.direction)&&Math.abs(len(f.direction)-1)<1e-4,
      bouncy:()=>(f.launch===undefined)!==(f.restitution===undefined)&&maybe(f.launch,.05,100)&&maybe(f.restitution,0,1),
      icy:()=>num(f.grip,0,1),sticky:()=>num(f.grip,0,10)&&num(f.strength,0,1e6)}[f.type]
    need(ok?.(),'Expected a conveyor (fixed part, speed, unit direction), a bouncy surface (launch speed or restitution), or an icy or sticky one.')
  }
  for(const g of s.magnets??[]){
    keys(g,['id','name','part','center','strength','range','falloff','only','on'],'magnet')
    need((g.part===undefined?point(g.center):bodies.has(g.part)&&g.center===undefined)&&num(g.strength,-1e6,1e6)&&num(g.range,.01,1000)&&
      ['constant','linear','inverse_square'].includes(g.falloff)&&flag(g)&&(g.only===undefined||Array.isArray(g.only)&&g.only.every(id=>bodies.get(id)?.dynamic)),
      'A magnet needs a part or a center, a strength in newtons, a range in metres and a falloff.')
  }
  // A push that was measured, not named: how things speed up at a few spots on the floor plan, fading out between and
  // beyond them, and how it depends on their speed.
  for(const p of s.pushes??[]){
    keys(p,['id','name','spots','reach','turn','slow','rub','air','only','on'],'learned push')
    need(Array.isArray(p.spots)&&p.spots.length<=400&&p.spots.every(q=>Array.isArray(q)&&q.length===5&&q.every(n=>num(n,-10000,10000)))&&num(p.reach,1e-3,10000)&&maybe(p.turn,-100,100)&&maybe(p.slow,-20,100)&&maybe(p.rub,0,100)&&maybe(p.air,0,100)&&flag(p)&&(p.only===undefined||Array.isArray(p.only)&&p.only.every(id=>bodies.get(id)?.dynamic)),
      'A learned push needs spots (x, z and three accelerations each) and a reach in metres.')
  }
  const breaks=new Set([...(s.links??[]),...(s.joints??[])].map(o=>o.id)),switched=new Set([
    ...(s.joints??[]).filter(j=>j.motor),...(s.fields??[]),...(s.agents??[]),...(s.water??[]),...(s.surfaces??[]),...(s.magnets??[]),...(s.pushes??[])].map(o=>o.id))
  for(const t of s.triggers??[]){
    keys(t,['id','name','when','mode','do'],'trigger')
    const w=t.when??{}
    keys(w,['type','body','target','center','size','at'],'trigger condition')
    const who=w.body===undefined||bodies.get(w.body)?.dynamic
    need(w.type==='time'?num(w.at,0,3600):w.type==='touch'?who&&bodies.has(w.target)&&w.target!==w.body:
      w.type==='zone'?who&&zone(w):w.type==='broken'&&breaks.has(w.target),
      'A trigger waits for a touch (body, target), a zone (body, center, size), a time in seconds, or a broken joint.')
    need(['once','toggle'].includes(t.mode)&&(t.mode==='once'||['touch','zone'].includes(w.type)),'A trigger works once, or toggles on each touch or entry.')
    need(Array.isArray(t.do)&&t.do.length>0&&t.do.length<=64&&t.do.every(d=>d&&(['on','off','toggle'].includes(d.action)?switched.has(d.target):
      d.action==='break'?breaks.has(d.target):d.action==='release'&&bodies.get(d.target)?.dynamic)),
      'A trigger can switch a motor, field, mover, water, surface or magnet (on, off, toggle), break a joint or rope, or release a held part.')
  }
}

export const effectState=()=>({time:0,on:{},released:{},wet:{},lift:{},broken:{},peak:{},load:{},warm:{},fired:{},inside:{}})
const live=new WeakMap()
// Goal measurements run beside the motion and read this state each step.
export const effectsOf=rules=>rules?live.get(rules):undefined

// Notes for the 3D view, stored on the part that carries each effect.
export function drawEffects(scene){
  const s=scene.systems??{},notes=new Map(),byId=new Map(scene.items.map(o=>[o.id,o]))
  const note=(id,n)=>{if(!notes.has(id))notes.set(id,[]);notes.get(id).push(n)}
  for(const l of s.links??[])note(l.a,{k:l.type,i:l.id,p:l.anchorA,b:l.b,q:l.anchorB,l:l.length??l.restLength})
  const first=scene.items.find(o=>!o.dynamic)??scene.items[0]
  if(first)for(const w of s.water??[])if(w.on!==false)note(first.id,{k:'water',c:w.center,s:w.size,v:w.current})
  for(const t of s.triggers??[]){
    if(t.when.type==='touch'&&byId.has(t.when.target))note(t.when.target,{k:'button',s:byId.get(t.when.target).size})
    if(first&&t.when.type==='zone')note(first.id,{k:'zone',c:t.when.center,s:t.when.size})
  }
  for(const f of s.surfaces??[])if(f.on!==false&&byId.has(f.part))note(f.part,{k:f.type,s:byId.get(f.part).size,d:f.direction&&scale(f.direction,Math.sign(f.speed)||1)})
  if(first)for(const g of s.magnets??[])if(g.on!==false)note(g.part??first.id,{k:'magnet',c:g.center,r:Math.min(g.range,3),push:g.strength<0})
  if(first)for(const p of s.pushes??[])if(p.on!==false)note(first.id,{k:'push',l:p.spots.map(q=>q.map(v=>Number(v.toFixed(3)))),r:p.reach})
  for(const o of byId.values()){
    if(o.detail!==undefined&&!o.detail.startsWith('fx:'))continue
    if(notes.has(o.id))o.detail='fx:'+JSON.stringify(notes.get(o.id))
    else delete o.detail
  }
}

// Writes what has happened so far into a scene whose poses are being kept as a new
// start: broken ropes are gone, used triggers are spent, switches stay as they are.
export function keepEffects(scene,state){
  const s=scene.systems
  if(!s||!state)return
  const whole=o=>state.broken[o.id]===undefined
  s.joints=s.joints.filter(whole)
  if(s.links)s.links=s.links.filter(whole)
  for(const j of s.joints)if(j.motor&&state.on[j.id]!==undefined)j.motor.on=state.on[j.id]
  for(const o of [...s.fields,...s.agents])if(state.on[o.id]!==undefined)o.enabled=state.on[o.id]
  for(const o of [...(s.water??[]),...(s.surfaces??[]),...(s.magnets??[]),...(s.pushes??[])])if(state.on[o.id]!==undefined)o.on=state.on[o.id]
  if(s.triggers){
    const left=new Set([...s.joints,...(s.links??[])].map(o=>o.id))
    s.triggers=s.triggers.filter(t=>!(t.mode==='once'&&state.fired[t.id])&&!(t.when.type==='broken'&&!left.has(t.when.target)))
      .map(t=>({...t,when:t.when.type==='time'?{...t.when,at:Math.max(0,t.when.at-state.time)}:t.when,do:t.do.filter(d=>d.action!=='break'||left.has(d.target))}))
      .filter(t=>t.do.length)
  }
  drawEffects(scene)
}

// What-if edits for the effects in a world, in the shape the comparison panel uses.
export function effectInterventions(world){
  const list=[],s=world.systems??{},names=new Map(world.items.map(o=>[o.id,o.name]))
  const offer=(id,label,summary,edit)=>list.push({id,label,summary,apply(w){
    const done=edit(w.systems??{},w)
    if(w.systems)drawEffects(w)
    return {ok:true,noOp:!done,summary:done?summary:'No-op: nothing left to change',effective:{changed:done}}
  }})
  const plural=(n,word)=>n+' '+word+(n===1?'':'s')
  if(s.links?.length){
    const n=s.links.length
    offer('cut-links',n===1?'Cut '+(s.links[0].name??'the '+s.links[0].type):'Cut every rope and spring','Removes '+plural(n,'rope or spring'),t=>{
      const count=t.links?.length??0
      delete t.links
      return count
    })
  }
  const motors=(s.joints??[]).filter(j=>j.motor&&j.motor.on!==false)
  if(motors.length)offer('stop-motors','Switch off '+(motors.length===1?'the motor on '+names.get(motors[0].a):'every motor'),'Switches off '+plural(motors.length,'motor'),t=>{
    const on=(t.joints??[]).filter(j=>j.motor&&j.motor.on!==false)
    for(const j of on)j.motor.on=false
    return on.length
  })
  const weak=[...(s.links??[]),...(s.joints??[])].filter(j=>j.breakForce!==undefined||j.breakTorque!==undefined)
  if(weak.length){
    const each=(t,f)=>{let n=0;for(const j of [...(t.links??[]),...(t.joints??[])])if(j.breakForce!==undefined||j.breakTorque!==undefined){f(j);n++}return n}
    offer('unbreakable','Make '+(weak.length===1?'the joint':'every joint')+' unbreakable','Removes '+plural(weak.length,'break limit'),
      t=>each(t,j=>{delete j.breakForce;delete j.breakTorque}))
    offer('half-strength','Halve the strength of '+(weak.length===1?'the joint':'every joint'),'Halves '+plural(weak.length,'break limit'),
      t=>each(t,j=>{if(j.breakForce)j.breakForce/=2;if(j.breakTorque)j.breakTorque/=2}))
  }
  if(s.water?.length){
    offer('drain-water','Drain the water','Removes '+plural(s.water.length,'water volume'),t=>{const n=t.water?.length??0;delete t.water;return n})
    offer('salt-water','Make the water 20% denser',s.water.map(w=>w.density+' to '+Math.round(w.density*1.2)+' kg/m³').join(', '),t=>{
      for(const w of t.water??[])w.density=Math.round(w.density*1.2)
      return t.water?.length??0
    })
  }
  const belts=(s.surfaces??[]).filter(f=>f.type==='conveyor'&&f.on!==false)
  if(belts.length){
    const each=(t,f)=>{const rows=(t.surfaces??[]).filter(x=>x.type==='conveyor'&&x.on!==false);rows.forEach(f);return rows.length}
    offer('stop-belts','Stop '+(belts.length===1?'the conveyor belt':'every conveyor belt'),'Stops '+plural(belts.length,'belt'),t=>each(t,f=>{f.on=false}))
    offer('reverse-belts','Reverse '+(belts.length===1?'the conveyor belt':'every conveyor belt'),'Reverses '+plural(belts.length,'belt'),t=>each(t,f=>{f.speed*=-1}))
  }
  const others=(s.surfaces??[]).filter(f=>f.type!=='conveyor'&&f.on!==false)
  if(others.length)offer('plain-surfaces','Make every special surface ordinary','Clears '+plural(others.length,'bouncy, icy or sticky surface'),t=>{
    const n=(t.surfaces??[]).filter(f=>f.type!=='conveyor').length
    if(n)t.surfaces=t.surfaces.filter(f=>f.type==='conveyor')
    return n
  })
  if(s.magnets?.some(g=>g.on!==false)){
    offer('magnets-off','Switch off '+(s.magnets.length===1?'the magnet':'every magnet'),'Switches off '+plural(s.magnets.length,'magnet'),t=>{
      const on=(t.magnets??[]).filter(g=>g.on!==false)
      for(const g of on)g.on=false
      return on.length
    })
    offer('magnets-flip','Swap pull and push','Reverses '+plural(s.magnets.length,'magnet'),t=>{for(const g of t.magnets??[])g.strength*=-1;return t.magnets?.length??0})
  }
  if(s.triggers?.length){
    offer('triggers-off','Disconnect '+(s.triggers.length===1?'the trigger':'every trigger'),'Removes '+plural(s.triggers.length,'trigger'),(t,w)=>{
      const n=t.triggers?.length??0
      // Joints only a trigger could break, and parts only a trigger could free, now stay put.
      for(const g of t.triggers??[])for(const d of g.do)if(d.action==='release'){const o=w.items.find(x=>x.id===d.target);if(o)o.dynamic=false}
      delete t.triggers
      return n
    })
  }
  return list
}

// Exact volume below a level surface, for each solid shape in its own frame.
function solid(item){
  const [x,y,z]=item.size.map(v=>v/2)
  if(item.kind==='Ball')return {ball:x,volume:4/3*Math.PI*x**3}
  let points=[],faces=[]
  const quad=(a,b,c,d)=>faces.push([a,b,c],[a,c,d])
  if(item.kind==='Cylinder'||item.kind==='Cone'){
    // A 24-sided prism, widened so that its volume equals the round shape's.
    const n=24,r=x*Math.sqrt(2*Math.PI/n/Math.sin(2*Math.PI/n)),cone=item.kind==='Cone'
    for(let i=0;i<n;i++){
      const a=i/n*2*Math.PI,c=Math.cos(a)*r,d=Math.sin(a)*r
      points.push([c,-y,d],cone?[0,y,0]:[c,y,d])
    }
    points.push([0,-y,0],[0,y,0])
    for(let i=0;i<n;i++){
      const a=2*i,b=2*((i+1)%n)
      faces.push([a,b,2*n])
      if(cone)faces.push([a,a+1,b])
      else{quad(a,a+1,b+1,b);faces.push([a+1,2*n+1,b+1])}
    }
  }else if(item.kind==='Ramp'){
    for(const d of [-z,z])points.push([-x,-y,d],[-x,y,d],[x,-y,d])
    faces=[[0,1,2],[3,5,4]]
    quad(0,2,5,3);quad(0,3,4,1);quad(1,4,5,2)
  }else{
    for(let i=0;i<8;i++)points.push([i&1?x:-x,i&2?y:-y,i&4?z:-z])
    quad(0,2,3,1);quad(4,5,7,6);quad(0,1,5,4);quad(2,6,7,3);quad(0,4,6,2);quad(1,3,7,5)
  }
  const flat=faces.map(f=>f.map(i=>points[i]))
  const six=f=>dot(f[0],cross(f[1],f[2]))
  return {faces:flat.map(f=>six(f)<0?[f[0],f[2],f[1]]:f),volume:flat.reduce((v,f)=>v+Math.abs(six(f)),0)/6}
}
// Volume and centre of the part of a solid below height `level`.
export function submerged(shape,pos,q,level){
  if(shape.ball){
    const r=shape.ball,h=clamp(level-pos[1]+r,0,2*r)
    if(!h)return {volume:0,centre:pos}
    const v=Math.PI*h*h*(3*r-h)/3,down=3*(2*r-h)**2/(4*(3*r-h))
    return {volume:v,centre:[pos[0],pos[1]-down,pos[2]]}
  }
  // Signed tetrahedra from a point on the surface: the flat cut adds nothing.
  const apex=[pos[0],level,pos[2]]
  let volume=0,sum=[0,0,0]
  const tetra=(a,b,c)=>{
    const u=sub(a,apex),v=sub(b,apex),w=sub(c,apex),d=dot(u,cross(v,w))/6
    volume+=d
    sum=add(sum,add(add(u,v),w),d/4)
  }
  for(const face of shape.faces){
    const p=face.map(v=>add(pos,turn(q,v))),keep=[]
    for(let i=0;i<3;i++){
      const a=p[i],b=p[(i+1)%3],da=level-a[1],db=level-b[1]
      if(da>=0)keep.push(a)
      if(da>0&&db<0||da<0&&db>0)keep.push(add(a,sub(b,a),da/(da-db)))
    }
    for(let i=2;i<keep.length;i++)tetra(keep[0],keep[i-1],keep[i])
  }
  if(volume<=1e-12)return {volume:0,centre:pos}
  return {volume,centre:add(apex,sum,1/volume)}
}

export function compileEffects(scene,index){
  const s=scene.systems
  if(!s)return null
  const triggers=s.triggers??[]
  const joints=(s.joints??[]).filter(j=>j.motor||usesOwnSolver(j,triggers))
  if(!joints.length&&!effectLists.some(k=>s[k]?.length))return null
  const rad=Math.PI/180,quat=rot=>{
    const [x,y,z]=rot.map(v=>v*rad/2),c=[Math.cos(x),Math.cos(y),Math.cos(z)],n=[Math.sin(x),Math.sin(y),Math.sin(z)]
    return [n[0]*c[1]*c[2]+c[0]*n[1]*n[2],c[0]*n[1]*c[2]-n[0]*c[1]*n[2],c[0]*c[1]*n[2]+n[0]*n[1]*c[2],c[0]*c[1]*c[2]-n[0]*n[1]*n[2]]
  }
  const items=new Map(scene.items.map(o=>[o.id,o]))
  return structuredClone({
    joints:joints.map(j=>({...j,own:usesOwnSolver(j,triggers),a:index.get(j.a),b:index.get(j.b),
      ...jointFrame(j,quat(items.get(j.a).rot),quat(items.get(j.b).rot))})),
    surfaces:(s.surfaces??[]).map(f=>{
      const o=items.get(f.part)
      const direction=f.type==='conveyor'?turn(quat(o.rot),f.direction):undefined
      return {...f,part:index.get(f.part),pos:o.pos,friction:o.friction,bounce:o.bounce,...(direction?{velocity:scale(direction,f.speed)}:{})}
    }),
    triggers:triggers.map(t=>({...t,when:{...t.when,...(t.when.body===undefined?{}:{body:index.get(t.when.body)}),...(t.when.type==='touch'?{target:index.get(t.when.target)}:{})},
      do:t.do.map(d=>d.action==='release'?{...d,body:index.get(d.target)}:d)})),
    magnets:(s.magnets??[]).map(m=>({...m,part:m.part===undefined?null:index.get(m.part),only:m.only?.map(id=>index.get(id))})),
    links:(s.links??[]).map(l=>({...l,a:index.get(l.a),b:index.get(l.b)})),
    water:s.water??[],
    pushes:(s.pushes??[]).map(p=>p.only?{...p,only:p.only.map(id=>index.get(id))}:p),
    bodies:scene.items.map(o=>({kind:o.kind,size:o.size,dynamic:o.dynamic})),
  })
}

export function bindEffects(rules,bodies,gravity){
  const fx=rules.effects
  const state=effectState()
  const offset=rules.start?.time??0
  if(rules.start)Object.assign(state,structuredClone(rules.start))
  const items=[...fx.links,...fx.joints]
  const used=[...new Set(items.flatMap(l=>[l.a,l.b]))]
  const cache=new Map()
  const start=(o,on)=>{state.on[o.id]??=on!==false}
  for(const o of fx.joints)start(o,o.motor?.on)
  for(const o of [...rules.fields,...rules.agents])start(o,o.enabled)
  const held=[...new Set(fx.triggers.flatMap(t=>t.do.flatMap(d=>d.action==='release'?[d.body]:[])))]
  for(const o of [...fx.water,...fx.surfaces,...fx.magnets,...fx.pushes])start(o,o.on)
  const shell=i=>bodies[i].collider(0)
  const moving=fx.bodies.flatMap((o,i)=>o.dynamic?[i]:[])
  const shapes=fx.water.length?fx.bodies.map(o=>o.dynamic?solid(o):null):[]

  // Steady forces go in as Rapier forces, which act through both of its substeps.
  // As one impulse they would press a body to a wall for only half of each step.
  // They are cleared every step, so none leaks into a rewind or a branch.
  const steady=new Map(),pushes=fx.water.length||fx.surfaces.length||fx.magnets.length||fx.pushes.length
  function press(i,force,torque){
    const e=steady.get(i)??{f:[0,0,0],t:[0,0,0]}
    e.f=add(e.f,force)
    bodies[i].addForce(vec(force),true)
    if(torque){e.t=add(e.t,torque);bodies[i].addTorque(vec(torque),true)}
    steady.set(i,e)
  }
  function release(){
    steady.clear()
    for(const i of moving){bodies[i].resetForces(false);bodies[i].resetTorques(false)}
  }

  function body(i){
    const b=bodies[i],q=rotation(b),free=b.isDynamic()
    const c={b,q,free,com:arr(b.worldCom()),pos:arr(b.translation()),v:arr(b.linvel()),w:arr(b.angvel()),im:0,
      push:[0,0,0],spin:[0,0,0]}
    if(free){
      c.im=1/b.mass()
      const p=b.principalInertia(),f=b.principalInertiaLocalFrame(),r=mul(q,[f.x,f.y,f.z,f.w])
      c.frame=axes.map(a=>turn(r,a))
      c.ii=[1/p.x,1/p.y,1/p.z]
    }
    return c
  }
  const invert=(c,t)=>{
    if(!c.free)return [0,0,0]
    let out=[0,0,0]
    for(let k=0;k<3;k++)out=add(out,c.frame[k],c.ii[k]*dot(c.frame[k],t))
    return out
  }
  const at=(c,local)=>add(c.pos,turn(c.q,local))

  // One scalar constraint on b relative to a, along a direction or about an axis.
  function row(a,b,n,ra,rb,bias,lo,hi,soft=0,angular=false){
    const ja=angular?n:cross(ra,n),jb=angular?n:cross(rb,n)
    const ia=invert(a,ja),ib=invert(b,jb)
    const k=(angular?0:a.im+b.im)+dot(ja,ia)+dot(jb,ib)
    return {a,b,n,ja,jb,ia,ib,bias,lo,hi,soft,angular,k:k+soft,l:0}
  }
  function change(r,dl){
    r.l+=dl
    const {a,b,n,ia,ib}=r
    if(!r.angular){
      const p=dl*a.im,q=dl*b.im
      a.v[0]-=n[0]*p;a.v[1]-=n[1]*p;a.v[2]-=n[2]*p
      b.v[0]+=n[0]*q;b.v[1]+=n[1]*q;b.v[2]+=n[2]*q
    }
    a.w[0]-=ia[0]*dl;a.w[1]-=ia[1]*dl;a.w[2]-=ia[2]*dl
    b.w[0]+=ib[0]*dl;b.w[1]+=ib[1]*dl;b.w[2]+=ib[2]*dl
  }
  function speed(r){
    const {n,ja,jb}=r,v=r.a.v,w=r.a.w,x=r.b.v,y=r.b.w
    const turning=jb[0]*y[0]+jb[1]*y[1]+jb[2]*y[2]-ja[0]*w[0]-ja[1]*w[1]-ja[2]*w[2]
    return r.angular?turning:turning+n[0]*(x[0]-v[0])+n[1]*(x[1]-v[1])+n[2]*(x[2]-v[2])
  }

  function linkRows(l,dt,push){
    const a=cache.get(l.a),b=cache.get(l.b),pa=at(a,l.anchorA),pb=at(b,l.anchorB)
    const d=sub(pb,pa),size=len(d)
    if(size<1e-6)return []
    const n=scale(d,1/size),ra=sub(pa,a.com),rb=sub(pb,b.com)
    if(l.type==='rope'){
      const c=size-l.length
      return [row(a,b,n,ra,rb,c>0?push*c:c/dt,-Infinity,0)]
    }
    const c=size-l.restLength,k=l.stiffness,rate=l.damping??0
    const r=row(a,b,n,ra,rb,0,-Infinity,Infinity)
    if(k*r.k*dt*dt>.25){
      // Too stiff to follow each oscillation. Solve it implicitly, which stays stable.
      const g=1/(dt*(rate+dt*k))
      Object.assign(r,{soft:g,bias:c*dt*k*g,k:r.k+g})
      return [r]
    }
    change(r,-k*c*dt)
    r.given=r.l
    r.l=0
    if(rate>0){const g=1/(dt*rate);r.soft=g;r.k+=g}
    else r.idle=true
    return [r]
  }
  function jointRows(j,dt,push){
    const a=cache.get(j.a),b=cache.get(j.b),pa=at(a,j.anchorA),pb=at(b,j.anchorB)
    const gap=sub(pb,pa),rb=sub(pb,b.com),out=[],inf=Infinity
    const n=turn(b.q,j.axisB)
    if(j.type==='slider'){
      const ra=sub(pb,a.com)
      for(const t of basis(n))out.push(row(a,b,t,ra,rb,push*dot(gap,t),-inf,inf))
    }else for(const t of axes)out.push(row(a,b,t,sub(pa,a.com),rb,push*dot(gap,t),-inf,inf))
    if(j.type==='fixed'||j.type==='slider'){
      const e=mul(b.q,conj(mul(a.q,conj(j.rel)))),s=e[3]<0?-2:2
      for(const [k,t] of axes.entries())out.push(row(a,b,t,null,null,push*s*e[k],-inf,inf,0,true))
    }else if(j.type==='hinge'){
      const e=cross(turn(a.q,j.axisA),n)
      for(const t of basis(n))out.push(row(a,b,t,null,null,push*dot(e,t),-inf,inf,0,true))
    }
    const hinge=j.type==='hinge'
    if(!hinge&&j.type!=='slider')return out
    const free=(bias,lo,hi)=>hinge?row(a,b,n,null,null,bias,lo,hi,0,true):row(a,b,n,sub(pb,a.com),rb,bias,lo,hi)
    if(j.limits){
      const x=hinge?hingeAngle(a.q,b.q,j.axisA,j.axisB,j.refA,j.refB):-dot(gap,n)
      const near=c=>c>0?push*c:c/dt
      out.push(free(near(x-j.limits[1])*-1,0,inf),free(near(j.limits[0]-x),-inf,0))
    }
    if(j.motor&&state.on[j.id])out.push(Object.assign(free(j.motor.speed,-j.motor.maxForce*dt,j.motor.maxForce*dt),{motor:true}))
    return out
  }

  function solve(dt){
    cache.clear()
    for(const i of used){
      const c=body(i)
      if(c.free){
        c.v[1]-=gravity*dt
        const e=steady.get(i)
        if(e){c.v=add(c.v,e.f,c.im*dt);c.w=add(c.w,invert(c,e.t),dt)}
      }
      cache.set(i,c)
    }
    const push=(1-Math.exp(-dt/SETTLE))/dt
    const groups=[]
    for(const o of items){
      if(state.broken[o.id]!==undefined)continue
      const rows=o.own===undefined?linkRows(o,dt,push):jointRows(o,dt,push)
      const warm=state.warm[o.id]
      if(warm?.length===rows.length)rows.forEach((r,k)=>{
        if(!r.idle&&!r.given)change(r,clamp(warm[k]*dt,r.lo,r.hi))
      })
      groups.push({o,rows})
    }
    const rows=groups.flatMap(g=>g.rows).filter(r=>!r.idle&&r.k>0)
    if(rows.length>0)for(let pass=0;pass<40;pass++){
      let most=0
      for(const r of rows){
        const next=clamp(r.l-(speed(r)+r.bias+r.soft*r.l)/r.k,r.lo,r.hi),dl=next-r.l
        change(r,dl)
        most=Math.max(most,Math.abs(dl*r.k))
      }
      if(most<1e-6)break
    }
    for(const {o,rows} of groups){
      state.warm[o.id]=rows.map(r=>r.l/dt)
      for(const r of rows)if(r.given)r.l+=r.given
      let share=1
      if(o.breakForce!==undefined||o.breakTorque!==undefined){
        // A joint can only pass on the load it survives. The rest stays with the bodies.
        const F=[0,0,0],T=[0,0,0]
        for(const r of rows)if(!r.motor){const to=r.angular?T:F;for(let k=0;k<3;k++)to[k]+=r.n[k]*r.l}
        const recent=(state.load[o.id]??[]).filter(e=>e[0]>state.time-LOAD_WINDOW+dt*.5)
        const f0=[0,0,0],t0=[0,0,0]
        for(const e of recent)for(let k=0;k<3;k++){f0[k]+=e[1+k];t0[k]+=e[4+k]}
        const over=(base,extra,limit)=>{
          const total=len(add(base,extra))/LOAD_WINDOW
          if(limit===undefined||total<=limit)return [total,1]
          // Fraction of this step's impulse that reaches the limit.
          let lo=0,hi=1
          for(let k=0;k<40;k++){const m=(lo+hi)/2;if(len(add(base,extra,m))/LOAD_WINDOW>limit)hi=m;else lo=m}
          return [total,lo]
        }
        const [force,fs]=over(f0,F,o.breakForce),[torque,ts]=over(t0,T,o.breakTorque)
        share=Math.min(fs,ts)
        const ratio=Math.max(o.breakForce?force/o.breakForce:0,o.breakTorque?torque/o.breakTorque:0)
        state.peak[o.id]=Math.max(state.peak[o.id]??0,ratio)
        recent.push([state.time,...F,...T])
        state.load[o.id]=recent
        if(share<1)state.broken[o.id]=state.time+dt
      }
      for(const r of rows){
        const l=r.l*share
        if(!r.angular){r.a.push=add(r.a.push,r.n,-l);r.b.push=add(r.b.push,r.n,l)}
        r.a.spin=add(r.a.spin,r.ja,-l)
        r.b.spin=add(r.b.spin,r.jb,l)
      }
    }
    for(const c of cache.values())if(c.free){
      c.b.applyImpulse(vec(c.push),true)
      c.b.applyTorqueImpulse(vec(c.spin),true)
    }
  }

  // Buoyancy equals the weight of the water a body displaces. Drag follows
  // half * density * Cd * area * speed², taken implicitly so that it can only slow.
  function float(i,dt){
    const b=bodies[i],shape=shapes[i],[sx,sy,sz]=fx.bodies[i].size
    let wet=0,lift=0
    for(const w of fx.water){
      if(!state.on[w.id])continue
      const lo=w.center.map((c,k)=>c-w.size[k]/2),hi=w.center.map((c,k)=>c+w.size[k]/2)
      const pos=arr(b.translation()),radius=Math.hypot(sx,sy,sz)/2
      if(pos.some((p,k)=>p+radius<lo[k]||p-radius>hi[k]))continue
      const q=rotation(b),under=submerged(shape,pos,q,hi[1])
      if(!under.volume)continue
      const at=axes.map(a=>turn(q,a))
      const reach=k=>shape.ball??(Math.abs(at[0][k])*sx+Math.abs(at[1][k])*sy+Math.abs(at[2][k])*sz)/2
      // At a side or the bottom of the box only the overlapping share counts.
      let share=1
      for(const k of [0,1,2]){
        const r=reach(k),top=k===1?Math.min(hi[1],pos[1]+r):pos[k]+r,low=pos[k]-r
        share*=clamp((Math.min(top,hi[k])-Math.max(low,lo[k]))/Math.max(1e-9,top-low),0,1)
      }
      if(!share)continue
      const part=under.volume/shape.volume*share,m=b.mass()
      const up=w.density*under.volume*share*gravity
      wet=Math.max(wet,part)
      lift+=up/(m*(gravity||1))
      const arm=sub(under.centre,arr(b.worldCom()))
      press(i,[0,up,0],cross(arm,[0,up,0]))
      // Rapier adds forces and gravity inside its step, so include them before damping.
      const rel=sub(add(add(arr(b.linvel()),[0,-gravity*dt,0]),steady.get(i).f,dt/m),w.current??[0,0,0]),v=len(rel),drag=w.drag??1
      if(drag&&v>1e-9){
        const dir=scale(rel,1/v)
        const area=shape.ball?Math.PI*shape.ball**2:
          Math.abs(dot(dir,at[0]))*sy*sz+Math.abs(dot(dir,at[1]))*sx*sz+Math.abs(dot(dir,at[2]))*sx*sy
        const rate=.5*w.density*(shape.ball?.47:1.05)*drag*area*part*v/m
        const slow=scale(rel,(2/(1+Math.sqrt(1+4*rate*dt))-1)*m)
        // A body bobbing at the surface also loses energy to waves, which are not drawn.
        const waves=4*Math.max(0,part*(1-part))*drag*Math.sqrt(w.density*sx*sz*gravity/m)*.25
        slow[1]-=rel[1]*m*(1-1/(1+waves*dt))
        b.applyImpulse(vec(slow),true)
      }
      const spin=arr(b.angvel()),rate=drag*part*w.density*shape.volume/m*(.8+.6*len(spin))
      const keep=1/(1+rate*dt)
      b.setAngvel(vec(scale(spin,keep)),true)
    }
    state.wet[i]=wet
    state.lift[i]=lift
  }

  // Belts are bodies that move at belt speed inside a step and are put back before
  // the next one. Rapier's own friction then carries whatever rests on them.
  function dress(){
    const rule=R.CoefficientCombineRule,{Fixed,Dynamic}=R.RigidBodyType
    for(const i of held){
      const kind=state.released[i]?Dynamic:Fixed
      if(bodies[i].bodyType()===kind)continue
      bodies[i].setBodyType(kind,true)
      // Rapier 0.12 leaves a freed body out of its active list until it is woken again.
      if(kind===Dynamic){bodies[i].sleep();bodies[i].wakeUp()}
    }
    for(const f of fx.surfaces){
      const b=bodies[f.part],c=shell(f.part),on=state.on[f.id]
      if(f.type==='conveyor'){
        const kind=R.RigidBodyType.KinematicVelocityBased
        if(b.bodyType()!==kind)b.setBodyType(kind,true)
      }else if(f.type==='bouncy'){
        c.setRestitution(on?f.restitution??0:f.bounce)
        c.setRestitutionCombineRule(!on?rule.Average:f.restitution===undefined?rule.Min:rule.Max)
      }else if(f.type==='icy'||f.type==='sticky'){
        c.setFriction(on?f.grip:f.friction)
        c.setFrictionCombineRule(!on?rule.Average:f.type==='icy'?rule.Min:rule.Max)
      }
    }
  }
  // Direction from a part to a body that rests on it or has just hit it. With `dt`,
  // also one that will hit it in this step and may have bounced off by the next.
  function contact(part,i,margin,dt=0){
    const a=bodies[part],b=bodies[i],v=sub(arr(b.linvel()),arr(a.linvel()))
    const [x,y,z]=fx.bodies[part].size,[u,w,t]=fx.bodies[i].size
    const d=sub(arr(b.translation()),arr(a.translation()))
    if(len(d)>Math.hypot(x,y,z)/2+Math.hypot(u,w,t)/2+margin+len(v)*dt)return null
    const c=shell(part).contactCollider(shell(i),margin+len(v)*dt)
    if(!c)return null
    const n=arr(c.normal1),closing=-dot(v,n)
    return c.distance<=margin||c.distance<=closing*dt?{n,closing,gap:c.distance}:null
  }
  function surfaces(dt){
    for(const f of fx.surfaces){
      const on=state.on[f.id]
      if(f.type==='conveyor'){
        bodies[f.part].setTranslation(vec(f.pos),true)
        bodies[f.part].setLinvel(vec(on?f.velocity:[0,0,0]),true)
        continue
      }
      if(!on||f.launch===undefined&&f.type!=='sticky')continue
      for(const i of moving){
        const b=bodies[i]
        if(i===f.part||!b.isDynamic())continue
        const c=contact(f.part,i,f.type==='sticky'?.004:.0004)
        if(!c)continue
        const m=b.mass()
        if(f.type==='sticky')press(i,scale(c.n,-f.strength))
        // The pad stops what lands on it, then throws it off at a set speed.
        else if(c.closing>=-.05)b.applyImpulse(vec(scale(c.n,m*(f.launch+c.closing))),true)
      }
    }
  }
  function pull(dt){
    for(const g of fx.magnets){
      if(!state.on[g.id])continue
      const source=g.part===null?null:bodies[g.part]
      const from=source?arr(source.worldCom()):g.center,back=[0,0,0]
      for(const i of g.only??moving){
        const b=bodies[i]
        if(i===g.part||!b.isDynamic())continue
        const d=sub(from,arr(b.worldCom())),r=len(d)
        if(r>g.range||r<1e-6)continue
        // Strength is the force at 1 m for inverse square, and at the centre otherwise.
        // Inside 25 cm the force fades to zero, since a point pull has no direction there.
        const core=Math.min(1,r/.25),size=g.falloff==='inverse_square'?g.strength/Math.max(r,.25)**2*core:
          g.falloff==='linear'?g.strength*(1-r/g.range)*core:g.strength*core
        const push=scale(d,size/r)
        press(i,push)
        for(let k=0;k<3;k++)back[k]-=push[k]
      }
      if(source?.isDynamic())press(g.part,back)
    }
  }
  function carry(dt){
    for(const p of fx.pushes){
      if(!state.on[p.id])continue
      const wide=2*p.reach*p.reach
      for(const i of p.only??moving){
        const b=bodies[i]
        if(!b.isDynamic())continue
        const {x,z}=b.translation(),v=b.linvel(),m=b.mass(),a=[-(p.turn??0)*v.z-(p.slow??0)*v.x,-(p.slow??0)*v.y,(p.turn??0)*v.x-(p.slow??0)*v.z]
        // Against the air: with the square of the speed.
        if(p.air){const f=Math.hypot(v.x,v.y,v.z),k=Math.min(p.air*f,.5/dt);a[0]-=k*v.x;a[1]-=k*v.y;a[2]-=k*v.z}
        // Dry friction: always as strong, against the way it moves, and never enough to turn it round.
        if(p.rub){const f=Math.hypot(v.x,v.y,v.z),k=Math.min(p.rub,.5*f/dt)/Math.max(f,1e-9);a[0]-=k*v.x;a[1]-=k*v.y;a[2]-=k*v.z}
        for(const [sx,sz,ax,ay,az] of p.spots){
          const d=((x-sx)**2+(z-sz)**2)/wide
          if(d>12)continue
          const w=Math.exp(-d)
          a[0]+=w*ax;a[1]+=w*ay;a[2]+=w*az
        }
        press(i,scale(a,m))
      }
    }
  }
  // Every trigger reads the same state before anything changes, so their order in the
  // file never matters. If two disagree in one step, off wins over on.
  function fire(dt){
    const due=[]
    for(const t of fx.triggers){
      const w=t.when,done=state.fired[t.id]
      if(t.mode==='once'&&done)continue
      let hit
      if(w.type==='time')hit=state.time>=w.at-dt/2
      else if(w.type==='broken')hit=state.broken[w.target]!==undefined
      else hit=(w.body===undefined?moving:[w.body]).some(i=>{
        if(w.type==='touch')return i!==w.target&&contact(w.target,i,.002,dt)!==null
        const p=arr(bodies[i].translation())
        return p.every((v,k)=>Math.abs(v-w.center[k])<=w.size[k]/2)
      })
      const before=state.inside[t.id]
      state.inside[t.id]=hit
      if(hit&&!before)due.push(t)
    }
    if(!due.length)return
    const votes=new Map()
    for(const t of due){
      state.fired[t.id]={at:state.fired[t.id]?.at??state.time,count:(state.fired[t.id]?.count??0)+1}
      for(const d of t.do){
        if(d.action==='release')state.released[d.body]=true
        else if(d.action==='break')state.broken[d.target]??=state.time
        else{const v=votes.get(d.target)??{on:0,off:0,toggle:0};v[d.action]++;votes.set(d.target,v)}
      }
    }
    for(const [id,v] of votes)state.on[id]=v.off?false:v.on?true:v.toggle%2?!state.on[id]:state.on[id]
    dress()
  }
  dress()

  live.set(rules,state)
  return {
    state,
    begin(dt,time){state.time=time+offset;if(fx.triggers.length)fire(dt)},
    act(dt){
      if(pushes)release()
      if(fx.surfaces.length)surfaces(dt)
      if(fx.magnets.length)pull(dt)
      if(fx.pushes.length)carry(dt)
      if(fx.water.length)for(const i of moving)if(bodies[i].isDynamic())float(i,dt)
      if(items.length)solve(dt)
      state.time+=dt
    },
    capture:()=>structuredClone(state),
    restore(s){
      for(const k of Object.keys(state))delete state[k]
      Object.assign(state,structuredClone(s))
      dress()
    },
    // Puts belts back where they are drawn.
    rest(){for(const f of fx.surfaces)if(f.type==='conveyor')bodies[f.part].setTranslation(vec(f.pos),false)},
  }
}
