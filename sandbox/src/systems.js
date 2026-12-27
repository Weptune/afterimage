import { unlink } from './context.js'
import { syncLiveApertures } from './apertures.js'
import { effectLists,validateEffects,validateJoint,compileEffects,bindEffects,drawEffects } from './effects.js'
// Data only. All references are stable body ids, never render nodes or solver handles.
const vector=v=>Array.isArray(v)&&v.length===3&&v.every(n=>Number.isFinite(n)&&Math.abs(n)<=10000)
const axis=v=>vector(v)&&Math.abs(Math.hypot(...v)-1)<1e-5
const lists=['joints','fields','agents']
export const emptySystems=()=>({joints:[],fields:[],agents:[]})
export const extended=scene=>scene.systems!==undefined||scene.items.some(o=>o.spin!==undefined)

export function validateSystems(scene){
  const bodies=new Map(scene.items.map(o=>[o.id,o]))
  for(const o of scene.items){
    if(o.spin!==undefined&&!vector(o.spin))throw Error('Expected three finite angular velocities in rad/s.')
  }
  const s=scene.systems
  if(s===undefined)return
  const present=[...lists,...effectLists.filter(k=>s?.[k]!==undefined)]
  if(!s||Object.keys(s).some(k=>!present.includes(k))||
    present.some(k=>!Array.isArray(s[k])||s[k].length>(k==='fields'?32:1500)))
    throw Error('Unknown or invalid world systems. Check joints, fields and agents.')
  const ids=new Set()
  for(const k of present)for(const rule of s[k]){
    if(!rule||typeof rule.id!=='string'||!rule.id||ids.has(rule.id))throw Error('Missing or duplicate system ID.')
    ids.add(rule.id)
  }
  for(const j of s.joints){
    const a=bodies.get(j.a),b=bodies.get(j.b)
    if(!a||!b||a===b||!(a.dynamic||b.dynamic))throw Error('A joint needs two different bodies, including one dynamic body.')
    if(!vector(j.anchorA)||!vector(j.anchorB)||!(['spherical','fixed'].includes(j.type)||['hinge','slider'].includes(j.type)&&axis(j.axis)&&(j.axisB===undefined||axis(j.axisB))))
      throw Error('Expected a spherical or fixed joint, or a hinge or slider with a unit axis and two local anchors.')
    validateJoint(j)
  }
  for(const f of s.fields){
    if(f.type!=='acceleration'||typeof f.enabled!=='boolean'||!vector(f.center)||!vector(f.size)||
        f.size.some(n=>n<=0)||!vector(f.acceleration))throw Error('Expected a box field with positive size and finite acceleration.')
  }
  const controlled=new Set()
  for(const c of s.agents){
    if(c.type==='follow'){
      if(!bodies.get(c.body)?.dynamic||!bodies.has(c.target)||c.body===c.target||
          ![0,1,2].includes(c.axis)||!Number.isFinite(c.limit)||c.limit<=0||c.limit>10000||controlled.has(c.body))
        throw Error('A follower needs one dynamic body, a different target, an axis and a positive acceleration limit.')
    }else if(c.type==='patrol'){
      if(!bodies.get(c.body)?.dynamic||![0,1,2].includes(c.axis)||
          !Number.isFinite(c.origin)||Math.abs(c.origin)>10000||
          !Number.isFinite(c.amplitude)||c.amplitude<=0||c.amplitude>50||
          !Number.isFinite(c.frequency)||c.frequency<=0||c.frequency>5||
          !Number.isFinite(c.phase)||Math.abs(c.phase)>100||
          !Number.isFinite(c.limit)||c.limit<=0||c.limit>10000||
          (c.allowStaticContact!==undefined&&typeof c.allowStaticContact!=='boolean')||
          controlled.has(c.body))
        throw Error('A patrolling obstacle needs one dynamic body, an axis, origin, positive amplitude/frequency and acceleration limit.')
    }else{
      throw Error('Unknown agent rule type. Use follow or patrol.')
    }
    if(c.enabled!==undefined&&typeof c.enabled!=='boolean')throw Error('A mover is either enabled or not.')
    controlled.add(c.body)
  }
  validateEffects(scene,bodies)
}

const present=s=>[...lists,...effectLists].flatMap(k=>s[k]??[])

export function removeBody(scene,id){
  unlink(scene,id)
  scene.items=scene.items.filter(i=>i.id!==id)
  syncLiveApertures(scene)
  const s=scene.systems
  if(!s)return
  s.joints=s.joints.filter(j=>j.a!==id&&j.b!==id)
  s.agents=s.agents.filter(c=>c.body!==id&&c.target!==id)
  if(s.links)s.links=s.links.filter(l=>l.a!==id&&l.b!==id)
  if(s.surfaces)s.surfaces=s.surfaces.filter(f=>f.part!==id)
  if(s.pushes)s.pushes=s.pushes.map(p=>p.only?{...p,only:p.only.filter(k=>k!==id)}:p)
  if(s.magnets)s.magnets=s.magnets.filter(g=>g.part!==id).map(g=>g.only?{...g,only:g.only.filter(k=>k!==id)}:g)
  if(s.triggers){
    const known=new Set([...present(s),...scene.items].map(o=>o.id))
    s.triggers=s.triggers.filter(t=>t.when.body!==id&&(t.when.target===undefined||known.has(t.when.target)))
      .map(t=>({...t,do:t.do.filter(d=>known.has(d.target))})).filter(t=>t.do.length)
  }
  if(effectLists.some(k=>s[k]))drawEffects(scene)
}

// Compile once for a particular body order. Only indices and numbers cross workers.
export function motionRules(scene){
  const wired=new Set(scene.systems?.triggers?.flatMap(t=>t.do.map(d=>d.target)))
  const fields=scene.systems?.fields.filter(f=>f.enabled||wired.has(f.id))??[]
  const agents=scene.systems?.agents??[]
  const index=new Map(scene.items.map((o,i)=>[o.id,i]))
  const effects=compileEffects(scene,index)
  if(!fields.length&&!agents.length&&!effects)return null
  return {
    ...(effects?{effects}:{}),
    gravity:scene.gravity,
    fields,
    agents:agents.map(c=>c.type==='follow'
      ?{...c,body:index.get(c.body),target:index.get(c.target)}
      :{...c,body:index.get(c.body)})
  }
}

export function bindMotion(rules,bodies){
  if(!rules)return null
  const gravity=Number.isFinite(rules.gravity)?rules.gravity:9.81
  const fields=rules.fields.map(f=>({
    id:f.id,min:f.center.map((n,i)=>n-f.size[i]/2),max:f.center.map((n,i)=>n+f.size[i]/2),a:f.acceleration
  }))
  const agents=rules.agents.map(c=>c.type==='follow'
    ?{...c,body:bodies[c.body],target:bodies[c.target],key:'xyz'[c.axis]}
    :{...c,body:bodies[c.body],key:'xyz'[c.axis]})
  // A held part is fixed until its trigger frees it, so ask the scene, not the body.
  const moving=!fields.length?[]:rules.effects?bodies.filter((_,i)=>rules.effects.bodies[i].dynamic):bodies.filter(b=>b.isDynamic())
  // All controllers read the same pre-step state. Applying impulses avoids persistent
  // forces leaking into later ticks, rewind branches or alternate integration rates.
  const commands=new Float64Array(agents.length)
  let elapsed=0
  const effects=rules.effects?bindEffects(rules,bodies,gravity):null
  const motion=(dt,time)=>{
    const t=time!==undefined?time:elapsed
    elapsed=t+dt
    effects?.begin(dt,t)
    const on=effects?.state.on
    for(const [i,c] of agents.entries()){
      if(c.type==='follow'){
        const gap=c.target.translation()[c.key]-c.body.translation()[c.key]
        const speed=c.body.linvel()[c.key]
        commands[i]=Math.max(-c.limit,Math.min(c.limit,16*gap-8*speed))
      }else{
        const w=2*Math.PI*c.frequency
        const theta=w*t+c.phase
        const goal=c.origin+c.amplitude*Math.sin(theta)
        const goalVel=c.amplitude*w*Math.cos(theta)
        const pos=c.body.translation()[c.key]
        const speed=c.body.linvel()[c.key]
        const ff=c.axis===1?gravity:0
        commands[i]=Math.max(-c.limit,Math.min(c.limit,28*(goal-pos)+10*(goalVel-speed)+ff))
      }
    }
    for(const b of moving){
      const {x,y,z}=b.translation()
      for(const {id,min,max,a} of fields){
        if(on&&!on[id])continue
        if(x<min[0]||x>max[0]||y<min[1]||y>max[1]||z<min[2]||z>max[2])continue
        const k=b.mass()*dt
        b.applyImpulse({x:k*a[0],y:k*a[1],z:k*a[2]},true)
      }
    }
    for(const [i,c] of agents.entries()){
      if(on&&!on[c.id])continue
      const impulse={x:0,y:0,z:0}
      impulse[c.key]=c.body.mass()*dt*commands[i]
      c.body.applyImpulse(impulse,true)
    }
    effects?.act(dt)
  }
  motion.effects=effects
  return motion
}

// Takes one part out, and what only pointed at it.
export function dropSystem(world,list,index){
  const s=world.systems,[gone]=s[list].splice(index,1)
  if(s.triggers)s.triggers=s.triggers.map(t=>({...t,do:t.do.filter(d=>d.target!==gone.id)})).filter(t=>t.do.length&&!(t.when.type==='broken'&&t.when.target===gone.id))
  if(effectLists.includes(list))drawEffects(world)
}
