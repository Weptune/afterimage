import {make,sample} from '../src/world.js'
import {parseGoal} from '../src/language.js'
import {eligible} from '../src/learned.js'

export const families=['relay','bank','window']
export function routeCase(family,i){
  const seed=61000+1000*families.indexOf(family)+i
  let state=seed
  const draw=(lo,hi)=>{
    state=(Math.imul(state,1664525)+1013904223)>>>0
    return lo+(hi-lo)*state/4294967296
  }
  for(let j=0;j<8;j++)draw(0,1)
  const scene=sample('empty'), {items}=scene
  scene.name=family+' '+seed
  scene.gravity=draw(8.5,11)
  const d=draw(6.2,9.2),r=draw(.22,.32),sign=draw(0,1)<.5?1:-1
  const start=family==='window'?draw(.9,1.5):r+.001
  const ball=(name,x,z,color)=>make('Ball',[x-d/2,start,z],{name,color,size:[2*r,2*r,2*r],friction:0,bounce:.97})
  const box=(name,x,y,z,w,h,l,color)=>make('Box',[x-d/2,y,z],{name,color,size:[w,h,l],friction:0,bounce:.98,dynamic:false})
  items.push(ball('Cue',0,0,'#426cf4'))
  const span=draw(.46,1.45)
  items.push(box('Goal',d,start,0,.18,family==='window'?draw(.42,.92):2*start,span,'#ff783d'))
  items[1].bounce=0
  const p={heading:0,spread:40,min:4,max:16,down:0,up:0,seconds:2,count:16}
  let prompt='Hit Goal without touching Barrier'
  let witness,gate
  if(family==='relay'){
    prompt='Hit Goal via Relay'
    const x=d*draw(.34,.65),z=sign*draw(.045,.31)
    items.push(ball('Relay',x,z,'#f0bb42'))
    // Strike the relay opposite the desired outgoing direction.
    const a=2*r/Math.hypot(d-x,z)
    const slope=z*(1+a)/(x-a*(d-x))
    witness=[12,0,12*slope]
  }else if(family==='bank'){
    const rise=d*draw(.12,.25),half=draw(.48,.74)*rise-r
    items.push(box('Barrier',d*draw(.46,.54),2,0,.22,4,2*half,'#ef5768'))
    items.push(box('Rail',d/2,1,sign*(rise+r+.1),d*.86,2,.2,'#26b5ac'))
    witness=[d,0,sign*d*2*rise/(d-r-.09)]
  }else if(family==='window'){
    // Free-flight witness passes through the slit at the apex.
    const duration=draw(.92,1.42),apex=start+scene.gravity*duration**2/8
    const gap=2*r+draw(.11,.46)
    const lo=apex-gap/2,hi=apex+gap/2
    items.push(box('Barrier',d/2,lo/2,0,.22,lo,2*d,'#ef5768'))
    items.push(box('Lintel',d/2,(hi+8)/2,0,.22,8-hi,2*d,'#26b5ac'))
    p.up=9
    items[0].bounce=.1
    witness=[d/duration,scene.gravity*duration/2,0]
    gate={lo,hi}
  }else throw Error('Unknown route')
  const goal=parseGoal(prompt,scene,0)
  if(!eligible(scene,goal,p.seconds))throw Error('Rankers unavailable')
  return {family,seed,scene,goal,p,prompt,witness,gate,assets:new Map()}
}

// Additional independent checks on a successful replay. No feedback to ranking.
export function checkRoute(data,row){
  const {family,gate,scene}=data
  const hits=new Map(row.hits)
  if(!row.score.pass)throw Error('Expected a solution on '+scene.name)
  if(family==='relay'){
    const {relayTick}=row.score.tests[0]
    if(hits.has(1)||!hits.has(2)||!(hits.get(2)<relayTick))throw Error('Invalid relay')
    return [hits.get(2),relayTick]
  }
  if(hits.has(2)||!hits.has(1))throw Error('Barrier or no target')
  const path=row.poses
  if(family==='bank'){
    // Require a change of transverse direction at the rail before the target.
    const tick=hits.get(3),k=Math.round(tick/2)*7
    const sign=Math.sign(scene.items[3].pos[2])
    if(!(tick<hits.get(1)&&sign*(path[k+2]-path[k-19])>.01&&sign*(path[k+2]-path[k+23])>.01))
      throw Error('No bank reversal on '+scene.name)
    return [tick,hits.get(1)]
  }
  const plane=gate.x??0
  for(let k=7;k<path.length&&2*k/7<=hits.get(1)+2;k+=7){
    if(path[k-7]>=plane||path[k]<plane)continue
    const y=path[k-6]+(path[k+1]-path[k-6])*(plane-path[k-7])/(path[k]-path[k-7])
    if(y>gate.lo&&y<gate.hi&&Math.abs(path[k+2])<scene.items[2].size[2]/2)return [2*k/7,hits.get(1)]
  }
  throw Error('Did not cross opening on '+scene.name)
}
