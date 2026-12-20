import {writeFileSync,mkdirSync} from 'node:fs'
import assert from 'node:assert/strict'
import {initPhysics} from '../src/physics.js'
import {simulate,sameOutcome} from '../src/branches.js'
import {snapshot} from './scenes.mjs'
import {families,problem,indices,motion} from './stages.mjs'
import {trace} from './stage-trace.mjs'

// Independent feasibility search. Nothing here is imported by the planner.
function* options(data){
  const [cue,goal,relay]=data.scene.items
  if(data.family==='replan'&&!data.second){
    const dx=relay.pos[0]-cue.pos[0],dz=relay.pos[2]-cue.pos[2]
    const z=dz-Math.sign(dz)*cue.size[0]
    for(const v of [9,12,6])yield [v*dx/Math.hypot(dx,z),0,v*z/Math.hypot(dx,z)]
    return
  }
  if(motion.includes(data.family)){
    const r=cue.size[0],a=data.p.heading*Math.PI/180
    const distance=Math.hypot(relay.pos[0]-cue.pos[0],relay.pos[2]-cue.pos[2])-r
    const side=Math.sign(-relay.vel[0]*Math.sin(a)+relay.vel[2]*Math.cos(a))
    for(const speed of [12,9,15,7]){
      const t=distance/speed
      const x=relay.pos[0]-cue.pos[0]+t*relay.vel[0],z=relay.pos[2]-cue.pos[2]+t*relay.vel[2]
      const heading=Math.atan2(z,x)
      for(let i=0;i<=40;i++){
        const h=heading+side*(i%2?-1:1)*Math.ceil(i/2)*.004
        yield [speed*Math.cos(h),0,speed*Math.sin(h)]
      }
    }
    return
  }
  const [x,y,z]=data.reference
  for(const scale of [1,1.025,.975,1.05,.95,1.1,.9,1.15,.85]){
    yield [x*scale,y/scale,z*scale]
  }
  if(data.family==='shutters'){
    for(let i=0;i<=100;i++)yield [6+.1*i,0,0]
  }
}
function solve(data){
  const frozen=data.start||snapshot(data)
  const original=simulate(frozen,{id:0,vel:data.scene.items[0].vel},data.p.seconds)
  assert(!original.score.pass,'Original passes '+data.seed)
  for(const vel of options(data)){
    const {p}=data,[x,y,z]=vel
    const heading=Math.abs((Math.atan2(z,x)*180/Math.PI-p.heading+540)%360-180)
    if(Math.hypot(x,z)>p.max||Math.hypot(x,z)<p.min||y<p.down||y>p.up||heading>p.spread)continue
    const row=simulate(frozen,{id:1,vel},p.seconds)
    if(!row.score.pass)continue
    const replay=simulate(frozen,{id:1,vel},p.seconds,true)
    assert(sameOutcome(row,replay))
    const route=trace(data,frozen,vel,replay)
    if(!route.pass)continue
    const result={vel,contacts:route.contacts,cross:route.cross}
    if(data.second){
      const next=solve(route.next)
      if(!next)continue
      result.next=next
    }
    return result
  }
  return null
}
await initPhysics()
const certificates=[]
const dev=process.argv.includes('--dev')
for(const family of families){
  const fails=[]
  for(const i of dev?Array.from({length:20},(_,i)=>i):indices){
    const d=problem(family,i),answer=solve(d)
    if(!answer){fails.push(d.seed);continue}
    certificates.push({family,seed:d.seed,...answer})
  }
  console.log(family,'missing',fails)
}
if(!dev){
  mkdirSync('test-output',{recursive:true})
  writeFileSync('test-output/stage-certificates.json',JSON.stringify(certificates))
  assert.equal(certificates.length,indices.length*families.length)
}
