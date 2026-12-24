// Training rows for the contact network. Each row set is one coarse step: the state,
// what the hand-written step predicts, and what Rapier did from the same state.
// node collect.mjs out from worlds launches [weights]
// With weights the model runs freely and Rapier restarts from the states it reached.
import {writeFileSync,readFileSync,existsSync,mkdirSync} from 'node:fs'
import {dirname} from 'node:path'
import {ready,freezeWorld,Truth} from './lab.mjs'
import {worlds,worldGoals} from './families.mjs'
import {Predictor,unpackModel,gaussian,FEATURES,DT} from '../src/world-model.js'
import {automaticLimits,planner} from '../src/planner.js'
import {rng} from '../src/procedural-world.js'

export const EDGE=FEATURES+38,BODY=14
const [out,from,count,launches,weights]=process.argv.slice(2)
if(existsSync(out+'.json')){console.log('done already',out);process.exit(0)}
mkdirSync(dirname(out),{recursive:true})
await ready
const net=weights?unpackModel(JSON.parse(readFileSync(weights))):null
const edges=[],bodies=[],r=rng(Number(from)+77),began=Date.now(),limit=9*60e3
let steps=0,kept=0,done=0,next=Number(from)
const quiet=[0,0,0]
for(const w of worlds('train',Number(from),Number(count))){
  if(Date.now()-began>limit)break
  const goal=worldGoals(w,1)[0]?.goal
  if(!goal)continue
  const p={count:128,seconds:w.seconds,...automaticLimits(w.world,goal,w.seconds)}
  const bank=planner(w.world,goal,p)(0,[]),f=freezeWorld(w.world,w.actor)
  const probe=new Predictor(w.world),free=net&&new Predictor(w.world,net),n=probe.n
  for(let q=0;q<Number(launches);q++){
    const vel=bank[1+Math.floor(r()*(bank.length-1))].vel,truth=new Truth(f),noise=r()<.5?gaussian(1+Math.floor(r()*1e9)):null
    truth.launch(vel);free?.reset(w.actor,vel)
    const after=new Float64Array(13*n),state=new Float64Array(13*n)
    for(let s=0;s<w.seconds*30;s++){
      if(free){
        if(!free.active.length)break
        if(r()<.35){free.step(null,noise);continue} // skip some states, keep variety
        for(let i=0;i<n;i++){
          for(let j=0;j<3;j++){state[13*i+j]=free.origin(i,j);state[13*i+7+j]=free.v[3*i+j];state[13*i+10+j]=free.w[3*i+j]}
          for(let j=0;j<4;j++)state[13*i+3+j]=free.q[4*i+j]
        }
        truth.write(state,4*s)
        free.step(null,noise)
      }else truth.read(state)
      probe.load(state,s*DT)
      const rows=[]
      probe.step(null,null,(m,e,x)=>{
        const a=m.A[e],b=m.B[e],live=b>=0&&m.awake[b],pa=m.pin[a],pb=live?m.pin[b]:null,[px,py,pz]=m.ePoint
        const arm=(i,pin)=>pin?[px-pin.pivot[0],py-pin.pivot[1],pz-pin.pivot[2]]:[px-m.c[3*i],py-m.c[3*i+1],pz-m.c[3*i+2]]
        rows.push([...x,...m.N.subarray(3*e,3*e+3),...m.T.subarray(6*e,6*e+3),m.eMass*m.eScale,m.radius[a],...arm(a,pa),...(live?arm(b,pb):[0,0,0]),
          pa?0:m.im[a],live&&!pb?m.im[b]:0,...m.K.subarray(9*a,9*a+9),...(live?m.K.subarray(9*b,9*b+9):[0,0,0,0,0,0,0,0,0]),a,live?b:-1,m.eScale,0])
      })
      truth.step();truth.read(after)
      steps++
      if(!rows.length)continue
      const real=new Predictor.State(probe,after)
      let worst=0,active=false
      const slot=new Map(),list=[]
      for(const e of rows)for(const i of [e[EDGE-4],e[EDGE-3]])if(i>=0){
        if(!slot.has(i)){
          slot.set(i,list.length)
          const d=[]
          for(let j=0;j<3;j++)d.push(real.v[3*i+j]-probe.v[3*i+j])
          for(let j=0;j<3;j++)d.push(real.w[3*i+j]-probe.w[3*i+j])
          for(let j=0;j<3;j++)d.push(real.c[3*i+j]-probe.c[3*i+j])
          list.push([...d,0,probe.pin[i]?1:0,probe.radius[i],w.seed,1])
        }
        const k=list[slot.get(i)]
        k[9]=Math.max(k[9],e[EDGE-2])
        worst=Math.max(worst,Math.hypot(k[0],k[1],k[2]),Math.hypot(k[3],k[4],k[5])*k[11])
        if(e[0]*e[EDGE-2]<-.6||e[30])active=true
      }
      if(!(worst<60))continue
      quiet[active?0:worst>.02?1:2]++
      const keep=active?1:worst>.02?.4:.05
      if(r()>keep)continue
      kept++
      const base=bodies.length
      for(const e of rows){e[EDGE-4]=base+slot.get(e[EDGE-4]);if(e[EDGE-3]>=0)e[EDGE-3]=base+slot.get(e[EDGE-3]);edges.push(Float32Array.from(e))}
      for(const k of list){k[13]=1/keep;bodies.push(k)}
    }
    truth.free()
  }
  done++;next=w.seed-100000+1
}
const E=new Float32Array(edges.length*EDGE),B=new Float32Array(bodies.length*BODY)
edges.forEach((e,i)=>E.set(e,i*EDGE));bodies.forEach((b,i)=>B.set(b,i*BODY))
writeFileSync(out+'.edges',E);writeFileSync(out+'.bodies',B)
const info={from:Number(from),next,worlds:done,steps,kept,edges:edges.length,bodies:bodies.length,edge:EDGE,body:BODY,active:quiet[0],busy:quiet[1],quiet:quiet[2],seconds:(Date.now()-began)/1e3}
writeFileSync(out+'.json',JSON.stringify(info))
console.log(JSON.stringify(info))
