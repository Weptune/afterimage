// Solved goals against real runs. node evaluate.mjs split out part parts pairs weights methods
import {readFileSync,writeFileSync,existsSync,appendFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {ready,freezeWorld,simulate} from './lab.mjs'
import {worlds,worldGoals,examples} from './families.mjs'
import {LaunchSearch,unpackModel,notCovered} from '../src/world-model.js'
import {automaticLimits,planner} from '../src/planner.js'
import {rng} from '../src/procedural-world.js'

const [split,out,part='0',parts='1',count='60',weights,only]=process.argv.slice(2)
const CODE=['worldmodel/evaluate.mjs','worldmodel/families.mjs','worldmodel/lab.mjs','worldmodel/summary.mjs','src/world-model.js','src/planner.js','src/branches.js','src/scenario.js','src/procedural-world.js','src/scene-examples-15.js']
const budgets=[8,16,32,64,128],STEP=4
const packed=JSON.parse(readFileSync(weights)),net=unpackModel(packed)
const sha=b=>createHash('sha256').update(b).digest('hex')
// One mark for the exact code, weights and split. Rows with another mark are never mixed in.
const code=CODE.map(f=>[f,sha(readFileSync(new URL('../'+f,import.meta.url)))]),weightsHash=sha(readFileSync(weights))
const mark=sha(JSON.stringify([code,weightsHash,split,count])).slice(0,16)
if(split==='heldout'){
  const lock=JSON.parse(readFileSync(new URL('freeze.json',import.meta.url)))
  for(const [f,h] of code)if(lock.files[f]!==h)throw Error(f+' is not the frozen version')
  if(lock.weights!==weightsHash)throw Error('These are not the frozen weights')
  if(lock.count!==Number(count)||only)throw Error('Run the frozen number of worlds with every method')
}
await ready
const cpu=()=>{const u=process.cpuUsage();return (u.user+u.system)/1e3}
const done=new Set(existsSync(out)?readFileSync(out,'utf8').trim().split('\n').filter(Boolean).map(l=>{const r=JSON.parse(l);if(r.mark!==mark)throw Error(out+' holds rows from other code or weights');return r.key}):[])
const arms={ballistic:{ballistic:true,trust:null},written:{net:null,trust:null},trusted:{net:null,trust:packed.trustWritten},learned:{net,trust:null},'learned+trust':{net,trust:packed.trust}}
const names=only?only.split(','):['planner','planned','random',...Object.keys(arms)]
const list=[...(split==='heldout'?await examples():[]),...worlds(split,split==='heldout'?0:Number(process.env.FROM??0),Number(count))]
const until=Date.now()+Number(process.env.SECONDS??540)*1e3
// The first pair runs twice. The first pass only warms up the compiler and is thrown away.
let i=0,finished=true,warming=true
for(const w of [list[0],...list])for(const g of w.goals??worldGoals(w,2)){
  const key=w.id+'|'+g.text
  if(!warming&&(i++%Number(parts)!==Number(part)||done.has(key)))continue
  if(Date.now()>until){finished=false;break}
  const goal=g.goal,seconds=w.seconds,f=freezeWorld(w.world,w.actor,goal),limits={seconds,...automaticLimits(w.world,goal,seconds)}
  // A launch is simulated once. Its own measured time, and that of its finer checks, is charged to every
  // method that runs it.
  const cache=new Map(),checks=new Map(),cost=new Map(),checkCost=new Map()
  const run=a=>{
    const k=a.vel.map(Math.fround).join('/')
    let r=cache.get(k)
    if(!r){const t=cpu();r=simulate(f,{id:0,vel:a.vel},seconds);cost.set(k,cpu()-t);cache.set(k,r)}
    return {...r,id:a.id,forecast:a.forecast}
  }
  // Works at 120 Hz, then at 240 and 480 Hz.
  const confirmed=r=>{
    const k=r.vel.map(Math.fround).join('/')
    if(!checks.has(k)){
      const t=cpu()
      checks.set(k,[2,4].every(s=>simulate(f,{id:1,vel:r.vel},seconds,false,s).score.pass))
      checkCost.set(k,cpu()-t)
    }
    return checks.get(k)
  }
  const row={mark,key,world:w.id,family:w.family,mechanisms:w.mechanisms,goal:g.text,items:w.world.items.length,methods:{}}
  const keyOf=a=>a.vel.map(Math.fround).join('/')
  const original=run({id:0,vel:[...w.world.items[w.actor].vel]})
  // Each method: runs until the first confirmed launch, model time so far, and extra confirmation passes.
  const follow=(next,cap)=>{
    const rows=[original]
    let model=0,used=1,wasted=0,physics=cost.get(keyOf(original))
    const calls=[]
    while(used<cap){
      const t=cpu(),batch=next(rows,used)
      model+=cpu()-t
      if(!batch?.length)break
      for(const a of batch){
        if(used>=cap)break
        const r=run(a)
        rows.push(r);used++;physics+=cost.get(keyOf(a))
        if(a.forecast)calls.push([Number(a.forecast.chance.toFixed(3)),r.score.pass?1:0])
        if(r.score.pass){
          const good=confirmed(r)
          physics+=checkCost.get(keyOf(r))
          if(good)return {runs:used,model,physics,wasted,calls}
          wasted++
        }
      }
    }
    return {runs:null,used,model,physics,wasted,calls}
  }
  const guided=cap=>{const plan=planner(w.world,goal,{...limits,count:cap});let round=0;return rows=>round>2?null:plan(round++,rows).filter(a=>a.id)}
  if(names.includes('planner'))row.methods.planner=follow(guided(128),128)
  if(names.includes('planned'))row.methods.planned=Object.fromEntries(budgets.map(b=>{const {runs,model,physics}=follow(guided(b),b);return [b,{runs,model,physics}]}))
  if(names.includes('random')){
    const r=rng(w.seed%999999+5),{min,max,down,up,heading,spread}=limits
    row.methods.random=follow(()=>Array.from({length:STEP},(_,j)=>{
      const s=min+(max-min)*r(),h=(heading+(2*r()-1)*spread)*Math.PI/180
      return {id:j+1,vel:[s*Math.cos(h),down+(up-down)*r(),s*Math.sin(h)]}}),128)
  }
  const reason=notCovered(w.world,goal)
  if(reason)row.reason=reason
  for(const [name,arm] of Object.entries(arms))if(names.includes(name)){
    if(reason){row.methods[name]={...(row.methods.planner??follow(guided(128),128)),fallback:true};continue}
    let search
    row.methods[name]=follow(rows=>{search??=new LaunchSearch(w.world,w.actor,goal,limits,arm);return search.next(STEP,rows)},128)
    row.methods[name].forecasts=search.made
  }
  row.ms=[...cost.values()].reduce((a,b)=>a+b,0)/cost.size
  if(warming){warming=false;continue}
  appendFileSync(out,JSON.stringify(row)+'\n')
}
console.log(finished?'complete':'more to do',i)
