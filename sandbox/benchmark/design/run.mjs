// node benchmark/design/run.mjs [--only id] [--part 1/4] [--seconds 30] [--sims 1500] [--no-random] [--out file]
// node benchmark/design/run.mjs --join a.json,b.json --out file   (put parts back together)
// The budget is counted in simulations and physics steps. Wall time depends on the machine.
// Every scene must work, and every broken scene must fail, at 120, 240 and 480 Hz.
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import os from 'node:os'
import { initPhysics } from '../../src/physics.js'
import { Simulation } from '../../src/runtime.js'
import { createView } from '../../src/world.js'
import { freeze, simulate } from '../../src/branches.js'
import { compileScenario } from '../../src/scenario.js'
import { designChange, randomChange } from '../../src/design-search.js'
import { cases, hopeless, others } from './worlds.mjs'

const arg=(name,fallback)=>{const i=process.argv.indexOf('--'+name);return i<0?fallback:process.argv[i+1]}
const only=arg('only'),seed=Number(arg('seed',1)),maxSims=Number(arg('sims',1500)),budgetMs=1000*Number(arg('seconds',30))
const withRandom=!process.argv.includes('--no-random')
const here=fileURLToPath(new URL('.',import.meta.url))
// COMMIT names the revision when running from a git archive, where there is no repository.
const git=(...a)=>process.env.COMMIT?(a[0]==='status'?'':process.env.COMMIT):execFileSync('git',a,{cwd:here}).toString().trim()
await initPhysics()

// Kept apart from the search code so a shared bug cannot mark its own homework.
function rates(world,c){
  const sim=new Simulation(world,new Map(),new Map(world.items.map(o=>[o.id,createView(o,new Map())])))
  try{
    const f=freeze(sim,world,c.actor)
    f.goal=compileScenario(c.goal,{engine:'rapier',world,actor:c.actor}).goal
    return [1,2,4].map(s=>simulate(f,{id:1,vel:c.vel},c.seconds,false,s).score.pass)
  }finally{sim.free()}
}
const [turn,parts]=String(arg('part','1/1')).split('/').map(Number),join=arg('join')
const joined=join?.split(',').map(f=>JSON.parse(readFileSync(f)))
if(joined?.some(j=>j.commit!==joined[0].commit||j.dirty||j.maxSims!==joined[0].maxSims||j.seed!==joined[0].seed))throw Error('Join only clean parts from one commit, seed and budget')
const wanted=joined?[]:[...cases,...hopeless,...others].filter((c,i)=>(!only||c.id.includes(only))&&i%parts===turn-1)
const rows=joined?.flatMap(j=>j.rows)??[]
for(const c of wanted){
  const start=rates(c.world,c)
  if(c.good&&!rates(c.good,c).every(Boolean))throw Error(c.id+': the original scene does not work')
  if(c.mode==='fix'&&start.some(Boolean))throw Error(c.id+': the broken scene still works')
  const group=c.good?'known-fix':c.mode==='fix'?'no-fix':c.mode
  const cpu=process.cpuUsage(),t=performance.now()
  const r=await designChange(c.world,c.actor,c.goal,c.vel,{mode:c.mode,allow:c.allow,seconds:c.seconds,seed,maxSims,budgetMs})
  const wall=performance.now()-t,used=process.cpuUsage(cpu)
  // Replay every offered world again with independent code.
  const confirmed=r.options.every(o=>rates(o.world,c).every(p=>p===(c.mode!=='prevent')))
  const row={id:c.id,group,status:r.status,known:c.known,knownCost:c.knownCost,cost:r.options[0]?.cost,smallest:r.options.length?Math.min(...r.options.map(o=>o.least)):undefined,sims:r.searched.sims,steps:r.searched.steps,
    wallMs:Math.round(wall),cpuMs:Math.round((used.user+used.system)/1000),confirmed,complete:r.searched.complete,sensitive:r.sensitive.length,
    before:r.baseline.reliable,options:r.options.map(o=>({sentence:o.sentence,cost:o.cost,changes:o.changes,reliable:o.reliable,after:o.after}))}
  if(withRandom&&group==='known-fix'){
    const q=await randomChange(c.world,c.actor,c.goal,c.vel,{mode:c.mode,allow:c.allow,seconds:c.seconds,seed,maxSims:r.searched.sims,budgetMs:1e9})
    row.random={status:q.status,cost:q.options[0]?.cost,sims:q.searched.sims,sentence:q.options[0]?.sentence}
  }
  rows.push(row)
  console.log(row.id.padEnd(15),row.status.padEnd(8),'cost',row.cost??'-','known',c.knownCost?.toFixed(2)??'-','random',row.random?.cost??'-','sims',row.sims,'steps',row.steps,'cpu',(row.cpuMs/1000).toFixed(1)+'s','wall',(wall/1000).toFixed(1)+'s',confirmed?'':'NOT CONFIRMED',row.before?row.before.passed+'/'+row.before.of:'')
  for(const o of r.options)console.log('    '+o.sentence,o.cost,o.reliable?o.reliable.passed+'/'+o.reliable.of:'')
  if(!r.options.length)console.log('    '+r.message)
}
const median=a=>a.length?a.toSorted((x,y)=>x-y)[a.length>>1]:null
const known=rows.filter(r=>r.group==='known-fix'),none=rows.filter(r=>r.group==='no-fix')
const found=known.filter(r=>r.options.length),rf=known.filter(r=>r.random?.cost!=null),shared=found.filter(r=>r.random?.cost!=null)
const summary={
  knownFix:known.length,found:found.length,noLargerThanKnown:found.filter(r=>r.cost<=r.knownCost*1.05).length,smallestNoLargerThanKnown:found.filter(r=>r.smallest<=r.knownCost*1.05).length,
  medianCost:median(found.map(r=>r.cost)),medianSmallest:median(found.map(r=>r.smallest)),medianKnownCost:median(known.map(r=>r.knownCost)),medianRatioToKnown:median(found.map(r=>r.cost/r.knownCost)),
  randomFound:rf.length,randomNoLargerThanKnown:rf.filter(r=>r.random.cost<=r.knownCost*1.05).length,medianRandomCost:median(rf.map(r=>r.random.cost)),
  oursSmallerThanRandom:shared.filter(r=>r.smallest<r.random.cost-1e-3).length,randomSmallerThanOurs:shared.filter(r=>r.random.cost<r.smallest-1e-3).length,bothFound:shared.length,
  noFix:none.length,falseFixes:none.filter(r=>r.options.length).length,allConfirmed:rows.every(r=>r.confirmed),
  medianSims:median(rows.map(r=>r.sims)),medianSteps:median(rows.map(r=>r.steps)),maxSteps:Math.max(...rows.map(r=>r.steps)),medianCpuMs:median(rows.map(r=>r.cpuMs)),maxCpuMs:Math.max(...rows.map(r=>r.cpuMs)),medianWallMs:median(rows.map(r=>r.wallMs)),maxWallMs:Math.max(...rows.map(r=>r.wallMs)),
}
console.log(summary)
const out=arg('out')
if(out)writeFileSync(out,JSON.stringify({command:'node benchmark/design/run.mjs '+process.argv.slice(2).join(' '),commit:joined?.[0].commit??git('rev-parse','HEAD'),
  dirty:git('status','--porcelain','--','../../src','worlds.mjs','run.mjs').length>0,...(joined?{parts:joined.map(j=>j.command)}:{}),seed,maxSims,budgetMs,node:process.version,cpu:os.cpus()[0].model,cores:os.cpus().length,load:os.loadavg(),
  note:'Development worlds written with the search. Costs: 1 = 1 m, 45 degrees, double the mass or size, or 0.5 friction or bounce.',summary,rows},null,1)+'\n')
