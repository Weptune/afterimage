// node benchmark/multistep/run.mjs [--steps 600000] [--seeds 1,2,3] [--scenes maze,bends] [--out results.json]
// Compares the ordered-push search with random ordered pushes at the same number of physics steps.
// It carries on from the same results file if the commit and budget match. --minutes 9 stops between runs.
// Physics steps, not seconds, set the budget, so a slow or busy machine gives the same answers.
import {execFileSync} from 'node:child_process'
import {existsSync,readFileSync,writeFileSync} from 'node:fs'
import {cpus} from 'node:os'
import {initPhysics} from '../../src/physics.js'
import {simulate} from '../../src/branches.js'
import {planner,automaticLimits} from '../../src/planner.js'
import {planPushes,prepare,checkPlan} from '../../src/plan-search.js'
import {randomPushes} from './random.mjs'
import {scenes} from './scenes.mjs'

const arg=(k,d)=>{const i=process.argv.indexOf('--'+k);return i<0?d:process.argv[i+1]}
const steps=Number(arg('steps',600000)),seeds=arg('seeds','1,2,3').split(',').map(Number)
const only=arg('scenes','')?.split(',').filter(Boolean),out=arg('out',new URL('results.json',import.meta.url))
const git=(...a)=>execFileSync('git',a,{cwd:new URL('.',import.meta.url),encoding:'utf8'}).trim()
const commit=git('rev-parse','HEAD'),dirty=git('status','--porcelain','--','../../src','.').split('\n').filter(l=>l&&!l.includes('results')).length>0

await initPhysics()
const old=existsSync(out)&&JSON.parse(readFileSync(out,'utf8'))
const rows=old&&!dirty&&!old.dirty&&old.commit===commit&&old.steps===steps?old.rows:[]
const stopAt=performance.now()+Number(arg('minutes',Infinity))*60000
const todo=(id,seed)=>!rows.some(r=>r.scene===id&&r.seed===seed)
const save=()=>{
  const done=rows.filter(r=>r.random)
  const count=(k,p)=>done.filter(r=>r.possible===p&&r[k].solved).length
  writeFileSync(out,JSON.stringify({
    note:'Development scenes written alongside the search. Step counts are repeatable. Times come from a shared, busy machine and are not a measure of speed.',
    commit,dirty,command:'node benchmark/multistep/run.mjs --steps '+steps+' --seeds '+seeds,node:process.version,cpu:cpus()[0].model,
    steps,seeds,summary:{possibleRuns:done.filter(r=>r.possible).length,impossibleRuns:done.filter(r=>!r.possible).length,
      search:{solved:count('search',true),falselySolved:count('search',false)},random:{solved:count('random',true),falselySolved:count('random',false)}},
    rows},null,1)+'\n')
}
for(const scene of scenes){
  if(only.length&&!only.includes(scene.id)||!seeds.some(s=>todo(scene.id,s)))continue
  // What one push can do: the app's own 255 guided launches at 120 Hz.
  const first=scene.build(),frozen=prepare(first.world,first.goal.actor,first.goal),tried=[]
  const next=planner(first.world,first.goal,{count:256,seconds:4,...automaticLimits(first.world,first.goal,4),...first.limits})
  for(let r=0;r<3;r++)for(const a of next(r,tried))tried.push(simulate(frozen,a,4))
  const onePush=tried.slice(1).filter(r=>r.score.pass).length
  for(const seed of seeds){
    if(!todo(scene.id,seed))continue
    if(performance.now()>stopAt)process.exit(3)
    const s=scene.build(),shared={maxPushes:s.maxPushes,maxSteps:steps,seed,limits:s.limits}
    const a=await planPushes(s.world,s.goal,{...shared,seconds:3600})
    const b=randomPushes(s.world,s.goal,shared)
    // Do not take either method's word for it.
    const audit=r=>r.solved&&checkPlan(prepare(s.world,s.goal.actor,s.goal),r).every(c=>c.pass)
    if(a.solved!==audit(a)||b.solved!==audit(b))throw Error('A reported plan did not replay: '+scene.id)
    const brief=r=>({solved:r.solved,pushes:r.pushes,seconds:r.seconds,checks:r.checks,robustness:r.robustness,reason:r.reason,remaining:r.closest?.remaining,stats:r.stats})
    rows.push({scene:scene.id,goal:s.text,possible:s.possible,maxPushes:s.maxPushes,seed,onePush:{passed:onePush,tried:255},search:brief(a),random:brief(b)})
    save()
    const say=r=>(r.solved?'solved with '+r.pushes.length:'not solved')+' ('+r.stats.steps+' steps, '+r.stats.elapsed+' s)'
    console.log(scene.id.padEnd(8),'seed '+seed,'one push '+onePush+'/255','| search',say(a),'| random',say(b))
  }
}
