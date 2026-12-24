// The control: ordered random pushes, with the same limits, waits, goal checks and step count as the search.
import {halton} from '../../src/branches.js'
import {automaticLimits} from '../../src/planner.js'
import {prepare,PlanRun,checkPlan} from '../../src/plan-search.js'

export function randomPushes(world,goal,{maxPushes=3,maxSteps,seed=1,stepSeconds=4,limits:own}={}){
  const frozen=prepare(world,goal.actor,goal),limits={...automaticLimits(world,goal,stepSeconds),...own}
  const counter={steps:0},stats={rollouts:0,passed120:0,ratesDisagree:0},start=performance.now()
  let state=seed*2654435761>>>0
  const rng=()=>{state=Math.imul(state^state>>>15,2246822519)+0x9e3779b9>>>0;let t=state;t=Math.imul(t^t>>>13,3266489917);return ((t^t>>>16)>>>0)/4294967296}
  let n=1+Math.floor(rng()*1000)
  const end=(solved,plan,checks)=>({solved,pushes:plan?.pushes??[],seconds:plan?.seconds??0,checks:checks??[],
    stats:{...stats,steps:counter.steps,elapsed:Number(((performance.now()-start)/1000).toFixed(2))}})
  while(counter.steps<maxSteps){
    const run=new PlanRun(frozen,{keep:false,counter}),pushes=[],count=1+Math.floor(rng()*maxPushes)
    stats.rollouts++
    let pass=false,dead=false
    try{
      for(let k=0;k<count&&!dead;k++){
        const h=2*Math.PI*halton(n,3),s=limits.max*halton(n,2),y=rng()<.5?0:limits.down+(limits.up-limits.down)*halton(n,5)
        const vel=[Math.cos(h)*s,y,Math.sin(h)*s].map(Math.fround)
        n++
        pushes.push({vel,at:run.at})
        run.push(vel)
        const wait=(k===count-1?stepSeconds:[1,2,stepSeconds][Math.floor(rng()*3)])*120,from=run.s.step
        while(run.s.step-from<wait){
          run.advance()
          if(run.s.step%24===0&&run.doomed()){dead=true;break}
          if(k<count-1&&run.s.step%4===0&&run.settled())break
        }
      }
      pass=!dead&&run.score().pass
    }finally{run.free()}
    if(!pass)continue
    stats.passed120++
    const plan={pushes,seconds:pushes.at(-1).at+stepSeconds},checks=checkPlan(frozen,plan,{counter,stopEarly:true})
    if(checks.length===3&&checks.every(c=>c.pass))return end(true,plan,checks)
    stats.ratesDisagree++
  }
  return end(false)
}
