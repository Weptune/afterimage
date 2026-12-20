// Counterfactual solver audit on frozen inputs. No fitting, proposal ranking or label changes.
import R from '@dimforge/rapier3d-compat'
import { writeFileSync } from 'node:fs'
import { isMainThread } from 'node:worker_threads'
import assert from 'node:assert/strict'
import { panel } from './panel.mjs'
import { winners } from './generate.mjs'
import { Arena, CurrentArena, plans, root, sources } from './physics.mjs'
import { acrossWorlds } from './workers.mjs'

const distance=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]))
const inside=(r,goal)=>distance(r.end,goal.center)<=goal.radius
const quantile=(xs,p)=>xs.slice().sort((a,b)=>a-b)[Math.ceil(xs.length*p)-1]
const summarize=xs=>({p50:quantile(xs,.5),p90:quantile(xs,.9),max:Math.max(...xs)})
const sum=(xs,f)=>xs.reduce((s,x)=>s+Number(f(x)),0)
const steps=[1,2,4]

async function audit(source){
  await R.init()
  const groups=await panel(source.split)
  const motion=groups.motion.flat().filter(c=>c.id===source.id)
  const swaps=groups.geometry.map(pair=>pair[1]).filter(c=>c.id===source.id)
  const delivery=groups.delivery.filter(c=>c.id===source.id)
  const rows=[]
  for(const mesh of new Set([...motion,...swaps].map(c=>c.mesh))){
    const before=steps.map(n=>{
      const arena=new Arena(mesh,undefined,n)
      // Also log engine events on the legacy solver to isolate the scoring effect.
      arena.events=new R.EventQueue(true)
      return arena
    })
    const after=steps.map(n=>new CurrentArena(mesh,undefined,n))
    try{
      for(const c of [...motion,...swaps].filter(c=>c.mesh===mesh)){
        const task=delivery.find(d=>d.bodies===c.bodies&&d.mesh===mesh)
        const outcome={kind:swaps.includes(c)?'swap':'motion',oldWinners:[],control:[],now:[],stable:[],delivery:null}
        if(task)outcome.delivery={nominal:[],stable:[],oldPlan:winners(task.hits)[0]}
        // Re-enumerate all legal actions. Every possible robust solution must pass at 120 Hz.
        for(const [i,p] of plans.entries()){
          const low=after[0].run(c.bodies,p,true)
          const delivers=task&&inside(low,task.goal)
          // Eight fixed actions per start, selected by index before looking at outcomes.
          const control=i%16===0
          if(!low.hit&&!delivers&&!c.hits[i]&&!control)continue
          const modern=[low,...after.slice(1).map(a=>a.run(c.bodies,p,true))]
          if(low.hit)outcome.now.push(i)
          if(modern.every(r=>r.hit))outcome.stable.push(i)
          if(delivers){
            outcome.delivery.nominal.push(i)
            if(modern.every(r=>inside(r,task.goal)))outcome.delivery.stable.push(i)
          }
          if(!c.hits[i]&&!control)continue
          const original=before.map(a=>a.run(c.bodies,p,true))
          assert.equal(original[0].sampledHit,c.hits[i])
          const measure=rs=>({
            drift:distance(rs[0].end,rs[2].end),later:distance(rs[1].end,rs[2].end),
            cueDrift:distance(rs[0].cueEnd,rs[2].cueEnd),
            contacts:rs.map(r=>!!r.hit),sampled:rs.map(r=>!!r.sampledHit),
            inGoal:task&&task.hits[i]?rs.map(r=>inside(r,task.goal)):undefined
          })
          const result={i,before:measure(original),after:measure(modern)}
          if(control)outcome.control.push(result)
          if(c.hits[i])outcome.oldWinners.push(result)
        }
        rows.push(outcome)
      }
    }finally{for(const arena of [...before,...after])arena.free()}
  }
  return {id:source.id,split:source.split,rows}
}

function report(all){
  const original=all.flatMap(c=>c.oldWinners),goals=all.flatMap(c=>c.delivery?[c.delivery]:[])
  const control=all.flatMap(c=>c.control)
  const result={starts:all.length,originalPlans:original.length,goals:goals.length,controlPlans:control.length}
  for(const key of ['before','after']){
    const rows=original.map(r=>r[key]),d=rows.filter(r=>r.inGoal)
    result[key]={drift:summarize(rows.map(r=>r.drift)),later:summarize(rows.map(r=>r.later)),
      controlCue:summarize(control.map(r=>r[key].cueDrift)),controlTarget:summarize(control.map(r=>r[key].drift)),
      over10cm:sum(rows,r=>r.drift>.1),
      eventDisagreement:sum(rows,r=>new Set(r.contacts).size>1),
      sampledDisagreement:sum(rows,r=>new Set(r.sampled).size>1),
      deliveryDrift:summarize(d.map(r=>r.drift)),
      sampledContacts:steps.map((_,i)=>sum(rows,r=>r.sampled[i])),
      contacts:steps.map((_,i)=>sum(rows,r=>r.contacts[i])),
      delivery:steps.map((_,i)=>sum(d,r=>r.inGoal[i])),
      stableDelivery:sum(d,r=>r.inGoal.every(Boolean))}
  }
  result.reenumerated={nominalInterceptions:sum(all,c=>!!c.now.length),
    stableInterceptions:sum(all,c=>!!c.stable.length),
    nominalDeliveries:sum(goals,c=>!!c.nominal.length),stableDeliveries:sum(goals,c=>!!c.stable.length)}
  return result
}

const worlds=await acrossWorlds(import.meta.url,sources,audit,(s,r)=>{
  console.log(s.id,r.rows.length,'starts checked')
  return r
})
if(isMainThread){
  const summary={}
  for(const split of ['dev','test','all']){
    const rows=worlds.filter(w=>split==='all'||w.split===split).flatMap(w=>w.rows)
    summary[split]=report(rows)
  }
  assert.equal(summary.all.originalPlans,443)
  assert.equal(summary.all.before.stableDelivery,9)
  assert(summary.all.after.drift.p50<.03&&summary.all.after.drift.p90<.12,'Timestep drift regression')
  writeFileSync(new URL('private/accuracy.json',root),JSON.stringify(worlds))
  writeFileSync(new URL('accuracy.json',root),JSON.stringify(summary,null,2)+'\n')
  console.log(summary.all)
}
