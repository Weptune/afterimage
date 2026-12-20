import assert from 'node:assert/strict'
import { horizon,hz,CurrentArena } from '../physics.mjs'
import { actions,simple,merged,isTurn,reversed,dist,rates,ticks } from './actions.mjs'

// The planner is scored only on where the unactuated ball ends up. All
// additional requirements below are dataset construction tests.
export const limits={radius:.14,margin:.025,spread:.08,passive:.40,lead:12,setup:.20,support:.60}
const safe=limits.radius+limits.margin
const inside=limits.radius-limits.margin
const simpleSet=new Set(simple)
const byCommands=new Map()
const signature=p=>JSON.stringify(p.map(c=>c.impulse))
for(const [i,p] of actions.entries()){
  const key=signature(p)
  if(!byCommands.has(key))byCommands.set(key,[])
  byCommands.get(key).push(i)
}
export function spread(points){
  return Math.max(dist(points[0],points[1]),dist(points[0],points[2]),dist(points[1],points[2]))
}

export function robust(traces,center){
  // Keep the complete intersection of endpoint successes. The three rates
  // must agree on at least one identical schedule.
  const nominal=[],wins=[]
  for(const [i,r] of traces[0].entries()){
    if(dist(r.end,center)>limits.radius)continue
    nominal.push(i)
    assert(traces.every(row=>row[i]),'A possible winner was pruned')
    if(traces.every(row=>dist(row[i].end,center)<=limits.radius))wins.push(i)
  }
  return {nominal,wins}
}

function orderOK(i,states){
  return isTurn(actions[i])&&states.every(s=>s.hit>actions[i][1].tick&&s.hit<=horizon-limits.lead)
}

function candidates({traces,shortcuts}){
  const easy=traces.flatMap((row,k)=>[...simple.map(i=>row[i].end),...shortcuts[k]])
  const cells=new Map()
  for(const [i,r] of traces[0].entries()){
    if(!isTurn(actions[i])||!r.hit||dist(r.end,traces[0][0].end)<limits.passive-limits.radius)continue
    const states=traces.map(row=>row[i])
    if(!orderOK(i,states)||spread(states.map(s=>s.end))>limits.spread)continue
    // Round the mean endpoint to a 10 cm grid. No action index in the goal.
    const center=r.end.map((_,d)=>Math.round(10*states.reduce((n,s)=>n+s.end[d],0)/3)/10)
    cells.set(center.join(),center)
  }
  const qualified=[]
  for(const center of cells.values()){
    const passive=Math.min(...traces.map(row=>dist(row[0].end,center)))
    if(passive<limits.passive)continue
    const clearance=Math.min(...easy.map(end=>dist(end,center)))
    if(clearance<safe)continue
    const {nominal,wins}=robust(traces,center)
    if(!wins.length)continue
    const reliable=wins.every(i=>{
      const states=traces.map(row=>row[i])
      return orderOK(i,states)&&states.every(s=>dist(s.end,center)<=inside)
        &&spread(states.map(s=>s.end))<=limits.spread
    })
    if(!reliable)continue
    qualified.push({goal:{event:'inside',body:1,atTick:horizon,center,radius:limits.radius},
      nominal,wins,clearance,passive})
  }
  return qualified.sort((a,b)=>b.clearance-a.clearance||b.passive-a.passive||
    a.goal.center[0]-b.goal.center[0]||a.goal.center[1]-b.goal.center[1]||a.goal.center[2]-b.goal.center[2])
}

export function alternatives(i){
  const order=byCommands.get(signature(actions[i]))
  const swap=byCommands.get(signature(actions[reversed(actions[i])]))
  return [...order,...swap].filter(j=>j!==i)
}

function trajectory(arena,bodies,plan,tick){
  let pose,t=0
  const {end,hit}=arena.run(bodies,plan,true,(cue,target)=>{
    // observe() runs after each tick. This is the pose immediately before command two.
    if(++t===tick)pose={cue,target}
  })
  return {end,hit,pose}
}

export function supported(arena,[x,y,z]){
  return arena.ground(x,z,y,limits.support)!==null
}

function certify(task,cache,arenas,bodies){
  let worst=0,maxSpread=0,minSetup=Infinity,minTiming=Infinity,minSwap=Infinity,minCombined=Infinity
  const {goal:{center},wins}=task
  if(!supported(arenas[0],center))return
  for(const i of wins){
    const plan=actions[i],tick=plan[1].tick
    const others=alternatives(i)
    const endpoints=[]
    for(const [k,arena] of arenas.entries()){
      const passive=trajectory(arena,bodies,[],tick)
      const trial=trajectory(arena,bodies,plan,tick)
      endpoints.push(trial.end)
      const setup=dist(trial.pose.cue,passive.pose.cue)
      const miss=dist(trial.end,center)
      if(!orderOK(i,[trial])||setup<limits.setup||miss>inside||!supported(arena,trial.end))return
      minSetup=Math.min(minSetup,setup)
      worst=Math.max(worst,miss)
      // All other slot pairs and both orderings, even when the 120 Hz
      // screen would have omitted a high-rate replay of this alternative.
      for(const j of others){
        const alt=cache.traces[k][j]??arena.run(bodies,actions[j],true)
        const d=dist(alt.end,center)
        if(d<safe)return
        if(actions[j][0].impulse===plan[0].impulse)minTiming=Math.min(minTiming,d)
        else minSwap=Math.min(minSwap,d)
      }
    }
    maxSpread=Math.max(maxSpread,spread(endpoints))
  }
  if(maxSpread>limits.spread)return
  // Extra adversary outside the planner menu. Spend the exact vector sum
  // once at any 120 Hz tick through the last intervention time.
  for(const i of wins){
    const [a,b]=actions[i]
    const impulse=a.impulse.map((v,k)=>v+b.impulse[k])
    for(const arena of arenas){
      for(let tick=0;tick<=ticks.at(-1);tick++){
        const d=dist(arena.run(bodies,[{tick,impulse}],true).end,center)
        if(d<safe)return
        minCombined=Math.min(minCombined,d)
      }
    }
  }
  return {...task,worst,maxSpread,minSetup,minTiming,minSwap,minCombined}
}

export function validateCache({traces,shortcuts}){
  assert.equal(traces.length,rates.length)
  assert.equal(shortcuts.length,rates.length)
  const point=v=>v.length===3&&v.every(Number.isFinite)
  for(const [k,row] of traces.entries()){
    assert.equal(row.length,actions.length)
    assert.equal(shortcuts[k].length,merged.length)
    assert(shortcuts[k].every(point))
    for(const [i,r] of row.entries()){
      if(r===null)assert(k>0&&!simpleSet.has(i)&&dist(traces[0][i].end,traces[0][0].end)<limits.passive-limits.radius)
      else assert(point(r.end)&&Number.isInteger(r.hit)&&r.hit>=0&&r.hit<=horizon)
    }
  }
}

// A matched goal pair is more informative than two interchangeable destinations.
export function incompatible(a,b){
  return dist(a.goal.center,b.goal.center)>2*limits.radius&&
    a.wins.every(i=>b.wins.every(j=>actions[i][0]!==actions[j][0]))
}

export function select(cache,{mesh,bodies}){
  validateCache(cache)
  const choices=candidates(cache)
  if(!choices.length)return {qualified:0,tasks:[]}
  const arenas=rates.map(h=>new CurrentArena(mesh,undefined,h/hz))
  const passed=[]
  try{
    for(const candidate of choices){
      const valid=certify(candidate,cache,arenas,bodies)
      if(!valid)continue
      const other=passed.find(task=>incompatible(task,valid))
      if(other)return {qualified:choices.length,tasks:[other,valid]}
      passed.push(valid)
    }
    return {qualified:choices.length,tasks:passed.slice(0,1)}
  }finally{for(const arena of arenas)arena.free()}
}

