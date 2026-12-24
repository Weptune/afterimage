// Forecasts beside what Rapier did, on training worlds, along the real search path.
// node collect-trust.mjs out from count [weights]
import {readFileSync,appendFileSync,existsSync} from 'node:fs'
import {ready,freezeWorld,simulate} from './lab.mjs'
import {worlds,worldGoals} from './families.mjs'
import {LaunchSearch,unpackModel,notCovered} from '../src/world-model.js'
import {automaticLimits} from '../src/planner.js'
const [out,from,count,weights]=process.argv.slice(2)
await ready
const net=weights?unpackModel(JSON.parse(readFileSync(weights))):null
const done=new Set(existsSync(out)?readFileSync(out,'utf8').trim().split('\n').map(l=>JSON.parse(l).key):[]),until=Date.now()+560e3
for(const w of worlds('train',Number(from),Number(count)))for(const {goal,text} of worldGoals(w,2)){
  const key=w.id+'|'+text
  if(done.has(key)||notCovered(w.world,goal))continue
  if(Date.now()>until)process.exit(0)
  const f=freezeWorld(w.world,w.actor,goal),p={seconds:w.seconds,...automaticLimits(w.world,goal,w.seconds)}
  const s=new LaunchSearch(w.world,w.actor,goal,p,{net,trust:null}),rows=[],log=[]
  const check=(vel,x)=>{const r=simulate(f,{id:1,vel},w.seconds);const ok=r.score.pass&&[2,4].every(q=>simulate(f,{id:1,vel},w.seconds,false,q).score.pass);log.push([...x].map(v=>Number(v.toFixed(3))).concat(ok?1:0));return r}
  for(let k=0;k<8&&log.length<20;k++)for(const a of s.next(4,rows))if(a.forecast)rows.push(check(a.vel,a.forecast.x))
  for(let k=0;k<6&&s.pool.length;k++){const [c]=s.pool.splice(Math.floor(((k*7919+13)%101)/101*s.pool.length),1);check(c.vel,c.x)}
  appendFileSync(out,JSON.stringify({key,seed:w.seed,rows:log})+'\n')
}
