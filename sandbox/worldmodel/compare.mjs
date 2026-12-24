// Predictions against Rapier on random launches. Use: node compare.mjs split from count launches [weights]
import {readFileSync} from 'node:fs'
import {ready,freezeWorld,simulate} from './lab.mjs'
import {worlds,worldGoals} from './families.mjs'
import {Forecaster,unpackModel} from '../src/world-model.js'
import {automaticLimits,planner} from '../src/planner.js'
import {resolveLiveApertures} from '../src/apertures.js'

const [split='train',from='0',count='40',launches='6',weights]=process.argv.slice(2)
if(!['train','tune'].includes(split))throw Error('Held-out worlds are only read by evaluate.mjs.')
await ready
const net=weights?unpackModel(JSON.parse(readFileSync(weights))):null
const times=[.5,1,2,3,4],cpu=()=>process.cpuUsage().user/1e3
const arms={still:null,ballistic:{net:null,ballistic:true},written:{net:null},...(net?{learned:{net}}:{})}
const err=Object.fromEntries([...Object.keys(arms),'rapier480'].map(k=>[k,times.map(()=>[])]))
const table=Object.fromEntries([...Object.keys(arms),'rapier480'].map(k=>[k,{tp:0,fp:0,fn:0,tn:0,ms:0,runs:0,hit:0,miss:0,extra:0}]))
let rapier=0,runs=0
for(const w of worlds(split,Number(from),Number(count)))for(const {goal} of worldGoals(w,1)){
  const f=freezeWorld(w.world,w.actor,goal),p={count:128,seconds:w.seconds,...automaticLimits(w.world,goal,w.seconds)}
  const list=planner(w.world,goal,p)(0,[]).slice(1,1+Number(launches))
  const apertures=resolveLiveApertures(w.world)
  const models=Object.fromEntries(Object.entries(arms).map(([k,a])=>[k,a&&new Forecaster(w.world,w.actor,goal,a.net,{...a,apertures})]))
  for(const a of list){
    let t=cpu()
    const real=simulate(f,a,w.seconds)
    rapier+=cpu()-t;runs++
    const fine=simulate(f,a,w.seconds,false,4)
    const add=(k,row)=>{
      times.forEach((s,j)=>{
        const i=3*Math.round(s*30)
        if(i<real.path.length)err[k][j].push(Math.hypot(...[0,1,2].map(d=>row.path[i+d]-real.path[i+d])))
      })
      if(!row.score)return
      const q=table[k],r=real.score.pass,g=row.score.pass
      q[r?g?'tp':'fn':g?'fp':'tn']++
      const A=new Set(real.hits.map(h=>h[0])),B=new Set(row.hits.map(h=>h[0]))
      for(const x of A)B.has(x)?q.hit++:q.miss++
      for(const x of B)if(!A.has(x))q.extra++
    }
    add('rapier480',fine)
    for(const [k,m] of Object.entries(models)){
      if(!m){const path=new Float32Array(real.path.length);for(let i=0;i<path.length;i++)path[i]=real.path[i%3];add(k,{path});continue}
      t=cpu()
      const row=m.run(a.vel,w.seconds)
      table[k].ms+=cpu()-t;table[k].runs++
      if(row)add(k,row)
    }
  }
}
const q=(v,p)=>{const s=[...v].sort((a,b)=>a-b);return s.length?s[Math.floor(p*(s.length-1))]:NaN}
console.log(split,'launches',runs,'Rapier ms',(rapier/runs).toFixed(1))
for(const k of Object.keys(err)){
  const t=table[k]
  console.log(k.padEnd(10),'median m',err[k].map(v=>q(v,.5).toFixed(2)).join(' '),'| mean',err[k].map(v=>(v.reduce((a,b)=>a+Math.min(b,20),0)/v.length).toFixed(2)).join(' '),
    t.tp+t.fn+t.fp+t.tn?`| goal tp ${t.tp} fn ${t.fn} fp ${t.fp} tn ${t.tn} | contacts P ${(t.hit/(t.hit+t.extra)).toFixed(2)} R ${(t.hit/(t.hit+t.miss)).toFixed(2)}`:'',
    t.runs?`| ${(t.ms/t.runs).toFixed(2)} ms`:'')
}
