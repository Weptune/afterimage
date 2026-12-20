import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {forecast} from '../src/learned.js'
import {fixture,snapshot} from './scenes.mjs'
import {shotFrame} from '../src/shot-features.js'
import {planner} from '../src/planner.js'
import {make} from '../src/world.js'
import {initPhysics} from '../src/physics.js'
import {simulate} from '../src/branches.js'
import assert from 'node:assert/strict'
const root='test-output/frozen-audit/'
const load=name=>JSON.parse(readFileSync(root+name+'.json'))
const info=load('manifest')
assert.equal(info.hash,createHash('sha256').update(readFileSync('src/shot-model.json')).digest('hex'))
const sum=a=>a.reduce((s,x)=>s+x,0),count=(rows,f)=>rows.filter(f).length
const avg=a=>sum(a)/a.length
const round=x=>Number(x.toFixed(5))
const median=a=>a.slice().sort((a,b)=>a-b)[Math.floor(a.length/2)]

// Exact paired two-sided sign test on discordant layouts, no independence
// assumption about the 127 correlated launches within a layout.
function paired(rows,a,b,at=16){
  const ok=(r,m)=>r.groups[m].first>0&&r.groups[m].first<=at
  const left=count(rows,r=>ok(r,a)&&!ok(r,b)),right=count(rows,r=>ok(r,b)&&!ok(r,a))
  const n=left+right
  let p=2**-n,s=p
  for(let i=1;i<=Math.min(left,right);i++){p*=(n-i+1)/i;s+=p}
  return {a,b,at,left,right,p:Math.min(1,Number((2*s).toPrecision(4)))}
}
function calibration(c){
  const brier=k=>round(avg(c.map(x=>(x[k]-x[k+2])**2)))
  const success=c.filter(x=>x[0]&&!x[1])
  return {n:c.length,pass:success.length,brierHit:brier(0),brierWall:brier(1),
    meanOnSuccess:round(avg(success.map(x=>x[2]*(1-x[3])))),
    successesPredictedBlocked:count(success,x=>x[3]>.5),
    successesPredictedMiss:count(success,x=>x[2]<.5),
    directClear:count(success,x=>x[4]<=0&&!x[6]),
    speedOverwhelms:count(success,x=>x[2]*(1-x[3])<.003*x[7])}
}
function summarize(rows){
  const output={layouts:rows.length,methods:{}}
  for(const m in rows[0].groups){
    const g=rows.map(r=>r.groups[m])
    const selected=rows[0].candidates?rows.flatMap(r=>r.groups[m].ids.map(id=>r.candidates[id-1])):null
    output.methods[m]={first:count(g,r=>r.first===1),raw7:selected?count(g,r=>r.raw&&r.raw<=7):undefined,
      kept7:count(g,r=>r.first&&r.first<=7),solved:count(g,r=>r.first),totalWins:sum(g.map(r=>r.hits)),
      ...(selected?{}:{medianMinGap:round(median(g.map(r=>r.minGap))),avgEndpointCells:round(avg(g.map(r=>r.cells))),
        medianBestSpeed:round(median(g.filter(r=>r.first).map(r=>r.speed)))}),
      firstRoundWins:selected?count(selected,x=>x[0]&&!x[1]):undefined,
      firstRoundBlocked:selected?count(selected,x=>x[1]):undefined,
      firstRoundCleanMiss:selected?count(selected,x=>!x[1]&&!x[0]):undefined}
  }
  output.paired=[...[1,7,16].map(k=>paired(rows,'geometry','learned',k)),
    ...Object.keys(rows[0].groups).slice(2).map(m=>paired(rows,m,'learned'))]
  if(rows[0].groups.mixed)output.paired.push(paired(rows,'mixed','geometry'),paired(rows,'geometryRaw','geometry'),
    paired(rows,'geometryRaw','noSpacing'),paired(rows,'geometryNeither','neither'),paired(rows,'neither','geometry'))
  if(rows[0].candidates){
    output.bankSolvable=count(rows,r=>r.groups.learned.raw)
    output.all=calibration(rows.flatMap(r=>r.candidates))
    output.first47=calibration(rows.flatMap(r=>r.candidates.slice(0,47)))
    output.later80=calibration(rows.flatMap(r=>r.candidates.slice(47)))
    output.outsideTrainingRange=count(rows,r=>r.layout.some((x,i)=>x<ranges[i][0]||x>ranges[i][1]))
  }
  return output
}
const train=[],validation=[],layouts=[]
const featuresPath='test-output/features.json'
if(existsSync(featuresPath)){
  for(const [i,...features] of JSON.parse(readFileSync(featuresPath))){
    const input=features.slice(0,32)
    const {hit,barrier}=forecast({input})
    if(i<160&&train.length%48===0)layouts.push([input[9],input[12]*2,input[13]*2,input[24]*2,input[25]*2])
    ;(i<160?train:validation).push([features[32],features[33],hit,barrier,input[16],input[28],
      +(input[28]<0&&input[27]<input[15]),Math.hypot(...input.slice(5,8))])
  }
  assert.equal(train.length,7680)
  assert.equal(validation.length,1536)
}else{
  for(let i=0;i<160;i++){
    const {scene,goal}=fixture(10000+i)
    const input=shotFrame(scene,goal).features([0,0,0]).input
    layouts.push([input[9],input[12]*2,input[13]*2,input[24]*2,input[25]*2])
  }
}
const ranges=layouts[0].map((_,i)=>[Math.min(...layouts.map(x=>x[i])),Math.max(...layouts.map(x=>x[i]))])
const result={info,ranges,train:train.length?calibration(train):null,validation:validation.length?calibration(validation):null}
let baseSeeds
for(const name of ['standard','stress','base','target','wall','both','check','checkStandard']){
  const rows=load(name)
  if(name==='base')baseSeeds=rows.map(r=>r.seed)
  if(['target','wall','both'].includes(name))assert.deepEqual(rows.map(r=>r.seed),baseSeeds)
  if(name==='check'||name==='checkStandard')assert(rows.every(r=>r.seed>=2100000000))
  const ref='test-output/benchmark'+(name==='stress'?'-hard':'')+'.json'
  if(['standard','stress'].includes(name)&&existsSync(ref)){
    const original=JSON.parse(readFileSync(ref)).runs
    for(const [i,r] of rows.entries()){
      assert.equal(r.seed,original[i].seed)
      for(const [j,m] of ['geometry','learned'].entries()){
        const old=original[i].results[j+2]
        assert.equal(r.groups[m].first,old.first||0)
        assert.equal(r.groups[m].hits,old.hits)
      }
    }
  }
  result[name]=summarize(rows)
  console.log(name,rows.length,result[name].paired[2])
}
result.disagreements=load('stress').filter(r=>!!r.groups.geometry.first!==!!r.groups.learned.first).map(r=>{
  const first=Object.fromEntries(Object.entries(r.groups).map(([k,v])=>[k,v.first]))
  const {scene,goal,p}=fixture(r.seed,true)
  const bank=planner(scene,goal,{...p,count:256})(0,[])
  const ids=r.groups.learned.ids
  const inspect=r.candidates.flatMap((x,i)=>{
    if(!(x[0]&&!x[1])&&!ids.includes(i+1))return []
    const vel=bank[i+1].vel
    return [{id:i+1,selected:ids.includes(i+1),values:x,velocity:vel,score:x[2]*(1-x[3])-.003*x[7]}]
  })
  return {seed:r.seed,first,firstValidRank:r.groups.learned.raw,inspect}
})
// Construct a pair of worlds with identical model inputs and different labels.
await initPhysics()
const ex=fixture(80000)
const [ball,target]=ex.scene.items
const origin=ball.pos
const angle=Math.atan2(target.pos[2]-origin[2],target.pos[0]-origin[0])
const gate=make('Box',[(origin[0]+target.pos[0])/2,8,(origin[2]+target.pos[2])/2],
  {dynamic:false,rot:[0,-angle*180/Math.PI,0],size:[.2,16,16],name:'Extra wall'})
const blocked=structuredClone(ex)
blocked.scene.items.push(gate)
const first=snapshot(ex),second=snapshot(blocked)
const cases=planner(ex.scene,ex.goal,{...ex.p,count:256})(0,[]).slice(1)
const variants=[ex,blocked].map(({scene,goal})=>shotFrame(scene,goal))
let changed=0,example
for(const action of cases){
  const [f,g]=variants.map(v=>v.features(action.vel))
  assert.deepEqual(f.input,g.input)
  assert.deepEqual(forecast(f),forecast(g))
  const [a,b]=[first,second].map(w=>simulate(w,action,2))
  if(a.score.pass!==b.score.pass){
    changed++
    example??={action,before:a.hits,after:b.hits}
  }
}
assert(changed>0)
result.blindSpot={seed:80000,actions:cases.length,changed,example}
console.log(result.blindSpot)
writeFileSync(root+'summary.json',JSON.stringify(result,null,2)+'\n')
