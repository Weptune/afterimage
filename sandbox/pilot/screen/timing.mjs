// Warm time to one verified launch, including its replay. Development requests.
// Rapier runs on one worker thread and scoring on the main thread, as in the
// editor's Find one mode. Rendering is excluded. Method order rotates.
import {writeFileSync} from 'node:fs'
import {once} from 'node:events'
import {Worker} from 'node:worker_threads'
import {initPhysics} from '../../src/physics.js'
import {planner} from '../../src/planner.js'
import {previewLaunches,checkPlan,findFirst} from '../../src/gpu-screen.js'
import {cases} from './cases.mjs'
import {connect} from './worker.mjs'

await initPhysics()
const link=connect(),out=[],budgets=[16,1024],names=['guided','preview','combined']
let device
const thread=new Worker(new URL('./rapier-thread.mjs',import.meta.url))
const ask=async q=>{thread.postMessage(q);return (await once(thread,'message'))[0]}
const settle=async()=>{await link.send({op:'screen',scene:'none'})} // drain an abandoned preview
async function trial(c,method,count){
  const p={...c.p,count},start=performance.now()
  let rows=[],source='guided'
  const check=actions=>ask({actions:actions.map(({id,vel})=>({id,vel}))})
  const won=()=>rows.some(r=>r.id&&r.score.pass)
  if(method==='combined'){
    const r=await findFirst(c.world,c.goal,c.assets,p,{check,send:link.send})
    if(r.reason)throw Error(r.reason)
    rows=r.rows
    if(r.previews)source='preview'
  }else{
    let plan=planner(c.world,c.goal,p)
    if(method==='preview'){
      const found=await previewLaunches(c.world,c.goal,c.assets,p,undefined,link.send)
      device=found.device
      plan=checkPlan(c.world,c.goal,p,found.rows).plan
    }
    for(let k=0;k<3&&!won();k++){
      const actions=plan(k,rows)??[]
      for(let i=0;i<actions.length&&!won();i+=8)rows.push(...await check(actions.slice(i,i+8)))
    }
  }
  const row=rows.find(r=>r.id&&r.score.pass)
  if(row&&!await ask({replay:row}))throw Error('Replay differed')
  const ms=performance.now()-start
  if(rows.length>count)throw Error('Over budget')
  await settle()
  return {solved:!!row,ms,checks:rows.length,source}
}
const repeats=Number(process.argv[2]||8)
for await(const c of cases(repeats)){
  await ask({frozen:c.frozen,seconds:c.p.seconds,actions:[]})
  if(!out.length)for(const m of names)await trial(c,m,16)
  const request={name:c.name,repeat:c.repeat,original:c.check({id:0,vel:c.world.items[c.goal.actor].vel}).score.pass}
  for(const b of budgets)for(const k of [0,1,2]){
    const m=names[(k+out.length)%3]
    request[m+b]=await trial(c,m,b)
  }
  out.push(request)
  process.stderr.write('.')
}
link.close()
await thread.terminate()
if(process.argv[3])writeFileSync(process.argv[3],JSON.stringify({device,requests:out}))
const at=(v,q)=>[...v].sort((a,b)=>a-b)[Math.ceil(q*v.length)-1]
console.log(device)
for(const [title,rows] of [['All requests',out],['Without requests the original already meets',out.filter(r=>!r.original)]]){
  console.log(title,rows.length)
  for(const b of budgets)for(const m of names){
    const t=rows.map(r=>r[m+b]),ms=t.map(r=>r.ms),total=ms.reduce((a,x)=>a+x,0),solved=t.filter(r=>r.solved).length
    console.log('  '+String(b).padStart(4),m.padEnd(9),'solved',solved,'median',Math.round(at(ms,.5)),'p90',Math.round(at(ms,.9)),
      'ms, solved within 1 s',t.filter(r=>r.solved&&r.ms<=1000).length,'solves/s',(1000*solved/total).toFixed(2),
      m==='combined'?'used previews '+t.filter(r=>r.source==='preview').length:'')
  }
}
