// Compare preview shortlists with guided physics at equal Rapier budgets.
import {writeFileSync} from 'node:fs'
import {initPhysics} from '../../src/physics.js'
import {planner} from '../../src/planner.js'
import {previewLaunches,screenReason,checkPlan} from '../../src/gpu-screen.js'
import {cases} from './cases.mjs'
import {connect} from './worker.mjs'

await initPhysics()
const repeats=Number(process.argv[2]||8),budgets=[16,32,128]
const link=connect(),out=[]
for await(const c of cases(repeats)){
  const reason=screenReason(c.world,c.goal,c.assets)
  if(reason)throw Error(c.name+': '+reason)
  const t=performance.now()
  const preview=await previewLaunches(c.world,c.goal,c.assets,{...c.p,count:0},undefined,link.send)
  const elapsed=performance.now()-t,{rows}=preview
  const memo=new Map(),check=a=>{
    const key=a.vel.map(Math.fround).join('/')
    if(!memo.has(key)){
      const t=performance.now(),row=c.check(a)
      memo.set(key,{...row,ms:performance.now()-t})
    }
    return {...memo.get(key),id:a.id}
  }
  // How often a preview agrees with Rapier over an even slice of the previews.
  const sample=rows.filter((r,i)=>i&&i%9===0)
  const truth=sample.map(check)
  const agreement={n:sample.length,predicted:0,actual:0,both:0}
  const errors=[]
  sample.forEach((r,i)=>{
    const a=r.score.pass,b=truth[i].score.pass
    agreement.predicted+=a;agreement.actual+=b;agreement.both+=a&&b
    errors.push(Math.hypot(...[1,2,3].map(j=>r.path.at(-j)-truth[i].path.at(-j))))
  })
  errors.sort((a,b)=>a-b)
  const screened=count=>{
    const {plan}=checkPlan(c.world,c.goal,{...c.p,count},rows),done=plan(0).map(check)
    done.push(...(plan(1,done)??[]).map(check))
    return done
  }
  // Time to a first Rapier-verified change on one thread, including its replay.
  // Checks launches one at a time, up to the editor's largest budget.
  const until=(plan,start=0)=>{
    let ms=start
    const done=[]
    for(let k=0;k<3;k++)for(const a of plan(k,done)??[]){
      const r=check(a)
      done.push(r)
      ms+=r.ms
      if(r.id&&r.score.pass)return {solved:true,ms:ms+r.ms,checks:done.length}
    }
    return {solved:false,ms,checks:done.length}
  }
  const most={...c.p,count:1024}
  const clock={guided:until(planner(c.world,c.goal,most)),screen:until(checkPlan(c.world,c.goal,most,rows).plan,elapsed)}
  const result={name:c.name,repeat:c.repeat,previews:rows.length,passing:rows.filter(r=>r.score.pass).length,
    ms:preview.ms,elapsed,clock,native:sample.length?truth.reduce((s,r)=>s+r.ms,0)/truth.length:0,agreement,median:errors[errors.length>>1],p90:errors[Math.floor(.9*errors.length)],budgets:{}}
  for(const b of budgets){
    const tally=list=>{
      const hit=list.filter(r=>r.id).map(r=>r.score.pass)
      return {passes:hit.filter(Boolean).length,first:hit.indexOf(true)+1}
    }
    const plan=planner(c.world,c.goal,{...c.p,count:b}),tried=[]
    for(let k=0;k<3;k++)tried.push(...plan(k,tried).map(check))
    result.budgets[b]={guided:tally(tried),
      screen:tally(screened(b))}
  }
  out.push(result)
  process.stderr.write('.')
}
link.close()
const names=[...new Set(out.map(r=>r.name))]
const sum=(rows,f)=>rows.reduce((s,r)=>s+f(r),0)
for(const name of [...names,null]){
  const rows=out.filter(r=>!name||r.name===name),a=k=>sum(rows,r=>r.agreement[k])
  console.log((name??'ALL').padEnd(32),'precision',(a('both')/a('predicted')||0).toFixed(3),'recall',(a('both')/a('actual')||0).toFixed(3),
    'base',(a('actual')/a('n')).toFixed(3),'end error',(sum(rows,r=>r.median)/rows.length).toFixed(3),(sum(rows,r=>r.p90)/rows.length).toFixed(3),
    'preview ms',Math.round(sum(rows,r=>r.elapsed)/rows.length),'Rapier ms',(sum(rows,r=>r.native)/rows.length).toFixed(2))
  const mid=v=>v.sort((a,b)=>a-b)[v.length>>1]
  console.log('     time to first solution',...['guided','screen'].map(m=>m+' '+sum(rows,r=>Number(r.clock[m].solved))+'/'+rows.length+' median '+Math.round(mid(rows.map(r=>r.clock[m].ms)))+' ms, total '+Math.round(sum(rows,r=>r.clock[m].ms))+' ms'))
  for(const b of budgets)console.log('   ',String(b).padStart(4),['guided','screen'].map(m=>
    m+' solved '+sum(rows,r=>Number(r.budgets[b][m].passes>0))+'/'+rows.length+' passes '+
    (sum(rows,r=>r.budgets[b][m].passes)/rows.length/(b-1)).toFixed(3)+' first '+
    (sum(rows,r=>r.budgets[b][m].first||b)/rows.length).toFixed(1)).join(' | '))
}
if(process.argv[3])writeFileSync(process.argv[3],JSON.stringify(out))
