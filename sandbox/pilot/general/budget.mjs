// Development only. Input replays and fixed action forecasts come from goal-selection.
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const python=fileURLToPath(new URL('../../../.venv/'+(process.platform==='win32'?'Scripts/python.exe':'bin/python'),import.meta.url))
const check=process.argv.includes('--check')
const run=(name,...args)=>execFileSync(python,['-B','-u','budget_'+name+'.py',...args,...(check?['--check']:[])],{
  cwd:fileURLToPath(new URL('.',import.meta.url)),stdio:'inherit',windowsHide:true,
  env:{...process.env,OPENBLAS_NUM_THREADS:'1'}})
if(!process.argv.includes('--view')){
  if(check||!process.argv.includes('--profile'))for(const name of ['checks','predictions','report'])run(name)
  if(check||process.argv.includes('--profile')){
    run('profile')
    run('profile','--overlap')
  }
}
const dir=new URL('../../../docs/evidence/afterimage-general/',import.meta.url)
const read=(name,base=import.meta.url)=>readFileSync(new URL(name,base),'utf8').replaceAll('\r\n','\n')
const metrics=JSON.parse(read('adaptive-budget.json',dir))
const timing=JSON.parse(read('budget-timing.json',dir))
const overlap=JSON.parse(read('budget-overlap.json',dir))
for(const run of [timing,overlap]){
  for(const [policy,hash] of Object.entries(run.submissions))assert.equal(hash,metrics.files[policy])
}
const data={}
for(const [engine,r] of Object.entries(metrics.runs)){
  const groups=Object.fromEntries(Object.entries(r.groups).map(([k,g])=>[k,{
    count:g.count,changes:g.changes,arms:Object.fromEntries(Object.entries(g.arms).map(([name,a])=>
      [name,{top1:a.top1,top3:a.top3,regret:a.regret}]))}]))
  data[engine]={groups,budget:r.budget,timing:timing.summary[engine],overlap:overlap.summary[engine]}
}
const theme=read('view.html').split('<style>')[1].split('</style>')[0]
const view=read('budget.html').replace('/*THEME*/',()=>theme)
  .replace('/*DATA*/{}',()=>JSON.stringify(data).replaceAll('<','\\u003c'))
if(check)assert(read('adaptive-budget.html',dir)===view,'Stale budget dashboard')
else writeFileSync(new URL('adaptive-budget.html',dir),view)
