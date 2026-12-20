// Run serial, paired searches over the same HTTP boundary as the native panel.
import {spawn,execFileSync} from 'node:child_process'
import {once} from 'node:events'
import {writeFileSync,readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {compileScenario} from './src/scenario.js'

const python=process.platform==='win32'?'../.venv/Scripts/python.exe':'../.venv/bin/python'
const script="import sys;sys.path.insert(0,'mujoco_native');from search_panel import *;sources();print(json.dumps(dict(panel=PANEL,arms=ARMS,seeds=SEEDS,budget=BUDGET,stages=STAGES)))"
const plan=JSON.parse(execFileSync(python,['-B','-c',script]))
const {panel,arms,seeds,budget,stages}=plan
const properties=process.argv.includes('--properties')
const prefix=properties?'properties-':''
const port=process.env.MJ_BENCH_PORT||'4291'
const origin='http://127.0.0.1:'+port
const server=spawn(process.execPath,['serve.mjs'],{env:{...process.env,PORT:port},windowsHide:true,stdio:['ignore','pipe','inherit']})
async function call(op,params={},session){
  const response=await fetch(origin+'/api/mujoco',{method:'POST',
    headers:{origin,'Content-Type':'application/json','X-Afterimage':'mujoco'},body:JSON.stringify({op,session,...params})})
  const r=await response.json()
  if(!response.ok)throw Error(op+' '+r.error)
  return r
}
const elapsed=t=>Math.round((performance.now()-t)*100)/100
const report={plan,imports:{},runs:[]}
const path='../docs/evidence/afterimage-scenario-v2/'+prefix+'runs.json'
const output=()=>writeFileSync(path,JSON.stringify(report)+'\n')
const checkpoint='test-output/scenario-v2.partial.json'
try{
  assert(await Promise.race([once(server.stdout,'data'),once(server,'exit').then(()=>false)]))
  let pair=0
  for(const [world,cases] of Object.entries(panel)){
    const root=world+'.xml'
    const files=[root,'common/skybox.xml','common/visual.xml','common/materials.xml'].map(name=>
      ({name,data:readFileSync('test-output/scenarios/'+name).toString('base64')}))
    const begin=performance.now()
    const {model,session}=await call('open',{root,files})
    report.imports[world]={ms:elapsed(begin),dt:model.dt,version:model.version,actuators:model.actuators.length}
    const request=(op,q)=>call(op,q,session)
    try{
      async function run([steps,prompt],strategy,seed,cold){
        await request('reset',{key:-1})
        const t=performance.now()
        const {goal:{rules}}=compileScenario(prompt,{engine:'mujoco',model})
        const method=properties&&strategy==='v2'?'properties':strategy
        let r=await request('plan',{strategy:method,rules,steps,start:0,mode:'direct',kp:42,kd:9,seed,budget,stages})
        while(!r.done)r=await request('more')
        const searchMs=elapsed(t)
        let proof
        if(r.found){
          const {verification,frames,recipe}=await request('accept',{stride:Math.max(1,Math.round(1/(60*model.dt)))})
          assert(verification.ok&&verification.goal.ok)
          const {qpos,qvel,act}=frames.at(-1)
          proof={verification,recipe,qpos,qvel,act}
        }else await request('stop')
        const ms=elapsed(t)
        assert(r.proposed<=budget&&r.tried<=r.proposed)
        assert.equal(r.strategy,method)
        if(strategy==='v2'&&!r.baseline?.ok)assert(r.screen?.weights)
        report.runs.push({world,prompt,steps,seed,cold,strategy,method,ms,searchMs,
          proposed:r.proposed,verifiedTrials:r.tried,hold:r.baseline?.ok,unstable:r.unstable,
          screen:r.screen,best:r.best,solved:!!proof,proof})
      }
      // Each imported model has a new Python worker. Warm each code path once,
      // recording those first searches separately. Native goes before CUDA startup.
      for(const arm of arms)await run(cases[0],arm,seeds[0],true)
      for(const c of cases)for(const seed of seeds){
        for(let i=0;i<arms.length;i++)await run(c,arms[(pair+i)%arms.length],seed,false)
        pair++
      }
      console.log(world,...arms.map(a=>{
        const rows=report.runs.filter(r=>r.world===world&&r.strategy===a&&!r.cold)
        return a+' '+rows.filter(r=>r.solved).length+'/'+rows.length+' in '+Math.round(rows.reduce((v,r)=>v+r.ms,0))+' ms'
      }))
      writeFileSync(checkpoint,JSON.stringify(report))
    }finally{await request('close')}
  }
  output()
}finally{server.kill()}
execFileSync(python,['-B','mujoco_native/verify_search.py',prefix],{stdio:'inherit'})

