// Use only the existing development partition. No benchmark regeneration.
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'

const python=fileURLToPath(new URL('../../../.venv/'+(process.platform==='win32'?'Scripts/python.exe':'bin/python'),import.meta.url))
const options={cwd:fileURLToPath(new URL('.',import.meta.url)),stdio:'inherit',windowsHide:true,
  env:{...process.env,OPENBLAS_NUM_THREADS:'1'}}
const check=process.argv.includes('--check')
if(process.argv.includes('--profile-goals')){
  execFileSync(python,['-B','-u','goal_profile.py',...(check?['--check']:[])],options)
  process.exit(0)
}
if(process.argv.includes('--goals')){
  // Requires existing development predictions. Never rebuild the candidate pool here.
  const run=(script,...args)=>execFileSync(python,['-B','-u',script+'.py',...args,...(check?['--check']:[])],options)
  run('goal_checks')
  for(const engine of ['rapier','mujoco'])run('goal_replay',engine)
  run('goal_predictions')
  run('goal_report')
  run('goal_risk')
  run('goal_stability')
  await import('./goal_view.mjs')
  process.exit(0)
}
if(!process.argv.includes('--view')){
  for(const backend of ['rapier','mujoco','shared']){
    execFileSync(python,['-B','-u','baselines.py',backend,...(check?['--smoke']:[])],options)
  }
  execFileSync(python,['-B','-u','baseline_report.py',...(check?['--check']:[])],options)
}
const dir=new URL('../../../docs/evidence/afterimage-general/',import.meta.url)
const read=name=>readFileSync(new URL(name,import.meta.url),'utf8').replaceAll('\r\n','\n')
const theme=read('view.html').split('<style>')[1].split('</style>')[0]
const {runs}=JSON.parse(read(new URL('development-baselines.json',dir)))
const view=read('development.html').replace('/*THEME*/',()=>theme)
  .replace('/*DATA*/{}',()=>JSON.stringify(runs).replaceAll('<','\\u003c'))
const dest=new URL('development.html',dir)
if(check)assert(read(dest)===view,'Stale development dashboard')
else writeFileSync(dest,view)
