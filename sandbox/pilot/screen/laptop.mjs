// One command for a CUDA laptop. No training. Writes only to test-output.
import {spawnSync} from 'node:child_process'
import {mkdirSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'

const root=fileURLToPath(new URL('../../',import.meta.url))
const python=fileURLToPath(new URL('../../../.venv/'+(process.platform==='win32'?'Scripts/python.exe':'bin/python'),import.meta.url))
const out=root+'test-output/gpu-laptop/'
mkdirSync(out,{recursive:true})
const env={...process.env,OPENBLAS_NUM_THREADS:'1'}
delete env.AFTERIMAGE_LAUNCH_EMULATOR
const report={started:new Date().toISOString(),steps:[]}
const save=()=>writeFileSync(out+'report.json',JSON.stringify(report,null,2)+'\n')
function step(name,command,args){
  console.log('\n'+name)
  const t=performance.now()
  const r=spawnSync(command,args,{cwd:root,env,windowsHide:true,encoding:'utf8',maxBuffer:64*1024*1024})
  const text=(r.stdout??'')+(r.stderr??'')+(r.error?.message??'')
  report.steps.push({name,ok:r.status===0,seconds:Math.round((performance.now()-t)/100)/10,output:text.slice(-20000)})
  save()
  console.log(text.trim().slice(-6000))
  console.log(r.status===0?'Passed':'FAILED. The other steps still run.')
}
step('1/4 Archived episode at 24 and 256 checks',python,['-B','-u','pilot/screen/archived.py'])
step('2/4 Preview checks and shortlists on this GPU',process.execPath,['pilot/screen/check.mjs'])
step('3/4 Previews against guided physics, about six minutes',process.execPath,['pilot/screen/compare.mjs','8',out+'compare.json'])
step('4/4 Time to one verified launch',process.execPath,['pilot/screen/timing.mjs','8',out+'timing.json'])
console.log('\n'+report.steps.filter(s=>s.ok).length+' of 4 passed. Saved '+out+'report.json')
process.exitCode=report.steps.every(s=>s.ok)?0:1
