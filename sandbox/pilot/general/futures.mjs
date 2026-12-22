// Reproduce the batched-futures study in isolated stages on the same GPU.
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
const cwd=fileURLToPath(new URL('.',import.meta.url))
const python=fileURLToPath(new URL('../../../.venv/Scripts/python.exe',import.meta.url))
const check=process.argv.includes('--check')
const run=(file,...args)=>execFileSync(python,['-B','-u','future_'+file+'.py',...args],
  {cwd,stdio:'inherit',windowsHide:true,env:{...process.env,OPENBLAS_NUM_THREADS:'1'}})
if(!check)for(const stage of ['reference','truth','benchmark','budgets'])run(stage)
run('checks')
for(const stage of ['report','dashboard'])run(stage,...(check?['--check']:[]))
