import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'

const python=fileURLToPath(new URL('../../../.venv/'+(process.platform==='win32'?'Scripts/python.exe':'bin/python'),import.meta.url))
const run=(script,...args)=>execFileSync(python,['-B','-u',script+'.py',...args],{
  cwd:fileURLToPath(new URL('.',import.meta.url)),stdio:'inherit',windowsHide:true,
  env:{...process.env,OPENBLAS_NUM_THREADS:'1'}})
const check=process.argv.includes('--check')
const flags=check?['--check']:[]
if(!check)run('generate','all',...(process.argv.includes('--resume')?['--resume']:[]))
for(const script of ['build','coverage','diagnose'])run(script,...flags)
run('checks')
execFileSync(process.execPath,['view.mjs'],{cwd:fileURLToPath(new URL('.',import.meta.url)),stdio:'inherit',windowsHide:true})
