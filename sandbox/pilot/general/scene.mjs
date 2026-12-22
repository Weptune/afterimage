import {execFileSync} from 'node:child_process'
import {readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'

const cwd=fileURLToPath(new URL('.',import.meta.url))
const python=fileURLToPath(new URL('../../../.venv/'+(process.platform==='win32'?'Scripts/python.exe':'bin/python'),import.meta.url))
const check=process.argv.includes('--check')
const run=(file,...args)=>execFileSync(python,['-B','-u','scene_'+file+'.py',...args],
  {cwd,stdio:'inherit',windowsHide:true,env:{...process.env,OPENBLAS_NUM_THREADS:'1'}})
if(!process.argv.includes('--view')){
  if(!check)for(const step of ['profile','benchmark','control','parity','pairs'])run(step)
  run('report',...(check?['--check']:[]))
}
const evidence=new URL('../../../docs/evidence/afterimage-general/',import.meta.url)
const read=(name,base=import.meta.url)=>readFileSync(new URL(name,base),'utf8').replaceAll('\r\n','\n')
const {rapier,isolated,paired}=JSON.parse(read('scene-cache.json',evidence))
const theme=read('view.html').split('<style>')[1].split('</style>')[0]
const view=read('scene.html').replace('/*THEME*/',()=>theme)
  .replace('/*DATA*/{}',()=>JSON.stringify({rapier,isolated,paired}).replaceAll('<','\\u003c'))
if(check)assert.equal(read('scene-cache.html',evidence),view,'Stale scene dashboard')
else writeFileSync(new URL('scene-cache.html',evidence),view)
