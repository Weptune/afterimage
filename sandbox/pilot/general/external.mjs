// Precommitted external inputs. No training, no procedural final-panel reads.
import {execFileSync} from 'node:child_process'
import {readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
const cwd=fileURLToPath(new URL('.',import.meta.url))
const python=fileURLToPath(new URL('../../../.venv/'+(process.platform==='win32'?'Scripts/python.exe':'bin/python'),import.meta.url))
const check=process.argv.includes('--check')
const run=(bin,...args)=>execFileSync(bin,args,{cwd,stdio:'inherit',windowsHide:true,
  env:{...process.env,OPENBLAS_NUM_THREADS:'1'}})
const py=(file,...args)=>run(python,'-B','-u','external_'+file+'.py',...args)
if(!process.argv.includes('--view')){
  if(!check){
    py('sources')
    run(process.execPath,'external_mesh.mjs','--screen','--generate')
    py('data')
    py('run',...(process.argv.includes('--resume')?['--resume']:[]))
    py('run','--complete',...(process.argv.includes('--resume')?['--resume']:[]))
  }
  py('report',...(check?['--check']:[]))
}
const dir=new URL('../../../docs/evidence/afterimage-general/',import.meta.url)
const read=(name,base=import.meta.url)=>readFileSync(new URL(name,base),'utf8').replaceAll('\r\n','\n')
const {runs}=JSON.parse(read('external-budget.json',dir))
const panel=JSON.parse(read('external-panel.json',dir)).panel
const sources=JSON.parse(read('external-sources.json',dir))
const data={runs:{},excluded:panel.filter(e=>e.excluded)}
for(const [k,r] of Object.entries(runs)){
  const groups={}
  for(const [key,g] of Object.entries(r.groups))
    groups[key]={count:g.count,worlds:g.worlds,arms:g.arms,delta:g.vs_two.top1}
  const files=r.files.map(f=>({
    ...f,source:sources.find(s=>s.id===f.id).url.replace('raw.githubusercontent.com/','github.com/').replace(/(\/[^/]+\/[^/]+)\/([a-f0-9]{40})\//,'$1/blob/$2/')
  }))
  data.runs[k]={...r,groups,files,random:r.groups.all.matchedRandom,vsRandom:r.groups.all.vs_matchedRandom.top1}
}
const theme=read('view.html').split('<style>')[1].split('</style>')[0]
const view=read('external.html').replace('/*THEME*/',()=>theme)
  .replace('/*DATA*/{}',()=>JSON.stringify(data).replaceAll('<','\\u003c'))
if(check)assert(read('external-budget.html',dir)===view,'Stale external dashboard')
else writeFileSync(new URL('external-budget.html',dir),view)
