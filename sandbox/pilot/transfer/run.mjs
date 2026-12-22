import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {existsSync} from 'node:fs'
import {cache,load} from './panel.mjs'

const py=fileURLToPath(new URL('../../../.venv/'+(process.platform==='win32'?'Scripts/python.exe':'bin/python'),import.meta.url))
const options={cwd:fileURLToPath(new URL('.',import.meta.url)),stdio:'inherit',windowsHide:true,
  env:{...process.env,OPENBLAS_NUM_THREADS:'1'}}
const node=(...args)=>execFileSync(process.execPath,args,options)
const python=(...args)=>execFileSync(py,['-B','-u',...args],options)
const mode=process.argv[2]
if(mode==='assets'){
  python('assets.py')
}else if(mode==='build'){
  node('panel.mjs','--build')
  node('labels.mjs')
  python('dataset.py')
  python('checks.py')
}else if(mode==='train'){
  python('checks.py')
  python('train.py')
  node('select.mjs')
}else if(mode==='miss-data'){
  node('miss_labels.mjs',...(process.argv.includes('--resume')?['--resume']:[]))
}else if(mode==='miss-train'){
  python('miss_train.py')
}else if(mode==='generator-data'){
  node('generator_data.mjs',...(process.argv.includes('--resume')?['--resume']:[]))
}else if(mode==='generator-train'||mode==='diversity-train'){
  const args=mode==='diversity-train'?['--diversity']:[]
  python('generator_train.py',...args)
  node('generator_select.mjs',...args)
}else if(mode==='selection'||mode==='selection-check'){
  const check=mode==='selection-check'
  const flags=check?['--check']:[]
  node('selection_cases.mjs')
  node('selection_diagnosis.mjs',...flags)
  node('selection_probes.mjs',...flags)
  if(!check)node('selection_benchmark.mjs',...(process.argv.includes('--resume')?['--resume']:[]))
  node('selection_benchmark.mjs','--verify')
  if(!check)node('selection_control.mjs')
  node('selection_control.mjs','--verify')
  python('selection_report.py',...flags)
  node('selection_view.mjs')
}else if(['generator','generator-check','diversity','diversity-check'].includes(mode)){
  const check=mode.endsWith('-check')
  const diversity=mode.startsWith('diversity')
  const args=diversity?['--diversity']:[]
  const flag=diversity?'--diversity':'--generator'
  if(!check)node('guided.mjs',flag,...(process.argv.includes('--resume')?['--resume']:[]))
  node('guided.mjs',flag,'--verify')
  node('generator_control.mjs',...args)
  python('generator_report.py',...args,...(check?['--check']:[]))
  if(!diversity)node('generator_examples.mjs')
  node('miss_view.mjs',flag)
}else if(['guided','guided-check','miss','miss-check'].includes(mode)){
  const args=mode.startsWith('miss')?['--miss']:[]
  const check=mode.endsWith('-check')
  if(!check)node('guided.mjs',...args,...(process.argv.includes('--resume')?['--resume']:[]))
  node('guided.mjs',...args,'--verify')
  python('guided_report.py',...args,...(check?['--check']:[]))
  if(args.length)node('miss_view.mjs')
}else if(['development','evaluate','check','verify'].includes(mode)){
  const args=['evaluate','verify'].includes(mode)?['--evaluate']:[]
  if(!existsSync(new URL('worlds.json',cache)))throw Error('Run npm run build:transfer first.')
  load()
  const replayOnly=['check','verify'].includes(mode)
  if(!replayOnly)node('bench.mjs',...args,...(process.argv.includes('--resume')?['--resume']:[]))
  node('verify.mjs',...args)
  python('report.py',...args,...(replayOnly?['--check']:[]))
  if(args.length){
    python('audit_fit.py')
    node('swap.mjs')
    node('selection.mjs')
    node('viewer.mjs')
  }
}else throw Error('Unknown transfer mode. See the scripts in sandbox/package.json.')
