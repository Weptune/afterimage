import {spawnSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {join} from 'node:path'
import {out} from './load.mjs'
const extra=process.argv.includes('--external')?['external']:[]
function run(name,...args){
  const result=spawnSync(process.execPath,[fileURLToPath(new URL(name+'.mjs',import.meta.url)),...args],{stdio:'inherit'})
  if(result.error)throw result.error
  if(result.status!==0)process.exit(result.status||1)
}
const primary=['reference','dev','test','stress',...extra]
run('build',...primary)
const controls=['nominal','match'].map(method=>{
  const file=join(out,method+'.jsonl')
  run('predict',join(out,'test'),method,file)
  return file
})
for(const split of primary)run('evaluate',split,...(split==='test'?controls:[]))
run('check',...extra)
run('review')

