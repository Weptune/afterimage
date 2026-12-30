// Runs the test suites and prints one summary at the end.
//   npm test                    every suite that can run on this machine
//   npm run test:fast           the short suites, about 2 minutes
//   npm test -- --jobs 2        two suites at a time
//   npm test -- claims goal     only these suites
// On a slow or busy computer, set AFTERIMAGE_TEST_PATIENCE=3 to wait three times as long for each step.
// A suite whose Python packages or files are missing is skipped, and the summary says why.
// --no-skip counts it as a failure. CI uses that. So does asking for the suite by name.
import {spawn,spawnSync} from 'node:child_process'
import {createWriteStream,existsSync,mkdirSync,readdirSync,readFileSync,rmSync,statSync} from 'node:fs'
import {join} from 'node:path'
import {fileURLToPath} from 'node:url'
import {python} from './test-env.mjs'

const here=fileURLToPath(new URL('.',import.meta.url))
const fast=['release','interchange','interchange.browser','physics','ramp-preflight','scene','systems','effects','scene-writers','claims',
  'claims-honesty','claims-calibration','claims-requirements','structured-goals','scene-input','unfamiliar','benchmark-faithfulness','flip-search','mechanisms','futures-core','futures-evidence','futures-discovery','futures-active-probe','futures-structure','futures-robust-fit','futures-causal-graph','futures-mcp']
const full=['test','explore','goal','builder','procedural-verify','scene-ir','goal-checks','ai-flow','showcase','find-one','plan-search','plan-view','plan-action','design-search','design-panel','first-visit','engine','mcp','solids','understand','opened','opened-tools','learn','film','futures-integrity','futures-branch-trust','futures-lab','futures-e2e','futures-cross-env']
const native={workspace:['numpy','torch','mujoco'],warehouse:['numpy'],'warehouse-comparison':['numpy','torch'],mujoco:['mujoco','gymnasium'],hidden:['mujoco','gymnasium','torch']}
// Outside the folders that the README tells people to download.
const outside={test:'docs/evidence/afterimage-world-search'}
// These need hardware, weights or downloads that a normal checkout does not have. Run them by hand.
const manual={v2:'needs an NVIDIA GPU and the V2 weights. Run npm run test:v2',
  planning:'needs an NVIDIA GPU and the V2 weights. Run npm run test:planning',
  screen:'needs an NVIDIA GPU. Run npm run test:screen',
  scenario:'downloads DeepMind Control models. Run npm run test:scenarios'}

const stop=message=>{console.error(message);process.exit(2)}
// Film has three independent groups, each with its own log and the same timeout.
// Keep "film" as the public command for running the whole suite.
const filmGroups = {
  'film-core': ['world', 'strings', 'track', 'arms', 'ramp', 'course', 'blind'],
  'film-playback': ['playback'],
  'film-planning': ['planning'],
}
const file=name=>Object.hasOwn(filmGroups, name)?'film.test.mjs':name==='test'?'test.mjs':name+'.test.mjs'
const known=[...fast,...full,...Object.keys(native),...Object.keys(manual)]
const missing=known.filter(name=>!existsSync(join(here,file(name))))
if(missing.length)stop('Listed in run-tests.mjs but not found: '+missing.map(file).join(', '))
const unlisted=readdirSync(here).filter(f=>f.endsWith('.test.mjs')).map(f=>f.slice(0,-9)).filter(name=>!known.includes(name))

let jobs=1,quick=false,noSkip=false
const picked=[],args=process.argv.slice(2)
while(args.length){
  const arg=args.shift()
  if(arg==='--fast')quick=true
  else if(arg==='--no-skip')noSkip=true
  else if(arg==='--jobs'||arg.startsWith('--jobs=')){
    jobs=Number(arg==='--jobs'?args.shift():arg.slice(7))
    if(!Number.isInteger(jobs)||jobs<1)stop('--jobs needs a whole number of 1 or more.')
  }else{
    const name=arg.replace(/(\.test)?\.mjs$/,'')
    if(!known.includes(name)&&!unlisted.includes(name)&&!Object.hasOwn(filmGroups,name))stop('Unknown option or suite: '+arg+'\nSuites: '+[...known,...unlisted].join(', '))
    picked.push(name)
  }
}

if(picked.length)noSkip=true

const skipped=[]
const canImport=modules=>existsSync(python)&&
  spawnSync(python,['-c','import '+modules.join(',')],{windowsHide:true,timeout:120000}).status===0
// New suites run in the full set until someone lists them.
const requested=(picked.length?picked:quick?fast:[...fast,...full,...unlisted,...Object.keys(native),...Object.keys(manual)]).filter(name=>{
  if(manual[name]&&!picked.length){skipped.push([name,manual[name]]);return false}
  if(outside[name]&&!existsSync(join(here,'..',outside[name]))){
    skipped.push([name,'needs a folder outside sandbox. Run git sparse-checkout add '+outside[name],noSkip])
    return false
  }
  if(!native[name]||canImport(native[name]))return true
  skipped.push([name,'needs Python with '+native[name].join(', ')+'. Looked for '+python,noSkip])
  return false
})

const chosen=[...new Set(requested.flatMap(name => name === 'film' ? Object.keys(filmGroups) : [name]))]
const output=join(here,'test-output')
mkdirSync(output,{recursive:true})
for(const name of readdirSync(output)){
  const path=join(output,name)
  if(name.startsWith('run-')&&Date.now()-statSync(path).mtimeMs>864e5)rmSync(path,{recursive:true,force:true})
}
const folder=join(output,'run-'+new Date().toISOString().replace(/\D/g,'').slice(0,14)+'-'+process.pid)
mkdirSync(folder,{recursive:true})

const windows=process.platform==='win32'
const active=new Set()
// A suite can own a browser, a server and Python, so stop the whole group.
function end(child,signal='SIGKILL'){
  if(windows)spawnSync('taskkill',['/pid',String(child.pid),'/T','/F'],{windowsHide:true,stdio:'ignore'})
  else try{process.kill(-child.pid,signal)}catch{}
}
for(const signal of ['SIGINT','SIGTERM'])process.on(signal,()=>{
  for(const child of active)end(child)
  console.error('\nStopped. No result.')
  process.exit(130)
})

const limit=20*60*1000
function run(name){
  return new Promise(done=>{
    const log=join(folder,name+'.log'),sink=createWriteStream(log),start=performance.now()
    const child=spawn(process.execPath,[file(name),...(filmGroups[name] ?? [])],{cwd:here,detached:!windows,windowsHide:true,stdio:['ignore','pipe','pipe'],
      env:{...process.env,AFTERIMAGE_TEST_OUT:join(folder,name),AFTERIMAGE_PYTHON:python,
        AFTERIMAGE_TEST_PATIENCE:process.env.AFTERIMAGE_TEST_PATIENCE||String(jobs)}})
    active.add(child)
    let why='',closed=false
    const timer=setTimeout(()=>{why='stopped after 20 minutes';end(child)},limit)
    const finish=(code,signal)=>{
      if(closed)return
      closed=true
      clearTimeout(timer)
      active.delete(child)
      if(!windows)end(child)
      sink.end(()=>done({name,log,seconds:(performance.now()-start)/1000,ok:code===0&&!why,why:why||(signal?'signal '+signal:'exit '+code)}))
    }
    child.stdout.on('data',b=>sink.write(b))
    child.stderr.on('data',b=>sink.write(b))
    child.once('error',e=>{why=e.message;finish(null)})
    child.once('exit',(code,signal)=>setTimeout(finish,200,code,signal))
  })
}

const results=[]
const line=r=>(r.ok?'pass ':'FAIL ')+r.name.padEnd(24)+r.seconds.toFixed(1).padStart(7)+' s'+(r.ok?'':'  '+r.why)
console.log('Running '+chosen.length+' suites, '+jobs+' at a time. Output: '+folder)
const began=performance.now()
async function runQueue(queue,limit){
  await Promise.all(Array.from({length:Math.min(limit,queue.length)},async()=>{
    while(queue.length){
      const result=await run(queue.shift())
      results.push(result)
      console.log(line(result))
    }
  }))
}
// Builder measures browser main-thread stalls against a fixed wall-clock limit.
// Keep other simulations off the same runner while it takes those measurements.
if(jobs>1 && chosen.includes('builder')){
  console.log('Running builder alone before the parallel suites.')
  await runQueue(chosen.filter(name=>name==='builder'),1)
  await runQueue(chosen.filter(name=>name!=='builder'),jobs)
}else await runQueue([...chosen],jobs)

const failed=results.filter(r=>!r.ok),blocked=skipped.filter(s=>s[2])
for(const r of failed){
  console.log('\n--- '+r.name+': last lines of '+r.log)
  console.log(readFileSync(r.log,'utf8').trimEnd().split('\n').slice(-40).map(s=>s.slice(0,600)).join('\n'))
}
console.log('\nSummary')
for(const r of results)console.log('  '+line(r))
for(const [name,why,bad] of skipped)console.log('  '+(bad?'FAIL ':'skip ')+name.padEnd(24)+' '+why)
if(quick&&!picked.length)console.log('  Not in the fast set: '+[...full,...Object.keys(native)].join(', ')+'. Run npm test for these.')
if(unlisted.length&&!picked.length)console.log('  Unlisted: '+unlisted.map(file).join(', ')+
  (quick?' did not run.':' ran with the full set.')+' Add '+(unlisted.length>1?'them':'it')+' to a list in run-tests.mjs.')
console.log('  '+(results.length-failed.length)+' passed, '+failed.length+' failed, '+skipped.length+' skipped in '+
  ((performance.now()-began)/1000).toFixed(0)+' s')
if(failed.length||blocked.length)console.log('\nFailed: '+[...failed.map(r=>r.name),...blocked.map(s=>s[0]+' (skipped)')].join(', '))
process.exitCode=failed.length||blocked.length?1:0
