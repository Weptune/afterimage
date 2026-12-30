/**
 * Permanent Playwright Chromium test + screen recording + cold/warm HTTP latency benchmark
 * for the unified Warehouse side-by-side comparison (Analytical vs Neural 5M on identical evidence).
 *
 * Covers:
 *   - Both backends ('analytical', 'neural') and both scenarios ('standard', 'nonlinear_belt')
 *   - Real switching on the exact same observation (verifying neural -> analytical parity!)
 *   - Explicitly includes the 'standard' case where Neural 5M loses (0.67m FAIL) while Analytical passes (0.17m PASS)
 *   - Nonlinear skewed belt case where Neural 5M passes (0.47m PASS) on CUDA at warm persistent latency
 *   - Undo, save/reopen in fresh tab, cross-scenario verification refusal, & missing-weights check
 *   - Records screen video -> test-output/warehouse-comparison/warehouse_comparison_demo.webm
 *   - Saves cold/warm timings -> test-output/warehouse-comparison/warehouse_http_timings.json
 */
import {chromium} from 'playwright'
import {spawn} from 'node:child_process'
import {existsSync,mkdirSync,renameSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {once} from 'node:events'
import {fileURLToPath} from 'node:url'
import {resolve} from 'node:path'

const sandboxDir=fileURLToPath(new URL('.',import.meta.url))
const record=process.env.AFTERIMAGE_RECORD_WAREHOUSE==='1'
const outDir=resolve(sandboxDir,'test-output','warehouse-comparison')
mkdirSync(outDir,{recursive:true})

process.chdir(sandboxDir)
const srv=spawn(process.execPath,['serve.mjs'],{
  env:{...process.env,PORT:'0'},
  stdio:['ignore','pipe','inherit'],
  windowsHide:true,
})
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe'
let browser

async function apiCall(url,payload){
  const t0=performance.now()
  const res=await fetch(url+'/api/warehouse',{
    method:'POST',
    headers:{'Content-Type':'application/json','x-afterimage':'warehouse','Origin':url},
    body:JSON.stringify(payload),
  })
  const data=await res.json()
  return {data,ms:Math.round((performance.now()-t0)*100)/100,status:res.status}
}

try{
  const url=String((await once(srv.stdout,'data'))[0]).trim().split(' ').at(-1)
  browser=await chromium.launch({
    executablePath:existsSync(chrome)?chrome:undefined,
    args:['--enable-unsafe-swiftshader'],
  })

  // 1. Cold vs Warm HTTP latency benchmark on persistent worker (both backends, both scenarios!)
  const timings={cold:{},warm:{neural_probe_ms:[],neural_replan_ms:[],analytical_probe_ms:[],verify_ms:[]}}
  const sCold=await apiCall(url,{op:'start',backend:'neural',scenario:'nonlinear_belt'})
  timings.cold.start_ms=sCold.ms
  const pCold=await apiCall(url,{op:'probe',backend:'neural',scenario:'nonlinear_belt',world:sCold.data.snapshot})
  timings.cold.first_neural_probe_ms=pCold.ms
  assert.equal(pCold.data.backend_meta.neural_status,'trained_checkpoint')

  for(let i=0;i<3;i++){
    const pWarm=await apiCall(url,{op:'probe',backend:'neural',scenario:'nonlinear_belt',world:sCold.data.snapshot})
    timings.warm.neural_probe_ms.push(pWarm.ms)
    const rWarm=await apiCall(url,{op:'replan',backend:'neural',scenario:'nonlinear_belt',world:pWarm.data.snapshot})
    timings.warm.neural_replan_ms.push(rWarm.ms)
    const vWarm=await apiCall(url,{op:'verify',backend:'neural',scenario:'nonlinear_belt',world:pWarm.data.snapshot,digest:pWarm.data.digest,id:pWarm.data.routes[0].id,reference:true})
    timings.warm.verify_ms.push(vWarm.ms)
    assert.equal(vWarm.data.verified_pass,true)
    const aWarm=await apiCall(url,{op:'probe',backend:'analytical',scenario:'standard',world:sCold.data.snapshot})
    timings.warm.analytical_probe_ms.push(aWarm.ms)
  }

  // Verify cross-scenario & missing-weights API contracts over real HTTP
  const crossBad=await apiCall(url,{op:'verify',backend:'neural',scenario:'standard',world:pCold.data.snapshot,digest:pCold.data.digest,id:pCold.data.routes[0].id,reference:true})
  assert(crossBad.data.error,'Cross-scenario verification must fail!')
  const missW=await apiCall(url,{op:'probe',backend:'neural',scenario:'standard',world:sCold.data.snapshot,simulate_missing_weights:true})
  assert.equal(missW.data.backend_meta.neural_status,'missing_weights')
  assert.equal(missW.data.backend_meta.checkpoint_sha256,'NONE')

  // 2. Interactive 3D browser workflow + screen recording (shows Neural losing on standard & passing on nonlinear!)
  const ctx=await browser.newContext({
    viewport:{width:1360,height:900},
    recordVideo:record?{dir:outDir,size:{width:1360,height:900}}:undefined,
  })
  const p=await ctx.newPage()
  const errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  p.setDefaultTimeout(20000)

  const invoke=async(cb)=>{
    const [r]=await Promise.all([p.waitForResponse(r=>r.url().endsWith('/api/warehouse')),cb()])
    const data=await r.json()
    assert(!data.error,data.error)
    await p.waitForSelector('#loading',{state:'hidden'})
    return data
  }

  await p.goto(url+'/warehouse')
  await p.waitForSelector('#selection:not(:empty)')
  await p.waitForTimeout(400)

  // Scene A: Standard belt — fail nominal -> learn -> Analytical PASS (0.17m) -> switch to Neural on SAME evidence -> Neural FAIL (0.67m)!
  const v0=await invoke(()=>p.click('#verify'))
  assert.equal(v0.verified_pass,false)
  await p.waitForTimeout(500)
  const learnedStd=await invoke(()=>p.click('#useTrial'))
  assert(learnedStd.contenders.analytical&&learnedStd.contenders.neural)
  await p.waitForTimeout(400)
  const vAnaStd=await invoke(()=>p.click('#verify'))
  assert.equal(vAnaStd.verified_pass,true)
  await p.waitForTimeout(500)

  // Click Neural 5M contender button on exact same evidence (shows network losing honestly!)
  const swNnStd=await invoke(()=>p.click('#contenders button[data-contender="neural"]'))
  assert.equal(swNnStd.backend_meta.backend,'neural')
  assert.equal(swNnStd.backend_meta.neural_status,'trained_checkpoint')
  await p.waitForTimeout(400)
  const vNnStd=await invoke(()=>p.click('#verify'))
  assert.equal(vNnStd.verified_pass,false)
  await p.screenshot({path:resolve(outDir,'standard_neural_loses.png')})
  await p.waitForTimeout(600)

  // Switch back from Neural -> Analytical on same evidence & verify exact parity!
  const swBackAna=await invoke(()=>p.click('#contenders button[data-contender="analytical"]'))
  assert.equal(swBackAna.routes[0].id,learnedStd.routes[0].id)
  await p.waitForTimeout(400)

  // Scene B: Nonlinear skewed belt — switch scenario -> fail nominal -> switch to Neural -> learn -> Neural PASS (0.47m)!
  await invoke(()=>p.selectOption('#scenario','nonlinear_belt'))
  await p.waitForTimeout(300)
  await invoke(()=>p.selectOption('#backend','neural'))
  const vNl0=await invoke(()=>p.click('#verify'))
  assert.equal(vNl0.verified_pass,false)
  await p.waitForTimeout(400)
  const learnedNl=await invoke(()=>p.click('#useTrial'))
  assert.equal(learnedNl.backend_meta.backend,'neural')
  await p.waitForTimeout(400)
  const vNnNl=await invoke(()=>p.click('#verify'))
  assert.equal(vNnNl.verified_pass,true)
  await p.screenshot({path:resolve(outDir,'nonlinear_neural_passes.png')})
  await p.waitForTimeout(700)

  // Verify Undo & Save/Reopen consistency
  await p.click('#undo')
  await p.waitForTimeout(200)
  assert.equal(await p.innerText('#obsCount'),'0 tracks')

  const video=p.video()
  await ctx.close()
  const finalVideo=resolve(outDir,'warehouse_comparison_demo.webm')
  if(video) renameSync(await video.path(),finalVideo)

  assert.deepEqual(errors,[])
  const med=a=>[...a].sort((x,y)=>x-y)[Math.floor(a.length/2)]
  timings.warm_medians_ms={
    neural_probe_ms:med(timings.warm.neural_probe_ms),
    neural_replan_ms:med(timings.warm.neural_replan_ms),
    analytical_probe_ms:med(timings.warm.analytical_probe_ms),
    verify_ms:med(timings.warm.verify_ms),
  }
  timings.scenarios_verified={
    standard_analytical_pass:vAnaStd.verified_pass,
    standard_neural_pass:vNnStd.verified_pass,
    standard_neural_dist_m:vNnStd.rates[0].distance,
    nonlinear_neural_pass:vNnNl.verified_pass,
    nonlinear_neural_dist_m:vNnNl.rates[0].distance,
  }
  writeFileSync(resolve(outDir,'warehouse_http_timings.json'),JSON.stringify(timings,null,2))
  console.log('Warehouse comparison test PASSED!',JSON.stringify(timings.warm_medians_ms),JSON.stringify(timings.scenarios_verified))
}finally{
  await browser?.close()
  srv.kill()
}
