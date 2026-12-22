// GPU preview in the editor. Uses the real worker, or the CPU emulation of the
// same kernel when AFTERIMAGE_LAUNCH_EMULATOR points to a compiled library.
import assert from 'node:assert/strict'
import {once} from 'node:events'
import {spawn} from 'node:child_process'
import {chromium} from 'playwright'
import './pilot/screen/check.mjs'

const port=process.env.SCREEN_TEST_PORT||'4398',url='http://127.0.0.1:'+port
const start=async env=>{
  const server=spawn(process.execPath,['serve.mjs'],{env:{...process.env,PORT:port,...env},windowsHide:true,stdio:['ignore','pipe','inherit']})
  await once(server.stdout,'data')
  return server
}
const browser=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
let server=await start({})
try{
  const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.setDefaultTimeout(60000)
  const text=id=>page.locator('#'+id).textContent()
  const search=async(set={})=>{
    for(const [id,value] of Object.entries(set))await page.locator('#'+id).selectOption(value)
    await page.locator('#runBatch').click()
    await page.waitForFunction(()=>!document.querySelector('#applyLaunch').disabled&&!document.querySelector('#runBatch').hidden)
    return text('runStatus')
  }
  await page.goto(url+'/#gpu')
  await page.waitForFunction(()=>document.querySelector('#runStatus')?.textContent.includes('Rapier confirmed'))
  await page.waitForFunction(()=>!document.querySelector('#applyLaunch').disabled)
  console.log(await text('runStatus'))
  assert.match(await text('evidence'),/Goal met · replay verified/)
  assert.match(await text('forecastLabel'),/unchecked.*Mean gap/s)
  // Only launches that Rapier ran may appear.
  await page.locator('#goalShow').selectOption('all')
  assert((await page.locator('.choose').count())<=31)
  if(process.env.SCREEN_SHOT)await page.screenshot({path:process.env.SCREEN_SHOT})
  // Find one settles an easy goal without waiting for the GPU.
  const goal=async t=>page.locator('#goalText').fill(t)
  await page.locator('#firstMode').click()
  assert.match(await search(),/^Verified · Guided physics found it before the GPU preview/)
  // A rarer goal hands over to the previews and stays inside the budget.
  await goal('Hit obstacle 2 then hit the end bumper')
  await page.locator('#runBatch').click()
  await page.waitForFunction(()=>/^(Verified|Limit reached)/.test(document.querySelector('#runStatus').textContent))
  const rare=await text('runStatus')
  console.log(rare)
  assert.match(rare,/^Verified · 4,608 previews .* \d+ \/ 32 futures/)
  assert.match(await text('evidence'),/Goal met · replay verified/)
  assert.match(await text('forecastLabel'),/unchecked/)
  await page.locator('#runBatch').click()
  await page.locator('#cancelBatch').click()
  assert.match(await text('runStatus'),/Stopped/)
  await goal('Hit the end bumper without touching obstacle 1')
  await page.locator('#allMode').click()
  // Stopping mid preview keeps nothing and the next search still works.
  await page.locator('#runBatch').click()
  await page.locator('#cancelBatch').click()
  assert.match(await text('runStatus'),/Stopped/)
  assert.match(await search(),/Rapier confirmed/)
  // Unsupported goals say why and use guided physics.
  await page.locator('#goalText').fill('Land on Landing')
  assert.match(await text('interpretation'),/No GPU preview: resting/)
  assert.match(await search(),/Guided physics, no GPU preview/)
  assert.deepEqual(errors,[])
  // A worker that cannot start must not cost the user the search.
  server.kill()
  await once(server,'exit')
  server=await start({AFTERIMAGE_LAUNCH_EMULATOR:'missing-library'})
  await page.locator('#goalText').fill('Hit the end bumper without touching obstacle 1')
  const fallback=await search()
  console.log(fallback)
  assert.match(fallback,/Guided physics, no GPU preview/)
  assert.match(await text('evidence'),/Goal met · replay verified/)
  await page.locator('#firstMode').click()
  await page.locator('#goalText').fill('Hit obstacle 2 then hit the end bumper')
  await page.locator('#amount').selectOption('512')
  await page.locator('#runBatch').click()
  await page.waitForFunction(()=>/^(Verified|Limit reached)/.test(document.querySelector('#runStatus').textContent))
  console.log(await text('runStatus'))
  assert.match(await text('runStatus'),/^Verified · Guided physics/)
  const denied=await page.request.post(url+'/api/screen',{data:{op:'register'}})
  assert.equal(denied.status(),403)
  assert.deepEqual(errors,[])
}finally{
  await browser.close()
  server.kill()
}
console.log('Editor preview, stop, unsupported goal and fallback checks passed.')
