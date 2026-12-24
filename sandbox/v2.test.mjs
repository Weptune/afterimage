// Run with the local sandbox server. No synthetic responses or test-only app hooks.
import {chromium} from 'playwright'
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import {strict as assert} from 'node:assert'
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {field} from './src/v2.js'
import {field as frozen} from './pilot/gen2/solver.mjs'

const port=process.env.V2_TEST_PORT||'4287'
const url='http://127.0.0.1:'+port
const report={calls:[],scenes:[]}
mkdirSync('test-output/v2',{recursive:true})
const browser=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
const server=spawn(process.execPath,['serve.mjs'],{env:{...process.env,PORT:port},windowsHide:true,stdio:['ignore','pipe','inherit']})
const ready=Promise.race([once(server.stdout,'data'),once(server,'exit').then(()=>false)])
const page=await browser.newPage({viewport:{width:1440,height:900},acceptDownloads:true})
const errors=[]
page.on('pageerror',e=>{console.error(e);errors.push(e.message)})
page.on('response',async response=>{
  if(!response.url().endsWith('/api/v2'))return
  const q=response.request().postDataJSON()
  const result=await response.json()
  if(result.error)console.error(result.error)
  if(q.op!=='predict'||!result.program)return
  const {program,device,ms,parameters,weights,peakMiB}=result
  for(const r of program.rules){
    const args=[r,[1,1,0],[1.5,0,2],[-1,2,3],[2,-3,10]]
    assert.deepEqual(field(...args),frozen(...args))
  }
  assert.deepEqual(Object.keys(q).sort(),['nominal','observed','op','plan','scene'])
  assert(q.observed.length===18&&q.nominal.length===18)
  assert(device.includes('3050')&&parameters===5240848)
  report.calls.push({device,ms,peakMiB,weights,parameters,nodes:q.scene.nodes.length,triangles:q.scene.surface.length,
    moving:program.rules.length})
})
const el=id=>page.locator('#'+id)
const click=id=>el(id).click()
const text=id=>el(id).textContent()
const save=async id=>{
  const dl=page.waitForEvent('download')
  await click(id)
  return readFileSync(await (await dl).path())
}
async function compare(name,effect){
  await el('v2Effect').selectOption(effect)
  await click('v2Record')
  assert(await el('v2Run').isEnabled(),await text('v2Status'))
  await click('v2Run')
  await page.waitForFunction(()=>!document.getElementById('v2Run').disabled,null,{timeout:80000})
  assert(await el('v2Metrics').isVisible(),await text('v2Status'))
  const row={name,effect,learned:parseFloat(await text('v2LE')),conventional:parseFloat(await text('v2BE'))}
  console.log(row,await text('v2Timing'))
  assert(Number.isFinite(row.learned))
  if(effect==='none')assert.equal(row.conventional,0)
  report.scenes.push(row)
}
try{
  assert(await ready)
  await page.goto(url+'/#v2')
  await el('v2Metrics').waitFor({timeout:80000})
  assert(parseFloat(await text('v2LE'))<parseFloat(await text('v2BE')))
  await el('v2Scrub').evaluate(e=>{e.value='66';e.dispatchEvent(new Event('input'))})
  await page.waitForTimeout(350)
  await page.screenshot({path:'test-output/v2/demo.png'})
  report.scenes.push({name:'Deep link · bank',effect:'drag',learned:parseFloat(await text('v2LE')),conventional:parseFloat(await text('v2BE'))})
  await click('v2Replay')
  assert.equal(await text('v2Observed'),'Recording')
  await click('v2Exit')
  await page.goto(url+'/Afterimage.html#editor')
  await el('boot').waitFor({state:'hidden'})
  for(const width of [768,910,1024,1081,1125,1221,1281,1366,1401,1440]){
    await page.setViewportSize({width,height:900})
    const overlap=await page.evaluate(()=>{
      const rects=Array.from(document.querySelectorAll('header>*'),el=>el.getBoundingClientRect())
        .filter(r=>r.width).sort((a,b)=>a.left-b.left)
      return rects.some((r,i)=>r.right>innerWidth+1||(i>0&&r.left+1<rects[i-1].right))
    })
    assert(!overlap,'Toolbar overlap at '+width)
  }
  await page.screenshot({path:'test-output/v2/editor.png'})
  const deck='v -6 0 -6\nv -6 0 6\nv 6 0 6\nv 6 0 -6\nf 1 2 3\nf 1 3 4\n'
  await el('picker').setInputFiles({name:'Practice deck.obj',mimeType:'text/plain',buffer:Buffer.from(deck)})
  await click('confirmImport')
  await page.waitForFunction(()=>document.getElementById('count').textContent==='1')
  await page.locator('#shapes button').nth(1).click()
  const before=JSON.parse(await save('save')).scene
  await click('labsBtn')
    await click('compare')
  await compare('Imported OBJ and ball','wind')
  const demo=await save('v2Save')
  assert.equal(JSON.parse(demo).observed.length,18)
  await click('v2Learned')
  await el('v2Scrub').evaluate(e=>{e.value='59';e.dispatchEvent(new Event('input'))})
  await page.waitForTimeout(350)
  await page.screenshot({path:'test-output/v2/compare.png'})
  assert.equal(await text('v2Time'),'0.98 / 1.50 s')
  await click('v2Base')
  assert.equal(await el('v2Base').getAttribute('aria-pressed'),'true')
  await page.locator('#v2Push input').first().fill('2')
  assert(await el('v2Metrics').isHidden())
  await click('v2Run')
  assert((await text('v2Timing')).includes('Reused'))
  await el('v2Effect').selectOption('drag')
  assert(await el('v2Run').isDisabled())
  await el('v2File').setInputFiles({name:'clip.json',mimeType:'application/json',buffer:demo})
  await page.waitForFunction(()=>document.getElementById('v2Status').textContent.startsWith('Opened'))
  await click('v2Exit')
  assert.deepEqual(JSON.parse(await save('save')).scene,before)
  for(const name of ['bank','Slide','relay','window','pendulum-solved']){
    await el('picker').setInputFiles('examples/'+name+'.afterimage')
    const scene=JSON.parse(readFileSync('examples/'+name+'.afterimage')).scene
    await page.waitForFunction(n=>document.querySelector('#title').textContent===n,scene.name)
    await click('labsBtn')
    await click('compare')
    await compare(name,'none')
    if(name==='bank')await compare(name,'drag')
    await click('v2Exit')
  }
  assert.deepEqual(errors,[])
  assert.equal(report.calls.length,report.scenes.length)
  writeFileSync('test-output/v2/measured.json',JSON.stringify(report,null,2)+'\n')
} catch(e){
  await page.screenshot({path:'test-output/v2/error.png'})
  console.error(await text('v2Status'),await text('v2Device'))
  throw e
} finally {server.kill();await browser.close()}
