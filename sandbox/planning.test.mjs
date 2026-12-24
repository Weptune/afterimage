import assert from 'node:assert/strict'
import {once} from 'node:events'
import {spawn} from 'node:child_process'
import {chromium} from 'playwright'
import {meshFixtures} from './mesh-fixtures.mjs'
import {formats} from './src/import.js'
import {RapierBackend} from './src/proposal.js'

const port=process.env.PLANNING_TEST_PORT||'4397'
const url='http://127.0.0.1:'+port
const file=(name,raw)=>({name,mimeType:'application/octet-stream',buffer:Buffer.from(raw)})
const fixtures=meshFixtures(file)
fixtures.obj=[file('deck.obj','o Deck\nv -2 0 -2\nv -2 0 2\nv 2 0 2\nv 2 0 -2\nf 1 2 3\nf 1 3 4\n')]
const backend=new RapierBackend({items:[{vel:[0,0,0]}]},{actor:0,rules:[{kind:'rise',value:1}]},
  {count:16,seconds:2,min:0,max:5,heading:0,spread:0,down:0,up:0})
assert.equal(backend.probes,3)
assert.deepEqual(backend.velocity([1,1,1]),[5,0,0])
assert.throws(()=>backend.velocity([0,3,1]))
assert.throws(()=>backend.actions({verified:true}))
const browser=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
const page=await browser.newPage({viewport:{width:1440,height:900}})
const errors=[],packets=[]
page.on('pageerror',e=>errors.push(e.message))
page.on('request',req=>{
  if(req.url()===url+'/api/v2'){
    const p=req.postDataJSON()
    if(['propose','scoreLaunches'].includes(p.op))packets.push(p)
  }
})
page.setDefaultTimeout(30000)
const el=id=>page.locator('#'+id)
const click=id=>el(id).click()
const text=id=>el(id).textContent()
const server=spawn(process.execPath,['serve.mjs'],{env:{...process.env,PORT:port},windowsHide:true,
  stdio:['ignore','pipe','inherit']})
async function search(label,goal,first=false,strategy='proposal'){
  const before=packets.length
  await click('explore')
  await el('goalText').fill(goal)
  await el('strategy').selectOption(strategy)
  await el('amount').selectOption('32')
  await el('horizon').selectOption('2')
  if(first)await click('firstMode')
  await click('runBatch')
  await page.waitForFunction(()=>document.querySelector('#runStatus').textContent.includes('Search stopped')||
    (!document.querySelector('#applyLaunch').disabled&&!document.querySelector('#runBatch').hidden))
  const status=await text('runStatus')
  console.log(label,status,await text('evidence'))
  assert.match(await text('evidence'),/replay verified/)
  if(first&&packets.length===before){
    assert.match(status,/Verified/)
    if(strategy==='proposal')assert.match(await text('evidence'),/Probe/)
  }else{
    assert.equal(packets.length,before+1)
    const packet=packets.at(-1)
    assert.equal(packet.stages,1)
    assert.equal(packet.samples.length,6)
    assert.equal(packet.limit,24)
    if(strategy==='guidedFrozen'){
      assert.match(status,/Frozen scorer/)
      assert.equal(packet.op,'scoreLaunches')
      assert(packet.launches.length>9&&packet.launches.length<=96)
    }else assert.match(status,/4,096 proposals/)
    if(!first){
      assert.match(status,/32 checked including 7 probes/)
      await el('goalShow').selectOption('all')
      const ids=await page.locator('.choose').evaluateAll(a=>a.map(x=>Number(x.dataset.id)))
      assert.deepEqual(ids.sort((a,b)=>a-b),Array.from({length:31},(_,i)=>i+1))
    }
  }
  await click('exitLab')
}
try{
  await once(server.stdout,'data')
  await page.goto(url+'/#editor')
  await search('built-in','Travel at least 1 m',true)
  assert.equal(packets.length,0,'A winning probe should bypass the model')
  await el('picker').setInputFiles('examples/Slide.afterimage')
  await page.waitForFunction(()=>document.querySelector('#count').textContent==='12')
  await search('saved glTF scene','Hit the bumper')
  await search('frozen guided scorer','Hit the bumper',false,'guidedFrozen')
  await search('guided early return','Travel at least 1 m',true,'guidedFrozen')
  for(const ext of formats){
    await el('picker').setInputFiles(fixtures[ext])
    await click('asWorld')
    await click('confirmImport')
    await el('modal').waitFor({state:'hidden'})
    await el('shapes').locator('button').nth(1).click()
    await search(ext,'Travel at least 1 m')
  }
  await el('picker').setInputFiles(fixtures.glb)
  await click('asObject')
  await click('confirmImport')
  await el('modal').waitFor({state:'hidden'})
  await search('movable GLB','Travel at least 1 m',true)
  assert.equal(await el('actor').inputValue(),'2')
  await page.goto(url+'/Afterimage.html#mujoco')
  await page.waitForFunction(()=>document.body.classList.contains('native'))
  await el('mjMode').selectOption('direct')
  await el('mjStrategy').selectOption('proposal')
  await el('mjBudget').fill('32')
  await el('mjPrompt').fill('Move #5 90 m')
  await click('mjFind')
  await page.waitForFunction(()=>/No solution|failed/.test(document.querySelector('#mjSearchResult').textContent))
  assert.match(await text('mjSearchResult'),/No solution/)
  assert.equal(await el('mjSeek').getAttribute('max'),'0')
  assert.match(await text('mjMethod'),/4096 proposals/)
  console.log('MuJoCo abstention',await text('mjMethod'))
  await el('mjPrompt').fill('Knock over the orange parcel without touching the blue parcel')
  await el('mjBudget').fill('96')
  await click('mjFind')
  await page.waitForFunction(()=>/Goal verified|No solution|failed/.test(document.querySelector('#mjSearchResult').textContent))
  console.log('MuJoCo',await text('mjSearchResult'),await text('mjMethod'))
  assert.match(await text('mjSearchResult'),/Goal verified/)
  assert.match(await text('mjMethod'),/4096 proposals/)
  await el('mjSeek').evaluate(input=>{
    input.value='10'
    input.dispatchEvent(new Event('input'))
  })
  await el('mjPrompt').fill('Keep the blue parcel still')
  await click('mjFind')
  await page.waitForFunction(()=>/Goal verified|No solution|failed/.test(document.querySelector('#mjSearchResult').textContent))
  console.log('MuJoCo cursor',await text('mjStatus'))
  assert.match(await text('mjSearchResult'),/Goal verified/)
  assert.match(await text('mjStatus'),/From step [1-9]/)
  assert.deepEqual(errors,[])
} catch(e){
  console.log(errors,await text('runStatus'),await text('mjSearchResult'),await text('mjStatus'))
  throw e
} finally {
  await browser.close()
  server.kill()
}
