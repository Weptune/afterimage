import {chromium} from 'playwright'
import {spawn} from 'node:child_process'
import {existsSync,mkdirSync} from 'node:fs'
import assert from 'node:assert/strict'
import {once} from 'node:events'
import {fileURLToPath} from 'node:url'

process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const srv=spawn(process.execPath,['serve.mjs'],{env:{...process.env,PORT:'0'},stdio:['ignore','pipe','inherit'],windowsHide:true})
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe'
let browser
try{
  const url=String((await once(srv.stdout,'data'))[0]).trim().split(' ').at(-1)
  browser=await chromium.launch({executablePath:existsSync(chrome)?chrome:undefined,args:['--enable-unsafe-swiftshader']})
  const errors=[]
  const tab=async()=>{
    const p=await browser.newPage({viewport:{width:1350,height:900}})
    p.on('pageerror',e=>errors.push(e.message))
    p.setDefaultTimeout(13000)
    await p.goto(url+'/warehouse')
    await p.waitForSelector('#selection:not(:empty)')
    return p
  }
  const p=await tab()
  const invoke=async(p,cb)=>{
    const [r]=await Promise.all([p.waitForResponse(r=>r.url().endsWith('/api/warehouse')),cb()])
    const data=await r.json()
    assert(!data.error,data.error)
    if(data.snapshot)data.world=JSON.parse(data.snapshot)
    await p.waitForSelector('#loading',{state:'hidden'})
    assert(!(await p.isVisible('#error')),await p.innerText('#error'))
    return data
  }
  const click=id=>invoke(p,()=>p.click('#'+id))
  const take=async id=>{
    const [dl]=await Promise.all([p.waitForEvent('download'),p.click('#'+id)])
    return dl.path()
  }
  const load=async(page,id,path)=>{
    const [picker]=await Promise.all([page.waitForEvent('filechooser'),page.click('#'+id)])
    return invoke(page,()=>picker.setFiles(path))
  }
  mkdirSync('test-output/warehouse',{recursive:true})
  assert.equal(await p.locator('#pick option').count(),256)
  await p.screenshot({path:'test-output/warehouse/start.png'})
  assert.equal((await click('verify')).verified_pass,false)
  const revised=await click('useTrial')
  assert(revised.inference.surprise_detected)
  assert(!('load_sensitivity' in revised.inference.inferred_params))
  await p.waitForTimeout(750)
  await p.screenshot({path:'test-output/warehouse/probe.png'})
  const clip=await take('export')
  assert((await click('verify')).verified_pass)
  await p.click('#prior')
  assert.equal(await p.innerText('#verdict'),'')
  assert(!(await click('verify')).verified_pass)
  await p.click('#best')
  const edited=await click('heavy')
  assert.equal(await p.inputValue('#mass'),'4')
  assert(!(await click('verify')).verified_pass)
  const heavy=await click('probe')
  assert(Math.abs(heavy.inference.inferred_params.load_sensitivity-.35)<.05)
  await p.click('#compare')
  assert((await click('verify')).verified_pass)
  const saved=await take('save')
  await p.click('#undo')
  assert.equal(await p.innerText('#obsCount'),'1 track')
  const fresh=await tab()
  const layout=await load(fresh,'open','examples/warehouse-layout.json')
  assert.equal(layout.routes.length,256)
  assert.equal(layout.world.title,'Imported layout')
  const imported=await load(fresh,'import',clip)
  assert.equal(imported.routes[0].id,revised.routes[0].id)
  const reopened=await load(fresh,'open',saved)
  assert.equal(reopened.world.revision,heavy.world.revision)
  assert.equal(await fresh.innerText('#verdict'),'')
  const v=await invoke(fresh,()=>fresh.click('#verify'))
  assert(!v.reference&&v.verified_pass)
  await fresh.fill('#gx','5.6')
  const branch=await invoke(fresh,()=>fresh.click('#apply'))
  assert.equal(branch.goal.target_xz[0],5.6)
  assert.notEqual(edited.world.revision,branch.world.revision)
  assert.equal(await fresh.innerText('#verdict'),'')
  await fresh.setViewportSize({width:390,height:844})
  await fresh.waitForTimeout(250)
  assert(await fresh.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  assert(await fresh.evaluate(()=>document.getElementById('work').scrollWidth<=innerWidth))
  await fresh.screenshot({path:'test-output/warehouse/mobile.png',fullPage:true})
  assert.deepEqual(errors,[])
  console.log('Warehouse passed · 256 forecasts, two masses, reference failure and recovery, undo, track import, fresh reopen and retarget')
}finally{await browser?.close();srv.kill()}
