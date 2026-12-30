import {chromium} from 'playwright'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {resolve} from 'node:path'
import {existsSync} from 'node:fs'
import assert from 'node:assert/strict'
process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe'
const browser=await chromium.launch({executablePath:existsSync(chrome)?chrome:undefined})
try{
const page=await browser.newPage({viewport:{width:1360,height:810},offline:true})
const errors=[]
page.on('pageerror',e=>{errors.push(e.message);console.error(e)})
await page.goto(pathToFileURL(resolve('../dist/Afterimage-Blindside.html')).href)
const shot=name=>page.screenshot({path:'../test-output/blindside/'+name+'.png',fullPage:true})
const el=id=>page.locator('#'+id)
const run=async()=>{await el('go').click();await page.waitForSelector('#go:enabled',{timeout:7000})}
await page.waitForSelector('#go:enabled',{timeout:5000})
await shot('initial')
await run()
await shot('forecast')
const rows=()=>el('rows').innerText()
console.log(await rows())
await run()
await shot('result')
console.log(await rows())
assert.match(await rows(),/Miss.*measured[\s\S]*Hit.*measured/)
await el('reveal').click()
await page.waitForSelector('#auditInfo:visible')
console.log(await el('auditInfo').innerText())
assert.match(await el('comparison').innerText(),/36 \/ 128[\s\S]*121 \/ 128/)
await shot('reveal')
await page.locator('[data-mode="0"]').click()
console.log(await el('auditInfo').innerText())
await page.locator('canvas').hover({position:{x:470,y:300}})
assert.match(await el('auditInfo').innerText(),/Shot/)
await el('reveal').click()
await page.locator('[data-mode="3"]').click()
await run()
console.log(await rows())
assert.equal((await rows()).match(/Miss · measured/g)?.length,2)
await el('reset').click()
await el('go').click()
await el('wind').focus()
await page.keyboard.press('Home')
assert.equal(await page.locator('[data-mode="4"]').isDisabled(),true)
await page.setViewportSize({width:390,height:844})
await shot('phone')
await page.locator('canvas').click({position:{x:110,y:96}})
await run()
assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),390)
assert.deepEqual(errors,[])
}finally{await browser.close()}
