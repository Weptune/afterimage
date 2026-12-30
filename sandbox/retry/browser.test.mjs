import {chromium} from 'playwright'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {resolve} from 'node:path'
import {existsSync} from 'node:fs'
import assert from 'node:assert/strict'
process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe'
const browser=await chromium.launch({executablePath:existsSync(chrome)?chrome:undefined})
try{
const p=await browser.newPage({viewport:{width:1280,height:720},offline:true})
const errors=[]
p.on('pageerror',e=>errors.push(e.message))
await p.goto(pathToFileURL(resolve('../dist/Afterimage-Retry.html')).href+'#capture')
for(let j=0;j<3;j++){
 await p.locator('nav button').nth(j).click()
 await p.evaluate(()=>window.seek(0))
 await p.locator('#action').click()
 await p.evaluate(()=>window.seek(4))
 assert.match(await p.locator('#status').innerText(), /Fell short|Outside the ring/i)
 await p.locator('#action').click()
 await p.evaluate(()=>window.seek(8.4))
 assert.match(await p.locator('#status').innerText(), /Target reached|Inside the ring/i)
}
assert.deepEqual(errors,[])
console.log('All three offline retries passed')
}finally{await browser.close()}
