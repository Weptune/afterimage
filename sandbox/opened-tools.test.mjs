// What if, flip points and "What should I change?" in a scene that came from a model file.
import assert from 'node:assert/strict'
import {fileURLToPath,pathToFileURL} from 'node:url'
import {openBrowser} from './test-env.mjs'
import {glb,room} from './understand.lib.mjs'

const parts=room().flatMap(([name,list])=>list.length===1?[[name,list[0],null]]:[[name,null,null],...list.map((g,i)=>[name+(i?'_leg_'+i:'_top'),g,name])])
const browser=await openBrowser()
try{
  const p=await browser.newPage({viewport:{width:1440,height:900}}),errors=[]
  p.on('pageerror',e=>errors.push(e.stack))
  const shot=async n=>process.env.SHOTS&&p.screenshot({path:process.env.SHOTS+'/'+n+'.png'})
  await p.goto(pathToFileURL(fileURLToPath(new URL('./dist/Afterimage.html',import.meta.url))).href+'#editor')
  await p.waitForSelector('#picker',{state:'attached'})
  await p.setInputFiles('#picker',{name:'Living-room.glb',mimeType:'model/gltf-binary',buffer:glb(parts)})
  await p.click('#confirmImport')
  await p.waitForSelector('[data-idea]',{timeout:90000})
  await p.click('#foundClose')
  // A goal the forecast alone misses. After 12 tries the two searches take turns.
  await p.click('#explore')
  await p.fill('#goalText','Knock the mug off the table')
  await p.click('#firstMode')
  await p.click('#runBatch')
  await p.waitForFunction(()=>/^(Verified|Limit reached|Search stopped)/.test(document.querySelector('#runStatus').textContent),null,{timeout:150000})
  const turns=await p.innerText('#runStatus')
  assert.match(turns,/^Verified/,turns)
  assert(+turns.match(/(\d+) \/ 256/)[1]>12,'this goal should need both searches: '+turns)
  // Find one, in everyday words. The forecast chooses the order.
  await p.fill('#goalText','Get the ball into the bowl')
  assert.match(await p.innerText('#interpretation'),/inside Bowl/i)
  await p.click('#firstMode')
  await p.click('#runBatch')
  await p.waitForFunction(()=>/^(Verified|Limit reached)/.test(document.querySelector('#runStatus').textContent),null,{timeout:150000})
  const status=await p.innerText('#runStatus')
  assert.match(status,/^Verified/,status)
  await p.waitForSelector('#openCf:enabled',{timeout:60000})
  // The weights were guessed, so it says how much this throw depends on them.
  await p.waitForFunction(()=>/other sets of them, this throw (works every time|still works in \d+|never works)/.test(document.querySelector('#answerSteady').textContent),null,{timeout:120000})
  const sure=await p.innerText('#answerSteady')
  if(await p.isVisible('#answerSteady button')){
    const from=Number(sure.match(/still works in (\d+)/)?.[1]??0),to=Number(sure.match(/works in (\d+) of/)[1])
    assert(to>from+1,sure)
    await p.click('#answerSteady button')
    await p.waitForFunction(n=>{const t=document.querySelector('#answerSteady').textContent;return n===12?/every time/.test(t):t.includes('still works in '+n)},to,{timeout:60000})
  }
  await shot('t1-bowl')
  await p.click('#openCf')
  await p.waitForSelector('#cfGoalProgress',{state:'hidden',timeout:120000})
  await p.click('#cfTabWorld')
  await p.waitForSelector('#cfWorldProgress',{state:'hidden',timeout:180000})
  const table=await p.innerText('#cfWorldTable')
  await shot('t2-worlds')
  assert.match(table,/Moon|gravity/i)
  assert.match(table,/stops working|broken|fails/i,table.slice(0,800))
  await p.click('#cfClose')
  await p.click('#openDesign')
  await p.selectOption('.dsAim','prevent').catch(()=>{})
  await p.click('.dsGo')
  await p.waitForFunction(()=>document.querySelector('.dsList button')||/No |none|Nothing|not find/i.test(document.querySelector('.dsStatus')?.textContent??''),null,{timeout:180000})
  console.log(status,'|',(await p.innerText('.dsStatus')).slice(0,200),'|',(await p.locator('.dsList button').allTextContents()).join(' / ').slice(0,300))
  await shot('t3-design')
  assert.deepEqual(errors,[])
}catch(e){if(process.env.SHOTS){const p=browser.contexts()[0]?.pages()[0];await p?.screenshot({path:process.env.SHOTS+'/t-fail.png'})}throw e}
finally{await browser.close()}
console.log('Tools in an opened scene passed')
