// The panel on a small page of its own, with a real search in a real worker.
import assert from 'node:assert/strict'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { build } from 'esbuild'
import { chromium } from 'playwright'
import { cases } from './benchmark/design/worlds.mjs'

const read=f=>readFileSync(new URL('./src/'+f,import.meta.url),'utf8')
const bundle=async(contents,define={})=>(await build({stdin:{contents,resolveDir:fileURLToPath(new URL('./src',import.meta.url))},bundle:true,write:false,minify:true,format:'iife',target:'es2022',define})).outputFiles[0].text
const worker=await bundle(`import {initPhysics} from './physics.js';import {designWorker} from './design-search.js'
const ready=initPhysics();onmessage=async({data})=>{await ready;if(data.design)designWorker(data.design,m=>postMessage(m))}`)
const page_=await bundle(`import {initPhysics} from './physics.js';import {setupDesignPanel} from './design-panel.js'
initPhysics().then(()=>{
  const url=URL.createObjectURL(new Blob([WORKER],{type:'text/javascript'}))
  const s=window.state={world:CASE.world,actor:0,goal:CASE.goal,launch:{id:1,vel:CASE.vel},seconds:CASE.seconds,assets:new Map()}
  let old
  window.panel=setupDesignPanel(document.getElementById('host'),{get:()=>({...s}),worker:()=>new Worker(url),
    apply(w,o){old=s.world;s.world=w;s.applied=o.sentence},undo(){s.world=old;s.applied=null}})
})`,{WORKER:JSON.stringify(worker),CASE:JSON.stringify((({world,goal,vel,seconds})=>({world,goal,vel,seconds}))(cases.find(c=>c.id==='bank-moved')))})
mkdirSync('test-output',{recursive:true})
writeFileSync('test-output/design.html','<!doctype html><meta charset="utf8"><meta name="viewport" content="width=device-width"><style>'+read('style.css')+read('design.css')+
  'body{display:block;height:auto;overflow:auto}#host{max-width:900px;margin:0 auto;padding:18px}</style><div id="host"></div><div id="toast" hidden></div><dialog id="modal"><button id="close"></button></dialog><script>'+page_.replaceAll('</script','<\\/script')+'</script>')

const browser=await chromium.launch({args:['--use-gl=swiftshader','--enable-webgl','--ignore-gpu-blocklist']})
try{
  for(const width of [1100,390]){
    const tab=await browser.newPage({viewport:{width,height:900}}),errors=[]
    tab.on('pageerror',e=>errors.push(e.message))
    await tab.goto(pathToFileURL('test-output/design.html').href)
    await tab.waitForSelector('.dsGo:not([disabled])')
    assert.match(await tab.textContent('.dsGoal'),/Hit Target/)
    assert.match(await tab.textContent('.dsAsk'),/What should I change/)
    // Stopping leaves the world and the list alone.
    if(width===1100){
      await tab.click('.dsGo')
      await tab.waitForTimeout(600) // a press right after starting counts as a double click
      await tab.click('.dsStop')
      assert.match(await tab.textContent('.dsStatus'),/Nothing was changed/)
    }
    await tab.click('.dsGo')
    await tab.waitForSelector('.dsList button',{timeout:120000})
    const rows=await tab.locator('.dsList button').allTextContents()
    assert(rows.length>=2&&/^(Turn|Move|Make|Add|Tilt|Lower|Raise) /.test(rows[0])&&/Works for \d+ of 16/.test(rows[0]),rows.join('|'))
    assert.equal(await tab.textContent('.dsNow'),'Does not happen')
    assert.equal(await tab.textContent('.dsThen'),'Happens')
    // Both views draw something, and a drag on the slider moves them.
    await tab.click('.dsToggle')
    const shot=()=>tab.evaluate(()=>document.querySelectorAll('.design canvas')[1].toDataURL())
    await tab.evaluate(()=>{const i=document.querySelector('.dsPlay input');i.value='0';i.dispatchEvent(new Event('input'))})
    const start=await shot()
    await tab.evaluate(()=>{const i=document.querySelector('.dsPlay input');i.value='92';i.dispatchEvent(new Event('input'))})
    assert.notEqual(await shot(),start)
    assert.equal(await tab.textContent('.dsPlay output'),'1.5 s')
    assert(await tab.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'No sideways scrolling at '+width)
    await tab.screenshot({path:'test-output/design-'+width+'.png',fullPage:true})
    await tab.locator('.dsList button').nth(1).click()
    const before=await tab.evaluate(()=>JSON.stringify(state.world))
    await tab.click('.dsApply')
    assert.equal(await tab.evaluate(()=>state.applied),await tab.locator('.dsList strong').nth(1).textContent())
    assert.notEqual(await tab.evaluate(()=>JSON.stringify(state.world)),before)
    await tab.click('.dsUndo')
    assert.equal(await tab.evaluate(()=>JSON.stringify(state.world)),before)
    // Nothing allowed to change is said in words, not shown as a failure of the search.
    if(width===1100){
      await tab.click('.dsAllow summary')
      for(const box of await tab.locator('.dsKinds input').all())await box.uncheck()
      await tab.click('.dsGo')
      await tab.waitForFunction(()=>/Nothing is allowed to change/.test(document.querySelector('.dsStatus').textContent))
    }
    assert.deepEqual(errors,[])
    await tab.close()
  }
}finally{await browser.close()}
console.log('Design panel tests passed')
