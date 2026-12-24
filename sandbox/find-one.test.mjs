// "Find one" may say Verified only for a launch that works at 120, 240 and 480 Hz.
import assert from 'node:assert/strict'
import {pathToFileURL} from 'node:url'
import {mkdirSync} from 'node:fs'
import {chromium} from 'playwright'

mkdirSync('test-output',{recursive:true})
const browser=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
const errors=[]
async function open(url,misses=null){
  const page=await browser.newPage({viewport:{width:1366,height:820}})
  page.setDefaultTimeout(60000)
  page.on('pageerror',e=>errors.push(e.message))
  // misses[i] lists the rates at which the i-th checked launch should fail. The last entry repeats.
  if(misses)await page.addInitScript(misses=>{
    const Native=window.Worker
    window.checks=0
    window.Worker=class extends Native{
      set onmessage(f){
        super.onmessage=f&&(e=>{
          if(!e.data.trials)return f(e)
          const fail=misses[Math.min(window.checks++,misses.length-1)]
          f({data:{...e.data,trials:e.data.trials.map(t=>({...t,goalChanged:fail.includes(t.hz)}))}})
        })
      }
    }
  },misses)
  await page.goto(pathToFileURL(url.split('#')[0]).href+(url.includes('#')?'#'+url.split('#')[1]:''))
  return page
}
const ended=async page=>{
  await page.waitForFunction(()=>/^(Verified|Not verified|Limit reached|Search stopped)/.test(document.querySelector('#runStatus').textContent),null,{timeout:90000})
  return {status:await page.innerText('#runStatus'),stats:await page.innerText('#goalStats'),evidence:await page.innerText('#evidence'),
    good:await page.getAttribute('#runStatus','data-success')}
}

let page=await open('dist/Afterimage.html#adaptive')
let r=await ended(page)
assert.match(r.status,/^Verified · 2 \/ 16/)
assert.match(r.evidence,/Goal met at 120, 240 and 480 Hz/)
await page.close()

page=await open('dist/Afterimage.html#adaptive',[[240],[]])
r=await ended(page)
console.log('First launch fails at 240 Hz:',r.status)
assert.match(r.status,/^Verified/)
assert.match(r.status,/1 other launch passed at 120 Hz but failed at a finer rate/)
assert.match(r.evidence,/Goal met at 120, 240 and 480 Hz/)
assert(await page.evaluate(()=>window.checks)>=2)
await page.close()

for(const [miss,words] of [[[480],/^Not verified · meets the goal at 120 and 240 Hz, fails at 480 Hz/],
  [[240,480],/^Not verified · meets the goal at 120 Hz only, fails at 240 and 480 Hz/]]){
  page=await open('dist/Afterimage.html#adaptive',[miss])
  r=await ended(page)
  console.log('No launch holds:',r.status,'|',r.stats)
  assert.match(r.status,words)
  assert.match(r.status,/ 16 \/ 16 futures/)
  assert.match(r.stats,/^No launch held at all three rates in 15 attempts/)
  assert.equal(r.good,'false')
  if(miss.length===2)await page.screenshot({path:'test-output/find-one.png'})
  await page.close()
}

// Real scenes whose first 120 Hz launch fails at 240 Hz.
for(const scene of process.argv.includes('--quick')?[]:['wrecking_tower','bowling_lane']){
  page=await open('dist/Build-a-world.html')
  await page.waitForSelector('#builder[open]')
  await page.selectOption('#buildSceneExamples',scene)
  await page.waitForFunction(()=>/✓/.test(document.querySelector('#buildSettleStatus')?.textContent))
  await page.click('#buildRun')
  await page.waitForFunction(()=>!document.querySelector('#runBatch').hidden&&!document.querySelector('#applyLaunch').disabled,null,{timeout:180000})
  await page.click('#firstMode')
  await page.click('#runBatch')
  r=await ended(page)
  console.log(scene+':',r.status)
  assert(/^Verified/.test(r.status)?/Goal met at 120, 240 and 480 Hz/.test(r.evidence):/^Not verified/.test(r.status))
  await page.close()
}
assert.deepEqual(errors,[])
await browser.close()
console.log('Find one checks 240 and 480 Hz before it says Verified, keeps looking, and says which rates failed.')
