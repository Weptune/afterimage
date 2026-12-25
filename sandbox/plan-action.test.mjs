// After a plan is found, every tool must work on that plan: same pushes, same times, same length.
import assert from 'node:assert/strict'
import {pathToFileURL} from 'node:url'
import {openBrowser,out} from './test-env.mjs'
const browser=await openBrowser(),page=await browser.newPage({viewport:{width:1280,height:760}}),errors=[]
page.on('pageerror',e=>errors.push(e.message))
page.setDefaultTimeout(110000)
try{
  await page.addInitScript(()=>{
    const send=Worker.prototype.postMessage
    window.sent=[];window.planned=[]
    Worker.prototype.postMessage=function(m,...a){
      if(m?.design)window.sent.push({launch:m.design.launch,seconds:m.design.options.seconds,mode:m.design.options.mode})
      if(m?.plan)this.addEventListener('message',e=>{if(e.data.planDone&&e.data.row)window.planned.push({pushes:e.data.row.pushes,seconds:e.data.row.seconds,kept:e.data.result.kept,solved:e.data.result.solved})})
      return send.call(this,m,...a)
    }
  })
  const title=re=>page.waitForFunction(s=>new RegExp(s).test(document.querySelector('#answerTitle').textContent),re)
  await page.goto(pathToFileURL('dist/Build-a-world.html').href)
  await page.fill('#worldText','A maze with a ball and a target. Hit the target through the maze.')
  await page.click('#buildRun:enabled')
  await title('^No way found yet')
  await page.getByRole('button',{name:'Plan several pushes'}).click()
  await title('^Found a way in')
  await page.waitForTimeout(700)
  await page.screenshot({path:out('plan-numbered.png')})
  const plan=await page.evaluate(()=>window.planned.at(-1))
  assert.ok(plan.pushes.length>1)
  assert.equal(await page.isDisabled('#applyLaunch'),true,'a plan is not a single launch')
  assert.equal(await page.getByRole('button',{name:'Plan several pushes'}).count(),0,'no need to plan again')
  await page.getByRole('button',{name:/What should I change/}).click()
  assert.match(await page.innerText('.dsAction'),new RegExp('Tested with your '+plan.pushes.length+' pushes at 0\\.0.*over '+plan.seconds+' s'))
  assert.equal(await page.getAttribute('.dsTabs [data-mode=robust]','aria-pressed'),'true','it already works')
  await page.click('[data-mode=prevent]')
  await page.click('.dsGo')
  await page.waitForFunction(()=>window.sent.length)
  const sent=await page.evaluate(()=>window.sent.at(-1))
  assert.deepEqual(sent.launch.pushes.map(p=>[p.at,...p.vel]),plan.pushes.map(p=>[p.at,...p.vel]))
  assert.equal(sent.seconds,plan.seconds)
  await page.waitForSelector('.dsApply:visible')
  await page.screenshot({path:out('plan-design.png')})
  // The change that stops it is applied, and the same pushes are replayed in the new world.
  await page.click('.dsApply')
  await title('^The same pushes')
  const kept=await page.evaluate(()=>window.planned.at(-1))
  assert.equal(await page.innerText('#answerTitle'),'The same pushes do not work here')
  assert.deepEqual(kept.pushes.map(p=>[p.at,...p.vel]),plan.pushes.map(p=>[p.at,...p.vel]))
  assert.deepEqual(errors,[])
  console.log('Plan action passed: '+plan.pushes.length+' pushes over '+plan.seconds+' s reach the change search and the changed world')
}catch(e){await page.screenshot({path:out('plan-action-fail.png')}).catch(()=>{});console.log(errors,await page.innerText('#answerTitle').catch(()=>''));throw e}finally{await browser.close()}
