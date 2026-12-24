// The maze from a typed sentence: no single throw works, then three pushes do.
import assert from 'node:assert/strict'
import {pathToFileURL} from 'node:url'
import {openBrowser,out} from './test-env.mjs'
const browser=await openBrowser(),page=await browser.newPage({viewport:{width:1280,height:760}}),errors=[]
page.on('pageerror',e=>errors.push(e.message))
page.setDefaultTimeout(70000)
try{
  await page.goto(pathToFileURL('dist/Build-a-world.html').href)
  await page.fill('#worldText','A maze with a ball and a target. Hit the target through the maze.')
  await page.click('#buildRun:enabled')
  await page.waitForFunction(()=>document.querySelector('#answerTitle').textContent==='No way found yet')
  await page.getByRole('button',{name:'Plan several pushes'}).click()
  assert.match(await page.innerText('#answerTitle'),/Looking for several pushes/)
  await page.click('#planStop')
  assert.match(await page.innerText('#answerTitle'),/Stopped looking/)
  await page.getByRole('button',{name:'Plan several pushes'}).click()
  await page.waitForFunction(()=>/^(Found a way in|No plan)/.test(document.querySelector('#answerTitle').textContent))
  const title=await page.innerText('#answerTitle'),count=await page.innerText('#answerCount')
  assert.match(title,/Found a way in [23] pushes/,title+' '+count)
  assert.match(count,/Pushes at 0\.0 s, .*same result when it is re-checked/)
  assert.equal(await page.locator('#answerChecks [data-ok=false]').count(),0)
  await page.waitForTimeout(1500)
  await page.screenshot({path:out('plan-view.png')})
  // The replay really ends at the target.
  await page.waitForFunction(()=>+document.querySelector('#seek').value===+document.querySelector('#seek').max)
  await page.screenshot({path:out('plan-view-end.png')})
  assert.equal(await page.isVisible('#answerTools'),false)
  assert.match(await page.innerText('#answerAll'),/Return to single throws/)
  await page.click('#answerAll')
  await page.waitForFunction(()=>!document.querySelector('#watch').disabled &&
    +document.querySelector('#seek').max===60*Number(document.querySelector('#horizon').value))
  await page.click('#answerBack')
  assert.equal(await page.innerText('#answerTitle'),'No way found yet')
  assert(await page.getByRole('button',{name:/What should I change/}).isVisible())
  assert.deepEqual(errors,[])
  console.log('Plan view passed: '+title+'. '+count)
}catch(e){await page.screenshot({path:out('plan-fail.png')}).catch(()=>{});console.log('TITLE',await page.innerText('#answerTitle').catch(()=>''),'|',await page.innerText('#answerCount').catch(()=>''),errors);throw e}finally{await browser.close()}
