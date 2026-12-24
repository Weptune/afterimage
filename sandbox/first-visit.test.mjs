// A stranger's first visit, from the start page to a solved scene, a what-if,
// and a scene pasted from an assistant. Counts the clicks each one takes.
import assert from 'node:assert/strict'
import {pathToFileURL} from 'node:url'
import {openBrowser} from './test-env.mjs'

const page0=pathToFileURL('dist/Afterimage.html').href
const sentence='A crate 5 m from a ball with a low hurdle between them. Hit the crate without touching the hurdle.'
const reply=(crateX,extra={})=>'Here it is:\n```json\n'+JSON.stringify({
  format:'afterimage-scene',version:1,name:'Crate behind a hurdle',actor:'ball',
  goal:'Hit the crate without touching the hurdle',
  goal_checks:[{kind:'hit',target:'crate'},{kind:'avoid',target:'hurdle'}],
  claims:[
    {phrase:'A crate 5 m from a ball',parts:['crate'],count:1,distance:{from:'ball',value:5}},
    {phrase:'a ball',parts:['ball'],count:1},
    {phrase:'a low hurdle between them',parts:['hurdle'],count:1,relation:'between',of:['ball','crate']},
  ],
  parts:[
    {id:'ball',kind:'ball',name:'Ball',pos:[-2.5,.35,0],radius:.35,dynamic:true,mass:2,color:'#df3e36'},
    {id:'hurdle',kind:'box',name:'Hurdle',pos:[0,.3,0],size:[.2,.6,2],color:'#efbf36'},
    {id:'crate',kind:'box',name:'Crate',pos:[crateX,.6,0],size:[1,1.2,1.2],color:'#4168e0'},
  ],...extra},null,2)+'\n```\nHave fun!'

const browser=await openBrowser()
const errors=[]
async function visit(size={width:1280,height:720},options={}){
  const page=await browser.newPage({viewport:size,...options})
  page.setDefaultTimeout(60000)
  page.on('pageerror',e=>errors.push(e.message))
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,300))})
  page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())})
  await page.goto(page0)
  await page.waitForSelector('#livePause:enabled')
  let clicks=0
  return {page,
    click:async target=>{clicks++;await (typeof target==='string'?page.locator(target):target).click()},
    text:id=>page.innerText('#'+id),
    solved:()=>page.waitForFunction(()=>/^(Found a way|No way found|This throw)/.test(document.querySelector('#answerTitle').textContent)&&!document.querySelector('#watch').disabled),
    get clicks(){return clicks}}
}
const internal=/\b(JSON|schema|seed|rank|preflight|Hz|goal_checks|afterimage-scene|fingerprint|counterfactual|worker)\b/i
try{
  // The start page: one sentence, one live example, one main action, nothing experimental.
  let v=await visit()
  let {page}=v
  assert.equal(await page.locator('#front .primary').count(),1,'The start page has one main action')
  assert.equal(await page.locator('header').isVisible(),false)
  assert.doesNotMatch(await v.text('front'),internal)
  assert.doesNotMatch(await v.text('front'),/MuJoCo|V2|Hidden|audit/i)
  await page.click('[data-live=works]')
  const live=(await v.text('liveSays')).match(/Tried (\d+) throws just now and (\d+) worked/)
  assert(live&&+live[1]===255&&+live[2]>0,'The example must report its own search')
  assert.equal(await page.getAttribute('#liveSays','data-ok'),'true')
  await page.click('[data-live=miss]')
  assert.equal(await page.getAttribute('#liveSays','data-ok'),'false')
  await page.click('[data-live=taller]')
  assert.match(await v.text('liveSays'),/same throw/i)

  // One click on a ready-made world gives a solved, playing scene and up to three what-ifs.
  v.page.setDefaultTimeout(90000)
  await v.click(page.getByRole('button',{name:/^Chain reaction/}))
  await v.solved()
  assert.equal(v.clicks,1)
  assert.equal(await v.text('answerTitle'),'Found a way')
  await page.waitForFunction(()=>Number(document.querySelector('#seek').value)>0)
  assert.doesNotMatch(await v.text('answer'),internal)
  const asks=page.locator('.whatIf>button')
  assert(await asks.count()>0&&await asks.count()<=3)
  await v.click(asks.first())
  await page.waitForFunction(()=>/works|difference|close to call/i.test(document.querySelector('.whatIf>p').textContent))
  assert.equal(v.clicks,2,'A what-if takes one more click')
  console.log('Ready-made world solved in 1 click, first what-if in 2:',await page.innerText('.whatIf>p'))
  // The answer on the page is the one the full comparison reports.
  await page.getByRole('button',{name:'Watch both'}).first().click()
  await page.waitForFunction(()=>/PASS|FAIL/.test(document.querySelector('#cfReplayModTag').textContent))
  const works=await page.getAttribute('.whatIf>p','data-ok')==='true'
  assert.equal(await v.text('cfReplayModTag'),works?'PASS':'FAIL')
  await page.click('#cfClose')
  // Bigger tools open over the result they are about.
  await page.locator('#answerToolList button').filter({hasText:'What should I change?'}).click()
  assert.match(await v.text('designHost'),/Knock over all the dominoes/)
  await page.keyboard.press('Escape')
  assert(await page.isVisible('#answer'),'Closing a tool returns to the answer')
  // The full list is still there, and so is the way back.
  await page.click('#answerAll')
  assert(await page.isVisible('#resultList .choose >> nth=0'))
  assert(await page.isVisible('#goalText'))
  await page.click('#answerBack')
  assert.equal(await page.isVisible('#goalText'),false)
  // The logo leads back to the start page, whatever is open.
  await page.click('#homeBtn')
  assert(await page.isVisible('#frontStart'))
  await page.close()

  // A ready-made scene written by an assistant works the same way.
  v=await visit()
  await v.click(v.page.getByRole('button',{name:/^Basketball hoop/}))
  await v.solved()
  assert.equal(await v.text('answerTitle'),'Found a way')
  await v.page.close()

  // Describe it, paste the answer, find a way.
  v=await visit()
  page=v.page
  const step=()=>page.getAttribute('.buildStep[data-state=current]','id')
  await v.click('#frontStart')
  assert.equal(await step(),'buildStep1')
  assert.equal(await page.evaluate(()=>document.activeElement.id),'worldText')
  assert.equal(await page.isVisible('#buildCopyAi'),false,'Step 2 stays quiet until there is a sentence')
  await page.keyboard.type(sentence)
  await page.waitForSelector('#buildErrorBox:not([hidden])')
  assert.equal(await step(),'buildStep2')
  assert.equal(await page.isVisible('#buildCopyRepair'),false,'Nothing to repair before an answer exists')
  await v.click('#buildCopyAi')
  assert((await page.getAttribute('#buildCopyAi','data-last-copied')).includes(sentence))
  assert.equal(await page.evaluate(()=>document.activeElement.id),'answerText')
  // A wrong answer shows the person's words beside the problem and one way to fix it.
  await page.fill('#answerText',reply(1))
  await page.waitForSelector('#buildCopyRepair:not([hidden])')
  const row=page.locator('#buildCoverage .claimRow.no').first()
  const words=await row.locator('q').innerText()
  assert(/5 m/.test(words)&&sentence.includes(words),'The problem must quote the sentence: '+words)
  assert.match(await row.locator('span').innerText(),/3\.5|3\.50/)
  assert(await page.isDisabled('#buildRun'))
  assert.equal(await page.locator('#builder .primary:visible:enabled').count(),1,'One obvious next action')
  await page.click('#buildCopyRepair')
  assert.match(await page.getAttribute('#buildCopyAi','data-last-copied'),/A crate 5 m from a ball/)
  await page.fill('#answerText',reply(2.5))
  await page.waitForSelector('#buildConfirmChecksWrap:not([hidden])')
  assert.equal(await step(),'buildStep3')
  assert.equal(await page.isVisible('#buildDetails'),false)
  assert.doesNotMatch(await v.text('buildStep3'),internal)
  await v.click('#buildConfirmChecks')
  await v.click('#buildRun')
  await v.solved()
  assert.equal(await v.text('answerTitle'),'Found a way')
  assert.equal(v.clicks,4)
  console.log('Pasted scene solved in 4 clicks:',(await v.text('answerCount')).split('.')[0])
  // Assistant-written goals get what-ifs too, with both worlds side by side.
  await page.locator('.whatIf>button').first().click()
  await page.waitForFunction(()=>/works|difference|close to call/i.test(document.querySelector('.whatIf>p').textContent))
  await page.getByRole('button',{name:'Watch both'}).first().click()
  await page.waitForFunction(()=>/PASS|FAIL/.test(document.querySelector('#cfReplayModTag').textContent))
  await page.keyboard.press('Escape')
  // Changing the sentence sets the answer aside instead of judging it by new words.
  await page.click('#answerEdit')
  assert.equal(await page.inputValue('#worldText'),sentence)
  await page.fill('#worldText','A ball and a crate')
  assert.equal(await page.inputValue('#answerText'),'')
  await page.click('#buildAside')
  assert.match(await page.inputValue('#answerText'),/Crate behind a hurdle/)
  await page.close()

  // A sample sentence nobody typed is not held against a pasted answer. A typed one is.
  v=await visit()
  page=v.page
  await page.click('#frontStart')
  for(const box of ['#worldText','#answerText']){
    await page.getByRole('button',{name:'High arc',exact:true}).click()
    await page.waitForSelector('#buildRun:enabled')
    await page.fill(box,reply(2.5))
    await page.waitForSelector('#buildConfirmChecksWrap:not([hidden])')
    assert.equal(await page.locator('#buildCoverage .claimRow.no').count(),0)
    assert.equal(await page.locator('#buildCoverage .claimRow.unchecked').count(),1)
    assert.match(await v.text('buildCoverage'),/Not compared with a description/)
    assert.equal(await page.inputValue('#worldText'),'')
  }
  await page.fill('#worldText','A ball and a giraffe. Hit the giraffe.')
  await page.waitForSelector('#buildErrorBox:not([hidden])')
  await page.fill('#answerText',reply(2.5))
  await page.waitForSelector('#buildCopyRepair:not([hidden])')
  assert.match(await v.text('buildCoverage'),/giraffe/)
  await page.close()

  // The worlds with ropes, water, belts, magnets and triggers come first and all solve in one click.
  v=await visit()
  page=v.page
  const first=await page.locator('#frontList b').allInnerTexts()
  assert.match(first.slice(0,5).join('|'),/^Pool.*\|Ball on a rope.*\|Conveyor.*\|Catch.*magnet\|Button, gate/)
  for(const name of first.slice(0,7)){
    await page.locator('#frontList button').filter({hasText:name}).click()
    await v.solved()
    assert.equal(await v.text('answerTitle'),'Found a way',name)
    const n=await page.locator('.whatIf>button').count()
    assert(n>0,name+' needs a what-if')
    // At frame 80 the crate is rotated far enough that mixing its live
    // orientation with its original position would stretch the rope.
    if(name==='Snap the rope'){
      await page.locator('#seek').evaluate(s=>{s.value=80;s.dispatchEvent(new Event('input'))})
    }
    await page.locator('.whatIf>button').first().click()
    await page.waitForFunction(()=>!/Replaying/.test(document.querySelector('.whatIf>p').textContent))
    const said=await page.innerText('.whatIf>p')
    assert.doesNotMatch(said,/Could not test/,name)
    if(name==='Snap the rope'){
      assert.match(said,/No longer works/)
      await page.locator('#seek').evaluate(s=>{s.value=s.max;s.dispatchEvent(new Event('input'))})
      await page.locator('.whatIf>button').first().click()
      await page.waitForFunction(()=>!/Replaying/.test(document.querySelector('.whatIf>p').textContent))
      assert.equal(await page.innerText('.whatIf>p'),said,'Replay time must not affect the intervention')
    }
    console.log(' ',name,'|',(await v.text('answerCount')).split('.')[0],'|',await page.innerText('.whatIf>button'),said)
    await page.click('#homeBtn')
  }
  await page.close()

  // An impossible goal says so.
  v=await visit()
  page=v.page
  await page.click('#frontStart')
  await page.fill('#worldText','A ball, a target 9 m away. Hit the target within 0.01 seconds.')
  await page.click('#buildRun')
  await v.solved()
  assert.equal(await v.text('answerTitle'),'No way found yet')
  assert.match(await v.text('answerCount'),/does not prove it is impossible/)
  assert.equal(await page.isVisible('#whatIf'),false)
  await page.close()

  // Phone width, reduced motion and keyboard only.
  v=await visit({width:390,height:844},{reducedMotion:'reduce'})
  page=v.page
  const fits=()=>page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth&&[...document.querySelectorAll('dialog[open]')].every(d=>d.scrollWidth<=d.clientWidth))
  assert(await fits(),'The start page must fit a phone')
  assert.equal(await v.text('livePause'),'Play','Nothing moves by itself with reduced motion')
  await page.focus('#frontLabs')
  await page.keyboard.press('Space')
  assert(await page.isVisible('#hiddenBtn'),'Space must press the focused button')
  assert(await fits(),'Labs must fit a phone')
  await page.keyboard.press('Escape')
  await page.focus('#frontStart')
  await page.keyboard.press('Enter')
  await page.keyboard.type('A ball, a target 4 m away. Hit the target.')
  await page.waitForSelector('#buildRun:enabled')
  assert(await fits(),'The builder must fit a phone')
  await page.keyboard.press('Control+Enter')
  await v.solved()
  assert(await fits(),'The answer must fit a phone')
  assert.equal(await page.inputValue('#seek'),'0')
  // Every control on the way has a name.
  assert.deepEqual(await page.evaluate(()=>[...document.querySelectorAll('#front button,#builder :is(button,input,textarea,select),#labs :is(a,button),#answer button,#designDialog button')]
    .filter(n=>!(n.textContent.trim()||n.getAttribute('aria-label')||n.labels?.length)).map(n=>n.outerHTML.slice(0,90))),[])
  await page.click('#answerAll')
  assert(await fits(),'The full result list must fit a phone')
  await page.click('#exitLab')
  assert(await fits(),'The editor must fit a phone')

  assert.deepEqual(errors,[])
  console.log('First visit passed: start page, ready-made worlds, three steps, what-ifs, keyboard and phone.')
}finally{await browser.close()}
