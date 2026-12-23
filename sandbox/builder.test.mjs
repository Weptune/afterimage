import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {chromium} from 'playwright'
import {starters,buildPrompt} from './src/world-prompt.js'
import {serializeWorld,project,readWorld} from './src/interchange.js'

const prompt='Build a world with a 2.5 kg red ball, a small box 3 metres away and a stack of four blue cylinders 2 m ahead offset 50 cm left in Mars gravity. Hit the box.'
const {world,actor,goal}=buildPrompt(prompt)
assert.equal(world.gravity,3.71)
assert.equal(world.items[actor].mass,2.5)
assert.equal(world.items.length,6)
assert.deepEqual(world.items.map(o=>o.pos[0]),[-2.5,.5,2.5,2.5,2.5,2.5])
assert.equal(world.items[5].pos[2],-.5)
assert.equal(world.items[5].pos[1],1.08*3.5)
assert.notEqual(world.items[3].size,world.items[4].size)
const packet=await readWorld(JSON.parse(await serializeWorld(world,new Map())))
assert.deepEqual(project(packet.world,packet.assets).context,world.context)
assert.equal(buildPrompt('A wall, a red ball and a purple target').actor,1)
assert.equal(buildPrompt('A blue ball, a teal ball and a target. Shoot the teal ball at the target.').actor,1)
assert.equal(buildPrompt('A ball and a target. Hit the target within 5 seconds.').seconds,6)
assert.equal(buildPrompt('A ball, a row of 7 dominoes spaced 40 cm apart').goal,'Knock over all the dominoes')
const moon=buildPrompt(starters[5][1]).world
assert.deepEqual(moon.items.map(o=>o.pos[0]),[-6,0,6])
assert.equal(moon.items[1].size[1],3)
assert.equal(moon.gravity,1.62)
for(const invalid of [
  '', 'a car on a highway', 'a ball floating above the floor', 'a wall and a target',
  'a ball, a target 0.1 m away', 'a ball, 9 dominoes spaced 10 cm apart',
  'a stack of 40 cubes', 'a stack of 2 balls', 'a row of zero boxes',
  'a ball and 40 boxes and 40 cones', 'a ball, a 2 kg fixed wall',
  'a green blue ball', 'a ball in gravity 50', 'a ball, a target. Hit the wall.',
  'a ball and 2 targets. Hit the target.', 'a ball, a target. Hit the target within 20 seconds.',
  'a ball. Travel 5 m. Stop immediately.'
])assert.throws(()=>buildPrompt(invalid),undefined,invalid)

const browser=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
try{
  const page=await browser.newPage({viewport:{width:1366,height:768}})
  const errors=[]
  page.on('pageerror',e=>{console.error(e.message);errors.push(e.message)})
  page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())})
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,300))})
  await page.goto(pathToFileURL('dist/Build-a-world.html').href)
  await page.waitForSelector('#builder[open]')
  for(const [i,[name,text]] of starters.entries()){
    if(i)await page.click('#buildWorld')
    await page.getByRole('button',{name,exact:true}).click()
    assert.equal(await page.inputValue('#worldText'),text)
    await page.screenshot({path:'test-output/build-'+i+'.png'})
    await page.click('#buildRun')
    await page.waitForFunction(()=>document.querySelector('#evidence').textContent.includes('replay verified'),null,{timeout:90000})
    const evidence=await page.innerText('#evidence')
    assert.match(evidence,/Goal met · replay verified/)
    assert.match(await page.innerText('#goalStats'),/of 255 launches succeeded/)
    console.log(name,await page.innerText('#goalStats'),evidence)
    await page.screenshot({path:'test-output/built-'+i+'.png'})
    assert.match(evidence,/Goal met at 120, 240 and 480 Hz/)
    assert.match(await page.innerText('#stepReport'),/vs 120 Hz/)
    console.log(name,await page.innerText('#stepReport'))
    if(name==='Relay'){
      assert.match(evidence,/failed the check/)
      await page.locator('#resultList .choose').first().click()
      await page.waitForSelector('#watch:enabled')
      assert.match(await page.innerText('#evidence'),/Goal changes at finer timesteps/)
    }
    if(i===0){
      await page.locator('#resultList .choose').nth(1).click()
      await page.waitForSelector('#applyLaunch:enabled')
      assert.match(await page.innerText('#evidence'),/Goal met · replay verified/)
      await page.selectOption('#goalShow','miss')
      await page.waitForSelector('#watch:enabled')
      assert.match(await page.innerText('#evidence'),/Goal unmet/)
    }
    await page.click('#exitLab')
  }
  const previous=await page.inputValue('#editorGoal')
  const oldTitle=await page.innerText('#title')
  await page.click('#buildWorld')
  await page.fill('#worldText','A robot on a boat')
  await page.waitForSelector('#buildError')
  assert(await page.isDisabled('#buildRun'))
  assert(await page.isDisabled('#buildEdit'))
  await page.keyboard.press('Escape')
  assert.equal(await page.innerText('#title'),oldTitle)
  assert.equal(await page.inputValue('#editorGoal'),previous)
  await page.click('#buildWorld')
  await page.fill('#worldText',prompt)
  await page.click('#buildEdit')
  assert.equal(await page.innerText('#count'),'6')
  assert.equal(await page.inputValue('#editorGoal'),goal)
  const download=page.waitForEvent('download')
  await page.click('#save')
  const file=await download
  await page.click('#undo')
  assert.equal(await page.innerText('#title'),oldTitle)
  assert.equal(await page.inputValue('#editorGoal'),previous)
  await page.click('#redo')
  assert.equal(await page.inputValue('#editorGoal'),goal)
  await page.click('#undo')
  await page.setInputFiles('#picker',{name:file.suggestedFilename(),mimeType:'application/json',
    buffer:readFileSync(await file.path())})
  await page.waitForFunction(()=>document.querySelector('#count').textContent==='6')
  assert.equal(await page.inputValue('#editorGoal'),goal)
  await page.click('#buildWorld')
  assert.equal(await page.inputValue('#worldText'),prompt)
  await page.click('#buildRun')
  await page.waitForSelector('#watch:enabled')
  assert.match(await page.innerText('#evidence'),/Goal met · replay verified/)
  await page.click('#exitLab')
  await page.click('#buildWorld')
  // A valid but unreachable goal must not be advertised as solved.
  await page.fill('#worldText','A ball, a target 9 m away. Hit the target within 0.01 seconds.')
  await page.click('#buildRun')
  await page.waitForSelector('#watch:enabled')
  assert.match(await page.innerText('#evidence'),/Goal unmet/)
  assert.match(await page.innerText('#goalStats'),/No solution in 255 launches/)
  await page.goto(pathToFileURL('dist/Afterimage.html').href+'#build')
  await page.waitForSelector('#builder[open]')
  await page.setViewportSize({width:1024,height:640})
  assert(await page.locator('#builder').evaluate(el=>el.scrollWidth===el.clientWidth))
  assert.deepEqual(errors,[])
  console.log('Generated worlds, verified launches, failure states, undo, save and reopen passed offline.')
}finally{await browser.close()}
