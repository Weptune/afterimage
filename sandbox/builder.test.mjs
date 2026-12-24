import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {chromium} from 'playwright'
import {starters,proceduralStarters,buildPrompt,compileBlueprint} from './src/world-prompt.js'
import {preflightRapier} from './src/preflight.js'
import {initPhysics} from './src/physics.js'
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

// Procedural world generator unit checks: deterministic seeds, variations, mechanisms, blueprint JSON & rejection.
const room1a=buildPrompt(proceduralStarters[0][1],1)
const room1b=buildPrompt(proceduralStarters[0][1],1)
const room2=buildPrompt(proceduralStarters[0][1],2)
assert.deepEqual(room1a.world.items.map(o=>o.pos),room1b.world.items.map(o=>o.pos),'Same prompt+seed must be bit-identical')
assert.notDeepEqual(room1a.world.items.map(o=>o.pos),room2.world.items.map(o=>o.pos),'Different seeds must produce distinct layouts')
// Exercise every procedural archetype & mechanism cleanly through validation + .aiworld round-trip
for(const extra of [
  'Two rooms with a swinging door, a red ball and a blue target. Hit the target.',
  'A valley with a seesaw, a boost pad, an updraft and a heavy orange ball.',
  'A tunnel with a spinning windmill, a defender, a green ball and a gold target. Hit the target.',
]){
  const built=buildPrompt(extra,3)
  assert(built.world.items.length>=6)
  const pkt=await readWorld(JSON.parse(await serializeWorld(built.world,new Map())))
  assert.equal(project(pkt.world,pkt.assets).items.length,built.world.items.length)
}
const bpJson=JSON.stringify(room1a.blueprint)
assert.deepEqual(buildPrompt(bpJson).world.items.map(o=>o.pos),room1a.world.items.map(o=>o.pos),'Blueprint JSON round-trip must match')
assert.throws(()=>buildPrompt('{"format":"wrong","version":1}'))
assert.throws(()=>compileBlueprint({format:'afterimage-blueprint',version:1,environment:{kind:'ocean'}}))

// Commit 1 regression checks: prompt fidelity, negations, explicit distances, multi-ball, strict blueprint validation & deadline cap!
const noWind=buildPrompt('A room with a ball and no wind.',1)
assert(!noWind.world.systems?.fields?.length,'Room with no wind must not add a wind field')
const d3=buildPrompt('A room with a ball and a target 3 m away. Hit the target.',1)
const d10=buildPrompt('A room with a ball and a target 10 m away. Hit the target.',1)
const gap3=d3.world.items.find(o=>o.name==='Target').pos[0]-d3.world.items[d3.actor].pos[0]
const gap10=d10.world.items.find(o=>o.name==='Target').pos[0]-d10.world.items[d10.actor].pos[0]
assert(Math.abs(gap3-3)<.01,'Target 3 m away should be placed at 3.0 m, got '+gap3)
assert(Math.abs(gap10-10)<.01,'Target 10 m away should be placed at 10.0 m, got '+gap10)
const twoBalls=buildPrompt('A room with a blue ball and a red ball and a target.',1)
assert.equal(twoBalls.world.items.filter(o=>o.kind==='Ball').length,2,'Two balls requested must create two balls')
assert.throws(()=>buildPrompt('A room with a robot arm and three green cones.'),/can’t build|Unsupported/i,'Unsupported robot arm must be rejected')
assert.throws(()=>buildPrompt('A room with a red ball and a target. Hit the target within 11 seconds.'),/10 seconds/,'Deadline >10 s must be rejected')
assert.throws(()=>buildPrompt('A room with crosswind and no wind.'),/Contradictory/i,'Contradictory wind prompt must be rejected')
for(const badBp of [
  {format:'afterimage-blueprint',version:1,environment:{kind:'room',length:-5},features:[{kind:'target'}]},
  {format:'afterimage-blueprint',version:1,environment:{kind:'open'},actor:{mass:-3},features:[{kind:'target'}]},
  {format:'afterimage-blueprint',version:1,environment:{kind:'open'},features:[{kind:'target',dynamic:'false'}]},
  {format:'afterimage-blueprint',version:1,environment:{kind:'open'},features:[{kind:'wind',strength:0},{kind:'target'}]},
  {format:'afterimage-blueprint',version:1,environment:{kind:'room',doorWdith:5},features:[{kind:'target'}]},
  {format:'afterimage-blueprint',version:1,environment:{kind:'open'},features:[{kind:'box',x:0},{kind:'box',x:0},{kind:'target'}]},
])assert.throws(()=>compileBlueprint(badBp),undefined,JSON.stringify(badBp))

// Commit 2 regression checks: exact Rapier collision preflight across 16 seeds + 32 distinct physical layouts!
await initPhysics()
assert.equal(compileBlueprint({format:'afterimage-blueprint',version:1,environment:{kind:'open'},features:[{kind:'target'}]}).variation.fixed,true)
for(const [name,text] of [...proceduralStarters,['Composed','A corridor with a swinging pendulum, a hinged gate, a bridge and 6 dominoes. Knock over all the dominoes.']]){
  const distinct=new Set()
  for(let s=1;s<=32;s++){
    const p=buildPrompt(text,s)
    distinct.add(JSON.stringify([p.world.gravity,p.world.items.map(o=>[o.kind,o.pos,o.rot,o.size,o.dynamic,o.mass,o.spin]),p.world.systems??null]))
    if(s<=16){
      const clashes=preflightRapier(p.world,{tol:0.008})
      assert.deepEqual(clashes,[],name+' seed '+s+' had initial penetration: '+JSON.stringify(clashes))
    }
  }
  assert.equal(distinct.size,32,name+' must produce 32 distinct layouts across seeds 1..32, got '+distinct.size)
}

const browser=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
try{
  const page=await browser.newPage({viewport:{width:1366,height:768}})
  const errors=[]
  page.on('pageerror',e=>{console.error(e.message);errors.push(e.message)})
  page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())})
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,300))})
  await page.goto(pathToFileURL('dist/Build-a-world.html').href)
  await page.waitForSelector('#builder[open]')
  // The layout number and the longer list of worlds open once and stay open.
  const openDetails=async()=>{
    await page.click('#buildDetailsBtn')
    await page.click('#buildMoreWorlds')
  }
  await openDetails()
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
    // The short answer comes first. The full result list is one click away and stays open.
    if(!i){
      assert.equal(await page.innerText('#answerTitle'),'Found a way')
      await page.click('#answerAll')
    }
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
  // Test all 6 procedural worlds end-to-end offline (including joints, wind fields, moving patrol obstacle, terrain, roads, rooms & maze)!
  for(const [i,[name,text]] of proceduralStarters.entries()){
    await page.click('#buildWorld')
    await page.getByRole('button',{name,exact:true}).click()
    await page.fill('#buildSeed','1')
    assert.equal(await page.inputValue('#worldText'),text)
    await page.screenshot({path:'test-output/proc-build-'+i+'.png'})
    await page.click('#buildRun')
    await page.waitForFunction(()=>document.querySelector('#evidence').textContent.includes('replay verified'),null,{timeout:90000})
    const evidence=await page.innerText('#evidence')
    assert.match(evidence,/Goal met · replay verified/,name+' failed: '+evidence)
    assert.match(await page.innerText('#goalStats'),/of 255 launches succeeded/)
    assert.match(evidence,/Goal met at 120, 240 and 480 Hz/,name+' failed 3-rate check: '+evidence)
    console.log('[Procedural]',name,await page.innerText('#goalStats'),evidence)
    await page.screenshot({path:'test-output/proc-built-'+i+'.png'})
    await page.click('#exitLab')
  }
  // Verify Commit 1 browser contracts:
  // 1) Classic High arc disables Blueprint JSON toggle & Reroll (fixed layout!)
  await page.click('#buildWorld')
  await page.getByRole('button',{name:'High arc',exact:true}).click()
  assert.equal(await page.isDisabled('#buildModeJson'),true,'Classic prompt must disable Blueprint JSON instead of substituting a room')
  assert.equal(await page.isDisabled('#buildReroll'),true,'Fixed classic layout must disable Reroll')

  // 2) Single effective seed: JSON seed 42 syncs UI and is NOT overwritten by stale seed 7; inline seed 57 updates on reroll!
  await page.getByRole('button',{name:'Room & doorway',exact:true}).click()
  await page.fill('#buildSeed','7')
  const bp42=JSON.stringify({format:'afterimage-blueprint',version:1,seed:42,environment:{kind:'room'},features:[{kind:'target'}]})
  await page.fill('#worldText',bp42)
  await page.waitForFunction(()=>document.querySelector('#buildSeed').value==='42'&&!document.querySelector('#buildEdit').disabled)
  await page.click('#buildEdit')
  await page.click('#buildWorld')
  assert.equal(await page.inputValue('#buildSeed'),'42','Exported/reopened JSON seed must remain 42')
  // Preserve JSON edits across Prompt <-> Blueprint JSON mode switching!
  await page.click('#buildModePrompt')
  await page.click('#buildModeJson')
  assert.equal(JSON.parse(await page.inputValue('#answerText')).seed,42,'JSON edits must persist across mode switches')
  // Inline seed 57 + Reroll updates both UI and built world to 58!
  await page.fill('#worldText','A room with a ball and target seed 57. Hit the target.')
  await page.waitForFunction(()=>document.querySelector('#buildSeed').value==='57'&&!document.querySelector('#buildEdit').disabled)
  await page.click('#buildReroll')
  assert.equal(await page.inputValue('#buildSeed'),'58')
  assert.match(await page.inputValue('#worldText'),/seed 58/,'Reroll must update inline seed in prompt')

  // 3) Patrol inspector renders editable Patrol properties (never undefined) + real .aiworld download & fresh-page reimport!
  await page.getByRole('button',{name:'Road & patrol',exact:true}).click()
  await page.fill('#buildSeed','1')
  await page.click('#buildReroll')
  assert.equal(await page.inputValue('#buildSeed'),'2')
  await page.click('#buildEdit')
  await page.click('#worldTab')
  const inspTxt=await page.locator('#inspector').innerText()
  assert.match(inspTxt,/Patrol Z.*Moving barrier/,'Inspector must render Patrol Z cleanly')
  assert(!inspTxt.includes('undefined'),'Inspector must never display undefined for patrol agents')
  assert(await page.locator('#inspector input[data-patrol="0"][data-prop="amplitude"]').count()===1,'Patrol amplitude must be editable')
  const expDlP=page.waitForEvent('download')
  await page.click('#exportWorld')
  const expBytes=readFileSync(await (await expDlP).path())
  const expJson=JSON.parse(expBytes.toString('utf8'))
  assert.equal(expJson.world.context.extensions.builder.seed,2,'Exported .aiworld must store seed 2')
  // Fresh page load + reimport exported .aiworld -> seed 2 & patrol restored!
  await page.goto(pathToFileURL('dist/Build-a-world.html').href)
  await page.waitForSelector('#builder[open]')
  await page.keyboard.press('Escape')
  await page.setInputFiles('#picker',{name:'road-seed2.aiworld',mimeType:'application/json',buffer:expBytes})
  await page.waitForFunction(()=>document.querySelector('#title').textContent.includes('Curved road · Seed 2'))
  await page.click('#buildWorld')
  await openDetails()
  assert.equal(await page.inputValue('#buildSeed'),'2','Fresh-page reimport must preserve seed 2')
  await page.keyboard.press('Escape')

  // Browser E2E Commit 3 contrast demo: SAME Room scene with 3 distinct goals
  // (a) unconstrained "Hit the target" -> (b) "through the doorway without touching doorway walls" -> (c) "without going through the doorway"
  await page.click('#buildWorld')
  await page.getByRole('button',{name:'Room & doorway',exact:true}).click()
  await page.fill('#buildSeed','1')
  await page.click('#buildRun')
  await page.waitForFunction(()=>document.querySelector('#evidence').textContent.includes('Goal met at 120, 240 and 480 Hz'),null,{timeout:90000})
  assert.match(await page.innerText('#evidence'),/Goal met · replay verified/)

  // Open Counterfactual Comparison UI on the exact 255-launch unconstrained Room pool (worker-backed, non-blocking!)
  // Measure actual main-thread long tasks over the ENTIRE comparison job via PerformanceObserver!
  await page.evaluate(()=>{
    window.__longTasks=[]
    window.__ltObs=new PerformanceObserver(list=>{for(const e of list.getEntries())window.__longTasks.push(e.duration)})
    try{window.__ltObs.observe({type:'longtask',buffered:false})}catch{}
  })
  const cfOpenMs=await page.locator('#openCf').evaluate(el=>{const t=performance.now();el.click();return performance.now()-t})
  assert(cfOpenMs<500,'Opening #cfDialog must not block main thread (took '+cfOpenMs.toFixed(1)+' ms)')
  await page.waitForSelector('#cfDialog[open]')
  await page.waitForSelector('#cfGoalProgress',{state:'hidden',timeout:90000})
  assert.match(await page.innerText('#cfPoolLabel'),/Same 255 velocities re-scored/)
  const cfGoalText=await page.innerText('#cfGoalTable')
  assert.match(cfGoalText,/62 \/ 255/)
  assert.match(cfGoalText,/3 \/ 255/)
  assert.match(cfGoalText,/59 \/ 255/)
  await page.screenshot({path:'test-output/cf-fixed-pool.png'})

  const cfTabMs=await page.locator('#cfTabWorld').evaluate(el=>{const t=performance.now();el.click();return performance.now()-t})
  assert(cfTabMs<500,'Switching to World interventions tab must not block main thread (took '+cfTabMs.toFixed(1)+' ms)')
  await page.waitForSelector('#cfWorldProgress',{state:'hidden',timeout:90000})
  const maxLongTask=await page.evaluate(()=>{
    window.__ltObs?.disconnect()
    return window.__longTasks.length?Math.max(...window.__longTasks):0
  })
  assert(maxLongTask<400,'Longest main-thread task during counterfactual comparison must stay below 400 ms (got '+maxLongTask.toFixed(1)+' ms)')
  const cfWorldText=await page.innerText('#cfWorldTable')
  assert.match(cfWorldText,/Double Launch ball mass/)
  assert.match(cfWorldText,/Remove Doorway partition/)
  assert.match(cfWorldText,/120Hz/)
  await page.screenshot({path:'test-output/cf-interventions.png'})
  await page.click('#cfClose')

  await page.fill('#goalText','Hit the target through the doorway without touching doorway walls')
  await page.click('#runBatch')
  await page.waitForFunction(()=>document.querySelector('#evidence').textContent.includes('Goal met at 120, 240 and 480 Hz'),null,{timeout:90000})
  const throughEv=await page.innerText('#evidence')
  assert.match(throughEv,/Goal met · replay verified/)
  assert.match(throughEv,/Pass through the doorway.*Doorway \(\+X,/)
  assert.match(throughEv,/Goal met at 120, 240 and 480 Hz/)
  await page.screenshot({path:'test-output/room-through-doorway.png'})

  // Verify invalidated doorway intervention blocks silent goal relaxation + NO EFFECT on mass + Flip points + Side-by-side replay!
  await page.click('#openCf')
  await page.waitForSelector('#cfGoalProgress',{state:'hidden',timeout:90000})
  await page.click('#cfTabWorld')
  await page.waitForSelector('#cfWorldProgress',{state:'hidden',timeout:90000})
  const massRow=page.locator('#cfWorldTable tr').filter({hasText:'Double'})
  assert.match(await massRow.innerText(),/no effect: never touches a movable body/i,'Room 2x mass must report no effect when ball never touches a movable body')
  // Test Flip points tab & Side-by-side synchronized replay!
  await page.click('#cfTabFlips')
  await page.waitForSelector('#cfFlipsProgress',{state:'hidden',timeout:90000})
  const flipsTxt=await page.innerText('#cfFlipsTable')
  assert.match(flipsTxt,/no effect: never touches a movable body/i,'Flip points mass row must report no effect on fixed-only room')
  assert.match(flipsTxt,/Gravity/i)
  const sideBtn=page.locator('#cfFlipsTable button[data-replay-flip]').first()
  assert(await sideBtn.count()>=1,'At least one flipped parameter must offer Side-by-side replay')
  await sideBtn.click()
  await page.waitForSelector('#cfReplayPane:not([hidden])',{timeout:30000})
  await page.waitForFunction(()=>!document.querySelector('#cfDivNote').textContent.includes('Computing'),null,{timeout:30000})
  const metaTxt=await page.innerText('#cfReplayMeta')
  const divTxt=await page.innerText('#cfDivNote')
  const conTxt=await page.innerText('#cfContactNote')
  assert.match(metaTxt,/Differences under \d+ cm could be simulation error/i,'Side-by-side meta must explain timestep error in plain words')
  assert.match(divTxt,/First divergence:/i)
  assert.match(conTxt,/First contact difference:/i)
  // Verify Div and Hit Δ marker pins do NOT overlap vertically!
  const pinBoxes=await page.evaluate(()=>{
    const d=document.querySelector('.cfPin.div')?.getBoundingClientRect()
    const c=document.querySelector('.cfPin.con')?.getBoundingClientRect()
    return {div:d?{top:d.top,bottom:d.bottom,left:d.left,right:d.right}:null,con:c?{top:c.top,bottom:c.bottom,left:c.left,right:c.right}:null}
  })
  if(pinBoxes.div&&pinBoxes.con){
    const vertOverlap=Math.min(pinBoxes.div.bottom,pinBoxes.con.bottom)-Math.max(pinBoxes.div.top,pinBoxes.con.top)
    assert(vertOverlap<=1,'Div and Hit Δ timeline markers must be on separate non-overlapping rows (overlap='+vertOverlap+'px)')
  }
  await page.screenshot({path:'test-output/cf-side-by-side-replay.png'})
  await page.click('#cfReplayBack')
  await page.click('#cfTabWorld')
  const rmRow=page.locator('#cfWorldTable tr').filter({hasText:'Remove Doorway'})
  assert.match(await rmRow.innerText(),/INVALIDATED/)
  assert.equal(await rmRow.getByRole('button',{name:'Replan here'}).count(),0,'Invalidated doorway must NOT offer automatic Replan here')
  await rmRow.getByRole('button',{name:'Edit goal…'}).click()
  await page.waitForSelector('#cfDialog[open]',{state:'hidden'})
  assert.equal(await page.inputValue('#goalText'),'Hit the target through the doorway without touching doorway walls','Edit goal must preserve original objective without silent relaxation')
  assert.equal(await page.isDisabled('#runBatch'),true,'Deleted doorway must keep Find actions disabled until user changes goal')
  await page.click('#exitLab')
  await page.click('#undo')
  await page.click('#explore')
  await page.fill('#goalText','Find every way to hit the target without going through the doorway')
  await page.click('#runBatch')
  await page.waitForFunction(()=>document.querySelector('#evidence').textContent.includes('Goal met at 120, 240 and 480 Hz'),null,{timeout:90000})
  const bypassEv=await page.innerText('#evidence')
  assert.match(bypassEv,/Goal met · replay verified/)
  assert.match(bypassEv,/Bypass the doorway.*Bypassed over Doorway/)
  assert.match(bypassEv,/Goal met at 120, 240 and 480 Hz/)
  await page.screenshot({path:'test-output/room-bypass-shortcut.png'})
  await page.click('#exitLab')

  // Review-4 Commit 1 browser check: numbered goal "Hit #10 through the doorway" with dominoes -> remove doorway -> Edit goal remaps #10 to Target's new index (NOT Domino 4)!
  await page.click('#buildWorld')
  await page.fill('#worldText','A room with a doorway, a red ball, a target and a row of 6 dominoes. Hit #10 through the doorway.')
  await page.fill('#buildSeed','1')
  await page.click('#buildRun')
  await page.waitForSelector('#openCf:enabled',{timeout:90000})
  await page.waitForSelector('#watch:enabled')
  await page.click('#openCf')
  await page.waitForSelector('#cfGoalProgress',{state:'hidden',timeout:90000})
  await page.click('#cfTabWorld')
  await page.waitForSelector('#cfWorldProgress',{state:'hidden',timeout:90000})
  await page.locator('#cfWorldTable tr').filter({hasText:'Remove Doorway'}).getByRole('button',{name:'Edit goal…'}).click()
  await page.waitForSelector('#cfDialog[open]',{state:'hidden'})
  const remappedGoalVal=await page.inputValue('#goalText')
  assert.equal(remappedGoalVal,'Hit #6 through the doorway','Edit goal must remap #10 to Target (#6), never leaving stale #10 pointing at Domino 4')
  await page.fill('#goalText','Hit #6')
  assert.match(await page.innerText('#interpretation'),/Hit Target #6/)
  await page.click('#exitLab')

  // Verify two-ball actor-swap guard, explicit swap parity, complete export, and Original (id 0) selection!
  await page.click('#buildWorld')
  await page.fill('#worldText','A red ball, a blue ball 3 m ahead offset 3 m right, a target 4 m ahead. Shoot the red ball at the target.')
  await page.click('#buildRun')
  await page.waitForSelector('#openCf:enabled',{timeout:90000})
  await page.waitForSelector('#watch:enabled')
  await page.click('#openCf')
  await page.waitForSelector('#cfGoalProgress',{state:'hidden',timeout:90000})
  await page.fill('#cfExtraGoal','Shoot the blue ball at the target')
  await page.press('#cfExtraGoal','Enter')
  await page.waitForSelector('#cfGoalProgress',{state:'hidden',timeout:90000})
  const strictRow=page.locator('#cfGoalTable tr').filter({hasText:'Shoot the blue ball'})
  assert.match(await strictRow.innerText(),/Changes launch object/i,'Default objective mode must reject actor swap')
  await page.check('#cfAllowSwap')
  await page.waitForSelector('#cfGoalProgress',{state:'hidden',timeout:90000})
  assert.match(await strictRow.innerText(),/Actor swapped → Ball 2/i)
  const cfDl=page.waitForEvent('download')
  await page.click('#cfExportJson')
  const cfExport=JSON.parse(readFileSync(await (await cfDl).path()))
  assert.equal(cfExport.format,'afterimage-counterfactual-comparison')
  assert(cfExport.worldFingerprint&&cfExport.actorId)
  const blueRow=cfExport.comparisons.find(c=>c.goal==='Shoot the blue ball at the target')
  const redRow=cfExport.comparisons.find(c=>c.goal==='Shoot the red ball at the target')
  assert(blueRow.passCount<redRow.passCount,'Re-frozen Blue ball must NOT copy Red ball pass count ('+blueRow.passCount+' vs '+redRow.passCount+')')
  await page.click('#cfClose')
  // Select Original (id 0, 0.00 m/s) and verify World interventions compares Original (NOT #009)!
  await page.click('#baseline')
  await page.waitForSelector('#watch:enabled')
  assert.match(await page.innerText('#launchId'),/^Original/)
  await page.click('#openCf')
  await page.waitForSelector('#cfGoalProgress',{state:'hidden',timeout:90000})
  await page.click('#cfTabWorld')
  await page.waitForSelector('#cfWorldProgress',{state:'hidden',timeout:90000})
  assert.match(await page.innerText('#cfWorldLabel'),/Selected Original \(0\.00 m\/s\)/,'Selecting Original must compare Original, not substitute a passing launch')
  await page.click('#cfClose')
  await page.click('#exitLab')

  const previous=await page.inputValue('#editorGoal')
  const oldTitle=await page.innerText('#title')
  await page.click('#buildWorld')
  await page.fill('#worldText','A robot on a boat')
  await page.waitForSelector('#buildError:not([hidden])')
  assert(await page.isDisabled('#buildRun'))
  assert(await page.isDisabled('#buildEdit'))
  // Review-5 Commit 1 live checks:
  // 1) Floating box in pasted JSON must fail live off-thread 2 s settle check and block building!
  await page.fill('#worldText',JSON.stringify({
    format:'afterimage-scene',version:1,name:'Floating mid-air box',actor:'box',goal:'Travel 2 m',
    parts:[{id:'box',kind:'box',name:'Floating box',pos:[0,2.5,0],size:[0.7,0.7,0.7],dynamic:true,mass:1}],
  }))
  await page.waitForFunction(()=>document.querySelector('#buildSettleWarn')?.textContent.includes('2 s settle test failed'),null,{timeout:15000})
  assert(await page.isDisabled('#buildRun'),'Floating box must block Build & search until fixed or accepted')
  // Verify Copy instructions for any AI assistant + Copy repair prompt buttons work cleanly!
  await page.waitForSelector('#buildCopyRepair:not([hidden])')
  await page.click('#buildCopyRepair')
  const copiedRep=await page.getAttribute('#buildCopyAi','data-last-copied')
  assert.match(copiedRep||'',/2 s settle test failed/i,'Copy repair prompt must include the exact settle error')
  await page.click('#buildCopyAi')
  const copiedAi=await page.getAttribute('#buildCopyAi','data-last-copied')
  assert.match(copiedAi||'',/afterimage-scene/i,'Copy instructions for any AI assistant must include the schema and examples')
  // 2) "Start from an example" dropdown loads editable afterimage-scene JSON (standalone -> unchecked, never green "built: Pasted")!
  await page.selectOption('#buildSceneExamples','basketball_hoop')
  await page.waitForFunction(()=>document.querySelector('#buildSettleStatus')?.textContent.includes('Preflight & 2 s settle'),null,{timeout:15000})
  assert.equal(await page.isDisabled('#buildRun'),false,'Example JSON passing 2 s settle must enable Build & search')
  assert.match(await page.innerText('#buildCoverage'),/Not compared with a description/i,'Standalone example JSON must say Not compared with a description')
  // 3) Review-6 Commit 1 browser repro:
  //    a) Build valid scene, then type giraffe prompt -> error appears AND old coverage chips are cleared!
  await page.fill('#worldText','A red ball, a 2 m tall wall 4 m away and a blue target 4 m beyond the wall. Hit the target without touching the wall.')
  await page.waitForFunction(()=>document.querySelector('#buildCoverage')?.textContent.includes('red ball')&&document.querySelector('#buildSettleStatus')?.textContent.includes('Preflight & 2 s settle'),null,{timeout:15000})
  await page.fill('#worldText','A room with a doorway, a ball, a target and a giraffe. Hit the giraffe.')
  await page.waitForSelector('#buildError:not([hidden])')
  assert.equal(await page.isHidden('#buildCoverage'),true,'Failed build must clear stale coverage chips from previous scene')
  //    b) Paste fenced assistant JSON with only ball+target -> sentence stays above JSON, giraffe/doorway/goal flagged, Build & search BLOCKED, repair prompt includes giraffe!
  const badAssistantReply='Sure! Here is a scene:\n```json\n'+JSON.stringify({
    format:'afterimage-scene',version:1,name:'Ball and target',actor:'ball',goal:'Hit the target',
    parts:[
      {id:'ball',kind:'ball',name:'Ball',pos:[-3,0.4,0],radius:0.4,dynamic:true,mass:2},
      {id:'target',kind:'box',name:'Target',pos:[3,0.7,0],size:[0.8,1.4,1.4]},
    ],
  })+'\n```\nEnjoy!'
  await page.fill('#worldText',badAssistantReply)
  await page.waitForFunction(()=>!document.querySelector('#buildRequestBanner')?.hidden&&document.querySelector('#buildSettleStatus')?.textContent.includes('Preflight & 2 s settle'),null,{timeout:15000})
  assert.equal(await page.isHidden('#buildRequestBanner'),false,'Original user sentence must stay visible above pasted JSON')
  assert.match(await page.innerText('#buildRequestText'),/giraffe/i)
  const pasteCovTxt=await page.innerText('#buildCoverage')
  assert.match(pasteCovTxt,/This answer was not checked against your sentence/i,'Missing claims must warn answer was not checked')
  assert.match(pasteCovTxt,/giraffe/i,'Coverage must flag unverified giraffe')
  assert.match(pasteCovTxt,/Goal changed/i,'Coverage must flag changed goal')
  assert.equal(await page.isDisabled('#buildRun'),true,'Missing claims / giraffe / changed goal must block Build & search until fixed or accepted')
  assert(await page.locator('#buildRequestText u.uncovWord').count()>=1,'Uncovered words must be underlined in user sentence banner')
  await page.click('#buildCopyRepair')
  const giraffeRep=await page.getAttribute('#buildCopyAi','data-last-copied')
  assert.match(giraffeRep||'',/giraffe/i,'Repair prompt must include missing giraffe')
  assert.match(giraffeRep||'',/Goal changed/i,'Repair prompt must include changed goal')
  //    c) Assistant refusal JSON shows refusal reason cleanly (never "Unknown blueprint field")
  await page.fill('#worldText','```json\n{"refused": true, "reason": "Water buoyancy is unsupported."}\n```')
  await page.waitForFunction(()=>document.querySelector('#buildError')?.textContent.includes('Assistant refused: Water buoyancy'),null,{timeout:10000})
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
  await page.waitForSelector('#buildAcceptPartial:visible',{timeout:10000})
  await page.check('#buildAcceptPartial')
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
