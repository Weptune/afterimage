import assert from 'node:assert/strict'
import { mkdirSync, readFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { chromium } from 'playwright'
import { sample,make,createView } from './src/world.js'
import { Simulation,initPhysics } from './src/physics.js'
import { freeze,simulate,sameOutcome } from './src/branches.js'
import { parseGoal } from './src/language.js'
import { planner,automaticLimits,bestFirst } from './src/planner.js'
import { eligible,forecast,shortlist } from './src/learned.js'
import { shotFrame } from './src/shot-features.js'

await initPhysics()
const world=sample()
const slide=JSON.parse(readFileSync('examples/Slide.afterimage')).scene
const parse=t=>parseGoal(t,slide,11)
const direct=parse('hit the bumper and avoid obstacle 1')
assert(eligible(slide,direct,2))
assert(!eligible(slide,direct,1))
assert(!eligible(slide,parse('hit obstacle 1 then hit the bumper'),4))
const limited={min:2,max:4,heading:60,spread:10,down:-1,up:1,count:16,seconds:2}
const proposals=shortlist(slide,direct,limited)
assert.deepEqual(proposals,shortlist(slide,direct,limited))
assert.equal(proposals.length,7)
for(const [x,y,z] of proposals){
  assert(Math.hypot(x,z)>=1.9999&&Math.hypot(x,z)<=4.0001&&y>=-1&&y<=1)
  assert(Math.abs(Math.atan2(z,x)*180/Math.PI-60)<=10.0001)
}
const prediction=forecast(shotFrame(slide,direct).features(proposals[0]))
assert(prediction.hit>=0&&prediction.hit<=1&&prediction.path.length===24&&prediction.path.every(Number.isFinite))
const ordered=parse('Can you make the ball hit obstacle two, then the end bumper, while avoiding the first obstacle?')
assert.deepEqual(ordered.rules.map(r=>r.target),[9,3,8])
assert.equal(ordered.rules[1].after,9)
assert.equal(parse('Hit #4 with the ball').actor,11)
assert.equal(parse('Hit the bumper within 0.05 seconds').rules[0].deadline,.05)
assert.equal(parse('Finish within 0.05m of #4').rules[0].value,.05)
assert.deepEqual(parse('Hit the bumper without hitting any obstacles').rules[1].targets,[8,9,10])
assert.equal(parseGoal('Get the orange ball to hit domino 1',world,3).actor,0)
assert.equal(parseGoal('Move target 2 by at least 20 cm',world,0).rules[0].value,.2)
assert.throws(()=>parse('Hit an obstacle'),/Which/)
assert.throws(()=>parse('Hit the moon'),/No match/)
assert.throws(()=>parse('Move the end bumper'),/fixed/)
assert.throws(()=>parse('Hit the ball'),/different launch/)
assert.throws(()=>parse('Hit obstacle 1 and avoid all obstacles'),/single hit/)
assert.throws(()=>parse('Hit the end bumper and teleport to Paris'))
assert.throws(()=>parse('Travel -2m'))
assert.throws(()=>parse('Hit obstacle 1 without hitting it twice'))
const setup=w=>new Simulation(w,new Map(),new Map(w.items.map(o=>[o.id,createView(o,new Map())])))
{
  const relay=JSON.parse(readFileSync('examples/relay.afterimage')).scene
  const goal=parseGoal('Make Cue hit Goal via Relay',relay,2)
  assert.deepEqual(goal,{actor:0,rules:[{kind:'hit',target:1,via:2}]})
  assert.throws(()=>parseGoal('Hit Goal via Cue',relay,0))
  const run=()=>{
    const sim=setup(relay),snapshot=freeze(sim,relay,0)
    sim.free()
    snapshot.goal=goal
    const a={id:1,vel:relay.items[0].vel}
    const row=simulate(snapshot,a,2)
    assert(sameOutcome(row,simulate(snapshot,a,2,true)))
    return row
  }
  const result=run()
  assert(result.score.pass&&result.score.tests[0].first<result.score.tests[0].relayTick)
  assert(!result.hits.some(([i])=>i===1))
  relay.items[2].pos[2]=1.5
  relay.items[0].vel=[12,0,0]
  assert.equal(run().score.tests[0].detail,'Direct hit')
  relay.items[2].pos[2]=0
  relay.items[2].vel=[10,0,0]
  relay.items[0].vel=[0,0,0]
  const unrelated=run()
  assert(unrelated.score.tests[0].relayTick&&!unrelated.score.pass&&!unrelated.hits.length)
}
const sim=setup(world)
const f=freeze(sim,world,0)
f.goal=parseGoal('Hit Target 5 without touching Domino 01',world,0)
const params={seconds:4,count:32,...automaticLimits(world,f.goal,4)}
const generate=planner(world,f.goal,params)
const repeat=planner(world,f.goal,params)
const rows=[]
for(let round=0;round<3;round++){
  const actions=generate(round,rows)
  assert.deepEqual(actions,repeat(round,rows.slice().reverse()))
  for(const a of actions)rows.push(simulate(f,a,4))
}
assert.equal(rows.length,params.count)
assert(!rows[0].score.pass)
const best=rows.filter(r=>r.id).sort(bestFirst)[0]
assert(best.score.pass)
assert(best.hits.some(([i])=>world.items[i].name==='Target 5'))
assert(!best.hits.some(([i])=>world.items[i].name==='Domino 01'))
const replay=simulate(f,{id:best.id,vel:best.vel},4,true)
assert(sameOutcome(best,replay))
assert(!sameOutcome({...best,score:null},replay))
const applied=structuredClone(world)
applied.items[0].vel=best.vel
const editor=setup(applied)
for(let k=0;k<=240;k++){
  if(k)editor.step()
  f.dynamic.forEach(([index],j)=>{
    const pos=(k*f.dynamic.length+j)*7
    assert.deepEqual(editor.frames[k].slice(index*13,index*13+7),replay.poses.slice(pos,pos+7))
  })
}
editor.free()
const first=best.hits.find(([i])=>world.items[i].name==='Target 5')[1]
f.goal=parseGoal('Hit Target 5 within '+(first-1)/120+' seconds',world,0)
assert(!simulate(f,{id:1,vel:best.vel},4).score.pass)
f.goal=parseGoal('Knock over at least six dominoes and move Target 2 by 5cm',world,0)
const baseline=simulate(f,{id:0,vel:[0,0,0]},4)
assert(baseline.score.pass)
assert.equal(baseline.score.tests[0].detail,'6 of 8')
const limits={...params,heading:175,spread:12,min:1,max:5,down:-2,up:.5}
const bounded=planner(world,f.goal,limits)
for(let round=0;round<3;round++){
  for(const {id,vel:[x,y,z]} of bounded(round,rows)){
    if(!id)continue
    const heading=Math.atan2(z,x)*180/Math.PI
    assert(Math.abs((heading-175+540)%360-180)<=12.00001)
    assert(Math.hypot(x,z)<=5.00001&&Math.hypot(x,z)>=.99999&&y>=-2&&y<=.5)
  }
}
sim.free()
for(const reverse of [false,true]){
  const w=sample('empty')
  w.items=[make('Ball',[0,2,0]),make('Box',[0,.3,0],{dynamic:false,size:[4,.6,4],name:'Deck'})]
  if(reverse)w.items.reverse()
  const s=setup(w),i=Number(reverse),frozen=freeze(s,w,i)
  frozen.goal=parseGoal('Stop on the deck and finish within 1 m of Deck',w,i)
  assert(simulate(frozen,{id:0,vel:[0,0,0]},4).score.pass)
  assert(!simulate(frozen,{id:1,vel:[10,0,0]},4).score.pass)
  s.free()
}
console.log('Goal grammar, bounds, motion, tilt, support, time limit, deterministic search and full editor replay passed.')

mkdirSync('test-output',{recursive:true})
const browser=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
try{
  const page=await browser.newPage({viewport:{width:1440,height:900}})
  page.setDefaultTimeout(30000)
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())})
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,300))})
  const wait=fn=>page.waitForFunction(fn,null,{timeout:90000})
  const ready=()=>wait(()=>!document.querySelector('#applyLaunch').disabled&&!document.querySelector('#applyPanel').hidden&&!document.querySelector('#runBatch').hidden)
  const text=s=>page.innerText(s)
  const prompt=t=>page.fill('#goalText',t)
  await page.goto(pathToFileURL('dist/Afterimage.html').href+'#goal')
  await ready()
  console.log(await text('#goalStats'),await text('#runStatus'),await text('#evidence'))
  assert.match(await text('#evidence'),/replay verified/)
  assert.match(await text('#referenceStatus'),/misses/)
  assert.match(await text('#events'),/End_bumper/)
  assert.doesNotMatch(await text('#events'),/Obstacle_1/)
  await page.click('#ghost')
  await page.getByRole('button',{name:/s · End_bumper/}).click()
  await page.waitForTimeout(1500)
  await page.screenshot({path:'test-output/goal-search.png'})
  const dl=page.waitForEvent('download')
  await page.click('#saveFuture')
  const file=await (await dl).path()
  const saved=JSON.parse(readFileSync(file))
  assert.deepEqual(saved.sources,JSON.parse(readFileSync('examples/Slide.afterimage')).sources)
  await page.selectOption('#goalShow','miss')
  await ready()
  assert.match(await text('#evidence'),/Goal unmet/)
  await page.click('#exitLab')
  await page.setInputFiles('#picker',{name:'Saved.afterimage',mimeType:'application/json',buffer:readFileSync(file)})
  await wait(()=>document.querySelector('#title').textContent.includes('#'))
  await page.click('#explore')
  await page.selectOption('#amount','32')
  await prompt('Hit the orange bumper without touching obstacle one')
  assert(!(await page.isDisabled('#runBatch')),await text('#interpretation'))
  await page.press('#goalText','Enter')
  await ready()
  assert.match(await text('#referenceStatus'),/already meets/)
  await page.click('#firstMode')
  await page.selectOption('#amount','16')
  await page.check('#customLimits')
  await page.fill('#maxSpeed','0.001')
  await page.fill('#highY','0')
  await page.click('#runBatch')
  await ready()
  assert.match(await text('#referenceStatus'),/already meets/)
  assert.match(await text('#runStatus'),/Limit reached · 16 \/ 16/)
  assert.match(await text('#evidence'),/Goal unmet/)
  await page.uncheck('#customLimits')
  await page.click('#allMode')
  await page.selectOption('#amount','32')
  await prompt('Hit the rail')
  assert(await page.isDisabled('#runBatch'))
  assert.match(await text('#interpretation'),/Which/)
  await prompt('Hit the end bumper within 0.01 seconds')
  await page.check('#customLimits')
  await page.fill('#maxSpeed','1')
  await page.click('#runBatch')
  await ready()
  assert.match(await text('#goalStats'),/^No solution in 31/)
  assert.match(await text('#evidence'),/Goal unmet/)
  await page.click('#resetGoal')
  assert(await page.isVisible('#filters'))
  assert.equal(await text('#runBatch'),'Run search')
  await page.click('#exitLab')
  // A new portable world with a different axis, object names and launch actor.
  const scene=sample('empty')
  scene.name='Reverse alley'
  scene.items=[
    make('Box',[-6,1,-2],{name:'North gate',dynamic:false,size:[.25,2,3]}),
    make('Box',[-3,.4,-1],{name:'Low rail',dynamic:false,size:[.25,.8,2]}),
    make('Ball',[0,1,0],{name:'Marble'})
  ]
  await page.setInputFiles('#picker',{name:'Alley.afterimage',mimeType:'application/json',
    buffer:Buffer.from(JSON.stringify({afterimage:1,scene,sources:[],refs:[]}))})
  await wait(()=>document.querySelector('#title').textContent==='Reverse alley')
  await page.click('#explore')
  await prompt('Make the marble hit North gate without hitting Low rail')
  await page.selectOption('#amount','128')
  await page.click('#runBatch')
  await ready()
  assert.match(await text('#evidence'),/replay verified/)
  assert.match(await text('#events'),/North gate/)
  assert.doesNotMatch(await text('#events'),/Low rail/)
  console.log('Reverse alley',await text('#goalStats'),await text('#components'))
  await page.click('#exitLab')
  assert(await page.isVisible('#editorGoal'))
  await page.click('#tryPrompt')
  assert((await page.inputValue('#editorGoal')).length>0)
  await page.fill('#editorGoal','Hit North gate without touching Low rail')
  await page.press('#editorGoal','Enter')
  await ready()
  assert.match(await text('#evidence'),/replay verified/)
  await page.selectOption('#strategy','learned')
  await page.selectOption('#amount','16')
  await page.click('#runBatch')
  await ready()
  assert.match(await text('#modelError'),/Mean position error [0-9.]+ m/)
  await page.uncheck('#showForecast')
  assert.match(await text('#runStatus'),/^16 futures/)
  await page.click('#exitLab')
  assert.equal(await page.inputValue('#editorGoal'),'Hit North gate without touching Low rail')
  await page.fill('#editorGoal','Hit the moon')
  await page.click('#editorFind')
  assert(await page.isDisabled('#runBatch'))
  assert.match(await text('#interpretation'),/No match/)
  await page.click('#exitLab')
  await page.click('#worldMenu')
  await page.click('[data-scene=hybrid]')
  await wait(()=>document.body.classList.contains('exploring')&&document.querySelector('#strategy').value==='learned')
  await ready()
  assert.match(await text('#evidence'),/replay verified/)
  await page.waitForTimeout(4000)
  await page.screenshot({path:'test-output/neural-search.png'})
  console.log('Main editor prompt, search limits, neural overlay and one-click hybrid demo passed.')
  await page.goto(pathToFileURL('dist/Afterimage.html').href+'?test=adaptive#adaptive')
  await ready()
  assert.equal(await page.getAttribute('#firstMode','aria-pressed'),'true')
  assert.equal(await page.inputValue('#strategy'),'hybrid')
  assert.match(await text('#runStatus'),/Verified · 2 \/ 16/)
  const winning=await text('#components')
  await page.click('#checkStep')
  await wait(()=>document.querySelector('#stepReport').textContent.includes('vs 120 Hz'))
  assert.match(await text('#stepReport'),/240 and 480 Hz/)
  await page.click('#baseline')
  await ready()
  assert(await page.isHidden('#stepReport'))
  assert.match(await text('#evidence'),/Original · Goal unmet/)
  await page.click('#baseline')
  await ready()
  assert.equal(await text('#components'),winning)
  assert.match(await text('#stepReport'),/vs 120 Hz/)
  for(const method of ['hybrid','geometry','learned']){
    await page.selectOption('#strategy',method)
    await page.click('#runBatch')
    await ready()
    assert.match(await text('#runStatus'),/^Verified/)
    assert.match(await text('#evidence'),/replay verified/)
  }
  await prompt('Hit the end bumper within 0.01 seconds')
  await page.selectOption('#amount','1024')
  await page.click('#runBatch')
  await wait(()=>Number(document.querySelector('#batchProgress').value)>0)
  await page.click('#cancelBatch')
  await ready()
  assert.match(await text('#runStatus'),/^Stopped/)
  await page.selectOption('#amount','16')
  await page.click('#runBatch')
  await ready()
  assert.match(await text('#runStatus'),/^Limit reached · 16 \/ 16/)
  await page.click('#allMode')
  await page.click('#runBatch')
  await ready()
  assert.match(await text('#runStatus'),/^16 futures/)
  console.log('First solution, original excluded, replay, warm worker, cancellation, exhaustion and full-search fallback passed.')
  for(const key of ['bank','relay','window']){
    await page.goto(pathToFileURL('dist/Afterimage.html').href+'?test='+key+'#'+key)
    await ready()
    assert.equal(await page.inputValue('#strategy'),'scene')
    assert.match(await text('#runStatus'),/Verified · 2 \/ 16/)
    assert.match(await text('#evidence'),/replay verified/)
    await page.click('#baseline')
    await ready()
    assert.match(await text('#evidence'),/Original · Goal unmet/)
  }
  console.log('Scene-aware demos verified a new launch from rest in each world.')
  assert.deepEqual(errors,[])
  console.log('Offline goal demo, export, reimport as baseline, ambiguity, custom bounds, failure and manual fallback passed.')
}finally{await browser.close()}
