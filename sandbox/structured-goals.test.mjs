// A world written by an assistant can carry goal_checks. Search used them, but what-if, flip and the
// side-by-side view read the goal as English again, so they refused it or judged a different goal.
import assert from 'node:assert/strict'
import {initPhysics} from './src/physics.js'
import {buildPrompt} from './src/world-prompt.js'
import {compileScenario} from './src/scenario.js'
import {compareWorldInterventions,buildInterventions} from './src/counterfactual.js'
import {searchParameterFlips,defaultFlipParams} from './src/flip-search.js'
import {computeParallelReplay} from './src/compare-replay.js'
await initPhysics()
const scene=(goal,goal_checks)=>({format:'afterimage-scene',version:1,name:'Tray',actor:'ball',goal,goal_checks,parts:[
  {id:'ball',kind:'ball',name:'Ball',pos:[-3,.3,0],radius:.3,dynamic:true,mass:2},
  {id:'mug',kind:'cylinder',name:'Mug',pos:[0,.25,0],radius:.2,height:.5,dynamic:true,mass:.5},
  {id:'vase',kind:'cylinder',name:'Vase',pos:[0,.3,2.5],radius:.2,height:.6,dynamic:true,mass:.5}]})
const plan=(goal,checks)=>buildPrompt(JSON.stringify(scene(goal,checks)),1)
const launch={id:1,vel:[7,0,0]}

// 1. English the parser cannot read.
const odd=plan('Send the mug tumbling while its neighbour stays calm',[{kind:'topple',targets:['mug'],count:1},{kind:'avoid',target:'vase'}])
const compiled=compileScenario(odd.goal,{engine:'rapier',world:odd.world,actor:odd.actor})
assert.deepEqual(compiled.goal.rules.map(r=>r.kind),['topple','avoid'],'the world\'s own checks are used')
const report=compareWorldInterventions(odd.world,odd.actor,odd.goal,launch,[launch],buildInterventions(odd.world,odd.actor).slice(0,3),4)
assert.ok(report.results.length>0&&report.results.some(r=>!['INVALIDATED','UNAVAILABLE'].includes(r.status)),'what-if runs: '+report.results.map(r=>r.status+' '+r.reason).join(' | '))
const param=defaultFlipParams(odd.world,odd.actor).find(p=>p.id==='mass')
const flip=searchParameterFlips(odd.world,odd.actor,odd.goal,launch,4,param)
assert.equal(flip.baselinePass,true,'flip search starts from the outcome the search saw')
const side=computeParallelReplay(odd.world,odd.world,odd.actor,odd.goal,launch,4)
assert.ok(side,'side by side runs')

// 2. English the parser can read, but as something looser than the checks.
const strict=plan('Hit the mug',[{kind:'hit',target:'mug'},{kind:'avoid',target:'vase'}])
assert.deepEqual(compileScenario(strict.goal,{engine:'rapier',world:strict.world,actor:strict.actor}).goal.rules.map(r=>r.kind),['hit','avoid'])

// 3. Once the user edits the goal, their words win.
assert.deepEqual(compileScenario('Hit the vase',{engine:'rapier',world:strict.world,actor:strict.actor}).goal.rules.map(r=>r.kind+r.target),['hit2'])
// 4. Removing an earlier part shifts every index. Each field of a check must follow its body.
const shifted=buildPrompt(JSON.stringify({format:'afterimage-scene',version:1,name:'Off',actor:'ball',goal:'Send the mug off the shelf',goal_checks:[{kind:'offSupport',subject:'mug',support:'shelf'}],parts:[
  {id:'rock',kind:'box',name:'Rock',pos:[5,.5,5],size:[1,1,1]},
  {id:'ball',kind:'ball',name:'Ball',pos:[-3,1.35,0],radius:.3,dynamic:true,mass:2},
  {id:'ledge',kind:'box',name:'Ledge',pos:[-3,.5,0],size:[1.5,1,1.5]},
  {id:'shelf',kind:'box',name:'Shelf',pos:[0,.5,0],size:[2,1,1]},
  {id:'mug',kind:'cylinder',name:'Mug',pos:[0,1.25,0],radius:.2,height:.5,dynamic:true,mass:.5}]}),1)
const drop=id=>({id:'drop',label:'Remove',summary:'Removed',apply:w=>{w.items=w.items.filter(o=>o.id!==id);return {ok:true}}})
const push={id:1,vel:[9,1.5,0]},gone=compareWorldInterventions(shifted.world,shifted.actor,shifted.goal,push,[push],[drop('rock'),drop('shelf')],4)
assert.equal(gone.results[0].status,'SURVIVED','an unrelated part can go: '+gone.results[0].status+' '+gone.results[0].reason)
assert.match(gone.results[1].reason,/Shelf/,'a part the goal needs cannot')
console.log('Structured goals passed: search, what-if, flip and side by side judge the same goal.')
// 5. A floating goal lists what is nearby. Taking that away does not touch the goal.
{
  const {EFFECT_SCENES}=await import('./src/scene-examples-effects.js')
  const all=Array.isArray(EFFECT_SCENES)?EFFECT_SCENES:Object.values(EFFECT_SCENES)
  const src=all.map(e=>e.scene??e.spec??e).find(s=>/Pool/.test(s.name)),b=buildPrompt(JSON.stringify(src),1)
  const goal=compileScenario(b.goal,{engine:'rapier',world:b.world,actor:b.actor}).goal,next=structuredClone(b.world)
  next.items=next.items.filter(o=>o.name!=='Wooden crate')
  assert.equal(JSON.stringify(goal.rules[0].targets),'[1]')
  const dropCrate=compareWorldInterventions(b.world,b.actor,b.goal,{id:1,vel:[3,5,0]},[{id:1,vel:[3,5,0]}],[drop(b.world.items[1].id)],4)
  assert.doesNotMatch(dropCrate.results[0].reason,/needs was removed/)
  // The tower is the stack, not the bell beside it.
  const bell=all.map(e=>e.scene??e.spec??e).find(s=>/tower/.test(s.name)),t=buildPrompt(JSON.stringify(bell),1)
  const stays=compileScenario(t.goal,{engine:'rapier',world:t.world,actor:t.actor}).goal.rules.find(r=>r.kind==='stays')
  assert.ok(stays.subjects.length===4&&stays.subjects.every(i=>/Tower block/.test(t.world.items[i].name)))
}
