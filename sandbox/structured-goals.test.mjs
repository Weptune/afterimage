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
console.log('Structured goals passed: search, what-if, flip and side by side judge the same goal.')
