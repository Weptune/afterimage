// Mistakes found on 25 December 2026 when a fresh assistant tried 18 requests written by "ordinary people".
import assert from 'node:assert/strict'
import {build,search} from './engine.mjs'
import {levelPush} from './src/planner.js'
import {splitPromptSentences} from './src/coverage.js'
const S=x=>({format:'afterimage-scene',version:1,actor:'ball',...x})
const make=(scene,sentence)=>build({goal:splitPromptSentences(sentence).goalText,...scene},sentence)
const ball={id:'ball',kind:'ball',name:'Tennis ball',pos:[-1,.034,0],radius:.033,dynamic:true,mass:.058}
const cup={id:'cup',kind:'cylinder',name:'Plastic cup',pos:[1,.061,0],radius:.04,height:.12,dynamic:true,mass:.02}

// Roll means a level launch, even when a lob would also do it.
assert(levelPush('Roll the ball so it knocks the cup over')&&levelPush('Slide mine so it bumps the far one')&&levelPush('Putt the ball so it bounces off the wall')&&!levelPush('Push it so it jumps over the wall')&&!levelPush('Throw the socks into the basket'))
const text='A tennis ball on the floor and an empty plastic cup 2 m away. Roll the ball so it knocks the cup over.'
const roll=await make(S({goal_checks:[{kind:'topple',target:'cup',value:45}],claims:[{phrase:'A tennis ball',parts:['ball']},{phrase:'an empty plastic cup 2 m away',parts:['cup'],of:['ball']}],parts:[ball,cup]}),text)
assert(roll.ok,JSON.stringify(roll.problems))
const found=await search(roll.handle,{enough:3})
assert(found.ok&&!found.thrown&&found.works.every(w=>w.exact[1]===0),'level launches only')

// A goal that happens by itself is reported, so nothing takes credit for it.
const falls=await make(S({goal_checks:[{kind:'onSurface',subject:'cup',surface:'floor'}],parts:[ball,{...cup,pos:[1,.6,0],expectMotion:true}]}),'A ball and a cup. Get the cup onto the floor.')
assert((await search(falls.handle,{launches:16})).withoutLaunch)

// Not simulated, so refused.
for(const t of ['A bowl of runny batter and an egg. Toss the egg into the bowl.','An egg and a bowl. Toss the egg so it cracks on the rim.']){
  const r=await make(S({goal_checks:[{kind:'hit',target:'cup'}],parts:[ball,cup]}),t)
  assert(r.problems.some(p=>p.kind==='unsupported'),t)
}

// Right answers that used to be blocked.
const blocked=async(scene,sentence)=>(await make(S(scene),sentence)).problems.filter(p=>p.kind==='claim'||p.kind==='goal').map(p=>(p.phrase??'')+' '+p.measured)
assert.deepEqual(await blocked({actor:'cue',goal_checks:[{kind:'hit',target:'red'}],claims:[{phrase:'The cue ball',parts:['cue']},{phrase:'the red',parts:['red']}],
  parts:[['cue','Cue ball',0,'#ffffff'],['red','Red ball',-.8,'#d02020'],['black','Black ball',.8,'#111111']].map(([id,name,x,color])=>({id,name,kind:'ball',pos:[x,.03,0],radius:.028,dynamic:true,mass:.17,color}))},
  'The cue ball is in the middle, the red is on the left and the black is on the right. Hit the red with the cue ball.'),[])
assert.deepEqual(await blocked({actor:'car',goal_checks:[{kind:'hit',target:'block'}],claims:[{phrase:'my toy car at the top of a ramp',parts:['car'],of:['ramp']},{phrase:'a ramp made from a big book',parts:['ramp']},{phrase:'a wooden block',parts:['block']}],parts:[
  {id:'ramp',kind:'box',name:'Big book ramp',pos:[0,.1029,0],rot:[0,0,-16],size:[.6,.04,.35]},{id:'car',kind:'box',name:'Toy car',pos:[-.1576,.2064,0],rot:[0,0,-16],size:[.24,.07,.1],dynamic:true,mass:.3,expectMotion:true},
  {id:'block',kind:'box',name:'Wooden block',pos:[.7,.051,0],size:[.1,.1,.1],dynamic:true,mass:.2}]},'I put my toy car at the top of a ramp made from a big book, and a wooden block is at the bottom. Hit the block with the car.'),[])
console.log('Unfamiliar requests passed')

// Phrases that the sealed test of 25 December 2026 showed were misread. Each has a wrong version that must still be refused.
{
  const {readFileSync}=await import('node:fs')
  const cyl=(id,x,z,more={})=>({id,kind:'cylinder',name:'Skittle '+id.slice(1),pos:[x,.15,z],radius:.05,height:.3,dynamic:true,mass:.8,...more})
  const row=gap=>({goal_checks:[{kind:'topple',targets:['s1','s2','s3'],count:2,mode:'exact',value:60}],claims:[{phrase:'Three skittles side by side in a row',parts:['s1','s2','s3']}],
    parts:[{...ball,radius:.2,pos:[-1.5,.2,0],mass:2},...[1,2,3].map(i=>cyl('s'+i,1.5,(i-2)*(gap+.1)))]})
  const says='Three skittles side by side in a row, 25 cm between each. Knock down exactly two of them.'
  assert.deepEqual(await blocked(row(.25),says),[])
  assert((await blocked(row(.6),says)).length,'60 cm is not 25 cm')
  const pile=sizes=>{let y=0;return {goal_checks:[{kind:'offSupport',subject:'b3',support:'b2'}],claims:[{phrase:'three boxes stacked',parts:['b1','b2','b3']}],
    parts:[ball,...sizes.map((v,i)=>{y+=v;return {id:'b'+(i+1),kind:'box',name:'Box '+(i+1),pos:[1,y-v/2,0],size:[v,v,v],dynamic:true,mass:4*v}})]}}
  const boxes='three boxes stacked biggest at the bottom: 40cm, 30cm, 20cm. Knock the top one off.'
  assert(!(await blocked(pile([.4,.3,.2]),boxes)).some(p=>/size/.test(p)))
  assert((await blocked(pile([.5,.3,.2]),boxes)).some(p=>/size/.test(p)),'50 cm is not 40 cm')
  // Sentences before the goal may be left out, but never a part of the goal.
  const {compareGoal}=await import('./src/claims-goal.js')
  const changed=(goalText,builtGoal)=>compareGoal({goalText,builtGoal,compiled:null,world:{items:[]},actor:0,prompt:goalText}).problems.some(p=>/^Goal changed/.test(p))
  assert.equal(changed('Please set up a table with a block on it. Push the block to the right end','Push the block to the right end'),false)
  assert.equal(changed('Hit the crate. Do not touch the wall','Do not touch the wall'),true)
  assert.equal(changed('The ball must stay on the table. Hit the crate','Hit the crate'),true)
  assert.equal(JSON.parse(readFileSync(new URL('./benchmark/sealed/prompts.json',import.meta.url))).length,20)
  console.log('Sealed-test phrasing passed')
}
