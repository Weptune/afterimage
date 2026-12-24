// The user's sentence decides what is measured, never the assistant's claims.
// Three results: matches, does not match, not checked. Something not measured must never look like a match.
import assert from 'node:assert/strict'
import {initPhysics} from './src/physics.js'
import {buildPrompt} from './src/world-prompt.js'
import {readSentence} from './src/claims-read.js'
import {HANDWRITTEN_SCENES} from './src/scene-examples-15.js'
await initPhysics()
const ball={id:'ball',kind:'ball',name:'Ball',pos:[-4,.3,0],radius:.3,dynamic:true,mass:1}
const box=(id,name,pos,size=[.8,.8,.8],o={})=>({id,kind:'box',name,pos,size,dynamic:true,mass:2,...o})
const crate=box('crate','Crate',[2,.4,0]),cone={id:'cone',kind:'cone',name:'Cone',pos:[2,.4,2.5],radius:.25,height:.8,dynamic:true,mass:.5}
const pins=[1,2,3].map(i=>({id:'pin_'+i,kind:'cylinder',name:'Pin '+i,pos:[i*.6,.4,0],radius:.1,height:.8,dynamic:true,mass:.4}))
const ask=(sentence,parts,claims,o={})=>{
  const goal=o.goal??sentence.split('. ')[1]
  const spec={format:'afterimage-scene',version:1,name:'Test',actor:'ball',goal,parts:[ball,...parts],claims:[{phrase:'A ball',parts:['ball']},...Object.entries(claims).map(([phrase,p])=>({phrase,...(Array.isArray(p)?{parts:p}:p)}))],...o.root}
  return buildPrompt(JSON.stringify(spec),1,{comparePrompt:sentence})
}
const seen={}
const state=(label,want,r,re)=>{
  seen[want]=(seen[want]??0)+1
  const c=r.claimReport,why=[...c.claims.filter(x=>!x.ok).map(x=>x.summary),...c.goalContradictions,...c.notChecked].join(' | ')
  assert.equal(c.state,want,label+': '+why)
  if(re)assert.match(why,re,label)
  assert.equal(r.coverage.hasUnbuilt,want==='mismatch'||want==='no_claims',label)
  assert.equal(c.passed,want==='matches',label)
}
const hit=[{kind:'hit',target:'crate'}]

// Counts
state('same id twice','mismatch',ask('A ball and two crates. Hit the crate',[crate],{'two crates':{parts:['crate','crate'],count:2}},{root:{goal_checks:hit}}),/expected 2, found 1/)
state('copy in the same place','mismatch',ask('A ball and two crates. Hit the crate',[{...crate,dynamic:false},{...crate,id:'c2',name:'Crate 2',dynamic:false}],{'two crates':['crate','c2']},{root:{goal_checks:hit}}),/found 1 \(1 more in the same place\)/)
state('a dozen','mismatch',ask('A ball and a dozen crates. Hit the crate',[crate],{'a dozen crates':['crate']}),/expected 12, found 1/)
state('plural','mismatch',ask('A ball and crates. Hit the crate',[crate],{crates:['crate']}),/expected at least 2/)
state('number and noun claimed apart','mismatch',ask('A ball and three crates. Hit the crate',[crate,cone],{three:['ball','cone','crate'],crates:['crate']},{root:{goal_checks:hit}}),/expected 3/)
state('one too many, not claimed','mismatch',ask('A ball and one crate. Hit the crate',[crate,box('c2','Crate 2',[4,.4,0])],{'one crate':['crate']},{root:{goal_checks:hit}}),/found 2/)
// The assistant cannot choose the axis, the part or the starting point
state('size on another axis','mismatch',ask('A ball and a 2 m tall crate. Hit the crate',[box('crate','Crate',[3,.2,0],[2,.4,.8])],{'a 2 m tall crate':{parts:['crate'],size:{axis:'x',value:2,tol:9}}}),/measured height 0.4 m, wanted 2 m/)
state('distance from another part','mismatch',ask('A ball, a cone and a crate 7 m from the ball. Hit the crate',[crate,{...cone,pos:[9,.4,0]}],{'a cone':['cone'],'a crate 7 m from the ball':{parts:['crate'],distance:{from:'cone',value:7}}}),/measured distance 6\.00 m/)
state('turned, not tilted','mismatch',ask('A ball, a crate and a plank tilted 30 degrees. Hit the crate',[crate,{...box('pl','Plank',[0,.1,2],[2,.1,.4]),dynamic:false,rot:[0,30,0]}],{'a crate':['crate'],'a plank tilted 30 degrees':{parts:['pl'],angle:30}}),/measured 0\.0°, wanted 30°/)
state('colour','mismatch',ask('A ball and a red crate. Hit the crate',[{...crate,color:'#2040ff'}],{'a red crate':['crate']}),/is blue, not red/)
state('shape','mismatch',ask('A ball and a crate. Hit the crate',[{...ball,id:'crate',name:'Crate',pos:[2,.4,0],radius:.4}],{'a crate':['crate']}),/drawn as a ball/)
state('floating','mismatch',ask('A ball and a crate. Hit the crate',[{...crate,dynamic:false,pos:[2,6,0]}],{'a crate':['crate']}),/floats 5\.6 m in the air/)
state('gravity','mismatch',ask('A ball and a crate on the Moon. Hit the crate',[crate],{'a crate':['crate'],'on the Moon':{gravity:9.81}}),/gravity is 9.81/)
state('wind out of reach','mismatch',ask('A ball and a crate in strong wind. Hit the crate',[crate],{'a crate':['crate'],'in strong wind':{wind:true}},{root:{fields:[{center:[500,2,0],size:[1,1,1],acceleration:[9,0,0]}]}}),/does not reach/)
state('stack','mismatch',ask('A ball and a stack of 2 crates. Hit Crate 2',[crate,box('c2','Crate 2',[4,.4,0])],{'a stack of 2 crates':{parts:['crate','c2'],relation:'stacked',minLevels:1}}),/not on top of/)
state('welded gate','mismatch',ask('A ball and a swinging gate. Hit the gate',[{...box('g','Gate',[1,.8,0],[.1,1.6,1]),dynamic:false}],{'a swinging gate':['g']}),/cannot swing/)
state('right scene','matches',ask('A ball and two red crates 2 m apart. Hit Crate 2',[{...crate,color:'#df3e36'},{...box('c2','Crate 2',[4,.4,0]),color:'#df3e36'}],{'two red crates':['crate','c2']}))
// What cannot be measured is said, and is neither a match nor a block
state('unknown thing','partly_checked',ask('A ball and a giraffe. Hit the giraffe',[box('g','Giraffe',[2,1,0],[.6,2,.6])],{'a giraffe':['g']}),/cannot tell whether a box looks like a giraffe/)
state('unmeasured word','partly_checked',ask('A ball and a wooden crate. Hit the crate',[crate],{'a wooden crate':['crate']}),/wooden/)
state('extra part','partly_checked',ask('A ball and a crate. Hit the crate',[crate,cone],{'a crate':['crate']}),/not tied to your sentence: Cone/)
state('no claims','no_claims',buildPrompt(JSON.stringify({format:'afterimage-scene',version:1,actor:'ball',goal:'Hit the crate',parts:[ball,crate]}),1,{comparePrompt:'A ball and a crate. Hit the crate'}))
state('unsupported physics','mismatch',ask('A ball and a curtain. Hit the curtain',[box('c','Curtain',[2,1,0],[.1,2,2])],{'a curtain':['c']}),/not supported/)
// Goals
const three='A ball and three pins. ',P={'three pins':['pin']},T=pins.map(p=>p.id),goal=(sentence,parts,claims,checks,o={})=>ask(sentence,parts,claims,{...o,root:{goal_checks:checks,...o.root}})
state('all','matches',goal(three+'Knock over all the pins',pins,P,[{kind:'topple',targets:T,count:3}]))
state('stricter is fine','matches',goal(three+'Knock over at least 2 pins',pins,P,[{kind:'topple',targets:T,count:3,value:80}]))
state('all made one','mismatch',goal(three+'Knock over all the pins',pins,P,[{kind:'topple',targets:T,count:1}]),/your goal means/)
state('at most','mismatch',goal(three+'Knock over all the pins',pins,P,[{kind:'topple',targets:T,count:3,mode:'at_most'}]))
state('one degree','mismatch',goal(three+'Knock over all the pins',pins,P,[{kind:'topple',targets:T,count:3,value:1}]))
state('time limit','mismatch',goal('A ball and a crate. Hit the crate within 1 second',[crate],{'a crate':['crate']},hit))
state('loose zone','mismatch',goal('A ball and a crate. Finish within 1 m of the crate',[crate],{'a crate':['crate']},[{kind:'near',target:'crate',value:5}]))
state('comma goal','mismatch',ask('A ball and a crate, hit the crate',[crate],{'a crate':['crate']},{goal:'Travel 10 cm'}),/Goal changed/)
state('unread goal','partly_checked',goal('A ball and a crate. Give the crate a gentle kiss',[crate],{'a crate':['crate']},hit),/did not confirm/)
// Sentences that used to be misread, so a right scene was blocked. n: how many of each thing, rel: where things are.
for(const [sentence,n,rel] of [
  ['A ball, a 2 m tall wall 4 m away and a target behind it','ball 1, wall 1, target 1','target behind wall'],
  ['Eleven bottles stand on a wall and a ball lies on the ground','bottle 11, wall 1, ball 1','bottle on wall, ball at_floor -'],
  ['A plank across 2 boxes with a ball on it','plank 1, box 2, ball 1','plank across box, ball with plank, ball on plank'],
  ['A marble sits at the top of a slide with a row of six dominoes at the bottom','marble 1, slide 1, domino 6','marble at_top slide, domino with marble, domino at_bottom slide'],
  ['Two stacks of 4 blocks each and a ball','block 8, ball 1',''],
  ['A cube balanced on the tip of a pole','cube 1, pole 1','cube on pole'],
  ['A ball and a crate halfway between two walls','ball 1, crate 1, wall 2','crate between wall'],
  ['A crate and a second crate on a table','crate 1, crate 1, table 1','crate on table'],
]){
  const r=readSentence(sentence)
  assert.equal(r.mentions.map(m=>m.noun+' '+m.count.n).join(', '),n,sentence)
  assert.equal(r.relations.map(x=>[x.a.noun,x.rel,x.b?.noun??'-'].join(' ')).join(', '),rel,sentence)
}
// Work stays bounded, and nothing from the answer is run as a pattern
let t=performance.now()
ask('A ball and a crate. Hit the crate',[crate],{'a crate':{parts:['crate'],opening:{kind:'(a+)+$'}},...Object.fromEntries(Array.from({length:3000},(_,i)=>['a crate '+i+'('.repeat(50),{parts:Array(200).fill('crate')}]))})
ask('A ball and '+'a crate and '.repeat(3000)+'a cone. Hit the crate',[crate],{'a crate':['crate']},{goal:'Hit the crate'})
t=performance.now()-t
assert.ok(t<4000,'bounded work took '+t.toFixed(0)+' ms')
// Our own examples
for(const e of HANDWRITTEN_SCENES){
  const r=buildPrompt(JSON.stringify(e.spec),1,{comparePrompt:e.prompt}).claimReport
  assert.ok(['matches','partly_checked'].includes(r.state),e.id+': '+r.summary+' '+r.claims.filter(x=>!x.ok).map(x=>x.summary)+r.goalContradictions)
  assert.equal(e.spec.goal,e.prompt.slice(0,-1).split('. ').at(-1),e.id+' keeps its goal word for word')
}
console.log('Claims requirements passed: '+JSON.stringify(seen)+', '+HANDWRITTEN_SCENES.length+' examples agree with their own sentence.')
