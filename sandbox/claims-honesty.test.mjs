// The assistant writes both the scene and the claims about it, so it can be wrong about both.
// Each wrong scene below was shown as fully verified before this test existed.
import assert from 'node:assert/strict'
import {initPhysics} from './src/physics.js'
import {buildPrompt} from './src/world-prompt.js'
await initPhysics()
const ball={id:'ball',kind:'ball',name:'Ball',pos:[-3,.3,0],radius:.3,dynamic:true,mass:1}
const box=(id,name,x,z=0,s=.8)=>({id,kind:'box',name,pos:[x,s/2,z],size:[s,s,s],dynamic:true,mass:2})
const cone={id:'cone',kind:'cone',name:'Cone',pos:[2,.4,2],radius:.25,height:.8,dynamic:true,mass:.5}
const pillar={id:'pillar',kind:'box',name:'Pillar',pos:[1,.5,3],size:[.5,1,.5]}
const aBall={phrase:'A ball',parts:['ball']}
const check=(sentence,goal,claims,parts,goal_checks)=>buildPrompt(JSON.stringify({format:'afterimage-scene',version:1,name:'Test',actor:'ball',goal,claims:[aBall,...claims],parts:[ball,...parts],...(goal_checks?{goal_checks}:{})}),1,{comparePrompt:sentence}).coverage
const why=c=>c.items.filter(x=>x.status==='not_understood').map(x=>x.detail).join(' | ')
const flagged=(label,c,re)=>{assert.equal(c.hasUnbuilt,true,label+' was shown as verified');assert.match(why(c),re,label)}
const clean=(label,c)=>assert.equal(c.hasUnbuilt,false,label+' was wrongly flagged: '+why(c))

const six='A ball and a crate 6 m away. Hit the crate',crate=box('crate','Crate',-1)
flagged('loose distance tolerance',check(six,'Hit the crate',[{phrase:'a crate 6 m away',parts:['crate'],distance:{from:'ball',value:6,tol:99}}],[crate]),/measured distance 2\.00 m/)
clean('right distance',check(six,'Hit the crate',[{phrase:'a crate 6 m away',parts:['crate'],distance:{from:'ball',value:6,tol:.2}}],[box('crate','Crate',3)]))
flagged('loose size tolerance',check('A ball and a 2 m tall crate. Hit the crate','Hit the crate',[{phrase:'a 2 m tall crate',parts:['crate'],size:{axis:'y',value:2,tol:99}}],[crate]),/measured y-size 0\.80 m/)

const table='A ball and a table. Hit the table',hitCrate=[{kind:'hit',target:'crate'}]
flagged('crate claimed as a table',check(table,'Hit the table',[{phrase:'a table',parts:['crate'],count:1}],[box('crate','Crate',1)],hitCrate),/part shown is "Crate"/)
clean('box named Table',check(table,'Hit the table',[{phrase:'a table',parts:['crate'],count:1}],[box('crate','Table',1)],hitCrate))
clean('cube shown as a crate',check('A ball and a cube. Hit the crate','Hit the crate',[{phrase:'a cube',parts:['crate']}],[box('crate','Crate',1)]))

const on='A ball and a crate on top of a pillar. Hit the crate'
flagged('placement never measured',check(on,'Hit the crate',[{phrase:'a crate on top of a pillar',parts:['crate','pillar']}],[box('crate','Crate',1),pillar]),/"on" was never measured/)
flagged('placement measured with the wrong relation',check(on,'Hit the crate',[{phrase:'a crate on top of a pillar',parts:['crate'],relation:'near',of:'pillar'}],[box('crate','Crate',1,2),pillar]),/"on" was never measured/)
clean('crate really on the pillar',check(on,'Hit the crate',[{phrase:'a crate on top of a pillar',parts:['crate'],relation:'on_top_of',of:'pillar'}],[{...box('crate','Crate',1,3,.4),pos:[1,1.2,3]},pillar]))

const three='A ball, a crate and a cone. ',both=[{phrase:'a crate',parts:['crate']},{phrase:'a cone',parts:['cone']}],things=[box('crate','Crate',1),cone]
flagged('knock over checked as a hit',check(three+'Knock over the cone','Knock over the cone',both,things,[{kind:'hit',target:'cone'}]),/must fall over/)
flagged('goal checks another object',check(three+'Hit the cone','Hit the cone',both,things,hitCrate),/goal names Cone, but no check looks at it/)
clean('goal checks the named object',check(three+'Hit the cone','Hit the cone',both,things,[{kind:'hit',target:'cone'}]))

const extra=check('A ball and a crate. Hit the crate','Hit the crate',[{phrase:'a crate',parts:['crate']}],[box('crate','Crate',1),{id:'w',kind:'box',name:'Tall wall',pos:[0,1,0],size:[.2,2,4]}])
clean('extra object',extra)
assert.ok(extra.items.some(x=>x.status==='assumed'&&/not tied to your sentence: Tall wall/.test(x.text)),'extra objects must be listed for the user')
console.log('Claims honesty passed: 7 wrong scenes flagged, 6 right scenes left alone, extra objects listed.')
