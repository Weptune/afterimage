// Mistakes an assistant makes in the JSON itself. Each was once accepted without a word.
import assert from 'node:assert/strict'
import {initPhysics} from './src/physics.js'
import {buildPrompt} from './src/world-prompt.js'
await initPhysics()
const ball={id:'ball',kind:'ball',name:'Ball',pos:[-3,.3,0],radius:.3,dynamic:true,mass:1}
const crate={id:'crate',kind:'box',name:'Crate',pos:[2,.5,0],size:[1,1,1],dynamic:true,mass:2}
const build=(over={})=>buildPrompt(JSON.stringify({format:'afterimage-scene',version:1,name:'Test',actor:'ball',goal:'Hit the crate',parts:[ball,crate],...over}),1)
const refuse=(over,re)=>assert.throws(()=>build(over),e=>{assert.match(e.message,re);return true})
build()
refuse({parts:[ball,{...crate,rotation:[0,45,0]}]},/"crate" has "rotation".*Use "rot"/)
refuse({parts:[ball,{...crate,frction:.2}]},/Use "friction"/)
refuse({parts:[ball,{...crate,static:false}]},/Use "dynamic" \(true if it can move\)/)
refuse({parts:[ball,crate],repeats:[{kind:'row',id:'r',count:2,start:[4,.2,0],step:[1,0,0],template:{kind:'box',size:[.4,.4,.4],postion:[0,0,0]}}]},/template has "postion".*Use "pos"/)
refuse({parts:[ball,{...crate,friction:1.5}]},/friction must be between 0 and 1/)
refuse({repeats:Array.from({length:201},(_,i)=>({kind:'row',id:'r'+i,count:60,start:[0,9,0],step:[1,0,0],template:{kind:'box'}}))},/at most 200 repeats/)
refuse({goal_checks:[{kind:'near',target:'crate',value:-1}]},/positive distance/)
refuse({goal_checks:[{kind:'near',target:'crate',value:'close'}]},/positive distance/)
const gap={kind:'doorway',name:'Gap',deps:['crate'],plane:2,yMin:0,yMax:1,zMin:-1,zMax:1}
refuse({openings:[{...gap,axis:7}]},/axis must be 0/)
refuse({openings:[{...gap,zMin:1,zMax:-1}]},/zMin must be below zMax/)
build({parts:[ball,{...crate,material:'wood'}]}) // An unknown extra is harmless. The MCP server mentions it.
console.log('Scene input passed: 10 mistakes refused with the field named.')
