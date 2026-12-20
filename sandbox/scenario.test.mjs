import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {existsSync} from 'node:fs'
import {compileScenario,nativeNames} from './src/scenario.js'

const model={
  bodies:['world','hand','red parcel','blue parcel'].map(name=>({name})),
  driven:[1],geoms:[
    {name:'floor',body:0,kind:'plane',rgba:[1,1,1,1]},
    {name:'palm',body:1,kind:'box',rgba:[.5,.5,.5,1]},
    {body:2,kind:'box',rgba:[1,0,0,1]},{body:3,kind:'box',rgba:[0,0,1,1]}],
  joints:[{name:'wrist',kind:'hinge'},{name:'arm_slide',kind:'slide'}],
  sites:[{name:'tip'},{name:'target'}],
  sensors:[{name:'current',size:1},{name:'force',size:3}]
}
const names=nativeNames(model)
const compile=input=>compileScenario(input,{model,names,engine:'mujoco'}).goal.rules
const first=input=>compile(input)[0]
assert.deepEqual(compile('Find a sequence of arm movements that knocks over the red parcel without touching the blue one.'),[
  {kind:'topple',a:2,value:60},{kind:'avoid',a:0,b:3}])
assert.deepEqual(compile('Please make hand touch #2 within 1.2 seconds then #2 hits the blue parcel'),
  [{kind:'touch',a:1,b:2,deadline:1.2},{kind:'touch',a:2,b:3,after:0}])
assert.deepEqual(first('Hand must not touch the floor'),{kind:'avoid',a:1,b:4})
assert.equal(first('I want the hand to end up near site target').value,.1)
assert.deepEqual(first('Move site tip within 3 mm of site target'),{kind:'near',a:8,b:9,value:.003})
assert.deepEqual(first('Push the red box 10 cm along -Y'),{kind:'displace',a:2,value:.1,axis:-2})
assert.deepEqual(first('Move #2 by at least 10 cm along -Y'),{kind:'move',a:2,value:.1,axis:-2})
assert.deepEqual(first('Keep #3 within 2 cm of its start'),{kind:'still',a:3,value:.02})
assert.equal(first('Move joint arm slide to 10 cm').value,.1)
assert.equal(first('Turn wrist to -90 deg').value,-Math.PI/2)
assert.equal(first('Keep sensor current below -2').sign,-1)
assert.equal(first('Keep geom palm above 8 cm').always,true)
assert.equal(first('Reach hand within 1 m of #2').kind,'reach')
for(const prompt of ['Touch parcel','Touch dragon','Keep sensor force above 1','Touch site tip',
  'Hit #2 and avoid #2','Move #2 3 m then hit #3','Turn wrist to 25 cm','Make everything better',
  'Move #2 5 km','Hit #1','Touch #2 by 0 seconds','Touch #2 without touching mystery']){
  assert.throws(()=>compile(prompt),undefined,prompt)
}
console.log('Scenario language, grounding, units, negation, ambiguity and rejection passed.')
const python=process.platform==='win32'?'../.venv/Scripts/python.exe':'../.venv/bin/python'
const run=name=>execFileSync(python,['-B','mujoco_native/'+name+'.py'],{stdio:'inherit'})
if(!existsSync('test-output/scenarios/cartpole.xml'))run('fetch_scenarios')
run('test_scenarios')

