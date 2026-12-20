// Synthetic references only. No external engine, robot or video is read.
import {writeFileSync} from 'node:fs'
import {initPhysics} from '../src/physics.js'
import {make} from '../src/world.js'
import {emptyContext,recordedWorld} from '../src/context.js'
import {frames} from '../src/coordinates.js'
import {serializeWorld} from '../src/interchange.js'
import {rollout} from '../src/v2.js'

await initPhysics()
const ball=make('Ball',[-2,.32,0],{id:'ball',name:'Ball',size:[.6,.6,.6],
  link:{source:'capture',key:'track-17',confidence:.94,parent:'rig'}})
const block=make('Box',[.35,.46,0],{id:'box',name:'Parcel',size:[.52,.92,.78],mass:.55,
  link:{source:'level',key:'Station/Parcel'}})
const scene={name:'Parcel test',gravity:9.81,floor:true,items:[ball,block],context:{
  ...emptyContext(),
  sources:[
    {id:'capture',name:'Synthetic camera',kind:'video',frame:frames.optical},
    {id:'level',name:'Synthetic scene',kind:'unity',frame:frames.unity},
    {id:'robot',name:'Synthetic encoder',kind:'ros',frame:frames.ros}],
  nodes:[
    {id:'rig',role:'frame',name:'Test rig',position:[0,0,0],orientation:[0,0,0,1]},
    {id:'camera',role:'camera',name:'Camera A',position:[0,1,4],orientation:[0,0,0,1],
      link:{parent:'rig',source:'capture'},extensions:{intrinsics:{fx:780,fy:780,cx:640,cy:360}}},
    {id:'joint',role:'sensor',name:'Wrist',position:[1,1,0],orientation:[0,0,0,1],
      link:{parent:'rig',source:'robot'}}],
  tracks:[{id:'encoder',entity:'joint',source:'robot',channel:'joint-angle',unit:'rad',
    samples:[{time:0,value:[.12]},{time:.05,value:[.14],confidence:.98}]}],
  warnings:['Synthetic example. Only the two rigid bodies are simulated.']
}}
const plan=[{body:0,frame:0,impulse:[4,.6,0]}]
const {trajectory}=rollout(scene,new Map(),ball,plan,{effect:'drag'})
const saved=recordedWorld(scene,plan,trajectory,'drag')
const id=saved.context.sources.at(-1).id
saved.context.sources.at(-1).id='demo'
for(const r of [...saved.context.actions,...saved.context.tracks])if(r.source===id){
  r.source='demo'
  r.id=r.channel+'-'+r.entity
}
const packet=JSON.parse(await serializeWorld(saved,new Map()))
writeFileSync(new URL('Parcel.aiworld',import.meta.url),JSON.stringify(packet,null,2)+'\n')
