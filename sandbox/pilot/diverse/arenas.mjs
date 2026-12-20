import {Vector3,Quaternion,Euler} from 'three'
import {make} from '../../src/world.js'
import {pin} from '../../src/mechanism.js'
import {unpack,place} from '../../src/import.js'
import {emptySystems} from '../../src/systems.js'
import {validate} from '../../src/document.js'
import {random,digest} from './protocol.mjs'

const profiles={
  chute:[[-2,0],[1,.28],[3,0]],
  slalom:[[-1,0],[1,0],[2,.32],[3,.32]],
  relay:[[1.8,0],[2.5,.35],[3.5,.35]],
  spinner:[[-2,0],[-.2,.38],[2,0]],
  traffic:[[1.2,0],[2.4,.22],[3,0]],
  seesaw:[[1.7,0],[2.2,.4],[2.7,.4],[3.4,0]],
  fork:[[-2,0],[-.8,.32],[0,.32],[1.5,.05],[2.2,.4]],
  gate:[[.5,0],[1,.16],[1.5,0],[2.4,.37],[3,0]],
  cradle:[[1.3,0],[1.8,.38],[2.5,.1],[2.8,.55]],
  pallet:[[1.5,0],[2.1,.08],[2.7,.12],[3.4,.48]],
  interceptor:[[1,0],[1.8,.22],[2.4,0],[3.2,.32],[4,.32]],
  bridge:[[-1.8,0],[-1.2,-1.7],[1.2,-1.7],[1.8,0]]
}
// Author an OBJ surface and pass it through the same triangle importer as
// a user upload. Changes to deck profiles alter collision geometry.
async function deck(family,rng){
  const height=.7+.6*rng(),spread=.85+.3*rng(),width=2.1+.45*rng()
  const profile=[[-6,0],...profiles[family].map(([x,y])=>[x*spread,y*height]),[6,0]]
  const rows=[]
  for(const [i,[x,y]] of profile.entries()){
    for(const [z,h] of [[-width-.55,1.1],[-width,0],[width,0],[width+.55,1.1]])rows.push('v '+[x,y+h,z].join(' '))
    if(i)for(let j=0;j<3;j++){
      const a=4*(i-1)+j+1
      rows.push('f '+[a,a+1,a+5,a+4].join(' '))
    }
  }
  const file=new File([rows.join('\n')+'\n'],'track.obj')
  const source=await unpack([file],false)
  const [{item,asset}]=place(source,'world','1',new Vector3(0,Math.min(...profile.map(p=>p[1])),0))
  item.id='ground';item.asset='terrain';item.friction=.36;item.bounce=.22
  return {item,asset}
}
export async function arena({source,family}){
  const rng=random(source)
  const {item,asset}=await deck(family,rng)
  const assets=new Map([['terrain',asset]])
  const items=[],systems=emptySystems()
  const scene={name:'Arena',gravity:9.81,floor:false,items,systems}
  const add=(kind,pos,size,options={})=>{
    const o=make(kind,pos,{size,id:String(items.length),friction:.34,bounce:.24,...options})
    items.push(o)
    return o
  }
  const box=(pos,size,props={})=>add('Box',pos,size,{dynamic:false,...props})
  const ball=(pos,d,props)=>add('Ball',pos,[d,d,d],props)
  const join=(a,b,axis,point)=>systems.joints.push({...pin(a,b,axis,point),id:'joint'+systems.joints.length})
  const side=rng()<.5?-1:1,offset=(rng()-.5)*.26
  const start=[-3.45+.38*rng(),.55+.27*rng(),offset]
  const actor=['slalom','pallet','fork'].includes(family)?add('Box',start,[.54,.42,.54]):
    family==='spinner'?add('Cylinder',start,[.55,.38,.55],{rot:[90,0,0],spin:[0,0,-3]}):ball(start,.52)
  const x=-.65+.4*rng()
  switch(family){
    case 'chute':
      for(const sign of [-1,1])box([x,.65,sign*1.05],[2.1,1,.14],{rot:[0,sign*23,0]})
      break
    case 'slalom':
      for(let i=0;i<3;i++)add('Cylinder',[x-1+i*1.25,.65,side*(i%2?-.48:.48)],[.63,1.3,.63],{dynamic:false})
      break
    case 'relay':
      for(let i=0;i<3;i++)ball([x-.7+i*.85,.26,offset*(i+1)/2],.52,{mass:.6+i*.25})
      break
    case 'spinner':
      box([x+1.5,.78,side*.4],[.16,1.5,2.2],{rot:[0,side*30,0]})
      break
    case 'traffic':
      for(const k of [-1,1])ball([x+k*.6,.31,side*k*1.5],.62,{vel:[0,0,-side*k*(2+rng())]})
      break
    case 'seesaw':{
      const plank=add('Box',[0,.53,0],[3,.15,1.2],{mass:1.6})
      join(plank,box([0,.265,0],[.16,.53,1.5]),'2',0)
      ball([1,.87,0],.5)
      break
    }
    case 'fork':
      for(const s of [-1,1])box([x+.5,.95,s*.49],[1.8,1.4,.12],{rot:[0,-s*30,0]})
      break
    case 'gate':{
      const paddle=add('Box',[x,1.18,0],[.19,2.1,1.4],{mass:1.35})
      join(paddle,box([x,2.23,0],[.2,.2,2.6]),'2',1)
      ball([x+.75,.33,.12],.66)
      break
    }
    case 'cradle':
      for(let i=0;i<3;i++){
        const pos=[x-.45+i*.61,.55,offset]
        const bob=ball(pos,.6)
        const mount=box([pos[0],1.95,offset],[.2,.2,.2])
        systems.joints.push({id:'link'+i,type:'spherical',a:bob.id,b:mount.id,anchorA:[0,1.4,0],anchorB:[0,0,0]})
      }
      break
    case 'pallet':
      for(let i=0;i<3;i++)for(let j=0;j<3-i;j++)
        add('Box',[x+.2,.21+i*.421,(j-1+i*.5)*.65],[.58,.42,.64],{mass:.36})
      break
    case 'interceptor':{
      const guard=add('Box',[x,.5,side*1.45],[.4,1,.64],{mass:1.6,friction:.08})
      systems.agents.push({id:'guard',type:'follow',body:guard.id,target:actor.id,axis:2,limit:17})
      systems.fields.push({id:'belt',type:'acceleration',enabled:true,center:[1,.5,0],size:[2,1,4],acceleration:[0,0,-side*6]})
      break
    }
    case 'bridge':{
      // Five articulated planks span a recessed deck.
      let prev=box([-1.6,.22,0],[.2,.16,1.6])
      for(let i=0;i<=5;i++){
        const next=i===5?box([1.6,.22,0],[.2,.16,1.6]):add('Box',[-1.2+.6*i,.22,0],[.59,.14,1.5],{mass:.45})
        systems.joints.push({id:'span'+i,type:'hinge',a:prev.id,b:next.id,axis:[0,0,1],
          anchorA:[i===0?.1:.3,0,0],anchorB:[i===5?-.1:-.3,0,0]})
        prev=next
      }
      break
    }
    default:throw Error('Unknown environment')
  }
  items.push(item)
  return pack(scene,assets)
}

export function pack(scene,assets){
  validate(scene,assets)
  const views=new Map(scene.items.map(o=>[o.id,{quaternion:new Quaternion().setFromEuler(new Euler(...o.rot.map(a=>a*Math.PI/180)))}]))
  const bodies=scene.items.map(({kind,pos,rot,size,vel,spin,dynamic,mass,friction,bounce,asset})=>({
    kind,pos,rot,size,vel,spin:spin??[0,0,0],dynamic,mass,friction,bounce,...(asset?{asset}:{})
  }))
  const meshes=Object.fromEntries([...assets].map(([key,a])=>[key,{vertices:[...a.vertices],indices:[...a.indices],size:a.size}]))
  const world={bodies,meshes,systems:scene.systems,gravity:scene.gravity,floor:false}
  return {scene,assets,views,world,geometry:digest(meshes)}
}
