// Construct a controlled, solvable stress panel. No planner sees the witnesses.
import {mkdirSync,writeFileSync,existsSync,readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {initPhysics,Simulation} from '../../src/physics.js'
import {make,createView} from '../../src/world.js'
import {readState} from '../world-model-state.mjs'
import {ball,hash,root} from './physics.mjs'
import {load,read} from './fresh-data.mjs'
import {actions,dist,isTurn} from './delivery-v2/actions.mjs'
import {arenas,verifyPlan} from './chain-world.mjs'

await initPhysics()
const elastic=process.argv.includes('--elastic')
const geometry=process.argv.includes('--geometry')
const moving=process.argv.includes('--moving')
assert([moving,elastic,geometry].filter(Boolean).length<=1)
const prefix=elastic?'elastic-':geometry?'geometry-':moving?'moving-':''
const holdout=process.argv.includes('--contact-holdout')
const out=new URL(holdout?'../../../docs/evidence/afterimage-triangle-contact/holdout/':
    '../../../docs/evidence/afterimage-multibody/',import.meta.url)
const cache=new URL(holdout?'chains-v2/contact-holdout/':'chains-v2/',root)
for(const p of [out,cache])mkdirSync(p,{recursive:true})
const pickable=actions.flatMap((a,i)=>isTurn(a)&&a[0].tick===0&&a[1].tick<=54&&
    Math.hypot(...a[1].impulse)>4?[i]:[])
const hard=pickable.filter(i=>{
  const [a,b]=actions[i].map(c=>c.impulse)
  return actions[i][1].tick===36&&a[0]*b[0]+a[2]*b[2]>4
})
function random(seed){
  let v=parseInt(hash('chains-v2/'+seed).slice(0,8),16)
  return ()=>{v^=v<<13;v^=v>>>17;v^=v<<5;return (v>>>0)/4294967296}
}
function state(bodies){
  const items=bodies.map(b=>make(b.kind,b.pos,b))
  const scene={items,floor:false,gravity:9.81}
  const views=new Map(items.map(o=>[o.id,createView(o,new Map())]))
  const sim=new Simulation(scene,new Map(),views)
  try{return readState(scene,sim)}
  finally{
    sim.free()
    for(const v of views.values())v.traverse(m=>{m.geometry?.dispose();m.material?.dispose()})
  }
}
function sample(worlds,n,links,r){
  const w=worlds[0]
  const sphere=(...args)=>elastic?{...ball(...args),bounce:.60}:ball(...args)
  function point(x,z,h){
    const y=w.ground(x,z,h,h===11?12:.8)
    if(y===null)return null
    const p=[x,y+.19,z]
    return w.clear(p)?p:null
  }
  const start=point(8*r()-4,8*r()-4,r()<.5?11:r()*6+.6)
  if(!start)return
  const menu=links>=4?hard:pickable
  const id=menu[Math.floor(menu.length*r())]
  const plan=actions[id], cue=sphere(start)
  // A single isolated cue trajectory proposes placements only. Everything
  // below is subsequently re-simulated with all bodies present.
  const tick=plan[1].tick+6+Math.floor(11*r())
  const {pos:[p],cueVelocity:[vx,vy,vz]}=w.simulate([cue],plan,tick)
  if(Math.hypot(vx,vz)<3.6||Math.abs(vy)>.55)return
  let a=Math.atan2(vz,vx)+(r()-.5)*.32,prev=p
  const rest=[]
  for(let i=0;i<links;i++){
    const d=i===0?.34:.39+r()*(links>=4?.053:.12)
    const pos=point(prev[0]+d*Math.cos(a),prev[2]+d*Math.sin(a),prev[1]+.34)
    if(!pos||Math.abs(pos[1]-prev[1])>.05||dist(start,pos)<.4)return
    if(moving&&i===0){
      // A transverse rolling relay should cross the cue's approach at impact.
      const speed=(.45+.6*r())*(r()<.5?-1:1)
      const dx=-speed*Math.sin(a),dz=speed*Math.cos(a)
      const travel=.714*tick/120+.04
      const shifted=point(pos[0]-dx*travel,pos[2]-dz*travel,pos[1]+.34)
      if(!shifted||Math.abs(shifted[1]-pos[1])>.04||dist(shifted,start)<.4)return
      rest.push(sphere(shifted,[dx,0,dz]))
    }else rest.push(sphere(pos))
    if(i<links-1){
      const tmp=w.simulate([cue,rest.at(-1),...rest.slice(0,-1)],plan,144,true)
      if(tmp.path.length!==i+2||tmp.ticks[0]<=plan[1].tick||Math.hypot(...tmp.relay)<.8)return
      prev=tmp.end
      a=Math.atan2(tmp.relay[2],tmp.relay[0])+(r()-.5)*.27
    }
  }
  const target=rest.pop()
  const all=[cue,target,...rest]
  for(let attempt=0;all.length<n&&attempt<30;attempt++){
    const q=point(start[0]+r()*5-2.5,start[2]+r()*5-2.5,start[1]+.34)
    if(!q||all.some(o=>dist(o.pos,q)<.56))continue
    all.push(sphere(q,[r()*2-1,0,r()*2-1]))
  }
  if(all.length!==n||all.some((o,i)=>all.slice(0,i).some(q=>dist(o.pos,q.pos)<.36)))return
  for(let i=n-1;i>2;i--){
    const j=2+Math.floor(r()*(i-1))
    ;[all[i],all[j]]=[all[j],all[i]]
  }
  const trial=w.simulate(all,plan)
  if(trial.path.length!==links+1||trial.ticks[0]<=plan[1].tick||trial.ticks.at(-1)>132)return
  const center=trial.end.map(v=>Math.round(v*20)/20)
  if(Math.abs(center[1]-target.pos[1])>.24||w.ground(center[0],center[2],center[1]+.05,.55)===null)return
  const goal={body:1,links,center,radius:.14,atTick:144}
  if(geometry)goal.requireMesh=true
  for(const arena of worlds){
    if(dist(arena.simulate(all,[]).end,center)<.32)return
    if(dist(arena.simulate(all,[plan[0]]).end,center)<.18||
       dist(arena.simulate(all,[plan[1]]).end,center)<.18)return
  }
  const cert=verifyPlan(worlds,all,plan,goal)
  if(!cert.ok||cert.checks.some(v=>v.error>.11||dist(v.end,trial.end)>.09))return
  return {bodies:all,goal,id,cert}
}
const panel=[],skips=[],proofs=[]
for(const scene of read('scenes.json').filter(x=>!x.excluded)){
  const name=scene.id,worlds=arenas(load(name).mesh)
  try{
    for(const [n,links] of (elastic?[[8,5]]:geometry?[[3,2],[4,3]]:moving?[[3,2],[4,3],[6,4]]:[[3,2],[4,3],[6,4],[8,5]])){
      const key=prefix+name+'-'+n,r=random(holdout?'contact-holdout-1/'+key:key)
      let found
      for(let i=0;i<(geometry?420:280)&&!found;i++)found=sample(worlds,n,links,r)
      if(!found){skips.push(key);continue}
      const {bodies,goal,id,cert}=found
      panel.push({key,name,n,bodies,goal,public:state(bodies)})
      proofs.push({key,id,cert})
    }
  }finally{for(const w of worlds)w.free()}
  console.log(name,panel.filter(x=>x.name===name).map(x=>x.n))
}
const manifest={skips,proofHash:hash(JSON.stringify(proofs)),panel}
const path=new URL(prefix+'panel.json',out)
if(existsSync(path))assert.deepEqual(JSON.parse(readFileSync(path)),JSON.parse(JSON.stringify(manifest)))
else writeFileSync(path,JSON.stringify(manifest,null,2)+'\n')
writeFileSync(new URL(prefix+'proofs.json',cache),JSON.stringify(proofs))
console.log(panel.length,'goals;',skips.length,'empty cells')

