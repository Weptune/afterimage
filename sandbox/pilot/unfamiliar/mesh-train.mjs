// Independent, seeded Rapier worlds for the controlled mesh width experiment.
import {isMainThread} from 'node:worker_threads'
import {pathToFileURL} from 'node:url'
import {mkdirSync, writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import {CurrentArena,root,hash,hz,radius,horizon} from './physics.mjs'
import {placements} from './generate.mjs'
import {actions} from './delivery-v2/actions.mjs'
import {acrossWorlds} from './workers.mjs'
import {xyz} from '../../src/physics.js'

export const dest=new URL('mesh-training/',root)
function random(seed){
  let x=seed
  return ()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296}
}

function terrain(id,rng){
  // Flat, tilted, rolling and ridged triangle terrain with occasional barriers.
  const vertices=[],indices=[],family=id%4
  const base=.2+rng(),angle=2*Math.PI*rng(),slope=.03+.1*rng()
  for(let i=0;i<=12;i++)for(let j=0;j<=12;j++){
    const x=i-6,z=j-6,u=x*Math.cos(angle)+z*Math.sin(angle)
    const y=[0,slope*u,.22*Math.sin(u)+.12*Math.cos(z*1.4),.13*Math.abs(u)+.16*rng()][family]
    vertices.push(x,base+y,z)
    const k=i*13+j
    if(i&&j)indices.push(k-14,k-13,k,k-14,k,k-1)
  }
  for(let i=0;i<id%5;i++){
    const x=rng()*8-4,z=rng()*8-4,a=2*Math.PI*rng(),l=1+2*rng()
    const dx=l*Math.cos(a),dz=l*Math.sin(a),k=vertices.length/3
    vertices.push(x,-1,z, x+dx,-1,z+dz, x+dx,base+1,z+dz, x,base+1,z)
    indices.push(k,k+1,k+2,k,k+2,k+3)
  }
  return {vertices:new Float32Array(vertices),indices:new Uint32Array(indices),position:[0,1,0],friction:.3,bounce:.28}
}

function menu(bodies,rng){
  const [a,b]=bodies
  // Use an inexpensive, outcome-blind horizontal approach prior to sample likely contacts.
  const ranked=actions.map((plan,id)=>{
    let d=Infinity
    for(let t=36;t<=144;t+=6){
      const gap=[0,2].map(k=>b.pos[k]-a.pos[k]+b.vel[k]*t/hz-
        plan.reduce((v,c)=>v+c.impulse[k]*Math.max(0,t-c.tick)/hz,0)*.87)
      d=Math.min(d,gap[0]**2+gap[1]**2)
    }
    return {id,d,u:rng()}
  })
  const ids=new Set([0,...ranked.sort((a,b)=>a.d-b.d).slice(0,63).map(a=>a.id)])
  for(const r of ranked.sort((a,b)=>a.u-b.u)){
    if(ids.size===128)break
    ids.add(r.id)
  }
  return [...ids]
}

function initial(bodies){
  return bodies.map(b=>[...b.pos,...b.vel,0,0,0,1,0,0,0,...b.size,1,1,b.friction,b.bounce,
    ...Array(3).fill(.4*radius**2),1,0,0,0,0])
}

export function observer(arena){
  const drain=arena.events.drainCollisionEvents.bind(arena.events)
  let fixed,step,support
  arena.world.forEachCollider(c=>fixed=c.handle)
  arena.events.drainCollisionEvents=callback=>drain((a,b,began)=>{
    if(began&&(a===fixed||b===fixed))support.push([a===fixed?b:a,step])
    callback(a,b,began)
  })
  return (bodies,id)=>{
    let live
    const states=[],events=Array(64).fill(0)
    step=0
    support=[]
    const {hit}=arena.run(bodies,actions[id],true,(cue,target)=>{
      if(!step){
        live=arena.world.bodies.getAll()
        if(xyz(live[0].translation()).some((v,i)=>v!==cue[i]))live.reverse()
        assert.deepEqual(live.map(b=>xyz(b.translation())),[cue,target])
      }
      if(++step%18===0){
        states.push(...live.flatMap(b=>[...xyz(b.translation()),...xyz(b.linvel()),...xyz(b.angvel())]))
        for(const [handle,t] of support){
          const k=live.findIndex(b=>b.collider(0).handle===handle)
          assert(k>=0)
          events[k*32+Math.floor(t*32/horizon)]=1
        }
        support=[]
      }
    })
    assert.equal(states.length,144)
    return [id,hit,...states,...events]
  }
}

async function build({id}){
  await R.init()
  const seed=73731+id*731
  const rng=random(seed),mesh=terrain(id,rng)
  const arena=new CurrentArena(mesh)
  try{
    const starts=placements(arena,mesh,'train-mesh-'+id,8).filter((_,j)=>j%2===0)
    const run=observer(arena)
    const data=new Float32Array(starts.flatMap(b=>menu(b,rng).flatMap(k=>run(b,k))))
    const meta={id,seed,starts:starts.map(initial),...mesh,vertices:[...mesh.vertices],indices:[...mesh.indices]}
    writeFileSync(new URL(id+'.json',dest),JSON.stringify(meta))
    writeFileSync(new URL(id+'.f32',dest),data)
    return {id:String(id),sha:hash(JSON.stringify(meta),data),hits:data.filter((v,k)=>k%210===1&&v>0).length}
  }finally{arena.free()}
}

if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href){
  if(isMainThread)mkdirSync(dest,{recursive:true})
  const rows=await acrossWorlds(import.meta.url,Array.from({length:48},(_,id)=>({id})),build,(s,r)=>{
    console.log(s.id,r.hits,'of 512')
    return r
  },4)
  if(isMainThread)writeFileSync(new URL('lock.json',dest),JSON.stringify({actionHash:hash(JSON.stringify(actions)),rows}))
}
