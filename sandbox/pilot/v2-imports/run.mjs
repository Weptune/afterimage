import {spawn} from 'node:child_process'
import {createInterface} from 'node:readline'
import {gzipSync} from 'node:zlib'
import {join,resolve} from 'node:path'
import {writeFileSync,readFileSync,existsSync,renameSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {Quaternion} from 'three'
import R from '@dimforge/rapier3d-compat'
import {initPhysics,xyz,v3,configurePhysics} from '../../src/physics.js'
import {Simulation} from '../../src/runtime.js'
import {features,field,rollout} from '../../src/v2.js'
import {field as law} from '../gen2-data/physics.mjs'
import {heldOut} from '../gen2-data/design.mjs'
import {hash} from '../unfamiliar/physics.mjs'
import {doc,cache,json,build,checked} from './worlds.mjs'

const here=fileURLToPath(new URL('.',import.meta.url))
const spec=json(join(doc,'protocol.json'))
assert.deepEqual(Object.keys(spec.heldOut),heldOut)
const laws={normal:0,...spec.familiar,...spec.heldOut}
const manifest=json(join(doc,'worlds.json'))
const version=hash(...['run.mjs','predict.py','worlds.mjs','../../src/physics.js','../../src/v2.js',
  '../../src/runtime.js','../gen2-data/physics.mjs','../../../afterimage_wm/gen2_live/service.py',
  '../../../afterimage_wm/gen2/model.py',join(doc,'protocol.json'),join(doc,'worlds.json')].map(p=>readFileSync(resolve(here,p))))

// Bake exactly once per condition. Only rigid bodies with identity starting rotations
// and no attached scripts or joints occur in this panel.
function batch(setup,condition='normal',program=null,hz=120){
  const {world,assets,actor,body,demo,actions}=setup
  const value=laws[condition]
  const dynamic=world.items.filter(i=>i.dynamic)
  const intrinsic=['mass','friction','bounce'].includes(condition)
  const extra=!intrinsic&&!['gravity','normal'].includes(condition)
  const items=world.items.map((o,i)=>{
    assert(o.rot.every(v=>!v))
    if(!o.dynamic)return o
    if(program){
      const {mass,friction,bounce}=program.rules[i]
      return {...o,mass,friction,bounce}
    }
    return o===actor&&intrinsic?{...o,[condition]:value}:o
  })
  const gravity=program?.gravity??(condition==='gravity'?value:world.gravity)
  const sim=new Simulation({...world,items,gravity},assets,new Map(items.map(i=>[i.id,{quaternion:new Quaternion()}])))
  const handles=dynamic.map(i=>sim.bodies.get(i.id).handle)
  const initial=sim.world.takeSnapshot()
  sim.free()
  return [demo,...actions].map(plan=>{
    const w=R.World.restoreSnapshot(initial)
    try{
      configurePhysics(w,hz)
      const bodies=handles.map(h=>w.getRigidBody(h))
      const driven=bodies[body]
      const coll=driven.collider(0)
      const dt=w.timestep,motion=[]
      let mesh=false,hit=false
      for(let tick=0;tick<1.5*hz;tick++){
        for(const cmd of plan)if(tick===cmd.frame*hz/12)bodies[cmd.body].applyImpulse(v3(cmd.impulse),true)
        for(const [i,b] of bodies.entries()){
          if(!program&&(!extra||i!==body))continue
          const args=[dynamic[i].pos,xyz(b.translation()),xyz(b.linvel()),xyz(b.angvel())]
          const [x,y,z,u,v,t]=program?field(program.rules[i],...args):law([[condition,value]],...args)
          const m=dt*b.mass()
          if(x||y||z)b.applyImpulse({x:x*m,y:y*m,z:z*m},true)
          if(u||v||t)b.applyTorqueImpulse({x:u*dt,y:v*dt,z:t*dt},true)
        }
        w.step()
        if(!program&&hz===120&&(!mesh||(!hit&&bodies.length>1)))w.contactPairsWith(coll,c=>{
          w.contactPair(coll,c,manifold=>{
            if(manifold.numSolverContacts()){
              if(c.parent().isDynamic())hit=true
              else mesh=true
            }
          })
        })
        if((tick+1)%(hz/12)===0)motion.push(bodies.map(b=>xyz(b.translation())))
      }
      assert(motion.length===18&&motion.flat(2).every(Number.isFinite))
      return {motion,mesh,hit}
    }finally{w.free()}
  })
}
const worker=spawn(resolve(here,'../../../.venv/Scripts/python.exe'),['-B','-u',join(here,'predict.py')],{windowsHide:true,stdio:['pipe','pipe','inherit']})
const out=createInterface({input:worker.stdout})[Symbol.asyncIterator]()
async function evaluate(setup){
  const {world,assets,actor,body,demo,actions,variant}=setup
  assert.equal(new Set([demo,...actions].map(p=>JSON.stringify(p))).size,5)
  const scene=features(world,assets,actor)
  const base=batch(setup)
  const nominal=base[0].motion
  const results={}
  for(const condition in laws){
    const truth=condition==='normal'?base:batch(setup,condition)
    if(['normal','wind','drag'].includes(condition)){
      const effect=condition==='normal'?'none':condition
      assert.deepEqual(truth[0].motion,rollout(world,assets,actor,demo,{effect}).trajectory)
    }
    worker.stdin.write(JSON.stringify({scene,nominal,observed:truth[0].motion,plan:demo})+'\n')
    const answer=await out.next()
    assert(!answer.done)
    const {program,prior,...stats}=JSON.parse(answer.value)
    assert.equal(stats.weights,spec.weights)
    const v2=batch(setup,'normal',program)
    if(condition==='normal')assert.deepEqual(v2[4].motion,rollout(world,assets,actor,actions[3],{program}).trajectory)
    const analytic=batch(setup,'normal',prior)
    const fine=batch(setup,condition,null,240)
    results[condition]={truth,stats,program,prior,analytic,v2,fine}
  }
  return {body,variant,demo,actions,results}
}
try{
  await initPhysics()
  console.log('version',version)
  for(const entry of manifest.worlds){
    const file=join(cache,entry.id+'-'+version.slice(0,12)+'.json.gz')
    if(existsSync(file))continue
    const t=performance.now()
    const mesh=await checked(entry)
    const rows=[]
    for(let k=0;k<3;k++)rows.push(await evaluate(build(mesh,entry,k)))
    writeFileSync(file+'.tmp',gzipSync(JSON.stringify({version,entry,rows})))
    renameSync(file+'.tmp',file)
    console.log(entry.id,Math.round(performance.now()-t),'ms')
  }
}finally{worker.stdin.end();out.return()}

