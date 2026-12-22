// Development by default. Opening held-out tasks requires the complete frozen matrix.
import assert from 'node:assert/strict'
import {writeFileSync,renameSync,existsSync,mkdirSync} from 'node:fs'
import {initPhysics} from '../../src/physics.js'
import {planner} from '../../src/planner.js'
import {hash} from '../unfamiliar/physics.mjs'
import {load,tasks,meshFor,engines,seeds,digest,cache,evidence,read,random} from './panel.mjs'
import {bridge,open} from './native.mjs'

const test=process.argv.includes('--evaluate')
const tag=test?'evaluation':'development'
const methods=['initial','uniform','guided',...(test?['mujoco','rapier','mixed']:[])]
const worlds=load().filter(w=>(test?['paired','imported']:['validation','preview']).includes(w.split))
const rpc=bridge()

async function trial(env,t,method,seed){
  const begin=performance.now()
  let rows=[],packet=null
  if(method==='guided'){
    // Reuse the editor's conventional launch planner. Drop its zero-velocity
    // reference so all submitted controls obey the same bounds.
    const plan=planner(env.adapter.scene,t.goal,t.params)
    for(let i=0;i<3;i++){
      const actions=plan(i,rows).filter(a=>a.id!==0)
      rows.push(...await env.run(actions))
    }
    assert.equal(rows.length,23)
  }else{
    packet=await env.probes()
    packet.seed=seed
    let actions
    if(method==='uniform'){
      const r=random(t.key+'/'+seed)
      actions=Array.from({length:16},(_,i)=>({id:i+1,
        vel:env.adapter.velocity([2*r()-1,2*r()-1,2*r()-1])}))
    }else{
      const name=method==='initial'?method:method+'-'+seed
      const proposal=await rpc.request({op:'propose',name,packet})
      actions=env.adapter.actions(proposal).slice(1)
    }
    assert.equal(actions.length,16,'Incomplete or duplicate shortlist')
    rows=await env.run(actions)
  }
  const first=rows.findIndex(x=>x.pass)
  let replay=null
  if(first>=0){
    const chosen=rows[first]
    const [check]=await env.run([{id:chosen.id,vel:chosen.vel}])
    assert(check.pass&&check.stamp===chosen.stamp,'Native replay mismatch')
    replay=check.stamp
  }
  const ms=performance.now()-begin
  for(const {vel:[x,y,z]} of rows){
    const speed=Math.hypot(x,z),p=t.params
    const angle=Math.atan2(z,x)*180/Math.PI
    assert(speed>=p.min-1e-6&&speed<=p.max+1e-6&&y>=p.down&&y<=p.up)
    assert(Math.abs((angle-p.heading+540)%360-180)<=p.spread+1e-6)
  }
  return {method,seed,first:first+1,replay,probes:packet?7:0,packet:packet?digest(packet):null,
    ms,actions:rows.map(({vel,pass,stamp})=>[vel,pass,stamp])}
}

async function main(){
  await initPhysics()
  if(test)await rpc.request({op:'load'})
  const status=await rpc.request({op:'status'})
  const meta=read(new URL('labels.json',cache))
  assert.equal(status.weights.initial,meta.runtime.weights.initial)
  console.log(tag,status.device,methods)
  const warm=tasks(load().find(w=>w.split==='validation'))[0]
  for(const engine of engines){
    const env=await open(warm,engine,rpc)
    for(const method of methods)await trial(env,warm,method,seeds[0])
  }
  const data={tag,status,manifest:digest(read(new URL('manifest.json',evidence))),rows:[]}
  const folder=new URL('partial-'+digest([tag,status,data.manifest])+'/',cache)
  if(test)mkdirSync(folder,{recursive:true})
  for(const w of worlds){
    const file=new URL(w.id+'.json',folder)
    const start=data.rows.length
    if(test&&process.argv.includes('--resume')&&existsSync(file)){
      const saved=read(file)
      assert.equal(saved.id,w.id)
      assert.equal(saved.hash,digest(saved.rows))
      assert.equal(saved.rows.length,tasks(w).length*(w.geometry?3:2))
      data.rows.push(...saved.rows)
      console.log('Restored',w.id,data.rows.length)
      continue
    }
    const imported=w.kind==='import'
    const mesh=imported?await meshFor(w.id):null
    if(mesh)assert.equal(hash(mesh.vertices,mesh.indices,JSON.stringify(mesh.position)),w.geometry)
    const arms=imported?['mujoco','rapier','triangles']:engines
    for(const t of tasks(w)){
      for(const arm of arms){
        const env=await open(t,arm==='triangles'?'rapier':arm,rpc,arm==='triangles'?mesh:null)
        const trials=[]
        for(const [i,seed] of (test?seeds:[seeds[0]]).entries()){
          const offset=(data.rows.length+i)%methods.length
          const order=methods.slice(offset).concat(methods.slice(0,offset))
          for(const method of order)trials.push(await trial(env,t,method,seed))
          const packets=trials.filter(x=>x.seed===seed&&x.packet).map(x=>x.packet)
          assert.equal(new Set(packets).size,1,'Methods received different public probes')
        }
        data.rows.push({arm,id:w.id,key:t.key,scene:digest(t),kind:t.kind,split:t.split,trials})
      }
    }
    if(test){
      const rows=data.rows.slice(start),tmp=new URL(w.id+'.tmp',folder)
      writeFileSync(tmp,JSON.stringify({id:w.id,rows,hash:digest(rows)}))
      renameSync(tmp,file)
    }
    console.log(w.id,data.rows.length,Math.round(process.uptime()))
  }
  assert.deepEqual(status,await rpc.request({op:'status'}))
  const file=new URL(tag+'.json',cache),temp=new URL(tag+'.tmp',cache)
  writeFileSync(temp,JSON.stringify(data))
  renameSync(temp,file)
}
try{await main()}finally{rpc.close()}
