import assert from 'node:assert/strict'
import {spawn} from 'node:child_process'
import {createInterface} from 'node:readline'
import {fileURLToPath} from 'node:url'
import {Simulation} from '../../src/runtime.js'
import {freeze,simulate} from '../../src/branches.js'
import {make} from '../../src/world.js'
import {RapierBackend} from '../../src/proposal.js'
import {digest,random} from './panel.mjs'

export function bridge(){
  const python=fileURLToPath(new URL('../../../.venv/'+(process.platform==='win32'?'Scripts/python.exe':'bin/python'),import.meta.url))
  const child=spawn(python,['-B','-u',fileURLToPath(new URL('runner.py',import.meta.url))],
    {windowsHide:true,stdio:['pipe','pipe','inherit'],env:{...process.env,OPENBLAS_NUM_THREADS:'1'}})
  const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]()
  return {async request(q){
    child.stdin.write(JSON.stringify(q)+'\n')
    const {value,done}=await lines.next()
    assert(!done,'Python worker exited')
    const data=JSON.parse(value)
    if(data.error)throw Error(data.error)
    return data
  },close(){child.stdin.end()}}
}

export function teacher(key,n=32){
  // Identical action support and seeds across engines. Even and odd rows
  // each contain both directed and broad controls for balanced mixed data.
  const rng=random('labels/'+key)
  return Array.from({length:n},(_,i)=>[2*rng()-1,(i%4<2?.24:1)*(2*rng()-1),2*rng()-1])
}

function sceneFor(t,mesh){
  const material={friction:t.friction,bounce:t.bounce}
  const ball=(pos,vel)=>make('Ball',pos,{...material,size:[.34,.34,.34],mass:1,vel})
  const items=[ball(t.start,[0,0,0]),ball(t.target,t.velocity)]
  const assets=new Map()
  if(mesh){
    items.push(make('Mesh',mesh.position,{...material,dynamic:false,asset:'world',size:[1,1,1]}))
    assets.set('world',{...mesh,size:[1,1,1]}) // vertices already scaled by importGeometry
  }else{
    for(const {pos,size} of t.boxes)items.push(make('Box',pos,{...material,dynamic:false,size}))
  }
  return {scene:{items,gravity:t.gravity,floor:false},assets}
}

const dist=(a,b)=>Math.hypot(...a.map((x,j)=>x-b[j]))
function score(t,{path,target,tick,closest=1e10}){
  // Same acceptance criteria as the sandbox. Simulator-specific contact is
  // authoritative. A close approach alone must never count as a collision.
  const tests=t.goal.rules.map(r=>{
    if(r.kind==='hit')return {pass:!!tick,loss:tick?0:1+closest/(1+closest)}
    if(r.kind==='near'){
      const gap=dist(path.slice(-3),target)
      return {pass:gap<=r.value,loss:Math.max(0,1-r.value/gap)}
    }
    assert.equal(r.kind,'move')
    const d=dist(target,t.target)
    return {pass:d>=r.value,loss:d>=r.value?0:1-d/r.value+.2*closest/(1+closest)}
  })
  return {pass:tests.every(x=>x.pass),tests,passed:tests.filter(x=>x.pass).length,
    loss:tests.reduce((total,x)=>total+x.loss,0)}
}

export async function open(t,engine,rpc,mesh=null){
  const {scene,assets}=sceneFor(t,mesh)
  const adapter=new RapierBackend(scene,t.goal,t.params)
  let snapshot
  if(engine==='mujoco'){
    assert(!mesh)
    await rpc.request({op:'open',task:t})
  }else{
    assert.equal(engine,'rapier')
    const views=new Map(scene.items.map(o=>[o.id,{quaternion:{x:0,y:0,z:0,w:1}}]))
    const s=new Simulation(scene,assets,views)
    try{snapshot=freeze(s,scene,0);snapshot.goal=t.goal}finally{s.free()}
  }
    async function run(actions,includeTarget=false,trace=false){
    let raw
    if(snapshot){
      raw=actions.map(a=>{
        const row=simulate(snapshot,a,1,true)
        const item={path:Array.from(row.path),target:Array.from(row.end.slice(7,10)),
          tick:row.hits.find(h=>h[0]===1)?.[1]??null}
        if(trace){
          assert(row.poses.length===61*14)
          item.trace={targetPath:Array.from({length:93},(_,i)=>row.poses[28*Math.floor(i/3)+7+i%3]),
            surface:row.hits.find(h=>h[0]===2)?.[1]??null}
        }
        // The live solver evaluates full-precision body positions. Keep that
        // decision, and audit the independent test on its float32 recordings.
        assert.equal(score(t,item).pass,row.score.pass)
        return {...item,score:row.score}
      })
    }else{
      raw=await rpc.request({op:'batch',velocities:actions.map(a=>a.vel)})
    }
    return raw.map((row,i)=>{
      assert(row.path.length===93&&row.path.every(Number.isFinite)&&row.target.every(Number.isFinite))
      const scored=row.score??score(t,row)
      const result={id:actions[i].id,vel:actions[i].vel,path:row.path,score:scored,hits:row.tick?[[1,row.tick]]:[]}
      return {...result,pass:scored.pass,tick:row.tick,errors:adapter.observe(result).errors,
        stamp:digest([row.path,row.target,row.tick,scored.pass]),...(includeTarget?{target:row.target}:{}),
        ...(trace?row.trace:{})}
    })
  }
  return {adapter,run,async probes(){
    const rows=await run(adapter.probeActions())
    const packet=adapter.packet(rows)
    assert.equal(packet.limit,16)
    return packet
  }}
}

export async function trainingRow(t,engine,rpc){
  assert(['train','validation'].includes(t.split))
  const env=await open(t,engine,rpc)
  const packet=await env.probes()
  const commands=teacher(t.key)
  const rows=await env.run(commands.map((u,id)=>({id,vel:env.adapter.velocity(u)})))
  return {key:t.key,scene:digest(t),source:engine,packet,commands,
    labels:rows.map(r=>({pass:r.pass,errors:r.errors,stamp:r.stamp}))}
}
