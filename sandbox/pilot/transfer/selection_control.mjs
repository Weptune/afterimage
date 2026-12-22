// Post-hoc paired control for uncorrected intercepts on the same placements.
// No neural inference in the three physical-order arms.
import assert from 'node:assert/strict'
import {initPhysics} from '../../src/physics.js'
import {guidedStart,selectGuided} from '../../src/guided-proposals.js'
import {load,meshFor,seeds,digest,cache,evidence,read,write} from './panel.mjs'
import {bridge,open} from './native.mjs'
import {alternative,extendWorlds,fresh} from './imported_launches.mjs'
import {estimates,select,indices,descending} from './selection.mjs'
import {intercepts} from './intercepts.mjs'

const data=read(new URL('selection-timed.json',cache))
const audit=read(new URL('selection-audit.json',cache))
assert.equal(audit.archive,digest(data))
const file=new URL('selection-control.json',cache)
const methods=['command','physical','physicalCommand','physicalOutcome','fusedOutcome']
const verify=process.argv.includes('--verify')
const previous=verify?read(file):null
if(previous)assert.equal(previous.archive,audit.archive)
const rpc=bridge()
const call=(op,name,packet)=>rpc.request({op,name,packet})
const stamp=r=>[r.vel,r.pass,r.stamp]
async function choose(t,adapter,rows,seed,m){
  if(m==='command'||m==='fusedOutcome'){
    const {bank,reply}=await alternative(t,adapter,rows.slice(-7),'intercept',seed,call)
    return {bank,actions:select(t,rows,bank,reply,m)}
  }
  const launches=intercepts(t)
  const bank={launches,actions:launches.map((u,i)=>({id:i+19,vel:adapter.velocity(u)}))}
  const prediction=estimates(t,rows,bank.actions)
  const scores=prediction.map(p=>-p.risk)
  const actions=m==='physical'?descending(scores).slice(0,5).map((i,k)=>({...bank.actions[i],id:19+k})):
    selectGuided(bank,5,{version:1,verified:false,scores},m==='physicalOutcome'?prediction.map(p=>p.vector):null)
  return {bank,actions}
}
async function trial(t,env,rows,seed,method){
  const start=performance.now()
  const {bank,actions}=await choose(t,env.adapter,rows,seed,method)
  const checked=[]
  for(const a of actions){
    const [r]=await env.run([a])
    checked.push(stamp(r))
    if(r.pass){
      const [again]=await env.run([a])
      assert.deepEqual(stamp(again),stamp(r))
      break
    }
  }
  const ms=performance.now()-start
  return {seed,method,checked,ids:indices(bank,actions),ms}
}
try{
  await initPhysics()
  for(const op of ['load','loadMiss'])await rpc.request({op})
  const status=await rpc.request({op:'status'})
  for(const [k,v] of Object.entries(status.weights))assert.equal(v,data.meta.status.weights[k])
  const worlds=load().filter(w=>w.split==='imported')
  await extendWorlds(worlds)
  const rows=[]
  let i=0
  for(const w of worlds){
    const mesh=w.getMesh?await w.getMesh():await meshFor(w.id)
    for(const t of fresh(w,mesh,data.meta.version)){
      const expected=data.rows[i]
      assert.equal(expected.scene,digest(t))
      const env=await open(t,'rapier',null,mesh)
      const start=performance.now()
      const g=guidedStart(env.adapter),prefix=[]
      for(const a of [...g.first.slice(1),...g.probes]){
        const [r]=await env.run([a],true,true)
        prefix.push(r)
        if(r.pass){
          const [again]=await env.run([a])
          assert.deepEqual(stamp(again),stamp(r))
          break
        }
      }
      const prefixMs=performance.now()-start
      assert.deepEqual(prefix.map(stamp),expected.prefix)
      const entry={key:t.key,prefixMs,trials:[]}
      if(!prefix.at(-1).pass)for(const [j,seed] of seeds.entries()){
        const offset=(i+2*j)%5
        for(const m of methods.slice(offset).concat(methods.slice(0,offset))){
          const r=await trial(t,env,prefix,seed,m)
          assert.equal(new Set(r.ids).size,5)
          const old=expected.banks.find(b=>b.source==='intercept'&&b.seed===seed)
          if(!m.startsWith('physical')){
            const logged=old.trials.find(a=>a.method===m)
            assert.deepEqual(r.ids,logged.ids)
            assert.deepEqual(r.checked,logged.tested)
          }else{
            if(j>0){
              const first=entry.trials.find(a=>a.method===m)
              assert.deepEqual(first.checked,r.checked)
              assert.deepEqual(first.ids,r.ids)
            }
            if(m==='physical'){
              const best=audit.checks[i].banks.find(b=>b.source==='intercept'&&b.seed===seed).best.physics
              assert.equal(r.checked.at(-1)[1],(best??97)<=5)
            }
          }
          entry.trials.push(r)
        }
      }
      if(verify){
        const old=previous.rows[i]
        assert.equal(entry.key,old.key)
        const strip=({ms,...x})=>x
        assert.deepEqual(entry.trials.map(strip),old.trials.map(strip))
      }
      rows.push(entry)
      i++
    }
    console.log(w.id,i,Math.round(process.uptime()))
  }
  assert.equal(i,276)
  assert.deepEqual(await rpc.request({op:'status'}),status)
  if(verify)write(new URL('selection-control-audit.json',cache),{hash:digest(previous)})
  else write(file,{archive:audit.archive,methods,rows})
}finally{rpc.close()}
