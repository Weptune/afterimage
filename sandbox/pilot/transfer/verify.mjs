// Rebuild each task and independently replay archived trials, without reranking.
import assert from 'node:assert/strict'
import {initPhysics} from '../../src/physics.js'
import {load,tasks,meshFor,seeds,digest,cache,evidence,read,write} from './panel.mjs'
import {bridge,open,teacher} from './native.mjs'
import {hash} from '../unfamiliar/physics.mjs'

const test=process.argv.includes('--evaluate')
const tag=test?'evaluation':'development'
const records=read(new URL(tag+'.json',cache))
const status=read(new URL('labels.json',cache))
const worlds=load()
assert.equal(records.manifest,digest(read(new URL('manifest.json',evidence))))
const rpc=bridge()

async function main(){
  await initPhysics()
  const runtime=await rpc.request({op:'status'})
  assert.deepEqual(status.runtime,runtime)
  assert.equal(records.status.weights.initial,runtime.weights.initial)
  for(const split of ['train','validation']){
    const labels=worlds.filter(w=>w.split===split).flatMap(tasks)
    for(const source of ['mujoco','rapier']){
      const rows=read(new URL(split+'-'+source+'.json',cache))
      assert.equal(rows.length,labels.length)
      assert.equal(digest(rows),status.datasets[split][source].sha256)
      for(const [i,t] of labels.entries()){
        const r=rows[i]
        assert.equal(r.key,t.key)
        assert.equal(r.scene,digest(t))
        assert.deepEqual(r.commands,teacher(t.key))
      }
    }
  }
  const audit={trials:0,requests:0,verified:0,controls:0,geometry:{},winnersOnFlat:{}}
  // Post-hoc accounting only. Keep the timed methods' original receipts intact.
  const probeAudit={}
  const methods=['initial','uniform','guided',...(test?['mujoco','rapier','mixed']:[])].sort()
  for(const w of worlds){
    if(!(test?['paired','imported']:['validation','preview']).includes(w.split))continue
    const mesh=w.geometry?await meshFor(w.id):null
    if(mesh)assert.equal(hash(mesh.vertices,mesh.indices,JSON.stringify(mesh.position)),w.geometry)
    for(const t of tasks(w)){
      for(const arm of mesh?['mujoco','rapier','triangles']:['mujoco','rapier']){
        const row=records.rows[audit.requests++]
        assert.equal(row.scene,digest(t))
        assert.deepEqual([row.arm,row.id,row.split,row.kind,row.key],[arm,t.id,t.split,t.kind,t.key])
        const engine=arm==='triangles'?'rapier':arm
        const env=await open(t,engine,rpc,arm==='triangles'?mesh:null)
        const probes=await env.run(env.adapter.probeActions())
        const packet=env.adapter.packet(probes)
        assert.equal(probes.length,7)
        if(test){
          const win=probes.find(x=>x.pass)
          if(win){
            const [again]=await env.run([{id:win.id,vel:win.vel}])
            assert(again.pass&&again.stamp===win.stamp)
          }
          const info=probeAudit[row.split+'-'+arm]??={requests:0,probeSolved:0,methods:{},firstProbeByRequest:{}}
          if(win)info.firstProbeByRequest[t.key]=win.id
          info.requests++
          info.probeSolved+=Number(!!win)
          for(const trial of row.trials.filter(t=>t.method!=='guided')){
            const m=info.methods[trial.method]??={total:0,original:0,probeOnly:0,shortlistOnly:0,union:0}
            m.total++
            m.original+=Number(!!trial.first)
            m.probeOnly+=Number(!!win&&!trial.first)
            m.shortlistOnly+=Number(!win&&!!trial.first)
            m.union+=Number(!!win||!!trial.first)
          }
        }
        assert.equal(row.trials.length,methods.length*(test?seeds.length:1))
        for(const seed of test?seeds:[seeds[0]]){
          const trials=row.trials.filter(r=>r.seed===seed)
          assert.deepEqual(trials.map(x=>x.method).sort(),methods)
          for(const r of trials){
            assert.equal(r.probes,r.method==='guided'?0:7)
            assert.equal(r.packet,r.probes?digest({...packet,seed}):null)
            assert.equal(r.actions.length+r.probes,23)
            assert(r.ms>0&&Number.isFinite(r.ms))
            const first=r.actions.findIndex(a=>a[1])
            assert.equal(r.first,first+1)
            assert.equal(r.replay,first<0?null:r.actions[first][2])
            // On the larger test matrix replay every winner. The development
            // audit also checks every failed action, including all abstentions.
            const items=test?(r.first?[r.actions[first]]:[]):r.actions
            if(items.length){
              const observed=await env.run(items.map(([vel],id)=>({id,vel})))
              for(const [i,v] of observed.entries()){
                assert.equal(v.pass,items[i][1])
                assert.equal(v.stamp,items[i][2])
                audit.controls++
              }
            }
            audit.trials++
            if(r.first)audit.verified++
          }
        }
        if(!mesh)continue
        // Negative control after decisions are sealed. Reuse the same public
        // uniform launches and remove all imported geometry in favor of a slab.
        const actions=row.trials.find(r=>r.method==='uniform'&&r.seed===seeds[0]).actions
          .map(([vel],id)=>({vel,id}))
        const a=await env.run(actions)
        const flat=await open({...t,boxes:[{pos:[t.start[0],t.start[1]-.31,t.start[2]],size:[32,.2,32]}]},engine,rpc)
        const b=await flat.run(actions)
        const winners=row.trials.filter(r=>r.first)
        if(winners.length){
          const replay=await flat.run(winners.map((r,id)=>({id,vel:r.actions[r.first-1][0]})))
          for(const [j,winner] of winners.entries()){
            const s=audit.winnersOnFlat[arm+'-'+winner.method]??={winners:0,failedOnFlat:0}
            s.winners++
            s.failedOnFlat+=Number(!replay[j].pass)
          }
        }
        const stat=audit.geometry[arm]??={total:0,changed:0,shifted:0}
        for(const [i,x] of a.entries()){
          stat.total++
          if(x.pass!==b[i].pass)stat.changed++
          if(Math.hypot(...x.path.slice(-3).map((v,j)=>v-b[i].path.at(j-3)))>.05)stat.shifted++
        }
      }
    }
    console.log(w.id,audit.trials)
  }
  assert.equal(audit.requests,records.rows.length)
  console.log(audit)
  write(new URL(tag+'-audit.json',cache),{...audit,archive:digest(records)})
  if(test)write(new URL('probes.json',evidence),{archive:digest(records),blocks:probeAudit})
}
try{await main()}finally{rpc.close()}
