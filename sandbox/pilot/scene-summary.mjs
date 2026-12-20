import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {compare,avg,rnd,percentile,sorted} from './paired.mjs'
import {families} from './routes.mjs'
import {methods,sceneCase} from './scene-cases.mjs'
import {sceneShots} from '../src/scene-shots.js'

const digest=createHash('sha256').update(readFileSync('src/shot-model.json')).digest('hex')
assert.equal(digest,'44d80a01bc2c1f29424959b087e06cd924cbde4f9bc0db29db2b6608f4e789dc')
const read=scope=>JSON.parse(readFileSync('test-output/scene-'+scope+'-heldout.json'))
const engine=read('engine')
assert.equal(engine.model,digest)
const report={digest,browser:engine.browser}
const engineOnly=process.argv.includes('--engine-only')
const archived=new Map()
for(const line of readFileSync('pilot/route-records.csv','utf8').trim().split(/\r?\n/).slice(1)){
  const [scope,,seed,method,pass,solved,calls,,,checksum]=line.split(',')
  if(scope==='engine'&&pass==='0')archived.set(seed+method,[solved==='true',+calls,+checksum])
}
const refs=new Map()
const csv=['panel,scope,family,seed,method,pass,solved,calls,ms,rankingMs,checksum,vx,vy,vz,tick1,tick2,sceneProposal']
const signature=r=>[r.solved,r.calls,r.checksum,r.vel,r.ticks]
function summarize(scope,records){
  const ui=scope!=='engine'
  const map=new Map()
  for(const r of records){
    const key=r.seed+r.method
    if(!map.has(key))map.set(key,[])
    map.get(key).push(r)
  }
  const groups={}
  for(const [panel,start,n] of [['original',200,ui?32:128],['stress',500,ui?16:64]]){
    const rows=[]
    for(const f of families)for(let i=start;i<start+n;i++){
      const {scene,goal,p,seed}=sceneCase(f,i)
      const paths=sceneShots(scene,goal,p)
      const row={seed,f}
      for(const method of methods){
        const key=seed+method
        const data=map.get(key)
        assert.equal(data?.length,ui?1:2,key)
        map.delete(key)
        const r=data[0]
        if(ui){
          const prior=refs.get(key)
          assert.deepEqual([r.solved,r.calls],[prior.solved,prior.calls],key)
        }else{
          assert.deepEqual(data.map(t=>t.pass),[0,1])
          assert.deepEqual(signature(r),signature(data[1]),key)
          if(panel==='original'&&['geometry','hybrid'].includes(method))
            assert.deepEqual(signature(r).slice(0,3),archived.get(key),key)
          assert.equal(r.ticks.length,r.solved?2:0)
          refs.set(key,r)
        }
        const tag=!ui&&method.startsWith('scene')?
          paths.find(t=>t.vel.every((v,j)=>Math.abs(v-r.vel[j])<1e-7))?.kind:null
        for(const t of data){
          assert(t.ms>0&&t.family===f&&t.calls>=2&&t.calls<=16&&(t.solved||t.calls===16))
          csv.push([panel,scope,t.family,t.seed,method,t.pass,t.solved,t.calls,t.ms,t.ranking,t.checksum,
            ...t.vel||[null,null,null],t.ticks?.[0],t.ticks?.[1],tag].join(','))
        }
        row[method]={...r,tag,ms:avg(data.map(t=>t.ms))}
      }
      rows.push(row)
    }
    const table=groups[panel]={}
    for(const f of [...families,'all']){
      const selected=rows.filter(d=>f==='all'||d.f===f)
      const g=table[f]={n:selected.length}
      for(const method of methods){
        const x=selected.map(d=>d[method]),times=sorted(x.map(r=>r.ms))
        g[method]={solved:x.filter(r=>r.solved).length,first:x.filter(r=>r.calls===2).length,
          sceneSolves:ui?null:x.filter(r=>r.solved&&r.tag).length,meanCalls:rnd(avg(x.map(r=>r.calls))),
          meanMs:rnd(avg(times)),medianMs:rnd(avg(times.slice(times.length/2-1,times.length/2+1))),
          p90Ms:rnd(percentile(times,.9))}
      }
      g.paired=[compare(selected,'scene','geometry'),compare(selected,'sceneHybrid','hybrid'),
        compare(selected,'sceneHybrid','scene')]
      console.log(scope,panel,f,...methods.map(m=>g[m].solved+'/'+g[m].first+' '+g[m].meanMs+'ms'))
    }
  }
  assert(!map.size)
  report[scope]=groups
}
summarize('engine',engine.records)
if(!engineOnly){
  const ui=read('ui')
  assert.equal(ui.model,digest)
  assert.equal(ui.browser,engine.browser)
  summarize('freshEditor',ui.records.filter(r=>r.cold))
  summarize('warmEditor',ui.records.filter(r=>!r.cold))
  writeFileSync('test-output/scene-summary.json',JSON.stringify(report,null,2)+'\n')
  writeFileSync('test-output/scene-records.csv',csv.join('\n')+'\n')
}
