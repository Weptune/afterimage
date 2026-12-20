// Post-score audit and export. Certificates are never read by the ranking code.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import {hash,root} from './physics.mjs'
import {load} from './fresh-data.mjs'
import {actions} from './delivery-v2/actions.mjs'
import {arenas,verifyPlan,samePath} from './chain-world.mjs'

await R.init()
const out=new URL('../../../docs/evidence/afterimage-multibody/',import.meta.url)
const cache=new URL('chains-v2/',root)
const read=(file,base=out)=>JSON.parse(readFileSync(new URL(file,base)))
const replays=[]
const forecasts=read('predictions.json')
for(const prefix of ['','elastic-','geometry-','moving-']){
  const {panel,proofHash}=read(prefix+'panel.json')
  const proofs=read(prefix+'proofs.json',cache)
  assert.equal(hash(JSON.stringify(proofs)),proofHash)
  const scores=read((prefix==='elastic-'?'':prefix)+'guarded.json').rows
  for(const c of panel){
    const {key,bodies,goal,name,n}=c
    const worlds=arenas(load(name).mesh)
    try{
      const proof=proofs.find(p=>p.key===key)
      const result=scores.find(row=>row.key===key)
      const solved=!!result.success
      const id=solved?result.success.id:proof.id
      const plan=actions[id]
      const check=verifyPlan(worlds,bodies,plan,goal)
      assert(check.ok,key+' replay')
      const positions=[bodies.map(o=>o.pos)]
      const live=worlds[0].simulate(bodies,plan,144,false,p=>positions.push(p))
      assert(samePath(live.path,check.checks[0].path))
      const forecast=forecasts[key]
      assert.equal(id,forecast.id)
      const predicted=[positions[0][1],...forecast.predicted.map(f=>f[1])]
      const miss=Math.hypot(...live.end.map((v,i)=>v-predicted.at(-1)[i]))
      const xs=positions.flat().map(p=>p[0]),zs=positions.flat().map(p=>p[2])
      for(const p of predicted){xs.push(p[0]);zs.push(p[2])}
      xs.push(goal.center[0]);zs.push(goal.center[2])
      const width=Math.max(3,Math.max(...xs)-Math.min(...xs)+1,(Math.max(...zs)-Math.min(...zs)+1)*1.6)
      const x0=(Math.min(...xs)+Math.max(...xs)-width)/2
      const z0=(Math.min(...zs)+Math.max(...zs)-width/1.6)/2
      const heights=[]
      for(let z=0;z<50;z++)for(let x=0;x<80;x++){
        const h=worlds[0].ground(x0+(x+.5)*width/80,z0+(z+.5)*width/80,goal.center[1]+1,2.5)
        heights.push(h===null?-128:Math.round((h-goal.center[1]+.17)*50))
      }
      replays.push({key,name,n,goal,solved,predicted,miss,rank:solved?result.tried:null,id,plan,positions:
        positions.map(frame=>frame.map(p=>p.map(v=>Math.round(v*1000)/1000))),
        path:live.path,ticks:live.ticks,errors:check.checks.map(t=>t.error),
        flat:check.flatErrors,heights,x0,z0,width})
    }finally{for(const w of worlds)w.free()}
  }
}
const template=readFileSync(new URL('chain-view.html',import.meta.url),'utf8')
writeFileSync(new URL('replay.html',out),template.replace('/*CHAINS*/',JSON.stringify(replays)))
console.log(replays.length,'three-rate replays,',replays.filter(c=>c.solved).length,'planner solutions')

