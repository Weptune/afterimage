import R from '@dimforge/rapier3d-compat'
import { simulate,checkSensitivity,deviation } from './branches.js'
import { bindMotion } from './systems.js'
import { designWorker } from './design-search.js'
import { planWorker } from './plan-worker.js'
import { LaunchSearch } from './world-model.js'
import { learnWorker } from './learn-worker.js'

const ready=R.init()
let frozen,seconds,reference,order
self.onmessage=async({data})=>{
  try{
    await ready
    if(data.plan)return await planWorker(data.plan,m=>self.postMessage(m,m.row?[m.row.poses.buffer]:[]))
    if(data.learn)return await learnWorker(data.learn,m=>self.postMessage(m))
    if(data.design)return designWorker(data.design,m=>self.postMessage(m))
    if(data.settleCheck){
      const {jobId,bytes,allHandles,dynamic,rules,expectMotionIds,seconds:sec=2,maxDrop=0.15,maxDrift=0.15,maxTiltDeg=25}=data.settleCheck
      const w=R.World.restoreSnapshot(bytes)
      const issues=[]
      try{
        const bodies=allHandles.map(h=>w.getRigidBody(h))
        const motion=bindMotion(rules,bodies)
        const expected=new Set(expectMotionIds||[])
        const controlled=new Set((rules?.agents||[]).map(a=>a.body))
        const dt=1/120
        const steps=Math.max(1,Math.round(sec*120))
        let exploded=null
        for(let s=0;s<steps;s++){
          motion?.(dt,s*dt)
          w.step()
          for(const d of dynamic){
            const b=w.getRigidBody(d.handle)
            if(!b)continue
            const p=b.translation(),v=b.linvel()
            if(![p.x,p.y,p.z,v.x,v.y,v.z].every(Number.isFinite)||Math.hypot(v.x,v.y,v.z)>35){
              exploded={kind:'explode',id:d.id,name:d.name,fix:`Part "${d.id}" (${d.name}) exploded during the 2 s settle test; check overlaps or joint anchors.`}
              break
            }
          }
          if(exploded)break
        }
        if(exploded){
          issues.push(exploded)
        }else{
          const upVec=q=>[2*(q.x*q.y-q.z*q.w),1-2*(q.x*q.x+q.z*q.z),2*(q.y*q.z+q.x*q.w)]
          for(const d of dynamic){
            if(expected.has(d.id)||controlled.has(d.index))continue
            const b=w.getRigidBody(d.handle)
            if(!b)continue
            const p=b.translation(),q=b.rotation()
            const drop=d.pos[1]-p.y
            const drift=Math.hypot(p.x-d.pos[0],p.z-d.pos[2])
            const u0=upVec({x:d.rot[0],y:d.rot[1],z:d.rot[2],w:-d.rot[3]})
            const u1=upVec({x:q.x,y:q.y,z:q.z,w:-q.w})
            const dot=Math.max(-1,Math.min(1,u0[0]*u1[0]+u0[1]*u1[1]+u0[2]*u1[2]))
            const tiltDeg=Math.acos(dot)*180/Math.PI
            if(drop>maxDrop){
              issues.push({kind:'fell',id:d.id,name:d.name,drop,fix:`Part "${d.id}" (${d.name}) fell ${(drop*100).toFixed(1)} cm during the 2 s settle test. Place it on a support or lower its Y.`})
            }else if(drift>maxDrift){
              issues.push({kind:'drifted',id:d.id,name:d.name,drift,fix:`Part "${d.id}" (${d.name}) drifted ${(drift*100).toFixed(1)} cm on its own during settle. Level its support or increase friction.`})
            }else if(tiltDeg>maxTiltDeg){
              issues.push({kind:'tilted',id:d.id,name:d.name,tiltDeg,fix:`Part "${d.id}" (${d.name}) tipped ${tiltDeg.toFixed(1)}° on its own during settle. Center it over its support or widen its base.`})
            }
          }
        }
      }finally{
        w.free()
      }
      self.postMessage({settleDone:true,jobId,issues})
      return
    }
    // Cancellable counterfactual fixed-pool scoring batch (single physics pass per actor group!)
    if(data.cfScoreBatch){
      const {jobId,frozen:cfFrozen,goals,actions,seconds:cfSec,singleGoal}=data.cfScoreBatch
      const out=goals.map(()=>[])
      for(const a of actions){
        if(singleGoal){
          const r=simulate({...cfFrozen,goal:goals[0]},a,cfSec,false,1)
          out[0].push({id:a.id,vel:a.vel,pass:r.score.pass,tests:r.score.tests.map(t=>({pass:t.pass,detail:t.detail}))})
        }else{
          const r=simulate({...cfFrozen,goal:null},a,cfSec,false,1,goals)
          for(let gi=0;gi<goals.length;gi++){
            const sc=r.multiScores[gi]
            out[gi].push({id:a.id,vel:a.vel,pass:sc.pass,tests:sc.tests.map(t=>({pass:t.pass,detail:t.detail}))})
          }
        }
      }
      self.postMessage({cfScoreDone:true,jobId,resultsByGoal:out})
      return
    }
    if(data.cfOrigRates){
      const {jobId,frozen:origFrozen,sel,seconds:cfSec,actorIndex,dynamicIndices}=data.cfOrigRates
      const rows=[1,2,4].map(sub=>simulate(origFrozen,sel,cfSec,false,sub))
      const dynSet=new Set(dynamicIndices||[])
      const origTouchedMovable=(rows[0].hits||[]).some(([idx])=>idx!==actorIndex&&dynSet.has(idx))
      self.postMessage({
        cfOrigDone:true,jobId,
        origRatePass:rows.map(r=>r.score.pass),
        origTouchedMovable,
        origHits:rows[0].hits||[],
        origPath:rows[0].path,
      },[rows[0].path.buffer])
      return
    }
    if(data.cfFlipEval){
      const {jobId,reqId,frozen:evFrozen,sel,seconds:cfSec,substeps}=data.cfFlipEval
      const subs=substeps||[1]
      const runs=subs.map(sub=>simulate(evFrozen,sel,cfSec,false,sub))
      self.postMessage({
        cfFlipEvalDone:true,jobId,reqId,
        pass:runs[0].score.pass,
        rates:runs.map(r=>r.score.pass),
        path:runs[0].path,
        hits:runs[0].hits||[],
      },[runs[0].path.buffer])
      return
    }
    if(data.cfReplayPair){
      const {jobId,origFrozen,modFrozen,sel,seconds:cfSec}=data.cfReplayPair
      const origFull=simulate(origFrozen,sel,cfSec,true,1)
      const sensitivity=checkSensitivity(origFrozen,origFull,cfSec)
      const modFull=simulate(modFrozen,sel,cfSec,true,1)
      self.postMessage({
        cfReplayPairDone:true,jobId,
        sensitivity,
        orig:{pass:Boolean(origFull.score?.pass),tests:origFull.score?.tests||[],hits:origFull.hits||[],path:origFull.path,poses:origFull.poses},
        mod:{pass:modFrozen.goal?Boolean(modFull.score?.pass):null,tests:modFull.score?.tests||[],hits:modFull.hits||[],path:modFull.path,poses:modFull.poses},
      },[origFull.path.buffer,origFull.poses.buffer,modFull.path.buffer,modFull.poses.buffer])
      return
    }
    if(data.cfInterventionRun){
      const {jobId,ivId,origPath,modFrozen,sel,testedPool,seconds:cfSec}=data.cfInterventionRun
      const modRates=[1,2,4].map(sub=>simulate(modFrozen,sel,cfSec,false,sub))
      const ratePass=modRates.map(r=>r.score.pass)
      const pathShiftCm=Number((deviation(origPath,modRates[0].path)*100).toFixed(3))
      const survivedIds=[]
      for(const cand of testedPool){
        if(simulate(modFrozen,cand,cfSec,false,1).score.pass)survivedIds.push(cand.id)
      }
      self.postMessage({
        cfIvDone:true,jobId,ivId,ratePass,pathShiftCm,survivedIds,
        tests0:modRates[0].score.tests.map(t=>({pass:t.pass,detail:t.detail})),
      })
      return
    }
    if(data.frozen){
      frozen=data.frozen
      seconds=data.seconds
      reference=null
    }
    if(data.probes){
      const probes=[]
      for(const action of data.probes){
        const row=simulate(frozen,action,seconds)
        probes.push(row)
        if(data.first&&row.id!==0&&row.score.pass)break
      }
      self.postMessage({probes},probes.map(r=>r.path.buffer))
      return
    }
    if(data.sensitivity){
      self.postMessage({trials:checkSensitivity(frozen,data.sensitivity,seconds)})
      return
    }
    // Forecasts choose which launches to simulate next. They are never shown as results.
    if(data.order){
      const {world,goal,actor,params,rows,n,from}=data.order
      if(world)order=new LaunchSearch(world,actor,goal,params,{net:null,trust:null,standIn:data.order.standIn})
      if(world&&from)order.id=from
      self.postMessage({ordered:order.next(n,rows).map(({id,vel})=>({id,vel}))})
      return
    }
    if(data.reference){
      reference=simulate(frozen,data.reference,seconds)
      return
    }
    if(data.replay){
      const result=simulate(frozen,data.replay,seconds,true)
      self.postMessage({result},[result.path.buffer,result.poses.buffer])
    }else if(data.batch){
      const results=reference?[reference]:[]
      reference=null
      let preview=null
      for(const action of data.batch){
        const row=simulate(frozen,action,seconds)
        results.push(row)
        if(data.first&&row.id!==0&&row.score.pass){
          preview=simulate(frozen,action,seconds,true)
          break
        }
      }
      const buffers=results.map(r=>r.path.buffer)
      if(preview)buffers.push(preview.path.buffer,preview.poses.buffer)
      self.postMessage({results,preview},buffers)
    }
  }catch(e){self.postMessage({error:e.message||'Could not simulate this world.'})}
}
