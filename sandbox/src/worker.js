import R from '@dimforge/rapier3d-compat'
import { simulate,checkSensitivity,deviation } from './branches.js'

const ready=R.init()
let frozen,seconds,reference
self.onmessage=async({data})=>{
  try{
    await ready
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
      const {jobId,frozen:origFrozen,sel,seconds:cfSec}=data.cfOrigRates
      const rows=[1,2,4].map(sub=>simulate(origFrozen,sel,cfSec,false,sub))
      self.postMessage({
        cfOrigDone:true,jobId,
        origRatePass:rows.map(r=>r.score.pass),
        origPath:rows[0].path,
      },[rows[0].path.buffer])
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
