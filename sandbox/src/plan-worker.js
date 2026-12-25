import {planPushes,prepare,replayPlan,checkPlan} from './plan-search.js'

// Worker side. The plan is replayed from the start so that the page can show every pose.
export async function planWorker({world,goal,assets,options,keep},post){
  try{
    if(keep){
      const frozen=prepare(world,goal.actor,goal,assets),passed=checkPlan(frozen,keep).filter(c=>c.pass).length
      return post({planDone:true,row:{...replayPlan(frozen,keep,{poses:true}),dynamic:frozen.dynamic},
        result:{kept:true,solved:passed===3,reason:passed?'The result changes when it is re-checked with smaller physics steps, so do not rely on it.':'It misses at all three physics step sizes.'}})
    }
    const result=await planPushes(world,goal,{...options,assets,onProgress:p=>post({planProgress:p})})
    const plan=result.solved?result:result.closest
    const frozen=plan?.pushes?.length&&prepare(world,goal.actor,goal,assets)
    const row=frozen?{...replayPlan(frozen,plan,{poses:true}),dynamic:frozen.dynamic}:null
    post({planDone:true,result:{solved:result.solved,pushes:result.pushes,reason:result.reason,robustness:result.robustness},row})
  }catch(e){post({planDone:true,error:e.message||'Could not plan in this world.'})}
}
