import {planPushes,prepare,replayPlan} from './plan-search.js'

// Worker side. The plan is replayed from the start so that the page can show every pose.
export async function planWorker({world,goal,assets,options},post){
  try{
    const result=await planPushes(world,goal,{...options,assets,onProgress:p=>post({planProgress:p})})
    const plan=result.solved?result:result.closest
    const row=plan?.pushes?.length?replayPlan(prepare(world,goal.actor,goal,assets),plan,{poses:true}):null
    post({planDone:true,result:{solved:result.solved,pushes:result.pushes,reason:result.reason,robustness:result.robustness},row})
  }catch(e){post({planDone:true,error:e.message||'Could not plan in this world.'})}
}
