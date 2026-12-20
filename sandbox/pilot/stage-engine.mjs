import {run,dispose} from './adaptive-engine.mjs'
import {problem,methods,families} from './stages.mjs'
import {trace} from './stage-trace.mjs'
import {createView} from '../src/world.js'
import {simulate} from '../src/branches.js'
import {shortlist} from '../src/learned.js'
import {planner} from '../src/planner.js'
import {sceneShots} from '../src/scene-shots.js'

const slot={}
function inspect(data,replay,rows,frozen){
  const audit=trace(data,frozen,replay.vel,replay)
  if(audit.pass&&!replay.score.pass)throw Error('Invalid strict score')
  const {next,...evidence}=audit
  const specials=sceneShots(data.scene,data.goal,data.p)
  return {vel:replay.vel,first:rows[1].vel,reference:rows[0].score.pass,
    special:specials.length,hit:rows.some(r=>r.id&&r.hits.some(h=>h[0]===2)),
    bank:rows.some(r=>r.id&&r.hits.some(h=>h[0]===4)),evidence,next}
}
async function evaluate(data,views,method){
  const trial=await run(data,views,method,slot,inspect)
  const {next,...first}=trial
  const result={first,strict:first.evidence.pass,ms:first.ms,calls:first.calls}
  if(!data.second)return result
  result.strict=false
  if(!next)return result
  const follow=await run(next,views,method,slot,inspect)
  delete follow.next
  const stale=structuredClone(data.scene)
  const options=shortlist(stale,next.goal,next.p,method,true)
  const cached=planner(stale,next.goal,next.p,options)(0,[])[1]
  const works=vel=>simulate(next.start,{id:1,vel},next.p.seconds).score.pass
  result.second=follow
  result.strict=follow.evidence.pass&&!follow.reference
  // Interventions below never inform the searches.
  result.stale=works(cached.vel)
  result.fresh=works(follow.first)
  result.ms+=follow.ms
  result.calls+=follow.calls
  return result
}
globalThis.stageRun=async(index,pass)=>{
  const records=[]
  for(let k=0;k<families.length;k++){
    const family=families[(k+index)%families.length]
    const data=problem(family,index)
    delete data.reference
    const views=new Map(data.scene.items.map(o=>[o.id,createView(o,data.assets)]))
    const order=methods.slice()
    if((Math.floor(index/2)+pass+k)%2)order.reverse()
    for(const method of order){
      const result=await evaluate(data,views,method)
      records.push({family,seed:data.seed,pass,method,supported:data.supported,...result})
    }
    dispose(views)
  }
  return records
}
