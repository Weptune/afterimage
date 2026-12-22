import R from '@dimforge/rapier3d-compat'
import { simulate,checkSensitivity } from './branches.js'

const ready=R.init()
let frozen,seconds,reference
self.onmessage=async({data})=>{
  try{
    await ready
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
