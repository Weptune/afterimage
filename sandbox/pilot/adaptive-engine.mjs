import {makeCase,families} from './adaptive-cases.mjs'
import {initPhysics,Simulation} from '../src/physics.js'
import {freeze,sameOutcome} from '../src/branches.js'
import {createView} from '../src/world.js'
import {shortlist} from '../src/learned.js'
import {planner,bestFirst} from '../src/planner.js'
import {Pool,releaseSlot} from '../src/pool.js'
import {serialize} from '../src/import.js'

export function run(data,views,method,slot,inspect){
  const {scene,goal,assets,p}=data
  const full=method==='full'
  return new Promise((resolve,reject)=>{
    const t0=performance.now()
    let frozen=data.start
    if(!frozen){
      const sim=new Simulation(scene,assets,views)
      frozen=freeze(sim,scene,goal.actor)
      sim.free()
      frozen.goal=goal
    }
    const rows=[]
    let ranking=0
    const pool=new Pool(frozen,p.seconds,b=>rows.push(...b),()=>{
      const hits=rows.filter(r=>r.id&&r.score.pass)
      const chosen=full?rows.filter(r=>r.id).sort(bestFirst)[0]:hits[0]||rows.slice(1).sort(bestFirst)[0]
      if(full?rows.length!==p.count||chosen.score.pass!==!!hits.length:
        hits.length>1||rows.length>p.count||(!hits.length&&rows.length!==p.count)||
        (hits.length&&chosen!==rows.at(-1))||rows.some((r,i)=>r.id!==i)){
        reject(Error('Invalid adaptive stop'));return
      }
      pool.replay(chosen,replay=>{
        if(!sameOutcome(chosen,replay)){reject(Error('Replay differed'));return}
        const ms=performance.now()-t0
        pool.free()
        let extra
        try{extra=inspect?.(data,replay,rows,frozen)}catch(e){reject(e);return}
        resolve({method,ms,ranking,solved:!!hits.length,calls:rows.length,checksum:chosen.checksum,...extra})
      })
    },e=>reject(Error(e)),full?null:slot)
    if(full){
      const start=performance.now()
      const plan=planner(scene,goal,p,shortlist(scene,goal,p,'geometry'))
      ranking=performance.now()-start
      let round=0
      pool.run(plan(0,[]),()=>round<2?plan(++round,rows):null)
      return
    }
    pool.runFirst(scene.items[goal.actor].vel,()=>{
      const start=performance.now()
      const proposals=shortlist(scene,goal,p,method,true)
      const plan=planner(scene,goal,p,proposals)
      ranking=performance.now()-start
      return plan
    },rows)
  })
}
export const dispose=views=>{
  for(const group of views.values())group.traverse(o=>{
    if(o.geometry)o.geometry.dispose()
    if(o.material)for(const mat of [o.material].flat())mat.dispose()
  })
}
const slot={}
globalThis.setup=initPhysics
globalThis.asFile=async(f,i,slide)=>{
  const d=await makeCase(f,i,slide)
  return {text:await serialize(d.scene,d.assets),name:d.scene.name,seconds:d.p.seconds}
}
globalThis.measure=async(slide,index,repeat,cold,full=false)=>{
  const records=[]
  for(let k=0;k<families.length;k++){
    const family=families[(index+k)%families.length]
    const data=await makeCase(family,index,slide)
    const views=new Map(data.scene.items.map(o=>[o.id,createView(o,data.assets)]))
    const order=full?['full']:['geometry','learned','hybrid']
    order.push(...order.splice(0,index%3))
    if((index+repeat)%2)order.reverse()
    for(const method of order){
      if(cold)releaseSlot(slot)
      records.push({family,seed:data.seed,repeat,cold,...await run(data,views,method,slot)})
    }
    dispose(views)
  }
  return records
}
