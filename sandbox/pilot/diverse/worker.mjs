import {parentPort} from 'node:worker_threads'
import {initPhysics} from '../../src/physics.js'
import {arena} from './arenas.mjs'
import {runPair} from './engine.mjs'
import {audit} from './metrics.mjs'
import {digest} from './protocol.mjs'

await initPhysics()
parentPort.on('message',async group=>{
  try{
    const spec=group[0]
    const scene=spec.asset?await (await import('./external.mjs')).external(spec):
      spec.special?null:await arena(spec)
    const pairs=[]
    let world=scene?.world
    for(const job of group){
      let twins
      if(job.special){
        const result=(await import('./continuum.mjs')).runSpecial(job)
        world=result.world
        twins=result.twins
      }else twins=runPair(job,scene)
      const checks=audit(twins)
      const clips=twins.map(t=>t.trajectory)
      const truth=twins.map(t=>t.paths[0])
      pairs.push({job,clips,truth,checks})
    }
    parentPort.postMessage({world,pairs,geometry:scene?.geometry??digest(world)})
  }catch(e){parentPort.postMessage({error:e.stack})}
})
