// The legacy profiling path uses the original stateless solver on every call.
import {createInterface} from 'node:readline'
import {restore} from '../gen2/solver.mjs'
import {simulate} from './rapier.mjs'
import {performance} from 'node:perf_hooks'
import {snapshot,batch} from './scene_snapshot.mjs'

function uncached(q,profile){
  let t=performance.now()
  const arena=restore(q.world)
  profile.pack=performance.now()-t
  t=performance.now()
  const run=simulate(arena,{},q.seconds,false,q.correction)
  profile.construct=performance.now()-t
  t=performance.now()
  const paths=q.plans.map(plan=>run(plan,false))
  profile.run=performance.now()-t
  return paths
}

let cache,revision
for await (const line of createInterface({input:process.stdin})){
  try{
    const start=performance.now()
    const q=JSON.parse(line)
    const profile={parse:performance.now()-start}
    let paths
    if(q.op==='reference')paths=uncached(q,profile)
    else if(q.op==='register'){
      cache=undefined
      cache=snapshot(q.world,profile)
      revision=q.revision
    }else if(q.op==='run'){
      if(!cache||q.revision!==revision)throw Error('Missing or stale scene')
      paths=batch(cache,q,profile)
    }else throw Error('Unknown operation')
    console.log(JSON.stringify({profile,paths}))
  }catch(e){console.log(JSON.stringify({error:e.stack}))}
}
