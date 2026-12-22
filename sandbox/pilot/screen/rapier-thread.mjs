// The editor's worker protocol for a few launches, on a Node thread.
import {parentPort} from 'node:worker_threads'
import R from '@dimforge/rapier3d-compat'
import {simulate,sameOutcome} from '../../src/branches.js'

const ready=R.init()
let frozen,seconds
parentPort.on('message',async q=>{
  await ready
  if(q.frozen)({frozen,seconds}=q)
  if(q.replay)return parentPort.postMessage(sameOutcome(q.replay,simulate(frozen,q.replay,seconds,true)))
  const rows=[]
  for(const a of q.actions){
    rows.push(simulate(frozen,a,seconds))
    if(a.id&&rows.at(-1).score.pass)break
  }
  parentPort.postMessage(rows)
})
