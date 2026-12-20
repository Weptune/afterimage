// Validate shortlists without reading task success labels or solver traces.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import {sources,CurrentArena,hz} from './physics.mjs'
import {startsFor} from './delivery-v2/dataset.mjs'
import {actions,rates,dist} from './delivery-v2/actions.mjs'
import {validate} from './delivery-v2/evaluate.mjs'
const base=new URL('../../../',import.meta.url)
await R.init()
const starts={}
for(const source of sources)starts[source.id]=await startsFor(source)
const results={}
for(const arm of ['baseline','momentum','response']){
  results[arm]={}
  for(const split of ['dev','test']){
    const saved=JSON.parse(readFileSync(new URL('runs/mesh-response-v1/'+arm+'-'+split+'-rank.json',base)))
    const rows=[]
    for(const {id,j,center,top64} of saved){
      assert.equal(sources.find(s=>s.id===id).split,split)
      validate(top64)
      const {mesh,bodies}=starts[id][j]
      const arenas=rates.map(rate=>new CurrentArena(mesh,undefined,rate/hz))
      try{
        let win=null
        for(const [index,k] of top64.entries()){
          const miss=arenas.map(a=>dist(a.run(bodies,actions[k],true).end,center))
          if(miss.every(d=>d<=.14)){
            win={rank:index+1,plan:k,miss}
            break
          }
        }
        rows.push({id,j,win})
      }finally{arenas.forEach(a=>a.free())}
    }
    const counts=[1,7,16,64].map(k=>rows.filter(r=>r.win&&r.win.rank<=k).length)
    const differences=rows.filter((r,i)=>(r.win?.rank??65)!==Math.min(65,saved[i].first)).length
    results[arm][split]={counts,differences,rows}
    console.log(arm,split,counts,'rank mismatches',differences)
  }
}
writeFileSync(new URL('docs/evidence/afterimage-mesh-response/replay.json',base),
              JSON.stringify({rates,results},null,2)+'\n')

