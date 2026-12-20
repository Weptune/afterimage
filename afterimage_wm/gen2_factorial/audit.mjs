// Audit all materialized factorial rows independent of the training loop.
import {join} from 'node:path'
import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {load} from '../../sandbox/pilot/gen2-data/evaluate.mjs'
import {read,root} from '../../sandbox/pilot/gen2-data/build.mjs'
import {groups,heldOut,digest,trainCases,commands,layout} from '../../sandbox/pilot/gen2-data/design.mjs'
import {inventory} from '../../sandbox/pilot/gen2-data/inventory.mjs'

const doc='docs/evidence/afterimage-gen2-factorial'
const plan=read(join(doc,'plan.json'))
const shared=new Map(),sameLaw=new Map(),fixed=new Map(),slots=new Map()
const totals={}
let rows=0,comparisons=0
const manifest=inventory()
assert.deepEqual(plan.banks,[[24,0],[6,0],[6,1],[6,2],[6,3]])
for(const [d,p] of plan.banks)for(const split of ['train','valid']){
  const bank='d'+d+'p'+p
  const dir=join(root,split,bank)
  const meta=read(join(dir,'manifest.json'))
  const counts=totals[split+'/'+bank]={}
  for(let pass=0;pass<(split==='train'?5:1);pass++)for(let b=0;b<(split==='train'?2:1);b++){
    const key='b'+b+'-r'+pass
    const data=load(dir,meta.blocks[key],'examples/'+key+'.jsonl.gz')
    assert.equal(data.length,120)
    for(const [j,row] of data.entries()){
      const index=b*120+j
      const {source,family}=layout(split,index)
      assert.deepEqual([row.index,row.pass,row.source,row.family],[index,pass,source,family])
      assert.equal(row.geometry,digest(row.world.meshes))
      const ref=digest([row.world,row.pairs.map(x=>[x.plan,x.actions,x.states,x.reference])])
      const id=source+'/'+pass
      if(d===24)shared.set(id,ref)
      else assert.equal(shared.get(id),ref)
      const cases=trainCases(split,index,d,p)
      assert.equal(row.pairs.length,10)
      rows++
      for(const [slot,x] of row.pairs.entries()){
        const {primary,context,settings}=cases[slot]
        assert(!heldOut.includes(primary)&&!heldOut.includes(context))
        assert.deepEqual(x.spec,{primary,context})
        assert.deepEqual(x.twins.map(t=>t.params),settings)
        assert.equal(digest({plan:x.plan,actions:x.actions}),digest(commands(source,slot,pass)))
        const control=bank+'/'+source+'/'+slot
        const params=digest([settings,x.states])
        if(!pass){
          fixed.set(control,params)
          slots.set(control,new Set())
        }
        assert.equal(fixed.get(control),params)
        const seen=slots.get(control)
        seen.add(digest(x.plan))
        assert.equal(seen.size,pass+1)
        const lawId=id+'/'+slot+'/'+primary
        if(d===24)sameLaw.set(lawId,digest(x.twins))
        else if(sameLaw.has(lawId)){
          assert.equal(sameLaw.get(lawId),digest(x.twins))
          comparisons++
        }
        counts[primary]=(counts[primary]??0)+1
      }
    }
  }
  assert.deepEqual(Object.keys(counts).sort(),(d===24?groups.flat():[...groups[p]]).sort())
  assert.equal(new Set(Object.values(counts)).size,1)
  console.log(split,bank,'verified')
}
assert.equal(rows,6600)
assert.equal(comparisons,13200)
const result={rows,sharedContextRows:shared.size,identicalOverlappingPairs:comparisons,
  distinctGeometry:manifest.distinctGeometry,primaryCounts:totals}
writeFileSync(join(doc,'audit.json'),JSON.stringify(result,null,2)+'\n')
