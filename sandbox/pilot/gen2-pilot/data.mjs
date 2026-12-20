import {initPhysics} from '../../src/physics.js'
import {worlds,laws,demo,digest} from '../diverse/protocol.mjs'
import {arena} from '../diverse/arenas.mjs'
import {experiment,values} from '../diverse/engine.mjs'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'

const plan=JSON.parse(readFileSync(new URL('../../../docs/evidence/afterimage-gen2-pilot/plan.json',import.meta.url)))
const dir=new URL('../../../runs/gen2-pilot-v1/',import.meta.url)
const seen=new Set()
await initPhysics()
for(const [split,count] of [['train',plan.trainInstancesPerFamily],['valid',plan.validationInstancesPerFamily]]){
  const lines=[]
  for(let i=0;i<count;i++)for(const family of worlds.base){
    const source='v2-pilot/'+split+'/'+family+'/'+i
    const a=await arena({source,family})
    assert(!seen.has(a.geometry))
    seen.add(a.geometry)
    const reference=experiment(a,'gravity',a.world.gravity)(demo,120)
    const clips=[]
    for(const law of laws.base)for(const k of values({source,law})){
      const trajectory=experiment(a,law,k)(demo,120)
      clips.push({trajectory,law,k})
    }
    lines.push(JSON.stringify({family,source,geometry:a.geometry,world:a.world,plan:demo,reference,clips}))
  }
  const data=lines.join('\n')+'\n'
  writeFileSync(new URL(split+'.jsonl',dir),data,{flag:'wx'})
  console.log(split,lines.length,'layouts',lines.length*12,'demos',digest(data))
}
