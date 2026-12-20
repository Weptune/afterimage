import {readFileSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {dataset,out} from './load.mjs'
import {actions} from './protocol.mjs'
const cases=[]
const round=(k,v)=>typeof v==='number'?Math.round(v*10000)/10000:v
for(const split of ['test','stress']){
  const {rows,inputs}=dataset(split)
  for(const {spec,truth,checks,ids} of rows){
    const start=inputs.get(ids[0]).world.bodies.find(b=>b.dynamic).pos
    const clips=ids.map(id=>inputs.get(id).calibration.trajectory.map(frame=>frame[0]))
    const paths=truth.map(side=>side.map(rollout=>rollout.map(frame=>frame[0])))
    cases.push({...spec,start,paths,checks,clips})
  }
}
const report=JSON.parse(readFileSync(join(out,'test','report.json')))
const html=readFileSync(new URL('review.html',import.meta.url),'utf8')
const data=JSON.stringify({cases,actions,report},round).replaceAll('<','\\u003c')
writeFileSync(join(out,'review.html'),html.replace('/*DATA*/',()=>data))
console.log('Review:',join(out,'review.html'))
