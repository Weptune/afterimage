import {readFileSync,writeFileSync} from 'node:fs'
import {fixture} from './scenes.mjs'
import {shotFrame} from '../src/shot-features.js'
const rows=[]
for(let i=0;i<192;i++){
  const {scene,goal}=fixture(10000+i)
  const {features,local}=shotFrame(scene,goal)
  for(const shot of JSON.parse(readFileSync('test-output/shots/'+i+'.json'))){
    const path=[]
    for(let j=0;j<24;j+=3)path.push(...local(shot.trajectory.slice(j,j+3)))
    rows.push([i,...features(shot.vel).input,+shot.hit,+shot.avoid,...path])
  }
}
writeFileSync('test-output/features.json',JSON.stringify(rows))
console.log(rows.length+' samples')
