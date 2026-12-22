// Use the exact editor shortlist policy on independently labelled validation banks.
import {readFileSync} from 'node:fs'
import {cache,read} from './panel.mjs'
import {selectGuided} from '../../src/guided-proposals.js'
const scores=JSON.parse(readFileSync(0,'utf8'))
const rows=read(new URL('miss-validation.json',cache))
let solved=0,checks=0,first=0
for(const {key,packet,passed} of rows){
  const launches=packet.launches
  const actions=launches.map((_,id)=>({id,index:id}))
  const reply=scores?{version:1,verified:false,scores:scores[key]}:null
  const selected=selectGuided({launches,actions},5,reply)
  const win=selected.findIndex(a=>passed[a.index])
  solved+=Number(win>=0)
  first+=Number(win===0)
  checks+=win<0?5:win+1
}
console.log(JSON.stringify({requests:rows.length,solved,first,checks}))
