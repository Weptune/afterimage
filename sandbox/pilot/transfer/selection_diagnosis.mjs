// Retrospective replay of the selector variants on the archived 11 misses.
import assert from 'node:assert/strict'
import {cache,evidence,read,write} from './panel.mjs'
import {select,indices,strategies} from './selection.mjs'

const input=read(new URL('selection-cases.json',cache))
const old=read(new URL('diversity-evaluation.json',evidence))
assert.equal(input.archive,old.audit.archive)
const rows=input.cases.map(({t,seed,prefix,bank,reply,results,order,winners,chosen})=>{
  const details={}
  const choices=Object.fromEntries(strategies.map(m=>[m,indices(bank,select(t,prefix,bank,reply,m,details))]))
  assert.deepEqual(choices.command,chosen)
  assert.deepEqual(choices.score,order.slice(0,5))
  function candidate(i){
    const r=results[i]
    const separation=j=>Math.hypot(...r.path.slice(j,j+3).map((x,k)=>x-r.targetPath[j+k]))
    return {index:i,netRank:details.net[i],physicsRank:details.physics[i],fusedRank:details.fused[i],
      score:reply.scores[i],velocity:r.vel,pass:r.pass,surfaceTick:r.surface,hitTick:r.tick,
      endGap:separation(90),minimumSampledGap:Math.min(...Array.from({length:31},(_,j)=>separation(j*3))),
      targetTravel:Math.hypot(...r.target.map((x,k)=>x-t.target[k])),forecast:details.predicted[i]}
  }
  const win=winners.map(candidate)
  assert(win.every(x=>x.pass&&x.netRank>5))
  const attempts=chosen.map(candidate)
  assert(attempts.every(x=>!x.pass))
  const slots=Object.fromEntries(Object.entries(choices).map(([m,ids])=>[m,ids.map(i=>details.net[i])]))
  const rescued=strategies.filter(m=>choices[m].some(i=>results[i].pass))
  console.log(t.key,seed,win[0].netRank,'physics',win[0].physicsRank,'fused',win[0].fusedRank,rescued)
  return {key:t.key,seed,scene:old.scenes[t.key],slots,attempts,winners:win,rescued,
    lateBeyondCap:win[0].netRank>=43,observedContacts:prefix.filter(r=>r.tick).length}
})
const totals=Object.fromEntries(strategies.map(m=>[m,rows.filter(r=>r.rescued.includes(m)).length]))
const ranks=rows.map(r=>r.winners[0].netRank).sort((a,b)=>a-b)
const data={archive:input.archive,requests:new Set(rows.map(r=>r.key)).size,
  worlds:new Set(rows.map(r=>r.key.split('/')[0])).size,winners:rows.reduce((s,r)=>s+r.winners.length,0),
  medianRank:ranks[Math.floor(ranks.length/2)],beyondCap:rows.filter(r=>r.lateBeyondCap).length,totals,rows}
console.log(data.winners,data.medianRank,data.beyondCap,totals)
const dest=new URL('selection-diagnosis.json',evidence)
if(process.argv.includes('--check'))assert.deepEqual(data,read(dest))
else write(dest,data)
