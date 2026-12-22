// Diagnostic counterfactuals on the earlier five requests only. Hold the
// 96 commands fixed, reverse target motion, re-observe probes and replay.
import assert from 'node:assert/strict'
import {initPhysics} from '../../src/physics.js'
import {scorePacket} from '../../src/guided-proposals.js'
import {bridge,open} from './native.mjs'
import {cache,evidence,read,write,digest,meshFor} from './panel.mjs'
import {descending} from './selection.mjs'

const input=read(new URL('selection-cases.json',cache))
const old=read(new URL('diversity-evaluation.json',evidence))
assert.equal(input.archive,old.audit.archive)
const rpc=bridge()
const rows=[]
try{
  await initPhysics()
  for(const op of ['load','loadMiss'])await rpc.request({op})
  const status=await rpc.request({op:'status'})
  for(const [name,key] of Object.entries(status.weights))assert.equal(old.meta.status.weights[name],key)
  const meshes=new Map()
  for(const {t,seed,prefix,bank,reply,winners,results} of input.cases){
    if(!meshes.has(t.id))meshes.set(t.id,await meshFor(t.id))
    const flip={...t,velocity:t.velocity.map(v=>-v)}
    const env=await open(flip,'rapier',null,meshes.get(t.id))
    const reversed=await env.run(env.adapter.probeActions(),true,true)
    const original=prefix.slice(-7)
    const packet=scorePacket(env.adapter,original,bank)
    const counter=scorePacket(env.adapter,reversed,bank)
    const score=async p=>(await rpc.request({op:'score',name:'miss-'+seed,packet:p})).scores
    assert.deepEqual(await score(packet),reply.scores)
    const masked=structuredClone(packet)
    for(const obs of masked.samples)for(const v of obs.delta)v.fill(0)
    const ablated=await score(masked)
    const opposite=await score(counter)
    const checks=await env.run(bank.actions)
    const kept=winners.filter(i=>checks[i].pass).length
    const targetShift=Math.hypot(...original[0].target.map((x,i)=>x-reversed[0].target[i]))
    const summary={key:t.key,seed,winning:winners.length,oppositeWinning:checks.filter(r=>r.pass).length,
      kept,changedLabels:checks.filter((r,i)=>r.pass!==results[i].pass).length,
      targetShift,originalContacts:original.filter(r=>r.tick).length,reversedContacts:reversed.filter(r=>r.tick).length,
      identicalPacket:digest(packet)===digest(counter),identicalScores:digest(reply.scores)===digest(opposite),
      sameWhenMotionMasked:digest(ablated)===digest(reply.scores),
      bestOriginalWinnerRankWhenReversed:Math.min(...winners.map(i=>descending(opposite).indexOf(i)+1))}
    console.log(t.key,seed,summary.identicalPacket,summary.identicalScores,summary.sameWhenMotionMasked,
      summary.winning,summary.kept,summary.oppositeWinning,summary.targetShift.toFixed(2))
    rows.push(summary)
  }
  assert.deepEqual(await rpc.request({op:'status'}),status)
  const result={archive:input.archive,rows}
  const dest=new URL('selection-probes.json',evidence)
  if(process.argv.includes('--check'))assert.deepEqual(result,read(dest))
  else write(dest,result)
}finally{rpc.close()}
