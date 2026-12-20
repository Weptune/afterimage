import R from '@dimforge/rapier3d-compat'
import { plans as original,horizon,hz,root,observation,hash,Arena,CurrentArena } from '../physics.mjs'
import { configurePhysics,collider } from '../../../src/physics.js'

export const cache=new URL('delivery-v2/expanded/',root)
export const rates=[120,240,480]
export const ticks=[0,36,54,72]
// Preserve the original six vectors exactly, including trigonometric roundoff.
const headings=original.slice(1,7).map(([a])=>a.impulse)
const offsets=headings.map((_,i)=>{
  const angle=(2*i+1)*Math.PI/6
  return [2.5*Math.cos(angle),0,2.5*Math.sin(angle)]
})
const base=[...headings,...offsets,...headings.map(v=>v.map(x=>.6*x))]
export const isTurn=([a,b])=>!!b&&Math.abs(a.impulse[0]*b.impulse[2]-a.impulse[2]*b.impulse[0])>1e-6

function menu(impulses){
  const commands=ticks.flatMap(tick=>impulses.map(impulse=>({tick,impulse})))
  const actions=[[],...commands.map(c=>[c]),
    ...commands.flatMap(a=>commands.filter(b=>a.tick<b.tick).map(b=>[a,b]))]
  const simple=actions.flatMap((p,i)=>isTurn(p)?[]:[i])
  const merged=commands.flatMap((a,i)=>commands.slice(i).filter(b=>b.tick===a.tick)
    .map(b=>[{tick:a.tick,impulse:a.impulse.map((x,j)=>x+b.impulse[j])}]))
  const fingerprint=()=>hash(JSON.stringify({actions,merged,rates,hz,horizon,rapier:R.version()}),
    ...[configurePhysics,collider,Arena,CurrentArena].map(f=>f.toString().replaceAll('\r','')))
  return {actions,simple,merged,fingerprint}
}

// The two passes allow reuse of the initial pilot traces. Both passes run in
// fixed order even on a cold rebuild. Only the complete menu goes to rankers.
export const pilot=menu(base)
export const expanded=menu([...base,...headings.map(v=>v.map(x=>2*x))])
export const {actions,simple,merged,fingerprint}=expanded
const lookup=new Map(actions.map((p,i)=>[JSON.stringify(p),i]))
export const originalIndices=new Set(original.map(p=>lookup.get(JSON.stringify(p))))
export function reversed([a,b]){
  return lookup.get(JSON.stringify([{tick:a.tick,impulse:b.impulse},{tick:b.tick,impulse:a.impulse}]))
}
export function input(mesh,bodies,goal){
  const publicCase=observation(mesh,bodies,goal)
  publicCase.actions.plans=actions
  return publicCase
}
export const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])

