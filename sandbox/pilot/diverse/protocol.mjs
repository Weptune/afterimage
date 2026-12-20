import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'

export const version='diverse-v1'
export const digest=x=>createHash('sha256').update(typeof x==='string'?x:JSON.stringify(x)).digest('hex')
export function random(seed){
  let state=parseInt(digest(version+'/'+seed).slice(0,8),16)||1
  return ()=>{state^=state<<13;state^=state>>>17;state^=state<<5;return (state>>>0)/4294967296}
}
export const rates=[120,240,480], frames=18, fps=12
export const worlds={
  base:['chute','slalom','relay','spinner','traffic'],
  dev:['seesaw','fork'],
  novel:['gate','cradle','pallet','interceptor','bridge']
}
export const laws={
  base:['gravity','bounce','mass','wind','drag','friction'],
  dev:['tether','thrust'],
  novel:['vortex','buoyancy','magnet','governor']
}
// Calibration is deliberately outside the query menu. Times refer to the start
// of a sample interval, before any forces or collisions in that interval.
const plan=(a,b)=>[{frame:0,impulse:a},...(b?[{frame:6,impulse:b}]:[])]
export const demo=plan([4.5,1.6,.35],[.6,0,-.6])
export const actions=[
  plan([2.5,0,0]),plan([4,0,-1.25]),plan([4,0,1.25]),plan([5.5,0,0]),
  plan([5.5,2.5,0]),plan([4,0,0],[-1.5,0,0]),
  plan([4,0,0],[1,0,1.5]),plan([4,0,0],[1,0,-1.5])
]
export const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])
export function roster(split,count=1){
  assert(['reference','dev','test'].includes(split)&&Number.isInteger(count)&&count>0)
  const extra=split==='reference'?[]:[split==='dev'?'dev':'novel']
  const out=[]
  for(let seed=0;seed<count;seed++){
    for(const w of ['base',...extra])for(const l of ['base',...extra]){
      const cell=w==='base'?l==='base'?'familiar':'new-law':l==='base'?'new-world':'both'
      for(const family of worlds[w])for(const law of laws[l]){
        out.push({split,cell,family,law,seed,source:[split,family,seed].join('/')})
      }
    }
  }
  return out
}
// Only the physical inputs below are passed to a predictor. No source names,
// material overrides, simulator handles, seeds, twin IDs or objectives.
export function observe(world,trajectory){
  return {world,frames,fps,actions,calibration:{plan:demo,trajectory}}
}
export function validatePaths(paths,n){
  assert(Array.isArray(paths)&&paths.length===actions.length,'Expected one forecast per action')
  for(const path of paths){
    assert(Array.isArray(path)&&path.length===frames,'Bad rollout length')
    for(const frame of path){
      assert(Array.isArray(frame)&&frame.length===n,'Missing moving bodies')
      for(const p of frame)assert(Array.isArray(p)&&p.length===3&&p.every(v=>Number.isFinite(v)&&Math.abs(v)<1e5),'Invalid position')
    }
  }
}
