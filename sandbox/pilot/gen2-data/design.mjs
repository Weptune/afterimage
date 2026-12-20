import assert from 'node:assert/strict'
import {random,digest,worlds,frames,fps,rates} from '../diverse/protocol.mjs'

export {worlds,frames,fps,rates,digest}
export const version='v2-data-1'
export const widths=[128,384,768,1792], seeds=[3181,6287,9011]
export const volumes=[240,1200,6000],diversities=[6,12,24]
export const panels=d=>d===24?[0]:[0,1,2,3]
export const groups=[
  ['gravity','bounce','mass','wind','drag','friction'],
  ['tether','magnus','quadraticDrag','driveTorque','rail','belt'],
  ['softWall','spinBrake','updraft','shear','fin','dryBrake'],
  ['crossSpring','alignment','floorJet','centrifugal','speedDragZ','fallBrake']
]
export const heldOut=['vortex','buoyancy','magnet','governor','bungee','speedLift']
export const ranges={
  gravity:[3.5,16],bounce:[.01,.99],mass:[.68,1.7],wind:[-3,3],drag:[.05,1.7],friction:[.01,.98],
  tether:[.1,3],magnus:[-.12,.12],quadraticDrag:[.01,.55],driveTorque:[-.25,.25],rail:[.2,14],belt:[-2.5,2.5],
  softWall:[1,20],spinBrake:[.001,.08],updraft:[-7,7],shear:[-7,7],fin:[.1,5],dryBrake:[.1,4],
  crossSpring:[-1.4,1.4],alignment:[-.15,.15],floorJet:[-5,5],centrifugal:[.05,1.6],speedDragZ:[.05,3],fallBrake:[.1,7],
  vortex:[-1.4,1.4],buoyancy:[1,17],magnet:[-8,8],governor:[1.7,6.4],bungee:[.5,18],speedLift:[-.38,.38]
}
assert.deepEqual(Object.keys(ranges),[...groups.flat(),...heldOut])
export const blockSize=worlds.base.length*24
export const slots=10
export const roster=(d,p)=>{
  assert(diversities.includes(d)&&panels(d).includes(p))
  return Array.from({length:d/6},(_,i)=>groups[(p+i)%4]).flat()
}
export function layout(split,index){
  const families=['pilot','test'].includes(split)?[...worlds.base,...worlds.novel]:worlds.base
  assert(['train','valid','pilot','test'].includes(split)&&Number.isSafeInteger(index)&&index>=0)
  const family=families[index%families.length]
  return {source:[version,split,family,Math.floor(index/families.length)].join('/'),family}
}
export const rng=key=>random(version+'/'+key)
function shuffle(list,r){
  for(let i=list.length-1;i>0;i--){
    const j=Math.floor(r()*(i+1))
    ;[list[i],list[j]]=[list[j],list[i]]
  }
  return list
}
// The first two indices select independent geometry and intervention streams.
// Neither intervention nor nominal state depends on roster or model width.
export function commands(source,slot,pass){
  const r=rng(source+'/push/'+slot+'/'+pass)
  const num=(lo,hi)=>Math.round(10000*(lo+(hi-lo)*r()))/10000
  const push=(x,y,z,frame=0)=>({frame,impulse:[x,y,z]})
  const second=()=>push(num(-1.7,1.5),num(0,.55),num(-1.6,1.6),4+Math.floor(6*r()))
  const plan=[push(num(3.6,5.6),num(.7,2.35),num(-1.2,1.2)),second()]
  // Same menu distribution in fitting and evaluation. Preserve five single
  // and three double impulses for the original metric implementation.
  const actions=Array.from({length:8},(_,i)=>{
    const a=push(num(2.25,5.95),i===4?num(1.75,2.8):num(.01,.48),num(-1.8,1.8))
    return i<5?[a]:[a,second()]
  })
  assert.equal(new Set([plan,...actions].map(digest)).size,9)
  return {plan,actions}
}

function pair(key,primary,context=null){
  const r=rng(key+'/strength')
  const [lo,hi]=ranges[primary]
  const values=[lo+.16*(hi-lo)*r(),hi-.16*(hi-lo)*r()]
  if(r()<.5)values.reverse()
  const common={}
  if(context){
    const [a,b]=ranges[context]
    common[context]=a+(b-a)*(r()<.5?.1+.25*r():.65+.25*r())
  }
  return {primary,context,settings:values.map(k=>({...common,[primary]:k}))}
}

export function trainCases(split,index,d,p){
  assert(['train','valid'].includes(split))
  const {family,source}=layout(split,index)
  const n=Math.floor(index/worlds.base.length)
  const shared=rng([split,family,Math.floor(n/24),'roster'].join('/'))
  const positions=shuffle(Array.from({length:24},(_,i)=>i),shared)
  const offsets=shuffle(Array.from({length:24},(_,i)=>i),shared)
  const available=roster(d,p)
  const cases=offsets.slice(0,slots).map((offset,i)=>{
    const full=(positions[n%24]+offset)%24
    const familyGroup=Math.floor(full/6), j=full%6
    const g=(familyGroup-p+4)%(d/6)
    const primary=available[6*g+j]
    // Distance three within a row is reserved for held-out combinations.
    const step=[1,2,4,5][(Math.floor(n/24)+i)%4]
    const context=i<8?null:available[6*g+(j+step)%6]
    return pair(source+'/'+i,primary,context)
  })
  return cases
}
export function testCases(split,index){
  assert(['pilot','test'].includes(split))
  const {source,family}=layout(split,index)
  const novel=worlds.novel.includes(family)
  const cases=[]
  function add(kind,primary,context=null){
    const cell=kind==='primitive'?(novel?'both':'new-law'):
      kind==='composition'?(novel?'new-world-composition':'composition'):(novel?'new-world':'familiar')
    cases.push({kind,cell,...pair(source+'/'+cases.length,primary,context)})
  }
  for(const law of groups.flat())add('control',law)
  for(const law of heldOut)add('primitive',law)
  for(const group of groups)for(let j=0;j<3;j++){
    const flip=rng(source+'/direction/'+group[j])()<.5
    add('composition',group[j+(flip?3:0)],group[j+(flip?0:3)])
  }
  return cases
}

export function matrix(){
  const jobs=[]
  for(const d of diversities)for(const p of panels(d)){
    for(const config of [{layouts:240,passes:1},{layouts:1200,passes:1},{layouts:6000,passes:1},
                          {layouts:240,passes:5},{layouts:240,passes:25}]){
      const {layouts,passes}=config
      for(const width of widths)for(const seed of seeds){
        jobs.push({width,seed,d,p,layouts,passes,bank:'d'+d+'p'+p,
          prefix:layouts*passes,uniqueClips:layouts*passes*slots*2,
          updates:12000,clipsPerUpdate:20,orderSeed:seed,test:'test'})
      }
    }
  }
  return {version,groups,heldOut,volumes,widths,seeds,blockSize,slots,jobs}
}
