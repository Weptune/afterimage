import assert from 'node:assert/strict'
import {Arena,ball,plans,shortCount,hash,radius} from './physics.mjs'

// Spend both commands at once, including repeated headings and opposite impulses.
const singles=plans.slice(1,shortCount).flat()
export const compressed=singles.flatMap((a,i)=>singles.slice(i).filter(b=>a.tick===b.tick)
  .map(b=>[{tick:a.tick,impulse:a.impulse.map((v,k)=>v+b.impulse[k])}]))
assert.equal(compressed.length,63)

function random(id){
  let x=parseInt(hash('unfamiliar-v1/'+id).slice(0,8),16)
  return ()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296}
}

function sample(arena,mesh,rng){
  const x=9*rng()-4.5,z=9*rng()-4.5
  // Rays starting inside the vertical bounds also sample open space below roofs.
  const top=rng()<.8?mesh.position[1]*2*rng():11
  const y=arena.ground(x,z,top)
  if(y===null)return
  const a=rng()*2*Math.PI,c=Math.cos(a),s=Math.sin(a),r=1.55+1.75*rng()
  const u=x+r*c,v=z+r*s
  if(Math.max(Math.abs(u),Math.abs(v))>4.95)return
  const h=arena.ground(u,v,y+.7,1.6)
  if(h===null)return
  const start=[x,y+radius+.04,z],end=[u,h+radius+.52+.24*rng(),v]
  if(Math.abs(start[1]-end[1])<2*radius+.02||!arena.clear(start)||!arena.clear(end))return
  const speed=.85+rng()*.9
  return {y,twins:[1,-1].map(sign=>[ball(start),ball(end,[-s*speed*sign,0,c*speed*sign])])}
}

// Placement only for profiling. Never filter starts by the outcome of an action.
export function placements(arena,mesh,id,count){
  const rng=random(id),starts=[]
  for(let i=0;i<30000&&starts.length<count;i++){
    const pair=sample(arena,mesh,rng)
    if(pair)starts.push(...pair.twins)
  }
  assert(starts.length>=count,'Insufficient space for two moving balls on this mesh')
  return starts.slice(0,count)
}

export function enumerate(arena,bodies){
  return plans.map(plan=>arena.run(bodies,plan))
}
export const winners=row=>row.flatMap((t,i)=>t?[i]:[])
export const turns=i=>{
  const [a,b]=plans[i]
  return !!b&&Math.abs(a.impulse[0]*b.impulse[2]-a.impulse[2]*b.impulse[0])>1e-6
}

export function generate(mesh,id,count,Engine=Arena){
  const arena=new Engine(mesh),rng=random(id),pairs=[]
  const stats={draws:0,invalid:0,short:0,unreachable:0,shared:0}
  try{
    while(pairs.length<count&&stats.draws<30000){
      stats.draws++
      const pair=sample(arena,mesh,rng)
      if(!pair){stats.invalid++;continue}
      const {twins,y}=pair
      if(twins.some(b=>plans.slice(0,shortCount).some(p=>arena.run(b,p)))){
        stats.short++;continue
      }
      const rows=[]
      for(const b of twins){
        const row=Array(shortCount).fill(0).concat(plans.slice(shortCount).map(p=>arena.run(b,p)))
        if(!row.some(Boolean))break
        rows.push(row)
      }
      if(rows.length!==2){stats.unreachable++;continue}
      if(rows[0].some((t,i)=>t&&rows[1][i])){stats.shared++;continue}
      pairs.push({...pair,rows})
    }
    assert.equal(pairs.length,count,'Insufficient valid pairs on '+id+' '+JSON.stringify(stats))
    return {stats,pairs}
  }finally{arena.free()}
}
