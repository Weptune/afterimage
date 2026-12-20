// Independent CPU references for out-of-domain probes. They never call the
// rigid-body runtime and are not available as live sandbox features.
import assert from 'node:assert/strict'
import {demo,actions,frames,fps,rates,random,validatePaths} from './protocol.mjs'

const cases={cable:'stiffness',membrane:'damping',fracture:'strain',ripples:'wave-speed'}
export const stressRoster=count=>Array.from({length:count},(_,seed)=>Object.entries(cases).map(([family,law])=>({
  split:'stress',special:true,source:'stress/'+family+'/'+seed,cell:family,family,law,seed
}))).flat()

export function runSpecial(spec){
  const {family,source}=spec,rng=random(source),fluid=family==='ripples'
  const nx=family==='cable'?9:fluid?7:5,nz=family==='cable'?1:nx
  const d=.35+.12*rng(),nodes=[],edges=[]
  const idx=(x,z)=>x+nx*z
  for(let z=0;z<nz;z++)for(let x=0;x<nx;x++){
    const wall=x===0||x===nx-1
    const pinned=!fluid&&wall&&(nz===1||z===0||z===nz-1)
    // The suspended sheet lies in the YZ plane, normal to a positive X hit.
    const u=(x-(nx-1)/2)*d,w=(z-(nz-1)/2)*d
    nodes.push({pos:fluid?[u,0,w]:[0,w,u],pinned})
    for(const [a,b] of fluid?[[1,0],[0,1]]:[[1,0],[0,1],[1,1],[-1,1]]){
      if(x+a>=0&&x+a<nx&&z+b<nz)edges.push([idx(x,z),idx(x+a,z+b),d*Math.hypot(a,b)])
    }
  }
  const center=Math.floor(nodes.length/2)
  const order=[center,...nodes.map((_,i)=>i).filter(i=>i!==center&&!nodes[i].pinned)]
  const bodies=order.map(i=>({pos:nodes[i].pos,vel:[0,0,0],mass:1,dynamic:true,node:i}))
  const world={bodies,meshType:fluid?'height-grid':'elastic-network',nodes,edges,gravity:0,floor:false}
  const ks={cable:[40,350],membrane:[.1,4],fracture:[.12,.95],ripples:[.66,1.65]}[family]
  function run(k,plan,hz,decouple=false){
    const p=nodes.map(o=>[...o.pos]),v=nodes.map(()=>[0,0,0]),f=nodes.map(()=>[0,0,0])
    const dt=1/hz,broken=new Set(),path=[]
    const stiffness=family==='cable'?k:130,damping=family==='membrane'?k:.35
    for(let t=0;t<frames;t++){
      for(const a of plan)if(a.frame===t){
        if(fluid){
          // A paddle moves volume between adjacent cells. Zero spatial mean
          // keeps total water height constant at the reflecting boundaries.
          const [x,y,z]=a.impulse
          v[center][1]+=(x+y)*.32
          v[center+1][1]-=x*.32
          v[center-1][1]-=y*.32
          v[center+nx][1]+=z*.32
          v[center-nx][1]-=z*.32
        }else for(let j=0;j<3;j++)v[center][j]+=a.impulse[j]
      }
      for(let step=0;step<hz/fps;step++){
        for(const row of f)row.fill(0)
        if(!decouple)for(let e=0;e<edges.length;e++){
          if(broken.has(e))continue
          const [a,b,l]=edges[e]
          if(fluid){
            const delta=k*k*(p[b][1]-p[a][1])/(l*l)
            f[a][1]+=delta;f[b][1]-=delta
          }else{
            const len=Math.max(1e-8,Math.hypot(p[b][0]-p[a][0],p[b][1]-p[a][1],p[b][2]-p[a][2]))
            if(family==='fracture'&&len>l*(1+k)){broken.add(e);continue}
            for(let j=0;j<3;j++){
              const force=stiffness*(len-l)*(p[b][j]-p[a][j])/len
              f[a][j]+=force;f[b][j]-=force
            }
          }
        }
        for(const i of order)for(let j=0;j<3;j++){
          v[i][j]+=dt*(f[i][j]-damping*v[i][j])
          p[i][j]+=dt*v[i][j]
        }
      }
      if(fluid)assert(Math.abs(p.reduce((s,a)=>s+a[1],0))<1e-9,'Wave volume drift')
      path.push(order.map(i=>[...p[i]]))
    }
    return {path,broken:broken.size}
  }
  const twins=ks.map(k=>{
    const clip=run(k,demo,120)
    const paths=rates.map(hz=>actions.map(a=>run(k,a,hz).path))
    const plane=actions.map(a=>run(k,a,120,true).path)
    for(const r of [...paths,plane])validatePaths(r,order.length)
    return {trajectory:clip.path,paths,plane,broken:clip.broken}
  })
  if(family==='fracture')assert(twins[0].broken>twins[1].broken,'No change in fracture count')
  return {world,twins}
}
