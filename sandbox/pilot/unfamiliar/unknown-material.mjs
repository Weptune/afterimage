// Matched worlds. The ranking process gets no coefficient labels or query outcomes.
import {mkdirSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import {ball,root,hash} from './physics.mjs'
import {load} from './fresh-data.mjs'
import {ChainWorld} from './chain-world.mjs'
import {dist} from './delivery-v2/actions.mjs'

await R.init()
const confirm=process.argv.includes('--context-confirm')
const fresh=confirm||process.argv.includes('--context-holdout')
const dir=new URL(confirm?'material-context-v1/confirm/':fresh?'material-context-v1/holdout/':'unknown-material-v1/',root)
mkdirSync(dir,{recursive:true})
const save=(path,obj)=>writeFileSync(new URL(path,dir),JSON.stringify(obj)+'\n')
const imported=fresh?[]:['apartment','area-lights-room','car-showroom','terrain','vr-gallery','snowfield','village','virtual-city']
const generated=confirm?['tiling','crater','ramparts','valley-floor','tumble','rise','ledges','mound']:
  fresh?['dome','seam','ripple','saddle','terrace','bowl','fold','islets']:['bank','wedge','channel','ridge']
const rates=[120,240,480]
function makeMesh(name){
  // New continuous height fields with different support slopes and boundaries.
  const vertices=[],indices=[]
  const height=(x,z)=>({
    bank:.30*Math.max(0,Math.abs(z)-1.6)+.014*x,
    wedge:.24*Math.max(0,x-1.5)+.025*z,
    channel:.13*Math.max(0,Math.abs(x)-.8)+.018*Math.sin(z*1.5),
    ridge:.17*Math.max(0,1.8-Math.abs(z))+.02*x,
    dome:.28*Math.exp(-.26*(x*x+z*z)),
    seam:.08*Math.abs(z-.5*x)-.03*z,
    ripple:.018*Math.sin(2.6*Math.hypot(x,z)),
    saddle:.021*x*z,
    terrace:.08*Math.floor((z+.25*x)/1.8),
    bowl:.019*(x*x+z*z),
    fold:.14*Math.max(0,Math.abs(x+.2*z)-1)+.09*Math.max(0,z),
    islets:.08*Math.cos(1.7*x+.35*z)*Math.sin(.44*x-1.5*z),
    tiling:.048*Math.floor(Math.cos(1.7*x)+Math.sin(z)),
    crater:.12*Math.tanh(2*Math.hypot(x,z)-3),
    ramparts:.14*Math.max(Math.abs(x)-1.8,Math.abs(z)-1.6,0),
    'valley-floor':.18*Math.abs(z-.45*Math.sin(1.8*x)),
    tumble:.054*Math.cos(2*x-1.7*z)+.027*Math.cos(x+4*z),
    rise:.15*Math.atan(x+.53*z)+.02*z,
    ledges:.55*Math.floor((x+z*.3)/2.5),
    mound:.4*Math.exp(-.24*((x+1)**2+1.7*z*z))+.05*Math.sin(z)
  })[name]
  const n=32
  for(let i=0;i<=n;i++)for(let j=0;j<=n;j++){
    const x=i/4-4,z=j/4-4
    vertices.push(x,height(x,z),z)
    const a=i*(n+1)+j,b=a+n+1
    if(i<n&&j<n)indices.push(a,a+1,b,b,a+1,b+1)
  }
  const mesh={position:[0,0,0],friction:.3,bounce:.28,vertices:new Float32Array(vertices),indices:new Uint32Array(indices)}
  for(const k of ['vertices','indices'])writeFileSync(new URL(name+'.'+k,dir),mesh[k])
  return mesh
}
function rng(id){
  let seed=parseInt(hash('unknown-material-v1/'+id).slice(0,8),16)
  return ()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return (seed>>>0)/4294967296}
}
function layout(mesh,name){
  // Select solely by geometry, before sampling the four material combinations.
  const w=new ChainWorld(mesh,120),rand=rng('geometry/'+name)
  try{
    function find(demo,exclude=[]){
      for(let k=0;k<8000;k++){
        const x=rand()*6-3,z=rand()*6-3,a=rand()*Math.PI*2
        const d=[Math.cos(a),0,Math.sin(a)],right=[-d[2],0,d[0]]
        function point(s,t,h){
          const X=x+d[0]*s+right[0]*t,Z=z+d[2]*s+right[2]*t
          const y=w.ground(X,Z)
          if(y===null)return null
          const p=[X,y+h,Z]
          return w.clear(p)?p:null
        }
        const pos=demo?[point(0,0,.20),point(1.12,.055,.20),point(.6,.83,.58)]:
            [point(0,0,.21),point(1.93,0,.20),point(1.08,0,.20)]
        if(pos.some(p=>!p||exclude.some(q=>dist(p,q)<.44)))continue
        if(Math.abs(pos[0][1]-pos[1][1])>.085||(!demo&&Math.abs(pos[0][1]-pos[2][1])>.065))continue
        if(!demo&&!point(2.58,0,.21))continue
        return {pos,d,right}
      }
      throw Error('No clear area in '+name)
    }
    const demo=find(true),query=find(false,demo.pos)
    const impulse=(u,s,t)=>u.d.map((x,i)=>s*x+t*u.right[i])
    const menu=[]
    for(const v of [3.5,4.5,5.5,6.5,7.5,8.5])for(const side of [-.085,0,.085])
      menu.push([{tick:0,impulse:impulse(query,v,side*v/5)}])
    return {demo:demo.pos,demoAction:[{tick:0,impulse:impulse(demo,4.4,0)}],
      query:query.pos,menu,goal:query.pos[1].map((x,i)=>x+.65*query.d[i])}
  }finally{w.free()}
}
function conditions(name){
  const rand=rng('private/'+name)
  const levels=()=>[.025+.45*rand(),.525+.45*rand()]
  const mu=fresh?levels():[.045+rand()*.20,.57+rand()*.345]
  const e=fresh?levels():[.07+rand()*.19,.58+rand()*.34]
  const all=mu.flatMap(f=>e.map(b=>[f,b]))
  for(let i=3;i>0;i--){
    const j=Math.floor(rand()*(i+1))
    ;[all[i],all[j]]=[all[j],all[i]]
  }
  return all
}
function record(mesh,track,pair,world){
  const [friction,bounce]=pair
  const actual=track==='surface'?{...mesh,friction,bounce}:mesh
  const bodies=pos=>pos.map(p=>track==='sphere'?{...ball(p),friction,bounce}:ball(p))
  const sims=rates.map(rate=>new ChainWorld(actual,rate))
  try{
    const frames=[]
    let t=0
    const demo=sims[0].simulate(bodies(world.demo),world.demoAction,108,false,points=>{
      if(++t%18===0)frames.push(points)
    })
    assert.equal(frames.length,6)
    const outcomes=world.menu.map(action=>sims.map(sim=>{
      const {end,path,ticks}=sim.simulate(bodies(world.query),action)
      return {end,path,ticks}
    }))
    return {frames,truth:{pair,demoHit:demo.path.length===2,outcomes}}
  }finally{for(const sim of sims)sim.free()}
}
const scenes=[],labels=[]
for(const name of [...generated,...imported]){
  const custom=generated.includes(name),mesh=custom?makeMesh(name):load(name).mesh
  const world=layout(mesh,name)
  const scene={name,custom,geometry:hash(mesh.vertices,mesh.indices,JSON.stringify(mesh.position)),...world,clips:{}}
  const answers={name}
  for(const track of ['sphere','surface']){
    const episodes=conditions(name+'/'+track).map(pair=>record(mesh,track,pair,world))
    scene.clips[track]=episodes.map(q=>q.frames)
    answers[track]=episodes.map(q=>q.truth)
    assert.equal(new Set(scene.clips[track].map(x=>JSON.stringify(x))).size,4)
  }
  scenes.push(scene);labels.push(answers)
  console.log(name,'generated',answers.sphere.filter(x=>x.demoHit).length,answers.surface.filter(x=>x.demoHit).length)
}
const input={version:1,rates,scenes}
save('observations.json',input)
save('private.json',{inputHash:hash(JSON.stringify(input)+'\n'),labels})
console.log('Completed',scenes.length,'worlds',labels.length*8,'episodes')

