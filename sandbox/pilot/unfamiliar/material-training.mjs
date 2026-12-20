// Synthetic demonstration clips only. No evaluation scenes or query outcomes.
import {Worker,isMainThread,workerData,parentPort} from 'node:worker_threads'
import {mkdirSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import R from '@dimforge/rapier3d-compat'
import {ball,root,hash} from './physics.mjs'
import {ChainWorld} from './chain-world.mjs'

const varied=process.argv.includes('--varied')
const output=new URL(varied?'material-context-v1/varied/':'material-context-v1/',root)
const width=69, counts=varied?{train:1152,validation:96}:{train:512,validation:48},perWorld=80
function rng(key){
  let seed=parseInt(hash((varied?'varied-terrain-v2/':'material-context-v1/')+key).slice(0,8),16)
  return ()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return (seed>>>0)/4294967296}
}
function terrain(rand,index){
  const mode=index%(varied?12:5),vertices=[],indices=[]
  const n=mode>=5?16+Math.floor(rand()*18):[3,5,8,12,16][Math.floor(rand()*5)]
  const tilt=(mode===0?0:mode===1?.015:.068)*rand()
  const theta=rand()*Math.PI*2,base=rand()*3-1,ax=Math.cos(theta),az=Math.sin(theta)
  const amp=rand()*.043,freq=.6+rand()*1.9,slope=.04+rand()*.19
  const steep=varied?.14+rand()*.42:0
  for(let i=0;i<=n;i++)for(let j=0;j<=n;j++){
    const x=i*9/n-4.5,z=j*9/n-4.5,a=x*ax+z*az,b=z*ax-x*az
    let y=base+tilt*a
    if(mode===2)y+=amp*Math.sin(b*freq)*Math.cos(a)
    if(mode===3)y+=slope*Math.max(0,b-.2)
    if(mode===4)y+=amp*(rand()-.5)
    if(mode===5)y+=steep*b
    if(mode===6)y+=steep*Math.max(0,b)
    if(mode===7)y+=steep*.37*Math.sin(freq*b+.3)*Math.cos(a*1.7)
    if(mode===8)y+=(b<0?-1:1)*(.4+steep*3)
    if(mode===9)y+=(rand()-.5)*.11
    if(mode===10)y+=steep*Math.abs(b+.2)
    if(mode===11)y+=.3*Math.sin(b*1.5)*Math.sin(a*1.5)
    vertices.push(x,y,z)
    const v=i*(n+1)+j,w=v+n+1
    if(i<n&&j<n)indices.push(v,v+1,w,w,v+1,w+1)
  }
  if(varied&&index%3===0){
    for(let j=0;j<5;j++){
      const x=rand()*5-2.5,z=rand()*5-2.5,angle=rand()*Math.PI
      const p=Math.cos(angle),q=Math.sin(angle),v=vertices.length/3
      vertices.push(x,base-1,z,x+p,base-1,z+q,x,base+1,z,x+p,base+1,z+q)
      indices.push(v,v+1,v+2,v+1,v+3,v+2)
    }
  }
  return {vertices:new Float32Array(vertices),indices:new Uint32Array(indices),position:[0,0,0],friction:.3,bounce:.28}
}

function generate(split,index,buf){
  const key=split+'/'+index
  const mesh=terrain(rng(key+'/mesh'),index)
  const w=new ChainWorld(mesh,120),rand=rng(key+'/poses'),material=rng(key+'/labels')
  let floor
  w.world.forEachCollider(c=>{floor=c})
  assert(floor)
  let count=0,attempts=0
  try{
    while(count<perWorld){
      assert(++attempts<perWorld*150)
      const a=rand()*2*Math.PI,dx=Math.cos(a),dz=Math.sin(a),x=rand()*3-1.5,z=rand()*3-1.5
      function center(s,t,h){
        const X=x+dx*s-dz*t,Z=z+dz*s+dx*t,y=w.ground(X,Z)
        if(y===null)return null
        const p=[X,y+h,Z]
        return w.clear(p)?p:null
      }
      const starts=[center(0,0,.20),center(1.12,.055,.20),center(.6,.83,.58)]
      if(starts.some(p=>!p)||Math.abs(starts[0][1]-starts[1][1])>.085)continue
      const track=count%2,mu=material(),e=material()
      floor.setFriction(track?mu:.3)
      floor.setRestitution(track?e:.28)
      const bodies=starts.map(p=>track?ball(p):{...ball(p),friction:mu,bounce:e})
      const impulse=[4.4*dx,0,4.4*dz]
      const offset=count*width
      buf.set([track,mu,e,...impulse,...starts.flat()],offset)
      let tick=0,frame=0
      w.simulate(bodies,[{tick:0,impulse}],108,false,positions=>{
        if(++tick%18===0)buf.set(positions.flat(),offset+15+9*frame++)
      })
      assert.equal(frame,6)
      count++
    }
  }finally{w.free()}
  return hash(mesh.vertices,mesh.indices)
}

if(isMainThread){
  mkdirSync(output,{recursive:true})
  const workers=5,manifest={width,perWorld,counts,version:1,splits:{}}
  const jobs=[]
  for(const [split,num] of Object.entries(counts)){
    manifest.splits[split]={geometry:Array(num)}
    for(let i=0;i<num;i++)jobs.push({split,i})
  }
  const data=Object.fromEntries(Object.entries(counts).map(([k,n])=>[k,new Float32Array(n*perWorld*width)]))
  let finished=0
  await Promise.all(Array.from({length:workers},(_,id)=>new Promise((resolve,reject)=>{
    const w=new Worker(new URL(import.meta.url),{workerData:jobs.filter((_,i)=>i%workers===id)})
    w.on('message',({split,i,buf,digest})=>{
      data[split].set(buf,i*perWorld*width)
      manifest.splits[split].geometry[i]=digest
      if(++finished%50===0)console.log(finished,'of',jobs.length,'worlds')
    })
    w.on('error',reject)
    w.on('exit',code=>code?reject(Error('worker exit '+code)):resolve())
  })))
  assert.equal(finished,jobs.length)
  assert.equal(new Set(Object.values(manifest.splits).flatMap(s=>s.geometry)).size,jobs.length)
  for(const [split,buf] of Object.entries(data)){
    manifest.splits[split].sha=hash(buf)
    writeFileSync(new URL(split+'.f32',output),buf)
  }
  writeFileSync(new URL('manifest.json',output),JSON.stringify(manifest))
  console.log('Generated',finished*perWorld,'clips')
}else{
  await R.init()
  for(const {split,i} of workerData){
    const buf=new Float32Array(perWorld*width)
    const digest=generate(split,i,buf)
    parentPort.postMessage({split,i,buf,digest},[buf.buffer])
  }
}
