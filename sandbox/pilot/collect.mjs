import {Worker,isMainThread,workerData} from 'node:worker_threads'
import {mkdirSync,writeFileSync} from 'node:fs'
import {fixture,snapshot} from './scenes.mjs'
import {planner} from '../src/planner.js'
import {simulate} from '../src/branches.js'
import {initPhysics} from '../src/physics.js'

const workers=4
if(isMainThread){
  mkdirSync('test-output/shots',{recursive:true})
  await Promise.all(Array.from({length:workers},(_,index)=>new Promise((ok,fail)=>{
    const w=new Worker(new URL(import.meta.url),{workerData:index})
    w.on('error',fail)
    w.on('exit',status=>status?fail(Error('Worker failed')):ok())
  })))
  console.log('Collected 192 layouts × 48 launches')
}else{
  await initPhysics()
  for(let i=workerData;i<192;i+=workers){
    const data=fixture(10000+i)
    const frozen=snapshot(data)
    const actions=planner(data.scene,data.goal,{...data.p,count:96})(0,[])
    const shots=actions.map(a=>{
      const {vel,hits,path}=simulate(frozen,a,2)
      const trajectory=[]
      for(let j=1;j<=8;j++){
        const offset=Math.round(j*30/4)*3
        trajectory.push(...path.slice(offset,offset+3))
      }
      return {vel,hit:hits.some(([i])=>i===1),avoid:hits.some(([i])=>i===2),trajectory}
    })
    writeFileSync('test-output/shots/'+i+'.json',JSON.stringify(shots))
  }
}
