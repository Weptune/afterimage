import assert from 'node:assert/strict'
import {parentPort, isMainThread} from 'node:worker_threads'
import {initPhysics} from '../../src/physics.js'
import {arena} from '../diverse/arenas.mjs'
import {audit} from '../diverse/metrics.mjs'
import {validatePaths,dist} from '../diverse/protocol.mjs'
import {layout,trainCases,testCases,commands,frames,fps,rates,digest} from './design.mjs'
import {program,simulate,field,probes} from './physics.mjs'

const endpoints=paths=>paths.map(path=>path.at(-1)[0])
const peak=(a,b)=>Math.max(...a.map((f,i)=>dist(f[0],b[i][0])))
function checkClip(clip,n){
  assert(clip.length===frames&&clip.every(frame=>frame.length===n&&frame.every(
    point=>point.length===3&&point.every(x=>Number.isFinite(x)&&Math.abs(x)<1e5))))
}
function runChecked(run,actions,n,hz=120){
  const paths=actions.map(a=>run(a,hz))
  validatePaths(paths,n)
  return paths
}

export async function generate({split,index,pass=0,d,p}){
  const {family,source}=layout(split,index)
  const a=await arena({family,source})
  const {world,geometry}=a
  const n=world.bodies.filter(b=>b.dynamic).length
  const training=['train','valid'].includes(split)
  const nominal=simulate(a,program(world,{}))
  const cases=training?trainCases(split,index,d,p):testCases(split,index)
  const pairs=cases.map(({primary,context,settings,cell,kind},slot)=>{
    const {plan,actions}=commands(source,slot,pass)
    const spec={primary,context,cell,kind}
    if(training){
      const states=probes(world,source,slot)
      const reference=nominal(plan)
      const twins=settings.map(params=>{
        const prog=program(world,params)
        const run=simulate(a,prog)
        const targets=states.map(args=>field(prog.effects,world.bodies[0].pos,...args))
        const trajectory=run(plan)
        return {params,trajectory,gravity:prog.gravity,properties:prog.properties,targets,
                ends:endpoints(runChecked(run,actions,n))}
      })
      for(const clip of [reference,...twins.map(t=>t.trajectory)])checkClip(clip,n)
      const demoGap=peak(twins[0].trajectory,twins[1].trajectory)
      const effectGap=Math.max(...twins[0].ends.map((pt,i)=>dist(pt,twins[1].ends[i])))
      return {spec,plan,actions,reference,states,twins,demoGap,effectGap}
    }
    const twins=settings.map(params=>{
      const prog=program(world,params,false)
      const run=simulate(a,prog)
      const trajectory=run(plan)
      checkClip(trajectory,n)
      const paths=rates.map(hz=>runChecked(run,actions,n,hz))
      return {trajectory,paths,plane:runChecked(simulate(a,prog,true),actions,n)}
    })
    const checks=audit(twins)
    const visible=twins.map(({trajectory})=>({world:digest(world),frames,fps,actions,calibration:{plan,trajectory}}))
    const inputs=visible.map(q=>({id:digest(q),...q}))
    if(checks.goal)assert.notEqual(inputs[0].id,inputs[1].id)
    return {spec,inputs,checks,truth:twins.map(t=>t.paths[0])}
  })
  return {index,source,family,geometry,world,pass,pairs}
}

if(!isMainThread){
  await initPhysics()
  parentPort.on('message',async job=>{
    try{parentPort.postMessage(await generate(job))}
    catch(e){parentPort.postMessage({error:e.stack,job})}
  })
}
