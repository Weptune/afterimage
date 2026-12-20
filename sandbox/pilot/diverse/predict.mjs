// Only reads worlds and forward inputs. Uses a nominal engine, optionally
// matching the clip against twelve fixed hypotheses from the base family.
import {writeFileSync} from 'node:fs'
import {publicInputs} from './load.mjs'
import {initPhysics} from '../../src/physics.js'
import {emptySystems} from '../../src/systems.js'
import {make} from '../../src/world.js'
import {pack} from './arenas.mjs'
import {experiment} from './engine.mjs'
import {dist} from './protocol.mjs'
import {baseline} from './metrics.mjs'

function restore(world){
  const assets=new Map(Object.entries(world.meshes).map(([key,a])=>[key,{
    size:a.size,vertices:Float32Array.from(a.vertices),indices:Uint32Array.from(a.indices)
  }]))
  const items=world.bodies.map((o,i)=>make(o.kind,o.pos,{...o,id:o.asset?'ground':String(i),color:o.asset?null:'#cccccc'}))
  return pack({name:'Predict',items,systems:world.systems??emptySystems(),gravity:world.gravity,floor:world.floor},assets)
}

const grid=[['gravity',4,15],['bounce',.05,.95],['mass',.75,1.6],['wind',-2.7,2.7],['drag',.15,1.6],['friction',.07,.92]]
const [dir,method,dest]=process.argv.slice(2)
if(!dir||!dest)throw Error('Usage: node pilot/diverse/predict.mjs publicDirectory method predictions.jsonl')
const inputs=publicInputs(dir)
await initPhysics()
const cache=new Map()
function forward(q){
  if(!['nominal','match'].includes(method))return baseline(q,method)
  if(!q.world.meshes)throw Error('Rigid baseline cannot simulate non-rigid cases')
  if(!cache.has(q.world)){
    const scene=restore(q.world)
    const hypotheses=[['gravity',9.81]]
    if(method==='match')for(const [law,a,b] of grid)hypotheses.push([law,a],[law,b])
    cache.set(q.world,hypotheses.map(([law,k])=>{
      const run=experiment(scene,law,k)
      return {run,clip:run(q.calibration.plan,120)}
    }))
  }
  let best,loss=Infinity
  for(const h of cache.get(q.world)){
    const error=h.clip.reduce((s,f,t)=>s+dist(f[0],q.calibration.trajectory[t][0]),0)
    if(error<loss){loss=error;best=h}
  }
  return best.paths??=q.actions.map(a=>best.run(a,120))
}
const rows=[]
for(const [id,q] of inputs)rows.push(JSON.stringify({id,paths:forward(q)}))
writeFileSync(dest,rows.join('\n')+'\n')
console.log(rows.length,'requests,',method,'→',dest)
