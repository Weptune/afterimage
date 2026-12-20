import {run,dispose} from './adaptive-engine.mjs'
import {routeCase,families,checkRoute} from './routes.mjs'
import {sceneCase,methodOrder} from './scene-cases.mjs'
import {createView} from '../src/world.js'
import {serialize} from '../src/import.js'

const slot={}
function inspect(data,replay,rows){
  if(rows[0].score.pass)throw Error('Original already passes')
  const ticks=replay.score.pass?checkRoute(data,replay):[]
  return {ticks,vel:replay.vel}
}
globalThis.routeFile=async(f,i,aware=false)=>{
  const {scene,assets,p,prompt,seed}=aware?sceneCase(f,i):routeCase(f,i)
  return {text:await serialize(scene,assets),name:scene.name,p,prompt,seed}
}
globalThis.compareRoutes=async(index,pass,aware=false)=>{
  const records=[]
  for(let k=0;k<3;k++){
    const family=families[(k+index)%3]
    const data=aware?sceneCase(family,index):routeCase(family,index)
    const views=new Map(data.scene.items.map(o=>[o.id,createView(o,data.assets)]))
    const order=aware?methodOrder(index,pass):['geometry','hybrid']
    if(!aware&&(index+pass)%2)order.reverse()
    for(const method of order){
      records.push({family,seed:data.seed,pass,...await run(data,views,method,slot,inspect)})
    }
    dispose(views)
  }
  return records
}
