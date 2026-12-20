import {routeCase} from './routes.mjs'

// Keep the published 200–327 layouts unchanged. Indices 500–563 form a
// separate stress panel. No search sees the seed, witness or gate metadata.
export function sceneCase(family,index){
  const data=routeCase(family,index)
  delete data.witness
  data.panel=index<500?'original':'stress'
  if(index<500)return data
  let state=(data.seed^0x5afc84e3)>>>0
  const uniform=(a,b)=>{
    state=(Math.imul(state,1664525)+1013904223)>>>0
    return a+(b-a)*state/4294967296
  }
  for(let j=0;j<7;j++)uniform(0,1)
  const [actor,goal,obstacle,extra]=data.scene.items
  const r=actor.size[0]/2,d=goal.pos[0]-actor.pos[0]
  if(family==='relay'){
    const s=r*uniform(.65,1.4)
    obstacle.size=[2*s,2*s,2*s]
    obstacle.pos[1]=s+.001
    obstacle.mass=uniform(.6,1.6)
    obstacle.bounce=uniform(.55,.95)
    obstacle.friction=uniform(.05,.6)
  }else if(family==='bank'){
    extra.rot[1]=uniform(-4,4)
    extra.bounce=uniform(.42,.93)
    extra.friction=uniform(.05,.55)
    // Maintain complete occlusion of the straight shot cone.
    const half=(goal.size[2]/2+r)*(obstacle.pos[0]-actor.pos[0])/(d-.09-r)-r
    obstacle.size[2]=Math.max(obstacle.size[2],2*(half+.02))
  }else{
    const x=d*uniform(-.16,.16),dy=uniform(-.25,.25)
    obstacle.pos[0]=extra.pos[0]=x
    obstacle.pos[1]+=dy/2
    obstacle.size[1]+=dy
    extra.pos[1]+=dy/2
    extra.size[1]-=dy
    data.gate={lo:data.gate.lo+dy,hi:data.gate.hi+dy,x}
    goal.pos[1]+=uniform(-.3,.3)
  }
  return data
}

export const methods=['geometry','hybrid','scene','sceneHybrid']
export function methodOrder(index,pass){
  const order=[0,1,3,2].map(k=>methods[(index+k)%4])
  return pass?order.reverse():order
}
