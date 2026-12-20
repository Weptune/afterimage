import {make,sample,createView} from '../src/world.js'
import {Simulation} from '../src/physics.js'
import {freeze} from '../src/branches.js'
import {automaticLimits} from '../src/planner.js'

// Deterministic, independently seeded layouts. Split by whole world, never by shot.
export function fixture(seed,hard=false){
  let state=seed
  function between(a,b){
    state=(Math.imul(state,1664525)+1013904223)>>>0
    return a+(b-a)*state/4294967296
  }
  for(let i=0;i<6;i++)between(0,1)
  const scene=sample('empty')
  scene.gravity=between(6,14)
  const d=between(4,12),r=between(.16,.56),angle=between(-Math.PI,Math.PI)
  const c=Math.cos(angle),s=Math.sin(angle),origin=[between(-5,5),0,between(-5,5)]
  const pos=(x,y,z)=>[origin[0]+c*x-s*z,y,origin[2]+s*x+c*z]
  const box=(name,x,y,z,size)=>make('Box',pos(x,y,z),{name,size,dynamic:false,rot:[0,-angle*180/Math.PI,0],bounce:between(.05,.6)})
  const h=between(.45,2.5),a=between(.3,.73),wallH=between(.35,3)
  scene.items=[
    make('Ball',pos(0,between(r+.04,3.2),0),{size:[2*r,2*r,2*r],bounce:between(.05,.85),friction:between(.1,.9)}),
    box('Goal',d,h/2+between(0,1.7),0,[between(.16,.7),h,between(.45,3.4)]),
    box('Barrier',d*a,wallH/2,between(-1.25,1.25),[between(.18,.6),wallH,between(.7,3.2)])
  ]
  if(hard){
    // Separate stress split. Narrow, elevated targets behind taller walls.
    const [,target,wall]=scene.items
    target.size=[.18,between(.3,.7),between(.25,.6)]
    target.pos=pos(d,between(1.5,3.5),0)
    wall.size=[.35,between(2.2,4.5),between(2.4,4)]
    wall.pos=pos(d*a,wall.size[1]/2,between(-.4,.4))
  }
  const goal={actor:0,rules:[{kind:'hit',target:1},{kind:'avoid',target:2}]}
  const p={...automaticLimits(scene,goal,2),seconds:2}
  return {scene,goal,p}
}

export function snapshot({scene,goal}){
  const views=new Map(scene.items.map(o=>[o.id,createView(o,new Map())]))
  const sim=new Simulation(scene,new Map(),views)
  const frozen=freeze(sim,scene,goal.actor)
  frozen.goal=goal
  sim.free()
  for(const group of views.values())group.traverse(m=>{m.geometry?.dispose();m.material?.dispose()})
  return frozen
}
