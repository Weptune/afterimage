// Development requests on the bundled editor scenes. Not a held-out test.
import {readFileSync} from 'node:fs'
import {deserialize} from '../../src/document.js'
import {createView,make} from '../../src/world.js'
import {Simulation} from '../../src/runtime.js'
import {freeze,simulate,halton} from '../../src/branches.js'
import {compileScenario} from '../../src/scenario.js'
import {vocabulary} from '../../src/language.js'
import {automaticLimits} from '../../src/planner.js'

globalThis.ProgressEvent??=class extends Event{} // three.js file loader outside a browser
const load=async name=>deserialize(new File([readFileSync(new URL('../../examples/'+name,import.meta.url))],name))
const tight={min:4,max:16,heading:0,spread:40,down:0}
const specs=[
  {name:'slide / bumper, avoid obstacle',file:'Slide.afterimage',goal:'Hit the end bumper without touching obstacle 1',seconds:4},
  {name:'slide / ordered contacts',file:'Slide.afterimage',goal:'Hit obstacle 2 then hit the end bumper',seconds:4},
  {name:'slide / finish near bumper',file:'Slide.afterimage',goal:'Finish within 1 m of end bumper and hit obstacle 3',seconds:4},
  {name:'slide / moving ball',file:'Slide.afterimage',goal:'Hit Target without touching obstacle 1',seconds:3,target:true},
  {name:'slide / push ball',file:'Slide.afterimage',goal:'Move Target by at least 1 m and avoid obstacle 2',seconds:3,target:true},
  {name:'bank',file:'bank.afterimage',goal:'Hit Goal without touching Barrier',seconds:2,limits:{...tight,up:0}},
  {name:'relay',file:'relay.afterimage',goal:'Hit Goal via Relay',seconds:2,limits:{...tight,up:0}},
  {name:'window',file:'window.afterimage',goal:'Hit Goal without touching Barrier',seconds:2,limits:{...tight,up:9}}]

export async function* cases(repeats){
  for(const [k,spec] of specs.entries())for(let j=0;j<repeats;j++){
    const {scene:world,assets}=await load(spec.file)
    const actor=world.items.findIndex(o=>o.dynamic),ball=world.items[actor]
    ball.vel=[0,0,0]
    // The target starts clear of every obstacle.
    // Shift the starting ball a little so repeats are different problems.
    if(j){
      ball.pos[0]+=.3*(halton(10*k+j,2)-.5)
      ball.pos[2]+=.5*(halton(10*k+j,3)-.5)
      ball.pos[1]+=.2*halton(10*k+j,5)
    }
    if(spec.target)world.items.push(make('Ball',[.1+.5*halton(j+1,2),.65,.8*(halton(j+1,3)-.5)],
      {name:'Target',size:[.6,.6,.6],mass:.8,vel:[1.2*halton(j+1,5),0,.6*(halton(j+1,7)-.5)]}))
    const {goal}=compileScenario(spec.goal,{engine:'rapier',world,actor,lookup:vocabulary(world,assets)})
    const views=new Map(world.items.map(o=>[o.id,createView(o,assets)]))
    const sim=new Simulation(world,assets,views)
    const frozen=freeze(sim,world,goal.actor)
    frozen.goal=goal
    sim.free()
    const {seconds}=spec
    yield {name:spec.name,repeat:j,world,assets,goal,frozen,
      p:{seconds,...(spec.limits??automaticLimits(world,goal,seconds))},
      check:a=>simulate(frozen,{id:a.id,vel:a.vel},seconds)}
  }
}
