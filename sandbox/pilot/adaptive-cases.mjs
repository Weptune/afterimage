import {fixture} from './scenes.mjs'
import {make} from '../src/world.js'
import {automaticLimits} from '../src/planner.js'
import {deserialize} from '../src/import.js'

export const families=['standard','hard','clutter','slide']
export async function makeCase(family,index,slide){
  // Fresh per-family seed bands outside the training, validation and earlier audit sets.
  const seed=30000+families.indexOf(family)*1000+index
  const {scene,goal}=fixture(seed,family==='hard')
  let seconds=2,assets=new Map()
  if(family==='clutter'){
    const [ball,target]=scene.items
    const [x,,z]=ball.pos
    const dx=target.pos[0]-x,dz=target.pos[2]-z,d=Math.hypot(dx,dz)
    const [c,s]=[dx/d,dz/d]
    for(let j=0;j<3;j++){
      const t=[.19,.47,.84][j],off=(j===1?-1:1)*(.45+.45*Math.sin(seed+j))
      const h=1.5+1.1*Math.cos(2*seed+j)
      scene.items.push(make('Box',[x+t*dx-s*off,h/2,z+t*dz+c*off],{
        name:'Panel '+j,size:[.16,h,.94],dynamic:false,rot:target.rot}))
    }
    seconds=3
  }else if(family==='slide'){
    const copy=await deserialize(new File([slide],'Slide.afterimage'))
    Object.assign(scene,copy.scene)
    assets=copy.assets
    const id=name=>scene.items.findIndex(o=>o.name===name)
    goal.actor=id('Ball')
    goal.rules[0].target=id('End_bumper')
    goal.rules[1].target=id('Obstacle_1')
    // Reuse the mesh asset. Vary launch, gravity, material and obstacle placements.
    scene.gravity=8+4*(.5+.5*Math.sin(seed*.91))
    const ball=scene.items[goal.actor]
    ball.pos[2]=.43*Math.cos(seed*2.1)
    ball.bounce=.12+.62*(.5+.5*Math.sin(seed*1.3))
    for(let j=1;j<=3;j++){
      const o=scene.items[id('Obstacle_'+j)]
      o.pos[2]=.62*Math.sin(seed*3.07+j*4)
      o.pos[0]+=.21*Math.cos(seed*2.4+j)
      o.rot[1]=25*Math.cos(seed+j)
    }
    seconds=4
  }
  scene.name=family+' '+seed
  return {scene,goal,assets,seed,p:{...automaticLimits(scene,goal,seconds),seconds,count:16}}
}
