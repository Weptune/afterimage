import R from '@dimforge/rapier3d-compat'
export const init = () => R.init()

// Subset of the Track B Rapier worker for the flat disc scene. Only this simulator sees the intervention.
export function simulate(scene,action,effect,hz=120) {
  const world = new R.World({x:0,y:-scene.gravity,z:0})
  try {
    world.timestep=1/hz
    const floor=world.createRigidBody(R.RigidBodyDesc.fixed().setTranslation(0,-.05,0))
    world.createCollider(R.ColliderDesc.cuboid(30,.05,30).setFriction(scene.floor_friction).setRestitution(scene.floor_bounce),floor)
    const [disc]=scene.items.map(o=>{
      const [x,y,z]=o.size.map(v=>v/2)
      const desc=o.dynamic ? R.RigidBodyDesc.dynamic().setLinearDamping(o.drag).setAngularDamping(.08).setCcdEnabled(true) : R.RigidBodyDesc.fixed()
      const body=world.createRigidBody(desc.setTranslation(...o.pos))
      const shape=o.kind==='Cylinder'?R.ColliderDesc.cylinder(y,x):R.ColliderDesc.cuboid(x,y,z)
      if(o.dynamic) shape.setMass(o.mass)
      world.createCollider(shape.setFriction(o.friction).setRestitution(o.bounce),body)
      return body
    })
    disc.setLinvel({x:action[0],y:action[1],z:action[2]},true)
    const path=[]
    for(let tick=0;tick<=Math.round(scene.seconds*hz);tick++){
      const p=disc.translation()
      if (tick%(hz/30)===0) path.push([p.x,p.y,p.z].map(v=>Number(v.toFixed(4))))
      if(tick===Math.round(scene.seconds*hz)) break
      if(p.x>=1.1&&p.x<=3.5&&p.z>=.45&&p.z<=2.55&&effect){
        const v=disc.linvel()
        disc.setLinvel({x:v.x,y:v.y,z:v.z+effect/hz},true)
      }
      world.step()
    }
    return path
  } finally {world.free()}
}
