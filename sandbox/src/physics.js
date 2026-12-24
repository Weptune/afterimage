import R from '@dimforge/rapier3d-compat'

export const initPhysics = () => R.init()
export const rad = Math.PI / 180
export const xyz = v => [v.x,v.y,v.z]
export const v3 = ([x,y,z]) => ({x,y,z})

// Rapier 0.12 small-step solver. Keep eight constraint passes per outer tick.
// A millimetre of tolerated sink is large compared with gravity's displacement
// during a microstep. It delayed the onset of sliding friction at finer rates.
export function configurePhysics(world,hz=120){
  const p=world.integrationParameters
  world.timestep=1/hz
  p.numSolverIterations=2
  p.numInternalPgsIterations=4
  p.allowedLinearError=0
  p.predictionDistance=.0001
}

export function collider(item, asset) {
  const [w,h,d] = item.size
  if (asset) {
    const pts = asset.vertices.slice()
    for (let i=0;i<pts.length;i++) pts[i] *= item.size[i%3]/asset.size[i%3]
    if (item.dynamic) {
      const hull = R.ColliderDesc.convexHull(pts)
      if (!hull) throw Error('This mesh needs a closed volume to move. Use a box collider or keep it fixed.')
      return hull
    }
    return R.ColliderDesc.trimesh(pts,asset.indices.slice())
  }
  switch (item.kind) {
    case 'Ball': return R.ColliderDesc.ball(w/2)
    case 'Cylinder': return R.ColliderDesc.cylinder(h/2,w/2)
    case 'Cone': return R.ColliderDesc.cone(h/2,w/2)
    case 'Ramp': {
      const corners=[]
      for (const z of [-d/2,d/2]) corners.push(-w/2,-h/2,z,-w/2,h/2,z,w/2,-h/2,z)
      return R.ColliderDesc.convexHull(new Float32Array(corners))
    }
    default: return R.ColliderDesc.cuboid(w/2,h/2,d/2)
  }
}

export class Simulation {
  constructor(scene, assets, views) {
    this.world = new R.World({x:0,y:-scene.gravity,z:0})
    configurePhysics(this.world)
    this.bodies=new Map()
    this.floorCollider=null
    this.frames=[]
    this.offset=0
    this.cursor=0
    // Limit playback history to 30 seconds and about 64 MiB of body data.
    this.capacity=Math.min(1801,Math.floor(64*1024**2/(52*Math.max(1,scene.items.length))))
    try {
      if(scene.floor) this.floorCollider=this.world.createCollider(R.ColliderDesc.cuboid(500,.10,500).setTranslation(0,-.10,0).setFriction(.65))
      for(const item of scene.items){
        const view=views.get(item.id)
        const desc=item.dynamic ? R.RigidBodyDesc.dynamic() : R.RigidBodyDesc.fixed()
        desc.setTranslation(...item.pos).setRotation(view.quaternion)
        if(item.dynamic) desc.setCcdEnabled(true).setLinvel(...item.vel).setAngularDamping(.08)
        const body=this.world.createRigidBody(desc)
        const shape=collider(item,item.box ? null : assets.get(item.asset))
        this.world.createCollider(shape.setMass(item.mass).setFriction(item.friction).setRestitution(item.bounce),body)
        this.bodies.set(item.id,body)
      }
      this.record()
    } catch (e) {this.free();throw e}
  }
  record() {
    const data=new Float32Array(13*this.bodies.size)
    let i=0
    for(const b of this.bodies.values()){
      const q=b.rotation()
      data.set([...xyz(b.translation()),q.x,q.y,q.z,q.w,...xyz(b.linvel()),...xyz(b.angvel())],i)
      i+=13
    }
    this.frames.push(data)
    if(this.frames.length>this.capacity){this.frames.shift();this.offset++}
    this.cursor=this.frames.length-1
  }
  seek(n) {
    this.cursor=n
    const sample=this.frames[n]
    let i=0
    for(const b of this.bodies.values()){
      if(b.isDynamic()){
        b.setTranslation(v3(sample.subarray(i,i+3)),true)
        b.setRotation({x:sample[i+3],y:sample[i+4],z:sample[i+5],w:sample[i+6]},true)
        b.setLinvel(v3(sample.subarray(i+7,i+10)),true)
        b.setAngvel(v3(sample.subarray(i+10,i+13)),true)
      }
      i+=13
    }
  }
  step(grab) {
    this.frames.length=this.cursor+1
    for(let k=0;k<2;k++){
      if(grab) {
        const b=this.bodies.get(grab.id), p=b.translation()
        const v=grab.target.clone().sub(p).multiplyScalar(16).clampLength(0,24)
        b.setLinvel(v,true)
        b.setAngvel({x:0,y:0,z:0},true)
      }
      this.world.step()
    }
    this.record()
  }
  sync(views) {
    for(const [id,b] of this.bodies){
      const view=views.get(id)
      view.position.copy(b.translation())
      view.quaternion.copy(b.rotation())
    }
  }
  free(){this.world.free()}
}
