import R from '@dimforge/rapier3d-compat'
import { convexPieces, isBox, isRound, lighter, plain } from './solids.js'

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

// A hull with a thin rounded skin, at most 2 mm, inside the same outline. Sharp ones do not stand still on a mesh.
function skinned(p) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  p.forEach((v, i) => { lo[i % 3] = Math.min(lo[i % 3], v); hi[i % 3] = Math.max(hi[i % 3], v) })
  const half = hi.map((v, k) => (v - lo[k]) / 2), r = Math.min(.002, .05 * Math.min(...half) * 2)
  if (!(r > 1e-5)) return R.ColliderDesc.convexHull(p)
  return R.ColliderDesc.roundConvexHull(p.map((v, i) => { const k = i % 3, c = (lo[k] + hi[k]) / 2; return c + (v - c) * (1 - r / half[k]) }), r) ?? R.ColliderDesc.convexHull(p)
}

// An imported object can keep its real shape when it moves: a ball is round, and a cup is several convex
// pieces, so that it stays open.
// Every other object has one shape.
export function colliders(item, asset, dense) {
  if (asset && (item.pieces || !item.dynamic && asset.source?.split === 'things') && (asset.box ??= isBox(asset))) return [R.ColliderDesc.cuboid(...item.size.map(v => v / 2))]
  if (asset && item.pieces) {
    if (asset.round ??= isRound(asset)) return [R.ColliderDesc.ball(Math.max(...item.size) / 2)]
    const { pieces } = asset.solid ??= convexPieces(asset.vertices, asset.indices)
    const k = item.size.map((v, i) => v / asset.size[i]), simple = asset.solid.simple ??= pieces.map((p, n) => plain(p, asset.solid.hefts[n].volume))
    const shapes = pieces.map((p, n) => {
      const s = simple[n], [a, b] = [0, 1, 2].filter(i => i !== s?.axis)
      if (!s || s.axis !== undefined && Math.abs(k[a] - k[b]) > .02 * k[a]) return skinned(p.map((v, i) => v * k[i % 3]))
      const half = s.half.map((v, i) => Math.max(1e-4, v * k[i])), t = Math.SQRT1_2
      const shape = s.axis === undefined ? R.ColliderDesc.cuboid(...half) : R.ColliderDesc.cylinder(half[s.axis], (half[a] + half[b]) / 2)
      if (s.axis === 0) shape.setRotation({ x: 0, y: 0, z: t, w: t }); else if (s.axis === 2) shape.setRotation({ x: t, y: 0, z: 0, w: t })
      return shape.setTranslation(...s.center.map((v, i) => v * k[i]))
    }).filter(Boolean)
    if (shapes.length) return shapes
  }
  return [collider(item, asset, dense)]
}
// How hard a solid thing is to turn about each axis, per kilogram. A thing's `spread` multiplies it: a hollow ball is
// 1.67, a tube 2 around its axis, and a full drink can close to 0, because the drink inside does not turn with it.
export function turning({ kind, size: [w, h, d] }) {
  if (kind === 'Ball') return [0, 1, 2].map(() => .1 * w * w)
  if (kind === 'Cylinder') return [w * w / 16 + h * h / 12, w * w / 8, w * w / 16 + h * h / 12]
  if (kind === 'Box' || kind === 'Domino') return [h * h + d * d, w * w + d * d, w * w + h * h].map(v => v / 12)
  return null
}
// Share the mass by volume, so the balance point is where the material is.
function attach(world, item, asset, body, dense) {
  const shapes = colliders(item, asset, dense), parts = asset && item.pieces && !asset.box && !asset.round && asset.solid?.simple && shapes.length === asset.solid?.hefts?.length ? asset.solid.hefts : null
  const total = parts?.reduce((n, p) => n + p.volume, 0)
  shapes.forEach((s, n) => {
    // Boxes and cylinders already have the right balance point.
    if (total > 0 && asset.solid.simple[n]) s.setMass(Math.max(1e-7, item.mass * parts[n].volume / total))
    else if (total > 0) {
      const k = item.size.map((v, i) => v / asset.size[i]), mass = Math.max(1e-7, item.mass * parts[n].volume / total), c = parts[n].center.map((v, i) => v * k[i]), p = asset.solid.pieces[n]
      const e = [0, 1, 2].map(a => { let lo = Infinity, hi = -Infinity; for (let i = a; i < p.length; i += 3) { lo = Math.min(lo, p[i]); hi = Math.max(hi, p[i]) } return ((hi - lo) * k[a]) ** 2 })
      s.setMassProperties(mass, { x: c[0], y: c[1], z: c[2] }, { x: mass * (e[1] + e[2]) / 12, y: mass * (e[0] + e[2]) / 12, z: mass * (e[0] + e[1]) / 12 }, { x: 0, y: 0, z: 0, w: 1 })
    } else if (item.spread !== undefined && !asset && turning(item)) s.setMassProperties(item.mass, { x: 0, y: 0, z: 0 }, v3(turning(item).map((v, k) => v * item.mass * (item.kind === 'Cylinder' && k !== 1 ? 1 : item.spread))), { x: 0, y: 0, z: 0, w: 1 })
    else s.setMass(item.mass)
    world.createCollider(s.setFriction(item.friction).setRestitution(item.bounce), body)
  })
}
// The part of an imported mesh that physics needs, small enough to hand to a background worker.
export const bare = assets => new Map([...assets].map(([id, a]) => [id, { size: a.size, vertices: a.vertices, indices: a.indices, source: { split: a.source?.split } }]))
export const collidersOf = body => Array.from({ length: body.numColliders?.() ?? 1 }, (_, i) => body.collider(i))
// Like world.contactPair, for whole bodies. Either side may also be one collider, such as the floor.
export function touching(world, a, b, f) {
  const list = x => typeof x?.collider === 'function' ? collidersOf(x) : [x]
  for (const p of list(a)) for (const q of list(b)) world.contactPair(p, q, f)
}

export function collider(item, asset, dense) {
  const [w,h,d] = item.size
  // Scenery of a scene that was read into things. Older worlds keep every triangle.
  if (asset?.source?.split === 'things' && !item.dynamic && asset.indices.length > (dense ? 3000 : 9000)) asset = asset[dense ? 'coarse' : 'light'] ??= { size: asset.size, ...lighter(asset, dense) }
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
      // Hundreds of thousands of fixed triangles make every step slow. Such scenes collide with a coarser copy.
      const dense=scene.items.reduce((n,i)=>n+(!i.dynamic&&!i.box&&assets?.get?.(i.asset)?.source?.split==='things'?assets.get(i.asset).indices.length:0),0)>9e5
      for(const item of scene.items){
        const view=views.get(item.id)
        const desc=item.dynamic ? R.RigidBodyDesc.dynamic() : R.RigidBodyDesc.fixed()
        desc.setTranslation(...item.pos).setRotation(view.quaternion)
        if(item.dynamic) desc.setCcdEnabled(true).setLinvel(...item.vel).setAngularDamping(item.drag??.08)
        const body=this.world.createRigidBody(desc)
        attach(this.world,item,item.box ? null : assets.get(item.asset),body,dense)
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

// Smallest distance between the surfaces of two bodies, 0 when they touch.
export function gap(a, b) {
  let least = 1e6
  for (let i = 0; i < a.numColliders(); i++) for (let j = 0; j < b.numColliders(); j++) least = Math.min(least, a.collider(i).contactCollider(b.collider(j), 1e4)?.distance ?? 1e6)
  return Math.max(0, least)
}
