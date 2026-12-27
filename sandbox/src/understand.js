// Reads an imported scene: which triangles belong to one thing, what each thing is called, how big it is,
// and whether it can move. Everything here is a guess from names and shape, so the report says what was
// decided and why, and a short run checks that the result stands still.
import * as T from 'three'
import { convexPieces } from './solids.js'

// Usual longest side in metres, and density in kg per cubic metre of material.
const KNOWN = new Map()
const add = (size, density, words) => words.split(' ').forEach(w => KNOWN.set(w, { size, density }))
add(.1, 2300, 'cup mug teacup'); add(.13, 2500, 'glass goblet'); add(.18, 2300, 'bowl dish'); add(.25, 2300, 'plate saucer'); add(.28, 900, 'bottle flask jar thermos')
add(.12, 1200, 'can tin'); add(.24, 700, 'book notebook'); add(.22, 120, 'ball football basketball'); add(.35, 1500, 'vase pot pan kettle teapot planter')
add(1.4, 600, 'table desk'); add(.95, 500, 'chair armchair'); add(.6, 500, 'stool ottoman'); add(1.4, 500, 'bench'); add(2, 120, 'sofa couch bed settee')
add(.5, 700, 'lamp lantern candle'); add(.4, 300, 'box crate basket bin bucket'); add(.9, 300, 'barrel'); add(.2, 900, 'fork knife spoon pen pencil remote phone')
add(.4, 700, 'laptop keyboard tablet toaster microwave radio boombox speaker clock'); add(.6, 500, 'monitor television tv'); add(.16, 1500, 'camera'); add(.3, 500, 'helmet shoe boot hat')
add(.2, 300, 'toy duck bear doll'); add(.09, 850, 'apple orange banana lemon pear bread cake egg avocado'); add(.08, 900, 'pawn rook bishop knight queen king dice die domino'); add(4.4, 200, 'car truck van'); add(1.8, 300, 'bike bicycle scooter')
add(1.6, 180, 'cabinet cupboard wardrobe fridge refrigerator oven stove dishwasher dresser bookcase bookshelf'); add(.5, 80, 'pillow cushion'); add(.5, 500, 'tray board'); add(.3, 1000, 'stone rock brick'); add(.25, 2500, 'hammer wrench spanner pliers clamp scissors screwdriver axe'); add(.2, 1500, 'drill')
const FIXED = new Set('floor ground wall ceiling roof terrain window stairs stair staircase column pillar beam building house road street sidewalk pavement fence rail railing countertop counter sink radiator pipe fireplace chimney curtain rug carpet skirting baseboard molding moulding trim arch vault tree grass water sky skybox backdrop door doorframe frame'.split(' '))
const PLACE = new Set('room kitchen bedroom bathroom livingroom living dining office garage studio shop store restaurant cafe classroom apartment flat interior exterior level map environment world stage layout diorama scenery house home building hall lab workshop warehouse playground park garden set assembly merged combined joined'.split(' '))
const PART = new Set('leg legs top seat back arm armrest handle lid base foot feet drawer wheel tire tyre rim shade bulb knob hinge body glass fabric wood metal label cap cover cushion spine page pages screen button strap lens stem shell inside outside inner outer frame door'.split(' '))
const JUNK = new Set('sm sk mesh meshes geo geometry geom obj object objects node group grp default model root scene primitive polysurface surface lp hp low high poly lod mat material instance copy the a of low0 collada untitled gltf glb fbx export main part parts element shape solid entity defaultmaterial cube sphere icosphere cylinder cone torus plane circle suzanne empty null pivot bone armature rig offset'.split(' '))

export function words(name) {
  return String(name ?? '').replace(/\.[a-z0-9]{2,4}$/i, m => /^\.\d+$/.test(m) ? ' ' : '').replace(/([a-z])([A-Z])/g, '$1 $2').replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2')
    .toLowerCase().split(/[^a-z]+/).filter(w => w.length > 1 && !JUNK.has(w))
}
const LONG = [...KNOWN.keys(), ...FIXED].filter(w => w.length > 4).sort((a, b) => b.length - a.length)
const one = w => { const s = single(w); return KNOWN.has(s) || FIXED.has(s) || PART.has(s) || s.length < 8 ? s : LONG.find(k => s.endsWith(k)) ?? s } // kitchentable, papertowel
const single = w => KNOWN.has(w) || FIXED.has(w) ? w : w.replace(/ies$/, 'y').replace(/(ch|sh|x|ss)es$/, '$1').replace(/([^s])s$/, '$1')
// The last known word names the thing: "coffee table", "book shelf".
export function kindOf(name) {
  const w = words(name).map(one)
  if (w.includes('toy') && w.length > 1) return { word: 'toy', ...KNOWN.get('toy') }
  for (let i = w.length - 1; i >= 0; i--) {
    if (KNOWN.has(w[i])) return { word: w[i], ...KNOWN.get(w[i]) }
    if (FIXED.has(w[i])) return { word: w[i], fixed: true }
  }
  return null
}

const boxOf = m => { m.geometry.computeBoundingBox(); return m.geometry.boundingBox.clone() }
const sides = b => b.getSize(new T.Vector3()).toArray()

// Triangles that share corners belong together. Each island becomes its own mesh.
export function islands(mesh, most = 4000) {
  const g = mesh.geometry, p = g.attributes.position, n = p.count, idx = g.index?.array ?? Uint32Array.from({ length: n }, (_, i) => i)
  const near = 1e-5 * Math.max(...sides(boxOf(mesh)), 1e-9), at = new Map(), parent = new Uint32Array(n).map((_, i) => i)
  const find = i => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i }
  for (let i = 0; i < n; i++) {
    const key = Math.round(p.getX(i) / near) + ',' + Math.round(p.getY(i) / near) + ',' + Math.round(p.getZ(i) / near)
    if (at.has(key)) parent[find(i)] = find(at.get(key)); else at.set(key, i)
  }
  for (let i = 0; i < idx.length; i += 3) { parent[find(idx[i + 1])] = find(idx[i]); parent[find(idx[i + 2])] = find(idx[i]) }
  const sets = new Map(), first = new Map()
  for (let i = 0; i < idx.length; i += 3) { const r = find(idx[i]); if (!sets.has(r)) { sets.set(r, []); first.set(sets.get(r), i) } sets.get(r).push(idx[i], idx[i + 1], idx[i + 2]) }
  if (sets.size < 2 || sets.size > most) return [mesh]
  return [...sets.values()].map(list => {
    const geo = new T.BufferGeometry()
    for (const [k, a] of Object.entries(g.attributes)) {
      if (a.isInterleavedBufferAttribute) continue
      const out = new a.array.constructor(list.length * a.itemSize)
      list.forEach((v, i) => { for (let c = 0; c < a.itemSize; c++) out[i * a.itemSize + c] = a.array[v * a.itemSize + c] })
      geo.setAttribute(k, new T.BufferAttribute(out, a.itemSize, a.normalized))
    }
    const material = Array.isArray(mesh.material) ? mesh.material[g.groups.find(r => first.get(list) >= r.start && first.get(list) < r.start + r.count)?.materialIndex ?? 0] : mesh.material
    const out = new T.Mesh(geo, material)
    out.name = mesh.name; out.castShadow = out.receiveShadow = true; out.userData = mesh.userData
    return out
  })
}

// How deep the end of one part goes into the other, as a share of the points at that end that are inside, and
// their middle depth. A pole goes into its base. A cup only touches the table.
function plug(a, b, up) {
  const pos = a.mesh.geometry.attributes.position, end = up ? a.box.max.y : a.box.min.y, near = .02 * (a.box.max.y - a.box.min.y) + 1e-9, pts = []
  for (let i = 0; i < pos.count && pts.length < 4000; i++) if (Math.abs(pos.getY(i) - end) < near) pts.push([pos.getX(i), pos.getY(i), pos.getZ(i)])
  if (!pts.length) return 0
  const q = b.mesh.geometry.attributes.position, ix = b.mesh.geometry.index?.array, n = ix?.length ?? q.count, dir = up ? -1 : 1, depths = []
  const mid = pts.reduce((m, p) => m.map((v, k) => v + p[k] / pts.length), [0, 0, 0])
  // A little inwards, so that a point does not run along an edge.
  for (const p of pts.filter((_, i) => i % Math.ceil(pts.length / 12) === 0)) {
    const x = p[0] + .07 * (mid[0] - p[0]) + 1e-7, z = p[2] + .07 * (mid[2] - p[2]) + 2e-7; let turns = 0, out = Infinity
    for (let i = 0; i < n; i += 3) {
      const [A, B, C] = [0, 1, 2].map(k => ix ? ix[i + k] : i + k), ax = q.getX(A) - x, az = q.getZ(A) - z, bx = q.getX(B) - x, bz = q.getZ(B) - z, cx = q.getX(C) - x, cz = q.getZ(C) - z
      const u = bx * cz - bz * cx, v = cx * az - cz * ax, w = ax * bz - az * bx
      if (!(u >= 0 && v >= 0 && w >= 0 || u <= 0 && v <= 0 && w <= 0) || !(u + v + w)) continue
      const d = ((u * q.getY(A) + v * q.getY(B) + w * q.getY(C)) / (u + v + w) - p[1]) * dir
      if (d > 0) { turns += Math.sign(u + v + w); out = Math.min(out, d) }
    }
    depths.push(turns ? out : 0)
  }
  return depths.sort((s, t) => s - t)[depths.length >> 1]
}

// Is a point inside a mesh? It must cross the surface both on the way up and on the way down.
function within([x, y, z], mesh) {
  const q = mesh.geometry.attributes.position, ix = mesh.geometry.index?.array, n = ix?.length ?? q.count; let up = 0, down = 0
  for (let i = 0; i < n; i += 3) {
    const [A, B, C] = [0, 1, 2].map(k => ix ? ix[i + k] : i + k), ax = q.getX(A) - x, az = q.getZ(A) - z, bx = q.getX(B) - x, bz = q.getZ(B) - z, cx = q.getX(C) - x, cz = q.getZ(C) - z
    const u = bx * cz - bz * cx, v = cx * az - cz * ax, w = ax * bz - az * bx
    if (!(u >= 0 && v >= 0 && w >= 0 || u <= 0 && v <= 0 && w <= 0) || !(u + v + w)) continue
    if ((u * q.getY(A) + v * q.getY(B) + w * q.getY(C)) / (u + v + w) > y) up += Math.sign(u + v + w); else down += Math.sign(u + v + w)
  }
  return up !== 0 && down !== 0
}

const flatOf = new WeakMap()
// Do two meshes touch, and does the first stand on the second?
function contact(a, b, eps) {
  const ba = a.box.clone().expandByScalar(eps), zone = ba.intersect(b.box.clone().expandByScalar(eps))
  if (zone.isEmpty()) return null
  const [zx, zy, zz] = zone.min.toArray(), [Zx, Zy, Zz] = zone.max.toArray()
  const area = Math.max(1e-12, ...[[0, 1], [1, 2], [0, 2]].map(([i, j]) => { const s = sides(zone); return s[i] * s[j] })), step = Math.max(eps, Math.sqrt(area / 900))
  const points = m => {
    // Corner by corner in one array, made once per mesh. This runs for thousands of pairs.
    let t = flatOf.get(m)
    if (!t) { const p = m.geometry.attributes.position, ix = m.geometry.index?.array, n = ix?.length ?? p.count; t = new Float64Array(3 * n); for (let i = 0; i < n; i++) { const j = ix ? ix[i] : i; t[3 * i] = p.getX(j); t[3 * i + 1] = p.getY(j); t[3 * i + 2] = p.getZ(j) } flatOf.set(m, t) }
    const out = []
    for (let i = 0; i < t.length && out.length < 6000; i += 9) {
      const ax = t[i], ay = t[i + 1], az = t[i + 2], bx = t[i + 3], by = t[i + 4], bz = t[i + 5], cx = t[i + 6], cy = t[i + 7], cz = t[i + 8]
      if (ax < zx && bx < zx && cx < zx || ax > Zx && bx > Zx && cx > Zx || ay < zy && by < zy && cy < zy || ay > Zy && by > Zy && cy > Zy || az < zz && bz < zz && cz < zz || az > Zz && bz > Zz && cz > Zz) continue
      const c = Math.min(60, Math.max(1, Math.ceil(Math.sqrt(Math.max((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2, (bx - cx) ** 2 + (by - cy) ** 2 + (bz - cz) ** 2, (cx - ax) ** 2 + (cy - ay) ** 2 + (cz - az) ** 2)) / step)))
      for (let u = 0; u <= c; u++) for (let v = 0; u + v <= c; v++) {
        const w = c - u - v, x = (ax * u + bx * v + cx * w) / c, y = (ay * u + by * v + cy * w) / c, z = (az * u + bz * v + cz * w) / c
        if (x >= zx && x <= Zx && y >= zy && y <= Zy && z >= zz && z <= Zz) out.push(x, y, z)
      }
    }
    return out
  }
  const A = points(a.mesh), B = A.length ? points(b.mesh) : A
  if (!B.length) return null
  // B sorted into cells one step wide, numbered across the zone.
  const nx = Math.ceil((Zx - zx) / step) + 3, ny = Math.ceil((Zy - zy) / step) + 3, cells = new Map(), cell = (x, y, z) => 1 + Math.floor((x - zx) / step) + nx * (1 + Math.floor((y - zy) / step) + ny * (1 + Math.floor((z - zz) / step)))
  for (let i = 0; i < B.length; i += 3) { const k = cell(B[i], B[i + 1], B[i + 2]), l = cells.get(k); if (l) l.push(i); else cells.set(k, [i]) }
  let lo = Infinity, hi = -Infinity, hits = 0
  const close = (i, k) => {
    for (let z = -1; z < 2; z++) for (let y = -1; y < 2; y++) for (let x = -1; x < 2; x++) {
      const l = cells.get(k + x + nx * (y + ny * z))
      if (l) for (const j of l) { const dx = A[i] - B[j], dy = A[i + 1] - B[j + 1], dz = A[i + 2] - B[j + 2]; if (dx * dx + dy * dy + dz * dz < step * step) return true }
    }
    return false
  }
  for (let i = 0; i < A.length; i += 3) if (close(i, cell(A[i], A[i + 1], A[i + 2]))) { hits++; lo = Math.min(lo, A[i + 1]); hi = Math.max(hi, A[i + 1]) }
  if (!hits) return null
  // Standing on something is a flat meeting at the bottom of one and not in the middle of its height.
  const flat = hi - lo < Math.max(4 * eps, 2.2 * step)
  const over = (p, q) => flat && lo < p.box.min.y + 3 * eps + step && p.box.min.y > q.box.min.y + 2 * eps
  const fixed = (p, q) => Math.max(plug(p, q, false), plug(q, p, true)) > Math.max(eps, .015 * Math.min(p.box.max.y - p.box.min.y, q.box.max.y - q.box.min.y))
  if (over(a, b)) return fixed(a, b) ? 'joined' : 'on'
  if (over(b, a)) return fixed(b, a) ? 'joined' : 'under'
  return 'joined'
}

// Ground outdoors is seldom flat. It is a surface that faces up over nearly all of its own outline.
function hilly(m) {
  const p = m.mesh.geometry.attributes.position, ix = m.mesh.geometry.index?.array, n = ix?.length ?? p.count, s = sides(m.box); let up = 0
  for (let i = 0; i < n; i += 3) {
    const [a, b, c] = [0, 1, 2].map(k => ix ? ix[i + k] : i + k), ax = p.getX(b) - p.getX(a), az = p.getZ(b) - p.getZ(a), bx = p.getX(c) - p.getX(a), bz = p.getZ(c) - p.getZ(a)
    up += Math.max(0, az * bx - ax * bz) / 2
  }
  return up > .8 * s[0] * s[2]
}
// Which of the islands of an unnamed scene make up one thing.
function assemble(list) {
  const all = new T.Box3(); list.forEach(m => all.union(m.box))
  const S = sides(all), eps = 1.5e-3 * Math.max(...S), size = m => sides(m.box)
  const wide = (m, i) => size(m)[i] > .55 * S[i]
  // A floor lies at the bottom and has things on it. Walls and a ceiling only count where there is a floor.
  const floor = list.find(m => wide(m, 0) && wide(m, 2) && m.box.min.y < all.min.y + .02 * S[1] + eps && (size(m)[1] < .1 * Math.min(S[0], S[2]) || list.length > 2 && size(m)[1] > .8 * S[1]))
  const ground = floor ?? list.filter(m => wide(m, 0) && wide(m, 2) && m.box.min.y < all.min.y + .02 * S[1] + eps && size(m)[1] < .5 * Math.max(S[0], S[2])).find(hilly)
  const frame = new Set(list.length > 2 && ground ? [ground] : []), slab = m => { const s = size(m); return Math.min(s[0], s[2]) < .06 * Math.max(S[0], S[2]) && s[1] > .5 * S[1] && Math.max(s[0], s[2]) > .3 * Math.max(S[0], S[2]) && m.box.min.y < all.min.y + .12 * S[1] }
  // Two walls at an angle make a room, even where nobody modelled its floor.
  const walls = list.filter(slab), room = list.length > 40 && [0, 2].every(k => walls.some(m => size(m)[k] < size(m)[2 - k]))
  if (frame.size || room) for (const m of list) {
    const s = size(m), thin = Math.min(s[0], s[2]) < .06 * Math.max(S[0], S[2])
    if (thin && s[1] > .5 * S[1] && Math.max(s[0], s[2]) > .3 * Math.max(S[0], S[2]) && m.box.min.y < all.min.y + .12 * S[1]) frame.add(m)
    if (wide(m, 0) && wide(m, 2) && m.box.max.y > all.max.y - .02 * S[1] - eps && s[1] < .1 * Math.min(S[0], S[2])) frame.add(m)
  }
  const loose = list.filter(m => !frame.has(m)), up = new Map(loose.map(m => [m, m])), root = m => { while (up.get(m) !== m) m = up.get(m); return m }
  const join = (a, b) => up.set(root(a), root(b)), on = [], met = []
  const slim = m => { const s = size(m); return s[1] > 2.5 * Math.min(s[0], s[2]) }, tippy = m => { const s = size(m); return s[1] > 6 * Math.min(s[0], s[2]) }
  for (let i = 0; i < loose.length; i++) for (let j = i + 1; j < loose.length; j++) {
    const c = contact(loose[i], loose[j], eps)
    if (c) met.push([loose[i], loose[j]])
    if (c === 'joined') join(loose[i], loose[j])
    else if (c) on.push(c === 'on' ? [loose[i], loose[j]] : [loose[j], loose[i]])
  }
  for (const top of loose) {
    // A slab carried by legs, or by one stem much narrower than it.
    const legs = on.filter(([a]) => a === top).map(([, b]) => b).filter(slim), s = size(top)
    const stem = legs.length === 1 && s[0] * s[2] > 4 * size(legs[0])[0] * size(legs[0])[2] && !tippy(top)
    if (legs.length > 1 || stem) legs.forEach(l => join(l, top))
    // Short feet and side panels carry a slab too: equally high, small beside it, and none can hold it alone.
    const feet = new Map()
    for (const [a, b] of on) if (a === top) { const r = root(b), f = feet.get(r) ?? feet.set(r, new T.Box3()).get(r); f.union(b.box) }
    // Bumps on one thing below are not feet: each foot is a thing of its own so far, such as a trestle.
    const each = [...feet].filter(([, f]) => { const q = sides(f); return q[0] * q[2] < .12 * s[0] * s[2] }), tops = each.map(([, f]) => f.max.y)
    const alone = f => [0, 2].every(k => { const c = (top.box.min.getComponent(k) + top.box.max.getComponent(k)) / 2; return c > f.min.getComponent(k) && c < f.max.getComponent(k) })
    if (each.length > 1 && !each.some(([, f]) => alone(f)) && Math.max(...tops) - Math.min(...tops) < 2 * eps) each.forEach(([r]) => join(r, top))
  }
  // A part that touches nothing but sits in or around another, such as a lampshade, belongs to it.
  const touched = new Set(met.flat())
  for (const m of loose) if (!touched.has(m) && ![...frame].some(f => contact(m, f, eps))) {
    let best = null
    for (const o of loose) {
      // A box around walls says nothing about what is inside them.
      if (o === m || wide(o, 0) && wide(o, 2) || Math.max(...size(o)) > 6 * Math.max(...size(m))) continue
      const v = m.box.clone().intersect(o.box)
      if (v.isEmpty()) continue
      const s = sides(v), part = s[1] > eps ? s[0] * s[2] / Math.max(1e-30, Math.min(...[m, o].map(x => size(x)[0] * size(x)[2]))) : 0
      if (part > .3 && (!best || part > best.part)) best = { o, part }
    }
    if (best) join(m, best.o)
  }
  const whole = () => { const g = new Map(); for (const m of loose) { const r = root(m); if (!g.has(r)) g.set(r, []); g.get(r).push(m) } return [...g.values()] }
  // Something that would fall over by itself, such as a chair back, belongs to what it stands on. A sign on two
  // thin posts stands, so this asks about the whole and not about each post.
  for (const g of whole()) {
    const under = new Set(on.filter(([a, b]) => g.includes(a) && root(b) !== root(g[0])).map(([, b]) => root(b)))
    if (under.size === 1 && tippy({ box: g.reduce((b, m) => b.union(m.box), new T.Box3()) })) join(g[0], [...under][0])
  }
  // Nothing hangs in the air. A top that touches neither the floor nor anything below it, such as a cloth over
  // trestles, is carried by what reaches up to it.
  for (const g of whole()) {
    const box = g.reduce((b, m) => b.union(m.box), new T.Box3()), s = sides(box), long = Math.max(...s)
    if (box.min.y < all.min.y + .02 * S[1] + 2 * eps || on.some(([a, b]) => g.includes(a) && !g.includes(b)) || g.some(m => [...frame].some(f => contact(m, f, eps)))) continue
    const below = loose.filter(o => !g.includes(o) && o.box.min.y < box.min.y - eps && o.box.max.y < box.max.y + eps && o.box.max.y > box.min.y + 2 * eps && [0, 2].every(k => { const c = (o.box.min.getComponent(k) + o.box.max.getComponent(k)) / 2; return c > box.min.getComponent(k) - eps && c < box.max.getComponent(k) + eps }))
    const high = Math.max(...below.map(o => o.box.max.y))
    below.filter(o => o.box.max.y > high - .03 * long).forEach(o => join(o, g[0]))
  }
  // A small part that is mostly inside a larger thing is a part of it: a handle, a drawer knob, a wheel nut.
  const spots = g => { const out = []; for (const m of g) { const p = m.mesh.geometry.attributes.position, step = Math.max(1, Math.floor(p.count / 24)); for (let i = 0; i < p.count; i += step) out.push([p.getX(i) + 1e-7, p.getY(i), p.getZ(i) + 2e-7]) } return out }
  const groupsNow = whole().map(g => ({ g, box: g.reduce((b, m) => b.union(m.box), new T.Box3()) })).map(x => ({ ...x, long: Math.max(...sides(x.box)) })).sort((a, b) => a.long - b.long)
  for (const a of groupsNow) for (const b of groupsNow) {
    if (b.long < 2 * a.long || !a.box.intersectsBox(b.box) || root(a.g[0]) === root(b.g[0])) continue
    const pts = spots(a.g)
    if (pts.filter(p => b.g.some(m => m.box.containsPoint(new T.Vector3(...p)) && within(p, m.mesh))).length > .25 * pts.length) { join(a.g[0], b.g[0]); break }
  }
  const groups = whole()
  return [...[...frame].map(m => ({ meshes: [m], frame: true })), ...groups.map(meshes => ({ meshes }))]
}

// One product modelled in several parts, such as a chair with its fabric, legs and label: nothing in it is
// named as a building, and it holds no two different things we know.
function isOne(meshes) {
  const all = new T.Box3(), nouns = new Set(); let named = 0
  for (const m of meshes) {
    all.union(boxOf(m))
    const path = m.userData.path ?? [], names = [m.name, ...path.map(p => p.name)]
    if (words(path[0]?.name ?? m.name).length) named++
    for (const n of names) { const w = words(n).map(one).filter(x => !PART.has(x)); if (w.some(x => FIXED.has(x))) return false; const k = w.findLast(x => KNOWN.has(x)); if (k) nouns.add(k) }
  }
  const s = sides(all)
  // With nothing we know in it, a flat ground under everything means a scene.
  if (!nouns.size && meshes.some(m => { const b = boxOf(m), q = sides(b); return q[0] > .8 * s[0] && q[2] > .8 * s[2] && q[1] < .1 * s[1] && b.min.y < all.min.y + .1 * s[1] })) return false
  return meshes.length > 1 && meshes.length <= 60 && named > meshes.length / 2 && nouns.size < 2 && Math.max(...s) < 12 * Math.min(...s)
}

// A floor or a room with at least three separate things in it, whatever the names say.
function staged(meshes) {
  const list = meshes.flatMap(m => islands(m)).map(mesh => ({ mesh, box: boxOf(mesh) }))
  if (list.length < 8 || list.length > 4000) return null
  const found = assemble(list)
  return found.some(x => x.frame) && found.filter(x => !x.frame).length > 2 ? found.map(x => ({ name: '', frame: x.frame, meshes: x.meshes.map(m => m.mesh) })) : null
}

// Sort the meshes of a file into things. Names lead. Shape decides where names say nothing.
export function group(meshes, fileName = '') {
  if (isOne(meshes) && !staged(meshes)) {
    const known = meshes.flatMap(m => [...(m.userData.path ?? []).map(p => p.name)].reverse()).find(n => { const k = kindOf(n); return k && !k.fixed && !PART.has(k.word) })
    // "Velvet sofa legs" is the sofa.
    const w = known ? words(known) : [], end = w.findLastIndex(x => KNOWN.has(one(x)) && !PART.has(one(x)))
    return [{ name: end >= 0 ? w.slice(0, end + 1).join(' ') : fileName, meshes }]
  }
  const named = new Map(), rest = []
  for (const mesh of meshes) {
    const path = mesh.userData.path ?? [], own = path[0] ?? { name: mesh.name, id: mesh.uuid }, mine = kindOf(own.name)
    // The outermost ancestor that is named after one thing, such as a "Chair" with a "Seat" and four legs in it.
    let top = null
    const part = !mine || words(own.name).some(w => PART.has(one(w))) && !(KNOWN.has(mine.word) && !PART.has(mine.word))
    for (const p of path.slice(1)) { const k = kindOf(p.name); if (k && !k.fixed && !p.whole && (part || k.word === mine?.word)) top = p }
    // A mesh with several materials arrives as name, name_1, name_2 under one parent.
    const up = path[1], stem = own.name.replace(/_\d+$/, '')
    if (!top && up && !up.whole && up.primitives && stem) top = up
    const key = top ?? own
    if (top || mine || words(own.name).length) { if (!named.has(key.id)) named.set(key.id, { name: key.name, meshes: [] }); named.get(key.id).meshes.push(mesh) }
    else rest.push(mesh)
  }
  const out = [...named.values()]
  // One name for a whole scene ("Kitchen", "Level 1") says nothing about the things in it.
  for (const g of [...out]) if (!kindOf(g.name) && meshes.length <= 3 && words(g.name).some(w => PLACE.has(w))) { out.splice(out.indexOf(g), 1); rest.push(...g.meshes) }
  // Many tools export a whole room as one object with a mesh per material, or as one mesh. Structure and names say
  // "one thing" then. A floor with separate things standing on it says it is a scene.
  if (out.length <= 3) {
    const all = new T.Box3(); meshes.forEach(m => all.union(boxOf(m)))
    const S = sides(all)
    for (const g of [...out]) {
      const s = sides(g.meshes.reduce((b, m) => b.union(boxOf(m)), new T.Box3())), k = kindOf(g.name)
      if (k && !k.fixed || s[0] < .6 * S[0] || s[2] < .6 * S[2]) continue
      const found = staged(g.meshes)
      if (found) out.splice(out.indexOf(g), 1, ...found)
    }
  }
  if (rest.length) {
    const list = rest.flatMap(m => islands(m)).map(mesh => ({ mesh, box: boxOf(mesh) }))
    if (list.length <= 4000) for (const g of assemble(list)) out.push({ name: '', frame: g.frame, meshes: g.meshes.map(m => m.mesh) })
    else out.push(...rest.map(m => ({ name: '', meshes: [m] })))
  }
  if (out.length === 1 && !kindOf(out[0].name)) out[0].name = fileName
  return out
}

// Where a line through the part first meets it.
function ray(part, from, dir) {
  const v = part.vertices, ix = part.indices, r = new T.Ray(new T.Vector3(...from), new T.Vector3(...dir)), t = [0, 1, 2].map(() => new T.Vector3()), at = new T.Vector3()
  let best = Infinity
  for (let i = 0; i < ix.length; i += 3) {
    t.forEach((p, k) => p.set(v[3 * ix[i + k]], v[3 * ix[i + k] + 1], v[3 * ix[i + k] + 2]))
    if (r.intersectTriangle(...t, false, at)) best = Math.min(best, at.distanceTo(r.origin))
  }
  return best
}
// Volume from the triangles. Only a closed surface has one.
function closedVolume(part) { return part.closed === undefined ? part.closed = measure(part) : part.closed }
function measure(part) {
  const v = part.vertices, ix = part.indices, near = 1e-5 * Math.max(...part.size), id = new Map(), edges = new Map(), names = new Int32Array(v.length / 3).fill(-1)
  const name = i => { if (names[i] >= 0) return names[i]; const k = Math.round(v[3 * i] / near + 5e4) + (Math.round(v[3 * i + 1] / near + 5e4) + Math.round(v[3 * i + 2] / near + 5e4) * 2 ** 17) * 2 ** 17; let n = id.get(k); if (n === undefined) id.set(k, n = id.size); return names[i] = n }
  let sum = 0
  for (let i = 0; i < ix.length; i += 3) {
    const [a, b, c] = [ix[i], ix[i + 1], ix[i + 2]], P = k => [v[3 * k], v[3 * k + 1], v[3 * k + 2]], [p, q, r] = [P(a), P(b), P(c)]
    sum += (p[0] * (q[1] * r[2] - q[2] * r[1]) + p[1] * (q[2] * r[0] - q[0] * r[2]) + p[2] * (q[0] * r[1] - q[1] * r[0])) / 6
    const n = [name(a), name(b), name(c)]
    if (new Set(n).size < 3) continue
    for (const [x, y] of [[0, 1], [1, 2], [2, 0]]) { const k = Math.min(n[x], n[y]) * 2 ** 26 + Math.max(n[x], n[y]); edges.set(k, (edges.get(k) ?? 0) + (n[x] < n[y] ? 1 : -1)) }
  }
  return [...edges.values()].every(n => n === 0) && Math.abs(sum) > 1e-9 * part.size[0] * part.size[1] * part.size[2] ? Math.abs(sum) : null
}

// A plain word for something with no useful name.
export const look = part => part.seen ??= judge(part)
function judge(part) {
  const [x, y, z] = part.size, full = x * y * z, solid = part.solid ??= convexPieces(part.vertices, part.indices), vol = (closedVolume(part) ?? solid.volume) / full
  const down = ray(part, [.013 * x, y, .011 * z], [0, -1, 0]) - y / 2, up = ray(part, [.013 * x, -y, .011 * z], [0, 1, 0]) - y / 2 // depth of the first surface from the top and from the bottom
  if (solid.before > .25) {
    const mid = [.013 * x, Math.max(-.2 * y, y / 2 - down + .15 * y), .011 * z]
    const wall = [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]].map(d => ray(part, mid, d))
    if (down > .5 * y && down < Infinity && wall.every(d => d < Infinity)) return { word: 'Container', cavity: [Math.min(wall[0], wall[1]) / x, .5 - down / y, Math.min(wall[2], wall[3]) / z].map(v => Number(v.toFixed(4))) }
    if (up > .55 * y && up < Infinity && down < .12 * y) return { word: 'Table' }
    if (up > .25 * y && up < Infinity && down > .3 * y && down < Infinity) return { word: 'Chair' }
  }
  const even = Math.max(x, y, z) / Math.min(x, y, z)
  if (even < 1.08 && vol > .44 && vol < .57) return { word: 'Ball' }
  if (vol > .93) return { word: Math.min(x, z) < .25 * y ? 'Block' : y < .2 * Math.min(x, z) ? 'Slab' : 'Box' }
  if (Math.abs(x / z - 1) < .06 && vol > .72 && vol < .83) return { word: 'Cylinder' }
  return { word: 'Object' }
}

// How long one unit of the file is, from the things whose size we know.
const UNITS = [[1, 'metres'], [.01, 'centimetres'], [.001, 'millimetres'], [.0254, 'inches'], [.3048, 'feet']]
export function unitOf(parts, format, extent) {
  const known = parts.map(p => ({ k: kindOf(p.name), s: Math.max(...p.size) })).filter(p => p.k?.size), metric = /^(gltf|glb|dae)$/.test(format)
  const off = u => { const e = known.map(p => Math.abs(Math.log(p.s * u / p.k.size))).sort((a, b) => a - b); return e.length ? e[e.length >> 1] : 0 }
  // A lone thing with no name and no stated unit is most likely something one can hold or sit on.
  const lone = parts.length === 1 && !known.length && !metric
  const reach = u => { const m = extent * u; if (lone) return .55 * Math.abs(Math.log(m / .35)); return m > 40 ? Math.log(m / 40) : m < .08 ? Math.log(.08 / m) : 0 }
  const best = UNITS.map(([u, name], i) => ({ unit: u, name, bad: off(u) + 1.5 * reach(u) + (i ? .15 : 0) + (i > 2 ? .2 : 0) })).sort((a, b) => a.bad - b.bad)[0], one = UNITS[0], asIs = off(1) + 1.5 * reach(1)
  // glTF is in metres by definition, so only a gross mismatch overrides it.
  const keep = asIs - best.bad < (metric ? 1.6 : .5) || lone && extent > .02 && extent < 4
  // A single thing in a unit of its own is brought to its usual size.
  if (parts.length === 1 && known.length && Math.min(asIs, best.bad) > 1.6) return { unit: Number((known[0].k.size / known[0].s).toPrecision(3)), name: null, from: 'the usual size of a ' + known[0].k.word, sure: false }
  // Several known things that are all too big, or all too small, by about as much were modelled to another scale.
  const scale = known.map(p => Math.log(p.k.size / (p.s * (keep ? 1 : best.unit)))).sort((a, b) => a - b), mid = scale[scale.length >> 1]
  if (known.length > 2 && Math.abs(mid) > .8 && scale[Math.floor(.75 * scale.length)] - scale[Math.floor(.25 * scale.length)] < 1.2)
    return { unit: Number(((keep ? 1 : best.unit) * Math.exp(mid)).toPrecision(2)), name: null, from: 'the usual size of ' + known.length + ' named things, which were all too ' + (mid < 0 ? 'big' : 'small'), sure: false }
  const r = keep ? { unit: 1, name: one[1], bad: asIs } : best
  return { unit: r.unit, name: r.name, from: known.length ? 'the usual size of ' + known.length + (known.length === 1 ? ' named thing' : ' named things') : 'the overall size', sure: r.bad < .9 && (known.length > 0 || metric) }
}

// How many things may move, and how many pieces they may have between them. Every piece costs time in each step.
const MOVING = 80, PIECES = 400
const tidy = s => { const w = words(s).filter((x, i, a) => x !== a[i - 1]).join(' '), n = String(s).match(/(\d+)\D*$/)?.[1]; return w ? w[0].toUpperCase() + w.slice(1) + (n && +n && +n < 100 ? ' ' + +n : '') : '' }
// Things of one kind keep the mark their maker gave them: King_B and King_W, Chair_A and Chair_B, Pawn_Body_W3.
// A file that marks things only W and B means white and black.
function marked(parts) {
  const out = new Map(), groups = new Map()
  parts.forEach((p, i) => {
    const m = String(p.name).match(/^(.*[a-z].*?)[_ .-]([A-Za-z])(\d{0,2})$/), base = m && tidy(m[1])
    if (!base) return
    // "Pawn body" is the pawn.
    const w = base.split(' '), end = w.length > 1 && PART.has(one(w.at(-1).toLowerCase())) ? w.slice(0, -1).join(' ') : base
    ;(groups.get(end) ?? groups.set(end, []).get(end)).push({ i, letter: m[2].toUpperCase(), n: m[3] && +m[3] })
  })
  const letters = new Set([...groups.values()].flat().map(x => x.letter)), sides = letters.size === 2 && letters.has('W') && letters.has('B')
  for (const [base, list] of groups) {
    if (list.length < 2 || new Set(list.map(x => x.letter + x.n)).size < list.length || parts.some((p, i) => tidy(p.name) === base && !list.some(x => x.i === i))) continue
    for (const { i, letter, n } of list) out.set(i, sides ? (letter === 'W' ? 'White ' : 'Black ') + base.toLowerCase() + (n ? ' ' + n : '') : base + ' ' + letter + n)
  }
  return out
}
// Decide for every part of the file. Sizes are in the file's own units.
// unit is metres per unit of the file, or 'auto'. tick(done, total) may pause, so that a page stays alive.
export async function decide(parts, format, unit = 'auto', tick) {
  const all = new T.Box3()
  for (const p of parts) all.union(new T.Box3().setFromCenterAndSize(p.center, new T.Vector3(...p.size)))
  const extent = Math.max(...sides(all)), scale = unit === 'auto' ? unitOf(parts, format, extent) : { unit: +unit, name: null, from: 'your choice', sure: true }, u = scale.unit, taken = new Map()
  // Many moving things make every run slow. Keep the ones we know, then the smaller ones.
  const first = parts.map((p, i) => ({ i, known: !!kindOf(p.name)?.size, long: Math.max(...p.size) })).sort((a, b) => b.known - a.known || a.long - b.long), rank = [], twins = new Map()
  let room = MOVING, pieces = PIECES
  const things = [], own = marked(parts)
  for (const { i } of first) {
    await tick?.(things.length, parts.length)
    const part = parts[i], k = kindOf(part.name), size = part.size.map(v => v * u), long = Math.max(...size), S = sides(all)
    let why = null
    if (parts.length > 1) {
      if (part.frame) why = 'part of the building'
      else if (k?.fixed) why = 'part of the building'
      else if (parts.length > 2 && size.filter((v, i) => v / u > .7 * S[i]).length > 1 && !k) why = 'spans the scene'
    }
    if (!why && Math.min(...size) < .002) why = 'too thin to simulate'
    if (!why && long > (k?.size > 3 ? 8 : 3.2)) why = 'too large to move'
    if (!why && !room) why = 'kept still so the scene stays fast'
    if (!why) {
      room--
      // The same model placed twice needs working out once.
      const v = part.vertices, key = [v.length, part.indices.length, ...part.size, v[0], v[1], v[2], v[v.length >> 1], v.at(-1)].map(x => x.toPrecision(4)).join()
      if (twins.has(key)) Object.assign(part, twins.get(key))
      else { look(part); closedVolume(part); twins.set(key, { solid: part.solid, closed: part.closed, seen: part.seen }) }
    }
    let seen = why ? null : look(part)
    if (seen && !part.round) {
      const n = part.solid?.pieces.length ?? 1
      if (n > pieces) { why = 'kept still so the scene stays fast'; seen = null; room++ } else pieces -= n
      // Working out a shape takes time too, so stop once there is no room for an ordinary one.
      if (pieces < 8) room = 0
    }
    let name = own.get(i) || tidy(part.name) || (part.frame ? 'Room' : seen?.word ?? 'Scenery')
    const n = taken.get(name) ?? 0; taken.set(name, n + 1)
    if (n) name += ' ' + (n + 1)
    const vol = seen && (closedVolume(part) ?? part.solid.volume) * u ** 3
    things.push({ name: name.slice(0, 80), known: k?.word ?? null, moves: !why, why, ...(seen?.cavity ? { cavity: seen.cavity } : {}),
      // Print and stickers lie flat on something. A thin box stands in for them.
      flat: why === 'too thin to simulate' && long < .5, mass: seen ? Number(Math.min(2000, Math.max(.005, vol * (k?.density ?? 500))).toPrecision(3)) : 1 })
  }
  first.forEach(({ i }, n) => { rank[i] = things[n] })
  return { unit: u, unitName: scale.name, unitFrom: scale.from, unitSure: scale.sure, things: rank }
}
