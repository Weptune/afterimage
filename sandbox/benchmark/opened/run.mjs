// How well does Afterimage read models it has never seen? Each question is measured by itself.
//   node benchmark/opened/run.mjs DATA [parts] [--collection folder] [--out file.json] [--scale 0.1 (stand only)]
// parts: shape,size,split,stand,goals,hard (default all). DATA holds the collections listed in fetch.md.
import { writeFileSync } from 'node:fs'
import * as T from 'three'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import { ConvexHull } from 'three/addons/math/ConvexHull.js'
import { placeThings, unpack } from '../../src/import.js'
import { initPhysics } from '../../src/physics.js'
import { settle } from '../../src/settle.js'
import { convexPieces } from '../../src/solids.js'
import { ballFor, ideas, thrower } from '../../src/opened.js'
import { solve } from './solve.mjs'
import { study } from './unsure.mjs'
import { kaykit, layouts, pack, ycb } from './models.mjs'

const [data, ...rest] = process.argv.slice(2), flag = n => { const i = rest.indexOf('--' + n); return i < 0 ? null : rest[i + 1] }
const parts = (rest[0]?.startsWith('--') ? null : rest[0])?.split(',') ?? ['shape', 'size', 'split', 'stand', 'goals', 'hard'], folder = flag('collection') ?? 'kaykit-restaurant', out = {}
const props = kaykit(data, folder), products = folder === 'kaykit-restaurant' ? ycb(data) : []
const sum = a => a.reduce((n, v) => n + v, 0), mid = a => { const s = [...a].sort((x, y) => x - y); return s.length ? s[s.length >> 1] : null }, pct = v => (100 * v).toFixed(1) + '%', r3 = v => Number(v.toPrecision(4))
const random = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 }

// nodes: [name, geometry]
export function glb(nodes, scale = 1) {
  const bin = [], bufferViews = [], accessors = [], meshes = []; let at = 0
  const list = nodes.map(([name, g], mesh) => {
    const p = g.attributes.position.array.map(v => v * scale), min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity]
    p.forEach((v, i) => { min[i % 3] = Math.min(min[i % 3], v); max[i % 3] = Math.max(max[i % 3], v) })
    bufferViews.push({ buffer: 0, byteOffset: at, byteLength: p.byteLength }); accessors.push({ bufferView: mesh, componentType: 5126, count: p.length / 3, type: 'VEC3', min, max })
    bin.push(Buffer.from(p.buffer)); at += p.byteLength; meshes.push({ primitives: [{ attributes: { POSITION: mesh } }] })
    return { ...(name ? { name } : {}), mesh }
  })
  return pack({ asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: list.map((_, i) => i) }], nodes: list, meshes, accessors, bufferViews, buffers: [{ byteLength: at }] }, Buffer.concat(bin))
}
const wavefront = (g, k) => { const p = g.attributes.position.array, out = []; for (let i = 0; i < p.length; i += 3) out.push(`v ${p[i] * k} ${p[i + 1] * k} ${p[i + 2] * k}`); for (let i = 1; i <= p.length / 3; i += 3) out.push(`f ${i} ${i + 1} ${i + 2}`); return out.join('\n') }
async function open(bytes, name = 'model.glb') {
  const t = performance.now(), source = await unpack([new File([bytes], name)], 'things'), { entries, found } = await placeThings(source, name.split('.').pop(), 'auto')
  const assets = new Map(entries.map(e => [e.item.asset, e.asset])), scene = { name: 'opened', items: entries.map(e => e.item), floor: true, gravity: 9.81 }
  const held = await settle(scene, assets)
  return { source, scene, assets, found, held, ms: performance.now() - t }
}

// ---------- shape: does the collision shape fill the same space as the model? ----------
// Inside is decided by the signed number of surfaces crossed (three directions, majority), which also
// works where a model is made of overlapping closed parts. Models without a clear inside are left out.
function insideOf(tri) {
  const cast = (p, k) => {
    const u = (k + 1) % 3, v = (k + 2) % 3; let n = 0
    for (let i = 0; i < tri.length; i += 9) {
      const au = tri[i + u] - p[u], av = tri[i + v] - p[v], bu = tri[i + 3 + u] - p[u], bv = tri[i + 3 + v] - p[v], cu = tri[i + 6 + u] - p[u], cv = tri[i + 6 + v] - p[v]
      const w0 = bu * cv - bv * cu, w1 = cu * av - cv * au, w2 = au * bv - av * bu
      if (!(w0 >= 0 && w1 >= 0 && w2 >= 0 || w0 <= 0 && w1 <= 0 && w2 <= 0)) continue
      const d = w0 + w1 + w2
      if (d && (w0 * tri[i + k] + w1 * tri[i + 3 + k] + w2 * tri[i + 6 + k]) / d > p[k]) n += Math.sign(d)
    }
    return n !== 0
  }
  return p => { const c = [0, 1, 2].map(k => cast(p, k)); return { in: c[0] + c[1] + c[2] > 1, sure: c[0] === c[1] && c[1] === c[2] } }
}
const planes = pts => { const h = new ConvexHull().setFromPoints(pts); return h.faces.map(f => [f.normal.x, f.normal.y, f.normal.z, f.constant]) }
// Closed: every edge has a face on both sides. Only then does "inside" have one meaning.
function closed(tri) {
  const lo = [1 / 0, 1 / 0, 1 / 0], hi = [-1 / 0, -1 / 0, -1 / 0]
  tri.forEach((v, i) => { lo[i % 3] = Math.min(lo[i % 3], v); hi[i % 3] = Math.max(hi[i % 3], v) })
  const eps = 1e-5 * Math.max(...hi.map((h, k) => h - lo[k])), id = new Map(), edges = new Map()
  const at = i => { const k = [0, 1, 2].map(a => Math.round(tri[3 * i + a] / eps)).join(); if (!id.has(k)) id.set(k, id.size); return id.get(k) }
  for (let t = 0; t < tri.length / 9; t++) {
    const v = [at(3 * t), at(3 * t + 1), at(3 * t + 2)]
    if (new Set(v).size < 3) continue
    for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) { const k = Math.min(v[a], v[b]) + ',' + Math.max(v[a], v[b]); edges.set(k, (edges.get(k) ?? 0) + 1) }
  }
  let open = 0; for (const n of edges.values()) if (n % 2) open++
  return open < .01 * edges.size
}
const holds = (hull, p) => hull.every(([a, b, c, d]) => a * p[0] + b * p[1] + c * p[2] <= d)
async function shape() {
  const rows = []
  for (const o of [...products, ...props]) {
    const g = await o.read(), tri = g.attributes.position.array, v = Float32Array.from(tri), ix = Uint32Array.from({ length: v.length / 3 }, (_, i) => i)
    g.computeBoundingBox(); const b = g.boundingBox, lo = b.min.toArray(), S = b.getSize(new T.Vector3()).toArray(), next = random(7), inside = insideOf(tri)
    const t = performance.now(), solid = convexPieces(v, ix), ms = performance.now() - t
    if (!solid.pieces.length) { rows.push({ name: o.name, skipped: 'flat' }); continue }
    const toPts = a => Array.from({ length: a.length / 3 }, (_, i) => new T.Vector3(a[3 * i], a[3 * i + 1], a[3 * i + 2])), pieces = solid.pieces.map(p => planes(toPts(p))), hull = [planes(toPts(v))]
    const n = 3000, c = { sure: 0, both: 0, any: 0, hBoth: 0, hAny: 0 }
    for (let i = 0; i < n; i++) {
      const p = lo.map((l, k) => l + next() * S[k]), real = inside(p)
      if (!real.sure) continue
      const a = pieces.some(h => holds(h, p)), one = holds(hull[0], p); c.sure++
      c.both += a && real.in; c.any += a || real.in; c.hBoth += one && real.in; c.hAny += one || real.in
    }
    if (c.sure < .9 * n || !c.any) { rows.push({ name: o.name, skipped: 'no clear inside' }); continue }
    rows.push({ name: o.name, closed: closed(tri), pieces: pieces.length, iou: r3(c.both / c.any), hull: r3(c.hBoth / c.hAny), ms: Math.round(ms) })
  }
  const ok = rows.filter(r => r.iou !== undefined), hollow = ok.filter(r => r.hull < .6)
  console.log(`\nSHAPE  ${ok.length} models, ${rows.length - ok.length} left out. Shared volume, median: pieces ${pct(mid(ok.map(r => r.iou)))}, one hull ${pct(mid(ok.map(r => r.hull)))}`)
  console.log(`       models with much empty space (${hollow.length}): pieces ${pct(mid(hollow.map(r => r.iou)) ?? 0)}, one hull ${pct(mid(hollow.map(r => r.hull)) ?? 0)}. Time, median ${mid(ok.map(r => r.ms))} ms, worst ${Math.max(...ok.map(r => r.ms))} ms`)
  const shut = ok.filter(r => r.closed), empty = shut.filter(r => r.hull < .6)
  console.log(`       closed models only (${shut.length}): pieces ${pct(mid(shut.map(r => r.iou)) ?? 0)}, one hull ${pct(mid(shut.map(r => r.hull)) ?? 0)}; of those with much empty space (${empty.length}): pieces ${pct(mid(empty.map(r => r.iou)) ?? 0)}, one hull ${pct(mid(empty.map(r => r.hull)) ?? 0)}`)
  console.log('       worst:', [...ok].sort((a, b) => a.iou - b.iou).slice(0, 8).map(r => `${r.name} ${r.iou} (hull ${r.hull})`).join(', '))
  return rows
}

// ---------- size and weight: scanned products with known values ----------
async function size() {
  const rows = [], units = [['metres', 1], ['centimetres', 100], ['millimetres', 1000], ['inches', 1 / .0254]]
  for (const o of products) {
    const g = o.read(); g.computeBoundingBox(); const long = Math.max(...g.boundingBox.getSize(new T.Vector3()).toArray())
    for (const named of [true, false]) for (const [unit, k] of units) {
      // A .glb is in metres by definition. Other units arrive in files that do not say, such as .obj.
      const { scene } = await (k === 1 ? open(glb([[named ? o.name : '', g]]), (named ? o.name : 'model') + '.glb') : open(wavefront(g, k), (named ? o.name : 'model') + '.obj')), i = scene.items[0]
      rows.push({ name: o.name, named, unit, size: r3(Math.max(...i.size) / long), ...(unit === 'metres' ? { kg: i.mass, real: o.kg, weight: r3(i.mass / o.kg) } : {}) })
    }
  }
  for (const named of [true, false]) {
    const a = rows.filter(r => r.named === named), w = a.filter(r => r.weight), near = (v, f) => v > 1 / f && v < f
    console.log(`\nSIZE   ${named ? 'with names' : 'no names  '}  within 1.5x of the real size: ` + units.map(([u]) => { const q = a.filter(r => r.unit === u); return `${u} ${q.filter(r => near(r.size, 1.5)).length}/${q.length}` }).join(', '))
    console.log(`WEIGHT ${named ? 'with names' : 'no names  '}  within 2x of the real weight: ${w.filter(r => near(r.weight, 2)).length}/${w.length}, within 5x: ${w.filter(r => near(r.weight, 5)).length}/${w.length}`)
    console.log('       ' + w.map(r => `${r.name} ${r.weight}x`).join(', '))
  }
  return rows
}

// ---------- scenes: published layouts, and tables set with props by a seeded rule ----------
// Is there a level surface right under the middle and four sides of a prop? Decorated and round tables often have none.
function carried(table, x, y, z, w, d) {
  const a = table.attributes.position.array
  return [[0, 0], [.6, 0], [-.6, 0], [0, .6], [0, -.6]].every(([u, v]) => {
    const px = x + u * w / 2 + 1e-6, pz = z + v * d / 2 + 2e-6; let top = -Infinity
    for (let i = 0; i < a.length; i += 9) {
      const ax = a[i] - px, az = a[i + 2] - pz, bx = a[i + 3] - px, bz = a[i + 5] - pz, cx = a[i + 6] - px, cz = a[i + 8] - pz, p = bx * cz - bz * cx, q = cx * az - cz * ax, r = ax * bz - az * bx
      if ((p >= 0 && q >= 0 && r >= 0 || p <= 0 && q <= 0 && r <= 0) && p + q + r) top = Math.max(top, (p * a[i + 1] + q * a[i + 4] + r * a[i + 7]) / (p + q + r))
    }
    return Math.abs(top - y) < .01 * Math.max(w, d)
  })
}
async function scenes() {
  const list = products.length ? layouts(data).map(l => ({ ...l, scale: 1 })) : []
  const has = f => props.filter(p => f.test(p.name)), big = has(/table|desk|counter_straight_[AB]$|crate$|shelf_small|bench/i), small = has(/bowl|plate|mug|cup|jar|pot|pan_|ketchup|mustard|crate_|bottle|book|lamp|ingredient_(tomato|onion|potato|carrot|bun)$|pumpkin|candle|cactus/i)
  for (let s = 0; big.length && s < 8; s++) {
    const next = random(100 + s), pick = a => a[Math.floor(next() * a.length)], base = pick(big), table = await base.read(), things = [{ name: base.name, read: () => table }]
    table.computeBoundingBox(); const b = table.boundingBox, used = []
    table.translate(0, -b.min.y, 0); table.computeBoundingBox()
    for (let tries = 0; tries < 60 && used.length < 5; tries++) {
      const o = pick(small), g = await o.read(); g.computeBoundingBox(); const q = g.boundingBox, S = q.getSize(new T.Vector3()), B = table.boundingBox
      const x = B.min.x + S.x / 2 + next() * (B.max.x - B.min.x - S.x), z = B.min.z + S.z / 2 + next() * (B.max.z - B.min.z - S.z)
      if (!(B.max.x - B.min.x > S.x && B.max.z - B.min.z > S.z) || used.some(u => Math.abs(u.x - x) < (u.w + S.x) / 2 + .05 && Math.abs(u.z - z) < (u.d + S.z) / 2 + .05)) continue
      g.translate(x - (q.min.x + q.max.x) / 2, B.max.y - q.min.y, z - (q.min.z + q.max.z) / 2)
      used.push({ x, z, w: S.x, d: S.z }); things.push({ name: o.name, read: () => g, carried: carried(table, x, B.max.y, z, S.x, S.z) })
    }
    list.push({ name: 'table_' + s, things })
  }
  return list
}
const bare = g => new T.BufferGeometry().setAttribute('position', g.attributes.position)
const floor = all => { const s = all.getSize(new T.Vector3()), c = all.getCenter(new T.Vector3()), w = Math.max(s.x, s.z) * 3, h = .02 * w; return ['Floor', bare(new T.BoxGeometry(w, h, w).toNonIndexed().translate(c.x, all.min.y - h / 2, c.z))] }
async function built(s) {
  const nodes = [], all = new T.Box3()
  for (const t of s.things) if (t.read) { const g = await t.read(); g.computeBoundingBox(); all.union(g.boundingBox); nodes.push([t.name, bare(g)]) }
  return [floor(all), ...nodes]
}
// One unnamed mesh in, separate things out. A thing counts when one found part holds at least 90% of its
// triangles by area and little else.
async function split() {
  const rows = []
  for (const s of await scenes()) {
    const nodes = await built(s), merged = mergeGeometries(nodes.map(n => n[1])), t = performance.now(), { parts } = await unpack([new File([glb([['', merged]])], 'model.glb')], 'things')
    const key = (a, i, o) => [0, 3, 6].map(d => [0, 1, 2].map(k => (a[i + d + k] + o[k]).toFixed(3)).join()).sort().join(' '), owner = new Map()
    nodes.forEach(([, g], n) => { const a = g.attributes.position.array; for (let i = 0; i < a.length; i += 9) owner.set(key(a, i, [0, 0, 0]), n) })
    const area = (a, i) => new T.Triangle(...[0, 3, 6].map(d => new T.Vector3(a[i + d], a[i + d + 1], a[i + d + 2]))).getArea(), share = parts.map(() => new Float64Array(nodes.length)), whole = new Float64Array(nodes.length)
    parts.forEach((p, n) => { const c = p.center.toArray(), v = p.vertices, ix = p.indices, tri = new Float32Array(9); for (let i = 0; i < ix.length; i += 3) { for (let q = 0; q < 3; q++) for (let k = 0; k < 3; k++) tri[3 * q + k] = v[3 * ix[i + q] + k]; const o = owner.get(key(tri, 0, c)); if (o !== undefined) { const A = area(tri, 0); share[n][o] += A; whole[o] += A } } })
    const good = nodes.map((_, o) => share.some(q => q[o] > .9 * whole[o] && q[o] > .9 * sum([...q])))
    rows.push({ name: s.name, things: nodes.length, right: good.filter(Boolean).length, found: parts.length, wrong: nodes.filter((_, i) => !good[i]).map(n => n[0]), ms: Math.round(performance.now() - t) })
  }
  console.log(`\nSPLIT  ${sum(rows.map(r => r.right))}/${sum(rows.map(r => r.things))} things separated correctly from one unnamed mesh, ${rows.filter(r => r.right === r.things && r.found === r.things).length}/${rows.length} scenes perfect`)
  for (const r of rows) console.log(`       ${r.name}: ${r.right}/${r.things}, found ${r.found}${r.wrong.length ? ', wrong: ' + r.wrong.join(', ') : ''}`)
  return rows
}

// ---------- goals: open, ask, search, and confirm at three rates ----------
// Goals from fixed templates and a seeded pick of things, whether or not they are possible.
function templates(scene, actor, next) {
  const count = new Map(); for (const o of scene.items) count.set(o.name, (count.get(o.name) ?? 0) + 1)
  const all = scene.items.filter(o => o !== actor && count.get(o.name) === 1 && Math.max(...o.size) < 2 && !/^floor$/i.test(o.name)), pick = a => a.splice(Math.floor(next() * a.length), 1)[0], n = o => 'the ' + o.name.toLowerCase(), out = []
  const two = f => { const a = [...all]; if (a.length > 1) out.push(f(pick(a), pick(a))) }, one = f => { if (all.length) out.push(f(pick([...all]))) }
  two((a, b) => `Hit ${n(a)} without touching ${n(b)}`); two((a, b) => `Hit ${n(a)} and ${n(b)}`); two((a, b) => `Finish within 30 cm of ${n(a)} without touching ${n(b)}`)
  one(a => `Finish within 15 cm of ${n(a)}`); one(a => `Hit ${n(a)} within 1 second`); one(a => `Stop on ${n(a)}`)
  return out
}
// Props with a level surface right under them. One that is held still because it "tips" or "slides" is our fault.
const shrink = Number(flag('scale') ?? 1)
async function stand() {
  const rows = []
  for (const s of await scenes()) {
    const sure = s.things.filter(t => t.carried)
    if (!sure.length) continue
    const { scene, held, found } = await open(glb(await built(s), shrink)), all = new T.Box3(), box = async t => { const g = await t.read(); g.computeBoundingBox(); return g.boundingBox }
    for (const t of s.things) all.union(await box(t))
    // The opened scene is centred, and in metres.
    const mid = all.getCenter(new T.Vector3())
    for (const t of sure) {
      const q = (await box(t)).getCenter(new T.Vector3()).sub(mid).multiplyScalar(shrink * found.unit), far = o => Math.hypot(o.pos[0] - q.x, o.pos[2] - q.z) + Math.abs(o.pos[1] - q.y - mid.y * shrink * found.unit)
      const o = scene.items.reduce((a, b) => far(b) < far(a) ? b : a)
      rows.push({ scene: s.name, name: t.name, free: o.dynamic, ...(o.dynamic ? {} : { why: held.find(h => h.name === o.name)?.why ?? 'judged fixed' }) })
    }
  }
  console.log(`\nSTAND  ${rows.filter(r => r.free).length} of ${rows.length} props set down on a level surface still stand after two seconds and can move${shrink === 1 ? '' : ', at ' + shrink + ' times the size'}`)
  for (const r of rows) if (!r.free) console.log('       held:', r.scene, '|', r.name, '|', r.why)
  return rows
}
async function goals() { return ask(false) }
async function hard() { return ask(true) }
// Not part of the default run: hours of work. See UNSURE-PROTOCOL.md.
async function unsure() {
  const rows = [], only = flag('scenes')?.split(',')
  let at = 0
  for (const s of await scenes()) {
    const n = at++
    if (only && !only.includes(String(n))) continue
    const { scene, assets } = await open(glb(await built(s)))
    let actor = thrower(scene, assets)
    if (!actor) { actor = ballFor(scene, assets); if (actor) scene.items.push(actor) }
    if (!actor) continue
    const asked = [['suggested', ideas(scene, actor)], ['fixed', templates(scene, actor, random(500 + n))]]
    for (const [kind, list] of asked) for (const goal of new Set(list)) {
      let row; try { row = study(scene, assets, scene.items.indexOf(actor), goal, 1e6 * (n + 1)) } catch (e) { row = { goal, solved: false, error: e.message.slice(0, 120) } }
      rows.push({ scene: s.name, things: scene.items.length, moves: scene.items.filter(o => o.dynamic).length, kind, ...row })
      console.log(JSON.stringify(rows.at(-1)))
      if (flag('out')) writeFileSync(flag('out'), JSON.stringify({ collection: folder, unsure: rows }, null, 1) + '\n')
    }
  }
  return rows
}
async function ask(fixed) {
  const rows = [], budget = Number(flag('budget') ?? 128)
  for (const s of await scenes()) {
    const r = await open(glb((await built(s)))), { scene, assets } = r
    let actor = thrower(scene, assets)
    if (!actor) { actor = ballFor(scene, assets); if (actor) scene.items.push(actor) }
    if (!actor) { rows.push({ scene: s.name, openMs: Math.round(r.ms), goal: null, why: 'nothing to throw' }); continue }
    const asked = fixed ? templates(scene, actor, random(500 + rows.length)) : [...new Set([...ideas(scene, actor), ...scene.items.filter(o => o !== actor && o.dynamic).slice(0, 3).map(o => 'Hit the ' + o.name.toLowerCase())])]
    for (const goal of asked) {
      rows.push({ scene: s.name, openMs: Math.round(r.ms), moves: scene.items.filter(o => o.dynamic).length, goal, ...await solve(scene, assets, scene.items.indexOf(actor), goal, budget, 4, flag('order') ?? 'auto') })
      if (flag('watch')) console.log(JSON.stringify(rows.at(-1)))
    }
  }
  const ok = rows.filter(r => r.solved)
  console.log(`\n${fixed ? 'FIXED GOALS' : 'SUGGESTED GOALS'}  ${ok.length}/${rows.filter(r => r.goal).length} solved and confirmed at 120, 240 and 480 Hz within ${budget} tries. Tries, median ${mid(ok.map(r => r.tries))}. Time to the answer, median ${(mid(ok.map(r => r.ms)) / 1000).toFixed(1)} s`)
  console.log(`OPEN   median ${(mid([...new Map(rows.map(r => [r.scene, r.openMs])).values()]) / 1000).toFixed(1)} s, worst ${(Math.max(...rows.map(r => r.openMs)) / 1000).toFixed(1)} s`)
  const by = Object.groupBy(rows.filter(r => r.goal), r => r.by ?? 'none')
  console.log('ORDER  ' + Object.entries(by).map(([k, v]) => k + ' ' + v.length).join(', '))
  if (fixed) console.log('KIND   ' + Object.entries(Object.groupBy(rows.filter(r => r.goal), r => r.goal.split(' ')[0])).map(([k, v]) => `${k} ${v.filter(r => r.solved).length}/${v.length}`).join(', '))
  for (const r of rows) if (!r.solved) console.log('       not solved:', r.scene, '|', r.goal, '|', r.why)
  return rows
}

await initPhysics()
for (const [name, f] of Object.entries({ shape, size, split, stand, goals, hard, unsure })) if (parts.includes(name)) out[name] = await f()
if (flag('out')) writeFileSync(flag('out'), JSON.stringify({ collection: folder, made: new Date().toISOString(), ...out }, null, 1) + '\n')
