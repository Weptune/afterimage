// Generates clean, valid binary glTF 2.0 (.glb) tabletop room scenes for Afterimage Futures.
// Uses pure geometry + materials (no external dependencies, no scripts) so Afterimage's real
// GLB importer + "Work out what can move" pipeline reconstructs every object naturally.
//
// Outputs:
//   sandbox/examples/Tabletop-room.glb        (Table, Back_rail, Side_rail, Ball, Mug, Bowl, Book_wedge)
//   sandbox/examples/Tabletop-room-noball.glb (Same room without Ball -> tests one-click add-ball fallback)
//   sandbox/examples/Tabletop-room-alt.glb    (Alternate layout + renamed objects: Desk, Cushion_wall, Cup, Dish, Notebook, Marble)

import { writeFileSync, mkdirSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const outDir = resolve(here, '..', 'examples')
mkdirSync(outDir, { recursive: true })

function makeBox(w, h, d, ox = 0, oy = 0, oz = 0) {
  const hx = w / 2, hy = h / 2, hz = d / 2
  const faces = [
    // +Z
    { n: [0, 0, 1], v: [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]] },
    // -Z
    { n: [0, 0, -1], v: [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]] },
    // +X
    { n: [1, 0, 0], v: [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]] },
    // -X
    { n: [-1, 0, 0], v: [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]] },
    // +Y
    { n: [0, 1, 0], v: [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]] },
    // -Y
    { n: [0, -1, 0], v: [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]] },
  ]
  const pos = [], norm = [], idx = []
  for (const f of faces) {
    const base = pos.length / 3
    for (const p of f.v) {
      pos.push(p[0] + ox, p[1] + oy, p[2] + oz)
      norm.push(...f.n)
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3)
  }
  return { pos, norm, idx }
}

function makeSphere(r, segW = 20, segH = 14) {
  const pos = [], norm = [], idx = []
  for (let y = 0; y <= segH; y++) {
    const v = y / segH
    const theta = v * Math.PI
    for (let x = 0; x <= segW; x++) {
      const u = x / segW
      const phi = u * Math.PI * 2
      const nx = Math.sin(theta) * Math.cos(phi)
      const ny = Math.cos(theta)
      const nz = Math.sin(theta) * Math.sin(phi)
      pos.push(r * nx, r * ny, r * nz)
      norm.push(nx, ny, nz)
    }
  }
  const stride = segW + 1
  for (let y = 0; y < segH; y++) {
    for (let x = 0; x < segW; x++) {
      const a = y * stride + x
      const b = a + stride
      const c = b + 1
      const d = a + 1
      if (y > 0) idx.push(a, d, b)
      if (y < segH - 1) idx.push(b, d, c)
    }
  }
  return { pos, norm, idx }
}

function makeCylinder(r, h, seg = 20) {
  const pos = [], norm = [], idx = []
  const hy = h / 2
  // Side wall
  for (let i = 0; i <= seg; i++) {
    const a = (i / seg) * Math.PI * 2
    const cx = Math.cos(a), cz = Math.sin(a)
    pos.push(r * cx, -hy, r * cz, r * cx, hy, r * cz)
    norm.push(cx, 0, cz, cx, 0, cz)
  }
  for (let i = 0; i < seg; i++) {
    const b = i * 2
    idx.push(b, b + 1, b + 2, b + 2, b + 1, b + 3)
  }
  // Top & bottom caps
  for (const sign of [1, -1]) {
    const cIdx = pos.length / 3
    pos.push(0, sign * hy, 0)
    norm.push(0, sign, 0)
    for (let i = 0; i <= seg; i++) {
      const a = (i / seg) * Math.PI * 2
      pos.push(r * Math.cos(a), sign * hy, r * Math.sin(a))
      norm.push(0, sign, 0)
    }
    for (let i = 0; i < seg; i++) {
      if (sign > 0) idx.push(cIdx, cIdx + 1 + i + 1, cIdx + 1 + i)
      else idx.push(cIdx, cIdx + 1 + i, cIdx + 1 + i + 1)
    }
  }
  return { pos, norm, idx }
}

// Hollow open-top bowl made from a bottom plate + 4 thick walls (clean convex decomposition + cavity detection!).
function makeOpenBowl(outerW, outerH, outerD, wall = 0.032) {
  const parts = [
    makeBox(outerW, wall, outerD, 0, -outerH / 2 + wall / 2, 0),
    makeBox(outerW, outerH - wall, wall, 0, wall / 2, outerD / 2 - wall / 2),
    makeBox(outerW, outerH - wall, wall, 0, wall / 2, -outerD / 2 + wall / 2),
    makeBox(wall, outerH - wall, outerD - 2 * wall, outerW / 2 - wall / 2, wall / 2, 0),
    makeBox(wall, outerH - wall, outerD - 2 * wall, -outerW / 2 + wall / 2, wall / 2, 0),
  ]
  return mergeParts(parts)
}

function makeWedge(w, h, d) {
  const hx = w / 2, hy = h / 2, hz = d / 2
  // Ramp rising from +X (low) to -X (high) or -X (low) to +X (high): low at -X, high at +X
  const p0 = [-hx, -hy, -hz], p1 = [hx, -hy, -hz], p2 = [hx, hy, -hz]
  const p3 = [-hx, -hy, hz], p4 = [hx, -hy, hz], p5 = [hx, hy, hz]
  const tris = [
    // bottom
    [p0, p3, p4], [p0, p4, p1],
    // back (+X)
    [p1, p4, p5], [p1, p5, p2],
    // slope
    [p0, p2, p5], [p0, p5, p3],
    // -Z tri
    [p0, p1, p2],
    // +Z tri
    [p3, p5, p4],
  ]
  const pos = [], norm = [], idx = []
  for (const [a, b, c] of tris) {
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2]
    const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2]
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
    const l = Math.hypot(nx, ny, nz) || 1
    nx /= l; ny /= l; nz /= l
    const base = pos.length / 3
    pos.push(...a, ...b, ...c)
    norm.push(nx, ny, nz, nx, ny, nz, nx, ny, nz)
    idx.push(base, base + 1, base + 2)
  }
  return { pos, norm, idx }
}

function mergeParts(parts) {
  const pos = [], norm = [], idx = []
  for (const p of parts) {
    const base = pos.length / 3
    pos.push(...p.pos)
    norm.push(...p.norm)
    for (const k of p.idx) idx.push(base + k)
  }
  return { pos, norm, idx }
}

function buildGlb(objects) {
  const chunks = []
  const bufferViews = []
  const accessors = []
  const meshes = []
  const materials = []
  const nodes = []
  let byteOffset = 0

  function appendBuf(typedArray, target) {
    const buf = Buffer.from(typedArray.buffer, typedArray.byteOffset, typedArray.byteLength)
    const pad = (4 - (buf.length % 4)) % 4
    const bvIndex = bufferViews.length
    bufferViews.push({ buffer: 0, byteOffset, byteLength: buf.length, ...(target ? { target } : {}) })
    chunks.push(buf)
    if (pad) chunks.push(Buffer.alloc(pad))
    byteOffset += buf.length + pad
    return bvIndex
  }

  for (const obj of objects) {
    const matIdx = materials.length
    materials.push({
      name: obj.name + '_mat',
      pbrMetallicRoughness: {
        baseColorFactor: [...obj.color, 1],
        metallicFactor: obj.metallic ?? 0.05,
        roughnessFactor: obj.roughness ?? 0.65,
      },
    })

    const posArr = new Float32Array(obj.geom.pos)
    const normArr = new Float32Array(obj.geom.norm)
    const idxArr = new Uint16Array(obj.geom.idx)

    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity]
    for (let i = 0; i < posArr.length; i += 3) {
      for (let k = 0; k < 3; k++) {
        min[k] = Math.min(min[k], posArr[i + k])
        max[k] = Math.max(max[k], posArr[i + k])
      }
    }

    const posBv = appendBuf(posArr, 34962)
    const normBv = appendBuf(normArr, 34962)
    const idxBv = appendBuf(idxArr, 34963)

    const posAcc = accessors.length
    accessors.push({ bufferView: posBv, componentType: 5126, count: posArr.length / 3, type: 'VEC3', min, max })
    const normAcc = accessors.length
    accessors.push({ bufferView: normBv, componentType: 5126, count: normArr.length / 3, type: 'VEC3' })
    const idxAcc = accessors.length
    accessors.push({ bufferView: idxBv, componentType: 5123, count: idxArr.length, type: 'SCALAR' })

    const meshIdx = meshes.length
    meshes.push({
      name: obj.name,
      primitives: [{ attributes: { POSITION: posAcc, NORMAL: normAcc }, indices: idxAcc, material: matIdx }],
    })
    nodes.push({
      name: obj.name,
      mesh: meshIdx,
      translation: obj.pos,
      ...(obj.rotQuat ? { rotation: obj.rotQuat } : {}),
    })
  }

  const bin = Buffer.concat(chunks)
  const gltf = {
    asset: { version: '2.0', generator: 'Afterimage Futures Tabletop Generator' },
    scene: 0,
    scenes: [{ name: 'TabletopRoom', nodes: nodes.map((_, i) => i) }],
    nodes,
    meshes,
    materials,
    buffers: [{ byteLength: bin.length }],
    bufferViews,
    accessors,
  }
  const jsonText = JSON.stringify(gltf)
  const jsonPad = (4 - (Buffer.byteLength(jsonText) % 4)) % 4
  const jsonBuf = Buffer.from(jsonText + ' '.repeat(jsonPad), 'utf8')
  const totalLen = 12 + 8 + jsonBuf.length + 8 + bin.length
  const header = Buffer.alloc(12)
  header.writeUInt32LE(0x46546c67, 0) // glTF
  header.writeUInt32LE(2, 4)
  header.writeUInt32LE(totalLen, 8)
  const jsonChunkHead = Buffer.alloc(8)
  jsonChunkHead.writeUInt32LE(jsonBuf.length, 0)
  jsonChunkHead.writeUInt32LE(0x4e4f534a, 4) // JSON
  const binChunkHead = Buffer.alloc(8)
  binChunkHead.writeUInt32LE(bin.length, 0)
  binChunkHead.writeUInt32LE(0x004e4942, 4) // BIN
  return Buffer.concat([header, jsonChunkHead, jsonBuf, binChunkHead, bin])
}

// Primary tabletop room: table rests solidly on the floor (y=0..0.08, top at y=0.08 m)
// so nothing floats regardless of dynamic/fixed classification.
// Multiple distinct solutions exist to "Get the ball into the bowl without touching the mug":
//   1. High arc over the Mug directly into the Bowl
//   2. Bank shot off the Back_rail around the Mug into the Bowl
//   3. Side bounce / bank off the Book_wedge or Front_rail around the Mug
const tableTop = 0.08
const primaryObjects = [
  { name: 'Table', geom: makeBox(3.2, 0.08, 1.8), pos: [0, tableTop - 0.04, 0], color: [0.64, 0.50, 0.36], roughness: 0.75 },
  { name: 'Back_rail', geom: makeBox(3.1, 0.34, 0.07), pos: [0, tableTop + 0.17, -0.84], color: [0.46, 0.38, 0.31], roughness: 0.6 },
  { name: 'Front_rail', geom: makeBox(3.1, 0.24, 0.07), pos: [0, tableTop + 0.12, 0.84], color: [0.46, 0.38, 0.31], roughness: 0.6 },
  { name: 'Book_wedge', geom: makeWedge(0.46, 0.18, 0.34), pos: [-0.35, tableTop + 0.09, 0.44], color: [0.23, 0.45, 0.62], roughness: 0.65 },
  { name: 'Mug', geom: makeCylinder(0.085, 0.22, 22), pos: [0.02, tableTop + 0.11, 0.0], color: [0.85, 0.32, 0.24], roughness: 0.4 },
  { name: 'Bowl', geom: makeOpenBowl(0.48, 0.16, 0.48, 0.036), pos: [0.95, tableTop + 0.08, 0.02], color: [0.16, 0.60, 0.49], roughness: 0.45 },
  { name: 'Coaster_block', geom: makeBox(0.16, 0.12, 0.16), pos: [0.55, tableTop + 0.06, 0.52], color: [0.78, 0.64, 0.28], roughness: 0.65 },
  { name: 'Ball', geom: makeSphere(0.055, 20, 14), pos: [-1.05, tableTop + 0.056, 0.0], color: [0.94, 0.42, 0.12], roughness: 0.35 },
]

// Variant without ball (to test automatic one-click ball addition on imported scenes)
const noBallObjects = primaryObjects.filter(o => o.name !== 'Ball')

// Alternate layout + completely renamed objects (zero hard-coded names!)
const altObjects = [
  { name: 'Tabletop', geom: makeBox(3.0, 0.08, 1.7), pos: [0, tableTop - 0.04, 0], color: [0.55, 0.52, 0.48], roughness: 0.75 },
  { name: 'Cushion_wall', geom: makeBox(2.9, 0.32, 0.07), pos: [0, tableTop + 0.16, 0.78], color: [0.35, 0.42, 0.52], roughness: 0.55 },
  { name: 'Back_ledge', geom: makeBox(2.9, 0.24, 0.07), pos: [0, tableTop + 0.12, -0.78], color: [0.35, 0.42, 0.52], roughness: 0.55 },
  { name: 'Cup', geom: makeCylinder(0.08, 0.21, 22), pos: [-0.05, tableTop + 0.105, -0.04], color: [0.76, 0.25, 0.42], roughness: 0.4 },
  { name: 'Dish', geom: makeOpenBowl(0.46, 0.15, 0.46, 0.035), pos: [0.88, tableTop + 0.075, -0.06], color: [0.22, 0.50, 0.76], roughness: 0.45 },
  { name: 'Notebook', geom: makeWedge(0.42, 0.16, 0.32), pos: [-0.25, tableTop + 0.08, -0.46], color: [0.32, 0.58, 0.36], roughness: 0.65 },
  { name: 'Marble', geom: makeSphere(0.052, 20, 14), pos: [-1.02, tableTop + 0.053, -0.02], color: [0.92, 0.64, 0.14], roughness: 0.3 },
]

writeFileSync(resolve(outDir, 'Tabletop-room.glb'), buildGlb(primaryObjects))
writeFileSync(resolve(outDir, 'Tabletop-room-noball.glb'), buildGlb(noBallObjects))
writeFileSync(resolve(outDir, 'Tabletop-room-alt.glb'), buildGlb(altObjects))
console.log('Generated Tabletop-room.glb, Tabletop-room-noball.glb, Tabletop-room-alt.glb in', outDir)
