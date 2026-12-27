// Reads other people's models into plain triangles for the benchmark. Nothing here is used by the app.
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { basename, join } from 'node:path'
import * as T from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'

const bake = root => {
  root.updateMatrixWorld(true)
  const list = []
  root.traverse(o => { if (o.isMesh) { const g = new T.BufferGeometry().setAttribute('position', o.geometry.attributes.position.clone()); if (o.geometry.index) g.setIndex(o.geometry.index.clone()); const flat = g.index ? g.toNonIndexed() : g; const p = flat.attributes.position, plain = new T.BufferGeometry().setAttribute('position', new T.BufferAttribute(Float32Array.from({ length: p.count * 3 }, (_, i) => p.getComponent(i / 3 | 0, i % 3)), 3)); list.push(plain.applyMatrix4(o.matrixWorld)) } })
  return mergeGeometries(list)
}
// The file without its pictures, which need a browser. Names and layout stay.
export function plain(path) {
  const file = readFileSync(path), glb = file.readUInt32LE(0) === 0x46546c67, cut = glb && 20 + file.readUInt32LE(12)
  const j = JSON.parse(glb ? file.subarray(20, cut).toString() : file.toString())
  for (const k of ['images', 'textures', 'samplers', 'materials', 'animations', 'skins', 'extensions']) delete j[k]
  // How the triangles are packed still matters. How they look does not.
  j.extensionsUsed = j.extensionsRequired = (j.extensionsRequired ?? []).filter(x => /draco|meshopt|quantization/.test(x))
  for (const n of j.nodes) { delete n.skin; delete n.extensions }
  for (const m of j.meshes) for (const p of m.primitives) { delete p.material; p.attributes = { POSITION: p.attributes.POSITION } }
  if (j.buffers.length !== 1) throw Error('one buffer expected')
  const { uri } = j.buffers[0], bin = glb ? file.subarray(cut + 8) : uri.startsWith('data:') ? Buffer.from(uri.split(',')[1], 'base64') : readFileSync(join(path, '..', decodeURIComponent(uri)))
  delete j.buffers[0].uri
  return pack(j, bin)
}
export async function gltf(path) {
  return bake((await new GLTFLoader().parseAsync(plain(path), '')).scene)
}
// A .glb file from its two parts.
export function pack(json, bin) {
  const pad = (b, fill) => Buffer.concat([b, Buffer.alloc((4 - b.length % 4) % 4, fill)]), t = pad(Buffer.from(JSON.stringify(json)), 32), d = pad(Buffer.from(bin), 0), w = (...n) => Buffer.from(new Uint32Array(n).buffer)
  const all = Buffer.concat([w(0x46546c67, 2, 28 + t.length + d.length, t.length, 0x4e4f534a), t, w(d.length, 0x004e4942), d])
  return all.buffer.slice(all.byteOffset, all.byteOffset + all.length)
}
export const obj = path => bake(new OBJLoader().parse(readFileSync(path, 'utf8')))
const UP = new T.Matrix4().makeRotationX(-Math.PI / 2) // these files have z up

export function ycb(root) {
  const at = join(root, 'pybullet-object-models/pybullet_object_models/ycb_objects')
  return readdirSync(at).filter(d => d.startsWith('Ycb')).sort().map(d => ({
    name: d.slice(3), kg: Number(readFileSync(join(at, d, 'model.urdf'), 'utf8').match(/<mass value="([\d.]+)"/)[1]),
    read: () => obj(join(at, d, readdirSync(join(at, d)).find(f => /^textured.*\.obj$/.test(f)))).applyMatrix4(UP),
  }))
}
export function kaykit(root, folder) {
  const find = d => readdirSync(d, { withFileTypes: true }).flatMap(e => e.isDirectory() ? e.name === '.git' ? [] : find(join(d, e.name)) : /\.(gltf|glb)$/.test(e.name) ? [join(d, e.name)] : [])
  const at = join(root, folder)
  return existsSync(at) ? find(at).sort().map(p => ({ name: basename(p).replace(/(\.gltf|\.glb)+$/, ''), read: () => gltf(p) })) : []
}
// The published GRASPA layouts: which object stands where, in metres.
export function layouts(root) {
  const all = new Map(ycb(root).map(o => ['Ycb' + o.name, o])), at = join(root, 'pybullet-object-models/pybullet_object_models/graspa_layouts')
  return [0, 1, 2].map(n => {
    const text = readFileSync(join(at, `layout_${n}.sdf`), 'utf8')
    return { name: 'graspa_' + n, things: [...text.matchAll(/<model name="([^"]+)">\s*<pose[^>]*>([^<]+)<\/pose>/g)].map(([, id, pose]) => {
      const v = pose.trim().split(/\s+/).map(Number), m = new T.Matrix4().makeRotationFromEuler(new T.Euler(v[3], v[4], v[5], 'ZYX')).setPosition(v[0], v[1], v[2])
      const o = all.get(id.replace(/_\d+$/, ''))
      // Undo our y-up turn, place the object as the layout says, then turn the whole layout.
      return { name: o?.name ?? id, read: o && (() => o.read().applyMatrix4(new T.Matrix4().multiplyMatrices(UP, m).multiply(UP.clone().invert()))) }
    }) }
  })
}
