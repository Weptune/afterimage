// Opens a 3D model from disk without a browser, for the assistant server. Reads the file, never writes to it.
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { basename, dirname, extname, isAbsolute, join, resolve } from 'node:path'
import { homedir } from 'node:os'
import { emptyContext } from './src/context.js'
import { placeThings, stem, unpack } from './src/import.js'
import { settle } from './src/settle.js'
import { ballFor, correct, ideas, report, thrower } from './src/opened.js'

const KINDS = ['glb', 'gltf', 'obj', 'stl', 'ply'], MOST = 128 * 1024 ** 2, kind = f => extname(f).slice(1).toLowerCase()

// Pictures need a browser and change nothing about the physics, so they are left out while reading.
function plain(bytes, dir) {
  const glb = bytes.length > 20 && bytes.readUInt32LE(0) === 0x46546c67, n = glb ? bytes.readUInt32LE(12) : 0
  const j = JSON.parse(glb ? bytes.subarray(20, 20 + n) : bytes), rest = glb ? bytes.subarray(20 + n) : null, used = []
  for (const k of ['images', 'textures', 'samplers', 'materials', 'animations', 'skins']) delete j[k]
  for (const m of j.meshes ?? []) for (const p of m.primitives) { delete p.material; if (p.extensions) delete p.extensions.KHR_materials_variants }
  for (const o of j.nodes ?? []) { delete o.skin; if (o.extensions) delete o.extensions.KHR_lights_punctual }
  delete j.extensions
  j.extensionsUsed = j.extensionsRequired = (j.extensionsRequired ?? []).filter(x => /draco|meshopt|quantization/.test(x))
  if (!glb) for (const b of j.buffers ?? []) if (b.uri && !/^data:/i.test(b.uri)) {
    const name = basename(decodeURIComponent(b.uri)), data = readFileSync(join(dir, name)) // only from the same folder
    used.push(new File([data], name))
    b.uri = 'data:application/octet-stream;base64,' + data.toString('base64')
  }
  const text = Buffer.from(JSON.stringify(j)), json = Buffer.concat([text, Buffer.alloc((4 - text.length % 4) % 4, 32)])
  if (!glb && (j.buffers?.length ?? 0) > 1) throw Error('This .gltf uses several data files. Export it as one .glb and try again.')
  if (glb) { const head = Buffer.alloc(20); bytes.copy(head, 0, 0, 20); head.writeUInt32LE(20 + json.length + rest.length, 8); head.writeUInt32LE(json.length, 12); return { data: Buffer.concat([head, json, rest]), used } }
  const uri = j.buffers?.[0]?.uri, bin = uri ? Buffer.from(uri.slice(uri.indexOf(',') + 1), 'base64') : Buffer.alloc(0)
  if (j.buffers?.[0]) delete j.buffers[0].uri
  const t2 = Buffer.from(JSON.stringify(j)), j2 = Buffer.concat([t2, Buffer.alloc((4 - t2.length % 4) % 4, 32)]), b2 = Buffer.concat([bin, Buffer.alloc((4 - bin.length % 4) % 4)])
  const w = (...v) => Buffer.from(new Uint32Array(v).buffer)
  return { data: Buffer.concat([w(0x46546c67, 2, 28 + j2.length + b2.length, j2.length, 0x4e4f534a), j2, w(b2.length, 0x004e4942), b2]), used, glb: true }
}

export async function openModel(file, { size, changes = [], launched } = {}, tick) {
  if (typeof file !== 'string' || !file.trim()) throw Error('Give the full path of the model file.')
  const path = file.startsWith('~') ? join(homedir(), file.slice(1)) : file
  if (!isAbsolute(path)) throw Error('Give the full path of the model file, such as C:\\\\Users\\\\you\\\\room.glb or /home/you/room.glb.')
  if (!KINDS.includes(kind(path))) throw Error(`Afterimage reads ${KINDS.map(k => '.' + k).join(', ')} here. Export the model as .glb, or open the file in the app, which also reads .fbx, .dae and .3mf.`)
  let info
  try { info = statSync(path) } catch { throw Error('No file at ' + resolve(path)) }
  if (!info.isFile()) throw Error('That is not a file: ' + resolve(path))
  if (info.size > MOST) throw Error('This file is larger than 128 MB. Simplify it first.')
  const bytes = readFileSync(path), name = basename(path), gltf = /^gl/.test(kind(path))
  let read, extra = []
  if (gltf) {
    let p
    try { p = plain(bytes, dirname(path)) } catch (e) { throw Error(e.code === 'ENOENT' ? 'A data file that belongs to this .gltf is missing next to it: ' + basename(e.path) : e instanceof SyntaxError || e instanceof RangeError ? 'This is not a readable glTF file.' : e.message) }
    read = new File([p.data], stem(name) + '.glb'); extra = p.used
    const here = new Set(readdirSync(dirname(path)))
    // Keep the pictures with the saved world, so that it looks right in the app.
    if (kind(path) === 'gltf') for (const i of JSON.parse(bytes).images ?? []) if (i.uri && !/^data:/i.test(i.uri)) { const n = basename(decodeURIComponent(i.uri)); if (here.has(n)) extra.push(new File([readFileSync(join(dirname(path), n))], n)) }
  } else read = new File([bytes], name)
  const source = await unpack([read], 'things')
  if (gltf) source.files = [new File([bytes], name), ...extra]
  const { entries, found } = await placeThings(source, kind(path), 'auto', tick), assets = new Map(entries.map(e => [e.item.asset, e.asset]))
  let scene = { name: stem(name), items: entries.map(e => e.item), floor: true, gravity: 9.81 }
  found.held = await settle(scene, assets, tick)
  // Short ids that an assistant can type.
  const ids = new Set()
  for (const o of scene.items) { const base = o.name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '') || 'thing'; let id = base; for (let n = 2; ids.has(id); n++) id = base + '_' + n; ids.add(id); o.id = id }
  scene.context = emptyContext()
  scene.context.warnings.push('Mesh transforms baked. Original scripts, animations, joints and physics are omitted.')
  scene.items.forEach((o, i) => { o.link = { source: 'model', key: String(i) } })
  scene.context.sources.push({ id: 'model', kind: kind(path), name, extensions: { placement: { found: { unit: found.unit, unitName: found.unitName, unitFrom: found.unitFrom, unitSure: found.unitSure, held: found.held } } } })
  const part = ref => { const k = String(ref).toLowerCase(), o = scene.items.find(o => o.id === k) ?? scene.items.find(o => o.name.toLowerCase() === k); if (!o) throw Error(`No part "${ref}". Parts: ${scene.items.slice(0, 60).map(o => o.id).join(', ')}.`); return o }
  if (size || changes.length) scene = correct(scene, { size: size && { id: part(size.part).id, long: size.metres }, things: Object.fromEntries(changes.map(c => [part(c.part).id, { ...(c.moves !== undefined ? { dynamic: c.moves } : {}), ...(c.kg !== undefined ? { mass: c.kg } : {}) }])) })
  let actor = launched === undefined ? thrower(scene, assets) : part(launched), added = false
  if (actor && !actor.dynamic) throw Error(`"${actor.id}" is held still, so it cannot be launched. Set moves to true for it in changes, or launch something else.`)
  if (!actor) {
    actor = ballFor(scene, assets)
    if (!actor) throw Error('There is no clear floor for a ball. Name something in the scene to launch with "launched".')
    actor.id = ids.has('ball') ? 'added_ball' : 'ball'; scene.items.push(actor); added = true
  }
  const said = report(scene, scene.context.sources[0].extensions.placement.found)
  return { scene, assets, actor: scene.items.indexOf(actor), added, said, ideas: ideas(scene, actor) }
}
