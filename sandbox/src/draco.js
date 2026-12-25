import { gunzipSync } from 'three/addons/libs/fflate.module.js'
import { BufferAttribute, BufferGeometry } from 'three'
import { packed, start } from './draco-engine.js'

// Opens Draco-compressed glTF without a network or a second worker. GLTFLoader calls decodeDracoFile.
let engine
const ready = () => engine ??= start({ wasmBinary: gunzipSync(Uint8Array.from(atob(packed), c => c.charCodeAt(0))) })
const KIND = d => new Map([[Float32Array, d.DT_FLOAT32], [Int8Array, d.DT_INT8], [Int16Array, d.DT_INT16], [Int32Array, d.DT_INT32], [Uint8Array, d.DT_UINT8], [Uint16Array, d.DT_UINT16], [Uint32Array, d.DT_UINT32]])

function decode(d, bytes, ids, types) {
  const decoder = new d.Decoder(), mesh = new d.Mesh(), data = new Int8Array(bytes)
  try {
    if (decoder.GetEncodedGeometryType(data) !== d.TRIANGULAR_MESH) throw Error('This file holds a Draco point cloud, which has no surfaces to simulate.')
    const status = decoder.DecodeArrayToMesh(data, data.byteLength, mesh)
    if (!status.ok() || !mesh.ptr) throw Error('The Draco data in this file is damaged.')
    const copy = (Type, count, fill) => {
      const bytes = count * Type.BYTES_PER_ELEMENT, at = d._malloc(bytes)
      try { fill(bytes, at); return new Type(d.HEAPU8.buffer, at, count).slice() } finally { d._free(at) }
    }
    const geometry = new BufferGeometry(), kind = KIND(d)
    for (const name in ids) {
      const a = decoder.GetAttributeByUniqueId(mesh, ids[name]), Type = globalThis[types[name]], size = a.num_components()
      geometry.setAttribute(name, new BufferAttribute(copy(Type, mesh.num_points() * size, (n, at) => decoder.GetAttributeDataArrayForAllPoints(mesh, a, kind.get(Type), n, at)), size))
    }
    geometry.setIndex(new BufferAttribute(copy(Uint32Array, mesh.num_faces() * 3, (n, at) => decoder.GetTrianglesUInt32Array(mesh, n, at)), 1))
    return geometry
  } finally { d.destroy(mesh); d.destroy(decoder) }
}

export const draco = {
  preload() { return this },
  decodeDracoFile(bytes, done, ids, types, space, fail = () => {}) { ready().then(d => done(decode(d, bytes, ids, types))).catch(fail) },
}
