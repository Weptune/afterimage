// Repacks the Draco decoder that comes with three.js into one module that works offline, in a page and in
// Node. Run it again after updating three: node make-draco.mjs
import { readFileSync, writeFileSync } from 'node:fs'
import { gzipSync } from 'node:zlib'
const at = 'node_modules/three/examples/jsm/libs/draco/gltf/', wasm = gzipSync(readFileSync(at + 'draco_decoder.wasm'), { level: 9 }).toString('base64')
writeFileSync('src/draco-engine.js', `// Made by make-draco.mjs from the copy in three.js. Do not edit.
// Draco 3D data compression, Copyright 2016 The Draco Authors, Apache License 2.0. See licenses/draco.txt.
export const packed = '${wasm}'
export const start = (function (process, require, module, exports, define) {
${readFileSync(at + 'draco_wasm_wrapper.js', 'utf8')}
return DracoDecoderModule })()
`)
