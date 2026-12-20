import { validate as validateBodies, packAssets, unpackAssets } from './import.js'
import { extended, validateSystems } from './systems.js'
import { validateContext } from './context.js'

export function validate(scene,assets){
  validateBodies(scene,assets)
  validateSystems(scene)
  validateContext(scene)
  if(scene.context?.requires.length)throw Error('Needs an external runtime for '+scene.context.requires.join(', ')+'.')
}

export async function serialize(scene,assets){
  validate(scene,assets)
  // Bump the envelope so older readers cannot silently omit constraints.
  const afterimage=scene.context?3:extended(scene)?2:1
  return JSON.stringify({afterimage,scene,...await packAssets(scene,assets)})
}

export async function deserialize(file){
  return readDocument(JSON.parse(await file.text()))
}

export async function readDocument(data){
  if(![1,2,3].includes(data?.afterimage)||!Array.isArray(data.scene?.items))throw Error('Unsupported Afterimage world version.')
  if(data.afterimage<3&&data.scene.context!==undefined)throw Error('World context requires Afterimage version 3.')
  if(data.afterimage===1&&extended(data.scene))throw Error('World systems require Afterimage version 2.')
  const assets=await unpackAssets(data)
  validate(data.scene,assets)
  return {scene:data.scene,assets}
}
