// Interchange documents contain JSON only. Decoded meshes live in a separate map.
// Local body order is retained for deterministic replay, references always use IDs.
import {space,vector,degrees,orientation} from './coordinates.js'
import {fields,validateContext} from './context.js'
import {packAssets,unpackAssets} from './import.js'
import {validate} from './document.js'
import {syncLiveApertures} from './apertures.js'

export const format='afterimage-world'
const optional=(o,k)=>o[k]===undefined?{}:{[k]:o[k]}
export function describe(scene){
  const entities=scene.items.map(i=>({
    id:i.id,name:i.name,position:i.pos,orientation:orientation(i.rot),...optional(i,'link'),
    shape:{kind:i.kind,size:i.size,...optional(i,'asset'),...optional(i,'box'),...optional(i,'pieces'),...optional(i,'cavity')},
    body:{dynamic:i.dynamic,mass:i.mass,friction:i.friction,restitution:i.bounce,velocity:i.vel,
      ...(i.spin===undefined?{}:{angularVelocity:i.spin}),...(i.drag===undefined?{}:{angularDamping:i.drag}),...optional(i,'spread')},
    appearance:{color:i.color,...optional(i,'detail')}
  }))
  return structuredClone({format,version:1,space,name:scene.name,gravity:[0,-scene.gravity,0],floor:scene.floor,
    entities,...optional(scene,'systems'),...optional(scene,'context')})
}

export function project(world,assets){
  fields(world,['format','version','space','name','gravity','floor','entities','systems','context'],'world')
  if(world.format!==format||world.version!==1||world.space!==space)throw Error('Unsupported world version or coordinate convention.')
  if(!vector(world.gravity)||world.gravity[0]||world.gravity[2])throw Error('The sandbox requires vertical gravity.')
  if(!Array.isArray(world.entities)||world.entities.length>1500)throw Error('Expected at most 1,500 rigid entities.')
  const items=world.entities.map(e=>{
    fields(e,['id','name','position','orientation','shape','body','appearance','link'],'entity')
    const {shape,body,appearance}=e
    fields(shape,['kind','size','asset','box','pieces','cavity'],'shape')
    fields(body,['dynamic','mass','friction','restitution','velocity','angularVelocity','angularDamping','spread'],'body')
    fields(appearance,['color','detail'],'appearance')
    if(typeof e.id!=='string'||!e.id||typeof shape.kind!=='string'||
      (shape.kind==='Mesh'?typeof shape.asset!=='string'||!shape.asset:shape.asset!==undefined||shape.box!==undefined||shape.pieces!==undefined)||
      [shape.box,shape.pieces].some(v=>v!==undefined&&typeof v!=='boolean'))throw Error('Invalid entity or mesh reference.')
    return {id:e.id,name:e.name,pos:e.position,rot:degrees(e.orientation),...shape,...appearance,
      dynamic:body.dynamic,mass:body.mass,friction:body.friction,bounce:body.restitution,vel:body.velocity,
      ...(body.angularVelocity===undefined?{}:{spin:body.angularVelocity}),...(body.angularDamping===undefined?{}:{drag:body.angularDamping}),...optional(body,'spread'),...optional(e,'link')}
  })
  const scene=structuredClone({name:world.name,gravity:-world.gravity[1],floor:world.floor,items,
    ...optional(world,'systems'),...optional(world,'context')})
  validate(scene,assets)
  syncLiveApertures(scene)
  return scene
}

export async function serializeWorld(scene,assets){
  validate(scene,assets)
  return JSON.stringify({world:describe(scene),assets:await packAssets(scene,assets)})
}
export async function readWorld(data){
  fields(data,['world','assets'],'world package')
  if(data.world?.format!==format||data.world.version!==1)throw Error('Unsupported Afterimage interchange version.')
  fields(data.assets,['sources','refs'],'asset table')
  const assets=await unpackAssets(data.assets)
  return {world:data.world,assets}
}

// A backend can inspect requirements before deciding whether to run a scene.
export function report(world){
  if(!Array.isArray(world?.entities))throw Error('Expected a world with rigid entities.')
  const ctx=world.context
  validateContext({items:world.entities,context:ctx})
  const warnings=[...(ctx?.warnings??[])]
  if(ctx?.nodes.length)warnings.push('Passive nodes are preserved without rendering or simulation.')
  if(ctx?.tracks.length||ctx?.actions.length)warnings.push('Recordings are retained as evidence. Play uses the starting state.')
  return {sources:ctx?.sources.map(s=>s.kind)??[],warnings,requires:ctx?.requires??[],
    entities:world.entities.length,passive:ctx?.nodes.length??0,tracks:ctx?.tracks.length??0,actions:ctx?.actions.length??0}
}
