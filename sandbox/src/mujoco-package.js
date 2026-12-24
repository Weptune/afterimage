import {emptyContext,validateContext} from './context.js'
import {frames,space,coordinates} from './coordinates.js'
import {format} from './interchange.js'

export const runtime='mujoco.native'
function encode(file){
  return new Promise((resolve,reject)=>{
    const reader=new FileReader()
    reader.onload=()=>resolve({name:file.webkitRelativePath||file.name,data:reader.result.split(',')[1]})
    reader.onerror=reject
    reader.readAsDataURL(file)
  })
}
export async function nativeSource(root,companions){
  const all=[root,...companions]
  if(all.length>512||all.reduce((n,f)=>n+f.size,0)>64*1024**2)
    throw Error('Select at most 512 MJCF and companion files totalling up to 64 MiB.')
  const files=await Promise.all(all.map(encode))
  const context=emptyContext()
  context.requires=[runtime]
  context.sources=[{id:'mjcf',kind:'mjcf',name:root.name,frame:frames.mjcf}]
  context.extensions={[runtime]:{root:files[0].name,files}}
  return {world:{format,version:1,space,name:root.name,gravity:[0,0,0],floor:false,entities:[],context}}
}

export function nativePackage(packet){
  const w=packet.world,c=w.context
  if(w.version!==1||w.format!==format||w.space!==space||c?.requires.length!==1||c.requires[0]!==runtime||
    w.entities.length||w.floor||w.systems||packet.assets.size||!c.extensions?.[runtime])
    throw Error('Expected a standalone native MuJoCo world.')
  return c.extensions[runtime]
}

export function portable(packet,info,first,trace){
  const {world}=packet, model=info.model
  const pkg=nativePackage(packet)
  const used=new Set(info.used)
  const ctx=world.context
  const coord=coordinates(frames.mjcf)
  // Preserve source-specific attributes. Rigid links are informational, never
  // standalone Rapier substitutes. The XML remains authoritative for dynamics.
  const nodes=model.bodies.map((b,i)=>{
    const [x,y,z,w,a,c,d]=first.poses[i]
    return {id:'mj-body-'+i,name:b.name,role:'mujoco.body',position:coord.position([x,y,z]),
      orientation:coord.rotation([a,c,d,w]),link:{source:'mjcf',key:String(i),...(i?{parent:'mj-body-'+b.parent}:{})},
      extensions:{mass:b.mass}}
  })
  const context={...ctx,nodes,extensions:{...ctx.extensions,[runtime]:{
    root:pkg.root,files:pkg.files.filter(f=>used.has(f.name.replaceAll('\\','/'))),
    version:model.version,key:trace.key,
    ...(trace.noise_seed!==undefined&&trace.noise_seed!==null?{noise_seed:trace.noise_seed}:{}),
    ctrl:trace.ctrl,final:trace.final,settings:trace.settings,
    ...(trace.scenario?{scenario:trace.scenario}:{}),
    ...(trace.calibration?{calibration:trace.calibration}:{}),
    ...(trace.controller_recipe?{controller_recipe:trace.controller_recipe}:{}),
    ...(trace.policy_provenance?{policy_provenance:trace.policy_provenance}:{}),
    ...(trace.external_policy?{external_policy:trace.external_policy}:{}),
    ...(trace.audit?{audit:trace.audit}:{}),
    joints:model.joints,actuators:model.actuators,sensors:model.sensors}}}
  const out={...world,name:info.name,gravity:coord.position(model.gravity),context}
  validateContext({items:[],context})
  return JSON.stringify({world:out,assets:{sources:[],refs:[]}})
}

export async function nativeRequest(q){
  if(location.protocol!=='http:'||!['localhost','127.0.0.1'].includes(location.hostname))
    throw Error('Native MuJoCo needs the local server. Run npm start in sandbox.')
  const res=await fetch('/api/mujoco',{method:'POST',headers:{'Content-Type':'application/json','X-Afterimage':'mujoco'},
    body:JSON.stringify(q),keepalive:q.op==='close'})
  if(res.status===404)throw Error('Restart the sandbox server to enable native MuJoCo.')
  const data=await res.json()
  if(!res.ok||data.error)throw Error(data.error||'Native request failed.')
  return data
}
