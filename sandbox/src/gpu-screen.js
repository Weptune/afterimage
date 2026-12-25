// GPU previews order the launches that Rapier checks. A preview can never be
// a result. Everything the explorer lists or replays comes from Rapier.
import {Quaternion,Euler,Vector3} from 'three'
import {halton} from './branches.js'
import {planner,bestFirst} from './planner.js'
import {measurements} from './measure.js'
import {rad} from './physics.js'

const frames=12
const maxTriangles=300000
const boxFaces=[0,2,1,1,2,3,4,5,6,5,7,6,0,1,4,1,5,4,2,6,3,3,6,7,0,4,2,2,4,6,1,3,5,3,7,5]

// Null when the preview can represent this scene and goal, otherwise the reason.
export function screenReason(world,goal,assets){
  const moving=world.items.filter(o=>o.dynamic),fixed=world.items.filter(o=>!o.dynamic)
  if(moving.some(o=>o.kind!=='Ball'||o.asset))return 'only balls can move'
  if(moving.some(o=>o.drag!==undefined&&o.drag!==.08))return 'rolling drag needs Rapier'
  if(moving.length>8)return 'at most eight balls can move'
  if(fixed.length>256)return 'at most 256 fixed objects are supported'
  if(world.systems&&Object.values(world.systems).some(v=>v?.length))return 'joints, zones and controllers need Rapier'
  const odd=fixed.find(o=>!o.asset&&['Ball','Cylinder','Cone'].includes(o.kind))
  if(odd)return 'fixed '+odd.kind.toLowerCase()+' shapes are not supported'
  const count=fixed.reduce((n,o)=>n+(!o.box&&assets.get(o.asset)?assets.get(o.asset).indices.length/3:12),0)
  if(count>maxTriangles)return 'the fixed geometry exceeds 300,000 triangles'
  if(goal.rules.some(r=>r.kind==='on'))return 'resting on an object needs a Rapier contact'
  if(goal.rules.some(r=>r.edge))return 'distance between surfaces needs Rapier'
  if(goal.rules.some(r=>r.kind==='topple'))return 'tilt goals need Rapier'
  return null
}

const encode=a=>{
  const bytes=new Uint8Array(a.buffer,a.byteOffset,a.byteLength)
  let text=''
  for(let i=0;i<bytes.length;i+=32768)text+=String.fromCharCode(...bytes.subarray(i,i+32768))
  return btoa(text)
}
const decode=(text,Type)=>{
  const raw=atob(text),bytes=new Uint8Array(raw.length)
  for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i)
  return new Type(bytes.buffer)
}

// Same collider geometry as physics.js, in world space.
function solid(item,asset){
  const [w,h,d]=item.size
  if(asset){
    const vertices=asset.vertices.slice()
    for(let i=0;i<vertices.length;i++)vertices[i]*=item.size[i%3]/asset.size[i%3]
    return [vertices,asset.indices]
  }
  if(item.kind==='Ramp')return [[-w/2,-h/2,-d/2,-w/2,h/2,-d/2,w/2,-h/2,-d/2,-w/2,-h/2,d/2,-w/2,h/2,d/2,w/2,-h/2,d/2],
    [0,1,2,3,5,4,0,2,3,2,5,3,0,3,1,1,3,4,1,4,2,2,4,5]]
  const vertices=[]
  for(const x of [-w/2,w/2])for(const y of [-h/2,h/2])for(const z of [-d/2,d/2])vertices.push(x,y,z)
  return [vertices,boxFaces]
}

export function screenScene(world,assets){
  const items=world.items.map((o,i)=>[o,i])
  const balls=items.filter(([o])=>o.dynamic),fixed=items.filter(([o])=>!o.dynamic)
  const parts=fixed.map(([o])=>solid(o,o.box?null:assets.get(o.asset)))
  const vertices=new Float32Array(parts.reduce((n,p)=>n+p[0].length,0))
  const triangles=parts.reduce((n,p)=>n+p[1].length/3,0)
  const indices=new Uint32Array(3*triangles),owner=new Uint16Array(triangles)
  const v=new Vector3(),q=new Quaternion()
  let at=0,tri=0
  parts.forEach(([points,faces],j)=>{
    const item=fixed[j][0]
    q.setFromEuler(new Euler(...item.rot.map(a=>a*rad),'XYZ'))
    for(let i=0;i<faces.length;i++)indices[3*tri+i]=faces[i]+at/3
    owner.fill(j,tri,tri+faces.length/3)
    tri+=faces.length/3
    for(let i=0;i<points.length;i+=3){
      v.set(points[i],points[i+1],points[i+2]).applyQuaternion(q).toArray(vertices,at)
      vertices[at++]+=item.pos[0];vertices[at++]+=item.pos[1];vertices[at++]+=item.pos[2]
    }
  })
  return {
    balls:balls.map(([,i])=>i),fixed:fixed.map(([,i])=>i),
    payload:{gravity:world.gravity,floor:world.floor?[.65,0]:null,
      balls:balls.map(([o])=>({radius:o.size[0]/2,mass:o.mass,friction:o.friction,bounce:o.bounce,
        pos:o.pos,vel:o.vel,spin:o.spin??[0,0,0]})),
      materials:fixed.map(([o])=>[o.friction,o.bounce]),
      vertices:encode(vertices),indices:encode(indices),owner:encode(owner)}
  }
}

// Score predicted motion with the evaluator that judges Rapier's motion.
export function predictedRows(world,goal,scene,reply,actions,seconds){
  const n=scene.balls.length,samples=frames*seconds+1,width=scene.fixed.length+n
  const via=goal.rules.find(r=>r.via!=null),rows=via?2:1
  const positions=decode(reply.positions,Float32Array),hits=decode(reply.hits,Uint16Array)
  if(reply.version!==1||reply.verified!==false||!(reply.count>0&&reply.count<=actions.length)||
     positions.length!==reply.count*samples*n*3||hits.length!==reply.count*rows*width||!positions.every(Number.isFinite))
    throw Error('Invalid preview response.')
  const column=new Map([...scene.fixed.map((i,j)=>[i,j]),...scene.balls.map((i,j)=>[i,scene.fixed.length+j])])
  const slot=new Map(scene.balls.map((i,j)=>[i,j])),source=slot.get(goal.actor)
  let base=0
  const ball=j=>({x:positions[base+3*j],y:positions[base+3*j+1],z:positions[base+3*j+2]})
  const point=i=>ball(slot.get(i)),upright={x:0,y:0,z:0,w:1}
  // Build each body once. Scoring reads them hundreds of thousands of times.
  const bodies=world.items.map((o,i)=>{
    const [x,y,z]=o.pos,still={x,y,z},j=slot.get(i)
    return {translation:j==null?()=>still:()=>ball(j),rotation:()=>upright}
  })
  const view={getCollider:i=>({parent:()=>bodies[i]})}
  const frozen={goal,colliders:world.items.map((_,i)=>[i,i])}
  return actions.slice(0,reply.count).map((action,k)=>{
    base=k*samples*n*3
    const start=point(goal.actor),metrics=measurements(frozen,view)
    const path=new Float32Array(samples*3)
    let height=0
    for(let t=0;t<samples;t++){
      const p=point(goal.actor)
      metrics.sample(p)
      path[3*t]=p.x;path[3*t+1]=p.y;path[3*t+2]=p.z
      height=Math.max(height,p.y-start.y)
      if(t<samples-1)base+=3*n
    }
    const at=k*rows*width,contacts=[]
    for(const [i,j] of column)if(i!==goal.actor&&hits[at+j])contacts.push([i,hits[at+j]])
    contacts.sort((a,b)=>a[1]-b[1])
    const last=point(goal.actor)
    const row={...action,hits:contacts,height,distance:Math.hypot(last.x-start.x,last.z-start.z),path}
    row.score=metrics.evaluate(row,last,via?hits[at+width+column.get(via.target)]||null:null)
    return row
  })
}

const signature=v=>v.map(x=>Math.fround(x)||0).join('/')

// The guided planner's opening moves, then an even sweep of the launch limits.
export function screenCandidates(world,goal,p,count){
  const original=world.items[goal.actor].vel
  const plan=planner(world,goal,{...p,count:1024})
  const actions=[],seen=new Set()
  const add=vel=>{
    const key=signature(vel)
    if(actions.length>=count||seen.has(key))return
    seen.add(key)
    actions.push({id:actions.length,vel})
  }
  add([...original])
  for(const a of plan(0,[]).slice(1))add(a.vel)
  for(let k=1024;actions.length<count&&k<8*count+1024;k++){
    const speed=p.min+(p.max-p.min)*halton(k,2)
    const angle=(p.heading+(halton(k,3)*2-1)*p.spread)*rad
    add([Math.cos(angle)*speed,p.down+(p.up-p.down)*halton(k,5),Math.sin(angle)*speed])
  }
  // Refine around predicted successes. Skip repeats of anything already previewed.
  return {actions,refine:(round,rows)=>{
    const first=rows.length
    return plan(round,rows).filter(a=>{
      const key=signature(a.vel)
      return !seen.has(key)&&seen.add(key)
    }).map((a,j)=>({id:first+j,vel:a.vel}))
  }}
}

// The explorer's own order. Weighting each launch by how its neighbours did
// was no better on the development requests.
export const shortlist=(rows,limit)=>rows.filter(r=>r.id).sort(bestFirst).slice(0,limit)

// Spend half the Rapier budget on the shortlist. If none of it works, the preview
// is wrong about this scene, so refine around the real results instead.
// Launches in done already ran in Rapier and count towards the budget.
export function checkPlan(world,goal,p,previews,done=[]){
  const ran=new Set(done.map(r=>signature(r.vel))),from=Math.max(1,...done.map(r=>r.id+1))
  const list=shortlist(previews.filter(r=>!ran.has(signature(r.vel))),p.count-Math.max(1,done.length))
  const half=Math.ceil(list.length/2)
  const byId=new Map(list.map((r,i)=>[from+i,r]))
  const actions=list.map((r,i)=>({id:from+i,vel:r.vel}))
  return {previews:byId,plan(round,rows=[]){
    if(round===0)return [...(done.length?[]:[{id:0,vel:[...world.items[goal.actor].vel]}]),...actions.slice(0,half)]
    if(round>1||half===list.length)return null
    const rest=actions.slice(half)
    if(rows.some(r=>r.id&&r.score.pass))return rest
    for(const a of rest)byId.delete(a.id)
    const tried=new Set(rows.map(r=>signature(r.vel)))
    return planner(world,goal,p,[],rest.length)(1,rows).filter(a=>!tried.has(signature(a.vel)))
      .map((a,j)=>({id:from+half+j,vel:a.vel}))
  }}
}

let registered=null
async function post(body,signal){
  const response=await fetch('/api/screen',{method:'POST',signal,
    headers:{'Content-Type':'application/json','X-Afterimage':'screen'},body:JSON.stringify(body)})
  const reply=await response.json()
  if(!response.ok||reply.error)throw Error(reply.error||'GPU previews are unavailable.')
  return reply
}

// Preview, refine twice on predicted outcomes, and return every preview.
export async function previewLaunches(world,goal,assets,p,signal,send=post){
  const scene=screenScene(world,assets),{seconds}=p
  const key=JSON.stringify(scene.payload)
  const register=async()=>{registered={key,...await send({op:'register',scene:scene.payload},signal)}}
  if(registered?.key!==key)await register()
  const via=goal.rules.find(r=>r.via!=null)
  const contacts=[goal.actor,...(via?[via.via]:[])].map(i=>scene.balls.indexOf(i))
  if(contacts.includes(-1))throw Error('A relay must be a moving ball.')
  async function screen(actions){
    const ask=()=>send({op:'screen',scene:registered.scene,source:contacts[0],rows:contacts,seconds,
      launches:encode(new Float32Array(actions.flatMap(a=>a.vel)))},signal)
    let reply=await ask()
    if(reply.stale){
      await register()
      reply=await ask()
    }
    if(reply.scene!==registered.scene)throw Error('The preview belongs to another scene.')
    return reply
  }
  // Keep a reply under about 12 MB of coordinates.
  const count=Math.min(4096,Math.floor(1e6/((frames*seconds+1)*scene.balls.length)))
  const {actions,refine}=screenCandidates(world,goal,p,count)
  let reply=await screen(actions),ms=reply.ms
  const rows=predictedRows(world,goal,scene,reply,actions,seconds)
  for(const round of [1,2]){
    const next=refine(round,rows)
    if(!next.length)continue
    reply=await screen(next)
    ms+=reply.ms
    rows.push(...predictedRows(world,goal,scene,reply,next,seconds))
  }
  return {rows,ms,device:reply.device,triangles:registered.triangles}
}

// Find one launch. Guided physics starts at once and usually settles easy goals
// before the GPU answers. Previews take over when they arrive. Until then guided
// physics may use half the budget, so there are checks left for the shortlist.
// check runs a few launches in Rapier, in order, and may stop at the first success.
export async function findFirst(world,goal,assets,p,{check,signal,send,reason=null,onPreview}){
  const rows=[],chunk=8,stop=new AbortController()
  signal?.addEventListener('abort',()=>stop.abort(),{once:true})
  let found=null,settled=!!reason
  const waiting=reason?null:previewLaunches(world,goal,assets,p,stop.signal,send)
    .then(r=>{found=r},e=>{reason=e.message}).then(()=>{settled=true})
  const solved=()=>rows.some(r=>r.id&&r.score.pass)
  async function run(actions,until=()=>false){
    let i=0
    for(;i<actions.length&&!until()&&!signal?.aborted&&!solved();i+=chunk)rows.push(...await check(actions.slice(i,i+chunk)))
    return actions.slice(i)
  }
  const guided=planner(world,goal,p)
  const rest=await run(guided(0,[]),()=>!!found)
  if(!solved()&&!settled&&!signal?.aborted)await waiting
  let previews=null
  if(!solved()&&!signal?.aborted){
    if(found){
      const checks=checkPlan(world,goal,p,found.rows,rows)
      previews=checks.previews
      onPreview?.(found,previews)
      for(const round of [0,1]){
        const actions=checks.plan(round,rows)
        if(actions)await run(actions)
      }
    }else{
      await run(rest)
      for(const round of [1,2])if(!solved())await run(guided(round,rows))
    }
  }
  if(!previews)stop.abort()
  return {rows,found:previews&&found,previews,reason:previews?null:reason}
}
