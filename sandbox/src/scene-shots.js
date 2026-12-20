// Propose velocities from collider geometry only. All final contacts, including
// misses from friction, spin and imperfect rebounds, are decided by Rapier.
const rad=Math.PI/180
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1]]
const step=(a,b,s)=>[a[0]+b[0]*s,a[1]+b[1]*s]
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]
const length=v=>Math.hypot(...v)
const flat=o=>[o.pos[0],o.pos[2]]
const clamp=(x,a,b)=>Math.max(a,Math.min(x,b))

// Local X and Z axes of an upright box. Ignore unboxed mesh silhouettes.
function footprint(o){
  if(o.dynamic||!(o.box||o.kind==='Box'||o.kind==='Domino')||o.rot[0]||o.rot[2])return null
  const s=Math.sin(rad*o.rot[1]),c=Math.cos(rad*o.rot[1])
  return {o,center:flat(o),axes:[[c,-s],[s,c]],half:[o.size[0]/2,o.size[2]/2],
    low:o.pos[1]-o.size[1]/2,high:o.pos[1]+o.size[1]/2}
}

// Fractional path interval occupied by a box expanded by the ball radius.
function crossing(a,b,box,r){
  const start=sub(a,box.center),delta=sub(b,a)
  let lo=0,hi=1
  for(let j=0;j<2;j++){
    const x=dot(start,box.axes[j]),v=dot(delta,box.axes[j]),h=box.half[j]+r
    if(Math.abs(v)<1e-9){
      if(Math.abs(x)>h)return null
      continue
    }
    const t=(-h-x)/v,u=(h-x)/v
    lo=Math.max(lo,Math.min(t,u))
    hi=Math.min(hi,Math.max(t,u))
    if(hi<=lo)return null
  }
  return [lo,hi]
}

// At fraction u the ball height is y + u*dy + g*u*(1-u)*T²/2.
// Bound flight time squared over each obstacle's whole depth. Retain both
// overpasses and underpasses, so multiple openings can constrain a single arc.
function arcs(a,b,y,dy,g,r,boxes,p){
  const d=length(sub(b,a))
  let ranges=[[(d/p.max)**2,Math.min(p.seconds,d/p.min)**2]],blocked=false
  for(const box of boxes){
    const span=crossing(a,b,box,r)
    if(!span)continue
    const [lo,hi]=span
    const lower=box.low-r,upper=box.high+r
    const start=y+dy*lo,end=y+dy*hi
    if(lower<=Math.max(start,end)&&upper>=Math.min(start,end))blocked=true
    const scale=u=>.5*g*u*(1-u)
    const under=(lower-Math.max(start,end))/Math.max(1e-9,scale(clamp(.5,lo,hi)))
    const over=(upper-Math.min(start,end))/Math.max(1e-9,Math.min(scale(lo),scale(hi)))
    if(over<=0)continue
    const kept=[]
    for(const [l,h] of ranges){
      if(l<=under)kept.push([l,Math.min(h,under)])
      if(h>=over)kept.push([Math.max(l,over),h])
    }
    ranges=kept
    if(!ranges.length)break
  }
  const shots=[]
  if(blocked&&p.up>0){
    for(const [l,h] of ranges){
      if(h<l)continue
      for(const f of [.5,.2,.8]){
        const t=Math.sqrt(l+f*(h-l))
        shots.push([d/t,dy/t+g*t/2])
      }
    }
  }
  return {blocked,shots}
}

export function sceneShots(scene,goal,p){
  const hit=goal.rules.find(r=>r.kind==='hit')
  const source=scene.items[goal.actor],target=scene.items[hit?.target]
  if(!target||target.dynamic||source.kind!=='Ball'||source.box||p.max<=0)return []
  const a=flat(source),b=flat(target),r=source.size[0]/2,y=source.pos[1]
  const d=length(sub(b,a)),result=[]
  if(d<=r)return []
  function offer(kind,point,speed,lift=0){
    const v=sub(point,a),dist=length(v)
    const angle=Math.atan2(v[1],v[0])/rad
    if(!dist||!Number.isFinite(speed+lift)||speed<p.min-1e-8||speed>p.max+1e-8||
      lift<p.down||lift>p.up||Math.abs((angle-p.heading+540)%360-180)>p.spread+1e-8)return
    const vel=[speed*v[0]/dist,lift,speed*v[1]/dist]
    if(!result.some(t=>Math.hypot(...vel.map((x,i)=>x-t.vel[i]))<1e-5))result.push({kind,vel})
  }
  const grounded=scene.floor&&Math.abs(y-r)<.025&&p.down<=0&&p.up>=0
  function rolling(kind,point,distance){
    // Vary time left after contact to allow for rolling resistance and
    // unwanted secondary collisions over the rest of the horizon.
    // Faster banks leave less time for floor friction and spin to bend the
    // outgoing path away from the ideal mirror construction.
    for(const fraction of kind==='bank'?[.36,.56,.78]:[.56,.36,.78]){
      offer(kind,point,clamp(distance/(p.seconds*fraction),p.min,p.max))
    }
  }
  if(hit.via!=null){
    const relay=scene.items[hit.via]
    if(!grounded||relay.kind!=='Ball'||relay.box||!relay.dynamic||Math.hypot(...relay.vel)>.01)return []
    const q=flat(relay),s=relay.size[0]/2,out=sub(b,q),tail=length(out)
    if(Math.abs(relay.pos[1]-s)>.025||tail<=s)return []
    // Place the incoming ball center behind the relay on its desired
    // outgoing line. Unequal radii change the horizontal contact distance.
    const contact=step(q,out,-2*Math.sqrt(r*s)/tail)
    const incoming=sub(contact,a),cos=dot(incoming,out)/(length(incoming)*tail)
    const transfer=cos*(1+(source.bounce+relay.bounce)/2)*source.mass/(source.mass+relay.mass)
    if(transfer>.05)rolling('relay',contact,length(incoming)+tail/transfer)
    return result
  }
  const boxes=scene.items.filter(o=>o!==target).map(footprint).filter(Boolean)
  const {blocked,shots}=arcs(a,b,y,target.pos[1]-y,scene.gravity,r,boxes,p)
  if(!blocked)return []
  for(const [speed,lift] of shots)offer('arc',b,speed,lift)
  if(!grounded||result.length>=3)return result.slice(0,3)
  const avoid=scene.items[goal.rules.find(rule=>rule.kind==='avoid')?.target]
  const surfaces=boxes.filter(box=>box.low<=y&&box.high>=y)
  const banks=[]
  for(const box of surfaces){
    if(box.o===avoid)continue
    const e=(box.o.bounce+source.bounce)/2
    if(e<.1)continue
    for(let j=0;j<2;j++){
      const axis=box.axes[j],offset=dot(sub(a,box.center),axis)
      const n=offset<0?[-axis[0],-axis[1]]:axis
      const h=box.half[j]+r,from=Math.abs(offset)-h,to=dot(sub(b,box.center),n)-h
      if(from<=0||to<=0)continue
      // Mirror the target in the offset face. Scale the normal component
      // for the estimated restitution and reject impacts beyond the ends.
      const virtual=step(b,n,-to*(1+1/e))
      const point=step(a,sub(virtual,a),from/(from+to/e))
      if(Math.abs(dot(sub(point,box.center),box.axes[1-j]))>box.half[1-j])continue
      banks.push({point,box,distance:length(sub(virtual,a))})
    }
  }
  banks.sort((l,h)=>l.distance-h.distance)
  for(const {point,box,distance} of banks.slice(0,16)){
    if(surfaces.some(o=>o!==box&&(crossing(a,point,o,r)||crossing(point,b,o,r))))continue
    rolling('bank',point,distance)
    if(result.length>=3)break
  }
  return result.slice(0,3)
}
