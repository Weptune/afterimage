// Coarse, fast prediction of a rigid-body world. Known physics is written down:
// gravity, zones, movers, hinges and a first guess at each contact impulse. A small
// network corrects that guess per contact. Predictions are never proof. Rapier at
// 120/240/480 Hz decides every goal. Runs in the browser and Node with no server.
import {measurements} from './measure.js'
import {halton} from './branches.js'
import {planner,bestFirst} from './planner.js'
import {resolveLiveApertures} from './apertures.js'
import {convexPieces,isRound} from './solids.js'

export const DT=1/30
export const FEATURES=60
export const OUTPUTS=14
const TICKS=4            // 120 Hz solver ticks per coarse step
const TICK=1/120
const LAG=1/480          // semi-implicit solver substeps run this far ahead of exact motion
const SKIN=.004
const MAX_BODIES=400
const KINDS={Ball:0,Box:1,Domino:1,Cylinder:2,Cone:3,Ramp:4}
const rad=Math.PI/180
const clamp=(x,a,b)=>x<a?a:x>b?b:x

// The model only covers what it was trained on. Anything else, such as ropes, water,
// magnets or triggers, is named here so callers fall back to Rapier alone.
const WORLD_KEYS=new Set(['name','gravity','floor','items','systems','context','version'])
const ITEM_KEYS=new Set(['id','name','kind','pos','size','rot','vel','spin','color','dynamic','mass','friction','bounce','drag',
  'box','asset','detail','group','parent','locked','hidden','source','link'])
const SYSTEMS={joints:new Set(['hinge','spherical']),fields:new Set(['acceleration']),agents:new Set(['follow','patrol'])}
const RULES=new Set(['hit','avoid','hitAll','avoidAll','hitAny','near','inside','on','onSurface','offSupport','crossGap',
  'afterEvent','travel','rise','move','topple','through','avoidAperture','chain'])
const filled=v=>Array.isArray(v)?v.length>0:v&&typeof v==='object'?Object.keys(v).length>0:v!=null&&v!==false

// Null when the world is covered, otherwise the reason in plain words.
export function notCovered(world,goal=null){
  for(const k of Object.keys(world))if(!WORLD_KEYS.has(k)&&filled(world[k]))return 'not covered: "'+k+'" is new to the model'
  if(!Number.isFinite(world.gravity)||world.gravity<0)return 'not covered: unusual gravity'
  if(world.items.length>MAX_BODIES)return 'not covered: more than '+MAX_BODIES+' objects'
  for(const o of world.items){
    if(o.asset&&!o.box)return 'not covered: imported meshes'
    if(!Object.hasOwn(KINDS,o.kind))return 'not covered: shape '+o.kind
    for(const k of Object.keys(o))if(!ITEM_KEYS.has(k)&&filled(o[k]))return 'not covered: "'+k+'" on '+o.name
  }
  for(const [k,list] of Object.entries(world.systems??{})){
    if(!filled(list))continue
    if(!Object.hasOwn(SYSTEMS,k))return 'not covered: "'+k+'" is new to the model'
    const odd=list.find(r=>!SYSTEMS[k].has(r.type))
    if(odd)return 'not covered: '+odd.type+' in '+k
  }
  const index=new Map(world.items.map(o=>[o.id,o])),seen=new Set()
  for(const j of world.systems?.joints??[]){
    const a=index.get(j.a),b=index.get(j.b)
    if(a.dynamic&&b.dynamic)return 'not covered: joints between two moving objects'
    const id=a.dynamic?a.id:b.id
    if(seen.has(id))return 'not covered: objects with several joints'
    seen.add(id)
  }
  const rule=goal?.rules.find(r=>!RULES.has(r.kind))
  return rule?'not covered: goal type '+rule.kind:null
}

function eulerQuat([a,b,c]){
  const c1=Math.cos(a*rad/2),c2=Math.cos(b*rad/2),c3=Math.cos(c*rad/2)
  const s1=Math.sin(a*rad/2),s2=Math.sin(b*rad/2),s3=Math.sin(c*rad/2)
  return [s1*c2*c3+c1*s2*s3,c1*s2*c3-s1*c2*s3,c1*c2*s3+s1*s2*c3,c1*c2*c3-s1*s2*s3]
}

// Centre of mass and principal inertia in the body frame, uniform density.
function massProperties(kind,[w,h,d],m){
  if(kind===0){const i=.4*m*(w/2)**2;return [[0,0,0],[i,i,i]]}
  if(kind===2){const r=w/2,i=m*(3*r*r+h*h)/12;return [[0,0,0],[i,m*r*r/2,i]]}
  if(kind===3){const r=w/2,i=m*(.15*r*r+.0375*h*h);return [[0,-h/4,0],[i,.3*m*r*r,i]]}
  if(kind===4)return [[-w/6,-h/6,0],[m*(h*h/18+d*d/12),m*(w*w/18+d*d/12),m*(w*w+h*h)/18]]
  return [[0,0,0],[m*(h*h+d*d)/12,m*(w*w+d*d)/12,m*(w*w+h*h)/12]]
}

function surfacePoints(kind,[w,h,d]){
  const p=[]
  if(kind===1){
    const s=[w/2,h/2,d/2],long=s.indexOf(Math.max(...s)),short=Math.min(...s)
    for(const x of [-1,1])for(const y of [-1,1])for(const z of [-1,1])p.push(x*s[0],y*s[1],z*s[2])
    if(s[long]>3*short)for(const u of [-1,1])for(const v of [-1,1])for(const t of [-1/3,1/3]){
      const q=[0,0,0];q[long]=t*s[long];q[(long+1)%3]=u*s[(long+1)%3];q[(long+2)%3]=v*s[(long+2)%3]
      p.push(...q)
    }
  }else if(kind===2||kind===3){
    for(let i=0;i<8;i++){
      const a=i*Math.PI/4,x=Math.cos(a)*w/2,z=Math.sin(a)*w/2
      p.push(x,-h/2,z)
      if(kind===2)p.push(x,h/2,z)
    }
    if(kind===3)p.push(0,h/2,0)
  }else if(kind===4)for(const z of [-d/2,d/2])p.push(-w/2,-h/2,z,-w/2,h/2,z,w/2,-h/2,z)
  return Float64Array.from(p)
}

// Signed distance and outward direction, body frame. Results land in S.
const S=new Float64Array(4)
function convex2(x,y,ax,ay,bx,by,cx,cy){ // counter-clockwise triangle
  let inside=-Infinity,ix=0,iy=0,best=Infinity,ox=0,oy=0
  for(let e=0;e<3;e++){
    const px=e===0?ax:e===1?bx:cx,py=e===0?ay:e===1?by:cy
    const qx=e===0?bx:e===1?cx:ax,qy=e===0?by:e===1?cy:ay
    const ex=qx-px,ey=qy-py,l2=ex*ex+ey*ey,l=Math.sqrt(l2),nx=ey/l,ny=-ex/l
    const s=(x-px)*nx+(y-py)*ny
    if(s>inside){inside=s;ix=nx;iy=ny}
    const t=clamp(((x-px)*ex+(y-py)*ey)/l2,0,1),dx=x-px-t*ex,dy=y-py-t*ey,q=dx*dx+dy*dy
    if(q<best){best=q;ox=dx;oy=dy}
  }
  if(inside<=0){S[0]=inside;S[1]=ix;S[2]=iy;return}
  const l=Math.sqrt(best)
  S[0]=l;S[1]=l>1e-9?ox/l:ix;S[2]=l>1e-9?oy/l:iy
}
function shapeDistance(kind,hx,hy,hz,x,y,z){
  if(kind===1){
    const ax=Math.abs(x)-hx,ay=Math.abs(y)-hy,az=Math.abs(z)-hz
    if(ax<=0&&ay<=0&&az<=0){
      S[1]=S[2]=S[3]=0
      if(ax>=ay&&ax>=az){S[0]=ax;S[1]=x<0?-1:1}
      else if(ay>=az){S[0]=ay;S[2]=y<0?-1:1}
      else{S[0]=az;S[3]=z<0?-1:1}
      return
    }
    const px=ax>0?ax:0,py=ay>0?ay:0,pz=az>0?az:0,l=Math.sqrt(px*px+py*py+pz*pz)
    S[0]=l;S[1]=(x<0?-px:px)/l;S[2]=(y<0?-py:py)/l;S[3]=(z<0?-pz:pz)/l
    return
  }
  if(kind===0){
    const l=Math.sqrt(x*x+y*y+z*z)
    S[0]=l-hx
    if(l>1e-9){S[1]=x/l;S[2]=y/l;S[3]=z/l}else{S[1]=0;S[2]=1;S[3]=0}
    return
  }
  if(kind===4){
    convex2(x,y,-hx,-hy,hx,-hy,-hx,hy)
    const a=S[0],b=Math.abs(z)-hz,nx=S[1],ny=S[2],sz=z<0?-1:1
    if(a<=0||b<=0){
      if(a>=b){S[3]=0}else{S[0]=b;S[1]=S[2]=0;S[3]=sz}
      return
    }
    const l=Math.sqrt(a*a+b*b)
    S[0]=l;S[1]=nx*a/l;S[2]=ny*a/l;S[3]=sz*b/l
    return
  }
  const rho=Math.sqrt(x*x+z*z),ux=rho>1e-9?x/rho:1,uz=rho>1e-9?z/rho:0
  if(kind===2){
    const a=rho-hx,b=Math.abs(y)-hy,sy=y<0?-1:1
    if(a<=0||b<=0){
      if(a>=b){S[0]=a;S[1]=ux;S[2]=0;S[3]=uz}else{S[0]=b;S[1]=S[3]=0;S[2]=sy}
      return
    }
    const l=Math.sqrt(a*a+b*b)
    S[0]=l;S[1]=ux*a/l;S[2]=sy*b/l;S[3]=uz*a/l
    return
  }
  convex2(rho,y,-hx,-hy,hx,-hy,0,hy)
  const n=S[1]
  S[1]=n*ux;S[3]=n*uz
}

// ---------------------------------------------------------------- network

export function unpackModel(packed){
  if(!packed)return null
  const layers=packed.layers.map(l=>({n:l.n,m:l.m,w:decode(l.w,l.scale),b:Float64Array.from(l.b)}))
  return {mean:Float64Array.from(packed.mean),scale:Float64Array.from(packed.std),layers,
    out:Float64Array.from(packed.out),spread:packed.spread??1,gate:packed.gate??0,
    buffers:layers.map(l=>new Float64Array(l.m))}
}
function decode(text,scale){
  if(Array.isArray(text))return Float64Array.from(text)
  const raw=atob(text),bytes=new Uint8Array(raw.length)
  for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i)
  return Float64Array.from(new Int16Array(bytes.buffer),v=>v*scale)
}
// Weights are stored per output row. tanh-free: leaky ramps keep this fast.
export function infer(net,x){
  let input=x
  const {mean,scale,layers}=net
  for(let i=0;i<FEATURES;i++)x[i]=clamp((x[i]-mean[i])/scale[i],-6,6)
  for(let k=0;k<layers.length;k++){
    const {n,m,w,b}=layers[k],out=net.buffers[k],last=k===layers.length-1
    let j=0
    for(let r=0;r<m;r++){
      let s=b[r]
      const stop=n-3
      let i=0
      for(;i<stop;i+=4,j+=4)s+=input[i]*w[j]+input[i+1]*w[j+1]+input[i+2]*w[j+2]+input[i+3]*w[j+3]
      for(;i<n;i++,j++)s+=input[i]*w[j]
      out[r]=last?s*net.out[r]:s>0?s:.05*s
    }
    input=out
  }
  return input
}

// ---------------------------------------------------------------- world

const POINTS=4,MAX_CONTACTS=256,ROW=20

export class Predictor{
  constructor(world,net=null,options={}){
    const reason=notCovered(world)
    if(reason)throw Error(reason[0].toUpperCase()+reason.slice(1)+'.')
    this.net=net
    this.world=world
    this.ballistic=!!options.ballistic
    const items=world.items,n=this.n=items.length
    this.g=world.gravity
    this.floor=world.floor!==false
    const f=k=>new Float64Array(n*k)
    this.kind=Uint8Array.from(items,o=>KINDS[o.kind])
    this.dynamic=Uint8Array.from(items,o=>o.dynamic?1:0)
    this.half=f(3);this.mu=f(1);this.rest=f(1);this.im=f(1);this.com=f(3);this.inertia=f(3);this.radius=f(1)
    this.c0=f(3);this.q0=f(4);this.v0=f(3);this.w0=f(3)
    this.c=f(3);this.q=f(4);this.v=f(3);this.w=f(3);this.R=f(9);this.K=f(9);this.a=f(3)
    this.pin=new Array(n).fill(null)      // hinge or ball joint to a fixed object
    this.awake=new Uint8Array(n);this.still=new Uint8Array(n);this.touched=new Uint8Array(n)
    this.dv=f(3);this.dw=f(3);this.dx=f(3);this.jsum=f(3)
    this.prev=f(3);this.varX=f(1);this.varV=f(1)
    this.points=[]
    this.nocollide=new Set()
    items.forEach((o,i)=>{
      const kind=this.kind[i],[com,inertia]=massProperties(kind,o.size,o.mass)
      const q=eulerQuat(o.rot)
      this.q0.set(q,4*i);this.com.set(com,3*i);this.inertia.set(inertia,3*i)
      this.half.set(o.size.map(x=>x/2),3*i)
      if(kind===0)this.half.set([o.size[0]/2,o.size[0]/2,o.size[0]/2],3*i)
      this.mu[i]=o.friction;this.rest[i]=o.bounce
      this.im[i]=o.dynamic?1/o.mass:0
      const [hx,hy,hz]=this.half.subarray(3*i,3*i+3)
      this.radius[i]=kind===0?hx:kind===2||kind===3?Math.hypot(hx,hy)+Math.abs(com[1]):Math.hypot(hx,hy,hz)+Math.hypot(...com)
      this.points.push(surfacePoints(kind,o.size))
      this.q.set(q,4*i);this.rotate(i)
      const R=this.R,k=9*i
      for(let j=0;j<3;j++)this.c0[3*i+j]=o.pos[j]+R[k+3*j]*com[0]+R[k+3*j+1]*com[1]+R[k+3*j+2]*com[2]
      if(o.dynamic){this.v0.set(o.vel??[0,0,0],3*i);this.w0.set(o.spin??[0,0,0],3*i)}
    })
    const index=new Map(items.map((o,i)=>[o.id,i]))
    for(const j of world.systems?.joints??[]){
      const a=index.get(j.a),b=index.get(j.b),moving=this.dynamic[a]?a:b,fixed=moving===a?b:a
      const anchor=moving===a?j.anchorA:j.anchorB,base=moving===a?j.anchorB:j.anchorA
      const R=this.R,k=9*fixed,pivot=[0,1,2].map(r=>items[fixed].pos[r]+R[k+3*r]*base[0]+R[k+3*r+1]*base[1]+R[k+3*r+2]*base[2])
      const axis=j.type==='hinge'?[0,1,2].map(r=>R[k+3*r]*j.axis[0]+R[k+3*r+1]*j.axis[1]+R[k+3*r+2]*j.axis[2]):null
      this.pin[moving]={pivot,anchor:anchor.map((x,i)=>x-this.com[3*moving+i]),axis}
      this.nocollide.add(Math.min(a,b)*n+Math.max(a,b))
    }
    this.fields=(world.systems?.fields??[]).filter(z=>z.enabled).map(z=>({
      min:z.center.map((x,i)=>x-z.size[i]/2),max:z.center.map((x,i)=>x+z.size[i]/2),a:z.acceleration}))
    this.agents=(world.systems?.agents??[]).map(c=>({...c,body:index.get(c.body),target:index.get(c.target)}))
    this.driven=new Set(this.agents.map(c=>c.body))
    this.moving=[];this.fixed=[]
    for(let i=0;i<n;i++)(this.dynamic[i]?this.moving:this.fixed).push(i)
    // World boxes of fixed objects, for a quick reject.
    this.boxes=f(6)
    for(const i of this.fixed){
      this.c.set(this.c0.subarray(3*i,3*i+3),3*i)
      const h=this.half,R=this.R,k=9*i
      for(let r=0;r<3;r++){
        const e=this.kind[i]===0?h[3*i]:Math.abs(R[k+3*r])*h[3*i]+Math.abs(R[k+3*r+1])*h[3*i+1]+Math.abs(R[k+3*r+2])*h[3*i+2]
        this.boxes[6*i+r]=items[i].pos[r]-e;this.boxes[6*i+3+r]=items[i].pos[r]+e
      }
    }
    // Contact workspace.
    const m=MAX_CONTACTS
    this.A=new Int32Array(m);this.B=new Int32Array(m);this.count=0
    this.N=new Float64Array(3*m);this.P=new Float64Array(3*POINTS*m);this.G=new Float64Array(POINTS*m);this.np=new Uint8Array(m)
    this.J=new Float64Array(3*POINTS*m);this.T=new Float64Array(6*m);this.target=new Float64Array(POINTS*m)
    this.pre=new Float64Array(3*m);this.preW=new Float64Array(6*m);this.when=new Float64Array(m);this.fresh=new Uint8Array(m);this.impact=new Uint8Array(m);this.total=new Float64Array(3*POINTS*m);this.gap0=new Float64Array(m)
    this.x=new Float64Array(FEATURES);this.scratch=new Float64Array(4*96);this.clip=[new Float64Array(48),new Float64Array(48)]
    this.reach=Math.max(0,...[...this.radius])
    this.sticky=this.neighbours()
    this.start=null
  }
  rotate(i){
    const q=this.q,R=this.R,x=q[4*i],y=q[4*i+1],z=q[4*i+2],w=q[4*i+3],k=9*i
    R[k]=1-2*(y*y+z*z);R[k+1]=2*(x*y-z*w);R[k+2]=2*(x*z+y*w)
    R[k+3]=2*(x*y+z*w);R[k+4]=1-2*(x*x+z*z);R[k+5]=2*(y*z-x*w)
    R[k+6]=2*(x*z-y*w);R[k+7]=2*(y*z+x*w);R[k+8]=1-2*(x*x+y*y)
  }
  // Inverse inertia in world axes. Pinned bodies turn about the pivot.
  tensor(i){
    const {R,K,inertia:I}=this,k=9*i,p=this.pin[i]
    if(!p){
      if(this.kind[i]===0){K.fill(0,k,k+9);K[k]=K[k+4]=K[k+8]=1/I[3*i];return}
      const a=1/I[3*i],b=1/I[3*i+1],c=1/I[3*i+2]
      for(let r=0;r<3;r++)for(let s=0;s<3;s++)
        K[k+3*r+s]=R[k+3*r]*a*R[k+3*s]+R[k+3*r+1]*b*R[k+3*s+1]+R[k+3*r+2]*c*R[k+3*s+2]
      return
    }
    const m=1/this.im[i],r=[0,1,2].map(j=>this.c[3*i+j]-p.pivot[j]),r2=r[0]*r[0]+r[1]*r[1]+r[2]*r[2],M=[]
    for(let a=0;a<3;a++)for(let b=0;b<3;b++)
      M.push(R[k+3*a]*I[3*i]*R[k+3*b]+R[k+3*a+1]*I[3*i+1]*R[k+3*b+1]+R[k+3*a+2]*I[3*i+2]*R[k+3*b+2]+m*((a===b?r2:0)-r[a]*r[b]))
    if(p.axis){
      const u=p.axis
      let s=0
      for(let a=0;a<3;a++)for(let b=0;b<3;b++)s+=u[a]*M[3*a+b]*u[b]
      for(let a=0;a<3;a++)for(let b=0;b<3;b++)K[k+3*a+b]=u[a]*u[b]/s
      return
    }
    const [a,b,c,d,e,f,g,h,j]=M,det=a*(e*j-f*h)-b*(d*j-f*g)+c*(d*h-e*g)
    const inv=[e*j-f*h,c*h-b*j,b*f-c*e,f*g-d*j,a*j-c*g,c*d-a*f,d*h-e*g,b*g-a*h,a*e-b*d]
    for(let s=0;s<9;s++)K[k+s]=inv[s]/det
  }
  // Which bodies already lean on each other. They wake together.
  neighbours(){
    const list=this.moving.map(()=>[]),slot=new Map(this.moving.map((i,j)=>[i,j]))
    this.supported=new Uint8Array(this.n)
    this.c.set(this.c0);this.q.set(this.q0)
    for(const i of this.moving){this.rotate(i)}
    for(const i of this.moving){
      if(this.pin[i])continue
      for(let o=-1;o<this.n;o++){
        if(o===i||o<0&&!this.floor||o>=0&&this.dynamic[o]&&o<i)continue
        this.count=0
        if(!this.touch(i,o,.012))continue
        const up=this.N[1]
        if(o<0||!this.dynamic[o]){if(up>.3)this.supported[i]=1}
        else{
          list[slot.get(i)].push(o);list[slot.get(o)].push(i)
          if(up>.3)this.supported[i]=1
          if(up<-.3)this.supported[o]=1
        }
      }
    }
    this.count=0
    return new Map(this.moving.map((i,j)=>[i,list[j]]))
  }
  wake(i){
    if(!this.dynamic[i]||this.awake[i])return
    this.awake[i]=1;this.still[i]=0
    this.active.push(i)
    this.tensor(i)
    for(const j of this.sticky.get(i))this.wake(j)
  }
  reset(actor,vel){
    this.c.set(this.c0);this.q.set(this.q0);this.v.set(this.v0);this.w.set(this.w0)
    this.awake.fill(0);this.still.fill(0);this.varX.fill(0);this.varV.fill(0)
    this.active=[];this.support=new Map()
    this.time=0
    if(actor!=null&&vel)this.v.set(vel,3*actor)
    for(const i of this.moving)this.rotate(i)
    for(const i of this.moving){
      const v=this.v,w=this.w,k=3*i
      const moves=Math.abs(v[k])+Math.abs(v[k+1])+Math.abs(v[k+2])+Math.abs(w[k])+Math.abs(w[k+1])+Math.abs(w[k+2])>1e-6
      let loose=!this.supported[i]&&this.g!==0
      if(this.pin[i]){
        const p=this.pin[i],c=this.c
        const t=p.axis?-this.g*(p.axis[0]*-(c[k+2]-p.pivot[2])+p.axis[2]*(c[k]-p.pivot[0])):this.g*Math.hypot(c[k]-p.pivot[0],c[k+2]-p.pivot[2])
        loose=Math.abs(t)>1e-3
      }
      if(i===actor||moves||loose||this.driven.has(i)||this.fields.some(z=>[0,1,2].every(j=>this.c[k+j]>=z.min[j]&&this.c[k+j]<=z.max[j])))this.wake(i)
    }
  }
  // Load an exact simulator state. Rows hold position, quaternion, velocity, spin per body.
  load(state,time){
    this.active=[];this.support=new Map();this.awake.fill(0);this.still.fill(0);this.varX.fill(0);this.varV.fill(0)
    this.time=time
    let s=0
    for(let i=0;i<this.n;i++,s+=13)if(this.dynamic[i]){
      for(let j=0;j<4;j++)this.q[4*i+j]=state[s+3+j]
      this.rotate(i)
      const R=this.R,k=9*i,m=this.com,w=this.w
      for(let j=0;j<3;j++)w[3*i+j]=state[s+10+j]
      const o=[0,1,2].map(j=>R[k+3*j]*m[3*i]+R[k+3*j+1]*m[3*i+1]+R[k+3*j+2]*m[3*i+2])
      for(let j=0;j<3;j++){this.c[3*i+j]=state[s+j]+o[j];this.v[3*i+j]=state[s+7+j]}
      this.active.push(i);this.awake[i]=1;this.tensor(i)
    }
  }
  origin(i,j){
    const R=this.R,k=9*i+3*j,m=this.com
    return this.c[3*i+j]-R[k]*m[3*i]-R[k+1]*m[3*i+1]-R[k+2]*m[3*i+2]
  }
  local(i,px,py,pz){ // distance from a world point to body i, S holds world direction
    const {R,c,com:m,half:h}=this,k=9*i,j=3*i
    const x=px-c[j],y=py-c[j+1],z=pz-c[j+2]
    shapeDistance(this.kind[i],h[j],h[j+1],h[j+2],
      R[k]*x+R[k+3]*y+R[k+6]*z+m[j],R[k+1]*x+R[k+4]*y+R[k+7]*z+m[j+1],R[k+2]*x+R[k+5]*y+R[k+8]*z+m[j+2])
    const a=S[1],b=S[2],d=S[3]
    S[1]=R[k]*a+R[k+1]*b+R[k+2]*d;S[2]=R[k+3]*a+R[k+4]*b+R[k+5]*d;S[3]=R[k+6]*a+R[k+7]*b+R[k+8]*d
  }
  // Closest contact patch between moving body a and body b (-1 is the floor).
  // Writes contact slot this.count when the gap is under the margin. Normal points to a.
  touch(a,b,margin){
    const {c,R,kind,com:m}=this,slot=this.count,N=this.N,P=this.P,G=this.G,s3=3*slot,p0=12*slot
    if(slot>=MAX_CONTACTS)return false
    const ka=kind[a],ia=3*a
    if(ka===0){
      const r=this.half[ia]
      if(b<0){S[0]=c[ia+1];S[1]=S[3]=0;S[2]=1}
      else this.local(b,c[ia],c[ia+1],c[ia+2])
      const g=S[0]-r
      if(g>margin)return false
      N[s3]=S[1];N[s3+1]=S[2];N[s3+2]=S[3]
      const t=r+g/2
      P[p0]=c[ia]-S[1]*t;P[p0+1]=c[ia+1]-S[2]*t;P[p0+2]=c[ia+2]-S[3]*t
      G[4*slot]=g;this.np[slot]=1;this.gap=g
      return true
    }
    if(b>=0&&kind[b]===0){
      const ib=3*b,r=this.half[ib]
      this.local(a,c[ib],c[ib+1],c[ib+2])
      const g=S[0]-r
      if(g>margin)return false
      N[s3]=-S[1];N[s3+1]=-S[2];N[s3+2]=-S[3]
      const t=r+g/2
      P[p0]=c[ib]-S[1]*t;P[p0+1]=c[ib+1]-S[2]*t;P[p0+2]=c[ib+2]-S[3]*t
      G[4*slot]=g;this.np[slot]=1;this.gap=g
      return true
    }
    let best=Infinity,nx=0,ny=1,nz=0,found=0
    const Z=this.scratch
    if(ka===1&&b>=0&&kind[b]===1){
      best=this.boxes2(a,b,margin)
      if(best>margin)return false
      found=this.found;nx=M[0];ny=M[1];nz=M[2]
    }else{
    // Corners of each against the other. The deepest corner sets the direction.
    for(let side=0;side<(b<0?1:2);side++){
      const i=side?b:a,o=side?a:b,pts=this.points[i],k=9*i,j=3*i,sign=side?-1:1
      for(let q=0;q<pts.length;q+=3){
        const x=pts[q]-m[j],y=pts[q+1]-m[j+1],z=pts[q+2]-m[j+2]
        const wx=c[j]+R[k]*x+R[k+1]*y+R[k+2]*z,wy=c[j+1]+R[k+3]*x+R[k+4]*y+R[k+5]*z,wz=c[j+2]+R[k+6]*x+R[k+7]*y+R[k+8]*z
        if(o<0){S[0]=wy;S[1]=S[3]=0;S[2]=1}else this.local(o,wx,wy,wz)
        const g=S[0]
        if(g>margin||found>=96)continue
        Z[4*found]=wx;Z[4*found+1]=wy;Z[4*found+2]=wz;Z[4*found+3]=g;found++
        if(g<best-1e-6){best=g;nx=sign*S[1];ny=sign*S[2];nz=sign*S[3]}
      }
    }
    }
    if(!found)return false
    N[s3]=nx;N[s3+1]=ny;N[s3+2]=nz
    this.gap=best
    // Keep up to four spread points near the deepest one.
    let np=0
    const limit=best+.015
    const pick=q=>{P[p0+3*np]=Z[4*q];P[p0+3*np+1]=Z[4*q+1];P[p0+3*np+2]=Z[4*q+2];G[4*slot+np]=Z[4*q+3];np++}
    let first=0
    for(let q=0;q<found;q++)if(Z[4*q+3]===best||Z[4*q+3]<Z[4*first+3])first=q
    pick(first)
    while(np<POINTS){
      let far=-1,dist=4e-4
      for(let q=0;q<found;q++){
        if(Z[4*q+3]>limit)continue
        let d=Infinity
        for(let t=0;t<np;t++){
          const x=Z[4*q]-P[p0+3*t],y=Z[4*q+1]-P[p0+3*t+1],z=Z[4*q+2]-P[p0+3*t+2]
          d=Math.min(d,x*x+y*y+z*z)
        }
        if(d>dist){dist=d;far=q}
      }
      if(far<0)break
      pick(far)
    }
    this.np[slot]=np
    return true
  }
  // Two boxes: least-overlap axis, then the shared patch of the two faces.
  // Writes points to scratch and the direction towards a to M. Returns the gap.
  boxes2(a,b,margin){
    const {c,R,half:h}=this,ia=3*a,ib=3*b,ra=9*a,rb=9*b
    const dx=c[ia]-c[ib],dy=c[ia+1]-c[ib+1],dz=c[ia+2]-c[ib+2]
    let best=-Infinity,which=0,mx=0,my=1,mz=0
    const test=(x,y,z,id,bias)=>{
      const d=dx*x+dy*y+dz*z
      let e=0
      for(let j=0;j<3;j++){
        e+=h[ia+j]*Math.abs(R[ra+j]*x+R[ra+3+j]*y+R[ra+6+j]*z)+h[ib+j]*Math.abs(R[rb+j]*x+R[rb+3+j]*y+R[rb+6+j]*z)
      }
      const g=Math.abs(d)-e
      if(g>best+bias){best=g;which=id;const s=d<0?-1:1;mx=s*x;my=s*y;mz=s*z}
    }
    for(let j=0;j<3;j++)test(R[rb+j],R[rb+3+j],R[rb+6+j],3+j,1e-5)
    for(let j=0;j<3;j++)test(R[ra+j],R[ra+3+j],R[ra+6+j],j,1e-4)
    for(let i=0;i<3;i++)for(let j=0;j<3;j++){
      const ax=R[ra+i],ay=R[ra+3+i],az=R[ra+6+i],bx=R[rb+j],by=R[rb+3+j],bz=R[rb+6+j]
      const x=ay*bz-az*by,y=az*bx-ax*bz,z=ax*by-ay*bx,l=Math.sqrt(x*x+y*y+z*z)
      if(l>.05)test(x/l,y/l,z/l,6+3*i+j,.002)
    }
    M[0]=mx;M[1]=my;M[2]=mz
    this.found=0
    if(best>margin)return best
    const Z=this.scratch
    if(which>=6){ // edge against edge: midpoint of the closest points
      const i=Math.floor((which-6)/3),j=(which-6)%3,p=[0,0,0],q=[0,0,0]
      for(let r=0;r<3;r++){p[r]=c[ia+r];q[r]=c[ib+r]}
      for(let k=0;k<3;k++){
        const sa=R[ra+k]*mx+R[ra+3+k]*my+R[ra+6+k]*mz>0?-1:1,sb=R[rb+k]*mx+R[rb+3+k]*my+R[rb+6+k]*mz>0?1:-1
        for(let r=0;r<3;r++){if(k!==i)p[r]+=sa*h[ia+k]*R[ra+3*r+k];if(k!==j)q[r]+=sb*h[ib+k]*R[rb+3*r+k]}
      }
      const u=[R[ra+i],R[ra+3+i],R[ra+6+i]],v=[R[rb+j],R[rb+3+j],R[rb+6+j]],w=p.map((x,r)=>x-q[r])
      const uv=u[0]*v[0]+u[1]*v[1]+u[2]*v[2],uw=u[0]*w[0]+u[1]*w[1]+u[2]*w[2],vw=v[0]*w[0]+v[1]*w[1]+v[2]*w[2],n=1-uv*uv
      const s=clamp((uv*vw-uw)/n,-h[ia+i],h[ia+i]),t=clamp((vw-uv*uw)/n,-h[ib+j],h[ib+j])
      for(let r=0;r<3;r++)Z[r]=(p[r]+s*u[r]+q[r]+t*v[r])/2
      Z[3]=best;this.found=1
      return best
    }
    // Reference face on f, facing o. s points out of f.
    const onA=which<3,f=onA?a:b,o=onA?b:a,s=onA?-1:1,k=which%3,fi=3*f,oi=3*o,fr=9*f,or=9*o
    const nx=s*mx,ny=s*my,nz=s*mz
    let far=0,face=0
    for(let j=0;j<3;j++){const d=R[or+j]*nx+R[or+3+j]*ny+R[or+6+j]*nz;if(Math.abs(d)>Math.abs(far)){far=d;face=j}}
    const sign=far>0?-1:1,j1=(face+1)%3,j2=(face+2)%3
    let [P,Q]=this.clip,n=4
    for(let q=0;q<4;q++){
      const e=q===0||q===3?1:-1,g=q<2?1:-1
      for(let r=0;r<3;r++)P[3*q+r]=c[oi+r]+sign*h[oi+face]*R[or+3*r+face]+e*h[oi+j1]*R[or+3*r+j1]+g*h[oi+j2]*R[or+3*r+j2]
    }
    for(let side=1;side<3&&n;side++)for(const e of ENDS){
      const j=(k+side)%3,x=e*R[fr+j],y=e*R[fr+3+j],z=e*R[fr+6+j],lim=h[fi+j]+x*c[fi]+y*c[fi+1]+z*c[fi+2]
      let m=0
      for(let q=0;q<n;q++){
        const u=3*q,v=3*((q+1)%n),du=P[u]*x+P[u+1]*y+P[u+2]*z-lim,dv=P[v]*x+P[v+1]*y+P[v+2]*z-lim
        if(du<=0){Q[3*m]=P[u];Q[3*m+1]=P[u+1];Q[3*m+2]=P[u+2];m++}
        if(du<0&&dv>0||du>0&&dv<0){const t=du/(du-dv);for(let r=0;r<3;r++)Q[3*m+r]=P[u+r]+t*(P[v+r]-P[u+r]);m++}
      }
      const swap=P;P=Q;Q=swap;n=m
      if(!n)break
    }
    const top=h[fi+k]+nx*c[fi]+ny*c[fi+1]+nz*c[fi+2]
    let low=Infinity
    for(let q=0;q<n;q++){
      const g=P[3*q]*nx+P[3*q+1]*ny+P[3*q+2]*nz-top
      Z[4*q]=P[3*q]-nx*g/2;Z[4*q+1]=P[3*q+1]-ny*g/2;Z[4*q+2]=P[3*q+2]-nz*g/2;Z[4*q+3]=g
      low=Math.min(low,g)
    }
    this.found=n
    if(!n){ // corners only just miss: use the nearest corner of o
      for(let r=0;r<3;r++)Z[r]=c[oi+r]
      for(let j=0;j<3;j++){const e=R[or+j]*nx+R[or+3+j]*ny+R[or+6+j]*nz>0?-1:1;for(let r=0;r<3;r++)Z[r]+=e*h[oi+j]*R[or+3*r+j]}
      Z[3]=best;this.found=1
      return best
    }
    return low
  }
  // Velocity of body i at a world point, into U.
  at(i,x,y,z){
    if(i<0||!this.awake[i]){U[0]=U[1]=U[2]=0;return}
    const {v,w}=this,k=3*i,p=this.pin[i],c=p?p.pivot:null
    const rx=x-(c?c[0]:this.c[k]),ry=y-(c?c[1]:this.c[k+1]),rz=z-(c?c[2]:this.c[k+2])
    U[0]=(c?0:v[k])+w[k+1]*rz-w[k+2]*ry
    U[1]=(c?0:v[k+1])+w[k+2]*rx-w[k]*rz
    U[2]=(c?0:v[k+2])+w[k]*ry-w[k+1]*rx
  }
  // Inverse effective mass of body i for a unit push u at a point.
  give(i,x,y,z,ux,uy,uz){
    if(i<0||!this.awake[i])return 0
    const {K}=this,k=3*i,t=9*i,p=this.pin[i],c=p?p.pivot:null
    const rx=x-(c?c[0]:this.c[k]),ry=y-(c?c[1]:this.c[k+1]),rz=z-(c?c[2]:this.c[k+2])
    const a=ry*uz-rz*uy,b=rz*ux-rx*uz,d=rx*uy-ry*ux
    return (c?0:this.im[i])+a*(K[t]*a+K[t+1]*b+K[t+2]*d)+b*(K[t+3]*a+K[t+4]*b+K[t+5]*d)+d*(K[t+6]*a+K[t+7]*b+K[t+8]*d)
  }
  // Record the contact in the current slot and note the approach before any impulse.
  add(a,b,when,fresh){
    const e=this.count++,N=this.N,P=this.P,s=3*e,p=12*e
    this.A[e]=a;this.B[e]=b;this.when[e]=when;this.impact[e]=0;this.fresh[e]=fresh?1:0;this.gap0[e]=this.gap
    let cx=0,cy=0,cz=0
    const np=this.np[e]
    for(let i=0;i<np;i++){cx+=P[p+3*i]/np;cy+=P[p+3*i+1]/np;cz+=P[p+3*i+2]/np}
    this.at(a,cx,cy,cz)
    let vx=U[0],vy=U[1],vz=U[2]
    this.at(b,cx,cy,cz)
    vx-=U[0];vy-=U[1];vz-=U[2]
    this.pre[s]=vx;this.pre[s+1]=vy;this.pre[s+2]=vz
    for(let j=0;j<3;j++){this.preW[6*e+j]=this.w[3*a+j];this.preW[6*e+3+j]=b>=0&&this.awake[b]?this.w[3*b+j]:0}
    const nx=N[s],ny=N[s+1],nz=N[s+2],vn=vx*nx+vy*ny+vz*nz
    // First tangent follows the slide. Any perpendicular works when nothing slides.
    let tx=vx-vn*nx,ty=vy-vn*ny,tz=vz-vn*nz,l=Math.sqrt(tx*tx+ty*ty+tz*tz)
    if(l<1e-4){
      if(Math.abs(nx)<.7){tx=1-nx*nx;ty=-nx*ny;tz=-nx*nz}else{tx=-ny*nx;ty=1-ny*ny;tz=-ny*nz}
      l=Math.sqrt(tx*tx+ty*ty+tz*tz)
    }
    tx/=l;ty/=l;tz/=l
    const T=this.T,t=6*e
    T[t]=tx;T[t+1]=ty;T[t+2]=tz
    T[t+3]=ny*tz-nz*ty;T[t+4]=nz*tx-nx*tz;T[t+5]=nx*ty-ny*tx
    const bounce=b<0?this.rest[a]/2:(this.rest[a]+this.rest[b])/2
    const limit=this.support.has(a*this.n+b)?-1:-.1 // lasting contacts do not bounce again
    for(let i=0;i<np;i++){
      const x=P[p+3*i],y=P[p+3*i+1],z=P[p+3*i+2]
      this.at(a,x,y,z)
      let n=U[0]*nx+U[1]*ny+U[2]*nz
      this.at(b,x,y,z)
      n-=U[0]*nx+U[1]*ny+U[2]*nz
      this.target[4*e+i]=n<limit?-bounce*n:0
      if(n<limit)this.impact[e]=1
      for(let d=0;d<3;d++)this.J[p+3*i+d]=this.total[p+3*i+d]=0
    }
    this.touched[a]=1
    if(b>=0)this.touched[b]=1
  }
  // Projected Gauss-Seidel over flattened rows: normal, slide, sideways per point.
  solve(){
    const {A,B,N,P,T,J,np,target,v,w,K,awake,im}=this,count=this.count,W=ROW
    let rows=0
    for(let e=0;e<count;e++)rows+=np[e]
    if(!this.D||this.D.length<rows*3*W)this.D=new Float64Array(Math.max(64,rows*2)*3*W)
    const D=this.D
    let r=0
    for(let e=0;e<count;e++){
      const a=A[e],b=B[e],live=b>=0&&awake[b],s=3*e,t=6*e,pa=this.pin[a],pb=live?this.pin[b]:null
      const ax=pa?pa.pivot[0]:this.c[3*a],ay=pa?pa.pivot[1]:this.c[3*a+1],az=pa?pa.pivot[2]:this.c[3*a+2]
      const bx=live?(pb?pb.pivot[0]:this.c[3*b]):0,by=live?(pb?pb.pivot[1]:this.c[3*b+1]):0,bz=live?(pb?pb.pivot[2]:this.c[3*b+2]):0
      const ma=pa?0:im[a],mb=live&&!pb?im[b]:0
      for(let i=0;i<np[e];i++)for(let d=0;d<3;d++,r+=W){
        const k=12*e+3*i,x=P[k],y=P[k+1],z=P[k+2]
        const ux=d===0?N[s]:T[t+3*d-3],uy=d===0?N[s+1]:T[t+3*d-2],uz=d===0?N[s+2]:T[t+3*d-1]
        let rx=x-ax,ry=y-ay,rz=z-az,X=ry*uz-rz*uy,Y=rz*ux-rx*uz,Z=rx*uy-ry*ux,q=9*a
        D[r]=ux;D[r+1]=uy;D[r+2]=uz;D[r+3]=X;D[r+4]=Y;D[r+5]=Z
        D[r+6]=K[q]*X+K[q+1]*Y+K[q+2]*Z;D[r+7]=K[q+3]*X+K[q+4]*Y+K[q+5]*Z;D[r+8]=K[q+6]*X+K[q+7]*Y+K[q+8]*Z
        let m=ma+mb+X*D[r+6]+Y*D[r+7]+Z*D[r+8]
        if(live){
          rx=x-bx;ry=y-by;rz=z-bz;X=ry*uz-rz*uy;Y=rz*ux-rx*uz;Z=rx*uy-ry*ux;q=9*b
          D[r+9]=X;D[r+10]=Y;D[r+11]=Z
          D[r+12]=K[q]*X+K[q+1]*Y+K[q+2]*Z;D[r+13]=K[q+3]*X+K[q+4]*Y+K[q+5]*Z;D[r+14]=K[q+6]*X+K[q+7]*Y+K[q+8]*Z
          m+=X*D[r+12]+Y*D[r+13]+Z*D[r+14]
        }
        D[r+15]=m>1e-12?1/m:0;D[r+16]=ma;D[r+17]=mb;D[r+18]=pa?0:1;D[r+19]=live&&!pb?1:0
      }
    }
    const rounds=rows===1?1:rows<4?4:6
    for(let it=0;it<rounds;it++){
      let change=0
      r=0
      for(let e=0;e<count;e++){
        const a=3*A[e],o=B[e],live=o>=0&&awake[o],b=3*o,mu=o<0?(this.mu[A[e]]+.65)/2:(this.mu[A[e]]+this.mu[o])/2
        for(let i=0;i<np[e];i++){
          const k=12*e+3*i
          for(let d=0;d<3;d++,r+=W){
            const inv=D[r+15]
            if(inv===0)continue
            const ux=D[r],uy=D[r+1],uz=D[r+2]
            let s=D[r+18]*(v[a]*ux+v[a+1]*uy+v[a+2]*uz)+w[a]*D[r+3]+w[a+1]*D[r+4]+w[a+2]*D[r+5]
            if(live)s-=D[r+19]*(v[b]*ux+v[b+1]*uy+v[b+2]*uz)+w[b]*D[r+9]+w[b+1]*D[r+10]+w[b+2]*D[r+11]
            const old=J[k+d]
            let next
            if(d===0){next=old+(target[4*e+i]-s)*inv;if(next<0)next=0}
            else{const cap=mu*J[k];next=old-s*inv;if(next>cap)next=cap;else if(next<-cap)next=-cap}
            const j=next-old
            if(j===0)continue
            J[k+d]=next
            const c=Math.abs(j)/inv
            if(c>change)change=c
            const m=D[r+16]*j
            v[a]+=ux*m;v[a+1]+=uy*m;v[a+2]+=uz*m
            w[a]+=D[r+6]*j;w[a+1]+=D[r+7]*j;w[a+2]+=D[r+8]*j
            if(live){
              const n=D[r+17]*j
              v[b]-=ux*n;v[b+1]-=uy*n;v[b+2]-=uz*n
              w[b]-=D[r+12]*j;w[b+1]-=D[r+13]*j;w[b+2]-=D[r+14]*j
            }
          }
        }
      }
      if(change<.004)break
    }
  }
  advance(h){
    const {c,q,v,w}=this,back=DT-this.now-h/2-LAG
    for(const i of this.active){
      const k=3*i,p=this.pin[i],a=this.a
      const wx=w[k],wy=w[k+1],wz=w[k+2],s=Math.sqrt(wx*wx+wy*wy+wz*wz)
      if(s>1e-7){
        const t=s*h/2,f=Math.sin(t)/s,x=wx*f,y=wy*f,z=wz*f,o=Math.cos(t),j=4*i
        const X=q[j],Y=q[j+1],Z=q[j+2],W=q[j+3]
        q[j]=o*X+x*W+y*Z-z*Y;q[j+1]=o*Y+y*W+z*X-x*Z;q[j+2]=o*Z+z*W+x*Y-y*X;q[j+3]=o*W-x*X-y*Y-z*Z
        if(this.kind[i]!==0||p){this.rotate(i)}
      }
      if(p){this.seat(i);continue}
      c[k]+=(v[k]-back*a[k])*h;c[k+1]+=(v[k+1]-back*a[k+1])*h;c[k+2]+=(v[k+2]-back*a[k+2])*h
    }
    this.now+=h
  }
  // Put a pinned body back on its pivot and derive its centre velocity.
  seat(i){
    const {R,c,v,w,pin}=this,k=9*i,j=3*i,p=pin[i],[x,y,z]=p.anchor
    for(let r=0;r<3;r++)c[j+r]=p.pivot[r]-(R[k+3*r]*x+R[k+3*r+1]*y+R[k+3*r+2]*z)
    const rx=c[j]-p.pivot[0],ry=c[j+1]-p.pivot[1],rz=c[j+2]-p.pivot[2]
    v[j]=w[j+1]*rz-w[j+2]*ry;v[j+1]=w[j+2]*rx-w[j]*rz;v[j+2]=w[j]*ry-w[j+1]*rx
  }
  forces(){
    const {c,v,w,a,g}=this
    this.prev.set(v)
    for(const i of this.active){
      const k=3*i,p=this.pin[i]
      let ax=0,ay=-g,az=0
      for(const z of this.fields){
        const x=this.origin(i,0),y=this.origin(i,1),d=this.origin(i,2)
        if(x<z.min[0]||x>z.max[0]||y<z.min[1]||y>z.max[1]||d<z.min[2]||d>z.max[2])continue
        ax+=z.a[0];ay+=z.a[1];az+=z.a[2]
      }
      a[k]=ax;a[k+1]=ay;a[k+2]=az
    }
    for(const o of this.agents){
      // Same controller as systems.js, four solver ticks along its own axis.
      const i=o.body,k=3*i+o.axis,h=DT/TICKS
      let x=this.origin(i,o.axis),s=v[k],used=0
      const from=s
      for(let n=0;n<TICKS;n++){
        let u
        if(o.type==='follow')u=16*(this.origin(o.target,o.axis)+v[3*o.target+o.axis]*n*h-x)-8*s
        else{
          const f=2*Math.PI*o.frequency,t=f*(this.time+n*h)+o.phase
          u=28*(o.origin+o.amplitude*Math.sin(t)-x)+10*(o.amplitude*f*Math.cos(t)-s)+(o.axis===1?g:0)
        }
        s+=(clamp(u,-o.limit,o.limit)+(o.axis===1?a[k]:0))*h
        x+=s*h
      }
      a[k]=(s-from)/DT
      void used
    }
    for(const i of this.active){
      const k=3*i,p=this.pin[i],damp=1/(1+(this.world.items[i].drag??.08)*DT)
      if(p){
        const m=1/this.im[i],K=this.K,t=9*i
        this.tensor(i)
        const rx=c[k]-p.pivot[0],ry=c[k+1]-p.pivot[1],rz=c[k+2]-p.pivot[2],fx=m*a[k]*DT,fy=m*a[k+1]*DT,fz=m*a[k+2]*DT
        const x=ry*fz-rz*fy,y=rz*fx-rx*fz,z=rx*fy-ry*fx
        w[k]+=K[t]*x+K[t+1]*y+K[t+2]*z;w[k+1]+=K[t+3]*x+K[t+4]*y+K[t+5]*z;w[k+2]+=K[t+6]*x+K[t+7]*y+K[t+8]*z
        if(p.axis){const u=p.axis,s=w[k]*u[0]+w[k+1]*u[1]+w[k+2]*u[2];w[k]=s*u[0];w[k+1]=s*u[1];w[k+2]=s*u[2]}
      }else{
        v[k]+=a[k]*DT;v[k+1]+=a[k+1]*DT;v[k+2]+=a[k+2]*DT
        if(this.kind[i]!==0)this.tensor(i)
      }
      w[k]*=damp;w[k+1]*=damp;w[k+2]*=damp
    }
  }
  // First touch of a pair within h seconds. Safe steps along the closest direction.
  hitTime(a,b,h){
    const {c,q,v,w}=this,ka=3*a,kb=3*b,moves=b>=0&&this.awake[b],back=this.back=(DT-this.now)/2-LAG
    const save=this.saved??=new Float64Array(14)
    for(let j=0;j<3;j++){save[j]=c[ka+j];if(b>=0)save[7+j]=c[kb+j]}
    for(let j=0;j<4;j++){save[3+j]=q[4*a+j];if(b>=0)save[10+j]=q[4*b+j]}
    const spin=(i,k)=>this.kind[i]===0&&!this.pin[i]?0:Math.sqrt(w[k]*w[k]+w[k+1]*w[k+1]+w[k+2]*w[k+2])*this.radius[i]
    const turn=spin(a,ka)+(moves?spin(b,kb):0)
    let t=0,result=-1
    const slot=this.count
    for(let it=0;it<12;it++){
      if(!this.touch(a,b,1e3))break
      const n=3*slot,N=this.N,A=this.a
      let close=0
      for(let j=0;j<3;j++)close-=N[n+j]*((v[ka+j]-back*A[ka+j])-(moves?v[kb+j]-back*A[kb+j]:0))
      close+=turn
      if(this.gap<=SKIN){
        const at=t+Math.max(0,this.gap)/close
        if(close>0&&at<=h)result=at
        break
      }
      if(close<=1e-6)break
      const step=(this.gap-SKIN/2)/close
      if(t+step>h)break
      t+=step
      this.place(a,save,0,t)
      if(moves)this.place(b,save,7,t)
    }
    // Restore. Contact geometry in the slot stays at the touch time.
    for(let j=0;j<3;j++){c[ka+j]=save[j];if(b>=0)c[kb+j]=save[7+j]}
    for(let j=0;j<4;j++){q[4*a+j]=save[3+j];if(b>=0)q[4*b+j]=save[10+j]}
    if(t>0){if(this.kind[a]!==0)this.rotate(a);if(moves&&this.kind[b]!==0)this.rotate(b)}
    return result
  }
  place(i,save,o,t){
    const {c,q,v,w,a}=this,k=3*i,wx=w[k],wy=w[k+1],wz=w[k+2],s=Math.sqrt(wx*wx+wy*wy+wz*wz)
    for(let j=0;j<3;j++)c[k+j]=save[o+j]+(v[k+j]-this.back*a[k+j])*t
    if(this.kind[i]===0&&!this.pin[i]||s<1e-7)return
    const f=Math.sin(s*t/2)/s,x=wx*f,y=wy*f,z=wz*f,m=Math.cos(s*t/2),X=save[o+3],Y=save[o+4],Z=save[o+5],W=save[o+6],j=4*i
    q[j]=m*X+x*W+y*Z-z*Y;q[j+1]=m*Y+y*W+z*X-x*Z;q[j+2]=m*Z+z*W+x*Y-y*X;q[j+3]=m*W-x*X-y*Y-z*Z
    this.rotate(i)
    if(this.pin[i]){
      const p=this.pin[i],R=this.R,r=9*i,[px,py,pz]=p.anchor
      for(let u=0;u<3;u++)c[k+u]=p.pivot[u]-(R[r+3*u]*px+R[r+3*u+1]*py+R[r+3*u+2]*pz)
    }
  }
  // Pairs that could meet during this step.
  pairs(){
    const {c,v,active,awake,radius,boxes,n}=this,list=this.list??=[]
    let m=0
    for(let q=0;q<active.length;q++){
      const i=active[q],k=3*i,s=Math.sqrt(v[k]*v[k]+v[k+1]*v[k+1]+v[k+2]*v[k+2])
      const r=radius[i]+s*DT+.02
      if(this.floor&&c[k+1]<r){list[m++]=i;list[m++]=-1}
      if(this.ballistic)continue
      for(const j of this.fixed){
        const b=6*j
        if(c[k]+r<boxes[b]||c[k]-r>boxes[b+3]||c[k+1]+r<boxes[b+1]||c[k+1]-r>boxes[b+4]||c[k+2]+r<boxes[b+2]||c[k+2]-r>boxes[b+5])continue
        if(this.nocollide.size&&this.nocollide.has(Math.min(i,j)*n+Math.max(i,j)))continue
        list[m++]=i;list[m++]=j
      }
      for(const j of this.moving){
        if(j===i||awake[j]&&j<i)continue
        const x=c[k]-c[3*j],y=c[k+1]-c[3*j+1],z=c[k+2]-c[3*j+2],u=3*j
        const reach=r+radius[j]+(awake[j]?Math.sqrt(v[u]*v[u]+v[u+1]*v[u+1]+v[u+2]*v[u+2])*DT:0)
        if(x*x+y*y+z*z<reach*reach){list[m++]=i;list[m++]=j}
      }
    }
    return m
  }
  // One coarse step. onContact(a,b,tick) reports touches. sample draws from the spread.
  step(onContact=null,sample=null,record=null){
    const {v,w,touched,awake}=this
    this.now=0
    this.forces()
    this.count=0
    touched.fill(0)
    const m=this.pairs(),list=this.list,used=this.used??=new Uint8Array(4096)
    // Velocities hold their end-of-step value. Contacts are judged at the true speed.
    this.shift(-DT)
    for(let p=0;p<m;p+=2){
      used[p]=0
      if(!this.touch(list[p],list[p+1],SKIN))continue
      if(list[p+1]>=0)this.wakeOn(list[p],list[p+1])
      this.add(list[p],list[p+1],0,false)
      used[p]=1
    }
    this.respond(0)
    for(let event=0;event<5;event++){
      const rem=DT-this.now
      if(rem<1e-6)break
      let first=rem,which=-1
      for(let p=0;p<m;p+=2){
        if(used[p])continue
        const t=this.hitTime(list[p],list[p+1],first)
        if(t>=0&&(t<first||which<0)){first=t;which=p}
      }
      if(which<0)break
      // Rapier notices the touch at the end of a tick and answers in the next one.
      const at=Math.ceil((this.now+first)*120-1e-6)*TICK
      if(at>=DT-1e-6)break
      this.advance(at-this.now)
      const from=this.count
      this.shift(-(DT-this.now))
      for(let p=0;p<m;p+=2)if(!used[p]&&(p===which||this.touch(list[p],list[p+1],0))){
        if(!this.touch(list[p],list[p+1],p===which?.3:0))continue
        if(list[p+1]>=0)this.wakeOn(list[p],list[p+1])
        this.add(list[p],list[p+1],this.now,true)
        used[p]=1
      }
      this.respond(from)
    }
    this.advance(DT-this.now)
    this.support.clear()
    for(let e=0;e<this.count;e++){
      let j=0
      for(let i=0;i<this.np[e];i++)j+=this.total[12*e+3*i]
      if(j>0)this.support.set(this.A[e]*this.n+this.B[e],this.shock||this.fresh[e]?0:j)
    }
    if(onContact)for(let e=0;e<this.count;e++)onContact(this.A[e],this.B[e],(this.time+this.when[e])*120)
    if(this.count&&(this.net||record))this.correct(sample,record)
    for(let e=0;e<this.count;e++)if(!this.fresh[e]&&this.gap0[e]<-.001)this.part(e)
    this.time+=DT
    // Rest: slow for a fifth of a second while touching something.
    let keep=0
    for(const i of this.active){
      const k=3*i,s=v[k]*v[k]+v[k+1]*v[k+1]+v[k+2]*v[k+2],r=w[k]*w[k]+w[k+1]*w[k+1]+w[k+2]*w[k+2]
      if(touched[i]&&s<.0025&&r<.0064&&!this.driven.has(i)&&!this.fields.length){
        if(++this.still[i]>6){awake[i]=0;v[k]=v[k+1]=v[k+2]=w[k]=w[k+1]=w[k+2]=0;continue}
      }else this.still[i]=0
      this.active[keep++]=i
    }
    this.active.length=keep
  }
  wakeOn(i,j){
    if(!this.dynamic[j]||this.awake[j])return
    const k=3*i,v=this.v,w=this.w
    if(v[k]*v[k]+v[k+1]*v[k+1]+v[k+2]*v[k+2]+(w[k]*w[k]+w[k+1]*w[k+1]+w[k+2]*w[k+2])*this.radius[i]**2<.0004)return
    const before=this.active.length
    this.wake(j)
    for(let q=before;q<this.active.length;q++)this.a.fill(0,3*this.active[q],3*this.active[q]+3)
  }
  shift(h){
    const {v,a}=this
    for(const i of this.active)if(!this.pin[i]){const k=3*i;v[k]+=h*a[k];v[k+1]+=h*a[k+1];v[k+2]+=h*a[k+2]}
  }
  // Impacts first, at the speed of the moment. Support and sliding follow and
  // act over the rest of the step.
  respond(from){
    const {a,v,J,total,touched,np}=this,left=DT-this.now
    let hit=false
    if(!from)this.shock=false
    for(let e=from;e<this.count;e++)if(this.impact[e])hit=true
    if(hit){
      this.shock=true
      this.solve()
      for(let e=0;e<this.count;e++){
        this.impact[e]=0
        for(let i=12*e;i<12*e+3*np[e];i++){total[i]+=J[i];J[i]=0}
        for(let i=4*e;i<4*e+4;i++)this.target[i]=0
      }
      for(let e=from;e<this.count;e++)this.part(e)
    }
    for(const i of this.active){
      if(this.pin[i])continue
      const k=3*i,h=hit&&touched[i]?Math.max(0,left-TICK):left
      this.prev[k]=v[k];this.prev[k+1]=v[k+1];this.prev[k+2]=v[k+2]
      v[k]+=h*a[k];v[k+1]+=h*a[k+1];v[k+2]+=h*a[k+2]
    }
    if(!this.count)return
    if(!hit&&from===0)this.warm()
    this.solve()
    for(let e=0;e<this.count;e++)for(let i=12*e;i<12*e+3*np[e];i++){total[i]+=J[i];J[i]=0}
    for(const i of this.active)if(touched[i]&&!this.pin[i]){
      const k=3*i
      for(let j=0;j<3;j++)a[k+j]=(v[k+j]-this.prev[k+j])/left
    }
  }
  // Start resting contacts from last step's support, so stacks settle in few rounds.
  warm(){
    const {A,B,J,P,N,np,v,w,K,awake,im,n}=this,old=this.support
    if(old.size)for(let e=0;e<this.count;e++){
      const a=A[e],b=B[e],push=old.get(a*n+b)
      if(!push)continue
      const live=b>=0&&awake[b],j=.95*push/np[e]
      for(let i=0;i<np[e];i++){
        const k=12*e+3*i
        J[k]=j
        for(let side=0;side<(live?2:1);side++){
          const o=side?b:a,s=side?-j:j,q=3*o,t=9*o,p=this.pin[o],c=p?p.pivot:null
          const rx=P[k]-(c?c[0]:this.c[q]),ry=P[k+1]-(c?c[1]:this.c[q+1]),rz=P[k+2]-(c?c[2]:this.c[q+2])
          const x=N[3*e]*s,y=N[3*e+1]*s,z=N[3*e+2]*s,X=ry*z-rz*y,Y=rz*x-rx*z,Z=rx*y-ry*x
          if(!p){v[q]+=im[o]*x;v[q+1]+=im[o]*y;v[q+2]+=im[o]*z}
          w[q]+=K[t]*X+K[t+1]*Y+K[t+2]*Z;w[q+1]+=K[t+3]*X+K[t+4]*Y+K[t+5]*Z;w[q+2]+=K[t+6]*X+K[t+7]*Y+K[t+8]*Z
        }
      }
    }
  }
  // Overlap is pushed out within a few ticks.
  part(e){
    const i=this.A[e],j=this.B[e],g=this.gap0[e]
    if(g>=0)return
    const {c,N,awake}=this,ma=this.pin[i]?0:this.im[i],mb=j>=0&&awake[j]&&!this.pin[j]?this.im[j]:0,s=ma+mb
    if(!s)return
    const d=Math.min(.12,-g)/s
    for(let k=0;k<3;k++){c[3*i+k]+=N[3*e+k]*d*ma;if(mb)c[3*j+k]-=N[3*e+k]*d*mb}
    this.gap0[e]=0
  }
  // Contact-frame description of one touching pair, then the learned correction.
  features(e){
    const x=this.x,{A,B,N,T,P,total:J,np,c,awake}=this,a=A[e],b=B[e],s=3*e,p=12*e,t=6*e,count=np[e]
    const n0=N[s],n1=N[s+1],n2=N[s+2],a0=T[t],a1=T[t+1],a2=T[t+2],b0=T[t+3],b1=T[t+4],b2=T[t+5]
    let px=0,py=0,pz=0,jn=0,j1=0,j2=0
    for(let i=0;i<count;i++){
      px+=P[p+3*i]/count;py+=P[p+3*i+1]/count;pz+=P[p+3*i+2]/count
      jn+=J[p+3*i];j1+=J[p+3*i+1];j2+=J[p+3*i+2]
    }
    const live=b>=0&&awake[b],pa=this.pin[a],pb=b>=0?this.pin[b]:null
    const ma=pa?this.give(a,px,py,pz,n0,n1,n2):this.im[a],mb=live?(pb?this.give(b,px,py,pz,n0,n1,n2):this.im[b]):0
    const mass=1/Math.max(1e-6,ma+mb)
    const vx=this.pre[s],vy=this.pre[s+1],vz=this.pre[s+2],speed=Math.sqrt(vx*vx+vy*vy+vz*vz)
    const W=this.preW,Q=6*e,turn=Math.sqrt(W[Q]*W[Q]+W[Q+1]*W[Q+1]+W[Q+2]*W[Q+2])*this.radius[a]+(live?Math.sqrt(W[Q+3]*W[Q+3]+W[Q+4]*W[Q+4]+W[Q+5]*W[Q+5])*this.radius[b]:0)
    const scale=speed+.3*turn+.05,f=1/scale,unit=f/mass
    const dot=(i,X,Y,Z)=>i===0?X*n0+Y*n1+Z*n2:i===1?X*a0+Y*a1+Z*a2:X*b0+Y*b1+Z*b2
    const ra=this.radius[a],rb=live?this.radius[b]:1
    const ax=pa?pa.pivot[0]:c[3*a],ay=pa?pa.pivot[1]:c[3*a+1],az=pa?pa.pivot[2]:c[3*a+2]
    const bx=live?(pb?pb.pivot[0]:c[3*b]):px,by=live?(pb?pb.pivot[1]:c[3*b+1]):py,bz=live?(pb?pb.pivot[2]:c[3*b+2]):pz
    x.fill(0)
    x[0]=(vx*n0+vy*n1+vz*n2)*f;x[1]=(vx*a0+vy*a1+vz*a2)*f;x[2]=Math.log(scale)
    x[3]=jn*unit;x[4]=j1*unit;x[5]=j2*unit
    for(let i=0;i<3;i++){
      const w=this.preW,q=6*e
      x[6+i]=dot(i,w[q],w[q+1],w[q+2])*ra*f
      x[9+i]=live?dot(i,w[q+3],w[q+4],w[q+5])*rb*f:0
      x[12+i]=dot(i,px-ax,py-ay,pz-az)/ra
      x[15+i]=live?dot(i,px-bx,py-by,pz-bz)/rb:0
      const u=this.jsum,ka=3*a,kb=3*b
      x[18+i]=dot(i,u[ka],u[ka+1],u[ka+2])*unit-(i===0?jn:i===1?j1:j2)*unit
      x[21+i]=live?dot(i,u[kb],u[kb+1],u[kb+2])*unit+(i===0?jn:i===1?j1:j2)*unit:0
      x[24+i]=dot(i,0,1,0)
    }
    x[27]=b<0?(this.mu[a]+.65)/2:(this.mu[a]+this.mu[b])/2
    x[28]=b<0?this.rest[a]/2:(this.rest[a]+this.rest[b])/2
    x[29]=this.when[e]/DT;x[30]=this.fresh[e];x[31]=clamp(this.gap0[e]/.02,-2,2)
    x[32]=ma*mass;x[33]=live?1:0
    x[34+this.kind[a]]=1;x[39+(b<0?5:this.kind[b])]=1
    x[45]=count/4
    let e1=0,e2=0
    for(let i=0;i<count;i++){
      const X=P[p+3*i]-px,Y=P[p+3*i+1]-py,Z=P[p+3*i+2]-pz
      e1=Math.max(e1,Math.abs(dot(1,X,Y,Z)));e2=Math.max(e2,Math.abs(dot(2,X,Y,Z)))
    }
    x[46]=e1/ra;x[47]=e2/ra
    x[48]=this.g*DT*f;x[49]=pa?1:0;x[50]=pb?1:0
    x[51]=clamp(Math.log(ra/Math.min(rb,5)),-3,3);x[52]=Math.log(ra)
    for(let i=0;i<3;i++)x[53+i]=(this.half[3*a+i]/ra)
    if(live)for(let i=0;i<3;i++)x[56+i]=this.half[3*b+i]/rb
    x[59]=mass*this.radius[a]**2*this.K[9*a+(Math.abs(n1)>.7?0:4)]
    this.eMass=mass;this.eScale=scale;this.ePoint=[px,py,pz]
    return x
  }
  correct(sample,record){
    const {A,B,N,T,total:J,np,jsum,dv,dw,dx,awake}=this
    for(const i of this.active){const k=3*i;for(let j=0;j<3;j++)jsum[k+j]=dv[k+j]=dw[k+j]=dx[k+j]=0}
    for(let e=0;e<this.count;e++){
      const s=3*e,t=6*e,p=12*e
      for(let i=0;i<np[e];i++)for(let j=0;j<3;j++){
        const u=N[s+j]*J[p+3*i]+T[t+j]*J[p+3*i+1]+T[t+3+j]*J[p+3*i+2]
        jsum[3*A[e]+j]+=u
        if(B[e]>=0&&awake[B[e]])jsum[3*B[e]+j]-=u
      }
    }
    for(let e=0;e<this.count;e++){
      const a=A[e],b=B[e],s=3*e,t=6*e
      // A ball on a fixed surface is already exact. The network handles the rest.
      if(this.kind[a]===0&&!(b>=0&&awake[b]))continue
      const x=this.features(e)
      if(record)record(this,e,x)
      if(!this.net)continue
      // Outputs in the contact frame: impulse, turn of a, turn of b, shift, two spreads.
      if(x[0]*this.eScale>-(this.net.gate??0))continue
      const o=infer(this.net,x),S=this.eScale,m=this.eMass*S
      const sv=Math.exp(clamp(o[12],-7,1))*this.net.spread,sw=Math.exp(clamp(o[13],-7,1))*this.net.spread
      if(sample){for(let d=0;d<3;d++)o[d]+=sv*sample();for(let d=3;d<9;d++)o[d]+=sw*sample()}
      for(let side=0;side<(b>=0&&awake[b]?2:1);side++){
        const i=side?b:a,k=3*i,pin=this.pin[i],im=pin?0:this.im[i],h=(side?-1:1)*m*im,turn=S/this.radius[i],y=side?6:3
        for(let d=0;d<3;d++){
          const n=N[s+d],u=T[t+d],r=T[t+3+d]
          dv[k+d]+=h*(n*o[0]+u*o[1]+r*o[2])
          dw[k+d]+=turn*(n*o[y]+u*o[y+1]+r*o[y+2])
          dx[k+d]+=h*DT*(n*o[9]+u*o[10]+r*o[11])
        }
        this.varV[i]+=(h*sv)**2
      }
    }
    if(!this.net)return
    for(const i of this.active){
      const k=3*i
      for(let j=0;j<3;j++){this.v[k+j]+=dv[k+j];this.w[k+j]+=dw[k+j];this.c[k+j]+=dx[k+j]}
      const p=this.pin[i]
      if(p){
        const u=p.axis,w=this.w
        if(u){const g=w[k]*u[0]+w[k+1]*u[1]+w[k+2]*u[2];w[k]=g*u[0];w[k+1]=g*u[1];w[k+2]=g*u[2]}
        this.seat(i)
      }
    }
  }
}
const U=new Float64Array(3),M=new Float64Array(3),ENDS=[-1,1]
// Rapier rows as centre-of-mass state, for training.
Predictor.State=class{
  constructor(m,rows){
    const q=m.q.slice(),R=m.R.slice(),c=m.c.slice()
    this.v=new Float64Array(3*m.n);this.w=new Float64Array(3*m.n);this.c=new Float64Array(3*m.n)
    for(let i=0;i<m.n;i++)if(m.dynamic[i]){
      for(let j=0;j<4;j++)m.q[4*i+j]=rows[13*i+3+j]
      m.rotate(i)
      for(let j=0;j<3;j++){
        const k=9*i+3*j
        this.c[3*i+j]=rows[13*i+j]+m.R[k]*m.com[3*i]+m.R[k+1]*m.com[3*i+1]+m.R[k+2]*m.com[3*i+2]
        this.v[3*i+j]=rows[13*i+7+j];this.w[3*i+j]=rows[13*i+10+j]
      }
    }
    m.q.set(q);m.R.set(R);m.c.set(c)
  }
}

// ---------------------------------------------------------------- goals

export function gaussian(seed){
  let s=seed>>>0||1,spare=null
  const next=()=>{s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296}
  return ()=>{
    if(spare!==null){const v=spare;spare=null;return v}
    const r=Math.sqrt(-2*Math.log(1-next())),a=2*Math.PI*next()
    spare=r*Math.sin(a)
    return r*Math.cos(a)
  }
}

// Predicted motion scored by the evaluator that judges Rapier's motion.
// A simple stand-in for a scene read from a model, so that it can be forecast at all. Balls stay balls, light
// solid things become boxes, and hollow or fixed things become the boxes around their pieces, held still.
// Extra pieces go after the original items. owner says which item each one belongs to.
export function standIn(world,assets,goal,actor){
  if(!world.items.some(o=>o.asset&&!o.box))return null
  const items=[],extra=[],owner=world.items.map((_,i)=>i),falls=new Set((goal?.rules??[]).filter(r=>['topple','move','offSupport'].includes(r.kind)).flatMap(r=>[r.target,...(r.targets??[])]))
  for(const [i,o] of world.items.entries()){
    const a=o.asset&&!o.box?assets?.get(o.asset):null
    // Models opened the older way, in one piece, can be ramps and slides that boxes describe badly.
    if(!a||a.source?.split!=='things'){if(o.asset&&!o.box)return null;items.push(o);continue}
    const {asset,pieces,cavity,...plain}=o
    if(o.pieces&&(a.round??=isRound(a))){items.push({...plain,kind:'Ball',size:[1,1,1].map(()=>Math.max(...o.size))});continue}
    const box={...plain,kind:'Box'}
    if(i===actor||falls.has(i)||o.dynamic&&!cavity&&Math.max(...o.size)<.5){items.push(box);continue}
    const solid=a.solid??=convexPieces(a.vertices,a.indices),k=o.size.map((v,j)=>v/a.size[j]),q=eulerQuat(o.rot)
    const parts=(solid.pieces.length?solid.pieces:[a.vertices]).map(p=>{
      const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity]
      p.forEach((v,j)=>{lo[j%3]=Math.min(lo[j%3],v*k[j%3]);hi[j%3]=Math.max(hi[j%3],v*k[j%3])})
      const c=lo.map((v,j)=>(v+hi[j])/2),[x,y,z,w]=q,t=[2*(y*c[2]-z*c[1]),2*(z*c[0]-x*c[2]),2*(x*c[1]-y*c[0])]
      const turn=[c[0]+w*t[0]+y*t[2]-z*t[1],c[1]+w*t[1]+z*t[0]-x*t[2],c[2]+w*t[2]+x*t[1]-y*t[0]]
      return {...box,dynamic:false,vel:[0,0,0],pos:o.pos.map((v,j)=>v+turn[j]),size:lo.map((v,j)=>Math.max(.002,hi[j]-v))}
    })
    items.push(parts[0])
    for(const [j,p] of parts.slice(1).entries()){extra.push({...p,id:o.id+'/'+(j+1)});owner.push(i)}
  }
  return {world:{...world,items:[...items,...extra]},owner}
}

export class Forecaster{
  constructor(world,actor,goal,net,options={}){
    const {owner,real=world}=options
    this.owner=owner??null
    this.model=new Predictor(world,net,options)
    this.actor=actor;this.goal=goal
    this.apertures=(options.apertures??[]).filter(a=>a.valid!==false)
    const parts=[];if(owner)owner.forEach((o,i)=>(parts[o]??=[]).push(i))
    const m=this.model,body=i=>{
      const fixed=!m.dynamic[i],[x,y,z]=(real.items[i]??world.items[i]).pos,q=m.q0,still={x,y,z},turn={x:q[4*i],y:q[4*i+1],z:q[4*i+2],w:q[4*i+3]}
      return {collider:k=>parts[i]?.[k]??i,numColliders:()=>parts[i]?.length??1,
        translation:()=>fixed?still:{x:m.origin(i,0),y:m.origin(i,1),z:m.origin(i,2)},
        rotation:()=>fixed?turn:{x:m.q[4*i],y:m.q[4*i+1],z:m.q[4*i+2],w:m.q[4*i+3]},
        linvel:()=>({x:m.v[3*i],y:m.v[3*i+1],z:m.v[3*i+2]})}
    }
    const bodies=world.items.map((_,i)=>body(i))
    this.view={getRigidBody:i=>bodies[i],getCollider:i=>({parent:()=>bodies[owner?.[i]??i]}),
      contactPair:(a,b,call)=>{
        // Callers read the normal as pointing from the first body to the second.
        const swap=b<0||a>=0&&!m.dynamic[b],i=swap?a:b,j=swap?b:a
        m.count=0
        if(!m.touch(i,j,.012))return
        const s=swap?-1:1
        call({numSolverContacts:()=>1,normal:()=>({x:s*m.N[0],y:s*m.N[1],z:s*m.N[2]})},false)
      }}
    // Distance between the surface of the thrown object, taken as a ball, and the boxes that stand for another.
    this.view.gap=(a,b)=>{
      const p=[0,1,2].map(k=>m.origin(a,k)),r=m.kind[a]===0?m.half[3*a]:Math.min(...m.half.subarray(3*a,3*a+3))
      return Math.max(0,Math.min(...(parts[b]??[b]).map(i=>{
        const d=p.map((v,k)=>v-m.origin(i,k)),q=9*i
        return Math.hypot(...[0,1,2].map(k=>Math.max(0,Math.abs(d[0]*m.R[q+k]+d[1]*m.R[q+3+k]+d[2]*m.R[q+6+k])-m.half[3*i+k])))
      }))-r)
    }
    this.frozen={goal,source:actor,handle:actor,colliders:real.items.map((_,i)=>[i,i]),
      names:real.items.map(o=>o.name),kinds:real.items.map(o=>o.kind),sizes:real.items.map(o=>o.size),
      actorKind:world.items[actor].kind,actorHalf:world.items[actor].size.map(v=>v/2),
      floor:world.floor!==false,floorCollider:world.floor!==false?-1:null,apertures:this.apertures}
    const pairs=new Set()
    for(const r of goal?.rules??[]){
      if(r.via!=null)for(const t of r.targets??[r.target])pairs.add(key(r.via,t))
      for(const list of [r.causedBy,r.sequence])if(Array.isArray(list))
        for(const x of list)for(const y of list)if(x!==y)pairs.add(key(x,y))
    }
    this.pairs=pairs
  }
  run(vel,seconds,{sample=null,poses=false}={}){
    const m=this.model,{actor,goal}=this
    m.reset(actor,vel)
    const steps=Math.round(seconds*30),path=new Float32Array(3*(steps+1)),hits=new Map(),pairs=new Map()
    const metrics=goal?measurements(this.frozen,this.view):null
    const start=this.view.getRigidBody(actor).translation()
    const frames=poses?new Float32Array((steps+1)*7*m.moving.length):null
    let height=0,p=start
    const record=t=>{
      path[3*t]=p.x;path[3*t+1]=p.y;path[3*t+2]=p.z
      height=Math.max(height,p.y-start.y)
      metrics?.sample(p)
      if(frames){
        let k=t*7*m.moving.length
        for(const i of m.moving){
          for(let j=0;j<3;j++)frames[k++]=m.origin(i,j)
          for(let j=0;j<4;j++)frames[k++]=m.q[4*i+j]
        }
      }
    }
    const touch=(a,b,tick)=>{
      if(b<0)return
      if(this.owner){a=this.owner[a];b=this.owner[b]}
      tick=Math.max(1,Math.round(tick))
      if(a===actor||b===actor){const o=a===actor?b:a;if(!hits.has(o))hits.set(o,tick)}
      if(this.pairs.size){const k=key(a,b);if(this.pairs.has(k)&&!pairs.has(k))pairs.set(k,tick)}
    }
    record(0)
    const crossings=[]
    let t=1
    for(;t<=steps;t++){
      const before=p
      m.step(touch,sample)
      p={x:m.origin(actor,0),y:m.origin(actor,1),z:m.origin(actor,2)}
      if(!(Math.abs(p.x)+Math.abs(p.y)+Math.abs(p.z)<1e5))return null
      metrics?.step?.(4*t)
      for(const o of this.apertures)this.cross(o,before,p,t,crossings)
      record(t)
      if(!m.active.length)break
    }
    for(t++;t<=steps;t++)record(t)
    const row={vel,hits:[...hits].sort((x,y)=>x[1]-y[1]),height,distance:Math.hypot(p.x-start.x,p.z-start.z),path,frames,spread:m.varX[actor]}
    if(goal){
      const relay=goal.rules.find(r=>r.kind==='hit'&&r.via!=null),chain=goal.rules.find(r=>r.kind==='chain'&&r.via!=null)
      let events=null
      if(chain){
        let target=null,tick=null,direct=null,first=null
        for(const i of chain.targets){
          const k=pairs.get(key(chain.via,i)),h=hits.get(i)
          if(k!=null&&(tick==null||k<tick)){tick=k;target=i}
          if(h!=null&&(first==null||h<first)){first=h;direct=i}
        }
        events={actorToVia:hits.get(chain.via)??null,viaToTarget:tick,viaTargetIdx:target,directHit:first,directIdx:direct}
      }
      row.score=metrics.evaluate(row,p,relay?pairs.get(key(relay.via,relay.target))??null:null,crossings,events,pairs)
    }
    return row
  }
  // Passage through an opening, judged where the centre crosses its plane.
  cross(o,p,q,t,out){
    const n=o.axis??0,k='xyz'[n],d0=p[k]-o.plane,d1=q[k]-o.plane
    if(!(d0<0&&d1>=0||d0>0&&d1<=0))return
    const f=d0/(d0-d1),at={x:p.x+f*(q.x-p.x),y:p.y+f*(q.y-p.y),z:p.z+f*(q.z-p.z)},r=this.frozen.actorHalf
    const inside=['x','y','z'].every((a,i)=>i===n||at[a]-r[i]>=o[a+'Min']-.025&&at[a]+r[i]<=o[a+'Max']+.025)
    const tick=4*(t-1+f),pace=Math.max(.2,Math.abs(d1-d0)/4),wide=((o[k+'Max']-o[k+'Min'])/2+r[n])/pace
    out.push({id:o.id,name:o.name,axis:n,dir:d1>=d0?1:-1,enterTick:tick-wide,exitTick:tick+wide,planeTick:tick,tick:tick+wide,
      inside,enteredInside:inside,complete:true,overTop:!inside&&n!==1&&at.y-r[1]>=(o.wallTop??o.yMax)-.05,yBottom:at.y-r[1],yTop:at.y+r[1],z:at.z})
  }
}
const key=(a,b)=>a<b?a+':'+b:b+':'+a

// ---------------------------------------------------------------- search

const sig=v=>v.map(x=>Math.fround(x)||0).join('/')

// What a forecast says about its own chance of being right. See worldmodel/trust.py.
export const TRUST=20
export function trustFeatures(row,vary,goal,seconds,items){
  const s=row.score,x=new Float64Array(TRUST),n=goal.rules.length,kinds=new Set(goal.rules.map(r=>r.kind))
  const need=new Set(goal.rules.flatMap(r=>[r.target,r.via,...(r.targets??[])]).filter(i=>i!=null))
  const first=row.hits.find(h=>need.has(h[0])),before=first?row.hits.filter(h=>h[1]<first[1]).length:row.hits.length
  x[0]=s.pass?1:0;x[1]=vary.pass;x[2]=Math.min(3,s.loss);x[3]=Math.min(3,vary.loss)
  x[4]=Math.log(1e-3+vary.end);x[5]=before;x[6]=first?first[1]/120/seconds:1
  x[7]=row.hits.length;x[8]=row.moved;x[9]=s.passed/n
  x[10]=kinds.has('hit')?1:0;x[11]=kinds.has('avoid')?1:0;x[12]=kinds.has('near')?1:0;x[13]=kinds.has('move')?1:0
  x[14]=kinds.has('topple')?1:0;x[15]=kinds.has('through')||kinds.has('chain')?1:0
  x[16]=goal.rules.some(r=>r.deadline!=null||r.via!=null||r.after!=null)?1:0
  x[17]=Math.hypot(...row.vel)/10;x[18]=items/20;x[19]=s.pass?vary.pass*before:0
  return x
}
function chance(trust,x){
  if(!trust)return (x[0]?.35:.0)+.6*x[1]*(x[0]?1:.5)+.05*Math.exp(-3*x[2])
  let h=Float64Array.from(x,(v,i)=>(v-trust.mean[i])/trust.std[i])
  trust.layers.forEach((l,k)=>{
    const out=new Float64Array(l.b.length),n=h.length
    for(let r=0;r<out.length;r++){let t=l.b[r];for(let i=0;i<n;i++)t+=h[i]*l.w[r*n+i];out[r]=k===trust.layers.length-1?t:Math.tanh(t)}
    h=out
  })
  return 1/(1+Math.exp(-h[0]))
}

// Chooses which launches Rapier should run next. It never says a goal is met.
//   const search=new LaunchSearch(world,actor,goal,params,{model})
//   actions=search.next(8,rowsSoFar)   // [{id,vel,forecast}], best first
export class LaunchSearch{
  constructor(world,actor,goal,p,options={}){
    const stand=options.standIn??null
    this.reason=notCovered(stand?.world??world,goal)
    if(this.reason)throw Error(this.reason)
    const model=options.model
    this.options={first:32,batch:32,most:640,tries:3,after:stand&&goal.rules.some(r=>['offSupport','topple','move'].includes(r.kind))?12:Infinity,...options}
    this.plain=null
    this.trust=options.trust===null?null:options.trust??model?.trust??null
    this.p=p;this.goal=goal;this.actor=actor;this.world=world
    this.cast=new Forecaster(stand?.world??world,actor,goal,options.net??null,{ballistic:options.ballistic,apertures:resolveLiveApertures(world),...(stand?{owner:stand.owner,real:world}:{})})
    this.bank=planner(world,goal,{...p,count:1024})(0,[]).slice(1).map(a=>a.vel)
    this.seen=new Set([sig(world.items[actor].vel)])
    this.pool=[];this.at=0;this.wiggle=1;this.id=1;this.made=0
    this.sample=gaussian(3181)
    this.items=world.items.length
    this.parents=new Map();this.routes=new Map();this.sent=new Map()
  }
  forecast(vel,parent=null){
    const {seconds}=this.p,row=this.cast.run(vel,seconds)
    this.made++
    if(!row)return null
    row.moved=0
    const m=this.cast.model
    for(const i of m.moving)if(i!==this.actor&&Math.hypot(m.c[3*i]-m.c0[3*i],m.c[3*i+1]-m.c0[3*i+1],m.c[3*i+2]-m.c0[3*i+2])>.05)row.moved++
    const c={vel,row,parent,vary:{pass:row.score.pass?1:0,loss:row.score.loss,end:.05},steady:false}
    // Repeat the promising ones with a slightly different push and drawn contact errors.
    if(row.score.pass||row.score.loss<.12)this.steady(c)
    c.x=trustFeatures(row,c.vary,this.goal,seconds,this.items)
    c.chance=chance(this.trust,c.x)
    return c
  }
  steady(c){
    const {seconds}=this.p,n=this.options.tries,end=c.row.path.slice(-3)
    let pass=0,loss=0,far=0
    for(let i=0;i<n;i++){
      const k=1+.006*this.sample(),t=.006*this.sample(),[x,y,z]=c.vel
      const row=this.cast.run([k*(x*Math.cos(t)-z*Math.sin(t)),y*(1+.006*this.sample()),k*(x*Math.sin(t)+z*Math.cos(t))],seconds,{sample:this.cast.model.net?this.sample:null})
      this.made++
      if(!row)continue
      if(row.score.pass)pass++
      loss+=row.score.loss/n
      far+=Math.hypot(...[0,1,2].map(j=>row.path.at(j-3)-end[j]))/n
    }
    c.vary={pass:pass/n,loss,end:far}
    c.steady=true
  }
  add(vel,parent=null){
    const k=sig(vel)
    if(this.seen.has(k))return
    this.seen.add(k)
    const c=this.forecast(vel,parent)
    if(c)this.pool.push(c)
  }
  near(vel,radius){
    const {min,max,down,up,heading,spread}=this.p,k=this.wiggle++,rad=Math.PI/180
    const speed=clamp(Math.hypot(vel[0],vel[2])+(halton(k,2)*2-1)*(max-min)*radius,min,max)
    const turn=(((Math.atan2(vel[2],vel[0])/rad+(halton(k,3)*2-1)*Math.min(spread,70)*radius-heading+180)%360+360)%360)-180
    const h=(heading+clamp(turn,-spread,spread))*rad
    return [Math.cos(h)*speed,clamp(vel[1]+(halton(k,5)*2-1)*(up-down)*radius,down,up),Math.sin(h)*speed]
  }
  // Rank value: chance of working, shifted by what Rapier said about the parent,
  // and lowered beside launches that already failed.
  value(c,failed){
    let v=c.chance*.7**(this.routes.get(this.route(c.row))??0)
    if(c.parent){
      const {real,guess}=c.parent,l=Math.max(0,real+c.row.score.loss-guess)
      v=Math.max(v,.25*Math.exp(-4*l))
    }
    const {min,max,down,up}=this.p
    for(const f of failed){
      const d=((f[0]-c.vel[0])**2+(f[2]-c.vel[2])**2)/((max-min)*.05+.05)**2+(f[1]-c.vel[1])**2/((up-down)*.05+.05)**2
      if(d<4)v*=1-.75*Math.exp(-d)
    }
    return v
  }
  // Worth a real run now: forecast to work, also with small changes to the push.
  likely(c,failed){
    const v=c.row.score.pass&&c.vary.pass>.6?Math.max(c.chance,.6):c.chance
    return v>.5&&this.value(c,failed)/Math.max(1e-6,c.chance)*v>.35?1:0
  }
  // Launches forecast to touch the same things in the same order tend to fail together.
  route(row){return (row.score.pass?'+':'-')+row.hits.map(h=>h[0]).join('/')}
  // The search that uses no forecast, a few launches at a time. Each launch it asks for has not been run yet.
  unaided(n,rows){
    const s=this.plain??={next:planner(this.world,this.goal,this.p),round:0,queue:[]},ran=new Set(rows.map(r=>sig(r.vel))),out=[]
    while(out.length<n){
      if(!s.queue.length){if(s.round>2)break;s.queue=s.next(s.round++,rows)}
      const a=s.queue.shift()
      if(!a||ran.has(sig(a.vel)))continue
      ran.add(sig(a.vel));this.seen.add(sig(a.vel));out.push({id:this.id++,vel:a.vel})
    }
    return out
  }
  // Returns at most n launches, fewer when only some look worth a real run.
  next(n,rows=[]){
    // In an opened scene simple boxes stand in for real shapes, and are often wrong about what tips over or falls
    // off. For such goals, take turns with the search that does not depend on them once the first forecasts miss.
    if(rows.filter(r=>r.id).length>=this.options.after&&(this.turn=!this.turn)){
      const plain=this.unaided(n,rows)
      if(plain.length)return plain
    }
    const {first,batch,most}=this.options,real=rows.filter(r=>r.id&&r.score)
    const failed=real.filter(r=>!r.score.pass).map(r=>r.vel)
    for(const r of real)if(!r.score.pass&&this.sent.has(sig(r.vel))){
      const k=this.sent.get(sig(r.vel))
      this.sent.delete(sig(r.vel))
      this.routes.set(k,(this.routes.get(k)??0)+1)
    }
    const cap=Math.max(most,this.made+batch)
    const good=()=>this.pool.reduce((k,c)=>k+this.likely(c,failed),0)
    const grow=k=>{for(let i=0;i<k&&this.at<this.bank.length&&this.made<cap;i++)this.add(this.bank[this.at++])}
    const look=()=>{ // around the best forecasts and the best real misses
      const best=[...this.pool].sort((a,b)=>b.chance-a.chance||a.row.score.loss-b.row.score.loss).slice(0,4)
      for(let i=0;i<batch>>2&&best.length&&this.made<cap;i++)this.add(this.near(best[i%best.length].vel,i%2?.05:.14))
      const miss=[...real].sort(bestFirst).slice(0,3)
      for(let i=0;i<batch>>2&&miss.length&&this.made<cap;i++){
        const r=miss[i%miss.length],k=sig(r.vel)
        if(!this.parents.has(k))this.parents.set(k,{real:r.score.loss,guess:this.cast.run(r.vel,this.p.seconds)?.score.loss??r.score.loss})
        this.add(this.near(r.vel,i%2?.03:.1),this.parents.get(k))
      }
    }
    // Stop forecasting once something looks likely. Rapier is the better judge.
    while(this.at<first&&good()<2&&this.made<cap)grow(4)
    for(let k=0;k<60&&!good()&&this.made<cap;k++){grow(batch>>1);look()}
    const out=[]
    let lead=0
    while(out.length<n&&this.pool.length){
      let top=0,value=-1
      this.pool.forEach((c,i)=>{const v=this.value(c,failed)-1e-3*Math.min(9,c.row.score.loss);if(v>value||i===0){value=v;top=i}})
      if(out.length&&value<.4*lead)break
      lead=Math.max(lead,value)
      const [c]=this.pool.splice(top,1)
      this.sent.set(sig(c.vel),this.route(c.row))
      out.push({id:this.id++,vel:c.vel,forecast:{chance:c.chance,spread:c.vary.end,path:c.row.path,score:c.row.score,verified:false,x:c.x}})
      failed.push(c.vel) // spread the batch out
    }
    while(!out.length&&this.at<this.bank.length){
      const vel=this.bank[this.at++]
      if(!this.seen.has(sig(vel))){this.seen.add(sig(vel));out.push({id:this.id++,vel})}
    }
    return out
  }
}
