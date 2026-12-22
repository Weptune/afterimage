// Bounds and target motion are available before the first simulation.
// Aim at a mix of airborne and ground-level intercepts, in launch coordinates.
import {halton} from '../../src/branches.js'
const clip=(v,lo,hi)=>Math.max(lo,Math.min(hi,v))
const unit=(x,lo,hi)=>clip(2*(x-lo)/(hi-lo)-1,-.999,.999)
export function intercepts(t,offset=0,n=96){
  const p=t.params
  const a=p.heading*Math.PI/180,c=Math.cos(a),s=Math.sin(a)
  const [vx,vy,vz]=t.velocity
  const d=Math.hypot(t.target[0]-t.start[0],t.target[2]-t.start[2])
  const height=t.target[1]-t.start[1]
  const start=Math.min(.98,d/p.max)
  return Array.from({length:n},(_,i)=>{
    const j=i+1+offset
    const x=halton(j,2),y=halton(j,3),z=halton(j,5)
    const time=start+(1-start)*(t.kind==='near'?.5+.5*x:x*x)
    const along=d/time+c*vx+s*vz,side=c*vz-s*vx
    const speed=Math.hypot(along,side)
    const angle=Math.atan2(side,along)*180/Math.PI
    const fall=.5*t.gravity*time
    const meet=Math.max(height/time+vy,fall)
    const mode=j%7
    const lift=mode===0?p.down+(p.up-p.down)*y:mode===1?.25*y:
      mode===2?height/time+vy+.65*(y-.5):meet+(y-.5)*1.5
    const aim=angle*(mode===0?2*z-.5:.7+.55*z)+(halton(j,11)-.5)*7
    const forward=mode===0?p.min+(p.max-p.min)*x:speed+(halton(j,13)-.36)*1.25
    return [unit(forward,p.min,p.max),unit(aim,-p.spread,p.spread),unit(lift,p.down,p.up)]
  })
}
