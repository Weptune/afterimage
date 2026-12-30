import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'

export function warehouseView(onGoal){
  const el=document.getElementById('view')
  const renderer=new T.WebGLRenderer({antialias:true})
  renderer.setPixelRatio(Math.min(devicePixelRatio,2))
  renderer.shadowMap.enabled=true
  renderer.shadowMap.type=T.PCFSoftShadowMap
  el.append(renderer.domElement)
  const scene=new T.Scene(),cam=new T.OrthographicCamera(-6,6,5,-5,.05,100)
  scene.background=new T.Color(0xdce4e8)
  const orbit=new OrbitControls(cam,renderer.domElement)
  orbit.maxPolarAngle=1.4
  orbit.enablePan=false
  orbit.minZoom=.55
  orbit.maxZoom=3
  const target=new T.Vector3(3.1,.2,0)
  let width=0,height=0,labels=[],moving,paths,renderQueued=false
  const world=new T.Group(),trails=new T.Group(),fan=new T.Group()
  scene.add(world,trails,fan)
  const sun=new T.DirectionalLight(0xfff6e2,2.25)
  sun.position.set(-2,10,5)
  sun.target.position.copy(target)
  sun.castShadow=true
  Object.assign(sun.shadow.camera,{left:-10,right:10,top:9,bottom:-9,near:1,far:30})
  sun.shadow.mapSize.set(2048,2048)
  sun.shadow.bias=-.0003
  sun.shadow.normalBias=.015
  scene.add(sun,sun.target,new T.HemisphereLight(0xf1f7ff,0xb0c1d0,1.9))
  function paint(){
    if(renderQueued)return
    renderQueued=true
    requestAnimationFrame(()=>{
      renderQueued=false
      renderer.render(scene,cam)
      for(const {node,at} of labels){
        const p=at.clone().project(cam)
        node.style.left=(1+p.x)*width/2+'px'
        node.style.top=(1-p.y)*height/2+'px'
        node.hidden=Math.abs(p.x)>.92||Math.abs(p.y)>.74
      }
    })
  }
  function fit(top=false){
    orbit.target.copy(target)
    cam.position.copy(target).add(top?new T.Vector3(0,14,.001):new T.Vector3(2.8,9.5,10))
    cam.zoom=1
    orbit.update()
    cam.updateProjectionMatrix()
    paint()
  }
  orbit.addEventListener('change',paint)
  fit()
  new ResizeObserver(()=>{
    width=el.clientWidth;height=el.clientHeight
    if(!width||!height)return
    renderer.setSize(width,height,false)
    const w=Math.max(11.9,8.4*width/height),h=w*height/width
    Object.assign(cam,{left:-w/2,right:w/2,top:h/2,bottom:-h/2})
    cam.updateProjectionMatrix()
    paint()
  }).observe(el)
  function clear(g){
    g.traverse(o=>{o.geometry?.dispose();o.material?.dispose()})
    g.clear()
  }
  function mesh(g,color,geo,x,y,z){
    const m=new T.Mesh(geo,new T.MeshStandardMaterial({color,roughness:.68}))
    m.position.set(x,y,z)
    m.castShadow=m.receiveShadow=true
    g.add(m)
    return m
  }
  const box=(g,c,x,y,z,a,b,d,r=0)=>mesh(g,c,r?new RoundedBoxGeometry(a,b,d,2,r):new T.BoxGeometry(a,b,d),x,y,z)
  const label=(s,x,y,z)=>{
    const node=document.createElement('span')
    node.className='tag';node.textContent=s
    document.getElementById('labels').append(node)
    labels.push({node,at:new T.Vector3(x,y,z)})
  }
  const dark=0x293f4e, steel=0x69818b, chalk=0xf1f3ec, amber=0xf1ac35
  function layout(entities){
    clear(world);clear(fan)
    labels.forEach(l=>l.node.remove());labels=[]
    const e=Object.fromEntries(entities.map(x=>[x.entity_id,x]))
    const bay=e.bay_01.pose
    target.set((e.pkg_01.pose[0]+bay[0])/2,.22,bay[2]/2)
    fit()
    const slab=box(world,0xb7c6cd,3.25,-.14,0,10.5,.28,7.6,.08)
    slab.castShadow=false
    for(let i=-1;i<=8;i++)box(world,0xa2b3bb,i,.003,0,.009,.004,7.5).castShadow=false
    for(let i=-3;i<=3;i++)box(world,0xa2b3bb,3.25,.003,i,10.4,.004,.009).castShadow=false
    for(const side of [-1,1]){
      for(let i=0;i<21;i++)box(world,chalk,-1.7+i*.49,.01,side*2.88,.28,.008,.035).castShadow=false
      for(const x of [-1.75,8.22]){
        box(world,steel,x,.045,side*3.45,.34,.09,.34,.025)
        box(world,amber,x,.26,side*3.45,.16,.43,.16,.018)
        box(world,dark,x,.33,side*3.45,.17,.08,.17)
      }
    }
    const [cx,,cz]=e.conv_01.pose,[cw,,cd]=e.conv_01.size
    box(world,dark,cx,.035,cz,cw,.07,cd,.025)
    const count=Math.max(4,Math.floor(cw/.135))
    for(let i=0;i<count;i++){
      const x=cx-cw/2+(i+.5)*cw/count
      const roller=mesh(world,i%4===0?0x87a1ad:steel,new T.CylinderGeometry(.048,.048,cd*.91,16),x,.065,cz)
      roller.rotation.x=Math.PI/2
    }
    for(const s of [-1,1])box(world,dark,cx,.075,cz+s*cd*.48,cw,.1,.06,.01)
    label('01  CONVEYOR',cx,.23,cz-cd/2)
    const [x,y,z]=e.barrier_01.pose,[w,h,d]=e.barrier_01.size
    box(world,amber,x,y,z,w,h,d,.045)
    for(let i=0;i<3;i++)box(world,dark,x,y+h*(i*.29-.29),z,w+.003,h*.105,d+.003)
    label('BARRIER',x,y+h/2+.17,z)
    const [fx,fy,fz]=e.fragile_01.pose,[a,b,c]=e.fragile_01.size
    box(world,0xda7251,fx,fy,fz,a,b,c,.04)
    for(const sign of [-1,1]){
      box(world,0x903f2f,fx+a*.32*sign,fy,fz,.05,b+.02,c+.02)
      box(world,0x903f2f,fx,fy,fz+c*.32*sign,a+.02,b+.02,.05)
    }
    box(world,chalk,fx,fy+b/2+.01,fz,a*.42,.012,c*.42)
    box(world,0xb93d28,fx,fy+b/2+.02,fz-.035,.04,.015,.13)
    box(world,0xb93d28,fx,fy+b/2+.02,fz+.09,.04,.015,.04)
    label('FRAGILE',fx,fy+b/2+.19,fz)
    const pad=mesh(world,0x87cdb0,new T.CylinderGeometry(.65,.65,.034,60),bay[0],.024,bay[2])
    pad.castShadow=false
    for(const r of [.63,.17]){
      const ring=mesh(world,0x076a59,new T.TorusGeometry(r,.019,8,64),bay[0],.05,bay[2]);ring.rotation.x=Math.PI/2
    }
    label('LOADING BAY',bay[0],.14,bay[2]-.68)
    moving=new T.Group();world.add(moving)
    const [pw,ph,pd]=e.pkg_01.size
    box(moving,0xe79c4b,0,0,0,pw,ph,pd,.016)
    box(moving,0xffd99b,0,0,0,pw*.21,ph+.005,pd+.005)
    box(moving,chalk,-pw*.25,ph*.5+.005,0,pw*.2,.01,pd*.4)
    paint()
  }
  function showFan(routes){
    clear(fan)
    const attr=[]
    for(const {path} of routes){
      for(let i=1;i<path.length;i++){
        const p=path[i-1],q=path[i]
        if(q[0]>8.5||Math.abs(q[2])>3.78)break
        attr.push(p[0],.135,p[2],q[0],.135,q[2])
      }
    }
    const geo=new T.BufferGeometry()
    geo.setAttribute('position',new T.Float32BufferAttribute(attr,3))
    fan.add(new T.LineSegments(geo,new T.LineBasicMaterial({color:0x225770,transparent:true,opacity:.13,depthWrite:false})))
    paint()
  }
  function show(items){
    clear(trails)
    paths=items[0][0]
    for(const [p,c,r] of items){
      const pts=p.map(([x,,z])=>new T.Vector3(x,.16,z))
      if(pts.some(v=>v.distanceTo(pts[0])>.001)){
        const tube=new T.TubeGeometry(new T.CatmullRomCurve3(pts),96,r,8,false)
        trails.add(new T.Mesh(tube,new T.MeshBasicMaterial({color:c})))
      }
      const end=pts.at(-1)
      mesh(trails,c,new T.SphereGeometry(.066,14,12),end.x,.16,end.z)
    }
    seek(0)
  }
  function seek(t){
    if(!paths)return
    const k=t*(paths.length-1),i=Math.min(paths.length-2,Math.floor(k))
    moving.position.fromArray(paths[i]).lerp(new T.Vector3().fromArray(paths[i+1]),k-i)
    moving.position.y+=.115
    paint()
  }
  let down
  renderer.domElement.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY]})
  renderer.domElement.addEventListener('pointerup',e=>{
    if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4||e.button!==0)return
    const rect=renderer.domElement.getBoundingClientRect(),ray=new T.Raycaster()
    ray.setFromCamera({x:2*(e.clientX-rect.left)/width-1,y:1-2*(e.clientY-rect.top)/height},cam)
    const p=ray.ray.intersectPlane(new T.Plane(new T.Vector3(0,1,0),0),new T.Vector3())
    if(p&&p.x>=.5&&p.x<=8.5&&Math.abs(p.z)<=3.5)onGoal([+p.x.toFixed(2),+p.z.toFixed(2)])
  })
  return {seek,layout,show,showFan,fit,toggle:()=>{fan.visible=!fan.visible;paint();return fan.visible}}
}
