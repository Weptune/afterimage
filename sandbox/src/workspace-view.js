import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'

export function workspaceView(onFloorClick){
  const el=document.getElementById('view')
  const renderer=new T.WebGLRenderer({antialias:true})
  renderer.setPixelRatio(Math.min(devicePixelRatio,2))
  renderer.shadowMap.enabled=true
  renderer.shadowMap.type=T.PCFSoftShadowMap
  el.append(renderer.domElement)

  const scene=new T.Scene()
  scene.background=new T.Color(0xdbe4ea)
  const cam=new T.OrthographicCamera(-6,6,5,-5,.05,150)
  const orbit=new OrbitControls(cam,renderer.domElement)
  orbit.maxPolarAngle=1.42
  orbit.enablePan=true
  orbit.minZoom=.4
  orbit.maxZoom=4.5

  const target=new T.Vector3(2.8,.2,0)
  let width=0,height=0,labels=[],moving=null,paths=null,renderQueued=false
  let floorBounds={minX:-10,maxX:15,minZ:-10,maxZ:10},actorHalfY=.15,sceneSpan=11.0
  const worldGrp=new T.Group(),colliderGrp=new T.Group(),trailsGrp=new T.Group(),fanGrp=new T.Group(),memGrp=new T.Group()
  colliderGrp.visible=false
  scene.add(worldGrp,colliderGrp,fanGrp,memGrp,trailsGrp)

  const sun=new T.DirectionalLight(0xfff7e6,2.2)
  sun.position.set(-3,13,6)
  sun.target.position.copy(target)
  sun.castShadow=true
  Object.assign(sun.shadow.camera,{left:-14,right:14,top:14,bottom:-14,near:1,far:40})
  sun.shadow.mapSize.set(2048,2048)
  sun.shadow.bias=-.0003
  sun.shadow.normalBias=.018
  scene.add(sun,sun.target,new T.HemisphereLight(0xf3f8ff,0xadc0cf,1.85))

  function updateCamFrustum(){
    if(!width||!height)return
    const base=Math.max(4.0,Math.min(18.0,sceneSpan*1.12))
    const spanW=Math.max(base,base*.78*width/height),spanH=spanW*height/width
    Object.assign(cam,{left:-spanW/2,right:spanW/2,top:spanH/2,bottom:-spanH/2})
    cam.updateProjectionMatrix()
  }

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
        node.hidden=Math.abs(p.x)>.94||Math.abs(p.y)>.78
      }
    })
  }

  function fit(top=false){
    updateCamFrustum()
    orbit.target.copy(target)
    const distScale=Math.max(4.5,sceneSpan*1.05)
    cam.position.copy(target).add(top?new T.Vector3(0,distScale*1.5,.001):new T.Vector3(distScale*.32,distScale*.98,distScale*.98))
    cam.zoom=1
    orbit.update()
    cam.updateProjectionMatrix()
    paint()
  }
  orbit.addEventListener('change',paint)

  new ResizeObserver(()=>{
    width=el.clientWidth;height=el.clientHeight
    if(!width||!height)return
    renderer.setSize(width,height,false)
    updateCamFrustum()
    paint()
  }).observe(el)

  function clear(g){
    g.traverse(o=>{
      if(o.userData?.sharedVisual)return
      o.geometry?.dispose()
      if(Array.isArray(o.material))o.material.forEach(m=>m?.dispose())
      else o.material?.dispose()
    })
    g.clear()
  }
  function mesh(g,color,geo,x,y,z,rotDeg=[0,0,0],opts={}){
    const mat=new T.MeshStandardMaterial({
      color,roughness:opts.roughness??.66,transparent:!!opts.opacity,opacity:opts.opacity??1,wireframe:!!opts.wireframe
    })
    const m=new T.Mesh(geo,mat)
    m.position.set(x,y,z)
    if(rotDeg&&(rotDeg[0]||rotDeg[1]||rotDeg[2])){
      m.rotation.set(rotDeg[0]*Math.PI/180,rotDeg[1]*Math.PI/180,rotDeg[2]*Math.PI/180)
    }
    m.castShadow=opts.castShadow??true
    m.receiveShadow=opts.receiveShadow??true
    g.add(m)
    return m
  }
  function makeGeo(kind,size,radius=.025){
    const [sx,sy,sz]=size
    if(kind==='Cylinder')return new T.CylinderGeometry(sx*.5,sx*.5,sy,28)
    if(kind==='Ball')return new T.SphereGeometry(sx*.5,24,18)
    return radius?new RoundedBoxGeometry(sx,sy,sz,2,Math.min(radius,sx*.2,sy*.2,sz*.2)):new T.BoxGeometry(sx,sy,sz)
  }
  function addLabel(text,x,y,z,cls='tag'){
    const node=document.createElement('span')
    node.className=cls
    node.textContent=text
    document.getElementById('labels').append(node)
    labels.push({node,at:new T.Vector3(x,y,z)})
  }

  function cloneSharedVisual(vis){
    const c=vis.clone(true)
    c.traverse(o=>{o.userData={...(o.userData||{}),sharedVisual:true};if(o.isMesh){o.castShadow=o.receiveShadow=true}})
    return c
  }

  function layout(worldData,importedGlb=null){
    clear(worldGrp);clear(colliderGrp);clear(fanGrp);clear(memGrp)
    labels.forEach(l=>l.node.remove());labels=[]

    const gp=worldData.global_properties||{}
    const fSize=gp.floor_size_xz?.value||[11,7.5]
    const fCenter=gp.floor_center_xz?.value||[3,0]
    const slopeDeg=gp.floor_slope_deg?.value||0
    sceneSpan=Math.max(fSize[0],fSize[1],3.4)
    floorBounds={
      minX:fCenter[0]-fSize[0]/2,maxX:fCenter[0]+fSize[0]/2,
      minZ:fCenter[1]-fSize[1]/2,maxZ:fCenter[1]+fSize[1]/2
    }

    const entities=worldData.entities||[]
    const actor=entities.find(e=>e.dynamic)||entities[0]
    const goal=entities.find(e=>e.kind==='goal_zone')
    if(actor&&goal){
      target.set((actor.pose[0]+goal.pose[0])/2,.16,(actor.pose[2]+goal.pose[2])/2)
    }else{
      target.set(fCenter[0],.16,fCenter[1])
    }
    sun.position.set(target.x-sceneSpan*.5,sceneSpan*1.3,target.z+sceneSpan*.6)
    sun.target.position.copy(target)

    const glbById=importedGlb?Object.fromEntries(importedGlb.parts.map(p=>[p.id,p])):{}
    const glbFloor=importedGlb?.parts?.find(p=>p.role==='floor')
    const glbActor=importedGlb?.parts?.find(p=>p.role==='actor')
    const glbGoal=importedGlb?.parts?.find(p=>p.role==='goal')

    // Floor slab (use imported GLB floor visual if available, else crisp procedural tabletop slab)
    if(glbFloor?.visual){
      const fv=cloneSharedVisual(glbFloor.visual)
      fv.position.set(glbFloor.pos[0],glbFloor.pos[1],glbFloor.pos[2])
      worldGrp.add(fv)
    }else{
      const slab=mesh(worldGrp,0xb9c7cf,new RoundedBoxGeometry(fSize[0],.28,fSize[1],2,.07),fCenter[0],-.14,fCenter[1],[0,0,-slopeDeg],{castShadow:false})
      slab.receiveShadow=true
      const gx0=Math.ceil(floorBounds.minX),gx1=Math.floor(floorBounds.maxX)
      const gz0=Math.ceil(floorBounds.minZ),gz1=Math.floor(floorBounds.maxZ)
      for(let x=gx0;x<=gx1;x++)mesh(worldGrp,0xa2b3bc,new T.BoxGeometry(.01,.004,fSize[1]-.2),x,.003,fCenter[1],[0,0,0],{castShadow:false})
      for(let z=gz0;z<=gz1;z++)mesh(worldGrp,0xa2b3bc,new T.BoxGeometry(fSize[0]-.2,.004,.01),fCenter[0],.003,z,[0,0,0],{castShadow:false})
    }

    // Subtle outline highlighting exact physical finite floor bounds
    const fw=fSize[0],fd=fSize[1]
    const borderGeo=new T.EdgesGeometry(new T.BoxGeometry(fw,.02,fd))
    const borderLines=new T.LineSegments(borderGeo,new T.LineBasicMaterial({color:0x4a6978,transparent:true,opacity:.65}))
    borderLines.position.set(fCenter[0],.012,fCenter[1])
    worldGrp.add(borderLines)

    for(const e of entities){
      const [x,y,z,rx,ry,rz]=e.pose
      const [sx,sy,sz]=e.size
      if(e.dynamic){
        actorHalfY=sy*.5
        moving=new T.Group()
        moving.position.set(x,y,z)
        worldGrp.add(moving)
        if(glbActor?.visual){
          moving.add(cloneSharedVisual(glbActor.visual))
        }else{
          mesh(moving,0xe6943f,makeGeo(e.kind,e.size,.022),0,0,0,[0,0,0])
          if(e.kind==='Box')mesh(moving,0xffdea6,new T.BoxGeometry(sx*.22,sy+.006,sz+.006),0,0,0)
        }
        mesh(colliderGrp,0x008773,makeGeo(e.kind,e.size,0),x,y,z,[0,0,0],{castShadow:false,receiveShadow:false,wireframe:true})
        addLabel(e.name.toUpperCase(),x,y+sy*.5+Math.max(.09,sceneSpan*.016),z)
      }else if(e.kind==='goal_zone'){
        const r=e.properties?.radius_m?.value||sx*.5
        const pred=e.properties?.predicate?.value||'center_near'
        const he=e.properties?.half_extents_xz?.value||[sx*.5,sz*.5]
        if(glbGoal?.visual){
          const gv=cloneSharedVisual(glbGoal.visual)
          gv.position.set(x,Math.max(glbGoal.size[1]*.5,glbGoal.pos[1]),z)
          worldGrp.add(gv)
        }
        if(pred==='center_inside_box'||pred==='footprint_inside_box'){
          mesh(worldGrp,0x85cfb1,new T.BoxGeometry(he[0]*2,.022,he[1]*2),x,.012,z,[0,0,0],{castShadow:false,opacity:glbGoal?.visual?.32:.75})
          const boxEdge=new T.LineSegments(
            new T.EdgesGeometry(new T.BoxGeometry(he[0]*2,.03,he[1]*2)),
            new T.LineBasicMaterial({color:0x066c5b})
          )
          boxEdge.position.set(x,.028,z)
          worldGrp.add(boxEdge)
        }else{
          const col=pred==='contain_in_vessel'?0xd98a3c:0x85cfb1
          const ringCol=pred==='contain_in_vessel'?0x9a4814:0x066c5b
          mesh(worldGrp,col,new T.CylinderGeometry(r,r,.022,56),x,.012,z,[0,0,0],{castShadow:false,opacity:glbGoal?.visual?.34:1})
          for(const rr of [r,Math.max(.08,r*.28)]){
            const ring=mesh(worldGrp,ringCol,new T.TorusGeometry(rr,Math.max(.01,r*.035),8,56),x,.03,z,[90,0,0],{castShadow:false})
            ring.receiveShadow=false
          }
        }
        addLabel(e.name.toUpperCase(),x,Math.max(.12,sceneSpan*.02),z-Math.max(r,he[1])-Math.max(.1,sceneSpan*.015))
      }else if(e.kind==='hazard_zone'){
        const glbPart=glbById[e.entity_id]
        if(glbPart?.visual){
          const hv=cloneSharedVisual(glbPart.visual)
          hv.position.set(x,Math.max(glbPart.size[1]*.5,glbPart.pos[1]),z)
          worldGrp.add(hv)
          mesh(worldGrp,0xd95338,new T.BoxGeometry(sx*1.06,sy*1.05,sz*1.06),x,Math.max(sy*.5,y),z,[0,0,0],{castShadow:false,opacity:.26})
        }else{
          mesh(worldGrp,0xda6c4c,new RoundedBoxGeometry(sx,sy,sz,2,.03),x,y,z,[0,0,0],{opacity:.88})
          mesh(worldGrp,0x913b2b,new T.BoxGeometry(sx+.02,sy*.14,sz+.02),x,y+sy*.32,z)
        }
        mesh(colliderGrp,0xc93b2b,new T.BoxGeometry(sx,sy,sz),x,Math.max(sy*.5,y),z,[0,0,0],{castShadow:false,receiveShadow:false,wireframe:true})
        addLabel('AVOID · '+e.name.toUpperCase(),x,y+sy*.5+Math.max(.1,sceneSpan*.016),z)
      }else{
        const isWall=(e.tags||[]).includes('wall')
        const isUser=(e.tags||[]).includes('user_added')
        const glbPart=glbById[e.entity_id]
        if(glbPart?.visual){
          const ov=cloneSharedVisual(glbPart.visual)
          ov.position.set(x,y,z)
          if(rx||ry||rz)ov.rotation.set(rx*Math.PI/180,ry*Math.PI/180,rz*Math.PI/180)
          worldGrp.add(ov)
        }else{
          const col=isUser?0x3e7ca8:isWall?0x4c6573:0xf0a830
          mesh(worldGrp,col,makeGeo(e.kind,e.size,.03),x,y,z,[rx,ry,rz])
        }
        mesh(colliderGrp,isWall?0x2d5e7a:0xe08e1b,makeGeo(e.kind,e.size,0),x,y,z,[rx,ry,rz],{castShadow:false,receiveShadow:false,wireframe:true})
        if(!isWall){
          addLabel(e.name.toUpperCase(),x,y+sy*.5+Math.max(.09,sceneSpan*.015),z)
        }
      }
    }

    // Physical Memory 3D Discrepancy Markers (visual display pins)
    const pinR=Math.max(.1,Math.min(.22,sceneSpan*.022))
    for(const mem of (worldData.physical_memory||[])){
      const ip=mem.inferred_params||{}
      if(ip.trigger_x==null||ip.trigger_z==null)continue
      const tx=ip.trigger_x,tz=ip.trigger_z
      mesh(memGrp,0x8b3fa8,new T.CylinderGeometry(pinR,pinR,.02,28),tx,.022,tz,[0,0,0],{castShadow:false,opacity:.55})
      const ring=mesh(memGrp,0x6e248a,new T.TorusGeometry(pinR*1.18,.014,8,32),tx,.038,tz,[90,0,0],{castShadow:false})
      ring.receiveShadow=false
      const rx=ip.mean_res_x||0,rz=ip.mean_res_z||0
      const rlen=Math.hypot(rx,rz)
      if(rlen>.06){
        const scale=Math.min(sceneSpan*.15,rlen*.6)
        const dir=new T.Vector3(rx/rlen,0,rz/rlen)
        memGrp.add(new T.ArrowHelper(dir,new T.Vector3(tx,.12,tz),scale,0x7d2d9c,.18,.11))
      }
      addLabel('PIN · Δ'+Number(ip.end_error_m||0).toFixed(2)+'m',tx,.22,tz,'tag mem')
    }
    fit()
  }

  function showFan(routes){
    clear(fanGrp)
    const passAttr=[],failAttr=[]
    const yLine=Math.max(.05,Math.min(.12,actorHalfY*.9))
    for(const r of routes){
      const dst=r.pred_pass?passAttr:failAttr
      const pth=r.path||[]
      for(let i=1;i<pth.length;i++){
        const p=pth[i-1],q=pth[i]
        dst.push(p[0],yLine,p[2],q[0],yLine,q[2])
      }
    }
    if(failAttr.length){
      const g1=new T.BufferGeometry()
      g1.setAttribute('position',new T.Float32BufferAttribute(failAttr,3))
      fanGrp.add(new T.LineSegments(g1,new T.LineBasicMaterial({color:0x365b6e,transparent:true,opacity:.13,depthWrite:false})))
    }
    if(passAttr.length){
      const g2=new T.BufferGeometry()
      g2.setAttribute('position',new T.Float32BufferAttribute(passAttr,3))
      fanGrp.add(new T.LineSegments(g2,new T.LineBasicMaterial({color:0x008773,transparent:true,opacity:.36,depthWrite:false})))
    }
    paint()
  }

  function show(items){
    clear(trailsGrp)
    paths=items[0]?.[0]||null
    const rScale=Math.max(.45,Math.min(1.0,sceneSpan/9.0))
    const yMin=Math.max(.05,actorHalfY)
    for(const [p,c,r] of items){
      if(!p||p.length<2)continue
      const pts=p.map(([x,y,z])=>new T.Vector3(x,Math.max(yMin,y||yMin),z))
      if(pts.some(v=>v.distanceTo(pts[0])>.001)){
        const tube=new T.TubeGeometry(new T.CatmullRomCurve3(pts),72,r*rScale,8,false)
        trailsGrp.add(new T.Mesh(tube,new T.MeshBasicMaterial({color:c})))
      }
      const end=pts.at(-1)
      mesh(trailsGrp,c,new T.SphereGeometry(.066*rScale,14,12),end.x,end.y,end.z)
    }
    seek(0)
  }

  function seek(t){
    if(!paths||!moving||paths.length<2)return
    const k=Math.max(0,Math.min(1,t))*(paths.length-1)
    const i=Math.min(paths.length-2,Math.floor(k))
    const a=paths[i],b=paths[i+1],f=k-i
    moving.position.set(
      a[0]+(b[0]-a[0])*f,
      Math.max(actorHalfY,(a[1]+(b[1]-a[1])*f)),
      a[2]+(b[2]-a[2])*f
    )
    paint()
  }

  let down
  renderer.domElement.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY]})
  renderer.domElement.addEventListener('pointerup',e=>{
    if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4||e.button!==0)return
    const rect=renderer.domElement.getBoundingClientRect(),ray=new T.Raycaster()
    ray.setFromCamera({x:2*(e.clientX-rect.left)/width-1,y:1-2*(e.clientY-rect.top)/height},cam)
    const hit=ray.ray.intersectPlane(new T.Plane(new T.Vector3(0,1,0),0),new T.Vector3())
    if(hit&&hit.x>=floorBounds.minX&&hit.x<=floorBounds.maxX&&hit.z>=floorBounds.minZ&&hit.z<=floorBounds.maxZ){
      onFloorClick([+hit.x.toFixed(2),+hit.z.toFixed(2)])
    }
  })

  function previewGlb(imp){
    clear(worldGrp);clear(colliderGrp);clear(fanGrp);clear(memGrp);clear(trailsGrp)
    labels.forEach(l=>l.node.remove());labels=[]
    moving=null;paths=null
    const fSize=imp.floorSizeXZ||[8,8],fCenter=imp.floorCenterXZ||[0,0]
    sceneSpan=Math.max(fSize[0],fSize[1],3.4)
    floorBounds={
      minX:fCenter[0]-fSize[0]/2,maxX:fCenter[0]+fSize[0]/2,
      minZ:fCenter[1]-fSize[1]/2,maxZ:fCenter[1]+fSize[1]/2,
    }
    target.set(fCenter[0],.2,fCenter[1])
    sun.position.set(target.x-sceneSpan*.5,sceneSpan*1.3,target.z+sceneSpan*.6)
    sun.target.position.copy(target)
    const glbFloor=imp.parts.find(p=>p.role==='floor')
    if(!glbFloor?.visual){
      mesh(worldGrp,0xb9c7cf,new RoundedBoxGeometry(fSize[0],.24,fSize[1],2,.05),fCenter[0],-.12,fCenter[1],[0,0,0],{castShadow:false})
    }
    for(const p of imp.parts){
      if(p.visual){
        const v=cloneSharedVisual(p.visual)
        v.position.set(p.pos[0],p.pos[1],p.pos[2])
        worldGrp.add(v)
      }else{
        mesh(worldGrp,p.role==='actor'?0xe6943f:0xf0a830,makeGeo(p.kind,p.size,.02),p.pos[0],p.pos[1],p.pos[2])
      }
      if(p.role!=='floor'&&p.role!=='wall'){
        addLabel(p.name.toUpperCase(),p.pos[0],p.pos[1]+p.size[1]*.5+Math.max(.09,sceneSpan*.015),p.pos[2])
      }
    }
    fit()
  }

  return {
    layout,previewGlb,showFan,show,seek,fit,
    toggleFan:()=>{fanGrp.visible=!fanGrp.visible;paint();return fanGrp.visible},
    toggleMemory:()=>{memGrp.visible=!memGrp.visible;paint();return memGrp.visible},
    toggleColliders:()=>{colliderGrp.visible=!colliderGrp.visible;paint();return colliderGrp.visible},
  }
}
