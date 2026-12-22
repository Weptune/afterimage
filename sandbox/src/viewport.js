import * as T from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { TransformControls } from 'three/addons/controls/TransformControls.js'
import { createView, applyPose } from './world.js'
import { Simulation } from './physics.js'

const V=T.Vector3
const initial=new V(.75,.76,1).normalize()

export class Viewport {
  constructor(canvas,axis){
    this.axis=axis
    const renderer=this.renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:false,preserveDrawingBuffer:false})
    renderer.setPixelRatio(Math.min(window.devicePixelRatio,2))
    renderer.shadowMap.enabled=true
    renderer.shadowMap.type=T.PCFShadowMap
    canvas.addEventListener('webglcontextrestored',()=>{this.dirty=true})
    const scene=this.scene=new T.Scene()
    scene.background=new T.Color('#e9e9e4')
    scene.fog=new T.Fog(scene.background,22,43)
    const camera=this.camera=new T.PerspectiveCamera(37,1,.02,2000)
    const controls=this.controls=new OrbitControls(camera,canvas)
    controls.screenSpacePanning=true
    controls.minDistance=.1
    controls.maxDistance=700
    controls.maxPolarAngle=Math.PI*.497
    controls.addEventListener('change',()=>this.dirty=true)
    this.gizmo=new TransformControls(camera,canvas)
    this.gizmo.setSize(.78)
    this.gizmo.addEventListener('change',()=>this.dirty=true)
    this.gizmo.addEventListener('dragging-changed',e=>controls.enabled=!e.value)
    scene.add(this.gizmo.getHelper())
    this.group=new T.Group()
    scene.add(this.group)
    this.zones=new T.Group()
    scene.add(this.zones)
    this.views=new Map()
    this.assets=new Map()
    const key=this.key=new T.DirectionalLight(0xfff9ef,2.05)
    key.position.set(-5,10,5)
    key.castShadow=true
    key.shadow.mapSize.set(2048,2048)
    key.shadow.bias=-.00025
    key.shadow.normalBias=.016
    key.shadow.radius=2.5
    const rim=new T.DirectionalLight(0xc6d9ff,1.05)
    rim.position.set(3,5,-6)
    scene.add(key,key.target,rim,new T.HemisphereLight(0xffffff,0xcdd5e8,1.64))
    this.floor=new T.Mesh(new T.PlaneGeometry(1000,1000),new T.ShadowMaterial({opacity:.24,color:0x36332c,depthWrite:false}))
    this.floor.rotation.x=-Math.PI/2
    this.floor.receiveShadow=true
    this.grid=new T.Mesh(this.floor.geometry,new T.ShaderMaterial({
      transparent:true,depthWrite:false,
      vertexShader:`
        varying vec3 world;
        void main(){
          world=(modelMatrix*vec4(position,1.)).xyz;
          gl_Position=projectionMatrix*viewMatrix*vec4(world,1.);
        }`,
      fragmentShader:`
        varying vec3 world;
        float grid(vec2 p){
          vec2 gap=abs(fract(p-.5)-.5)/max(fwidth(p),vec2(.0001));
          return 1.-smoothstep(.0,1.,min(gap.x,gap.y));
        }
        void main(){
          vec2 p=world.xz;
          float fade=1.-smoothstep(20.,55.,length(world-cameraPosition));
          float lines=.09*grid(p*2.)+.12*grid(p*.5);
          gl_FragColor=vec4(.43,.44,.40,lines*fade);
        }`
    }))
    this.grid.rotation.x=-Math.PI/2
    this.grid.renderOrder=-1
    scene.add(this.grid,this.floor)
    this.box=new T.Box3Helper(new T.Box3(),0xed470d)
    this.box.material.depthTest=false
    this.box.material.transparent=true
    this.box.material.opacity=.8
    this.box.renderOrder=10
    this.box.visible=false
    scene.add(this.box)
    this.wire=new T.LineSegments(new T.BufferGeometry(),new T.LineBasicMaterial({color:0x063bad,transparent:true,opacity:.72,depthTest:false}))
    this.wire.visible=false
    this.wire.renderOrder=12
    scene.add(this.wire)
    this.ray=new T.Raycaster()
    this.pointer=new T.Vector2()
    this.resize=()=>{
      const w=canvas.clientWidth,h=canvas.clientHeight
      renderer.setSize(w,h,false)
      camera.aspect=w/Math.max(h,1)
      camera.updateProjectionMatrix()
      this.dirty=true
    }
    new ResizeObserver(this.resize).observe(canvas)
    this.resize()
  }

  remove(id){
    const node=this.views.get(id)
    if(!node)return
    if(this.gizmo.object===node)this.gizmo.detach()
    node.traverse(m=>{
      if(!m.isMesh)return
      if(!node.userData.asset)m.geometry.dispose()
      if(!node.userData.asset||node.userData.override)m.material.dispose()
    })
    this.group.remove(node)
    this.views.delete(id)
  }
  showZones(fields=[]){
    const key=JSON.stringify(fields)
    if(this.zoneKey===key)return
    this.zoneKey=key
    for(const helper of this.zones.children)helper.dispose()
    this.zones.clear()
    for(const f of fields){
      if(!f.enabled)continue
      const center=new V(...f.center),size=new V(...f.size)
      const box=new T.Box3().setFromCenterAndSize(center,size)
      const outline=new T.Box3Helper(box,0x008d94)
      Object.assign(outline.material,{transparent:true,opacity:.65})
      this.zones.add(outline)
      const dir=new V(...f.acceleration)
      if(!dir.lengthSq())continue
      dir.normalize()
      const length=.74*Math.min(...size.toArray().map((v,i)=>v/Math.abs(dir.getComponent(i))))
      const start=center.clone().addScaledVector(dir,-length/2)
      if(Math.abs(dir.y)<.8)start.y+=size.y*.58
      this.zones.add(new T.ArrowHelper(dir,start,length,0x008d94,length*.18,length*.095))
    }
  }
  update(world,selected,mode,sim){
    this.showZones(world.systems?.fields)
    const keep=new Set(world.items.map(i=>i.id))
    for(const id of this.views.keys())if(!keep.has(id))this.remove(id)
    for(const item of world.items){
      const key=[item.kind,item.asset,item.color,item.detail].join('|')
      let node=this.views.get(item.id)
      if(!node||node.userData.key!==key){
        this.remove(item.id)
        node=createView(item,this.assets)
        Object.assign(node.userData,{key,asset:item.asset,override:!!item.color})
        this.views.set(item.id,node)
        this.group.add(node)
      }else if(!sim)applyPose(node,item)
    }
    this.floor.visible=world.floor
    this.select(selected,mode,sim)
  }
  select(id,mode,sim){
    this.selected=this.views.get(id)
    this.box.visible=!!this.selected&&!sim
    if(this.selected&&mode!=='select'&&!sim){
      this.gizmo.setMode(mode)
      this.gizmo.attach(this.selected)
    }else this.gizmo.detach()
    this.dirty=true
  }
  showCollider(item){
    this.wire.visible=false
    this.dirty=true
    if(!item)return
    // Extract Rapier's actual local collision edges, including imported convex hulls.
    const local={...item,pos:[0,0,0]}
    const body=new Simulation({items:[local],gravity:0,floor:false},this.assets,
      new Map([[item.id,{quaternion:new T.Quaternion()}]]))
    try{
      const {vertices}=body.world.debugRender()
      this.wire.geometry.dispose()
      this.wire.geometry=new T.BufferGeometry().setAttribute('position',new T.BufferAttribute(vertices.slice(),3))
      this.wireBase=this.selected.scale.clone()
      this.wire.visible=true
    }finally{body.free()}
  }
  fit(id,dir=initial,extra,override){
    const node=this.views.get(id)||this.group
    const bounds=override??new T.Box3().setFromObject(node)
    if(extra)bounds.union(extra)
    if(bounds.isEmpty())bounds.setFromCenterAndSize(new V(),new V(9,2,5))
    const target=bounds.getCenter(new V())
    const camera=this.camera
    camera.position.copy(target).add(dir)
    camera.lookAt(target)
    camera.updateMatrixWorld()
    // Fit actual projected corners rather than wasting space around long arrangements.
    let distance=.6
    const q=camera.quaternion.clone().invert()
    const slope=Math.tan(camera.fov*Math.PI/360)
    for(const x of [bounds.min.x,bounds.max.x])for(const y of [bounds.min.y,bounds.max.y])for(const z of [bounds.min.z,bounds.max.z]){
      const p=new V(x,y,z).sub(target).applyQuaternion(q)
      distance=Math.max(distance,p.z+1.17*Math.max(Math.abs(p.y)*1.09,Math.abs(p.x)/camera.aspect)/slope)
    }
    this.controls.target.copy(target)
    this.controls.maxDistance=Math.max(700,distance*2)
    camera.far=Math.max(2000,distance*4)
    this.scene.fog.near=Math.max(18,distance*1.35)
    this.scene.fog.far=this.scene.fog.near*1.85
    camera.updateProjectionMatrix()
    camera.position.copy(target).addScaledVector(dir,distance)
    this.controls.update()
    if(!id){
      const l=this.key,r=Math.max(8,bounds.getSize(new V()).length()*.75)
      l.target.position.copy(target)
      l.position.copy(target).addScaledVector(new V(-.8,1.65,.68),r)
      Object.assign(l.shadow.camera,{left:-r,right:r,top:r,bottom:-r,near:.05,far:r*5})
      l.shadow.camera.updateProjectionMatrix()
    }
    this.dirty=true
  }
  hits(e){
    const c=this.renderer.domElement.getBoundingClientRect()
    this.pointer.set((e.clientX-c.left)/c.width*2-1,1-(e.clientY-c.top)/c.height*2)
    this.ray.setFromCamera(this.pointer,this.camera)
    const hit=this.ray.intersectObjects(this.group.children,true)[0]
    if(hit){
      let root=hit.object
      while(root.parent!==this.group)root=root.parent
      return {id:root.userData.id,point:hit.point}
    }
  }
  point(e){
    const hit=this.hits(e)
    return hit?.point||this.ray.ray.intersectPlane(new T.Plane(new V(0,1,0),0),new V())||new V()
  }
  draw(){
    if(!this.dirty)return
    this.dirty=false
    if(this.box.visible)this.box.box.setFromObject(this.selected).expandByScalar(.037)
    if(this.wire.visible&&this.selected){
      this.wire.position.copy(this.selected.position)
      this.wire.quaternion.copy(this.selected.quaternion)
      this.wire.scale.copy(this.selected.scale).divide(this.wireBase)
    }
    this.renderer.render(this.scene,this.camera)
    const q=this.camera.quaternion.clone().invert()
    const key=q.toArray().join()
    if(key===this.axisKey)return
    this.axisKey=key
    const axes=['X','Y','Z'].map((s,i)=>{
      const p=new V().setComponent(i,1).applyQuaternion(q)
      const x=34+23*p.x,y=34-23*p.y,c=['#dc5461','#1d9b79','#416be8'][i]
      return {depth:p.z,svg:'<line x1="34" y1="34" x2="'+x+'" y2="'+y+'" stroke="'+c+'" stroke-width="2"/><circle cx="'+x+'" cy="'+y+'" r="8" fill="'+c+'"/><text x="'+x+'" y="'+(y+3.5)+'" fill="white" font-size="10" font-weight="650" text-anchor="middle">'+s+'</text>'}
    })
    this.axis.innerHTML='<svg width="67" height="67" viewBox="0 0 68 68">'+axes.sort((a,b)=>a.depth-b.depth).map(t=>t.svg).join('')+'</svg>'
  }
}
