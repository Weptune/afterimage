import * as T from 'three'
import { Line2 } from 'three/addons/lines/Line2.js'
import { LineMaterial } from 'three/addons/lines/LineMaterial.js'
import { LineGeometry } from 'three/addons/lines/LineGeometry.js'

function shape(g,m){
  const [a,b,c]=g.size
  switch(g.kind){
    case 'box':return new T.BoxGeometry(2*a,2*b,2*c)
    case 'plane':return new T.PlaneGeometry(2*(a||30),2*(b||30))
    case 'sphere':return new T.SphereGeometry(a,32,20)
    case 'ellipsoid':return new T.SphereGeometry(1,32,20).scale(a,b,c)
    case 'cylinder':return new T.CylinderGeometry(a,a,b*2,36).rotateX(Math.PI/2)
    case 'capsule':return new T.CapsuleGeometry(a,2*b,10,28).rotateX(Math.PI/2)
    case 'mesh':{
      const {vertices,indices}=m.meshes[g.data]
      const geo=new T.BufferGeometry()
      geo.setAttribute('position',new T.Float32BufferAttribute(vertices,3))
      geo.setIndex(indices)
      geo.computeVertexNormals()
      return geo
    }
    case 'hfield':{
      const h=m.heights[g.data]
      const geo=new T.PlaneGeometry(2*h.size[0],2*h.size[1],h.cols-1,h.rows-1)
      for(let r=0;r<h.rows;r++)for(let k=0;k<h.cols;k++)
        geo.attributes.position.setZ(r*h.cols+k,h.data[(h.rows-1-r)*h.cols+k]*h.size[2])
      geo.computeVertexNormals()
      return geo
    }
    default:throw Error('No native preview for '+g.kind)
  }
}

export class NativeView{
  constructor(app,model){
    this.app=app
    this.root=new T.Group()
    this.root.rotation.x=-Math.PI/2
    this.links=model.bodies.map(()=>new T.Group())
    this.paths=new T.Group()
    this.root.add(...this.links,this.paths)
    this.parts=[]
    const cache=new Map()
    for(const g of model.geoms){
      const [r,green,blue,alpha]=g.rgba
      if(!alpha)continue
      const id=g.kind+':'+g.data+':'+g.size.join(',')
      if(!cache.has(id))cache.set(id,shape(g,model))
      const surface=new T.MeshStandardMaterial({color:new T.Color().setRGB(r,green,blue,T.SRGBColorSpace),
        roughness:.63,metalness:.06,side:T.DoubleSide,transparent:alpha<1,opacity:alpha})
      const mesh=new T.Mesh(cache.get(id),surface)
      mesh.position.fromArray(g.position)
      const [w,x,y,z]=g.quat
      mesh.quaternion.set(x,y,z,w)
      mesh.castShadow=g.kind!=='plane'
      mesh.receiveShadow=true
      this.links[g.body].add(mesh)
      this.parts.push({mesh,g})
    }
  }
  show(){
    const a=this.app
    this.saved=[a.group,a.grid,a.floor,a.zones,a.wire,a.box].map(n=>[n,n.visible])
    for(const [n] of this.saved)n.visible=false
    a.gizmo.detach()
    a.scene.add(this.root)
  }
  pose(frame){
    frame.poses.forEach(([x,y,z,w,i,j,k],n)=>{
      this.links[n].position.set(x,y,z)
      this.links[n].quaternion.set(i,j,k,w)
    })
    this.app.dirty=true
  }
  clearPaths(){
    while(this.paths.children.length){
      const ch=this.paths.children[0]
      this.paths.remove(ch)
      ch.traverse(n=>{if(n.geometry)n.geometry.dispose();if(n.material)for(const m of [n.material].flat())m.dispose()})
    }
    this.app.dirty=true
  }
  showPaths(explanations=[],observedMj=null){
    this.clearPaths()
    for(let i=0;i<explanations.length;i++){
      const e=explanations[i]
      if(!e.path_mj||e.path_mj.length<2)continue
      const faded=Boolean(e.ruled_out)
      const geom=new LineGeometry().setPositions(e.path_mj.flat())
      const mat=new LineMaterial({
        color:new T.Color(e.color||'#0f766e'),
        linewidth:faded?1.8:3.4,
        transparent:true,
        opacity:faded?0.14:0.92,
        depthTest:false,
        depthWrite:false,
        fog:false
      })
      const line=new Line2(geom,mat)
      line.computeLineDistances()
      line.renderOrder=20+i
      this.paths.add(line)
    }
    if(observedMj&&observedMj.length>=2){
      const geom=new LineGeometry().setPositions(observedMj.flat())
      const mat=new LineMaterial({
        color:new T.Color('#111827'),
        linewidth:3.8,
        dashed:true,
        dashSize:0.06,
        gapSize:0.04,
        transparent:true,
        opacity:0.95,
        depthTest:false,
        depthWrite:false,
        fog:false
      })
      const line=new Line2(geom,mat)
      line.computeLineDistances()
      line.renderOrder=40
      this.paths.add(line)
    }
    this.app.dirty=true
  }
  showAuditPaths(audit){
    this.clearPaths()
    if(!audit?.runs)return
    const specs=[
      {key:'original',color:'#334155',width:2.4,opacity:0.62,dashed:false,order:20},
      {key:'fixed_replay',color:'#dc2626',width:3.2,opacity:0.9,dashed:true,order:25},
      {key:'reactive',color:'#0f766e',width:3.8,opacity:0.96,dashed:false,order:30},
    ]
    for(const s of specs){
      const pts=audit.runs[s.key]?.path_mj
      if(!pts||pts.length<2)continue
      const geom=new LineGeometry().setPositions(pts.flat())
      const mat=new LineMaterial({
        color:new T.Color(s.color),
        linewidth:s.width,
        dashed:s.dashed,
        dashSize:0.04,
        gapSize:0.03,
        transparent:true,
        opacity:s.opacity,
        depthTest:false,
        depthWrite:false,
        fog:false
      })
      const line=new Line2(geom,mat)
      line.computeLineDistances()
      line.renderOrder=s.order
      this.paths.add(line)
    }
    this.app.dirty=true
  }
  fit(body=-1,dir){
    this.root.updateMatrixWorld(true)
    const box=new T.Box3()
    for(const {mesh,g} of this.parts)if(mesh.visible&&g.kind!=='plane'&&
      (body>=0?g.body===body:g.body!==0))box.expandByObject(mesh)
    if(box.isEmpty())for(const {mesh,g} of this.parts)if(g.kind!=='plane')box.expandByObject(mesh)
    if(box.isEmpty())box.setFromCenterAndSize(new T.Vector3(),new T.Vector3(3,1,3))
    this.app.fit(null,dir??new T.Vector3(-.34,.66,1).normalize(),undefined,box.expandByScalar(body>=0?0:.08*box.getSize(new T.Vector3()).length()))
  }
  free(){
    this.clearPaths()
    this.root.removeFromParent()
    for(const {mesh} of this.parts){mesh.geometry.dispose();mesh.material.dispose()}
    for(const [node,visible] of this.saved)node.visible=visible
    this.app.dirty=true
  }
}
