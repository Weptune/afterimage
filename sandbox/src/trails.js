import * as T from 'three'
import { Line2 } from 'three/addons/lines/Line2.js'
import { LineGeometry } from 'three/addons/lines/LineGeometry.js'
import { LineMaterial } from 'three/addons/lines/LineMaterial.js'

const V=T.Vector3
export class Trails {
  constructor(app,choose){
    this.app=app
    this.canvas=app.renderer.domElement
    this.root=new T.Group()
    this.choose=choose
    app.scene.add(this.root)
    this.press=e=>{
      if(e.button===0)this.anchor=[e.clientX,e.clientY]
    }
    this.release=e=>{
      const p=this.anchor
      this.anchor=null
      if(!p||Math.hypot(e.clientX-p[0],e.clientY-p[1])>4)return
      const row=this.nearest(e.clientX,e.clientY)
      if(row)this.choose(row)
    }
    this.canvas.addEventListener('pointerdown',this.press)
    this.canvas.addEventListener('pointerup',this.release)
    this.rows=[]
    this.bounds=new T.Box3()
  }
  // Pick in screen space so the tolerance is independent of zoom and depth.
  nearest(x,y){
    const box=this.canvas.getBoundingClientRect(), camera=this.app.camera, v=new V()
    x-=box.x;y-=box.y
    let best=8**2,winner=null
    for(const row of this.rows){
      let a,b,visible=false
      for(let i=0;i<row.path.length;i+=3){
        v.fromArray(row.path,i).project(camera)
        const u=(1+v.x)*box.width/2,w=(1-v.y)*box.height/2
        const inFront=v.z>=-1&&v.z<=1
        if(visible&&inFront){
          const dx=u-a,dy=w-b
          const t=T.MathUtils.clamp(((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy||1),0,1)
          const d=(a+t*dx-x)**2+(b+t*dy-y)**2
          if(d<best){best=d;winner=row}
        }
        a=u;b=w;visible=inFront
      }
    }
    return winner
  }
  clear(){
    for(const node of this.root.children){
      node.geometry.dispose()
      node.material.dispose()
    }
    this.root.clear()
    this.rows=[]
    this.bounds.makeEmpty()
    this.app.dirty=true
  }
  // Unchecked paths. Dashed, grey and impossible to pick until Rapier has run them.
  preview(rows){
    this.clear()
    const coords=new Float32Array(rows.reduce((s,r)=>s+2*(r.path.length-3),0))
    let j=0
    for(const {path} of rows)for(let i=3;i<path.length;i+=3){
      coords.set(path.subarray(i-3,i+3),j)
      j+=6
    }
    if(!j)return
    const geometry=new T.BufferGeometry().setAttribute('position',new T.BufferAttribute(coords,3))
    const lines=new T.LineSegments(geometry,new T.LineDashedMaterial({color:0x66717c,dashSize:.1,gapSize:.08,
      transparent:true,opacity:.5,fog:false,depthWrite:false}))
    lines.computeLineDistances()
    lines.renderOrder=2
    geometry.computeBoundingBox()
    this.bounds.union(geometry.boundingBox)
    this.root.add(lines)
  }
  draw(rows,selected,mode,original,prediction){
    this.clear()
    this.rows=mode==='one'?[]:mode==='top'?rows.slice(0,12):rows.slice()
    if(selected&&!this.rows.includes(selected))this.rows.push(selected)
    if(!this.rows.length)return
    const others=this.rows.filter(r=>r!==selected)
    const vertices=others.reduce((s,r)=>s+2*(r.path.length-3),0)
    const coords=new Float32Array(vertices),colors=new Float32Array(vertices)
    const dots=new Float32Array(others.length*3)
    const tint=new T.Color()
    let j=0
    others.forEach((row,k)=>{
      const p=row.path
      const hue=.52+.19*(.5+.5*Math.sin(Math.atan2(row.vel[2],row.vel[0])*2))
      tint.setHSL(hue,.85,.49,T.SRGBColorSpace)
      for(let i=3;i<p.length;i+=3){
        coords.set(p.subarray(i-3,i+3),j)
        tint.toArray(colors,j);tint.toArray(colors,j+3)
        j+=6
      }
      dots.set(p.subarray(-3),k*3)
    })
    if(vertices){
      const geometry=new T.BufferGeometry()
      geometry.setAttribute('position',new T.BufferAttribute(coords,3))
      geometry.setAttribute('color',new T.BufferAttribute(colors,3))
      geometry.computeBoundingBox()
      this.bounds.union(geometry.boundingBox)
      const opacity=Math.min(.65,2.6/Math.sqrt(others.length))
      const cloud=new T.LineSegments(geometry,new T.LineBasicMaterial({vertexColors:true,transparent:true,opacity,
        fog:false,depthWrite:false}))
      cloud.renderOrder=2
      const ends=new T.Points(new T.BufferGeometry().setAttribute('position',new T.BufferAttribute(dots,3)),
        new T.PointsMaterial({color:0x3864ce,size:4,sizeAttenuation:false,opacity:.65,transparent:true,depthWrite:false,fog:false}))
      ends.renderOrder=3
      this.root.add(cloud,ends)
    }
    if(original){
      this.bounds.union(new T.Box3().setFromArray(original.path))
      const ghost=new Line2(new LineGeometry().setPositions(original.path),new LineMaterial({
        color:0x8626ce,linewidth:3,transparent:true,depthWrite:false,depthTest:false
      }))
      ghost.renderOrder=3
      this.root.add(ghost)
    }
    if(prediction){
      this.bounds.union(new T.Box3().setFromArray(prediction))
      const line=new Line2(new LineGeometry().setPositions(prediction),new LineMaterial({
        color:0x008577,linewidth:3.3,dashed:true,dashSize:.15,gapSize:.09,
        transparent:true,depthWrite:false,depthTest:false
      }))
      line.computeLineDistances()
      line.renderOrder=7
      this.root.add(line)
    }
    if(selected){
      const path=selected.path
      this.bounds.union(new T.Box3().setFromArray(path))
      for(const [color,linewidth] of [[0xffffff,6],[0xff5a15,3.4]]){
        const line=new Line2(new LineGeometry().setPositions(path),new LineMaterial({
          color,linewidth,transparent:true,opacity:.95,depthWrite:false,depthTest:false
        }))
        line.renderOrder=linewidth===6?4:5
        this.root.add(line)
      }
      const dot=new T.Points(new T.BufferGeometry().setAttribute('position',new T.BufferAttribute(path.slice(-3),3)),
        new T.PointsMaterial({color:0xff5a15,size:9,sizeAttenuation:false,transparent:true,depthTest:false,fog:false}))
      dot.renderOrder=6
      this.root.add(dot)
    }
  }
  fit(){
    this.app.fit(null,undefined,this.bounds)
  }
  free(){
    this.clear()
    this.app.scene.remove(this.root)
    this.canvas.removeEventListener('pointerdown',this.press)
    this.canvas.removeEventListener('pointerup',this.release)
  }
}
